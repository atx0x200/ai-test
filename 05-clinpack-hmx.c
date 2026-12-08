/*
 * 05-clinpack-hmx.c - lesson 5: LINPACK on the Hexagon v75 cDSP: blocked LU with the
 * trailing update on HMX (FP16), FP64 iterative refinement (the HPL-MxP
 * recipe), and an optimization LADDER that adds one HMX/HVX technique per
 * stage so you can see what each one is worth.
 *
 * Starts from 05-clinpack-ir.c (Netlib clinpack: matgen, LINPACK op count
 * 2/3 n^3 + 2 n^2) and uses a right-looking blocked LU, block size NB:
 *
 *   for each block column k0:
 *     panel   : factor A[k0:n, k0:k0+NB] (partial pivoting)          FP32
 *     swap    : apply the NB row swaps to the columns right of it
 *     trsm    : U12 = L11^-1 A12                                     FP32
 *     update  : A22 -= L21 * U12     <- ~all of the 2/3 n^3 flops     HMX FP16
 *   x = LU \ b, then repeat r = b - A x (FP64), x += LU \ r until the HPL
 *   scaled residual is below 16.
 * A22 itself stays FP32; only the product L21*U12 goes through FP16.
 *
 * The ladder (stage k = stage k-1 + one change), see stages[] below:
 *   0 scalar      everything on the scalar core, FP32 GEMM
 *   1 +HMX        trailing update on HMX; scalar FP16 packing in the
 *                 natural (non-transposed) layout
 *   2 +HVX pack   pack/unpack with HVX converts, transposed product
 *   3 +HVX panel  panel factorization with HVX axpy/scal
 *   4 +HVX trsm   trsm as a GEMM with an explicit L11^-1, all in registers
 *   5 +HVX solve  blocked triangular solves, HVX GEMV
 *   6 +HVX pivot  pivot search with HVX compares instead of scalar
 *   7 +threads    FP64 residual and A->FP32 copy on 6 QuRT threads
 *   8 +HVX x4     trsm columns spread over the 4 HVX units
 *   9 +VTCM       the whole FP32 matrix lives in VTCM instead of DDR
 *  10 +overlap    HMX computes strip J+1 while HVX unpacks strip J
 *
 * Build/run:  make 05-clinpack-hmx-run      (cDSP: all stages, summary table)
 *             make 05-clinpack-hmx-arm-run  (ARM: f32 vs. emulated HMX numerics)
 *             DEFS="-DDD -DNB=128"           other block size (keep -DDD)
 */
#include "hexkit.h"
#include <float.h>

#ifndef N
#define N 1024                  /* order; multiple of NB */
#endif
#ifndef NB
#define NB 64                   /* block size; multiple of 32 (HMX tile) */
#endif
#define LDA N
#define MAX_ITER 50
#define HPL_THRESHOLD 16.0
#define T 32                    /* HMX tile edge */

#if N % NB || NB % T
#error "N must be a multiple of NB, NB a multiple of 32"
#endif

static float r16(float f) { return f16_to_f32(f32_to_f16(f)); }

/* ------------------------------------------------------------------ */
/* Matrix generation, norms, FP64 residual                              */
/* ------------------------------------------------------------------ */
/* clinpack's matgen with a 64-bit LCG: clinpack's own LCG has period
 * 16384, which makes A singular for n > 128.  Values (k - 32768)/16384,
 * b = row sums, so x = all ones. */
static void matgen(double *a, int lda, int n, double *b)
{
    unsigned long long seed = 1325;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            a[lda*j + i] = ((int)(seed >> 48) - 32768.0) / 16384.0;
        }
#ifdef DD
    /* HPL-MxP: diagonally dominant, a_ii = sum_j |a_ij|, so an FP16 LU is
     * accurate enough for the refinement to converge. */
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int j = 0; j < n; j++) if (j != i) s += fabs(a[lda*j + i]);
        a[lda*i + i] = s;
    }
#endif
    for (int i = 0; i < n; i++) b[i] = 0.0;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) b[i] += a[lda*j + i];
}

static void residual(const double *a, int lda, int n, const double *x,
                     const double *b, double *r)
{
    memcpy(r, b, n * sizeof *r);
    for (int j = 0; j < n; j++) {
        const double *col = &a[lda*j];
        double t = x[j];
        for (int i = 0; i < n; i++) r[i] -= t * col[i];
    }
}

static double norm_inf_vec(const double *v, int n)    /* NaN/inf -> inf */
{
    double m = 0.0;
    for (int i = 0; i < n; i++) {
        if (!isfinite(v[i])) return INFINITY;
        if (fabs(v[i]) > m) m = fabs(v[i]);
    }
    return m;
}

static double norm_inf_mat(const double *a, int lda, int n)
{
    double m = 0.0;
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int j = 0; j < n; j++) s += fabs(a[lda*j + i]);
        if (s > m) m = s;
    }
    return m;
}

static double hpl_resid(double rn, double an, double xn, double bn, int n)
{
    return rn / ((DBL_EPSILON / 2) * (an * xn + bn) * n);
}

/* ------------------------------------------------------------------ */
/* Blocked LU, scalar reference pieces (FP32, column-major)             */
/*                                                                      */
/* A panel's row swaps are applied to the whole panel (its L columns    */
/* too, LAPACK style) and to the columns on its right, but not to the   */
/* L columns of earlier panels (LINPACK style).  So the solve applies   */
/* one panel's swaps to b, then that panel's L columns, panel by panel. */
/* ------------------------------------------------------------------ */
typedef struct {
    unsigned long long panel, swap, trsm, pack, hmx, unpack;
} lu_times;

typedef int  (*panel_fn)(float *a, int lda, int k0, int nb, int n, int *ipvt);
typedef void (*trsm_fn)(float *a, int lda, int k0, int nb, int n);
typedef void (*gemm_fn)(float *a, int lda, int k0, int nb, int n, lu_times *t);
typedef void (*solve_fn)(const float *a, int lda, int n, const int *ipvt, float *b);
typedef void (*resid_fn)(const double *a, int lda, int n, const double *x,
                         const double *b, double *r);
typedef void (*conv_fn)(const double *a, float *f, int count);

static void convert_scalar(const double *a, float *f, int count)
{
    for (int i = 0; i < count; i++) f[i] = (float)a[i];
}

static int panel_factor(float *a, int lda, int k0, int nb, int n, int *ipvt)
{
    int info = -1;
    for (int k = k0; k < k0 + nb; k++) {
        float *ck = &a[lda*k];
        int l = k;
        float amax = fabsf(ck[k]);
        for (int i = k + 1; i < n; i++)
            if (fabsf(ck[i]) > amax) { amax = fabsf(ck[i]); l = i; }
        ipvt[k] = l;
        if (ck[l] == 0.0f) { if (info < 0) info = k; continue; }
        if (l != k)             /* swap the whole panel row, L part included */
            for (int j = k0; j < k0 + nb; j++) {
                float t = a[lda*j + l]; a[lda*j + l] = a[lda*j + k]; a[lda*j + k] = t;
            }
        float rp = 1.0f / ck[k];
        for (int i = k + 1; i < n; i++) ck[i] *= rp;
        for (int j = k + 1; j < k0 + nb; j++) {     /* rank-1 update */
            float *cj = &a[lda*j];
            float t = cj[k];
            if (t != 0.0f)
                for (int i = k + 1; i < n; i++) cj[i] -= t * ck[i];
        }
    }
    return info;
}

static void swap_right(float *a, int lda, int k0, int nb, int n, const int *ipvt)
{
    int any = 0;
    for (int k = k0; k < k0 + nb; k++) any |= ipvt[k] != k;
    if (!any) return;
    for (int j = k0 + nb; j < n; j++) {
        float *cj = &a[lda*j];
        for (int k = k0; k < k0 + nb; k++) {
            int l = ipvt[k];
            if (l != k) { float t = cj[l]; cj[l] = cj[k]; cj[k] = t; }
        }
    }
}

static void trsm_u12(float *a, int lda, int k0, int nb, int n)
{
    for (int j = k0 + nb; j < n; j++) {
        float *cj = &a[lda*j];
        for (int k = k0; k < k0 + nb; k++) {
            float t = cj[k];
            const float *ck = &a[lda*k];
            if (t != 0.0f)
                for (int i = k + 1; i < k0 + nb; i++) cj[i] -= t * ck[i];
        }
    }
}

static void lu_solve(const float *a, int lda, int n, const int *ipvt, float *b)
{
    for (int k0 = 0; k0 < n; k0 += NB) {
        for (int k = k0; k < k0 + NB; k++) {
            int l = ipvt[k];
            if (l != k) { float t = b[l]; b[l] = b[k]; b[k] = t; }
        }
        for (int k = k0; k < k0 + NB; k++) {
            const float *ck = &a[lda*k];
            float t = b[k];
            for (int i = k + 1; i < n; i++) b[i] -= t * ck[i];
        }
    }
    for (int k = n - 1; k >= 0; k--) {
        const float *ck = &a[lda*k];
        b[k] /= ck[k];
        float t = b[k];
        for (int i = 0; i < k; i++) b[i] -= t * ck[i];
    }
}

/* A22 -= L21 * U12 in FP32;  L21 = a[k0+nb:n, k0:k0+nb], U12 = a[k0:k0+nb, k0+nb:n] */
static void gemm_f32(float *a, int lda, int k0, int nb, int n, lu_times *t)
{
    unsigned long long t0 = ticks();
    int r0 = k0 + nb;
    for (int j = r0; j < n; j++) {
        float *cj = &a[lda*j];
        for (int k = k0; k < k0 + nb; k++) {
            float u = cj[k];
            const float *ck = &a[lda*k];
            for (int i = r0; i < n; i++) cj[i] -= u * ck[i];
        }
    }
    t->hmx += ticks() - t0;             /* "update" column */
}

/* HMX numerics in software: FP16 inputs, FP32 accumulate, FP16 product */
static float l16[N * NB];
static void gemm_emu16(float *a, int lda, int k0, int nb, int n, lu_times *t)
{
    static float acc[N];
    unsigned long long t0 = ticks();
    int r0 = k0 + nb, m = n - r0;
    for (int k = 0; k < nb; k++)
        for (int i = 0; i < m; i++) l16[N*k + i] = r16(a[lda*(k0+k) + r0 + i]);
    for (int j = r0; j < n; j++) {
        float *cj = &a[lda*j];
        memset(acc, 0, m * sizeof *acc);
        for (int k = 0; k < nb; k++) {
            float u = r16(cj[k0 + k]);
            const float *lk = &l16[N*k];
            for (int i = 0; i < m; i++) acc[i] += u * lk[i];
        }
        for (int i = 0; i < m; i++) cj[r0 + i] -= r16(acc[i]);
    }
    t->hmx += ticks() - t0;
}

#ifdef __hexagon__
/* ================================================================== */
/* HMX / HVX                                                            */
/* ================================================================== */
#define KB      (NB / T)                    /* croutons per deep activation */
#define MT_MAX  (N / T)
/* VTCM layout (all of it is ours: 8 MB on this cDSP):
 *   [ FP32 matrix (stage 7+) | A croutons | B blocks | C x2 | bias | selftest ] */
#define MAT_BYTES  (N * LDA * 4)
#define VA_BYTES   (MT_MAX * KB * HK_BLK)
#define VB_BYTES   (MT_MAX * KB * HK_BLK)
#define VC_BYTES   (MT_MAX * HK_BLK)
#define HMX_BYTES  (VA_BYTES + VB_BYTES + 2 * VC_BYTES + HK_BLK + 4 * HK_BLK)

static uint8_t  *vtcm;                      /* base */
static float    *vtcm_mat;                  /* FP32 matrix in VTCM, or NULL */
static uint16_t *va, *vb, *vc[2];
static uint32_t *bias;
static uint8_t  *scratch;

/* ---- stage 1: HMX with scalar packing, natural layout ---------------
 * spatial = row i of A22, input channel = k, output channel = column j.
 * Every element is converted and placed by scalar code. */
static void gemm_hmx_scalar(float *a, int lda, int k0, int nb, int n, lu_times *t)
{
    const int r0 = k0 + nb, MT = (n - r0) / T, kb = nb / T;
    unsigned long long t0 = ticks();
    for (int I = 0; I < MT; I++)             /* L21 -> activation croutons [I][K] */
        for (int K = 0; K < kb; K++) {
            uint16_t *blk = va + (I * kb + K) * HK_BLK_H;
            for (int ic = 0; ic < T; ic++) {
                const float *col = &a[lda*(k0 + K*T + ic) + r0 + I*T];
                for (int s = 0; s < T; s++) blk[HK_AIDX(s, ic)] = f32_to_f16(col[s]);
            }
        }
    for (int J = 0; J < MT; J++)             /* U12 -> weight blocks [J][K] */
        for (int K = 0; K < kb; K++) {
            uint16_t *blk = vb + (J * kb + K) * HK_BLK_H;
            for (int oc = 0; oc < T; oc++) {
                const float *col = &a[lda*(r0 + J*T + oc) + k0 + K*T];
                for (int ic = 0; ic < T; ic++) blk[HK_WIDX(ic, oc)] = f32_to_f16(col[ic]);
            }
        }
    hk_bias_identity(bias);
    unsigned long long t1 = ticks();
    t->pack += t1 - t0;
    for (int I = 0; I < MT; I++) {
        unsigned long long ta = ticks();
        hk_hmx_enter();
        Q6_bias_mxmem2_A(bias);
        for (int J = 0; J < MT; J++) {
            Q6_mxclracc_hf();
            Q6_activation_hf_mxmem_RR_deep((uint32_t)(uintptr_t)(va + I * kb * HK_BLK_H), hk_act_rt(kb));
            Q6_weight_hf_mxmem_RR((uint32_t)(uintptr_t)(vb + J * kb * HK_BLK_H), hk_wgt_rt(kb));
            Q6_mxmem_AR_after_hf(vc[0] + J * HK_BLK_H, hk_st_rt());
        }
        hk_hmx_exit();
        unsigned long long tb = ticks();
        t->hmx += tb - ta;
        for (int J = 0; J < MT; J++) {       /* A22 strip I -= result croutons */
            const uint16_t *blk = vc[0] + J * HK_BLK_H;
            for (int oc = 0; oc < T; oc++) {
                float *col = &a[lda*(r0 + J*T + oc) + r0 + I*T];
                for (int s = 0; s < T; s++) col[s] -= f16_to_f32(blk[HK_AIDX(s, oc)]);
            }
        }
        t->unpack += ticks() - tb;
    }
}

/* ---- stage 2: HVX packing of the TRANSPOSED product ----------------
 * HMX computes A22^T -= U12^T * L21^T: spatial = column j of A22, input
 * channel = k, output channel = row i.  Each 128-byte HMX vector then
 * holds two adjacent matrix COLUMNS as interleaved halfwords, which is
 * what one HVX convert produces/consumes:
 *   activation crouton (J,K) vec v = hk_pack_cols(U col 2v, U col 2v+1)
 *   weight block       (I,K) vec v = hk_pack_cols(L col 2v, L col 2v+1)
 *   result crouton     (J,I) vec v -> Wsf_vcvt: lo = col 2v, hi = col 2v+1
 * Columns are 128-byte aligned (lda*4 = 4 KB, row offsets multiples of 32
 * floats), so every access is one aligned vector. */
static void pack_hvx(const float *a, int lda, int k0, int nb, int n)
{
    const int r0 = k0 + nb, MT = (n - r0) / T, kb = nb / T;
    for (int J = 0; J < MT; J++)
        for (int K = 0; K < kb; K++) {
            HVX_Vector *blk = (HVX_Vector *)(va + (J * kb + K) * HK_BLK_H);
            const float *u = &a[lda*(r0 + J*T) + k0 + K*T];
            for (int v = 0; v < 16; v++, u += 2 * lda)
                blk[v] = hk_pack_cols(VEC(u), VEC(u + lda));
        }
    for (int I = 0; I < MT; I++)
        for (int K = 0; K < kb; K++) {
            HVX_Vector *blk = (HVX_Vector *)(vb + (I * kb + K) * HK_BLK_H);
            const float *l = &a[lda*(k0 + K*T) + r0 + I*T];
            for (int v = 0; v < 16; v++, l += 2 * lda)
                blk[v] = hk_pack_cols(VEC(l), VEC(l + lda));
        }
    hk_bias_identity(bias);
}

/* HMX: all MT output tiles of column strip J into out[] (call inside enter/exit) */
static inline void hmx_strip(int J, int MT, int kb, uint16_t *out)
{
    for (int I = 0; I < MT; I++) {
        Q6_mxclracc_hf();
        Q6_activation_hf_mxmem_RR_deep((uint32_t)(uintptr_t)(va + J * kb * HK_BLK_H), hk_act_rt(kb));
        Q6_weight_hf_mxmem_RR((uint32_t)(uintptr_t)(vb + I * kb * HK_BLK_H), hk_wgt_rt(kb));
        Q6_mxmem_AR_after_hf(out + I * HK_BLK_H, hk_st_rt());
    }
}

/* HVX: A22 columns of strip J -= result croutons in res[] */
static inline void unpack_strip(float *a, int lda, int r0, int J, int MT, const uint16_t *res)
{
    for (int I = 0; I < MT; I++) {
        const HVX_Vector *blk = (const HVX_Vector *)(res + I * HK_BLK_H);
        float *c = &a[lda*(r0 + J*T) + r0 + I*T];
        for (int v = 0; v < 16; v++, c += 2 * lda) {
            HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(blk[v]);
            VEC(c)       = Q6_Vsf_vsub_VsfVsf(VEC(c), Q6_V_lo_W(w));
            VEC(c + lda) = Q6_Vsf_vsub_VsfVsf(VEC(c + lda), Q6_V_hi_W(w));
        }
    }
}

static void gemm_hvx_pack(float *a, int lda, int k0, int nb, int n, lu_times *t)
{
    const int r0 = k0 + nb, MT = (n - r0) / T, kb = nb / T;
    unsigned long long t0 = ticks();
    pack_hvx(a, lda, k0, nb, n);
    t->pack += ticks() - t0;
    for (int J = 0; J < MT; J++) {
        unsigned long long ta = ticks();
        hk_hmx_enter();
        Q6_bias_mxmem2_A(bias);
        hmx_strip(J, MT, kb, vc[0]);
        hk_hmx_exit();
        unsigned long long tb = ticks();
        t->hmx += tb - ta;
        unpack_strip(a, lda, r0, J, MT, vc[0]);   /* waits for HMX's stores */
        t->unpack += ticks() - tb;
    }
}

/* ---- stage 10: overlap HMX with HVX ----------------------------------
 * HMX is an asynchronous coprocessor: its instructions return at once and
 * the core only waits when it touches memory HMX still has to write.
 * With two result buffers, HMX works on strip J+1 while HVX unpacks J. */
static void gemm_hvx_overlap(float *a, int lda, int k0, int nb, int n, lu_times *t)
{
    const int r0 = k0 + nb, MT = (n - r0) / T, kb = nb / T;
    unsigned long long t0 = ticks();
    pack_hvx(a, lda, k0, nb, n);
    unsigned long long t1 = ticks();
    t->pack += t1 - t0;
    hk_hmx_enter();
    Q6_bias_mxmem2_A(bias);
    hmx_strip(0, MT, kb, vc[0]);
    for (int J = 0; J < MT; J++) {
        if (J + 1 < MT) hmx_strip(J + 1, MT, kb, vc[(J + 1) & 1]);
        unpack_strip(a, lda, r0, J, MT, vc[J & 1]);
    }
    hk_hmx_exit();
    t->unpack += ticks() - t1;          /* HMX and unpack are no longer separable */
}

/* ---- stage 3: HVX panel ---------------------------------------------- */
/* y[i] += alpha*x[i], i in [start, end), end a multiple of 32; the first
 * block is masked so rows < start are untouched (vsetq + vmux). */
static void hvx_axpy(float *y, const float *x, int start, int end, float alpha)
{
    HVX_Vector va_ = splat_f(alpha);
    int i = start & ~31;
    if (i < start) {
        HVX_Vector yo = VEC(y + i);
        HVX_Vector yn = Q6_Vsf_vadd_VsfVsf(yo, Q6_Vsf_vmpy_VsfVsf(va_, VEC(x + i)));
        VEC(y + i) = Q6_V_vmux_QVV(Q6_Q_vsetq_R((start - i) * 4), yo, yn);
        i += 32;
    }
    for (; i < end; i += 32)
        VEC(y + i) = Q6_Vsf_vadd_VsfVsf(VEC(y + i), Q6_Vsf_vmpy_VsfVsf(va_, VEC(x + i)));
}

static void hvx_scal(float *y, int start, int end, float alpha)
{
    HVX_Vector va_ = splat_f(alpha);
    int i = start & ~31;
    if (i < start) {
        HVX_Vector yo = VEC(y + i);
        VEC(y + i) = Q6_V_vmux_QVV(Q6_Q_vsetq_R((start - i) * 4), yo,
                                   Q6_Vsf_vmpy_VsfVsf(va_, yo));
        i += 32;
    }
    for (; i < end; i += 32) VEC(y + i) = Q6_Vsf_vmpy_VsfVsf(va_, VEC(y + i));
}

static inline int panel_hvx_common(float *a, int lda, int k0, int nb, int n, int *ipvt,
                                   int hvx_pivot)
{
    int info = -1;
    for (int k = k0; k < k0 + nb; k++) {
        float *ck = &a[lda*k];
        int l;
        if (hvx_pivot) l = hvx_iamax(ck, k, n);
        else {
            l = k;
            float amax = fabsf(ck[k]);
            for (int i = k + 1; i < n; i++)
                if (fabsf(ck[i]) > amax) { amax = fabsf(ck[i]); l = i; }
        }
        ipvt[k] = l;
        if (ck[l] == 0.0f) { if (info < 0) info = k; continue; }
        if (l != k)
            for (int j = k0; j < k0 + nb; j++) {
                float t = a[lda*j + l]; a[lda*j + l] = a[lda*j + k]; a[lda*j + k] = t;
            }
        hvx_scal(ck, k + 1, n, 1.0f / ck[k]);
        for (int j = k + 1; j < k0 + nb; j++) {
            float *cj = &a[lda*j];
            float t = cj[k];
            if (t != 0.0f) hvx_axpy(cj, ck, k + 1, n, -t);
        }
    }
    return info;
}
static int panel_hvx(float *a, int lda, int k0, int nb, int n, int *ipvt)
{ return panel_hvx_common(a, lda, k0, nb, n, ipvt, 0); }
static int panel_hvx_pivot(float *a, int lda, int k0, int nb, int n, int *ipvt)
{ return panel_hvx_common(a, lda, k0, nb, n, ipvt, 1); }

/* ---- stage 4: HVX trsm -------------------------------------------------
 * U12 = L11^-1 A12 as a small GEMM with the explicit inverse of the unit
 * lower L11: no dependence on values just written (unlike forward
 * substitution), so each column is a straight sum of aligned vectors.
 * Linv is built in vectors as Y = Linv^T = (L11^T)^-1, bottom row first:
 *   Y[i,:] = e_i - sum_{k>i} L[k,i] Y[k,:]
 * and row i of Y (at linv[NB*i]) is column i of Linv. */
#define NV (NB / 32)
#define SEL(p, b) ((b) ? Q6_V_hi_W(p) : Q6_V_lo_W(p))
static float linv[NB * NB] __attribute__((aligned(128)));
static float ident[NB * NB] __attribute__((aligned(128)));

/* One column of U12 = Linv * a12, everything in registers: NB is a
 * compile-time constant so the loops unroll fully, broadcasts are made
 * depth-first (one vshuff pair per tree level live), two accumulator
 * sets halve the dependent vadd chain.  With a runtime nb, clang kept
 * these arrays on the stack and the kernel was 4x slower. */
static inline __attribute__((always_inline)) void trsm_col(float *cj)
{
    HVX_Vector acc0[NV], acc1[NV];
#pragma clang loop unroll(full)
    for (int w = 0; w < NV; w++) { acc0[w] = Q6_V_vzero(); acc1[w] = Q6_V_vzero(); }
#pragma clang loop unroll(full)
    for (int u = 0; u < NV; u++) {
        HVX_Vector c = VEC(cj + 32*u);
        const float *lb = &linv[NB * 32 * u];
        HVX_VectorPair p1 = Q6_W_vshuff_VVR(c, c, -4);
#pragma clang loop unroll(full)
        for (int b1 = 0; b1 < 2; b1++) {
            HVX_Vector v1 = SEL(p1, b1);
            HVX_VectorPair p2 = Q6_W_vshuff_VVR(v1, v1, -8);
#pragma clang loop unroll(full)
            for (int b2 = 0; b2 < 2; b2++) {
                HVX_Vector v2 = SEL(p2, b2);
                HVX_VectorPair p3 = Q6_W_vshuff_VVR(v2, v2, -16);
#pragma clang loop unroll(full)
                for (int b3 = 0; b3 < 2; b3++) {
                    HVX_Vector v3 = SEL(p3, b3);
                    HVX_VectorPair p4 = Q6_W_vshuff_VVR(v3, v3, -32);
#pragma clang loop unroll(full)
                    for (int b4 = 0; b4 < 2; b4++) {
                        HVX_Vector v4 = SEL(p4, b4);
                        HVX_VectorPair p5 = Q6_W_vshuff_VVR(v4, v4, -64);
                        int k = 16*b1 + 8*b2 + 4*b3 + 2*b4;
                        HVX_Vector e = Q6_V_lo_W(p5), o = Q6_V_hi_W(p5);
#pragma clang loop unroll(full)
                        for (int w = u; w < NV; w++) {   /* Linv[:,k] zero above k */
                            acc0[w] = Q6_Vsf_vadd_VsfVsf(acc0[w],
                                Q6_Vsf_vmpy_VsfVsf(e, VEC(lb + NB*k + 32*w)));
                            acc1[w] = Q6_Vsf_vadd_VsfVsf(acc1[w],
                                Q6_Vsf_vmpy_VsfVsf(o, VEC(lb + NB*(k + 1) + 32*w)));
                        }
                    }
                }
            }
        }
    }
#pragma clang loop unroll(full)
    for (int w = 0; w < NV; w++) VEC(cj + 32*w) = Q6_Vsf_vadd_VsfVsf(acc0[w], acc1[w]);
}

static void trsm_linv(float *a, int lda, int k0, int nb)
{
    HVX_Vector bc[32], row[NV];
    if (ident[0] != 1.0f) for (int i = 0; i < NB; i++) ident[NB*i + i] = 1.0f;
    for (int i = nb - 1; i >= 0; i--) {
        for (int w = 0; w < NV; w++) row[w] = VEC(&ident[NB*i + 32*w]);
        const float *li = &a[lda*(k0 + i) + k0];        /* column i of L11 */
        for (int u = (i + 1) / 32; u < NV; u++) {
            bcast32(VEC(li + 32*u), bc);
            for (int kk = 0; kk < 32; kk++) {
                int k = 32*u + kk;
                if (k <= i) continue;
                const float *yk = &linv[NB*k];
                for (int w = k / 32; w < NV; w++)
                    row[w] = Q6_Vsf_vsub_VsfVsf(row[w], Q6_Vsf_vmpy_VsfVsf(bc[kk], VEC(yk + 32*w)));
            }
        }
        for (int w = 0; w < NV; w++) VEC(&linv[NB*i + 32*w]) = row[w];
    }
}

static void trsm_hvx(float *a, int lda, int k0, int nb, int n)
{
    trsm_linv(a, lda, k0, nb);
    for (int j = k0 + nb; j < n; j++) trsm_col(&a[lda*j + k0]);
}

/* ---- stage 5: HVX solve -----------------------------------------------
 * b[r0:r1) -= sum_{kk<32} b[c0+kk] * a[r0:r1, c0+kk]: the 32 multipliers
 * come from one vector of b via the vshuff broadcast tree. */
static HVX_Vector bcm[32];
static void gemv32_sub(float *b, const float *a, int lda, int c0, int r0, int r1)
{
    if (r0 >= r1) return;
    bcast32(VEC(b + c0), bcm);
    for (int i = r0; i < r1; i += 32) {
        HVX_Vector s0 = VEC(b + i), s1 = Q6_V_vzero();
        const float *col = &a[lda*c0 + i];
#pragma clang loop unroll(full)
        for (int kk = 0; kk < 32; kk += 2) {
            s0 = Q6_Vsf_vsub_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(bcm[kk],     VEC(col + lda*kk)));
            s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vmpy_VsfVsf(bcm[kk + 1], VEC(col + lda*(kk + 1))));
        }
        VEC(b + i) = Q6_Vsf_vsub_VsfVsf(s0, s1);
    }
}

/* blocked by 32 rows: scalar 32x32 diagonal block, HVX GEMV for the rest */
static void lu_solve_hvx(const float *a, int lda, int n, const int *ipvt, float *b)
{
    for (int k0 = 0; k0 < n; k0 += NB) {
        for (int k = k0; k < k0 + NB; k++) {
            int l = ipvt[k];
            if (l != k) { float t = b[l]; b[l] = b[k]; b[k] = t; }
        }
        for (int kb = k0; kb < k0 + NB; kb += 32) {
            for (int k = kb; k < kb + 32; k++) {
                float t = b[k];
                const float *ck = &a[lda*k];
                for (int i = k + 1; i < kb + 32; i++) b[i] -= t * ck[i];
            }
            gemv32_sub(b, a, lda, kb, kb + 32, n);
        }
    }
    for (int kb = n - 32; kb >= 0; kb -= 32) {
        for (int k = kb + 31; k >= kb; k--) {
            const float *ck = &a[lda*k];
            b[k] /= ck[k];
            float t = b[k];
            for (int i = kb; i < k; i++) b[i] -= t * ck[i];
        }
        gemv32_sub(b, a, lda, kb, 0, kb);
    }
}

/* ---- stage 7: QuRT threads for the FP64 work (HVX has no FP64) ------
 * Persistent pool (hexkit.h); 6 threads was best (4: 10 ms, 8: 9.6 ms,
 * 6: 8.3 ms for two residuals). */
#ifndef NTHREADS
#define NTHREADS 6
#endif
#define HVX_THREADS 4           /* HVX units on the v75 cDSP */

typedef struct { const double *a, *x, *b; double *r; float *f; const float *src; int count; } job_t;

static void resid_task(void *arg, int t, int nt)
{
    job_t *jb = arg;
    int i0, i1;
    hk_slice(N, 32, t, nt, &i0, &i1);
    for (int i = i0; i < i1; i++) jb->r[i] = jb->b[i];
    /* FP64 multiply is a ~6-packet dfmpyfix/dfmpyll/lh/hh sequence on the
     * scalar core: four columns per pass give four independent chains to
     * interleave, and 4x fewer loads/stores of r. */
    for (int j = 0; j < N; j += 4) {
        const double *c0 = &jb->a[LDA*j], *c1 = c0 + LDA, *c2 = c1 + LDA, *c3 = c2 + LDA;
        double x0 = jb->x[j], x1 = jb->x[j+1], x2 = jb->x[j+2], x3 = jb->x[j+3];
        for (int i = i0; i < i1; i++)
            jb->r[i] -= (x0 * c0[i] + x1 * c1[i]) + (x2 * c2[i] + x3 * c3[i]);
    }
}

static void conv_task(void *arg, int t, int nt)
{
    job_t *jb = arg;
    int i0, i1;
    hk_slice(jb->count, 32, t, nt, &i0, &i1);
    for (int i = i0; i < i1; i++) jb->f[i] = (float)jb->a[i];
}

static void copy_task(void *arg, int t, int nt)          /* HVX copy src -> f */
{
    job_t *jb = arg;
    int i0, i1;
    hk_slice(jb->count, 32, t, nt, &i0, &i1);
    for (int i = i0; i < i1; i += 32) VEC(jb->f + i) = VEC(jb->src + i);
}

static void residual_mt(const double *a, int lda, int n, const double *x,
                        const double *b, double *r)
{
    (void)lda; (void)n;
    job_t jb = { a, x, b, r, NULL, NULL, 0 };
    hk_pool_run(resid_task, &jb, NTHREADS);
}

static void convert_mt(const double *a, float *f, int count)
{
    job_t jb = { a, NULL, NULL, NULL, f, NULL, count };
    hk_pool_run(conv_task, &jb, NTHREADS);
}

/* ---- stage 9: matrix in VTCM ----------------------------------------
 * Scalar stores into VTCM are slow (as are scalar loads: that is why the
 * HVX pivot search has to come first), so convert into DDR with the
 * scalar threads, then move it into VTCM with HVX. */
static float LUstage[N * LDA] __attribute__((aligned(128)));
static void convert_mt_vtcm(const double *a, float *f, int count)
{
    convert_mt(a, LUstage, count);
    job_t jb = { NULL, NULL, NULL, NULL, f, LUstage, count };
    hk_pool_run(copy_task, &jb, HVX_THREADS);
}

/* ---- stage 8: trsm columns over the 4 HVX units ---------------------- */
typedef struct { float *a; int lda, k0, nb, n; } trsm_job;
static void trsm_task(void *arg, int t, int nt)
{
    trsm_job *jb = arg;
    int j0, j1;
    hk_slice(jb->n - jb->k0 - jb->nb, 1, t, nt, &j0, &j1);
    for (int j = j0; j < j1; j++) trsm_col(&jb->a[jb->lda*(jb->k0 + jb->nb + j) + jb->k0]);
}
static void trsm_hvx_mt(float *a, int lda, int k0, int nb, int n)
{
    trsm_linv(a, lda, k0, nb);
    trsm_job jb = { a, lda, k0, nb, n };
    hk_pool_run(trsm_task, &jb, HVX_THREADS);
}
#endif /* __hexagon__ */

/* ================================================================== */
/* Driver                                                               */
/* ================================================================== */
typedef struct {
    const char *name, *what;
    panel_fn panel; trsm_fn trsm; gemm_fn gemm;
    solve_fn solve; resid_fn resid; conv_fn conv;
    int in_vtcm;                /* FP32 matrix in VTCM instead of DDR */
} stage;

typedef struct {
    double total, panel, trsm, update, solve, resid, conv, other, hpl;
    int steps, pass;
} result;

static double A[N * LDA];                               /* original, FP64 */
static float  LU[N * LDA] __attribute__((aligned(128)));
static float  LUref[N * LDA];
static double b[N], x[N], r[N];
static float  fv[N] __attribute__((aligned(128)));
static int    ipvt[N];

static int blocked_lu(float *a, const stage *st, lu_times *t)
{
    int info = -1;
    memset(t, 0, sizeof *t);
    for (int k0 = 0; k0 < N; k0 += NB) {
        unsigned long long t0 = ticks();
        int rr = st->panel(a, LDA, k0, NB, N, ipvt);
        if (rr >= 0 && info < 0) info = rr;
        unsigned long long t1 = ticks();
        t->panel += t1 - t0;
        if (k0 + NB < N) {
            swap_right(a, LDA, k0, NB, N, ipvt);
            unsigned long long t2 = ticks();
            t->swap += t2 - t1;
            st->trsm(a, LDA, k0, NB, N);
            t->trsm += ticks() - t2;
            st->gemm(a, LDA, k0, NB, N, t);
        }
    }
    return info;
}

/* save: 1 keep the factors in LUref, 2 compare against LUref */
static result run(const stage *st, double an, double bn, double ops, int save)
{
    result R;
    lu_times lt;
    double rn, xn, res = 0.0;
    int it;
    float *lu = LU;
#ifdef __hexagon__
    if (st->in_vtcm) lu = vtcm_mat;
#endif
    memset(&R, 0, sizeof R);

    unsigned long long t0 = ticks();
    st->conv(A, lu, N * LDA);
    unsigned long long tc = ticks();
    int info = blocked_lu(lu, st, &lt);
    unsigned long long t1 = ticks();
    for (int i = 0; i < N; i++) fv[i] = (float)b[i];
    st->solve(lu, LDA, N, ipvt, fv);
    unsigned long long t_sol = ticks() - t1, t_res = 0;
    for (int i = 0; i < N; i++) x[i] = fv[i];

    for (it = 0; it <= MAX_ITER; it++) {
        unsigned long long ta = ticks();
        st->resid(A, LDA, N, x, b, r);
        unsigned long long tb = ticks();
        t_res += tb - ta;
        rn = norm_inf_vec(r, N);
        xn = norm_inf_vec(x, N);
        res = hpl_resid(rn, an, xn, bn, N);
        if (res < HPL_THRESHOLD || it == MAX_ITER || !isfinite(res)) break;
        for (int i = 0; i < N; i++) fv[i] = (float)r[i];
        unsigned long long tc2 = ticks();
        st->solve(lu, LDA, N, ipvt, fv);
        t_sol += ticks() - tc2;
        for (int i = 0; i < N; i++) x[i] += fv[i];
    }
    unsigned long long t2 = ticks();

    if (save == 1) memcpy(LUref, lu, sizeof LU);
    if (save == 2) {
        double md = 0.0;
        for (int i = 0; i < N * LDA; i++) {
            double d = fabs((double)lu[i] - LUref[i]);
            if (!(d <= md)) md = d;
        }
        if (md > 1e-3) LOG("  %s: factors differ from stage 1 by %.3e\n", st->name, md);
    }
    R.total  = MS(t2 - t0);
    R.conv   = MS(tc - t0);
    R.panel  = MS(lt.panel + lt.swap);
    R.trsm   = MS(lt.trsm);
    R.update = MS(lt.pack + lt.hmx + lt.unpack);
    R.solve  = MS(t_sol);
    R.resid  = MS(t_res);
    R.other  = R.total - R.conv - R.panel - R.trsm - R.update - R.solve - R.resid;
    R.hpl    = res;
    R.steps  = it;
    R.pass   = res < HPL_THRESHOLD && info < 0;
    LOG("%-11s %8.1f ms %7.2f GFLOP/s  (pack %.1f, hmx %.1f, unpack %.1f)  "
        "%d refinement steps, HPL resid %.3g %s\n",
        st->name, R.total, ops / (R.total * 1e6), MS(lt.pack), MS(lt.hmx),
        MS(lt.unpack), it, res, R.pass ? "PASS" : "FAIL");
    return R;
}

int main(void)
{
    const double ops = 2.0 * N * N * N / 3.0 + 2.0 * N * N;
    int fails = 0;

    hk_log_open("output.txt");
#ifdef DD
    LOG("05-clinpack-hmx: n = %d, NB = %d, diagonally dominant A (HPL-MxP)\n", N, NB);
#else
    LOG("05-clinpack-hmx: n = %d, NB = %d, clinpack random A\n", N, NB);
#endif
    matgen(A, LDA, N, b);
    const double an = norm_inf_mat(A, LDA, N), bn = norm_inf_vec(b, N);

#ifdef __hexagon__
    /* Open HMX first so every stage runs with the same clock vote. */
    unsigned int want = MAT_BYTES + HMX_BYTES;
    vtcm = hk_hmx_open(want);
    int have_mat = vtcm != NULL;
    if (!vtcm) { want = HMX_BYTES; vtcm = hk_hmx_open(want); }
    if (!vtcm) { LOG("HMX setup failed\n"); hk_log_close(); return EXIT_FAILURE; }
    uint8_t *p = vtcm;
    vtcm_mat = have_mat ? (float *)p : NULL;  if (have_mat) p += MAT_BYTES;
    va = (uint16_t *)p;                 p += VA_BYTES;
    vb = (uint16_t *)p;                 p += VB_BYTES;
    vc[0] = (uint16_t *)p;              p += VC_BYTES;
    vc[1] = (uint16_t *)p;              p += VC_BYTES;
    bias = (uint32_t *)p;               p += HK_BLK;
    scratch = p;
    if (hk_hmx_selftest(scratch)) { LOG("HMX selftest FAILED\n"); hk_hmx_close(); hk_log_close(); return EXIT_FAILURE; }
    if (hk_pool_open(NTHREADS)) { LOG("thread pool failed\n"); hk_hmx_close(); hk_log_close(); return EXIT_FAILURE; }

    static const stage stages[] = {
        { "0 scalar",     "all scalar, FP32 GEMM",
          panel_factor, trsm_u12, gemm_f32, lu_solve, residual, convert_scalar, 0 },
        { "1 +HMX",       "trailing update on HMX (scalar FP16 packing)",
          panel_factor, trsm_u12, gemm_hmx_scalar, lu_solve, residual, convert_scalar, 0 },
        { "2 +HVX pack",  "HVX converts, transposed product",
          panel_factor, trsm_u12, gemm_hvx_pack, lu_solve, residual, convert_scalar, 0 },
        { "3 +HVX panel", "HVX axpy/scal in the panel",
          panel_hvx, trsm_u12, gemm_hvx_pack, lu_solve, residual, convert_scalar, 0 },
        { "4 +HVX trsm",  "L11^-1 GEMM in registers, vshuff broadcasts",
          panel_hvx, trsm_hvx, gemm_hvx_pack, lu_solve, residual, convert_scalar, 0 },
        { "5 +HVX solve", "blocked solves, HVX GEMV",
          panel_hvx, trsm_hvx, gemm_hvx_pack, lu_solve_hvx, residual, convert_scalar, 0 },
        { "6 +HVX pivot", "pivot search with HVX compares",
          panel_hvx_pivot, trsm_hvx, gemm_hvx_pack, lu_solve_hvx, residual, convert_scalar, 0 },
        { "7 +threads",   "FP64 residual + copy on 6 threads (pool)",
          panel_hvx_pivot, trsm_hvx, gemm_hvx_pack, lu_solve_hvx, residual_mt, convert_mt, 0 },
        { "8 +HVX x4",    "trsm columns on the 4 HVX units",
          panel_hvx_pivot, trsm_hvx_mt, gemm_hvx_pack, lu_solve_hvx, residual_mt, convert_mt, 0 },
        { "9 +VTCM",      "FP32 matrix resident in VTCM",
          panel_hvx_pivot, trsm_hvx_mt, gemm_hvx_pack, lu_solve_hvx, residual_mt, convert_mt_vtcm, 1 },
        { "10 +overlap",  "HMX strip J+1 while HVX unpacks strip J",
          panel_hvx_pivot, trsm_hvx_mt, gemm_hvx_overlap, lu_solve_hvx, residual_mt, convert_mt_vtcm, 1 },
    };
#else
    static const stage stages[] = {
        { "0 scalar", "FP32 GEMM",
          panel_factor, trsm_u12, gemm_f32, lu_solve, residual, convert_scalar, 0 },
        { "1 emu16",  "HMX numerics emulated",
          panel_factor, trsm_u12, gemm_emu16, lu_solve, residual, convert_scalar, 0 },
    };
#endif
    const int ns = (int)(sizeof stages / sizeof stages[0]);
    static result R[16];
    for (int s = 0; s < ns; s++) {
#ifdef __hexagon__
        if (stages[s].in_vtcm && !vtcm_mat) { LOG("%s: skipped, matrix does not fit in VTCM\n", stages[s].name); continue; }
#endif
        R[s] = run(&stages[s], an, bn, ops, s == 1 ? 1 : (s > 1 ? 2 : 0));
        fails += !R[s].pass;
    }

    LOG("\nn = %d, NB = %d; times in ms; GFLOP/s from 2/3 n^3 + 2 n^2\n", N, NB);
    LOG("stage         | total   GFLOP/s  x prev | panel  trsm   update solve  resid  copy   other | steps resid\n");
    LOG("--------------+-------------------------+-------------------------------------------------+------------\n");
    for (int s = 0; s < ns; s++) {
        if (R[s].total == 0) continue;
        double prev = s ? R[s-1].total : R[s].total;
        LOG("%-13s | %7.1f %7.2f %6.2fx | %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f | %d %8.3g%s\n",
            stages[s].name, R[s].total, ops / (R[s].total * 1e6), prev / R[s].total,
            R[s].panel, R[s].trsm, R[s].update, R[s].solve, R[s].resid, R[s].conv,
            R[s].other, R[s].steps, R[s].hpl, R[s].pass ? "" : " FAIL");
    }
    LOG("\n");
    for (int s = 0; s < ns; s++) LOG("  %-13s %s\n", stages[s].name, stages[s].what);
    LOG("Done (%d failures)\n", fails);
#ifdef __hexagon__
    hk_pool_close();
    hk_hmx_close();
#endif
    hk_log_close();
    return fails ? EXIT_FAILURE : EXIT_SUCCESS;
}
