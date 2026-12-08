/*
 * Reference solution, challenge 1 (fused linear layer).  CALIBRATION ONLY:
 * sets the tolerances and performance tiers; not for publication until the
 * reference-solution policy is decided (CHALLENGES.md).
 *
 * C = f(scale * A B + bias), all of scale, bias and ReLU applied by the HMX
 * convert through the bias register (verified on v75 by ref/bias-probe.c):
 *     out = round( shape(ACC + bi) * s + bo )
 * Shape applies BEFORE the scale, so for relu(s x + b):
 *     s > 0:  shape = max(.,0), bi = b/s, bo = 0     (s max(x + b/s, 0))
 *     s < 0:  shape = min(.,0), bi = b/s, bo = 0     (s min(x + b/s, 0))
 *     s = 0:  shape = x,        s = 0,    bo = max(b, 0)
 * Without relu: shape = x, bi = 0, bo = b.
 *
 * Data path (lesson 4's): A and B packed to HMX layout with one HVX convert
 * per vector on 4 threads; HMX per 32x32 tile with one bias set per column
 * tile J; C unpacked with one HVX convert per vector on 4 threads.
 */
#include "hexkit.h"
#include "hx.h"

#define T  HK_T
#define BH HK_BLK_H
#define NTHREADS 4
#define DEEP_MAX 32

#define VTCM_BYTES (7u << 20)
static uint8_t *vtcm;
static uint16_t *va, *vb, *vc;      /* A croutons [I][Kb], B blocks [J][Kb], C croutons [I][J] */
static uint32_t *vbias;             /* one 256-byte bias set per column tile J */

int hx_init(void)
{
    vtcm = hk_hmx_open(VTCM_BYTES);
    if (!vtcm) return HX_ENORES;
    if (hk_hmx_selftest(vtcm)) { hk_hmx_close(); vtcm = NULL; return HX_ENORES; }
    hk_pool_open(NTHREADS);
    return HX_OK;
}

void hx_fini(void)
{
    if (!vtcm) return;
    hk_pool_close();
    hk_hmx_close();
    vtcm = NULL;
}

/* ---- bias-register encodings --------------------------------------- */
/* x as an HMX extended float: FP16 with xb extra mantissa bits (sign, 5-bit
 * exponent, 10 + xb mantissa bits), rounded to nearest, straight from the
 * FP32 bits (software FP16 conversion here cost 0.5 ms per call).
 * Returns (fp16 << xb) | extra.  Values below the FP16 normal range -> 0. */
static inline uint32_t fext(float x, int xb)
{
    union { float f; uint32_t u; } v = { x };
    uint32_t sign = v.u >> 31;
    int e = (int)((v.u >> 23) & 0xff) - 127 + 15;
    if (e <= 0) return 0;
    int sh = 13 - xb;
    uint32_t m = (v.u & 0x7fffff) + (1u << (sh - 1));
    if (m >> 23) { m = 0; e++; }                         /* rounding carried */
    if (e >= 31) { e = 30; m = 0x7fffff; }               /* clamp to max */
    return (sign << (15 + xb)) | ((uint32_t)e << (10 + xb)) | (m >> sh);
}

static inline void bias_entry(uint32_t *set, int oc, float s, float bo, float bi, int shape)
{
    uint32_t s20 = fext(s, 4), bo20 = fext(bo, 4), bi21 = fext(bi, 5);
    set[oc]     = (s20 >> 4) | ((bo20 >> 4) << 16);
    set[T + oc] = (s20 & 15) | ((bo20 & 15) << 4) | ((uint32_t)shape << 8) |
                  ((bi21 & 31) << 11) | ((bi21 >> 5) << 16);
}

static void write_bias(const float *scale, const float *bias, int N, int relu)
{
    for (int j = 0; j < N; j++) {
        uint32_t *set = vbias + (j / T) * 64;
        float s = scale[j], b = bias[j];
        if (!relu)          bias_entry(set, j % T, s, b, 0.0f, 0);
        else if (s > 0)     bias_entry(set, j % T, s, 0.0f, b / s, 2);   /* max(x,0) */
        else if (s < 0)     bias_entry(set, j % T, s, 0.0f, b / s, 1);   /* min(x,0) */
        else                bias_entry(set, j % T, 0.0f, b > 0 ? b : 0.0f, 0.0f, 0);
    }
}

/* ---- packing (one HVX convert per 128-byte HMX vector) -------------- */
typedef struct {
    const float *A, *B; float *C;
    int M, N, K, MT, NT, KT;
} job;

static void packA_task(void *arg, int t, int nt)
{
    job *j = arg;
    int lo, hi;
    hk_slice(j->MT, 1, t, nt, &lo, &hi);
    for (int I = lo; I < hi; I++)
        for (int Kb = 0; Kb < j->KT; Kb++) {
            HVX_Vector *blk = (HVX_Vector *)(va + ((size_t)I * j->KT + Kb) * BH);
            const float *a = j->A + (size_t)(I * T) * j->K + Kb * T;
            for (int v = 0; v < 16; v++, a += 2 * j->K)
                blk[v] = hk_pack_cols(VEC(a), VEC(a + j->K));
        }
}

static void packB_task(void *arg, int t, int nt)
{
    job *j = arg;
    int lo, hi;
    hk_slice(j->NT, 1, t, nt, &lo, &hi);
    for (int J = lo; J < hi; J++)
        for (int Kb = 0; Kb < j->KT; Kb++) {
            HVX_Vector *blk = (HVX_Vector *)(vb + ((size_t)J * j->KT + Kb) * BH);
            const float *b = j->B + (size_t)(Kb * T) * j->N + J * T;
            for (int v = 0; v < 16; v++, b += 2 * j->N)
                blk[v] = hk_pack_cols(VEC(b), VEC(b + j->N));
        }
}

static void unpackC_task(void *arg, int t, int nt)
{
    job *j = arg;
    int lo, hi;
    hk_slice(j->MT, 1, t, nt, &lo, &hi);
    for (int I = lo; I < hi; I++)
        for (int J = 0; J < j->NT; J++) {
            const HVX_Vector *blk = (const HVX_Vector *)(vc + ((size_t)I * j->NT + J) * BH);
            float *c = j->C + (size_t)(I * T) * j->N + J * T;
            for (int v = 0; v < 16; v++, c += 2 * j->N) {
                HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(blk[v]);
                VEC(c) = Q6_V_lo_W(w);
                VEC(c + j->N) = Q6_V_hi_W(w);
            }
        }
}

int hx_linear(const float *A, const float *B, const float *scale, const float *bias,
              float *C, int M, int N, int K, int relu)
{
    if (!vtcm) return HX_ENORES;
    if (M % T || N % T || K % T || M < T || N < T || K < T || M > 1024 || N > 1024 || K > 4096 ||
        (long)M * K + (long)K * N > (1L << 21) || (relu != 0 && relu != 1))
        return HX_EINVAL;

    job j = { A, B, C, M, N, K, M / T, N / T, K / T };
    va = (uint16_t *)vtcm;
    vb = va + (size_t)M * K;
    vc = vb + (size_t)K * N;
    vbias = (uint32_t *)(vc + (size_t)M * N);            /* 2 KB-aligned: blocks are 2 KB */

    write_bias(scale, bias, N, relu);
    hk_pool_run(packA_task, &j, NTHREADS);
    hk_pool_run(packB_task, &j, NTHREADS);

    hk_hmx_enter();
    for (int J = 0; J < j.NT; J++) {
        Q6_bias_mxmem2_A(vbias + J * 64);                 /* this column tile's 32 channels */
        for (int I = 0; I < j.MT; I++) {
            Q6_mxclracc_hf();
            for (int k0 = 0; k0 < j.KT; k0 += DEEP_MAX) {
                int nk = j.KT - k0 < DEEP_MAX ? j.KT - k0 : DEEP_MAX;
                Q6_activation_hf_mxmem_RR_deep(
                    (uint32_t)(uintptr_t)(va + ((size_t)I * j.KT + k0) * BH), hk_act_rt(nk));
                Q6_weight_hf_mxmem_RR(
                    (uint32_t)(uintptr_t)(vb + ((size_t)J * j.KT + k0) * BH), hk_wgt_rt(nk));
            }
            Q6_mxmem_AR_after_hf(vc + ((size_t)I * j.NT + J) * BH, hk_st_rt());
        }
    }
    hk_hmx_exit();

    hk_pool_run(unpackC_task, &j, NTHREADS);              /* first read waits for HMX */
    return HX_OK;
}
