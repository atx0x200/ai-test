/*
 * 04-hmx-gemm.c - lesson 4: FP32 matrix multiply C = A * B on the v75 HMX unit, built up
 * step by step.  This is the core operation of AI inference (activations x
 * weights) and the place to start learning HMX + HVX.
 *
 *   A: M x K, B: K x N, C: M x N, all row-major FP32 in DDR
 *   (M, N, K multiples of 32; K may exceed 1024).
 *
 * Steps (each changes one thing; see GUIDE.md):
 *   0 scalar      FP32 triple loop (the reference)
 *   1 HMX         FP16 HMX multiply, scalar packing/unpacking
 *   2 +HVX        pack/unpack with HVX converts (one instruction per vector)
 *   3 +prepacked  B (the weights) packed once, outside the timed region,
 *                 as an inference engine would do at model-load time
 *   4 +threads    A packing and C unpacking on the 4 HVX units
 *
 * HMX numerics: FP16 inputs, wide accumulation, result rounded to FP16.
 * Errors are reported against the FP32 reference.
 *
 * Mapping: spatial = row of A/C, input channel = k, output channel = column
 * of B/C.  In the HMX layouts every 128-byte vector holds TWO consecutive
 * spatial rows (or input channels) for 32 values of the other index,
 * interleaved.  With row-major data that is exactly two consecutive ROWS:
 *   activation crouton (I,Kb) vec v = cvt(A row 32I+2v, A row 32I+2v+1)[32Kb..]
 *   weight block       (J,Kb) vec v = cvt(B row 32Kb+2v, row 32Kb+2v+1)[32J..]
 *   result crouton     (I,J)  vec v -> C row 32I+2v (lo), row 32I+2v+1 (hi)
 * where cvt = Q6_Vhf_vcvt_VsfVsf (a -> even halfwords, b -> odd).
 *
 * Build/run: make 04-hmx-gemm-run   (sizes: make 04-hmx-gemm-run DEFS="-DM=128 -DK=4096 -DN=4096")
 */
#include "hexkit.h"

#ifndef M
#define M 1024
#endif
#ifndef N
#define N 1024
#endif
#ifndef K
#define K 1024
#endif
#if M % 32 || N % 32 || K % 32
#error "M, N, K must be multiples of 32"
#endif
#define T   32
#define MT  (M / T)
#define NT  (N / T)
#define KT  (K / T)                 /* croutons / weight blocks along k */
#define DEEP_MAX 32                 /* croutons per deep activation (1024 k) */

static float A[M * K] __attribute__((aligned(128)));
static float B[K * N] __attribute__((aligned(128)));
static float C[M * N] __attribute__((aligned(128)));
static float Cref[M * N];

/* VTCM: A croutons [I][Kb] | B weight blocks [J][Kb] | C croutons [I][J] | bias | scratch */
#define VA_BYTES ((size_t)MT * KT * HK_BLK)
#define VB_BYTES ((size_t)NT * KT * HK_BLK)
#define VC_BYTES ((size_t)MT * NT * HK_BLK)
static uint16_t *va, *vb, *vc;
static uint32_t *bias;

typedef struct { double packA, packB, hmx, unpack, total; } times;

/* ------------------------------------------------------------------ */
/* step 1: scalar packing                                               */
/* ------------------------------------------------------------------ */
static void packA_scalar(void)
{
    for (int I = 0; I < MT; I++)
        for (int Kb = 0; Kb < KT; Kb++) {
            uint16_t *blk = va + ((size_t)I * KT + Kb) * HK_BLK_H;
            for (int s = 0; s < T; s++)
                for (int ic = 0; ic < T; ic++)
                    blk[HK_AIDX(s, ic)] = f32_to_f16(A[(size_t)(I*T + s) * K + Kb*T + ic]);
        }
}

static void packB_scalar(void)
{
    for (int J = 0; J < NT; J++)
        for (int Kb = 0; Kb < KT; Kb++) {
            uint16_t *blk = vb + ((size_t)J * KT + Kb) * HK_BLK_H;
            for (int ic = 0; ic < T; ic++)
                for (int oc = 0; oc < T; oc++)
                    blk[HK_WIDX(ic, oc)] = f32_to_f16(B[(size_t)(Kb*T + ic) * N + J*T + oc]);
        }
}

static void unpackC_scalar(void)
{
    for (int I = 0; I < MT; I++)
        for (int J = 0; J < NT; J++) {
            const uint16_t *blk = vc + ((size_t)I * NT + J) * HK_BLK_H;
            for (int s = 0; s < T; s++)
                for (int oc = 0; oc < T; oc++)
                    C[(size_t)(I*T + s) * N + J*T + oc] = f16_to_f32(blk[HK_AIDX(s, oc)]);
        }
}

/* ------------------------------------------------------------------ */
/* step 2: HVX packing - one convert per 128-byte HMX vector            */
/* ------------------------------------------------------------------ */
static void packA_rows(int I0, int I1)
{
    for (int I = I0; I < I1; I++)
        for (int Kb = 0; Kb < KT; Kb++) {
            HVX_Vector *blk = (HVX_Vector *)(va + ((size_t)I * KT + Kb) * HK_BLK_H);
            const float *a = &A[(size_t)(I*T) * K + Kb*T];
            for (int v = 0; v < 16; v++, a += 2 * K)
                blk[v] = hk_pack_cols(VEC(a), VEC(a + K));      /* rows 2v, 2v+1 */
        }
}

static void packB_hvx(void)
{
    for (int J = 0; J < NT; J++)
        for (int Kb = 0; Kb < KT; Kb++) {
            HVX_Vector *blk = (HVX_Vector *)(vb + ((size_t)J * KT + Kb) * HK_BLK_H);
            const float *b = &B[(size_t)(Kb*T) * N + J*T];
            for (int v = 0; v < 16; v++, b += 2 * N)
                blk[v] = hk_pack_cols(VEC(b), VEC(b + N));      /* k = 2v, 2v+1 */
        }
}

static void unpackC_rows(int I0, int I1)
{
    for (int I = I0; I < I1; I++)
        for (int J = 0; J < NT; J++) {
            const HVX_Vector *blk = (const HVX_Vector *)(vc + ((size_t)I * NT + J) * HK_BLK_H);
            float *c = &C[(size_t)(I*T) * N + J*T];
            for (int v = 0; v < 16; v++, c += 2 * N) {
                HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(blk[v]);
                VEC(c)     = Q6_V_lo_W(w);                      /* row 2v   */
                VEC(c + N) = Q6_V_hi_W(w);                      /* row 2v+1 */
            }
        }
}

/* ------------------------------------------------------------------ */
/* HMX: every 32x32 tile of C.  K > 1024 needs several activation/weight */
/* pairs per tile; the accumulator keeps adding until mxclracc.          */
/* ------------------------------------------------------------------ */
static void hmx_all(void)
{
    hk_hmx_enter();
    Q6_bias_mxmem2_A(bias);
    for (int I = 0; I < MT; I++)
        for (int J = 0; J < NT; J++) {
            Q6_mxclracc_hf();
            for (int k0 = 0; k0 < KT; k0 += DEEP_MAX) {
                int nk = KT - k0 < DEEP_MAX ? KT - k0 : DEEP_MAX;
                Q6_activation_hf_mxmem_RR_deep(
                    (uint32_t)(uintptr_t)(va + ((size_t)I * KT + k0) * HK_BLK_H), hk_act_rt(nk));
                Q6_weight_hf_mxmem_RR(
                    (uint32_t)(uintptr_t)(vb + ((size_t)J * KT + k0) * HK_BLK_H), hk_wgt_rt(nk));
            }
            Q6_mxmem_AR_after_hf(vc + ((size_t)I * NT + J) * HK_BLK_H, hk_st_rt());
        }
    hk_hmx_exit();
    /* HMX is asynchronous: its instructions return at once.  Reading the
     * last output waits until HMX has written it, so the HMX time below
     * is real. */
    volatile uint16_t *last = vc + (VC_BYTES / 2) - 1;
    (void)*last;
}

/* ------------------------------------------------------------------ */
/* step 4: HVX packing on 4 threads (one HVX unit each)                 */
/* ------------------------------------------------------------------ */
static void packA_task(void *arg, int t, int nt)
{ (void)arg; int lo, hi; hk_slice(MT, 1, t, nt, &lo, &hi); packA_rows(lo, hi); }
static void unpackC_task(void *arg, int t, int nt)
{ (void)arg; int lo, hi; hk_slice(MT, 1, t, nt, &lo, &hi); unpackC_rows(lo, hi); }

/* ------------------------------------------------------------------ */
static void reference(void)
{
    for (int i = 0; i < M; i++) {
        float *c = &Cref[(size_t)i * N];
        for (int j = 0; j < N; j++) c[j] = 0.0f;
        for (int k = 0; k < K; k++) {
            float a = A[(size_t)i * K + k];
            const float *b = &B[(size_t)k * N];
            for (int j = 0; j < N; j++) c[j] += a * b[j];
        }
    }
}

/* max |C - Cref| relative to max |Cref| (FP16 output: ~1e-3 expected) */
static double check(void)
{
    double md = 0.0, mr = 0.0;
    for (size_t i = 0; i < (size_t)M * N; i++) {
        double d = fabs((double)C[i] - Cref[i]);
        if (!(d <= md)) md = d;
        if (fabs(Cref[i]) > mr) mr = fabs(Cref[i]);
    }
    return md / mr;
}

static void report(const char *name, const times *t, double ref_ms)
{
    double flops = 2.0 * M * N * K, err = check();
    /* FP16 in and out: ~5e-4 for K = 1024; it grows slowly with K */
    LOG("%-12s | %8.2f %8.2f | %7.2f %7.2f %7.2f %7.2f | %8.1f | %6.1fx | %.2e %s\n",
        name, t->total, flops / (t->total * 1e6), t->packA, t->packB, t->hmx, t->unpack,
        t->hmx > 0 ? flops / (t->hmx * 1e6) : 0.0, ref_ms / t->total, err, hk_pass(err <= 4e-3));
}

int main(void)
{
    hk_log_open("output.txt");
    LOG("04-hmx-gemm: C[%d x %d] = A[%d x %d] * B[%d x %d], FP32 in/out, FP16 HMX\n",
        M, N, M, K, K, N);

    unsigned long long seed = 7;
    for (size_t i = 0; i < (size_t)M * K; i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        A[i] = ((int)(seed >> 40) - 8388608) / 8388608.0f;          /* [-1, 1) */
    }
    for (size_t i = 0; i < (size_t)K * N; i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        B[i] = ((int)(seed >> 40) - 8388608) / 8388608.0f;
    }

    size_t want = VA_BYTES + VB_BYTES + VC_BYTES + HK_BLK + 4 * HK_BLK;
    uint8_t *p = hk_hmx_open((unsigned)want);
    if (!p) { LOG("HMX setup failed (need %u bytes of VTCM)\n", (unsigned)want); hk_log_close(); return 1; }
    va = (uint16_t *)p;            p += VA_BYTES;
    vb = (uint16_t *)p;            p += VB_BYTES;
    vc = (uint16_t *)p;            p += VC_BYTES;
    bias = (uint32_t *)p;          p += HK_BLK;
    if (hk_hmx_selftest(p)) { LOG("HMX selftest FAILED\n"); hk_hmx_close(); hk_log_close(); return 1; }
    hk_bias_identity(bias);
    hk_pool_open(4);

    times t;
    unsigned long long t0, t1, t2, t3, t4;

    /* 0: scalar reference */
    t0 = ticks(); reference(); t1 = ticks();
    double ref_ms = MS(t1 - t0);
    LOG("\nstep         |  total ms  GFLOP/s | pack A  pack B     HMX  unpack | HMX GF/s | speedup | max err / max|C|\n");
    LOG("-------------+--------------------+--------------------------------+----------+---------+-----------------\n");
    memcpy(C, Cref, sizeof C);
    memset(&t, 0, sizeof t); t.total = ref_ms;
    report("0 scalar", &t, ref_ms);

    /* 1: HMX, scalar packing */
    memset(C, 0, sizeof C);
    t0 = ticks(); packA_scalar(); t1 = ticks(); packB_scalar(); t2 = ticks();
    hmx_all(); t3 = ticks(); unpackC_scalar(); t4 = ticks();
    t = (times){ MS(t1-t0), MS(t2-t1), MS(t3-t2), MS(t4-t3), MS(t4-t0) };
    report("1 HMX", &t, ref_ms);

    /* 2: HVX packing */
    memset(C, 0, sizeof C);
    t0 = ticks(); packA_rows(0, MT); t1 = ticks(); packB_hvx(); t2 = ticks();
    hmx_all(); t3 = ticks(); unpackC_rows(0, MT); t4 = ticks();
    t = (times){ MS(t1-t0), MS(t2-t1), MS(t3-t2), MS(t4-t3), MS(t4-t0) };
    report("2 +HVX", &t, ref_ms);

    /* 3: weights prepacked (B left in VTCM from step 2) */
    memset(C, 0, sizeof C);
    t0 = ticks(); packA_rows(0, MT); t1 = ticks();
    hmx_all(); t3 = ticks(); unpackC_rows(0, MT); t4 = ticks();
    t = (times){ MS(t1-t0), 0.0, MS(t3-t1), MS(t4-t3), MS(t4-t0) };
    report("3 +prepacked", &t, ref_ms);

    /* 4: A pack and C unpack on 4 HVX threads */
    memset(C, 0, sizeof C);
    t0 = ticks(); hk_pool_run(packA_task, NULL, 4); t1 = ticks();
    hmx_all(); t3 = ticks(); hk_pool_run(unpackC_task, NULL, 4); t4 = ticks();
    t = (times){ MS(t1-t0), 0.0, MS(t3-t1), MS(t4-t3), MS(t4-t0) };
    report("4 +threads", &t, ref_ms);

    LOG("\nGFLOP/s = 2 M N K / time.  'HMX GF/s' counts only the HMX phase.\n");
    LOG("Done (%d failures)\n", hk_failures);
    hk_pool_close();
    hk_hmx_close();
    hk_log_close();
    return hk_failures != 0;
}
