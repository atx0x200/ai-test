/*
 * 03-hmx-tile.c - lesson 3: your first HMX programs, one concept per step.
 *
 *     make 03-hmx-tile-run
 *
 * Lesson 1 ended with a matmul cut into 32 x 32 x 32 tiles.  HMX does one
 * such tile per instruction pair.  This lesson drives it by hand, with
 * scalar packing so every byte is visible; lesson 4 makes it fast.
 *
 *   0  bring-up      VTCM -> HMX power vote -> HMX lock (hk_hmx_open)
 *   1  one tile      C(32x32) = A(32x32) B(32x32): layouts + 5 instructions
 *   2  K = 64        two ways: one "deep" instruction, or two pairs that
 *                    accumulate (the accumulator adds until mxclracc)
 *   3  2 x 2 tiles   C(64x64) = A(64x64) B(64x64): lesson 1's tiled loop
 *                    nest, with HMX in the middle
 *   4  async + rate  HMX instructions return at once; the core only waits
 *                    when it reads HMX output.  How to time it, and how
 *                    fast it is (K = 1024 per tile, deep).
 *
 * Test data is small integers in [-2, 2], so every exact answer is
 * representable in FP16 and the checks are exact: a mismatch is a bug,
 * never rounding.  Use SIGNED data in your own tests; see lesson notes in
 * GUIDE.md for the v75 convert that silently clamps negatives.
 *
 * The HMX words, mapped to C = A * B (row-major):
 *   spatial (s)          = row of A and C          (32 per tile)
 *   input channel (ic)   = k, the summed index     (32 per tile)
 *   output channel (oc)  = column of B and C       (32 per tile)
 *   activation crouton   = a 32x32 tile of A, 2 KB of FP16 in VTCM
 *   weight block         = a 32x32 tile of B, 2 KB of FP16 in VTCM
 *   accumulator          = the 32x32 tile of C being summed, inside HMX
 */
#include "hexkit.h"

#define T  HK_T                     /* 32 */
#define BH HK_BLK_H                 /* FP16 values per 2 KB block */

static uint32_t *bias;              /* VTCM regions, set up in main() */
static uint16_t *act, *wgt, *out;

#define CHECK(name, bad, total) do {                                          \
        LOG("   %s: %d of %d values wrong  %s\n", name, bad, total, (bad) ? "FAIL" : "ok"); \
        hk_failures += (bad) != 0;                                               \
    } while (0)

/* ------------------------------------------------------------------ */
/* Scalar helpers: layouts, reference, data                             */
/* ------------------------------------------------------------------ */
/* One 32x32 tile of a row-major matrix (leading dimension ld) into the
 * HMX layouts.  The index macros are the whole layout story:
 *   activation (s, ic):  HK_AIDX = (s/2)*64 + ic*2 + (s&1)
 *   weight    (ic, oc):  HK_WIDX = (ic/2)*64 + oc*2 + (ic&1)
 * i.e. each 128-byte vector holds two consecutive rows interleaved. */
static void pack_act(uint16_t *blk, const float *a, int ld)
{
    for (int s = 0; s < T; s++)
        for (int ic = 0; ic < T; ic++)
            blk[HK_AIDX(s, ic)] = f32_to_f16(a[s * ld + ic]);
}
static void pack_wgt(uint16_t *blk, const float *b, int ld)
{
    for (int ic = 0; ic < T; ic++)
        for (int oc = 0; oc < T; oc++)
            blk[HK_WIDX(ic, oc)] = f32_to_f16(b[ic * ld + oc]);
}
/* The result comes back in the activation layout: (s, oc). */
static void unpack_out(float *c, int ld, const uint16_t *blk)
{
    for (int s = 0; s < T; s++)
        for (int oc = 0; oc < T; oc++)
            c[s * ld + oc] = f16_to_f32(blk[HK_AIDX(s, oc)]);
}

static void ref_gemm(float *c, const float *a, const float *b, int m, int n, int k)
{
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float s = 0;
            for (int x = 0; x < k; x++) s += a[i * k + x] * b[x * n + j];
            c[i * n + j] = s;
        }
}

static int count_bad(const float *c, const float *ref, int n)
{
    int bad = 0;
    for (int i = 0; i < n; i++) bad += c[i] != ref[i];
    return bad;
}

static unsigned long long seed = 1;
static void fill_small(float *p, int n)          /* integers in [-2, 2] */
{
    for (int i = 0; i < n; i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        p[i] = (float)((int)((seed >> 33) % 5) - 2);
    }
}

#define ADDR(p) ((uint32_t)(uintptr_t)(p))   /* activation/weight take an address */

/* ------------------------------------------------------------------ */
/* 1. One tile                                                          */
/* ------------------------------------------------------------------ */
static void step1(void)
{
    static float a[T * T], b[T * T], c[T * T], ref[T * T];
    LOG("\n1 one tile: C(32x32) = A(32x32) * B(32x32)\n");
    fill_small(a, T * T); fill_small(b, T * T);
    ref_gemm(ref, a, b, T, T, T);

    LOG("   layout: A(s,ic) -> FP16 index  (0,0)->%d  (1,0)->%d  (0,1)->%d  (1,1)->%d  (2,0)->%d\n",
        HK_AIDX(0, 0), HK_AIDX(1, 0), HK_AIDX(0, 1), HK_AIDX(1, 1), HK_AIDX(2, 0));
    LOG("           rows 0 and 1 share the first 128-byte vector, interleaved\n");

    pack_act(act, a, T);
    pack_wgt(wgt, b, T);
    memset(out, 0xff, HK_BLK);              /* poison: a missing store shows up */

    hk_hmx_enter();                         /* HMX only inside this section   */
    Q6_bias_mxmem2_A(bias);                 /* output scale 1.0, no bias      */
    Q6_mxclracc_hf();                       /* acc = 0                        */
    Q6_activation_hf_mxmem_RR(ADDR(act), hk_act_rt(1));   /* load A tile      */
    Q6_weight_hf_mxmem_RR(ADDR(wgt), hk_wgt_rt(1));       /* load B, multiply */
    Q6_mxmem_AR_after_hf(out, hk_st_rt());  /* acc -> FP16 -> VTCM            */
    hk_hmx_exit();

    unpack_out(c, T, out);                  /* this read waits for HMX        */
    LOG("   C[0][0..3] = %g %g %g %g   (reference %g %g %g %g)\n",
        c[0], c[1], c[2], c[3], ref[0], ref[1], ref[2], ref[3]);
    CHECK("one tile", count_bad(c, ref, T * T), T * T);
}

/* ------------------------------------------------------------------ */
/* 2. K = 64: deep, or accumulate across pairs                          */
/* ------------------------------------------------------------------ */
static void step2(void)
{
    enum { K = 64 };
    static float a[T * K], b[K * T], c[T * T], ref[T * T];
    LOG("\n2 K = 64: C(32x32) = A(32x64) * B(64x32)\n");
    fill_small(a, T * K); fill_small(b, K * T);
    ref_gemm(ref, a, b, T, T, K);

    /* k 0..31 and 32..63 are two croutons and two weight blocks.  Deep mode
     * needs them CONTIGUOUS in VTCM: crouton 1 right after crouton 0. */
    pack_act(act,      a,      K);          /* A columns  0..31 */
    pack_act(act + BH, a + T,  K);          /* A columns 32..63 */
    pack_wgt(wgt,      b,         T);       /* B rows  0..31 */
    pack_wgt(wgt + BH, b + T * T, T);       /* B rows 32..63 */

    /* (a) one deep pair: up to 32 croutons (K = 1024) per instruction */
    memset(out, 0xff, HK_BLK);
    hk_hmx_enter();
    Q6_bias_mxmem2_A(bias);
    Q6_mxclracc_hf();
    Q6_activation_hf_mxmem_RR_deep(ADDR(act), hk_act_rt(2));  /* 2 croutons */
    Q6_weight_hf_mxmem_RR(ADDR(wgt), hk_wgt_rt(2));           /* 2 blocks   */
    Q6_mxmem_AR_after_hf(out, hk_st_rt());
    hk_hmx_exit();
    unpack_out(c, T, out);
    CHECK("(a) one deep pair, 2 croutons", count_bad(c, ref, T * T), T * T);

    /* (b) two ordinary pairs; nothing clears the accumulator in between */
    memset(out, 0xff, HK_BLK);
    hk_hmx_enter();
    Q6_bias_mxmem2_A(bias);
    Q6_mxclracc_hf();
    Q6_activation_hf_mxmem_RR(ADDR(act), hk_act_rt(1));
    Q6_weight_hf_mxmem_RR(ADDR(wgt), hk_wgt_rt(1));           /* acc  = k 0..31  */
    Q6_activation_hf_mxmem_RR(ADDR(act + BH), hk_act_rt(1));
    Q6_weight_hf_mxmem_RR(ADDR(wgt + BH), hk_wgt_rt(1));      /* acc += k 32..63 */
    Q6_mxmem_AR_after_hf(out, hk_st_rt());
    hk_hmx_exit();
    unpack_out(c, T, out);
    CHECK("(b) two pairs, accumulated", count_bad(c, ref, T * T), T * T);
    LOG("   -> deep covers K <= 1024 per pair; beyond that, issue more pairs before the store\n");
}

/* ------------------------------------------------------------------ */
/* 3. 2 x 2 output tiles: lesson 1's tiled loop nest on HMX             */
/* ------------------------------------------------------------------ */
static void step3(void)
{
    enum { M = 64, N = 64, K = 64, MT = M / T, NT = N / T, KT = K / T };
    static float a[M * K], b[K * N], c[M * N], ref[M * N];
    LOG("\n3 four tiles: C(64x64) = A(64x64) * B(64x64)\n");
    fill_small(a, M * K); fill_small(b, K * N);
    ref_gemm(ref, a, b, M, N, K);

    /* Croutons ordered [I][Kb] and weight blocks [J][Kb], so the Kb run
     * for one tile row / column is contiguous: one deep pair per C tile. */
    for (int I = 0; I < MT; I++)
        for (int Kb = 0; Kb < KT; Kb++)
            pack_act(act + (I * KT + Kb) * BH, a + (I * T) * K + Kb * T, K);
    for (int J = 0; J < NT; J++)
        for (int Kb = 0; Kb < KT; Kb++)
            pack_wgt(wgt + (J * KT + Kb) * BH, b + (Kb * T) * N + J * T, N);
    memset(out, 0xff, MT * NT * HK_BLK);

    hk_hmx_enter();
    Q6_bias_mxmem2_A(bias);
    for (int I = 0; I < MT; I++)                    /* same loops as lesson 1 c */
        for (int J = 0; J < NT; J++) {
            Q6_mxclracc_hf();
            Q6_activation_hf_mxmem_RR_deep(ADDR(act + I * KT * BH), hk_act_rt(KT));
            Q6_weight_hf_mxmem_RR(ADDR(wgt + J * KT * BH), hk_wgt_rt(KT));
            Q6_mxmem_AR_after_hf(out + (I * NT + J) * BH, hk_st_rt());
        }
    hk_hmx_exit();

    for (int I = 0; I < MT; I++)
        for (int J = 0; J < NT; J++)
            unpack_out(c + (I * T) * N + J * T, N, out + (I * NT + J) * BH);
    CHECK("2 x 2 tiles", count_bad(c, ref, M * N), M * N);
}

/* ------------------------------------------------------------------ */
/* 4. Asynchrony and throughput                                         */
/* ------------------------------------------------------------------ */
/* R tiles of 32x32 with K = 1024 each (one deep pair per tile).  Returns
 * the time until the issue loop finished and until the last result could
 * be read. */
enum { KT4 = 32, NOUT = 64 };
static uint16_t run_tiles(int R, double *issue_ms, double *done_ms)
{
    hk_hmx_enter();
    Q6_bias_mxmem2_A(bias);
    unsigned long long t0 = ticks();
    for (int r = 0; r < R; r++) {
        Q6_mxclracc_hf();
        Q6_activation_hf_mxmem_RR_deep(ADDR(act), hk_act_rt(KT4));
        Q6_weight_hf_mxmem_RR(ADDR(wgt), hk_wgt_rt(KT4));
        Q6_mxmem_AR_after_hf(out + (r % NOUT) * BH, hk_st_rt());
    }
    unsigned long long t1 = ticks();                /* all issued */
    volatile uint16_t *last = out + ((R - 1) % NOUT) * BH + BH - 1;
    uint16_t v = *last;                             /* waits for HMX */
    unsigned long long t2 = ticks();
    hk_hmx_exit();
    *issue_ms = MS(t1 - t0); *done_ms = MS(t2 - t0);
    return v;
}

static void step4(void)
{
    LOG("\n4 async + rate: tiles of 32x32, K = %d each (one deep pair per tile)\n", KT4 * T);
    /* Contents don't matter here; 0.5 * 0.5 summed 1024 times = 256 is easy to check. */
    for (int i = 0; i < KT4 * BH; i++) { act[i] = f32_to_f16(0.5f); wgt[i] = f32_to_f16(0.5f); }
    memset(out, 0, NOUT * HK_BLK);

    LOG("   tiles | issue loop done | last result read | TFLOP/s | check\n");
    static const int Rs[] = { 1, 4, 16, 64, 1024 };
    for (unsigned n = 0; n < sizeof Rs / sizeof Rs[0]; n++) {
        int R = Rs[n];
        double is, dn;
        uint16_t v = run_tiles(R, &is, &dn);
        double flops = 2.0 * T * T * (KT4 * T) * R;
        int bad = f16_to_f32(v) != 256.0f;
        hk_failures += bad;
        LOG("   %5d | %12.4f ms | %13.4f ms | %7.2f | %s\n", R, is, dn,
            flops / (dn * 1e9), bad ? "FAIL" : "ok");
    }
    LOG("   -> a short burst returns before HMX is done; a long stream is throttled\n");
    LOG("      to HMX's pace.  Either way, time HMX up to a read of its output.\n");
}

int main(void)
{
    hk_log_open("output.txt");
    LOG("03-hmx-tile: HMX by hand on the v75 cDSP\n");

    /* 0. Bring-up.  hk_hmx_open does, in this order (each one matters):
     *    a. HAP_compute_res_acquire  VTCM (this cDSP: "autonomous
     *       preemption", so acquire hands out VTCM only)
     *    b. HAP_power_set            clocks up and HMX POWERED ON.  Skip it
     *       and HMX instructions never complete: the core hangs on the first
     *       read of their output and the cDSP needs a reboot.
     *    c. HAP_compute_res_hmx_lock3  locks HMX and returns the mutex that
     *       hk_hmx_enter/exit take.  State such as the bias can be lost
     *       outside it, so every section starts by loading the bias.
     * hk_hmx_close undoes it in reverse.  The log shows each step. */
    LOG("\n0 bring-up\n");
    uint8_t *v = hk_hmx_open(512 * 1024);
    if (!v) { LOG("HMX setup failed\n"); hk_log_close(); return 1; }
    bias = (uint32_t *)v;                   /* 256 B used, 2 KB slot     */
    act  = (uint16_t *)(v + HK_BLK);        /* 32 croutons      = 64 KB  */
    wgt  = act + 32 * BH;                   /* 32 weight blocks = 64 KB  */
    out  = wgt + 32 * BH;                   /* 64 result tiles  = 128 KB */
    hk_bias_identity(bias);

    step1();
    step2();
    step3();
    step4();

    hk_hmx_close();
    LOG("\nDone (%d failures)\n", hk_failures);
    hk_log_close();
    return hk_failures != 0;
}
