/*
 * bias-probe.c - calibration probe (not a lesson): does the v75 store
 * Q6_mxmem_AR_after_hf apply the bias register as the V81 manual says?
 *
 *   out = round( shape(ACC + bi) * s + bo )          (manual fig. 11)
 *
 * Bias entry per output channel, 64 bits, split over two 128-byte vectors:
 *   word oc      : [15:0] scale FP16, [31:16] output bias FP16
 *   word 32 + oc : [3:0] scale extra mantissa, [7:4] out-bias extra,
 *                  [10:8] shape, [15:11] in-bias extra, [31:16] in bias FP16
 */
#include "hexkit.h"

#define T  HK_T
#define BH HK_BLK_H
static uint32_t *bias;
static uint16_t *act, *wgt, *out;
static float A[T * T], B[T * T], acc[T * T], got[T * T];

static void pack(void)
{
    for (int s = 0; s < T; s++)
        for (int k = 0; k < T; k++) {
            act[HK_AIDX(s, k)] = f32_to_f16(A[s * T + k]);
            wgt[HK_WIDX(s, k)] = f32_to_f16(B[s * T + k]);     /* B[ic][oc] */
        }
    for (int s = 0; s < T; s++)
        for (int oc = 0; oc < T; oc++) {
            float a = 0;
            for (int k = 0; k < T; k++) a += A[s * T + k] * B[k * T + oc];
            acc[s * T + oc] = a;                                 /* exact */
        }
}

static void entry(int oc, uint16_t s16, int sx, uint16_t bo16, int box, int shape, uint16_t bi16, int bix)
{
    bias[oc]     = (uint32_t)s16 | ((uint32_t)bo16 << 16);
    bias[T + oc] = (sx & 15) | ((box & 15) << 4) | ((shape & 7) << 8) | ((bix & 31) << 11) | ((uint32_t)bi16 << 16);
}

static void run(void)
{
    memset(out, 0xff, HK_BLK);
    hk_hmx_enter();
    Q6_bias_mxmem2_A(bias);
    Q6_mxclracc_hf();
    Q6_activation_hf_mxmem_RR((uint32_t)(uintptr_t)act, hk_act_rt(1));
    Q6_weight_hf_mxmem_RR((uint32_t)(uintptr_t)wgt, hk_wgt_rt(1));
    Q6_mxmem_AR_after_hf(out, hk_st_rt());
    hk_hmx_exit();
    for (int s = 0; s < T; s++)
        for (int oc = 0; oc < T; oc++) got[s * T + oc] = f16_to_f32(out[HK_AIDX(s, oc)]);
}

typedef float (*model_fn)(float acc, int oc);
static float r16(float f) { return f16_to_f32(f32_to_f16(f)); }

/* exact compare against r16(model); returns mismatches, prints first one */
static int cmp(const char *name, model_fn m)
{
    int bad = 0, first = -1;
    for (int i = 0; i < T * T; i++) {
        float e = r16(m(acc[i], i % T));
        if (!(got[i] == e)) { if (first < 0) first = i; bad++; }
    }
    if (bad)
        LOG("  %-34s %4d/1024 differ, e.g. acc=%g oc=%d got %g want %g\n", name, bad,
            acc[first], first % T, got[first], r16(m(acc[first], first % T)));
    else
        LOG("  %-34s matches exactly\n", name);
    return bad;
}

static unsigned long long seed = 5;
static void fill(float *p, int lo, int hi)
{
    for (int i = 0; i < T * T; i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        p[i] = (float)(lo + (int)((seed >> 33) % (unsigned)(hi - lo + 1)));
    }
}

static float m_id(float a, int oc)     { (void)oc; return a; }
static float m_x2(float a, int oc)     { (void)oc; return 2 * a; }
static float m_soc(float a, int oc)    { return a * (oc + 1) * 0.25f; }
static float m_boc(float a, int oc)    { return a + (oc - 16); }
static float m_bi(float a, int oc)     { (void)oc; return a + 5; }
static float m_all(float a, int oc)    { (void)oc; return (a + 5) * 0.5f + 1; }
static int   g_shape;
static float shapef(float x)
{
    switch (g_shape) {
    case 0: return x;               case 4: return -x;
    case 1: return fminf(x, 0);     case 5: return -fminf(x, 0);
    case 2: return fmaxf(x, 0);     case 6: return -fmaxf(x, 0);
    case 3: return fabsf(x);        default: return -fabsf(x);
    }
}
static float m_shape(float a, int oc)  { (void)oc; return shapef(a); }
static float g_scale;
static float m_scale(float a, int oc)  { (void)oc; return a * g_scale; }

int main(void)
{
    hk_log_open("output.txt");
    uint8_t *v = hk_hmx_open(64 * 1024);
    if (!v) { LOG("setup failed\n"); return 1; }
    bias = (uint32_t *)v;
    act = (uint16_t *)(v + HK_BLK); wgt = act + BH; out = wgt + BH;
    uint16_t one = f32_to_f16(1.0f), zero = 0;

    fill(A, -2, 2); fill(B, -2, 2); pack();

    LOG("small signed data (|acc| <= 128)\n");
    for (int oc = 0; oc < T; oc++) entry(oc, one, 0, zero, 0, 0, zero, 0);
    run(); cmp("identity", m_id);
    for (int oc = 0; oc < T; oc++) entry(oc, f32_to_f16(2.0f), 0, zero, 0, 0, zero, 0);
    run(); cmp("scale 2", m_x2);
    for (int oc = 0; oc < T; oc++) entry(oc, f32_to_f16((oc + 1) * 0.25f), 0, zero, 0, 0, zero, 0);
    run(); cmp("scale (oc+1)/4 per channel", m_soc);
    for (int oc = 0; oc < T; oc++) entry(oc, one, 0, f32_to_f16((float)(oc - 16)), 0, 0, zero, 0);
    run(); cmp("output bias oc-16 per channel", m_boc);
    for (int oc = 0; oc < T; oc++) entry(oc, one, 0, zero, 0, 0, f32_to_f16(5.0f), 0);
    run(); cmp("input bias 5", m_bi);
    for (int oc = 0; oc < T; oc++) entry(oc, f32_to_f16(0.5f), 0, one, 0, 0, f32_to_f16(5.0f), 0);
    run(); cmp("(acc+5)*0.5+1", m_all);
    for (g_shape = 0; g_shape < 8; g_shape++) {
        for (int oc = 0; oc < T; oc++) entry(oc, one, 0, zero, 0, g_shape, zero, 0);
        run();
        char nm[40]; snprintf(nm, sizeof nm, "shape %d", g_shape);
        cmp(nm, m_shape);
    }

    LOG("extra scale mantissa bits (scale = 1 + x/16384)\n");
    fill(A, -32, 32); fill(B, -32, 32); pack();       /* |acc| up to ~32k, fp16 spacing 8-16 */
    for (int x = 0; x < 16; x += 5) {
        for (int oc = 0; oc < T; oc++) entry(oc, one, x, zero, 0, 0, zero, 0);
        run();
        char nm[40];
        g_scale = 1.0f; snprintf(nm, sizeof nm, "x=%2d vs model scale 1", x);       cmp(nm, m_scale);
        g_scale = 1.0f + x / 16384.0f; snprintf(nm, sizeof nm, "x=%2d vs model 1+x/16384", x); cmp(nm, m_scale);
    }

    LOG("dynamic range: |acc| > 65504 (FP16 max)\n");
    fill(A, 48, 64); fill(B, 48, 64);                  /* same sign: |acc| ~ 100k */
    for (int s = 0; s < T; s += 2) for (int k = 0; k < T; k++) A[s * T + k] = -A[s * T + k];
    pack();
    float amax = 0; for (int i = 0; i < T * T; i++) amax = fmaxf(amax, fabsf(acc[i]));
    LOG("  max |acc| = %g\n", amax);
    for (int oc = 0; oc < T; oc++) entry(oc, one, 0, zero, 0, 0, zero, 0);
    run();
    int ninf = 0; for (int i = 0; i < T * T; i++) ninf += isinf(got[i]) || fabsf(got[i]) >= 65504;
    LOG("  scale 1: %d values saturated/inf\n", ninf);
    for (int i = 0; i < 4; i++) LOG("    acc %g -> got %g (0x%04x)\n", acc[i * 33], got[i * 33], out[HK_AIDX(i, i)]);
    { int nn = 0; for (int i = 0; i < T * T; i++) nn += isnan(got[i]); LOG("    NaN: %d\n", nn); }
    for (int oc = 0; oc < T; oc++) entry(oc, f32_to_f16(1.0f / 16), 0, zero, 0, 0, zero, 0);
    run();
    g_scale = 1.0f / 16; cmp("scale 1/16 inside HMX", m_scale);

    hk_hmx_close();
    LOG("Done\n");
    hk_log_close();
    return 0;
}
