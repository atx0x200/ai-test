/*
 * 02-hvx-basics.c - lesson 2: the HVX techniques behind lessons 4 and 5,
 * one small, self-checking, timed lesson each.  Run on the cDSP:
 *
 *     make 02-hvx-basics-run
 *
 *  1  axpy: scalar vs. HVX IEEE-float (Vsf) vectors
 *  2  converts: FP32 <-> FP16 and the even/odd lane order HMX relies on
 *  3  partial vectors: vsetq + vmux instead of scalar head/tail loops
 *  4  reading back a line HVX just wrote (cheap on v75)
 *  5  lane broadcast: vsplat from a scalar vs. the vshuff tree
 *  6  reductions: argmax |x| with compares + vmux (pivot search)
 *  7  where data lives: DDR vs. VTCM, for HVX and for scalar code
 *  8  register pressure: runtime-sized vs. compile-time accumulators
 *  9  threads: one HVX unit vs. four
 *
 * Every lesson prints its result check and its time.  See GUIDE.md.
 */
#include "hexkit.h"

#define NBIG (1 << 20)                       /* 1M floats = 4 MB */
static float X[NBIG] __attribute__((aligned(128)));
static float Y[NBIG] __attribute__((aligned(128)));
static float Y2[NBIG] __attribute__((aligned(128)));

static void fill(float *p, int n, unsigned long long seed)
{
    for (int i = 0; i < n; i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        p[i] = ((int)(seed >> 40) - 8388608) / 8388608.0f;
    }
}

static int same(const float *a, const float *b, int n, float tol)
{
    for (int i = 0; i < n; i++) if (!(fabsf(a[i] - b[i]) <= tol)) return 0;
    return 1;
}

#define PASS(c) hk_pass(c)

/* ------------------------------------------------------------------ */
/* 1. axpy                                                             */
/* ------------------------------------------------------------------ */
static void axpy_scalar(float *y, const float *x, int n, float a)
{
    for (int i = 0; i < n; i++) y[i] += a * x[i];
}

/* Q6_Vsf_* are IEEE single-precision ops (v73+, -mhvx-ieee-fp).  The
 * older qf32 ops (Q6_Vqf32_*) keep an internal format and need a
 * Q6_Vsf_equals_Vqf32 at the end; Vsf is simpler and matches scalar. */
static void axpy_hvx(float *y, const float *x, int n, float a)
{
    HVX_Vector va = splat_f(a);
    for (int i = 0; i < n; i += 32)
        VEC(y + i) = Q6_Vsf_vadd_VsfVsf(VEC(y + i), Q6_Vsf_vmpy_VsfVsf(va, VEC(x + i)));
}

static void lesson1(void)
{
    fill(X, NBIG, 1); fill(Y, NBIG, 2); memcpy(Y2, Y, sizeof Y);
    unsigned long long t0 = ticks(); axpy_scalar(Y, X, NBIG, 0.5f);
    unsigned long long t1 = ticks(); axpy_hvx(Y2, X, NBIG, 0.5f);
    unsigned long long t2 = ticks();
    LOG("1 axpy, 1M floats in DDR: scalar %.2f ms, HVX %.2f ms (%.1fx)  %s\n",
        MS(t1 - t0), MS(t2 - t1), (double)(t1 - t0) / (t2 - t1), PASS(same(Y, Y2, NBIG, 1e-6f)));
}

/* ------------------------------------------------------------------ */
/* 2. converts and lane order                                           */
/* ------------------------------------------------------------------ */
static void lesson2(void)
{
    static float a[32] __attribute__((aligned(128))), b[32] __attribute__((aligned(128)));
    static uint16_t h[64] __attribute__((aligned(128)));
    static float lo[32] __attribute__((aligned(128))), hi[32] __attribute__((aligned(128)));
    for (int i = 0; i < 32; i++) { a[i] = i; b[i] = 100 + i; }
    /* two FP32 vectors -> one FP16 vector: a in the even halfwords, b odd */
    VEC(h) = Q6_Vhf_vcvt_VsfVsf(VEC(a), VEC(b));
    int ok = 1;
    for (int i = 0; i < 32; i++)
        ok &= f16_to_f32(h[2*i]) == a[i] && f16_to_f32(h[2*i + 1]) == b[i];
    /* and back: lo = even halfwords, hi = odd */
    HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(VEC(h));
    VEC(lo) = Q6_V_lo_W(w); VEC(hi) = Q6_V_hi_W(w);
    for (int i = 0; i < 32; i++) ok &= lo[i] == a[i] && hi[i] == b[i];
    LOG("2 vcvt(sf a, sf b) -> hf = [a0 b0 a1 b1 ...]: %g %g %g %g ...; "
        "vcvt(hf) -> lo=a, hi=b  %s\n", f16_to_f32(h[0]), f16_to_f32(h[1]),
        f16_to_f32(h[2]), f16_to_f32(h[3]), PASS(ok));
    LOG("  -> one convert turns two FP32 rows/columns into one HMX vector\n");
}

/* ------------------------------------------------------------------ */
/* 3. partial vectors                                                    */
/* ------------------------------------------------------------------ */
/* y[i] += a x[i] for i in [start, 32): Q6_Q_vsetq_R(bytes) is true for
 * the first `bytes` bytes, vmux keeps the old value there. */
static void lesson3(void)
{
    static float x[32] __attribute__((aligned(128))), y[32] __attribute__((aligned(128)));
    for (int i = 0; i < 32; i++) { x[i] = 1.0f; y[i] = i; }
    int start = 13;
    HVX_Vector yo = VEC(y);
    HVX_Vector yn = Q6_Vsf_vadd_VsfVsf(yo, Q6_Vsf_vmpy_VsfVsf(splat_f(10.0f), VEC(x)));
    VEC(y) = Q6_V_vmux_QVV(Q6_Q_vsetq_R(start * 4), yo, yn);
    int ok = 1;
    for (int i = 0; i < 32; i++) ok &= y[i] == (i < start ? i : i + 10);
    LOG("3 masked update of lanes >= %d: y[12]=%g y[13]=%g  %s\n", start, y[12], y[13], PASS(ok));
}

/* ------------------------------------------------------------------ */
/* 4. scalar-after-vector hazard                                         */
/* ------------------------------------------------------------------ */
static void lesson4(void)
{
    const int iters = 20000;
    volatile float sink = 0;
    HVX_Vector v = splat_f(1.0f);
    /* (a) vector store then scalar load of the SAME line */
    unsigned long long t0 = ticks();
    for (int i = 0; i < iters; i++) {
        VEC(Y + 32 * (i & 63)) = v;
        sink += Y[32 * (i & 63)];
    }
    /* (b) vector store, scalar load of a line HVX did not write */
    unsigned long long t1 = ticks();
    for (int i = 0; i < iters; i++) {
        VEC(Y + 32 * (i & 63)) = v;
        sink += X[32 * (i & 63)];
    }
    unsigned long long t2 = ticks();
    LOG("4 scalar load right after an HVX store: same line %.0f ns, other line %.0f ns per iteration\n",
        MS(t1 - t0) * 1e6 / iters, MS(t2 - t1) * 1e6 / iters);
    LOG("  -> on v75 reading back what HVX just wrote is cheap; no need to avoid it\n");
}

/* ------------------------------------------------------------------ */
/* 5. lane broadcast                                                    */
/* ------------------------------------------------------------------ */
static void lesson5(void)
{
    static HVX_Vector bc[32];
    const int reps = 4096;
    HVX_Vector acc = Q6_V_vzero();
    /* (a) scalar read of the lane (after HVX wrote it) + vsplat */
    unsigned long long t0 = ticks();
    for (int r = 0; r < reps; r++) {
        VEC(Y) = Q6_Vsf_vadd_VsfVsf(VEC(X), acc);        /* HVX produces 32 values */
        for (int k = 0; k < 32; k++) acc = Q6_Vsf_vadd_VsfVsf(acc, splat_f(Y[k]));
    }
    unsigned long long t1 = ticks();
    VEC(Y2) = acc;
    float ra = Y2[0];
    /* (b) the vshuff tree: all 32 broadcasts in 31 shuffles, no scalar */
    acc = Q6_V_vzero();
    for (int r = 0; r < reps; r++) {
        bcast32(Q6_Vsf_vadd_VsfVsf(VEC(X), acc), bc);
        for (int k = 0; k < 32; k++) acc = Q6_Vsf_vadd_VsfVsf(acc, bc[k]);
    }
    unsigned long long t2 = ticks();
    VEC(Y2) = acc;
    LOG("5 32 broadcasts of an HVX result: scalar+vsplat %.1f us, vshuff tree %.1f us  %s\n",
        MS(t1 - t0) * 1e3 / reps, MS(t2 - t1) * 1e3 / reps, PASS(ra == Y2[0] || fabsf(ra - Y2[0]) <= 1e-3f * fabsf(ra)));
    LOG("  -> equal speed; the tree just keeps everything in vector registers\n");
}

/* ------------------------------------------------------------------ */
/* 6. reductions: argmax |x|                                             */
/* ------------------------------------------------------------------ */
static void lesson6(void)
{
    fill(X, NBIG, 3);
    X[777777] = -5.0f;                          /* the answer */
    unsigned long long t0 = ticks();
    int ls = 0; float m = fabsf(X[0]);
    for (int i = 1; i < NBIG; i++) if (fabsf(X[i]) > m) { m = fabsf(X[i]); ls = i; }
    unsigned long long t1 = ticks();
    int lv = hvx_iamax(X, 0, NBIG);
    unsigned long long t2 = ticks();
    LOG("6 argmax|x| over 1M: scalar %.2f ms, HVX %.2f ms (%.1fx)  %s (index %d)\n",
        MS(t1 - t0), MS(t2 - t1), (double)(t1 - t0) / (t2 - t1), PASS(ls == lv && lv == 777777), lv);
}

/* ------------------------------------------------------------------ */
/* 7. DDR vs. VTCM                                                      */
/* ------------------------------------------------------------------ */
static void lesson7(void)
{
    const int n = NBIG / 2;                     /* 2 MB source + 2 MB destination */
    uint8_t *v = hk_vtcm_open(2 * n * 4);
    if (!v) { LOG("7 VTCM acquire failed, skipped\n"); return; }
    float *vx = (float *)v, *vy = vx + n;
    fill(X, n, 4);
    memcpy(vx, X, n * 4); memcpy(vy, Y, n * 4); memcpy(Y2, Y, n * 4);
    unsigned long long t0 = ticks(); axpy_hvx(Y2, X, n, 0.5f);
    unsigned long long t1 = ticks(); axpy_hvx(vy, vx, n, 0.5f);
    unsigned long long t2 = ticks();
    float s1 = 0, s2 = 0;
    for (int i = 0; i < n; i += 8) s1 += X[i];  /* scalar, every 8th float */
    unsigned long long t3 = ticks();
    for (int i = 0; i < n; i += 8) s2 += vx[i];
    unsigned long long t4 = ticks();
    LOG("7 HVX axpy 512K floats: DDR %.3f ms, VTCM %.3f ms (%.1fx)\n",
        MS(t1 - t0), MS(t2 - t1), (double)(t1 - t0) / (t2 - t1));
    LOG("  scalar reads 64K floats: DDR %.3f ms, VTCM %.3f ms (%.1fx slower)  %s\n",
        MS(t3 - t2), MS(t4 - t3), (double)(t4 - t3) / (t3 - t2), PASS(s1 == s2));
    LOG("  -> VTCM is for HVX/HMX; keep scalar loops off it\n");
    hk_vtcm_close();
}

/* ------------------------------------------------------------------ */
/* 8. register pressure                                                 */
/* ------------------------------------------------------------------ */
/* 4 dot products of length L at once, accumulator count runtime vs. constant */
static void dots_runtime(const float *x, const float *y, int nacc, int len, float *out)
{
    HVX_Vector acc[8];
    for (int a = 0; a < nacc; a++) acc[a] = Q6_V_vzero();
    for (int i = 0; i < len; i += 32)
        for (int a = 0; a < nacc; a++)
            acc[a] = Q6_Vsf_vadd_VsfVsf(acc[a], Q6_Vsf_vmpy_VsfVsf(VEC(x + i), VEC(y + a * len + i)));
    for (int a = 0; a < nacc; a++) VEC(out + 32 * a) = acc[a];
}

#define NACC 4
static void dots_const(const float *x, const float *y, int len, float *out)
{
    HVX_Vector acc[NACC];
#pragma clang loop unroll(full)
    for (int a = 0; a < NACC; a++) acc[a] = Q6_V_vzero();
    for (int i = 0; i < len; i += 32)
#pragma clang loop unroll(full)
        for (int a = 0; a < NACC; a++)
            acc[a] = Q6_Vsf_vadd_VsfVsf(acc[a], Q6_Vsf_vmpy_VsfVsf(VEC(x + i), VEC(y + a * len + i)));
#pragma clang loop unroll(full)
    for (int a = 0; a < NACC; a++) VEC(out + 32 * a) = acc[a];
}

static void lesson8(void)
{
    static float o1[32 * NACC] __attribute__((aligned(128))), o2[32 * NACC] __attribute__((aligned(128)));
    const int len = 4096, reps = 200;
    fill(X, len, 5); fill(Y, NACC * len, 6);
    volatile int nacc = NACC;                   /* "unknown at compile time" */
    unsigned long long t0 = ticks();
    for (int r = 0; r < reps; r++) dots_runtime(X, Y, nacc, len, o1);
    unsigned long long t1 = ticks();
    for (int r = 0; r < reps; r++) dots_const(X, Y, len, o2);
    unsigned long long t2 = ticks();
    LOG("8 4 dot products: accumulators sized at runtime %.1f us, at compile time %.1f us (%.1fx)  %s\n",
        MS(t1 - t0) * 1e3 / reps, MS(t2 - t1) * 1e3 / reps, (double)(t1 - t0) / (t2 - t1),
        PASS(same(o1, o2, 32 * NACC, 0)));
    LOG("  -> check the asm for vmem(r29...) (stack) inside hot loops\n");
}

/* ------------------------------------------------------------------ */
/* 9. threads                                                           */
/* ------------------------------------------------------------------ */
static void axpy_task(void *arg, int t, int nt)
{
    (void)arg;
    int lo, hi;
    hk_slice(NBIG, 32, t, nt, &lo, &hi);
    axpy_hvx(Y + lo, X + lo, hi - lo, 0.5f);
}

static void lesson9(void)
{
    fill(X, NBIG, 7); fill(Y, NBIG, 8);
    double ms[5] = { 0 };
    for (int nt = 1; nt <= 4; nt *= 2) {
        unsigned long long t0 = ticks();
        for (int r = 0; r < 4; r++) hk_pool_run(axpy_task, NULL, nt);
        ms[nt] = MS(ticks() - t0) / 4;
    }
    LOG("9 HVX axpy 1M floats (DDR): 1 thread %.2f ms, 2 threads %.2f ms, 4 threads %.2f ms\n",
        ms[1], ms[2], ms[4]);
}

int main(void)
{
    hk_log_open("output.txt");
    LOG("02-hvx-basics: 128-byte HVX on the v75 cDSP\n");
    hk_pool_open(4);
    lesson1(); lesson2(); lesson3(); lesson4(); lesson5();
    lesson6(); lesson7(); lesson8(); lesson9();
    hk_pool_close();
    LOG("Done (%d failures)\n", hk_failures);
    hk_log_close();
    return hk_failures != 0;
}
