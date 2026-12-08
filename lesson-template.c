/*
 * NN-short-name.c - lesson NN (or challenge NN): one line saying what it shows.
 *
 *     make NN-short-name-run
 *     make NN-short-name-run DEFS="-DN=..."       (list the compile-time options)
 *
 * Copy this file to start a new lesson; it builds and passes as it is
 * (`make lesson-template-run`).  Then register the lesson in three places:
 *   1. Makefile: add it to LESSONS and give it an ARCH_<name> line.
 *   2. GUIDE.md: a section with the MEASURED results table and take-aways.
 *   3. README.md: one row in the lesson table.
 *
 * Header contract (keep it): what the program does, the steps or variants
 * it compares, the data and how results are checked, and anything
 * v75-specific it relies on.
 *
 * Rules every lesson follows (AGENTS.md has the reasons):
 *   - Check every result against a scalar reference; count failures with
 *     hk_pass() and end with LOG("Done (%d failures)\n", hk_failures).
 *   - Prefer data whose exact answer is representable (small integers for
 *     FP16), so checks can be exact; otherwise state the tolerance and why.
 *   - Warm every buffer before timing; no LOG inside timed regions.
 *   - Time HMX up to a READ of its output.
 *   - Compile-time sizes for HVX kernels (runtime sizes spill to the stack).
 */
#include "hexkit.h"

#ifndef N
#define N (1 << 16)                 /* elements; multiple of 32 */
#endif
#if N % 32
#error "N must be a multiple of 32"
#endif

static float X[N] __attribute__((aligned(128)));
static float Y[N] __attribute__((aligned(128)));
static float Yref[N] __attribute__((aligned(128)));

/* ---- the scalar reference: the definition of "correct" ----------- */
static void ref_kernel(float *y, const float *x, float a)
{
    for (int i = 0; i < N; i++) y[i] = a * x[i] + 1.0f;
}

/* ---- the version under test ---------------------------------------- */
static void hvx_kernel(float *y, const float *x, float a)
{
    HVX_Vector va = splat_f(a), one = splat_f(1.0f);
    for (int i = 0; i < N; i += 32)
        VEC(y + i) = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(va, VEC(x + i)), one);
}

static int count_bad(const float *y, const float *ref, int n)
{
    int bad = 0;
    for (int i = 0; i < n; i++) bad += y[i] != ref[i];   /* exact for this data */
    return bad;
}

int main(void)
{
    hk_log_open("output.txt");
    LOG("lesson-template: N = %d\n", N);

    /* small integers: every result exact in FP32, so the check is exact */
    for (int i = 0; i < N; i++) X[i] = (float)((i * 7) % 33 - 16);
    memset(Y, 0, sizeof Y); memset(Yref, 0, sizeof Yref);      /* warm */

    unsigned long long t0 = ticks(); ref_kernel(Yref, X, 3.0f);
    unsigned long long t1 = ticks(); hvx_kernel(Y, X, 3.0f);
    unsigned long long t2 = ticks();
    int bad = count_bad(Y, Yref, N);
    LOG("scalar %.3f ms, HVX %.3f ms (%.1fx): %d of %d wrong  %s\n",
        MS(t1 - t0), MS(t2 - t1), (double)(t1 - t0) / (t2 - t1), bad, N, hk_pass(bad == 0));

#ifdef HEXKIT_HMX
    /* HMX lessons: always this bring-up, then the signed self-test. */
    uint8_t *vtcm = hk_hmx_open(64 * 1024);
    if (!vtcm) {
        LOG("HMX setup failed  %s\n", hk_pass(0));
    } else {
        LOG("HMX selftest  %s\n", hk_pass(hk_hmx_selftest(vtcm) == 0));
        /* ... HMX work goes here, inside hk_hmx_enter()/hk_hmx_exit(),
         *     loading the bias after every enter ... */
        hk_hmx_close();                 /* on every exit path */
    }
#endif

    LOG("Done (%d failures)\n", hk_failures);
    hk_log_close();
    return hk_failures != 0;
}
