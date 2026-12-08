/*
 * 01-scalar-gemm.c - lesson 1: C = A * B in plain C, and the loop nest
 * that HMX implements in hardware.
 *
 *     make 01-scalar-gemm-run          on the cDSP scalar core
 *     make 01-scalar-gemm-arm-run      the same source on the ARM (gcc -O2)
 *     ... DEFS=-DN=1024                other size (multiple of 32)
 *
 * A, B, C are N x N, row-major FP32. Four versions, each checked against
 * the first correct-order one:
 *
 *   a  i-j-k   textbook dot products; walks B down a column (stride N)
 *   b  i-k-j   same arithmetic, inner loop walks rows of B and C
 *   c  tiled   b, cut into 32 x 32 x 32 tiles. The body of the three tile
 *              loops (32 x 32 x 32 = 32768 multiply-adds) is exactly what
 *              ONE HMX activation/weight instruction pair does (lesson 3),
 *              and the Kb loop is what HMX's "deep" mode folds in.
 *   d  FP16    b with A and B rounded to FP16 first: the input precision
 *              HMX works at, so you see its accuracy cost before using it.
 *
 * Built without -mhvx (see the Makefile), so this is the scalar core only.
 */
#include "hexkit.h"

#ifndef N
#define N 512
#endif
#define T 32                        /* HMX tile edge */
#if N % T
#error "N must be a multiple of 32"
#endif

static float A[N][N], B[N][N], C[N][N], Cref[N][N];

static void gemm_ijk(void)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            for (int k = 0; k < N; k++)
                s += A[i][k] * B[k][j];         /* B[k][j]: N floats apart */
            C[i][j] = s;
        }
}

static void gemm_ikj(float c[N][N], float a[N][N], float b[N][N])
{
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) c[i][j] = 0.0f;
        for (int k = 0; k < N; k++) {
            float aik = a[i][k];
            for (int j = 0; j < N; j++)
                c[i][j] += aik * b[k][j];       /* contiguous in j */
        }
    }
}

/* The HMX-shaped loop nest.  Rename the indices the way HMX does:
 *   i -> "spatial"        (rows of A and C)
 *   k -> "input channel"  (the summed dimension)
 *   j -> "output channel" (columns of B and C)
 * and a 32x32 tile of A is an "activation crouton", a 32x32 tile of B a
 * "weight block", a 32x32 tile of C the accumulator. */
static void gemm_tiled(void)
{
    for (int I = 0; I < N; I += T)                  /* C tile row      */
        for (int J = 0; J < N; J += T) {            /* C tile column   */
            float acc[T][T] = { { 0 } };            /* mxclracc        */
            for (int Kb = 0; Kb < N; Kb += T)       /* "deep": up to 32 Kb per HMX instruction */
                /* ---- one HMX activation + weight pair does this ---- */
                for (int i = 0; i < T; i++)
                    for (int k = 0; k < T; k++) {
                        float aik = A[I + i][Kb + k];
                        for (int j = 0; j < T; j++)
                            acc[i][j] += aik * B[Kb + k][J + j];
                    }
                /* ---------------------------------------------------- */
            for (int i = 0; i < T; i++)             /* store the tile  */
                for (int j = 0; j < T; j++)
                    C[I + i][J + j] = acc[i][j];
        }
}

static float A16[N][N], B16[N][N];
static void round_inputs_fp16(void)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            A16[i][j] = f16_to_f32(f32_to_f16(A[i][j]));
            B16[i][j] = f16_to_f32(f32_to_f16(B[i][j]));
        }
}

/* max |C - Cref| / max |Cref| */
static double rel_err(void)
{
    double md = 0, mr = 0;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            double d = fabs((double)C[i][j] - Cref[i][j]);
            if (!(d <= md)) md = d;                 /* NaN counts as a failure */
            if (fabs(Cref[i][j]) > mr) mr = fabs(Cref[i][j]);
        }
    return md / mr;
}

static double gflops(double ms) { return 2.0 * N * N * N / (ms * 1e6); }

int main(void)
{
    hk_log_open("output.txt");
#ifdef __hexagon__
    LOG("01-scalar-gemm on the cDSP scalar core, N = %d\n", N);
#else
    LOG("01-scalar-gemm on the ARM (gcc -O2), N = %d\n", N);
#endif
    unsigned long long seed = 7;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            A[i][j] = ((int)(seed >> 40) - 8388608) / 8388608.0f;   /* [-1, 1) */
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            B[i][j] = ((int)(seed >> 40) - 8388608) / 8388608.0f;
        }

    /* touch the outputs once so no timed loop pays first-touch page faults */
    memset(C, 0, sizeof C); memset(Cref, 0, sizeof Cref);
    unsigned long long t0, t1;
    LOG("\nversion       |  time ms  GFLOP/s | max err / max|C|\n");
    LOG("---------------+-------------------+-----------------\n");

    t0 = ticks(); gemm_ikj(Cref, A, B); t1 = ticks();      /* the reference */
    double ms_b = MS(t1 - t0);

    t0 = ticks(); gemm_ijk(); t1 = ticks();
    { double e = rel_err();
      LOG("a i-j-k        | %8.1f %8.3f | %.1e %s\n", MS(t1 - t0), gflops(MS(t1 - t0)), e, hk_pass(e <= 1e-6)); }
    LOG("b i-k-j        | %8.1f %8.3f | (reference)\n", ms_b, gflops(ms_b));

    memset(C, 0, sizeof C);
    t0 = ticks(); gemm_tiled(); t1 = ticks();
    { double e = rel_err();
      LOG("c tiled 32^3   | %8.1f %8.3f | %.1e %s\n", MS(t1 - t0), gflops(MS(t1 - t0)), e, hk_pass(e <= 1e-6)); }

    round_inputs_fp16();
    t0 = ticks(); gemm_ikj(C, A16, B16); t1 = ticks();
    { double e = rel_err();
      LOG("d FP16 inputs  | %8.1f %8.3f | %.1e %s\n", MS(t1 - t0), gflops(MS(t1 - t0)), e, hk_pass(e <= 1e-3)); }

    LOG("\na-c do the same float operations in the same order, so the error is 0.\n");
    LOG("d is the price of FP16 inputs alone (HMX also rounds its output to FP16).\n");
    LOG("Done (%d failures)\n", hk_failures);
    hk_log_close();
    return hk_failures != 0;
}
