/*
 * 05-clinpack-ir.c - lesson 5 reference: LINPACK (clinpack) with mixed-precision iterative refinement.
 *
 * Derived from the Netlib C translation of LINPACK (linpackc.new: Bonnie Toy
 * 5/88, Will Menninger 10/93, Jack Dongarra 2/94). Kept from it: matgen,
 * gefa/gesl (Gaussian elimination with partial pivoting, column-major
 * a[lda*j+i]), the rolled axpy/scal/idamax BLAS, and the LINPACK op count.
 *
 * What this adds (the HPL-MxP recipe):
 *   1. factor A in LOW precision (float here; FP16 on HMX later)  - O(n^3)
 *   2. x = solve(LU, b) in low precision
 *   3. repeat:  r = b - A x       in DOUBLE, using the original A  - O(n^2)
 *               d = solve(LU, r)  in low precision
 *               x = x + d         in DOUBLE
 *      until the HPL scaled residual  ||Ax-b|| / (eps (||A|| ||x|| + ||b||) n)
 *      is below 16 (eps = DBL_EPSILON/2, infinity norms).
 * For comparison it also runs the original all-double dgefa/dgesl.
 *
 * GFLOP/s always uses the LINPACK count 2/3 n^3 + 2 n^2, whatever precision
 * did the work.
 *
 * Build and run on the cDSP:  make 05-clinpack-ir-run
 * Build and run on the ARM:   make 05-clinpack-ir-arm-run
 * Other sizes:                make ... DEFS=-DN=500
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#ifndef N
#define N 1024                  /* order of the system (multiple of 32 for HMX later) */
#endif
#define LDA N
#define MAX_ITER 50             /* refinement iteration limit */
#define HPL_THRESHOLD 16.0

#ifdef __hexagon__
#include <qurt.h>
#define FARF_HIGH 1
#include <HAP_farf.h>
static unsigned long long ticks(void) { return qurt_sysclock_get_hw_ticks(); }
#define MS(t) ((double)(t) / 19200.0)           /* 19.2 MHz hw tick counter */
#define FARF_LOG(...) FARF(HIGH, __VA_ARGS__)
#else
#include <time.h>
static unsigned long long ticks(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}
#define MS(t) ((double)(t) / 1e6)
#define FARF_LOG(...) do { } while (0)
#endif

static FILE *logf_;
#define LOG(...) do {                                                \
        FARF_LOG(__VA_ARGS__);                                       \
        if (logf_) { fprintf(logf_, __VA_ARGS__); fflush(logf_); }   \
    } while (0)

/* ---------------------------------------------------------------------------
 * clinpack kernels, instantiated for float (prefix s) and double (prefix d).
 * Bodies are the ROLLED versions from linpackc.new, unit stride only.
 * ------------------------------------------------------------------------- */
#define LINPACK_KERNELS(P, REAL)                                              \
static void P##axpy(int n, REAL da, const REAL *dx, REAL *dy)                 \
{                                                                             \
    if (n <= 0 || da == (REAL)0) return;                                      \
    for (int i = 0; i < n; i++) dy[i] = dy[i] + da * dx[i];                   \
}                                                                             \
static void P##scal(int n, REAL da, REAL *dx)                                 \
{                                                                             \
    for (int i = 0; i < n; i++) dx[i] = da * dx[i];                           \
}                                                                             \
static int i##P##amax(int n, const REAL *dx)                                  \
{                                                                             \
    if (n < 1) return -1;                                                     \
    int itemp = 0;                                                            \
    REAL dmax = (REAL)fabs((double)dx[0]);                                    \
    for (int i = 1; i < n; i++)                                               \
        if ((REAL)fabs((double)dx[i]) > dmax) {                               \
            itemp = i; dmax = (REAL)fabs((double)dx[i]);                      \
        }                                                                     \
    return itemp;                                                             \
}                                                                             \
/* LU with partial pivoting; a = L*U, multipliers stored negated (LINPACK) */ \
static void P##gefa(REAL *a, int lda, int n, int *ipvt, int *info)            \
{                                                                             \
    *info = 0;                                                                \
    for (int k = 0; k < n - 1; k++) {                                         \
        int l = i##P##amax(n - k, &a[lda*k + k]) + k;                         \
        ipvt[k] = l;                                                          \
        if (a[lda*k + l] == (REAL)0) { *info = k; continue; }                 \
        if (l != k) {                                                         \
            REAL t = a[lda*k + l]; a[lda*k + l] = a[lda*k + k];               \
            a[lda*k + k] = t;                                                 \
        }                                                                     \
        P##scal(n - (k+1), (REAL)-1 / a[lda*k + k], &a[lda*k + k + 1]);       \
        for (int j = k + 1; j < n; j++) {                                     \
            REAL t = a[lda*j + l];                                            \
            if (l != k) { a[lda*j + l] = a[lda*j + k]; a[lda*j + k] = t; }    \
            P##axpy(n - (k+1), t, &a[lda*k + k + 1], &a[lda*j + k + 1]);      \
        }                                                                     \
    }                                                                         \
    ipvt[n-1] = n - 1;                                                        \
    if (a[lda*(n-1) + (n-1)] == (REAL)0) *info = n - 1;                       \
}                                                                             \
/* solve a*x = b (job = 0 of dgesl) */                                        \
static void P##gesl(const REAL *a, int lda, int n, const int *ipvt, REAL *b)  \
{                                                                             \
    for (int k = 0; k < n - 1; k++) {                                         \
        int l = ipvt[k];                                                      \
        REAL t = b[l];                                                        \
        if (l != k) { b[l] = b[k]; b[k] = t; }                                \
        P##axpy(n - (k+1), t, &a[lda*k + k + 1], &b[k + 1]);                  \
    }                                                                         \
    for (int kb = 0; kb < n; kb++) {                                          \
        int k = n - (kb + 1);                                                 \
        b[k] = b[k] / a[lda*k + k];                                           \
        P##axpy(k, -b[k], &a[lda*k], &b[0]);                                  \
    }                                                                         \
}

LINPACK_KERNELS(s, float)
LINPACK_KERNELS(d, double)

/* clinpack's matrix generator: uniform values in [-2, 2), b = row sums so
 * the exact solution is all ones. Returns max |a| like the original.
 * clinpack's LCG (init = 3125*init mod 65536) has period 16384, so for
 * n*n > 16384 columns repeat and A is singular (at n = 1024 every 16th
 * column is identical). Use a 64-bit LCG (Knuth MMIX constants, as HPL
 * uses a 64-bit LCG) and keep the top 16 bits, same value grid as before. */
static double matgen(double *a, int lda, int n, double *b)
{
    unsigned long long seed = 1325;
    double norma = 0.0;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            int init = (int)(seed >> 48);                 /* 0 .. 65535 */
            a[lda*j + i] = (init - 32768.0) / 16384.0;
            if (a[lda*j + i] > norma) norma = a[lda*j + i];
        }
    for (int i = 0; i < n; i++) b[i] = 0.0;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) b[i] += a[lda*j + i];
    return norma;
}

/* r = b - A x, all double, column-major (axpy over columns) */
static void residual(const double *a, int lda, int n, const double *x,
                     const double *b, double *r)
{
    memcpy(r, b, n * sizeof *r);
    for (int j = 0; j < n; j++) daxpy(n, -x[j], &a[lda*j], r);
}

static double norm_inf_vec(const double *v, int n)
{
    double m = 0.0;
    for (int i = 0; i < n; i++) if (fabs(v[i]) > m) m = fabs(v[i]);
    return m;
}

static double norm_inf_mat(const double *a, int lda, int n)  /* max row sum */
{
    double m = 0.0;
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int j = 0; j < n; j++) s += fabs(a[lda*j + i]);
        if (s > m) m = s;
    }
    return m;
}

/* HPL scaled residual; passes if < 16 */
static double hpl_resid(double rn, double an, double xn, double bn, int n)
{
    return rn / ((DBL_EPSILON / 2) * (an * xn + bn) * n);
}

static double max_err_from_ones(const double *x, int n)
{
    double m = 0.0;
    for (int i = 0; i < n; i++) if (fabs(x[i] - 1.0) > m) m = fabs(x[i] - 1.0);
    return m;
}

static double A[N * LDA];        /* original matrix, kept for residuals (8 MB) */
static union {                   /* factor storage, reused by both runs (8 MB) */
    double d[N * LDA];
    float  s[N * LDA];
} LU;
static double b[N], x[N], r[N];
static float  fv[N];
static int    ipvt[N];
static int    failures;            /* failed checks; see the Done line */

int main(void)
{
    const double ops = 2.0 * N * N * N / 3.0 + 2.0 * N * N;
    int info;

    logf_ = fopen("output.txt", "w");
    LOG("05-clinpack-ir: n = %d, LU in float, refinement in double\n", N);

    matgen(A, LDA, N, b);
    const double an = norm_inf_mat(A, LDA, N), bn = norm_inf_vec(b, N);

    /* ---- reference: original all-double LINPACK ------------------------- */
    memcpy(LU.d, A, sizeof A);
    memcpy(x, b, sizeof b);
    unsigned long long t0 = ticks();
    dgefa(LU.d, LDA, N, ipvt, &info);
    unsigned long long t1 = ticks();
    dgesl(LU.d, LDA, N, ipvt, x);
    unsigned long long t2 = ticks();
    residual(A, LDA, N, x, b, r);
    double rn = norm_inf_vec(r, N), xn = norm_inf_vec(x, N);
    double tdp = MS(t2 - t0);
    LOG("double  : dgefa %9.1f ms  dgesl %7.1f ms  total %9.1f ms  %7.3f GFLOP/s  info=%d\n",
        MS(t1 - t0), MS(t2 - t1), tdp, ops / (tdp * 1e6), info);
    LOG("double  : HPL resid %.4f (%s)  max|x-1| %.3e\n",
        hpl_resid(rn, an, xn, bn, N),
        hpl_resid(rn, an, xn, bn, N) < HPL_THRESHOLD ? "PASS" : "FAIL",
        max_err_from_ones(x, N));
    failures += !(hpl_resid(rn, an, xn, bn, N) < HPL_THRESHOLD);

    /* ---- mixed precision: float LU + double iterative refinement -------- */
    t0 = ticks();
    for (int i = 0; i < N * LDA; i++) LU.s[i] = (float)A[i];
    unsigned long long tc = ticks();
    sgefa(LU.s, LDA, N, ipvt, &info);
    t1 = ticks();
    for (int i = 0; i < N; i++) fv[i] = (float)b[i];
    sgesl(LU.s, LDA, N, ipvt, fv);
    for (int i = 0; i < N; i++) x[i] = fv[i];

    int it;
    double res = 0.0;
    unsigned long long t_res = 0, t_sol = 0;
    for (it = 0; it <= MAX_ITER; it++) {
        unsigned long long ta = ticks();
        residual(A, LDA, N, x, b, r);
        unsigned long long tb = ticks();
        t_res += tb - ta;
        rn = norm_inf_vec(r, N);
        xn = norm_inf_vec(x, N);
        res = hpl_resid(rn, an, xn, bn, N);
        LOG("  iter %2d: ||r|| %.3e  HPL resid %.4g\n", it, rn, res);
        if (res < HPL_THRESHOLD || it == MAX_ITER) break;
        for (int i = 0; i < N; i++) fv[i] = (float)r[i];
        sgesl(LU.s, LDA, N, ipvt, fv);
        for (int i = 0; i < N; i++) x[i] += fv[i];
        t_sol += ticks() - tb;
    }
    t2 = ticks();
    double tmp = MS(t2 - t0);
    LOG("mixed   : convert %7.1f ms  sgefa %9.1f ms  solve+refine %7.1f ms "
        "(residuals %.1f, solves %.1f)\n",
        MS(tc - t0), MS(t1 - tc), MS(t2 - t1), MS(t_res), MS(t_sol));
    LOG("mixed   : total %9.1f ms  %7.3f GFLOP/s  info=%d  %d refinement steps\n",
        tmp, ops / (tmp * 1e6), info, it);
    LOG("mixed   : HPL resid %.4f (%s)  max|x-1| %.3e\n", res,
        res < HPL_THRESHOLD ? "PASS" : "FAIL", max_err_from_ones(x, N));
    failures += !(res < HPL_THRESHOLD);
    LOG("speedup over double: %.2fx\n", tdp / tmp);
    LOG("Done (%d failures)\n", failures);

    if (logf_) fclose(logf_);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
