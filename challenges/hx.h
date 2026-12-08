/*
 * hx.h - the library that the challenges build, one function per challenge.
 *
 * THIS FILE IS PART OF THE GRADER: do not edit it. Solutions implement these
 * functions; the graders call them. All functions run on the cDSP.
 *
 * Conventions
 *   - Matrices are row-major FP32 in DDR, 128-byte aligned, densely packed
 *     (leading dimension = number of columns).
 *   - Return HX_OK (0) on success or a negative HX_E* code. A function that
 *     is not implemented yet returns HX_ENOTIMPL.
 *   - hx_init() is called once before any other hx_ function and
 *     hx_fini() once at the end. Everything hx_init acquires (VTCM, HMX
 *     power and lock, threads) must be released by hx_fini: the grader
 *     checks that HMX can be opened again afterwards.
 */
#ifndef HX_H
#define HX_H

#define HX_OK          0
#define HX_ENOTIMPL  (-1)
#define HX_EINVAL    (-2)       /* arguments outside the documented limits */
#define HX_ENORES    (-3)       /* VTCM / HMX / thread resources unavailable */

int  hx_init(void);
void hx_fini(void);

/* ------------------------------------------------------------------ */
/* Challenge 1: fused linear layer (challenges/01-scale-bias/README.md) */
/*                                                                      */
/*   C[i][j] = f( scale[j] * sum_k A[i][k] * B[k][j] + bias[j] )         */
/*   f(x) = x if relu == 0, max(x, 0) if relu == 1                      */
/*                                                                      */
/*   A: M x K, B: K x N, C: M x N; scale, bias: N values.               */
/*   Limits: M, N, K multiples of 32; 32 <= M, N <= 1024;               */
/*   32 <= K <= 4096; M*K + K*N <= 2^21 (A and B fit in VTCM as FP16;   */
/*   challenge 4 removes this); |A|, |B| <= 1024; scale[j] = 0 or       */
/*   2^-12 <= |scale[j]| <= 2^8; |bias[j]| <= 64; every exact result    */
/*   |C| < 32768; if relu == 1, |bias[j] / scale[j]| <= 2^15 for every  */
/*   nonzero scale.  The partial sums themselves may exceed the FP16    */
/*   range.  Return HX_EINVAL for shapes outside these limits.          */
/* ------------------------------------------------------------------ */
int hx_linear(const float *A, const float *B, const float *scale, const float *bias,
              float *C, int M, int N, int K, int relu);

#endif /* HX_H */
