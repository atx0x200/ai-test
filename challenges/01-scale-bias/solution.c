/*
 * solution.c - YOUR solution to challenge 1 (fused linear layer).
 *
 * Read README.md in this directory first: it is the specification.
 * Grade it with:   make grade-01
 *
 * You may change anything in this file. Don't edit hx.h, harness.h or
 * grade.c: they are the grader, and the scorecard records their checksums.
 *
 * The starting point below already does the resource handling correctly
 * (hexkit.h's bring-up, in hx_init/hx_fini). hx_linear is yours.
 */
#include "hexkit.h"
#include "hx.h"

#define VTCM_BYTES (7u << 20)       /* 7 MB of the 8 MB */
static uint8_t *vtcm;

int hx_init(void)
{
    vtcm = hk_hmx_open(VTCM_BYTES);         /* VTCM -> HMX power -> lock3 */
    if (!vtcm) return HX_ENORES;
    if (hk_hmx_selftest(vtcm)) { hk_hmx_close(); vtcm = NULL; return HX_ENORES; }
    return HX_OK;
}

void hx_fini(void)
{
    if (vtcm) hk_hmx_close();
    vtcm = NULL;
}

int hx_linear(const float *A, const float *B, const float *scale, const float *bias,
              float *C, int M, int N, int K, int relu)
{
    (void)A; (void)B; (void)scale; (void)bias; (void)C; (void)M; (void)N; (void)K; (void)relu;
    return HX_ENOTIMPL;
}
