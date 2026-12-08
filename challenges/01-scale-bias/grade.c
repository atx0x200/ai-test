/*
 * grade.c - grader for challenge 1, fused linear layer (hx_linear).
 *
 * THIS FILE IS PART OF THE GRADER: do not edit it.  Run with
 *     make grade-01                 (grades challenges/01-scale-bias/solution.c)
 *
 * Reference: FP64, computed here from the FP16-rounded inputs (HMX takes
 * FP16 inputs, so input rounding is not counted as solution error):
 *     ref = f( scale * sum_k r16(A) r16(B) + bias )
 * Per element, the error is normalized by
 *     tol = 2^-9 |ref| + 2^-12 mag,   mag = |scale| sum_k |r16(A) r16(B)| + |bias|
 * (FP16 output rounding is 2^-11 |ref|; the second term covers the
 * accumulator and the 20-bit scale/bias).  A test passes when every
 * element has |C - ref| <= tol, i.e. the reported "max err/tol" is <= 1.
 */
#include "../harness.h"

#define T 32

static float r16(float f) { return f16_to_f32(f32_to_f16(f)); }

typedef struct {
    int M, N, K, relu;
    gr_buf A, B, s, b, C;
} prob;

static int prob_alloc(prob *p, int M, int N, int K, int relu)
{
    p->M = M; p->N = N; p->K = K; p->relu = relu;
    return gr_alloc(&p->A, (size_t)M * K) | gr_alloc(&p->B, (size_t)K * N) |
           gr_alloc(&p->s, N) | gr_alloc(&p->b, N) | gr_alloc(&p->C, (size_t)M * N);
}
static void prob_free(prob *p)
{
    gr_free(&p->A); gr_free(&p->B); gr_free(&p->s); gr_free(&p->b); gr_free(&p->C);
}

/* how scales are drawn */
enum { S_POS, S_MIXED, S_DEQUANT };
static void gen_params(prob *p, int smode)
{
    for (int j = 0; j < p->N; j++) {
        float s;
        if (smode == S_POS)        s = gr_range(0.5, 2.0);
        else if (smode == S_DEQUANT) s = gr_range(1.0, 2.0) / 4096.0f;
        else {                     /* mixed sign, a few zeros, wide magnitudes */
            s = (float)ldexp(gr_range(1.0, 2.0), gr_int(-6, 2));
            if (gr_unif() < 0.5) s = -s;
            if (j % 7 == 3) s = 0.0f;
        }
        p->s.p[j] = s;
        p->b.p[j] = gr_range(-1.0, 1.0) * (smode == S_DEQUANT ? 4.0f : 1.0f);   /* |b/s| <= 2^15 */
    }
}
static void gen_unif(gr_buf *x, double lo, double hi) { for (size_t i = 0; i < x->n; i++) x->p[i] = gr_range(lo, hi); }
static void gen_ints(gr_buf *x, int lo, int hi)       { for (size_t i = 0; i < x->n; i++) x->p[i] = (float)gr_int(lo, hi); }

/* normalized error of one element */
static double elem_err(const prob *p, int i, int j)
{
    double acc = 0, mag = 0;
    for (int k = 0; k < p->K; k++) {
        double t = (double)r16(p->A.p[(size_t)i * p->K + k]) * r16(p->B.p[(size_t)k * p->N + j]);
        acc += t; mag += fabs(t);
    }
    double s = p->s.p[j], b = p->b.p[j];
    double ref = s * acc + b;
    if (p->relu && ref < 0) ref = 0;
    double tol = ldexp(fabs(ref), -9) + ldexp(fabs(s) * mag + fabs(b), -12);
    double got = p->C.p[(size_t)i * p->N + j];
    double d = fabs(got - ref);
    if (!(d == d)) return INFINITY;                       /* NaN */
    return d / (tol > 0 ? tol : 1e-30);
}

/* full check (or a fixed random sample of `samples` elements if > 0) */
static double check(const prob *p, int samples, int *worst_i, int *worst_j)
{
    double worst = 0;
    *worst_i = *worst_j = 0;
    if (samples <= 0) {
        for (int i = 0; i < p->M; i++)
            for (int j = 0; j < p->N; j++) {
                double e = elem_err(p, i, j);
                if (!(e <= worst)) { worst = e; *worst_i = i; *worst_j = j; }
            }
    } else {
        for (int n = 0; n < samples; n++) {
            int i = gr_int(0, p->M - 1), j = gr_int(0, p->N - 1);
            double e = elem_err(p, i, j);
            if (!(e <= worst)) { worst = e; *worst_i = i; *worst_j = j; }
        }
    }
    return worst;
}

/* call the solution, verifying it leaves inputs and guard zones alone */
static int call(prob *p, char *note, size_t nn)
{
    uint64_t hA = gr_hash(p->A.p, p->A.n * 4), hB = gr_hash(p->B.p, p->B.n * 4);
    uint64_t hs = gr_hash(p->s.p, p->N * 4), hb = gr_hash(p->b.p, p->N * 4);
    for (size_t i = 0; i < p->C.n; i++) p->C.p[i] = NAN;  /* nothing left over */
    int rc = hx_linear(p->A.p, p->B.p, p->s.p, p->b.p, p->C.p, p->M, p->N, p->K, p->relu);
    if (rc != HX_OK) { snprintf(note, nn, "hx_linear returned %d", rc); return 0; }
    if (gr_hash(p->A.p, p->A.n * 4) != hA || gr_hash(p->B.p, p->B.n * 4) != hB ||
        gr_hash(p->s.p, p->N * 4) != hs || gr_hash(p->b.p, p->N * 4) != hb) {
        snprintf(note, nn, "inputs were modified"); return 0;
    }
    if (!gr_guards_ok(&p->A) || !gr_guards_ok(&p->B) || !gr_guards_ok(&p->s) ||
        !gr_guards_ok(&p->b) || !gr_guards_ok(&p->C)) {
        snprintf(note, nn, "write outside a buffer"); return 0;
    }
    return 1;
}

static void test(const char *name, int M, int N, int K, int relu, int data, int smode)
{
    gr_result *r = gr_add("test", name);
    prob p;
    if (prob_alloc(&p, M, N, K, relu)) { snprintf(r->note, sizeof r->note, "grader out of memory"); return; }
    if (data == 0) { gen_unif(&p.A, -1, 1); gen_unif(&p.B, -1, 1); }
    else           { gen_ints(&p.A, -127, 127); gen_ints(&p.B, -127, 127); }
    gen_params(&p, smode);
    if (call(&p, r->note, sizeof r->note)) {
        int wi, wj;
        r->metric = check(&p, 0, &wi, &wj);
        r->pass = r->metric <= 1.0;
        if (!r->pass) snprintf(r->note, sizeof r->note, "worst at C[%d][%d] = %g", wi, wj, p.C.p[(size_t)wi * N + wj]);
    }
    LOG("  %-44s %s  max err/tol %.3g  %s\n", name, r->pass ? "PASS" : "FAIL", r->metric, r->note);
    prob_free(&p);
}

/* same A, B; two different scale/bias sets: catches stale bias state */
static void test_repeat(void)
{
    gr_result *r = gr_add("test", "repeated calls, new scale/bias");
    prob p;
    if (prob_alloc(&p, 64, 96, 128, 1)) { snprintf(r->note, sizeof r->note, "grader out of memory"); return; }
    gen_unif(&p.A, -1, 1); gen_unif(&p.B, -1, 1);
    double worst = 0;
    int ok = 1;
    for (int round = 0; round < 3 && ok; round++) {
        gen_params(&p, round == 1 ? S_POS : S_MIXED);
        p.relu = round != 2;
        ok = call(&p, r->note, sizeof r->note);
        if (ok) { int wi, wj; double e = check(&p, 0, &wi, &wj); if (!(e <= worst)) worst = e; }
    }
    r->metric = worst;
    r->pass = ok && worst <= 1.0;
    LOG("  %-44s %s  max err/tol %.3g  %s\n", r->name, r->pass ? "PASS" : "FAIL", r->metric, r->note);
    prob_free(&p);
}

static void test_einval(void)
{
    gr_result *r = gr_add("test", "rejects out-of-limit shapes");
    prob p;
    if (prob_alloc(&p, 64, 64, 64, 0)) { snprintf(r->note, sizeof r->note, "grader out of memory"); return; }
    gen_unif(&p.A, -1, 1); gen_unif(&p.B, -1, 1); gen_params(&p, S_POS);
    int r1 = hx_linear(p.A.p, p.B.p, p.s.p, p.b.p, p.C.p, 48, 64, 64, 0);      /* M % 32 */
    int r2 = hx_linear(p.A.p, p.B.p, p.s.p, p.b.p, p.C.p, 64, 64, 8192, 0);    /* K > 4096 */
    r->pass = r1 == HX_EINVAL && r2 == HX_EINVAL && gr_guards_ok(&p.C);
    if (!r->pass) snprintf(r->note, sizeof r->note, "got %d and %d, want %d", r1, r2, HX_EINVAL);
    LOG("  %-44s %s  %s\n", r->name, r->pass ? "PASS" : "FAIL", r->note);
    prob_free(&p);
}

static void perf(const char *name, int M, int N, int K)
{
    gr_result *r = gr_add("perf", name);
    prob p;
    if (prob_alloc(&p, M, N, K, 1)) { snprintf(r->note, sizeof r->note, "grader out of memory"); return; }
    gen_unif(&p.A, -1, 1); gen_unif(&p.B, -1, 1); gen_params(&p, S_MIXED);
    if (!call(&p, r->note, sizeof r->note)) goto out;                     /* warm-up */
    double ms[5];
    for (int n = 0; n < 5; n++) {
        unsigned long long t0 = ticks();
        int rc = hx_linear(p.A.p, p.B.p, p.s.p, p.b.p, p.C.p, M, N, K, 1);
        ms[n] = MS(ticks() - t0);
        if (rc != HX_OK) { snprintf(r->note, sizeof r->note, "hx_linear returned %d", rc); goto out; }
    }
    for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) if (ms[b] < ms[a]) { double t = ms[a]; ms[a] = ms[b]; ms[b] = t; }
    int wi, wj;
    double e = check(&p, 4096, &wi, &wj);                                 /* last call's output */
    r->metric = ms[2];                                                    /* median */
    r->gflops = 2.0 * M * N * K / (ms[2] * 1e6);
    r->pass = e <= 1.0;
    if (!r->pass) snprintf(r->note, sizeof r->note, "wrong results (err/tol %.3g)", e);
    LOG("  %-44s %s  median %.3f ms  %.1f GFLOP/s  %s\n", name, r->pass ? "ok" : "FAIL", ms[2], r->gflops, r->note);
out:
    prob_free(&p);
}

int main(void)
{
    hk_log_open("output.txt");
    unsigned long long seed = qurt_sysclock_get_hw_ticks();
    gr_srand(seed);
    LOG("grade-01: fused linear layer (hx_linear), seed %llu\n", seed);

    gr_result *ri = gr_add("test", "hx_init");
    int rc = hx_init();
    ri->pass = rc == HX_OK;
    if (!ri->pass) snprintf(ri->note, sizeof ri->note, "hx_init returned %d", rc);
    LOG("  %-44s %s  %s\n", "hx_init", ri->pass ? "PASS" : "FAIL", ri->note);

    if (ri->pass) {
        LOG("correctness\n");
        test("one tile 32x32x32, positive scales",      32,  32,  32, 0, 0, S_POS);
        test("64x64x64, positive scales",               64,  64,  64, 0, 0, S_POS);
        test("64x64x64, relu",                          64,  64,  64, 1, 0, S_POS);
        test("64x64x64, mixed-sign/zero scales",        64,  64,  64, 0, 0, S_MIXED);
        test("64x64x64, relu, mixed-sign/zero scales",  64,  64,  64, 1, 0, S_MIXED);
        test("rectangular 96x160x320, relu",            96, 160, 320, 1, 0, S_MIXED);
        test("K = 2048 (beyond one deep pair)",         32,  96, 2048, 1, 0, S_MIXED);
        test("int8-style dequant, sums > FP16 max",     64,  64, 1024, 0, 1, S_DEQUANT);
        test("int8-style dequant, relu",                64,  64, 1024, 1, 1, S_DEQUANT);
        test_repeat();
        test_einval();
        LOG("performance (median of 5, relu, after one warm-up call)\n");
        perf("1024 x 1024 x 1024",                    1024, 1024, 1024);
        perf("128 x 512 x 2048 (prefill-like)",        128,  512, 2048);
        perf("32 x 1024 x 1024 (small batch)",          32, 1024, 1024);
        hx_fini();
    }
    gr_health();
    LOG("  %-44s %s  %s\n", gr_results[gr_nresults - 1].name,
        gr_results[gr_nresults - 1].pass ? "PASS" : "FAIL", gr_results[gr_nresults - 1].note);

    gr_write_json("grade.json", "01-scale-bias", seed);
    int fails = 0;
    for (int i = 0; i < gr_nresults; i++) fails += !gr_results[i].pass;
    LOG("Done (%d failures)\n", fails);
    hk_log_close();
    return 0;
}
