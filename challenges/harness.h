/*
 * harness.h - shared pieces of the challenge graders (cDSP side).
 *
 * THIS FILE IS PART OF THE GRADER: do not edit it.
 *
 * A grader is a main() that calls a solution through hx.h, checks every
 * result against an FP64 reference that it computes itself, times the
 * calls, and writes grade.json, which challenges/grade.py turns into a
 * scorecard.
 */
#ifndef HARNESS_H
#define HARNESS_H

#include "../hexkit.h"
#include "hx.h"

/* ------------------------------------------------------------------ */
/* Data: a 64-bit LCG seeded at run time, so answers can't be baked in  */
/* ------------------------------------------------------------------ */
static unsigned long long gr_seed;
static inline void gr_srand(unsigned long long s) { gr_seed = s * 2654435761ull + 1; }
static inline double gr_unif(void)                      /* [0, 1) */
{
    gr_seed = gr_seed * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(gr_seed >> 11) * (1.0 / 9007199254740992.0);
}
static inline float gr_range(double lo, double hi) { return (float)(lo + (hi - lo) * gr_unif()); }
static inline int gr_int(int lo, int hi) { return lo + (int)(gr_unif() * (hi - lo + 1)); }

/* ------------------------------------------------------------------ */
/* Buffers with guard zones: 128-byte aligned, 256 canary bytes before  */
/* and after, so out-of-bounds writes are caught.                       */
/* ------------------------------------------------------------------ */
#define GR_GUARD 256
#define GR_CANARY 0xA5
typedef struct { uint8_t *raw; float *p; size_t n; } gr_buf;

static int gr_alloc(gr_buf *b, size_t n)
{
    size_t bytes = n * sizeof(float);
    b->raw = (uint8_t *)malloc(bytes + 2 * GR_GUARD + 128);
    if (!b->raw) return -1;
    uint8_t *base = (uint8_t *)(((uintptr_t)b->raw + 127) & ~(uintptr_t)127);
    if ((size_t)(base - b->raw) < GR_GUARD) base += GR_GUARD;   /* stays 128-aligned */
    memset(base - GR_GUARD, GR_CANARY, GR_GUARD);
    memset(base + bytes, GR_CANARY, GR_GUARD);
    b->p = (float *)base; b->n = n;
    return 0;
}
static int gr_guards_ok(const gr_buf *b)
{
    const uint8_t *base = (const uint8_t *)b->p;
    for (int i = 1; i <= GR_GUARD; i++) if (base[-i] != GR_CANARY) return 0;
    for (int i = 0; i < GR_GUARD; i++) if (base[b->n * sizeof(float) + i] != GR_CANARY) return 0;
    return 1;
}
static void gr_free(gr_buf *b) { free(b->raw); b->raw = NULL; b->p = NULL; }

/* FNV-1a over a buffer: inputs must come back unmodified */
static uint64_t gr_hash(const void *p, size_t bytes)
{
    const uint8_t *c = (const uint8_t *)p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; i++) { h ^= c[i]; h *= 1099511628211ull; }
    return h;
}

/* ------------------------------------------------------------------ */
/* Results and grade.json                                               */
/* ------------------------------------------------------------------ */
#define GR_MAX_RESULTS 64
typedef struct {
    char name[48];
    char kind[8];               /* "test", "perf", "health" */
    int pass;
    double metric;              /* tests: max normalized error; perf: ms */
    double gflops;
    char note[96];
} gr_result;
static gr_result gr_results[GR_MAX_RESULTS];
static int gr_nresults;

static gr_result *gr_add(const char *kind, const char *name)
{
    gr_result *r = &gr_results[gr_nresults < GR_MAX_RESULTS ? gr_nresults++ : GR_MAX_RESULTS - 1];
    memset(r, 0, sizeof *r);
    snprintf(r->kind, sizeof r->kind, "%s", kind);
    snprintf(r->name, sizeof r->name, "%s", name);
    return r;
}

static void gr_write_json(const char *path, const char *challenge, unsigned long long seed)
{
    FILE *f = fopen(path, "w");
    if (!f) { LOG("cannot write %s\n", path); return; }
    fprintf(f, "{\n  \"challenge\": \"%s\",\n  \"seed\": %llu,\n  \"results\": [\n", challenge, seed);
    for (int i = 0; i < gr_nresults; i++) {
        gr_result *r = &gr_results[i];
        /* JSON has no inf/NaN: a NaN or inf error (e.g. FP16 overflow) is written as 1e300 */
        if (!(r->metric <= 1e300)) r->metric = 1e300;
        if (!(r->gflops <= 1e300)) r->gflops = 0;
        fprintf(f, "    {\"kind\": \"%s\", \"name\": \"%s\", \"pass\": %s, \"metric\": %.6g, "
                   "\"gflops\": %.6g, \"note\": \"%s\"}%s\n",
                r->kind, r->name, r->pass ? "true" : "false", r->metric, r->gflops, r->note,
                i + 1 < gr_nresults ? "," : "");
    }
    fprintf(f, "  ]\n}\n");
    fclose(f);
}

/* After hx_fini: HMX must open again and pass its self-test. A solution
 * that leaked the lock or the power vote fails (or hangs, which the
 * driver's timeout catches). */
static void gr_health(void)
{
    gr_result *r = gr_add("health", "HMX reopens after hx_fini");
    uint8_t *v = hk_hmx_open(64 * 1024);
    if (!v) { snprintf(r->note, sizeof r->note, "hk_hmx_open failed"); return; }
    r->pass = hk_hmx_selftest(v) == 0;
    if (!r->pass) snprintf(r->note, sizeof r->note, "selftest failed");
    hk_hmx_close();
}

#endif /* HARNESS_H */
