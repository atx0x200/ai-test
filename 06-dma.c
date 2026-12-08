/*
 * 06-dma.c - lesson 6: moving data without the cores (user DMA).
 *
 *     make 06-dma-run
 *
 * The DMA engine copies DDR <-> VTCM on its own while HVX/HMX compute.
 * This lesson uses the wrappers in hexdma.h (built on the SDK's user-DMA
 * library, compiled from your SDK install) and measures everything those
 * wrappers claim:
 *
 *   1  a first copy                 hk_dma_copy, checked byte by byte
 *   2  bandwidth                    DMA vs HVX copy vs memcpy, cold caches
 *   3  overlap                      DMA runs while HVX computes
 *   4  2-D copies                   gather a tile, scatter it back
 *   5  limits fail silently         raw SDK call vs the wrapper's check
 *   6  the bypass trap              cache bypass without hk_dma_flush
 *   7  chains                       consume panel i while i+1.. still copy
 *   8  timeouts and threads         errors instead of hangs
 */
#include "hexdma.h"

#define VBYTES (8u << 20)               /* all of VTCM */
static uint8_t *vtcm, *ddr_a, *ddr_b;   /* ddr_*: 8 MB each */

static void *align128(void *p) { return (void *)(((uintptr_t)p + 127) & ~(uintptr_t)127); }
static void fill(uint8_t *p, size_t n, unsigned seed)
{
    for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(i * 31 + (i >> 11) + seed);
}
static size_t diff(const uint8_t *a, const uint8_t *b, size_t n)
{
    size_t k = 0;
    for (size_t i = 0; i < n; i++) k += a[i] != b[i];
    return k;
}
/* make sure a buffer is NOT in the data cache, so a copy really reads DDR */
static void cold(const void *p, size_t n)
{
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)p, n, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}
static void hvx_copy(void *dst, const void *src, size_t n)          /* n multiple of 128 */
{
    HVX_Vector *d = dst; const HVX_Vector *s = src;
    for (size_t i = 0; i < n / 128; i++) d[i] = s[i];
}
typedef struct { uint8_t *dst; const uint8_t *src; size_t n; } copy_job;
static void hvx_copy_task(void *arg, int t, int nt)
{
    copy_job *j = arg;
    int lo, hi;
    hk_slice((int)(j->n / 128), 1, t, nt, &lo, &hi);
    hvx_copy(j->dst + (size_t)lo * 128, j->src + (size_t)lo * 128, (size_t)(hi - lo) * 128);
}

/* ------------------------------------------------------------------ */
static void step1(void)
{
    LOG("\n1 a first copy: 64 KB DDR -> VTCM with hk_dma_copy\n");
    fill(ddr_a, 65536, 1);
    memset(vtcm, 0, 65536);
    int rc = hk_dma_copy(vtcm, ddr_a, 65536);
    size_t bad = diff(vtcm, ddr_a, 65536);
    LOG("   rc %d, %u of 65536 bytes wrong  %s\n", rc, (unsigned)bad, hk_pass(rc == HK_DMA_OK && bad == 0));
}

/* ------------------------------------------------------------------ */
static double median3(double a, double b, double c)
{
    return a > b ? (b > c ? b : (a > c ? c : a)) : (a > c ? a : (b > c ? c : b));
}
static void step2(void)
{
    LOG("\n2 bandwidth DDR -> VTCM, source not in cache (median of 3), GB/s\n");
    LOG("   size     | DMA cached | DMA bypass | HVX 1 thread | HVX 4 threads | memcpy\n");
    static const size_t sizes[] = { 256u << 10, 1u << 20, 4u << 20 };
    static hk_dma_desc d;
    for (int si = 0; si < 3; si++) {
        size_t n = sizes[si];
        double gbs[5];
        for (int m = 0; m < 5; m++) {
            double t[3];
            for (int r = 0; r < 3; r++) {
                fill(ddr_a, n, (unsigned)(r + m));
                cold(ddr_a, n);                          /* flushed: DDR has the data */
                unsigned long long t0 = ticks();
                if (m == 0 || m == 1) {
                    hk_dma_1d(&d, vtcm, ddr_a, (uint32_t)n, m == 1 ? HK_DMA_BYPASS_SRC : 0);
                    hk_dma_start(&d);
                    hk_dma_wait(&d, 1000000);
                } else if (m == 2) {
                    hvx_copy(vtcm, ddr_a, n);
                } else if (m == 3) {
                    copy_job j = { vtcm, ddr_a, n };
                    hk_pool_run(hvx_copy_task, &j, 4);
                } else {
                    memcpy(vtcm, ddr_a, n);
                }
                t[r] = MS(ticks() - t0);
                if (diff(vtcm, ddr_a, n)) { LOG("   copy method %d WRONG\n", m); hk_pass(0); }
            }
            gbs[m] = n / (median3(t[0], t[1], t[2]) * 1e6);
        }
        LOG("   %4u KB  | %10.1f | %10.1f | %12.1f | %13.1f | %6.1f\n", (unsigned)(n >> 10),
            gbs[0], gbs[1], gbs[2], gbs[3], gbs[4]);
    }
}

/* ------------------------------------------------------------------ */
/* HVX work on VTCM that does not touch the DMA destination */
static float *work;
#define WORK_FLOATS (256 * 1024)        /* 1 MB */
static void compute(int passes)
{
    HVX_Vector a = splat_f(1.0001f), b = splat_f(0.5f);
    for (int p = 0; p < passes; p++)
        for (int i = 0; i < WORK_FLOATS; i += 32)
            VEC(work + i) = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(VEC(work + i), a), b);
}
static void step3(void)
{
    LOG("\n3 overlap: 4 MB DMA into VTCM while HVX computes on other VTCM data\n");
    static hk_dma_desc d;
    const size_t n = 4u << 20;
    uint8_t *dst = vtcm + (2u << 20);                    /* [2 MB, 6 MB) */
    work = (float *)(vtcm + (6u << 20));                 /* [6 MB, 7 MB) */
    memset(work, 0, WORK_FLOATS * 4);
    fill(ddr_a, n, 3);

    cold(ddr_a, n);
    unsigned long long t0 = ticks();
    hk_dma_1d(&d, dst, ddr_a, (uint32_t)n, 0); hk_dma_start(&d); hk_dma_wait(&d, 1000000);
    double t_dma = MS(ticks() - t0);

    int passes = 4;
    t0 = ticks(); compute(passes); double t_cmp = MS(ticks() - t0);

    memset(dst, 0, n);
    cold(ddr_a, n);
    t0 = ticks();
    hk_dma_1d(&d, dst, ddr_a, (uint32_t)n, 0);
    hk_dma_start(&d);                                    /* returns at once */
    unsigned long long t_issue = ticks() - t0;
    compute(passes);                                     /* meanwhile */
    int rc = hk_dma_wait(&d, 1000000);
    double t_both = MS(ticks() - t0);
    size_t bad = diff(dst, ddr_a, n);
    LOG("   DMA alone %.3f ms, HVX alone %.3f ms, both together %.3f ms (start returned after %.4f ms)\n",
        t_dma, t_cmp, t_both, MS(t_issue));
    LOG("   one after the other would take %.3f ms; together they took %.3f ms  %s\n",
        t_dma + t_cmp, t_both, hk_pass(rc == HK_DMA_OK && bad == 0));
}

/* ------------------------------------------------------------------ */
static void step4(void)
{
    LOG("\n4 2-D: the hexdma.h example, a 32 x 64 tile of a 1024-column FP16 matrix\n");
    static hk_dma_desc d;
    uint16_t *m = (uint16_t *)ddr_a;                     /* 1024 x 1024 FP16 = 2 MB */
    for (int i = 0; i < 1024 * 1024; i++) m[i] = (uint16_t)(i * 7);
    uint16_t *tile = (uint16_t *)vtcm;
    memset(tile, 0, 32 * 64 * 2);
    int rc = hk_dma_2d(&d, tile, 64 * 2, m + 96 * 1024 + 128, 1024 * 2, 64 * 2, 32, 0);
    if (rc == HK_DMA_OK) rc = hk_dma_start(&d);
    if (rc == HK_DMA_OK) rc = hk_dma_wait(&d, 1000);
    int bad = 0;
    for (int r = 0; r < 32; r++)
        for (int c = 0; c < 64; c++) bad += tile[r * 64 + c] != m[(96 + r) * 1024 + 128 + c];
    LOG("   gather: rc %d, %d of 2048 values wrong  %s\n", rc, bad, hk_pass(rc == HK_DMA_OK && bad == 0));

    /* and scatter it back into a second matrix (DDR destination, cached) */
    uint16_t *m2 = (uint16_t *)ddr_b;
    memset(m2, 0, 1024 * 1024 * 2);
    rc = hk_dma_2d(&d, m2 + 96 * 1024 + 128, 1024 * 2, tile, 64 * 2, 64 * 2, 32, 0);
    if (rc == HK_DMA_OK) rc = hk_dma_start(&d);
    if (rc == HK_DMA_OK) rc = hk_dma_wait(&d, 1000);
    bad = 0;
    int outside = 0;
    for (int r = 0; r < 1024; r++)
        for (int c = 0; c < 1024; c++) {
            int in = r >= 96 && r < 128 && c >= 128 && c < 192;
            if (in) bad += m2[r * 1024 + c] != m[r * 1024 + c];
            else outside += m2[r * 1024 + c] != 0;
        }
    LOG("   scatter: rc %d, %d wrong inside the tile, %d bytes touched outside  %s\n",
        rc, bad, outside, hk_pass(rc == HK_DMA_OK && bad == 0 && outside == 0));
}

/* ------------------------------------------------------------------ */
static void step5(void)
{
    LOG("\n5 limits fail silently: 2 rows of 65536 bytes (the limit is 65535)\n");
    static hk_dma_desc d;
    fill(ddr_a, 2 * 65536, 5);
    cold(ddr_a, 2 * 65536);
    /* (a) straight through the SDK library: it accepts it and "succeeds" */
    memset(vtcm, 0, 2 * 65536);
    dma_desc_2d_params_t p = { 0 };
    p.src_address = (uint32_t)(uintptr_t)ddr_a; p.dst_address = (uint32_t)(uintptr_t)vtcm;
    p.order = 1; p.width = 65536; p.height = 2; p.src_stride = 65536; p.dst_stride = 65536;
    memset(&d, 0, sizeof d);
    int ri = dma_desc_init(&d, &p, DMA_DESC_TYPE_2D);
    void *one[1] = { &d };
    int rs = dma_desc_submit(one, 1);
    int rw = hk_dma_wait(&d, 100000);
    size_t bad = diff(vtcm, ddr_a, 2 * 65536);
    LOG("   raw SDK call: init %d, submit %d, wait %d (all \"ok\"), but %u of 131072 bytes wrong\n",
        ri, rs, rw, (unsigned)bad);
    hk_pass(bad != 0);                                   /* the documented failure reproduces */
    /* (b) the wrapper refuses it */
    int rc = hk_dma_2d(&d, vtcm, 65536, ddr_a, 65536, 65536, 2, 0);
    LOG("   hk_dma_2d with the same sizes returns %d (HK_DMA_EINVAL = %d)  %s\n",
        rc, HK_DMA_EINVAL, hk_pass(rc == HK_DMA_EINVAL));
    rc = hk_dma_2d(&d, vtcm, 65536, ddr_a, 65536, 65535, 2, 0);
    if (rc == HK_DMA_OK) { memset(vtcm, 0, 2 * 65536); hk_dma_start(&d); rc = hk_dma_wait(&d, 100000); }
    bad = 0;
    for (int r = 0; r < 2; r++) bad += diff(vtcm + r * 65536, ddr_a + r * 65536, 65535);
    LOG("   65535-byte rows (at the limit): rc %d, %u wrong  %s\n", rc, (unsigned)bad, hk_pass(rc == 0 && bad == 0));

    /* the other limits in hexdma.h, each just past and at the boundary, raw SDK */
    static const struct { uint32_t w, h, ss, ds; int ok; const char *what; } t[] = {
        { 16, 65536, 16, 16, 0, "rows 65536 (past HK_DMA_MAX_ROWS)" },
        { 16, 65535, 16, 16, 1, "rows 65535" },
        { 128, 4, 131072, 128, 0, "src stride 131072 (past HK_DMA_MAX_STRIDE)" },
        { 128, 4, 65536, 128, 1, "src stride 65536" },
        { 128, 4, 128, 131072, 0, "dst stride 131072" },
        { 128, 4, 128, 65536, 1, "dst stride 65536" } };
    fill(ddr_a, 2u << 20, 6);
    cold(ddr_a, 2u << 20);
    for (unsigned i = 0; i < sizeof t / sizeof t[0]; i++) {
        size_t span = (size_t)(t[i].h - 1) * t[i].ds + t[i].w;
        memset(vtcm, 0, span);
        dma_desc_2d_params_t q = { 0 };
        q.src_address = (uint32_t)(uintptr_t)ddr_a; q.dst_address = (uint32_t)(uintptr_t)vtcm;
        q.order = 1; q.width = t[i].w; q.height = t[i].h; q.src_stride = t[i].ss; q.dst_stride = t[i].ds;
        memset(&d, 0, sizeof d);
        dma_desc_init(&d, &q, DMA_DESC_TYPE_2D);
        dma_desc_submit(one, 1);
        rw = hk_dma_wait(&d, 100000);
        bad = 0;
        for (uint32_t r = 0; r < t[i].h; r++)
            bad += diff(vtcm + (size_t)r * t[i].ds, ddr_a + (size_t)r * t[i].ss, t[i].w);
        LOG("   raw %-42s wait %d, %7u of %7u bytes wrong  %s\n", t[i].what, rw, (unsigned)bad,
            (unsigned)(t[i].w * t[i].h), hk_pass(t[i].ok ? bad == 0 : bad != 0));
    }

    /* 1-D: the largest length tested (all of VTCM minus 128 bytes) */
    const uint32_t big = HK_DMA_MAX_1D;
    fill(ddr_a, big, 8);
    cold(ddr_a, big);
    rc = hk_dma_1d(&d, vtcm, ddr_a, big, 0);
    if (rc == HK_DMA_OK) { hk_dma_start(&d); rc = hk_dma_wait(&d, 1000000); }
    bad = diff(vtcm, ddr_a, big);
    LOG("   1-D of HK_DMA_MAX_1D = %u bytes: rc %d, %u wrong  %s\n", (unsigned)big, rc, (unsigned)bad,
        hk_pass(rc == HK_DMA_OK && bad == 0));
}

/* ------------------------------------------------------------------ */
static void step6(void)
{
    LOG("\n6 the bypass trap: 1 MB, the CPU just wrote the source\n");
    static hk_dma_desc d;
    const size_t n = 1u << 20;
    for (int flush = 0; flush < 2; flush++) {
        fill(ddr_a, n, 10); cold(ddr_a, n);              /* old data in DDR */
        fill(ddr_a, n, 20);                              /* new data, still in the cache */
        if (flush) hk_dma_flush(ddr_a, n);
        memset(vtcm, 0, n);
        hk_dma_1d(&d, vtcm, ddr_a, (uint32_t)n, HK_DMA_BYPASS_SRC);
        hk_dma_start(&d);
        int rc = hk_dma_wait(&d, 100000);
        size_t bad = diff(vtcm, ddr_a, n);
        LOG("   bypass src, %-17s rc %d, %7u of %u bytes stale (%.1f%%)  %s\n",
            flush ? "after hk_dma_flush:" : "no flush:", rc, (unsigned)bad, (unsigned)n,
            100.0 * bad / n, hk_pass(flush ? bad == 0 : bad != 0));
    }
    /* without bypass, DMA reads through the cache: correct with no upkeep */
    fill(ddr_a, n, 30);
    memset(vtcm, 0, n);
    hk_dma_1d(&d, vtcm, ddr_a, (uint32_t)n, 0);
    hk_dma_start(&d);
    int rc = hk_dma_wait(&d, 100000);
    size_t bad = diff(vtcm, ddr_a, n);
    LOG("   no bypass, no flush:       rc %d, %7u stale  %s\n", rc, (unsigned)bad, hk_pass(rc == 0 && bad == 0));
}

/* ------------------------------------------------------------------ */
static void step7(void)
{
    LOG("\n7 chains: 16 panels of 256 KB, use each one as soon as it lands\n");
    enum { NP = 16 };
    const size_t P = 256u << 10;
    static hk_dma_desc d[NP];
    hk_dma_desc *chain[NP];
    fill(ddr_a, NP * P, 7);
    for (int order = 0; order < 2; order++) {
        memset(vtcm, 0, NP * P);
        cold(ddr_a, NP * P);
        for (int i = 0; i < NP; i++) {
            hk_dma_1d(&d[i], vtcm + i * P, ddr_a + i * P, (uint32_t)P, order ? 0 : HK_DMA_UNORDERED);
            chain[i] = &d[i];
        }
        double done_ms[NP];
        unsigned long long t0 = ticks();
        int rc = hk_dma_submit(chain, NP);
        for (int i = 0; i < NP && rc == HK_DMA_OK; i++) {  /* a consumer would use panel i here */
            rc = hk_dma_wait(&d[i], 100000);
            done_ms[i] = MS(ticks() - t0);
        }
        size_t bad = diff(vtcm, ddr_a, NP * P);             /* checked afterwards, untimed */
        LOG("   %-9s: panel 1 ready after %.3f ms, panel 8 after %.3f, panel 16 after %.3f, %u wrong  %s\n",
            order ? "ordered" : "unordered", done_ms[0], done_ms[7], done_ms[NP - 1], (unsigned)bad,
            hk_pass(rc == HK_DMA_OK && bad == 0));
    }
}

/* ------------------------------------------------------------------ */
static int thread_rc;
static void second_thread(void *arg, int t, int nt)
{
    (void)arg; (void)nt;
    static hk_dma_desc d;
    if (t == 1) {
        hk_dma_1d(&d, vtcm, ddr_a, 128, 0);
        thread_rc = hk_dma_start(&d);
    }
}
static void step8(void)
{
    LOG("\n8 errors instead of hangs\n");
    static hk_dma_desc never;                            /* described, never started */
    hk_dma_1d(&never, vtcm, ddr_a, 128, 0);
    unsigned long long t0 = ticks();
    int rc = hk_dma_wait(&never, 500);
    LOG("   waiting 500 us on a descriptor that was never started: %d (HK_DMA_ETIMEDOUT = %d) after %.3f ms  %s\n",
        rc, HK_DMA_ETIMEDOUT, MS(ticks() - t0), hk_pass(rc == HK_DMA_ETIMEDOUT));
    thread_rc = 0;
    hk_pool_run(second_thread, NULL, 2);
    LOG("   a second thread calling hk_dma_start: %d (HK_DMA_ETHREAD = %d)  %s\n",
        thread_rc, HK_DMA_ETHREAD, hk_pass(thread_rc == HK_DMA_ETHREAD));
}

int main(void)
{
    hk_log_open("output.txt");
    LOG("06-dma: user DMA on the v75 cDSP (hexdma.h over the SDK's userdma library)\n");
    uint8_t *ra = malloc((8u << 20) + 128), *rb = malloc((8u << 20) + 128);
    vtcm = hk_vtcm_open(VBYTES);
    if (!ra || !rb || !vtcm) { LOG("allocation failed\nDone (1 failures)\n"); hk_log_close(); return 1; }
    ddr_a = align128(ra); ddr_b = align128(rb);
    hk_pool_open(4);

    step1(); step2(); step3(); step4(); step5(); step6(); step7(); step8();

    hk_pool_close();
    hk_vtcm_close();
    free(ra); free(rb);
    LOG("\nDone (%d failures)\n", hk_failures);
    hk_log_close();
    return hk_failures != 0;
}
