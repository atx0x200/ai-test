/*
 * hexdma.h - documented wrappers for Hexagon user DMA on the v75 cDSP.
 *
 * The DMA engine copies memory (DDR <-> VTCM, 1-D or 2-D) while the cores
 * do other work. You describe a copy in a small "descriptor", hand a chain
 * of descriptors to the engine, and later check or wait for completion.
 *
 * These wrappers sit on top of the Hexagon SDK's own user-DMA library
 * (addons/compute/libs/userdma/utils_lib), which is compiled from YOUR SDK
 * install: this repository contains none of its code. The Makefile does it
 * for lessons listed in DMA_LESSONS:
 *     -I$(UDMA)/api -I$(UDMA)/inc  and  $(UDMA)/src/dma_utils.c
 *
 * Everything stated below as a fact was measured on this board by
 * 06-dma.c (and the probes it grew from) unless marked "unverified".
 *
 *   hk_dma_1d(d, dst, src, bytes, flags)          describe a contiguous copy
 *   hk_dma_2d(d, dst, dst_stride, src, src_stride, row_bytes, rows, flags)
 *                                                 describe a strided copy
 *   hk_dma_start(d) / hk_dma_submit(list, n)      give descriptors to the engine
 *   hk_dma_done(d)                                non-blocking: finished yet?
 *   hk_dma_wait(d, timeout_us)                    block until d finished
 *   hk_dma_wait_all(timeout_us)                   block until the engine is idle
 *   hk_dma_copy(dst, src, bytes)                  all of the above, blocking
 *   hk_dma_flush / hk_dma_invalidate              cache upkeep for bypass mode
 *
 * Rules (each one is a measured failure mode, see 06-dma.c):
 *   1. Out-of-range sizes fail SILENTLY: the engine reports success and the
 *      data is wrong. The wrappers check the measured limits below and return
 *      HK_DMA_EINVAL instead.
 *   2. Cache bypass (HK_DMA_BYPASS_SRC/DST) skips the data cache. Without
 *      hk_dma_flush on a CPU-written source, over 95% of a 1 MB copy was
 *      stale (06-dma.c step 6). Bypass is faster (about 30 vs 22 GB/s, step 2).
 *      Without bypass, DMA is coherent with the cache: no upkeep needed.
 *   3. A descriptor belongs to the engine from start until done: keep it
 *      alive (static or heap, not a local of a function that returns) and
 *      don't modify it in between.
 *   4. Use DMA from ONE thread. The SDK library keeps a single "last
 *      descriptor" to append new work to; hk_dma_submit returns
 *      HK_DMA_ETHREAD if a second thread tries. (Whether each hardware
 *      thread has its own engine is unverified.)
 */
#ifndef HEXDMA_H
#define HEXDMA_H

#include "hexkit.h"
#include "dma_utils.h"          /* from the SDK (see above) */

/* ------------------------------------------------------------------ */
/* Limits (measured with DDR -> VTCM copies, see 06-dma.c step 5)       */
/* ------------------------------------------------------------------ */
#define HK_DMA_MAX_1D     ((8u << 20) - 128)  /* largest 1-D length tested (VTCM-sized test); all passed */
#define HK_DMA_MAX_WIDTH  65535u              /* 2-D row bytes: 65536 gave 99.6% wrong bytes       */
#define HK_DMA_MAX_ROWS   65535u              /* 2-D rows:      65536 gave 99.6% wrong bytes       */
#define HK_DMA_MAX_STRIDE 65536u              /* 2-D strides:  131072 gave wrong rows              */

/* ------------------------------------------------------------------ */
/* Descriptors and flags                                                */
/* ------------------------------------------------------------------ */
/* Storage for one descriptor, 1-D or 2-D. The SDK needs 16 bytes, 16-byte
 * aligned, for 1-D and 32 bytes, 32-byte aligned, for 2-D; this type
 * always satisfies both. */
typedef struct { uint8_t b[DMA_DESC_SIZE_2D]; } __attribute__((aligned(32))) hk_dma_desc;

enum {
    HK_DMA_UNORDERED  = 1,  /* may start before earlier descriptors in the chain finish
                               (default: wait for them) */
    HK_DMA_BYPASS_SRC = 2,  /* read the source around the data cache (DDR only): you must
                               hk_dma_flush() CPU-written data first (rule 2) */
    HK_DMA_BYPASS_DST = 4,  /* write the destination around the data cache (DDR only):
                               hk_dma_invalidate() it before the CPU reads it */
};

enum {
    HK_DMA_OK        = 0,
    HK_DMA_EINVAL    = -1,  /* NULL pointer or size outside the limits above */
    HK_DMA_EFAIL     = -2,  /* the SDK library reported an error */
    HK_DMA_ETIMEDOUT = -3,  /* not finished within the timeout; it may still be running */
    HK_DMA_ETHREAD   = -4,  /* submitted from a second thread (rule 4) */
};

/* ------------------------------------------------------------------ */
/* Describing a copy                                                    */
/* ------------------------------------------------------------------ */
/*
 * hk_dma_1d: describe a copy of `bytes` contiguous bytes from src to dst.
 * Any byte alignment works (measured: offsets 1, 3, 5, 7). Returns HK_DMA_OK
 * or HK_DMA_EINVAL. Nothing moves until the descriptor is started.
 *
 *     static hk_dma_desc d;                       // outlives the copy (rule 3)
 *     hk_dma_1d(&d, vtcm_buf, ddr_buf, 65536, 0); // 64 KB, DDR -> VTCM, cached
 *     hk_dma_start(&d);
 *     ... do other work ...
 *     hk_dma_wait(&d, 1000);                      // wait at most 1 ms
 */
static inline int hk_dma_1d(hk_dma_desc *d, void *dst, const void *src, uint32_t bytes, unsigned flags)
{
    if (!d || !dst || !src || bytes == 0 || bytes > HK_DMA_MAX_1D) return HK_DMA_EINVAL;
    dma_desc_1d_params_t p = { 0 };
    p.src_address = (uint32_t)(uintptr_t)src;
    p.dst_address = (uint32_t)(uintptr_t)dst;
    p.length      = bytes;
    p.order       = (flags & HK_DMA_UNORDERED) ? 0 : 1;
    p.src_bypass  = (flags & HK_DMA_BYPASS_SRC) ? 1 : 0;
    p.dst_bypass  = (flags & HK_DMA_BYPASS_DST) ? 1 : 0;
    memset(d, 0, sizeof *d);
    return dma_desc_init(d, &p, DMA_DESC_TYPE_1D) == DMA_SUCCESS ? HK_DMA_OK : HK_DMA_EFAIL;
}

/*
 * hk_dma_2d: describe a copy of `rows` rows of `row_bytes` bytes each. Row r
 * is read from src + r*src_stride and written to dst + r*dst_stride.
 * Strides are in bytes and may differ: this gathers a sub-matrix into
 * contiguous memory, or scatters it back. Limits: HK_DMA_MAX_WIDTH,
 * HK_DMA_MAX_ROWS, HK_DMA_MAX_STRIDE (values beyond them fail silently on
 * the hardware, so they are rejected here).
 *
 *     // a 32 x 64 tile of an FP16 matrix with 1024 columns, starting at
 *     // row 96, column 128, packed contiguously into VTCM (128 B per row):
 *     static hk_dma_desc d;
 *     const uint16_t *m = matrix;                         // 1024 halfwords per row
 *     hk_dma_2d(&d, vtcm_tile, 64 * 2,                    // dst, dst stride
 *               m + 96 * 1024 + 128, 1024 * 2,            // src, src stride
 *               64 * 2, 32, 0);                           // row bytes, rows, flags
 *     hk_dma_start(&d);
 *     hk_dma_wait(&d, 1000);
 */
static inline int hk_dma_2d(hk_dma_desc *d, void *dst, uint32_t dst_stride,
                            const void *src, uint32_t src_stride,
                            uint32_t row_bytes, uint32_t rows, unsigned flags)
{
    if (!d || !dst || !src || row_bytes == 0 || rows == 0 ||
        row_bytes > HK_DMA_MAX_WIDTH || rows > HK_DMA_MAX_ROWS ||
        src_stride > HK_DMA_MAX_STRIDE || dst_stride > HK_DMA_MAX_STRIDE ||
        (rows > 1 && (src_stride < row_bytes || dst_stride < row_bytes)))
        return HK_DMA_EINVAL;
    dma_desc_2d_params_t p = { 0 };
    p.src_address = (uint32_t)(uintptr_t)src;
    p.dst_address = (uint32_t)(uintptr_t)dst;
    p.order       = (flags & HK_DMA_UNORDERED) ? 0 : 1;
    p.src_bypass  = (flags & HK_DMA_BYPASS_SRC) ? 1 : 0;
    p.dst_bypass  = (flags & HK_DMA_BYPASS_DST) ? 1 : 0;
    p.width       = row_bytes;
    p.height      = rows;
    p.src_stride  = src_stride;
    p.dst_stride  = dst_stride;
    memset(d, 0, sizeof *d);
    return dma_desc_init(d, &p, DMA_DESC_TYPE_2D) == DMA_SUCCESS ? HK_DMA_OK : HK_DMA_EFAIL;
}

/* ------------------------------------------------------------------ */
/* Running copies                                                       */
/* ------------------------------------------------------------------ */
static unsigned int hk_dma_owner;           /* QuRT thread id of the DMA thread (rule 4) */

/*
 * hk_dma_submit: start a chain of n descriptors, in array order. If the
 * engine is still busy with earlier work, the chain is appended to it
 * (measured: a second submit while the first 1 MB copy ran completed both).
 * Descriptors run in order unless they were made with HK_DMA_UNORDERED.
 *
 *     static hk_dma_desc d[4];
 *     hk_dma_desc *chain[4];
 *     for (int i = 0; i < 4; i++) {               // 4 panels of 256 KB
 *         hk_dma_1d(&d[i], vtcm + i * PANEL, ddr + i * PANEL, PANEL, 0);
 *         chain[i] = &d[i];
 *     }
 *     hk_dma_submit(chain, 4);
 *     for (int i = 0; i < 4; i++) {
 *         hk_dma_wait(&d[i], 10000);              // panel i is in VTCM ...
 *         use_panel(vtcm + i * PANEL);            // ... while i+1.. still copy
 *     }
 */
static inline int hk_dma_submit(hk_dma_desc **list, int n)
{
    if (!list || n < 1) return HK_DMA_EINVAL;
    unsigned int me = qurt_thread_get_id();
    if (!hk_dma_owner) hk_dma_owner = me;
    else if (hk_dma_owner != me) return HK_DMA_ETHREAD;
    return dma_desc_submit((void **)list, n) == DMA_SUCCESS ? HK_DMA_OK : HK_DMA_EFAIL;
}

/*
 * hk_dma_start: start one descriptor (a chain of one).
 *
 *     hk_dma_1d(&d, dst, src, bytes, 0);
 *     hk_dma_start(&d);
 */
static inline int hk_dma_start(hk_dma_desc *d)
{
    hk_dma_desc *one[1] = { d };
    return hk_dma_submit(one, 1);
}

/*
 * hk_dma_done: 1 if d has finished, 0 if not yet, HK_DMA_EINVAL for NULL.
 * Never blocks: use it to overlap work with a copy.
 *
 *     hk_dma_start(&d);
 *     while (!hk_dma_done(&d))
 *         do_a_little_work();
 */
static inline int hk_dma_done(hk_dma_desc *d)
{
    if (!d) return HK_DMA_EINVAL;
    return dma_desc_is_done(d) == DMA_COMPLETE;
}

/*
 * hk_dma_wait: block until d has finished, for at most timeout_us
 * microseconds. Returns HK_DMA_OK, or HK_DMA_ETIMEDOUT (the copy may still
 * be running: don't reuse its buffers or its descriptor yet). A wrong
 * descriptor that never completes then shows up as an error, not as a
 * program that hangs.
 *
 *     if (hk_dma_wait(&d, 2000) != HK_DMA_OK)
 *         LOG("copy did not finish in 2 ms\n");
 */
static inline int hk_dma_wait(hk_dma_desc *d, unsigned timeout_us)
{
    if (!d) return HK_DMA_EINVAL;
    unsigned long long end = ticks() + (unsigned long long)timeout_us * 192 / 10;  /* 19.2 ticks/us */
    while (dma_desc_is_done(d) != DMA_COMPLETE)
        if (ticks() > end) return HK_DMA_ETIMEDOUT;
    return HK_DMA_OK;
}

/*
 * hk_dma_wait_all: block until every submitted descriptor has finished and
 * the engine is idle, for at most timeout_us. HK_DMA_EFAIL if the engine
 * stopped in an error state.
 *
 *     hk_dma_submit(chain, n);
 *     ...
 *     hk_dma_wait_all(100000);                    // everything, at most 100 ms
 */
static inline int hk_dma_wait_all(unsigned timeout_us)
{
    unsigned long long end = ticks() + (unsigned long long)timeout_us * 192 / 10;
    while (dma_is_done() != DMA_COMPLETE)
        if (ticks() > end) return HK_DMA_ETIMEDOUT;
    return dma_wait_for_idle() == DMA_SUCCESS ? HK_DMA_OK : HK_DMA_EFAIL;
}

/*
 * hk_dma_copy: blocking convenience copy of any size (split into
 * descriptors of at most 4 MB), through the cache, so no cache upkeep is
 * needed. Returns HK_DMA_OK or an error.
 *
 *     hk_dma_copy(vtcm_weights, ddr_weights, 3 << 20);   // 3 MB into VTCM
 */
static inline int hk_dma_copy(void *dst, const void *src, size_t bytes)
{
    static hk_dma_desc d;                   /* static: rule 3 */
    const size_t chunk = 4u << 20;          /* per-chunk start cost is negligible at 4 MB */
    uint8_t *o = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    int rc;
    while (bytes) {
        size_t n = bytes < chunk ? bytes : chunk;
        if ((rc = hk_dma_1d(&d, o, s, (uint32_t)n, 0)) != HK_DMA_OK) return rc;
        if ((rc = hk_dma_start(&d)) != HK_DMA_OK) return rc;
        if ((rc = hk_dma_wait(&d, 1000000)) != HK_DMA_OK) return rc;   /* 1 s per 4 MB */
        o += n; s += n; bytes -= n;
    }
    return HK_DMA_OK;
}

/* ------------------------------------------------------------------ */
/* Cache upkeep for bypass mode (rule 2)                                */
/* ------------------------------------------------------------------ */
/*
 * hk_dma_flush: write CPU-modified cache lines of [p, p+bytes) back to DDR,
 * before a HK_DMA_BYPASS_SRC copy reads them.
 *
 *     fill(ddr_buf, n);                           // CPU writes (into the cache)
 *     hk_dma_flush(ddr_buf, n);                   // now DDR has the data
 *     hk_dma_1d(&d, vtcm_buf, ddr_buf, n, HK_DMA_BYPASS_SRC);
 */
static inline void hk_dma_flush(const void *p, size_t bytes)
{
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)p, bytes, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
}

/*
 * hk_dma_invalidate: drop cached copies of [p, p+bytes), so the CPU reads
 * what a HK_DMA_BYPASS_DST copy wrote to DDR. Call it before starting the
 * copy (so no dirty line is written back over the new data) and again
 * after it finishes (so no line fetched in between is stale).
 *
 *     hk_dma_invalidate(ddr_out, n);
 *     hk_dma_1d(&d, ddr_out, vtcm_buf, n, HK_DMA_BYPASS_DST);
 *     hk_dma_start(&d);  hk_dma_wait(&d, 1000);
 *     hk_dma_invalidate(ddr_out, n);
 *     use(ddr_out);
 */
static inline void hk_dma_invalidate(const void *p, size_t bytes)
{
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)p, bytes, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
}

#endif /* HEXDMA_H */
