/*
 * hexkit.h - small, tested building blocks for HVX and HMX on the Hexagon
 * v75 cDSP (header only; every function is static).
 *
 *   LOG(...)               printf to output.txt (if hk_log_open) + FARF journal;
 *                          the handle is shared by every file in the program
 *   hk_failures, hk_pass   failed-check counter; end with LOG("Done (%d failures)\n", ...)
 *   ticks(), MS(t)         19.2 MHz hardware tick counter
 *   f32_to_f16/f16_to_f32  scalar FP16 conversion (RNE)
 *
 *   cDSP only
 *     hk_pool_open/run/close, hk_slice   QuRT thread pool
 *     hk_vtcm_open/close   VTCM without HMX
 *
 *   HVX (built when -mhvx is on; also needs -mhvx-ieee-fp)
 *     VEC(p)               aligned 128-byte vector at p
 *     splat_f(f)           float in all 32 lanes
 *     bcast32(v, out)      out[k] = lane k of v in all lanes (31 vshuffs)
 *     hvx_iamax(...)       index of max |x| (HVX compare + vmux)
 *     hk_pack_cols(a, b)   two FP32 columns -> one HMX-layout FP16 vector
 *
 *   HMX (built when -mhmx is on; define HEXKIT_NO_HMX to leave it out)
 *     hk_hmx_open(bytes)   VTCM + power vote + HMX lock (the order matters)
 *     hk_hmx_close()
 *     hk_hmx_enter/exit()  critical section that must wrap HMX instructions
 *     hk_bias_identity()   bias set: scale 1.0, no bias (plain product)
 *     hk_act_rt/wgt_rt/st_rt  the Rt operands of the HMX instructions
 *     hk_hmx_selftest()    one signed 32x32x32 tile vs. a float reference
 *
 * See GUIDE.md for what each piece is for and how much it buys.
 */
#ifndef HEXKIT_H
#define HEXKIT_H

#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#ifdef __hexagon__
#include <qurt.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <HAP_compute_res.h>
#ifdef __HVX__                      /* -mhvx: HVX helpers */
#include <hvx_hexagon_protos.h>
#endif
#if defined(__HMX__) && !defined(HEXKIT_NO_HMX)   /* -mhmx: HMX helpers */
#define HEXKIT_HMX 1
#include <hmx_hexagon_protos.h>
#include <HAP_power.h>
#endif
#define FARF_HIGH 1
#include <HAP_farf.h>
#else                       /* host build (e.g. the ARM): logging, timing, FP16 only */
#include <time.h>
#define FARF(level, ...) do { } while (0)
#define HEXKIT_HOST 1
#endif

/* ------------------------------------------------------------------ */
/* Logging and timing                                                   */
/* ------------------------------------------------------------------ */
/* weak, not static: one log handle shared by every file of a program
 * (e.g. a grader and the solution it links), so LOG from any of them
 * reaches output.txt. */
__attribute__((weak)) FILE *hk_log_file;
/* FARF reaches the Linux journal (journalctl -f | grep CDSP0) at once,
 * even if the DSP hangs; a file written on the DSP only appears on the
 * Linux side after fclose. */
/* A function, not a macro, so the arguments are evaluated once: it is safe
 * to write LOG("%s", hk_pass(x)) or LOG("%f", MS(ticks() - t0)). */
static inline void hk_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static inline void hk_log(const char *fmt, ...)
{
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    FARF(HIGH, "%s", buf);
    if (hk_log_file) { fputs(buf, hk_log_file); fflush(hk_log_file); }
}
#define LOG(...) hk_log(__VA_ARGS__)
static inline void hk_log_open(const char *name) { hk_log_file = fopen(name, "w"); }
static inline void hk_log_close(void) { if (hk_log_file) fclose(hk_log_file); hk_log_file = NULL; }

/* Every lesson counts failed checks in hk_failures and ends with
 *     LOG("Done (%d failures)\n", hk_failures);
 * which is the line `make check` looks for.  hk_pass(ok) counts a failure
 * and returns the word to print. */
static int hk_failures;
static inline const char *hk_pass(int ok) { if (!ok) hk_failures++; return ok ? "ok" : "MISMATCH"; }

#ifdef __hexagon__
static inline unsigned long long ticks(void) { return qurt_sysclock_get_hw_ticks(); }
#define MS(t) ((double)(t) / 19200.0)                 /* 19.2 MHz ticks -> ms */
#else
static inline unsigned long long ticks(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}
#define MS(t) ((double)(t) / 1e6)
#endif

/* ------------------------------------------------------------------ */
/* Scalar FP16 (IEEE half, round to nearest even)                       */
/* ------------------------------------------------------------------ */
static inline uint16_t f32_to_f16(float f)
{
    union { float f; uint32_t u; } v = { f };
    uint32_t sign = (v.u >> 16) & 0x8000;
    int32_t  exp  = (int32_t)((v.u >> 23) & 0xff) - 127 + 15;
    uint32_t mant = v.u & 0x7fffff;

    if (((v.u >> 23) & 0xff) == 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
    if (exp >= 31) return sign | 0x7c00;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x800000;
        uint32_t shift = 14 - exp;
        uint32_t h = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) h++;
        return sign | h;
    }
    uint32_t h = ((uint32_t)exp << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
    return sign | h;
}

static inline float f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    union { uint32_t u; float f; } v;

    if (exp == 0) {
        if (mant == 0) { v.u = sign; return v.f; }
        while (!(mant & 0x400)) { mant <<= 1; exp--; }
        exp++; mant &= 0x3ff;
    } else if (exp == 31) {
        v.u = sign | 0x7f800000 | (mant << 13);
        return v.f;
    }
    v.u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    return v.f;
}

#if defined(__hexagon__) && defined(__HVX__)
/* ------------------------------------------------------------------ */
/* HVX                                                                  */
/* ------------------------------------------------------------------ */
#define VEC(p) (*(HVX_Vector *)(p))       /* p must be 128-byte aligned */

static inline HVX_Vector splat_f(float f)
{
    union { float f; int32_t i; } u = { f };
    return Q6_V_vsplat_R(u.i);
}

/* out[k] = v[k] in every lane, k = 0..31.  A doubling tree:
 * vshuff(x, x, -4) duplicates every word (lo = lanes 0..15 doubled,
 * hi = 16..31 doubled), -8 every dword, ... -64 every 64-byte half.
 * 31 shuffles for 32 broadcasts, all in vector registers.  Measured on
 * v75 (02-hvx-basics lesson 5) it is no faster than a scalar read + vsplat
 * per lane; use it when you want the data to stay in vectors. */
static inline void bcast32(HVX_Vector v, HVX_Vector *out)
{
    out[0] = v;
    int n = 1;
    for (int s = 4; s <= 64; s *= 2, n *= 2)
        for (int i = n - 1; i >= 0; i--) {
            HVX_VectorPair w = Q6_W_vshuff_VVR(out[i], out[i], -s);
            out[2*i] = Q6_V_lo_W(w); out[2*i + 1] = Q6_V_hi_W(w);
        }
}

/* Index of the first max |x[i]|, i in [start, end); end a multiple of 32,
 * x 128-byte aligned.  |x| is computed by clearing the sign bit; for
 * non-negative IEEE floats, integer order equals float order, so an
 * integer vmax/vcmp does the job.  Each lane keeps its own best (value,
 * index); 32 lanes are reduced once at the end. */
static inline int hvx_iamax(const float *x, int start, int end)
{
    static const int32_t lane_init[32] __attribute__((aligned(128))) = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    static int32_t bv[32] __attribute__((aligned(128)));
    static int32_t bi[32] __attribute__((aligned(128)));
    const HVX_Vector absmask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector minus1  = Q6_V_vsplat_R(-1);
    const HVX_Vector lanes   = VEC(lane_init);
    HVX_Vector best = minus1, bidx = Q6_V_vzero();
    int i = start & ~31;
    for (; i < end; i += 32) {
        HVX_Vector v = Q6_V_vand_VV(VEC(x + i), absmask);
        if (i < start)                              /* lanes before start lose */
            v = Q6_V_vmux_QVV(Q6_Q_vsetq_R((start - i) * 4), minus1, v);
        HVX_VectorPred gt = Q6_Q_vcmp_gt_VwVw(v, best);
        best = Q6_V_vmux_QVV(gt, v, best);
        bidx = Q6_V_vmux_QVV(gt, Q6_Vw_vadd_VwVw(lanes, Q6_V_vsplat_R(i)), bidx);
    }
    VEC(bv) = best; VEC(bi) = bidx;
    int l = bi[0]; int32_t m = bv[0];
    for (int k = 1; k < 32; k++)
        if (bv[k] > m || (bv[k] == m && bi[k] < l)) { m = bv[k]; l = bi[k]; }
    return l;
}

/* Two FP32 vectors (32 floats each) -> one FP16 vector with a in the even
 * halfwords and b in the odd ones (verified on hexagon-sim -mv75).  That
 * is the HMX activation/weight layout for "two rows/channels per vector",
 * so two adjacent matrix columns become one HMX vector in one instruction.
 * The inverse is Q6_Wsf_vcvt_Vhf: lo = even halfwords, hi = odd. */
static inline HVX_Vector hk_pack_cols(HVX_Vector a, HVX_Vector b)
{
    return Q6_Vhf_vcvt_VsfVsf(a, b);
}
#endif /* __HVX__ */

#ifdef __hexagon__

/* ------------------------------------------------------------------ */
/* Thread pool (QuRT barriers)                                          */
/*                                                                      */
/* The cDSP has several hardware threads and (v66+) 4 HVX 128-byte      */
/* units; QuRT gives a thread an HVX unit when it first uses HVX, no    */
/* lock call needed.  Creating threads costs too much to do per call,   */
/* so workers sleep on a barrier:                                       */
/*   hk_pool_open(6);  hk_pool_run(fn, arg, ntask);  hk_pool_close();   */
/* hk_pool_run calls fn(arg, i, ntask) for i = 0..ntask-1, task 0 on    */
/* the calling thread, and returns when all are done.                   */
/* ------------------------------------------------------------------ */
#define HK_POOL_MAX 8
typedef void (*hk_task_fn)(void *arg, int i, int ntask);
static struct {
    int n;                                  /* threads including the caller */
    qurt_barrier_t start, done;
    hk_task_fn fn; void *arg; int ntask;
    volatile int quit;
    qurt_thread_t tid[HK_POOL_MAX];
} hk_pool;
static char hk_pool_stacks[HK_POOL_MAX][16384] __attribute__((aligned(128)));

static inline void hk_pool_worker(void *p)
{
    int idx = (int)(intptr_t)p;
    for (;;) {
        qurt_barrier_wait(&hk_pool.start);
        if (hk_pool.quit) break;
        if (idx < hk_pool.ntask) hk_pool.fn(hk_pool.arg, idx, hk_pool.ntask);
        qurt_barrier_wait(&hk_pool.done);
    }
    qurt_thread_exit(0);
}

static inline int hk_pool_open(int n)
{
    if (n > HK_POOL_MAX) n = HK_POOL_MAX;
    hk_pool.n = n; hk_pool.quit = 0;
    qurt_barrier_init(&hk_pool.start, n);
    qurt_barrier_init(&hk_pool.done, n);
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    for (int t = 1; t < n; t++) {
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_name(&attr, "hkpool");
        qurt_thread_attr_set_stack_addr(&attr, hk_pool_stacks[t]);
        qurt_thread_attr_set_stack_size(&attr, sizeof hk_pool_stacks[t]);
        qurt_thread_attr_set_priority(&attr, prio);
        if (qurt_thread_create(&hk_pool.tid[t], &attr, hk_pool_worker, (void *)(intptr_t)t) != QURT_EOK) {
            LOG("hk_pool: thread %d create failed\n", t);
            return -1;                      /* (barriers now cannot complete) */
        }
    }
    return 0;
}

/* ntask <= hk_pool.n; tasks >= ntask are idle this round */
static inline void hk_pool_run(hk_task_fn fn, void *arg, int ntask)
{
    if (ntask > hk_pool.n) ntask = hk_pool.n;
    hk_pool.fn = fn; hk_pool.arg = arg; hk_pool.ntask = ntask;
    qurt_barrier_wait(&hk_pool.start);
    fn(arg, 0, ntask);
    qurt_barrier_wait(&hk_pool.done);
}

static inline void hk_pool_close(void)
{
    if (hk_pool.n <= 1) return;
    hk_pool.quit = 1;
    qurt_barrier_wait(&hk_pool.start);
    for (int t = 1; t < hk_pool.n; t++) { int st; qurt_thread_join(hk_pool.tid[t], &st); }
    qurt_barrier_destroy(&hk_pool.start);
    qurt_barrier_destroy(&hk_pool.done);
    hk_pool.n = 0;
}

/* [lo, hi) of slice i of [0, total) in ntask slices, rounded to align */
static inline void hk_slice(int total, int align, int i, int ntask, int *lo, int *hi)
{
    int chunk = ((total + ntask - 1) / ntask + align - 1) / align * align;
    *lo = i * chunk < total ? i * chunk : total;
    *hi = (i + 1) * chunk < total ? (i + 1) * chunk : total;
}

/* VTCM only (no HMX): for HVX code that wants the scratchpad. */
static unsigned int hk_vtcm_ctx;
static inline uint8_t *hk_vtcm_open(unsigned int bytes)
{
    compute_res_attr_t attr;
    if (HAP_compute_res_attr_init(&attr) || HAP_compute_res_attr_set_vtcm_param(&attr, bytes, 0))
        return NULL;
    hk_vtcm_ctx = HAP_compute_res_acquire(&attr, 1000000);
    return hk_vtcm_ctx ? HAP_compute_res_attr_get_vtcm_ptr(&attr) : NULL;
}
static inline void hk_vtcm_close(void)
{
    if (hk_vtcm_ctx) HAP_compute_res_release(hk_vtcm_ctx);
    hk_vtcm_ctx = 0;
}
#endif /* __hexagon__ */

#ifdef HEXKIT_HMX
/* ------------------------------------------------------------------ */
/* HMX                                                                  */
/*                                                                      */
/* HMX works only on VTCM, in 2 KB blocks of 32x32 FP16:                */
/*   activation crouton: 32 spatial (s) x 32 input channels (ic)        */
/*       element (s, ic)  at fp16 index (s/2)*64 + ic*2 + (s&1)         */
/*   weight block: 32 input channels x 32 output channels (oc)          */
/*       element (ic, oc) at fp16 index (ic/2)*64 + oc*2 + (ic&1)       */
/*   the result comes back in the activation layout (s, oc).            */
/* So each 128-byte vector holds two consecutive s (or ic) for all 32   */
/* of the other index, interleaved.                                     */
/* ------------------------------------------------------------------ */
#define HK_T      32
#define HK_BLK    2048
#define HK_BLK_H  (HK_BLK / 2)
#define HK_AIDX(s, ic)  (((s) >> 1) * 64 + (ic) * 2 + ((s) & 1))
#define HK_WIDX(ic, oc) (((ic) >> 1) * 64 + (oc) * 2 + ((ic) & 1))
#define HK_SP_MASK 0x1C                 /* YYYXX spatial mask, as in the manual */

/* Rt of activation.hf=mxmem(Rs,Rt)[:deep]: ncrouton croutons (deep if > 1),
 * all 32 input channels. */
static inline uint32_t hk_act_rt(int ncrouton)
{
    return ((uint32_t)(ncrouton - 1) << 11) | ((HK_SP_MASK >> 1) << 7)
         | (31u << 2) | ((HK_SP_MASK & 1) << 1);
}
/* Rt of weight.hf=mxmem(Rs,Rt): distance to the last 128 B vector, low
 * 7 bits set, for nblock consecutive weight blocks. */
static inline uint32_t hk_wgt_rt(int nblock) { return (uint32_t)nblock * HK_BLK - 1; }
/* Rt of mxmem(Rs,Rt):after.hf=acc: same spatial mask as the activation. */
static inline uint32_t hk_st_rt(void) { return ((HK_SP_MASK >> 1) << 7) | ((HK_SP_MASK & 1) << 1); }

typedef struct {
    unsigned int ctx;
    uint8_t *vtcm;
    unsigned int vtcm_bytes;
    int locked;                         /* 1 legacy hmx_lock, 3 hmx_lock3 */
    int use_mutex;
    compute_res_hmx_mutex_t mutex;
    int power_ctx;                      /* address = unique HAP_power client */
} hk_hmx_t;
static hk_hmx_t hk_hmx;

/* HMX instructions may only run inside this critical section on cDSPs
 * with autonomous preemption (lock3); state (bias, accumulators) can be
 * lost outside it, so load the bias again after every enter. */
static inline void hk_hmx_enter(void) { if (hk_hmx.use_mutex) hk_hmx.mutex.lock(hk_hmx.mutex.mutex); }
static inline void hk_hmx_exit(void)  { if (hk_hmx.use_mutex) hk_hmx.mutex.unlock(hk_hmx.mutex.mutex); }

/* HMX has its own power rail. Without this vote HMX instructions issue
 * but never complete, the core hangs on the first VTCM read of their
 * output, and the cDSP needs a reboot. */
static inline int hk_power_vote(int on)
{
    HAP_power_request_t req;
    int r1 = 0, r2;
    if (on) {
        memset(&req, 0, sizeof req);
        req.type = HAP_power_set_DCVS_v2;
        req.dcvs_v2.dcvs_enable = FALSE;
        req.dcvs_v2.set_dcvs_params = TRUE;
        req.dcvs_v2.dcvs_params.min_corner    = HAP_DCVS_VCORNER_NOM;
        req.dcvs_v2.dcvs_params.max_corner    = HAP_DCVS_VCORNER_TURBO;
        req.dcvs_v2.dcvs_params.target_corner = HAP_DCVS_VCORNER_TURBO;
        req.dcvs_v2.set_latency = TRUE;
        req.dcvs_v2.latency = 40;
        r1 = HAP_power_set(&hk_hmx.power_ctx, &req);
    }
    memset(&req, 0, sizeof req);
    req.type = HAP_power_set_HMX;
    req.hmx.power_up = on ? TRUE : FALSE;
    r2 = HAP_power_set(&hk_hmx.power_ctx, &req);
    LOG("power: clock vote rc=0x%x, HMX power %s rc=0x%x\n", r1, on ? "up" : "down", r2);
    return r2;
}

/* Acquire VTCM -> vote HMX power on -> lock HMX.  Returns the VTCM base
 * or NULL.  On this cDSP the resource manager reports autonomous
 * preemption: acquire allocates VTCM only and HMX is locked with
 * hmx_lock3, which hands back the critical-section mutex. */
static inline uint8_t *hk_hmx_open(unsigned int vtcm_bytes)
{
    unsigned int caps = 0, total = 0, avail = 0;
    compute_res_vtcm_page_t tl, al;
    int qrc = HAP_compute_res_query_capability(HAP_COMPUTE_RES_PREEMPTION_CAPABILITY, &caps);
    int autonomous = (qrc == 0) && (caps & HAP_COMPUTE_RES_AUTONOMOUS_PREEMPTION);
    if (HAP_compute_res_query_VTCM(0, &total, &tl, &avail, &al) == 0)
        LOG("VTCM: %u bytes total, %u available\n", total, avail);

    compute_res_attr_t attr;
    if (HAP_compute_res_attr_init(&attr) ||
        HAP_compute_res_attr_set_vtcm_param(&attr, vtcm_bytes, 0) ||
        (!autonomous && HAP_compute_res_attr_set_hmx_param(&attr, 1))) {
        LOG("compute_res attr setup failed\n"); return NULL;
    }
    hk_hmx.ctx = HAP_compute_res_acquire(&attr, 1000000);
    if (!hk_hmx.ctx) { LOG("HAP_compute_res_acquire(%u bytes) failed\n", vtcm_bytes); return NULL; }
    hk_hmx.vtcm = HAP_compute_res_attr_get_vtcm_ptr(&attr);
    hk_hmx.vtcm_bytes = vtcm_bytes;
    LOG("VTCM %u bytes at %p (%s HMX locking)\n", vtcm_bytes, (void *)hk_hmx.vtcm,
        autonomous ? "lock3" : "legacy");
    if (!hk_hmx.vtcm || hk_power_vote(1)) {
        HAP_compute_res_release(hk_hmx.ctx); hk_hmx.ctx = 0; return NULL;
    }
    int lrc;
    if (autonomous) {
        lrc = HAP_compute_res_hmx_lock3(hk_hmx.ctx, HAP_COMPUTE_RES_HMX_NON_SHARED,
                                        &hk_hmx.mutex, 1000000);
        if (!lrc) {
            hk_hmx.locked = 3;
            hk_hmx.use_mutex = hk_hmx.mutex.lock && hk_hmx.mutex.unlock;
        }
    } else {
        lrc = HAP_compute_res_hmx_lock(hk_hmx.ctx);
        if (!lrc) hk_hmx.locked = 1;
    }
    if (lrc) {
        LOG("HMX lock failed 0x%x\n", lrc);
        hk_power_vote(0); HAP_compute_res_release(hk_hmx.ctx); hk_hmx.ctx = 0;
        return NULL;
    }
    return hk_hmx.vtcm;
}

static inline void hk_hmx_close(void)
{
    if (!hk_hmx.ctx) return;
    if (hk_hmx.locked == 3)
        HAP_compute_res_hmx_unlock3(hk_hmx.ctx, HAP_COMPUTE_RES_HMX_NON_SHARED, &hk_hmx.mutex);
    else if (hk_hmx.locked == 1)
        HAP_compute_res_hmx_unlock(hk_hmx.ctx);
    hk_hmx.locked = 0; hk_hmx.use_mutex = 0;
    hk_power_vote(0);
    HAP_compute_res_release(hk_hmx.ctx);
    hk_hmx.ctx = 0;
}

/* Bias set for a plain product: per output channel, scale = 1.0 (FP16)
 * and no bias.  256 bytes in VTCM, loaded with Q6_bias_mxmem2_A. */
static inline void hk_bias_identity(uint32_t *bias)
{
    for (int oc = 0; oc < HK_T; oc++) {
        bias[oc]        = f32_to_f16(1.0f);     /* [15:0] scale, [31:16] out bias */
        bias[HK_T + oc] = 0;                    /* in bias, shape, extra bits     */
    }
}

/* One signed 32x32x32 tile through HMX vs. a float reference.  scratch
 * is 4 x 2 KB of VTCM.  Returns the number of values out of tolerance.
 * Always do this before trusting HMX: signed data catches the v75
 * convert that clamps negatives (GUIDE.md, lesson 3). */
static inline int hk_hmx_selftest(uint8_t *scratch)
{
    uint16_t *act  = (uint16_t *)scratch;
    uint16_t *wgt  = (uint16_t *)(scratch + HK_BLK);
    uint16_t *out  = (uint16_t *)(scratch + 2 * HK_BLK);
    uint32_t *bias = (uint32_t *)(scratch + 3 * HK_BLK);
    static float ref[HK_T * HK_T];
    unsigned long long seed = 99;
    for (int i = 0; i < HK_T * HK_T; i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        act[i] = f32_to_f16(((int)(seed >> 56) - 128) / 64.0f);
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        wgt[i] = f32_to_f16(((int)(seed >> 56) - 128) / 64.0f);
    }
    for (int s = 0; s < HK_T; s++)
        for (int oc = 0; oc < HK_T; oc++) {
            float acc = 0;
            for (int ic = 0; ic < HK_T; ic++)
                acc += f16_to_f32(act[HK_AIDX(s, ic)]) * f16_to_f32(wgt[HK_WIDX(ic, oc)]);
            ref[s * HK_T + oc] = acc;
        }
    hk_bias_identity(bias);
    memset(out, 0xff, HK_BLK);
    hk_hmx_enter();
    Q6_bias_mxmem2_A(bias);
    Q6_mxclracc_hf();
    Q6_activation_hf_mxmem_RR((uint32_t)(uintptr_t)act, hk_act_rt(1));
    Q6_weight_hf_mxmem_RR((uint32_t)(uintptr_t)wgt, hk_wgt_rt(1));
    /* the V81 manual's cvt.hf=acc + mxmem=cvt clamps negatives on v75 */
    Q6_mxmem_AR_after_hf(out, hk_st_rt());
    hk_hmx_exit();
    int bad = 0;
    for (int s = 0; s < HK_T; s++)
        for (int oc = 0; oc < HK_T; oc++) {
            float r = ref[s * HK_T + oc], g = f16_to_f32(out[HK_AIDX(s, oc)]);
            if (!(fabsf(g - r) <= fabsf(r) / 512.0f + 1.0f / 512.0f)) bad++;
        }
    LOG("HMX selftest: %d of %d values out of tolerance\n", bad, HK_T * HK_T);
    return bad;
}
#endif /* HEXKIT_HMX */

#endif /* HEXKIT_H */
