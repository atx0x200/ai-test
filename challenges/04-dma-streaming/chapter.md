# Chapter 4: DMA (streaming weights bigger than VTCM while HMX works)

> **Status: planned.** The concepts below are ready. The spec, grader and tiers
> come after we solve it ourselves. Measured numbers come from **lesson 6**
> (`make 06-dma-run`) unless another lesson is named. Claims marked ⚠️ are not
> yet verified on this board. Background: lessons 2 (#7, #9), 3 (step 4) and
> 6, chapter 3. API: `hexdma.h`.

## What you will build

A linear layer whose weights are **larger than VTCM**. The prepacked weights
(chapter 3's `hx_weights_pack`) stay in DDR, and the **DMA engine** brings them
into VTCM one panel at a time **while HMX computes on the previous panel**. Done
well, the copy costs almost nothing, because it hides behind the computation.

This is the course's DMA challenge. Along the way you will learn to describe
copies, chain them, wait on them safely, and avoid the two DMA traps that fail
without an error.

## 1. The size problem

HMX can only read VTCM, and VTCM is 8 MB. Real models are much larger:

| | weights (FP16) | fits in 8 MB VTCM? |
|---|---|---|
| one 1024 × 1024 layer | 2 MB | yes |
| one 4096 × 4096 layer | 32 MB | no |
| TinyStories-15M (whole model, track A) | ≈ 30 MB | no |
| MobileNetV2 (whole model, track B) | ≈ 7 MB | barely, with no room for anything else |

So weights live in DDR (prepacked in HMX layout), and you copy one **panel** at a
time into VTCM.

> **Panel**: a slice of the weight matrix that fits in VTCM, for example 256
> output channels (8 tile columns) by all of K. If the packed weights are stored
> panel by panel, each panel is one contiguous block of DDR.

## 2. What a DMA engine is

So far every byte that moved was moved by a processor thread: a scalar loop,
or HVX loads and stores. A **DMA engine** (direct memory access) is a separate
piece of hardware that only copies. You hand it a description of a copy, and
it does the copy while your threads do something else.

```
   thread                         DMA engine                 memory
   ──────                         ──────────                 ──────
   fill in descriptor d
   hk_dma_start(&d)  ───────────▶ reads d
   (returns in < 1 µs)            copies src ──────────────▶ dst
   ... free to work ...           ...
                                  marks d done
   hk_dma_wait(&d, …) ◀─── sees done
   use dst
```

The description is called a **descriptor**: a small record in memory (16 bytes
for 1-D, 32 for 2-D) holding the source, destination, sizes and flags. You
never write its fields yourself. `hexdma.h` fills them in and checks the sizes.

✅ What the engine does here:

| | DDR → VTCM |
|---|---|
| DMA | 22–26 GB/s across runs (29–32 with cache bypass, §6) |
| HVX copy, 1 thread | 8 GB/s |
| HVX copy, 4 threads | 18–22 GB/s, and all four threads are busy |
| `memcpy` | 0.7–0.8 GB/s |
| `hk_dma_start` returns after | 0.0002 ms |
| 4 MB DMA + 0.18 ms of HVX work | 0.176 ms together, against 0.343 ms one after the other |

So DMA is the fastest copier on the board, and it costs no thread.

## 3. Describing copies: 1-D and 2-D

A **1-D** copy moves one contiguous run of bytes:

```
  src  ██████████████████████            hk_dma_1d(&d, dst, src, bytes, 0);
        │ bytes │
  dst  ██████████████████████
```

A **2-D** copy moves a rectangle: `rows` rows of `row_bytes` each. Rows start
`src_stride` bytes apart in the source and `dst_stride` bytes apart in the
destination. One descriptor can gather a tile out of a big matrix, or scatter
one back:

```
  m: 1024 FP16 columns, rows 2048 B apart       vtcm_tile: packed, rows 128 B apart
  ┌───────────────────────────────────┐
  │ row 96, col 128 ┌────┐            │          ┌────┐
  │                 │tile│ 32 rows    │  ──▶     │tile│ 32 rows × 128 B
  │                 └────┘ × 64 values│          └────┘
  └───────────────────────────────────┘

  static hk_dma_desc d;
  hk_dma_2d(&d, vtcm_tile, 64 * 2,                    // dst, dst stride
            m + 96 * 1024 + 128, 1024 * 2,            // src, src stride
            64 * 2, 32, 0);                           // row bytes, rows, flags
```

✅ Lesson 6 step 4 runs exactly this gather (it's the example in `hexdma.h`)
and the matching scatter: no value wrong, and no byte outside the tile
touched.

### The silent limits

✅ Past these sizes the engine **reports success and leaves wrong data**
(lesson 6, step 5):

| | limit | one past the limit |
|---|---|---|
| 2-D row bytes | 65535 | 130560 of 131072 bytes wrong |
| 2-D rows | 65535 | 1044480 of 1048576 bytes wrong |
| 2-D strides | 65536 | 384 of 512 bytes wrong |
| 1-D bytes | 8 MB − 128 tested, all correct | not tested further |

`hk_dma_1d` and `hk_dma_2d` return `HK_DMA_EINVAL` past these limits. That's
why the rules say to use the wrappers, never the raw SDK calls.

## 4. Chains and the life of a descriptor

You can hand the engine several descriptors at once. They form a **chain**, and
the engine works down it. Each descriptor is marked done separately, so you
can use panel 1 while panels 2–16 are still arriving:

```
  hk_dma_submit(list, 16)
  engine:  [P1][P2][P3] … [P16]
            ▲    ▲
            │    └ hk_dma_wait(&d[1]) returns here
            └ hk_dma_wait(&d[0]) returns here: start HMX on P1
```

✅ 16 panels of 256 KB: panel 1 is ready after 0.012 ms, panel 8 after
0.081–0.084 ms, panel 16 after 0.160–0.166 ms (lesson 6, step 7).

A descriptor goes through these states:

```
   [ yours ] ──hk_dma_start/submit──▶ [ the engine's ] ──done──▶ [ yours ]
       ▲                                     │
       │       don't touch it, reuse it      │
       │       or let it go out of scope     │
       └──────── hk_dma_done / hk_dma_wait ◀─┘
```

Three rules follow from this:

* **Keep descriptors alive until they're done.** Make them `static`, or put
  them in a struct that outlives the copy. A descriptor on the stack of a
  function that returns while the copy is running is a bug.
* **Wait with a timeout.** `hk_dma_wait(&d, timeout_us)` returns
  `HK_DMA_ETIMEDOUT` instead of hanging. ✅ Waiting 500 µs on a descriptor
  that was never started returned −3 after 0.500 ms (step 8).
* **One thread does all the DMA.** The SDK library behind `hexdma.h` remembers
  the last descriptor in a single global variable. `hexdma.h` returns
  `HK_DMA_ETHREAD` when a second thread tries (step 8). ⚠️ Whether each
  hardware thread has its own engine is unverified.

## 5. Who does the copying?

The copy has to run on **someone other than the thread issuing HMX
instructions**. ✅ Lesson 3, step 4: HMX's instruction queue holds only a few
microseconds of work. In a long stream, the issuing thread waits inside the
issue loop, so that thread can't also run a copy loop.

DMA solves this without a second thread. The HMX thread only **starts** copies
(under 1 µs each) and **waits** on them. Keep an HVX copy on a second thread
(`hk_pool`) as the baseline you have to beat.

```c
// double buffering with DMA (sketch; hexdma.h, lesson 6)
static hk_dma_desc d[2];                                     // static: outlives each copy
hk_dma_1d(&d[0], buf[0], panel_ddr(0), PANEL_BYTES, 0); hk_dma_start(&d[0]);
for (p = 0; p < npanels; p++) {
    if (p + 1 < npanels) {                                   // next panel into the other buffer
        hk_dma_1d(&d[(p + 1) % 2], buf[(p + 1) % 2], panel_ddr(p + 1), PANEL_BYTES, 0);
        hk_dma_start(&d[(p + 1) % 2]);
    }
    if (hk_dma_wait(&d[p % 2], 10000) != HK_DMA_OK) return HX_EFAIL;   // panel p has landed
    run HMX tiles on buf[p % 2]; read their last output;     // HMX done with buf[p % 2]
}
```

Notice the order: the next copy goes into the buffer that HMX finished with on
the **previous** iteration, so the sketch is already safe. Section 7 explains
why "finished" has to mean "its last output was read".

```
 time ─────────────────────────────────────────────▶
 buf 0   DMA P0 │ HMX P0 ▓▓▓▓▓▓│ DMA P2 │ HMX P2 ▓▓▓▓▓▓│
 buf 1          │ DMA P1       │ HMX P1 ▓▓▓▓▓▓│ DMA P3 │ HMX P3
                                         total ≈ first copy + Σ max(copy, compute)
```

Compare the naive loop, which copies a panel, then computes it:

```
 copy    ████        ████        ████        ████
 HMX         ▓▓▓▓▓▓      ▓▓▓▓▓▓      ▓▓▓▓▓▓      ▓▓▓▓▓▓      total = Σ copy + Σ compute
```

## 6. Caches and the bypass trap

The engine can read DDR through the cache (the default) or **bypass** it
(`HK_DMA_BYPASS_SRC` / `HK_DMA_BYPASS_DST`). Bypass is faster, but the engine
then can't see data the processor wrote that is still sitting in the cache:

```
  CPU writes src ──▶ [ cache: new data ]      [ DDR: old data ] ──bypass DMA──▶ VTCM (old!)
                            │ hk_dma_flush(src, n)
                            └──────────────▶  [ DDR: new data ] ──bypass DMA──▶ VTCM ✓
```

✅ Lesson 6, step 6, 1 MB that the CPU had just written:

| | stale bytes |
|---|---|
| bypass, no flush | 1004160 of 1048576 (95.8%) |
| bypass after `hk_dma_flush` | 0 |
| no bypass, no flush | 0 |

For this challenge, weights are packed once at load time. Flush them once
after packing, and every bypassed panel copy afterwards is safe. Use
`hk_dma_invalidate` on the destination when the DMA writes DDR that the CPU
will then read.

## 7. Hand-offs: when may a buffer be refilled?

Every weight buffer is always in one of these states:

```
        ┌──────── DMA fills ───────────┐
        ▼                              │
   [ EMPTY ] ──hk_dma_wait ok──▶ [ FULL ] ──HMX finished──▶ [ EMPTY ]
                                     ▲          │
                                     └ HMX reads┘
```

"HMX finished" needs care: HMX is **asynchronous** (lesson 3). The instructions
returning doesn't mean HMX has read the panel. A reliable signal is reading the
last output tile that used that panel, because that read waits for HMX. Start
the DMA into a buffer only after that read.

## 8. Will the copy hide? Do the arithmetic first

For an M × K by K × N layer with FP16 weights:

```
 copy time    = 2·K·N bytes ÷ DMA bandwidth
 compute time = 2·M·K·N flops ÷ HMX rate
 compute / copy = M × (DMA bandwidth ÷ HMX rate)
```

Using lesson 6's 23 GB/s and lesson 3's peak of 4.75 TFLOP/s, the ratio is
about M ÷ 200 (this is arithmetic from those two numbers, not a measurement).
So:

* **M ≥ ~200** (prefill, large batches): compute is longer, and the copies can
  hide completely. Measure **overlap efficiency**:
  `time with weights already in VTCM ÷ time when streaming` (1.0 is perfect).
* **M small** (decode): the copy is longer, and the layer is limited by
  bandwidth. Measure the **streaming rate**:
  `weight bytes ÷ total time`, compared with lesson 6's DMA bandwidth.

The real HMX rate in a full GEMM is below peak (lesson 4), so the crossover
moves lower in practice. Measure it.

## 9. Budgeting VTCM

Everything competes for 8 MB: two weight buffers, the packed activations, the
output tiles, the bias sets. Write the budget down before coding:

```
 VTCM 8 MB
 ┌──────────────┬──────────────┬───────────┬──────────┬──────┐
 │ weight buf 0 │ weight buf 1 │ A croutons│ C tiles  │ bias │
 │   2 MB       │   2 MB       │  ≤ 2 MB   │ ≤ 1 MB   │ 8 KB │
 └──────────────┴──────────────┴───────────┴──────────┴──────┘
```

A bigger panel means fewer hand-offs, but less room for activations. Making
the panel size a compile-time constant also helps the HVX code (lesson 2 #8).
More than two buffers (triple buffering) helps when copy times vary.

## 10. How it will be graded (planned)

The spec will follow challenge 1's pattern. What we plan to check:

| | check |
|---|---|
| static | `#include "hexdma.h"` and `hk_dma_wait` are required; raw `dma_*` SDK calls and `Q6_dm*` intrinsics are banned |
| correctness | signed data, against the FP32 reference, for weights both smaller and larger than VTCM (e.g. K = N = 4096: 32 MB FP16) |
| speed, large M | overlap efficiency at M = 256, K = N = 4096 |
| speed, small M | streaming rate in GB/s at M = 32, K = N = 4096 |
| robustness | after the run, the 00-hello health check, and no DMA still running |

Tiers will be set from our own solution, as for challenge 1.

## 11. Pitfalls

| Symptom | Likely cause |
|---|---|
| wrong results only when streaming | a buffer refilled before HMX finished reading it (§7) |
| wrong data, every call returned OK | a raw SDK call past a size limit (§3), or bypass without `hk_dma_flush` (§6) |
| garbage or a crash some time after a copy | the descriptor lived on the stack and went out of scope while running (§4) |
| `HK_DMA_ETHREAD` | DMA started from two threads; give one thread all the DMA work |
| no speedup from double buffering | waiting on the copy right after starting it, or copy time exceeds compute time for every panel (§8) |
| the copy is much slower than expected | a scalar copy loop (`memcpy` into VTCM: 0.7–0.8 GB/s); use DMA |
| a hang | a wait loop with no timeout on a descriptor that was never started; use `hk_dma_wait` |

## 12. Check yourself

1. Panel compute takes 0.3 ms and its copy takes 0.4 ms. What is the best
   overlap efficiency double buffering can reach? What would help?
2. Why does starting the next DMA right after the HMX instructions return
   cause corrupted results only *sometimes*?
3. How many panels of 256 output channels × K = 4096 FP16 fit in 4 MB?
4. You need a 32 × 32 FP16 tile from a row-major 4096-column matrix. Write the
   `hk_dma_2d` call. What happens if the matrix has 65536 columns?
5. Why does the bypass trap affect weights packed by the CPU, but not weights
   that a previous DMA copied into DDR?

## 13. Working with your LLM

> Read `AGENTS.md`, this chapter, lesson 3 step 4, lesson 6 and `hexdma.h`.
> Implement double-buffered weight streaming with `hexdma.h` (never the raw
> `dma_*` SDK calls). Report overlap efficiency for M = 256, K = N = 4096 and
> the streaming rate for M = 32, and compare both against an HVX-copy version
> on a second thread. Before coding, show me the VTCM budget, where each
> descriptor lives, and the order of DMA starts and waits for the first three
> panels.

When the agent's results are wrong only sometimes, ask it to draw the buffer
state diagram (§7) for the first two panels. Race conditions show up there
quickly. When results are wrong every time but no call failed, ask it to check
every size against §3 and every bypass flag against §6.

## Terms introduced

DMA · descriptor · 1-D / 2-D copy · stride · chain · cache bypass · flush /
invalidate · panel · double buffering · overlap efficiency · streaming rate ·
hand-off. See the [glossary](../GLOSSARY.md).
