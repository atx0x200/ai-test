# Chapter 3: When not to use HMX (GEMV, small batches, prepacked weights)

> **Status: planned.** The concepts below are ready. The spec, grader and tiers
> come after we solve it ourselves. Claims marked ⚠️ are not yet verified on
> this board. Background: lessons 2 and 4, chapter 1.

## What you will build

1. **Prepacked weights:** convert a weight matrix to HMX layout **once**, and
   reuse it on every call (lesson 4, step 3, made into an API).
2. **An HVX GEMV** for `M = 1`: one input row times the weight matrix.
3. **A dispatcher** that picks HVX or HMX for each batch size M, based on a
   crossover point **you measure**.

Proposed API (final form comes with the spec):

```c
typedef struct hx_weights hx_weights;                         // opaque, owned by you
int hx_weights_pack(const float *B, int K, int N, hx_weights **w);
int hx_linear_w(const float *A, const hx_weights *w, const float *scale,
                const float *bias, float *C, int M, int relu); // picks HVX or HMX
void hx_weights_free(hx_weights *w);
```

## 1. Two ways to be slow: compute and memory

Every kernel needs some **arithmetic** and some **data movement**. Whichever one
takes longer sets the speed. This is the **roofline model**:

```
time ≈ max( flops / peak_flops ,  bytes / bandwidth )
```

> **Arithmetic intensity** = flops ÷ bytes moved. High intensity means the
> kernel is limited by compute; low intensity means it's limited by memory.

For this board:

| | value | source |
|---|---|---|
| HMX peak, FP16 | 4.75 TFLOP/s | ✅ lesson 3, step 4 |
| DDR bandwidth (HVX, 4 threads) | ≈ 24 GB/s | derived from lesson 2 #9: 12 MB moved in 0.51 ms. ⚠️ Not a dedicated bandwidth test. |
| **ridge point** | 4.75·10¹² ÷ 24·10⁹ ≈ **200 flops/byte** | below this, memory is the limit |

```
 perf
  ▲            ┌──────────────────────── HMX peak (compute-bound)
  │           /
  │          /   ← slope = bandwidth (memory-bound)
  │         /
  │        /
  │  GEMV ●                         ● big GEMM
  └──────┴─────────────┴──────────────────▶ arithmetic intensity (flops/byte)
        ~1           ~200
```

## 2. Why M = 1 is different

A GEMV with FP16 weights does 2 flops (one multiply-add) per weight, and each
weight is 2 bytes. **Intensity ≈ 1 flop/byte, 200× below the ridge.** No matter
how fast the math unit is, the time is the time it takes to read the weights:

```
 4096 × 4096 FP16 weights = 32 MB   →   32 MB ÷ 24 GB/s ≈ 1.4 ms     (⚠️ estimate)
```

And on HMX, M = 1 wastes most of the tile:

```
 HMX tile: 32 rows ("spatial") × 32 columns
 ┌────────────────────────────────┐
 │ row 0: your one input          │  ← useful
 │ rows 1..31: padding (zeros)    │  ← computed anyway: 31/32 of HMX's work is wasted
 └────────────────────────────────┘
```

Wasting HMX compute doesn't matter much here, because memory is the bottleneck
anyway. What matters is everything **around** HMX: packing, VTCM traffic, call
overhead. ✅ In challenge 1's grader, `32 × 1024 × 1024` took 0.41 ms, mostly
spent converting B to HMX layout on **every call**. B is 4 MB of FP32 that gets
read and converted each time, for only 67 MFLOP of math (about 14 µs at HMX
peak).

## 3. Fix 1: prepack the weights

Weights don't change between calls. Convert them once, at "model load" time:

```
 load time:    B (FP32, row-major, DDR) ──pack once──▶  W (FP16, HMX blocks)   keep it
 every call:   A ──pack──▶ croutons ─┐
                                     ├──▶ HMX ──▶ C
               W (already packed) ───┘
```

✅ Lesson 4 step 3 measured this at 1024³: total time 1.45 → 1.04 ms. For small
M, prepacking removes most of the per-call cost. **Where** the packed weights
live (DDR or VTCM) is a choice:
* VTCM is fast, but it's only 8 MB.
* DDR is unlimited, but each call has to copy the weights in. Chapter 4 makes
  that copy overlap with the computation.

## 4. Fix 2: GEMV on HVX

For one row x, `y[j] = Σₖ x[k] · W[k][j]`. Organize it so that the **contiguous**
direction of W (along j) runs along the vector lanes. Every step is then an
"axpy" (`y += a·x`) on whole rows:

```
            j →  (contiguous in memory)
 W row 0  [ w00 w01 w02 ... ]  × x[0] ┐
 W row 1  [ w10 w11 w12 ... ]  × x[1] ├─ summed lane by lane into y
 W row 2  [ w20 w21 w22 ... ]  × x[2] ┘
 y        [  y0  y1  y2 ... ]
```

```c
for (j0 = my_slice_start; j0 < my_slice_end; j0 += 64) {     // 4 threads split j
    acc_lo = acc_hi = 0;                                       // 2 × 32 FP32 lanes = 64 columns
    for (k = 0; k < K; k++) {
        xk    = splat(x[k]);                                   // x[k] in every lane
        w     = load 64 FP16 weights W[k][j0 .. j0+63];
        w_lo, w_hi = convert FP16 → 2 × FP32 (Q6_Wsf_vcvt_Vhf);
        acc_lo += xk * w_lo;   acc_hi += xk * w_hi;
    }
    store acc_lo, acc_hi → y[j0 .. j0+63];
}
```

Every weight is read exactly once, which is the best a memory-bound kernel can
do. Store the weights as FP16, not FP32: half the bytes means about half the time.
(Lane order: lesson 2 #2 showed that `Q6_Wsf_vcvt_Vhf` puts the **even**
halfwords in the low vector. Account for that when you store `y`.)

## 5. The crossover: measure, don't guess

As M grows, intensity rises: each weight read is reused M times. At some M, HMX
becomes faster than HVX:

```
 time
  ▲   HVX ●    ●     ●      ●       ●        (grows ~linearly with M)
  │                    ╳ ← crossover M*
  │   HMX ●────●─────●──────●───────●        (nearly flat until compute matters)
  └───┬────┬─────┬──────┬───────┬──────▶ M
      1    2     4      8      16
```

The deliverable is the **measured** M* for a few shapes, and a dispatcher that
uses it. Expect the answer to depend on K and N. Report a table, not one number.

## 6. Pitfalls

| Symptom | Likely cause |
|---|---|
| GEMV far below the bandwidth estimate | weights read as FP32, or not contiguous along the lanes |
| GEMV slower with more threads | slices not aligned to 128 bytes, so threads share cache lines |
| prepacked version no faster for small M | still converting A (or B!) on the scalar core; vectorize it |
| crossover differs between runs | timing includes the first call (page faults, lesson 1); warm up first |

## 7. Check yourself

1. A GEMM with M = N = K = 1024 in FP16: how many flops, how many bytes of A and
   B, and what is its arithmetic intensity? Is it above the ridge?
2. Why does storing the GEMV weights in VTCM help less than you might expect, if
   they have to be copied there from DDR on every call?
3. At M = 8, what fraction of each HMX tile is doing useful work?

## 8. Working with your LLM

> Read `AGENTS.md`, this chapter, lesson 4 and my challenge 1 solution. First
> write a benchmark: HVX GEMV vs my HMX `hx_linear` for M = 1, 2, 4, 8, 16, 32,
> with K = N = 1024 and 4096, and prepacked weights for both. Report a table.
> Don't build the dispatcher until we've looked at the table together.

Splitting the work into "measure" and then "decide" stops the agent from
hard-coding a threshold it read somewhere.

## Terms introduced

roofline · arithmetic intensity · ridge point · memory-bound / compute-bound ·
GEMV · prepacked weights · crossover · dispatcher. See the
[glossary](../GLOSSARY.md).
