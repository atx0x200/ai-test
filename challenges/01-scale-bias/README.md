# Challenge 1: a fused linear layer

**Goal:** implement `hx_linear` (declared in `../hx.h`) on the v75 cDSP:

```
C[i][j] = f( scale[j] · Σₖ A[i][k]·B[k][j] + bias[j] )      f = identity, or ReLU if relu = 1
```

This is a linear layer with per-output-channel dequantization scale and bias,
plus an optional ReLU. It's the most common operation in inference. The point of
the challenge is to make **HMX itself** apply the scale, the bias and the ReLU, as
part of converting its accumulator to FP16. To do that you'll use the HMX **bias
register**, which the lessons so far only ever set to "scale 1, no bias".

New to the concepts? Read [chapter.md](chapter.md) first.

Write your solution in `solution.c` (it starts as a stub that compiles), then run:

```sh
make grade-01                 # writes scorecard.md / scorecard.json in this directory
```

## Before you start

* Lessons 3 and 4 (`03-hmx-tile.c`, `04-hmx-gemm.c`) and GUIDE.md show the HMX
  data path you'll need: layouts, deep activation, HVX packing, timing.
* `AGENTS.md` lists the rules that hang the cDSP or corrupt results if broken.
  Read it before writing HMX code.
* The bias register is described in the V81 HMX manual (`docs/`), §2.3
  "Convert transfer instruction". The convert is
  `out = round( shape(ACC + bᵢ) · s + bₒ )`, where ACC is HMX's wide (37-bit)
  accumulator.

**Verified on this v75** (store `Q6_mxmem_AR_after_hf`, bias load
`Q6_bias_mxmem2_A`):
* The 64-bit per-channel layout in manual Figure 15 works as documented: scale,
  output bias, input bias, all 8 shape functions, and the extra mantissa bits.
* With scale 1, a sum beyond the FP16 range comes out as NaN bit patterns
  (not ±inf). The same sum scaled inside HMX is correct.

As everywhere on v75: **don't use the manual's `cvt.hf = acc` + `mxmem = cvt`
pair** (it clamps negative results to 0).

## The contract

* Inputs and outputs, limits and error codes are in `../hx.h`, which is the
  authority. In short: M, N multiples of 32 up to 1024; K a multiple of 32 up to
  4096; A and B together fit in VTCM as FP16 (M·K + K·N ≤ 2²¹). Return
  `HX_EINVAL` for shapes outside the limits.
* `hx_init` / `hx_fini` are yours too (the stub already gets HMX correctly).
  Everything `hx_init` takes, `hx_fini` must give back.
* Don't modify the inputs, and don't write outside `C`. The grader checks both.
* Each call may be given different `scale` / `bias` values, and the same `A`
  and `B`.

## How it is graded

`make grade-01` (see `../README.md` for the general process):

* **Correctness:** an FP64 reference built from the FP16-rounded inputs. Per
  element, `|C − ref| ≤ 2⁻⁹·|ref| + 2⁻¹²·(|s|·Σₖ|aₖbₖ| + |b|)`. The scorecard
  reports the worst error as a fraction of that bound.
  * The tests cover: one tile; ReLU; negative and zero scales; rectangular
    shapes; K > 1024; int8-style data whose sums overflow FP16; repeated calls
    with new scale/bias; rejecting bad shapes.
  * Data is random, with a new seed every run.
* **Static checks:** builds with `-Wall -Werror`. Must use `Q6_bias_mxmem2_A`
  and `Q6_mxmem_AR_after_hf`. Must not use the `cvt` store pair or the legacy
  HMX lock. HVX stack traffic is reported.
* **Robustness:** after `hx_fini`, HMX must open again and pass its self-test,
  and lesson 00 must run cleanly.
* **Performance:** median of 5 calls, with ReLU on, on three shapes. Each call
  includes converting A **and B** from FP32 (prepacked weights come in a
  later challenge).

| shape | good ≤ | excellent ≤ |
|---|---|---|
| 1024 × 1024 × 1024 | 3.0 ms | 1.3 ms |
| 128 × 512 × 2048 | 1.1 ms | 0.48 ms |
| 32 × 1024 × 1024 | 1.1 ms | 0.47 ms |

Any correct solution gets at least "pass". The tiers come from our own solution
on this board.

`rubric.md` lists what a reviewer looks at beyond the grader.
