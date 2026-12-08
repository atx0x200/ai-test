# From scalar C to HMX on the Hexagon v75 cDSP

A hands-on path from a plain C matrix multiply to driving the HMX matrix unit at
4.7 TFLOP/s. Each lesson is one source file. Each one checks its own results and
prints its own timings. Every number in this guide was measured on this board's v75
cDSP. Where something comes from documentation instead, the text says so.

## The path

| Lesson | File | You learn | Headline |
|---|---|---|---|
| 0 | `00-hello.c` | running code on the cDSP; getting output and timings back | 19.2 MHz ticks, `LOG` = 1 ms |
| 1 | `01-scalar-gemm.c` | the matmul, loop order, and **the 32×32×32 tile loop nest that HMX implements** | 0.6 GFLOP/s scalar |
| 2 | `02-hvx-basics.c` | HVX vectors: FP32 math, FP16 converts, masks, reductions, VTCM, threads | 5–6× per technique |
| 3 | `03-hmx-tile.c` | HMX by hand: bring-up, layouts, one tile, deep vs. accumulate, timing | **4.75 TFLOP/s** |
| 4 | `04-hmx-gemm.c` | a real FP32 GEMM on HMX, scalar → HVX packing → prepacked weights → threads | 0.40 → 2738 GFLOP/s |
| 5 | `05-clinpack-hmx.c` (+ `05-clinpack-ir.c`) | a whole application: LU with the update on HMX, 11 optimization stages | 0.49 → 41 GFLOP/s |
| 6 | `06-dma.c` (+ `hexdma.h`) | user DMA: copies DDR ↔ VTCM while the cores compute; 1-D, 2-D, chains, cache bypass, limits | 30 GB/s, fully overlapped |

`hexkit.h` holds the pieces that later lessons reuse (logging and timing, FP16, HVX
helpers, a thread pool, HMX setup). Each piece is introduced in the lesson that
needs it.

```sh
make links                     # once: link the SDK's run_main_on_hexagon here
make 00-hello-run              # build lesson 0, run it on the cDSP, print output.txt
make 01-scalar-gemm-arm-run    # the same source built for the ARM, for comparison
make 04-hmx-gemm-run DEFS="-DM=256 -DK=2048"    # compile-time options
journalctl -f | grep CDSP0     # live LOG/FARF output while a program runs
```

## The machine, as it matters for matrix code

```
            ┌───────────── cDSP (v75) ─────────────────────────────────────┐
 DDR  ◀───▶ │ scalar core: several HW threads, FP32 + FP64                 │
 (GBs)      │   (FP64 multiply = ~6-packet dfmpy* sequence)                │
            │ HVX: 4 units x 128-byte vectors = 32 FP32 / 64 FP16 lanes    │
            │ HMX: matrix coprocessor, reads/writes VTCM only              │
            │      32x32 FP16 tiles, ~4.7 TFLOP/s measured                 │
            │ VTCM: 8 MB scratchpad, all of it available to one process    │
            └──────────────────────────────────────────────────────────────┘
```

Three facts shape every result below:

1. **HMX is so fast that it is almost never the bottleneck.** A 1024³ FP16 multiply
   needs 0.45 ms of HMX time. The time goes into getting data into and out of HMX's
   layout, and into everything around the matrix multiply.
2. **HVX moves the data and does everything else.** Conversion, layout, panels,
   solves and reductions all go here. It is fast on VTCM and slower on DDR.
3. **The scalar core is for control flow and FP64.** HVX has no FP64. Scalar loads
   and stores to VTCM are slow.

---

## Lesson 0: running on the cDSP (`00-hello.c`)

`run_main_on_hexagon 3 x.so` loads a shared object into a process on the cDSP
(domain 3) and calls its `main()`. Every lesson is run this way.

* **Output.** DSP stdio is forwarded to Linux over FastRPC, so `fopen("output.txt")`
  works. The file only appears on the Linux side after `fclose`, though. `LOG()` in
  `hexkit.h` writes to the file **and** to the system journal (FARF). The journal
  updates at once, so if a program hangs the DSP, `journalctl` still shows the last
  step it reached.
* **Time.** `ticks()` reads the 19.2 MHz hardware counter, and `MS()` converts to
  milliseconds. The lesson checks it against a 1 s sleep: 19,200,785 ticks.
* **Cost of output.** One `LOG` line takes about **1.2 ms** (a FastRPC round trip).
  Keep logging out of anything you time.
* **Architecture.** `0x8d75`, i.e. v75. The HMX manual in `docs/` is for **V81**.
  Lesson 3 shows where the two differ.

## Lesson 1: the scalar matmul, and the shape of HMX (`01-scalar-gemm.c`)

`C = A·B`, N = 512, FP32, the same source on both processors:

| version | cDSP scalar | ARM A78C (gcc -O2) | error vs. b |
|---|---|---|---|
| a `i-j-k` (dot products, B walked down a column) | 1479 ms, 0.18 GFLOP/s | 84 ms, 3.2 GFLOP/s | 0 |
| b `i-k-j` (inner loop walks rows of B and C) | 431 ms, **0.62 GFLOP/s** | 81 ms, 3.3 GFLOP/s | – |
| c tiled 32×32×32 | 518 ms, 0.52 GFLOP/s | 31 ms, **8.6 GFLOP/s** | 0 |
| d `i-k-j` on FP16-rounded inputs | 424 ms | 79 ms | **2.7·10⁻⁴** of max\|C\| |

What to take from it:

* **Loop order matters** on the DSP (3.4×): the inner loop has to walk memory
  contiguously. On the ARM, N = 512 fits in cache and hides the difference.
* **Tiling helps the ARM** (2.6×: the tile stays in L1, and gcc vectorizes the
  fixed 32-wide loop). It slightly hurts the DSP scalar core (more loop overhead).
  On the DSP, the tiled version is not there for speed. It is there because it is
  **exactly the structure HMX runs**:

```c
for (I = 0; I < N; I += 32)                 // C tile row
  for (J = 0; J < N; J += 32) {             // C tile column
    acc = 0;                                //   Q6_mxclracc_hf
    for (Kb = 0; Kb < N; Kb += 32)          //   "deep": up to 32 Kb per HMX instruction
      for (i, k, j in 0..31)                //   ┐ ONE HMX activation + weight pair
        acc[i][j] += A[I+i][Kb+k] * B[Kb+k][J+j];  // ┘ = 32768 multiply-adds
    C[I..][J..] = acc;                      //   Q6_mxmem_AR_after_hf
  }
```

* **FP16 has a price.** Rounding only the inputs to FP16 costs 2.7·10⁻⁴ relative
  error. HMX also rounds its output to FP16 (lesson 4: 4.9·10⁻⁴ in total). That is
  fine for inference. For a linear solve it depends on conditioning (lesson 5).
* The scalar cDSP runs at about 1/5 of the ARM. The DSP is not fast because of its
  scalar core.

## Lesson 2: HVX (`02-hvx-basics.c`)

Nine small lessons, each checked and timed:

| # | Lesson | Measured | Take-away |
|---|---|---|---|
| 1 | axpy on 1M floats (DDR), scalar vs `Q6_Vsf_*` | 7.3 ms → 1.2 ms (**6.3×**) | IEEE-float HVX (`-mhvx-ieee-fp`) gives the same results as scalar code. |
| 2 | `Vhf = vcvt(Vsf a, Vsf b)` and `Wsf = vcvt(Vhf)` | a → even halfwords, b → odd; lo = even, hi = odd | **The key to HMX packing** (lesson 4). Lane order also confirmed on `hexagon-sim -mv75`. |
| 3 | masked partial vector (`vsetq` + `vmux`) | – | No scalar head/tail loops for unaligned ranges. |
| 4 | scalar load of a line HVX just wrote | 7 ns vs 10 ns for another line | Cheap on v75. You don't need to design around it. |
| 5 | 32 lane broadcasts: scalar read + `vsplat` vs `vshuff` tree | 0.2 µs both | The tree (`bcast32`) keeps data in registers but isn't faster. |
| 6 | argmax \|x\| over 1M (`hvx_iamax`) | 7.1 ms → 1.5 ms (**4.9×**) | Integer compare on the abs bits + `vmux` of an index vector. |
| 7 | HVX axpy from DDR vs VTCM | 0.56 → 0.09 ms (**6.4×**) | Put HVX working sets in VTCM. |
| 7 | **scalar** reads, DDR vs VTCM | VTCM **3.6× slower** | Keep scalar loops off VTCM. |
| 8 | 4 accumulators: runtime-sized array vs compile-time constant | 3.6 → 1.2 µs (**3.0×**) | With a runtime size, clang keeps HVX arrays on the stack. Look for `vmem(r29…)` in hot loops. |
| 9 | axpy on 1, 2, 4 HVX threads (DDR) | 0.98 / 0.55 / 0.51 ms | A DDR-bound loop is saturated by 2 threads. Compute-bound code scales further (lesson 5). |

Times vary by roughly ±15% from run to run. The ratios are stable.

## Lesson 3: HMX by hand (`03-hmx-tile.c`)

This lesson uses no HVX, and all packing is scalar, so every byte stays visible. The
test data is small integers in [−2, 2]. Every exact answer then fits in FP16, and
the checks compare **exactly**: a mismatch is a bug, never rounding.

### Step 0: bring-up (`hk_hmx_open` / `hk_hmx_close`)

The order matters. Getting it wrong hangs the cDSP until a reboot.

1. `HAP_compute_res_acquire` for **VTCM**. This cDSP reports *autonomous preemption*
   (`HAP_compute_res_query_capability` → `0x6`), so acquire allocates VTCM only.
2. `HAP_power_set` with `HAP_power_set_HMX`, `power_up = TRUE`, plus a clock vote.
   **Without this, HMX instructions issue but never complete,** and the core hangs on
   the first read of their output.
3. `HAP_compute_res_hmx_lock3`. It returns a mutex, and every group of HMX
   instructions must run between `hk_hmx_enter()` and `hk_hmx_exit()`. HMX state
   (bias, accumulator) can be lost outside it, so **load the bias after every
   enter**. The legacy `hmx_lock()` hangs on this cDSP.

`hk_hmx_close` undoes all three in reverse. Every lesson logs each step.

### The vocabulary, mapped to `C = A·B`

| HMX term | in `C = A·B` (row-major) | per tile |
|---|---|---|
| spatial (s) | row of A and C | 32 |
| input channel (ic) | k, the summed index | 32 |
| output channel (oc) | column of B and C | 32 |
| activation crouton | 32×32 tile of A, 2 KB FP16 in VTCM | |
| weight block | 32×32 tile of B, 2 KB FP16 in VTCM | |
| accumulator | the C tile being summed, inside HMX | |

### Step 1: one tile, the layouts, five instructions

```
activation (s, ic)    fp16 index (s/2)*64 + ic*2 + (s&1)     HK_AIDX
weight     (ic, oc)   fp16 index (ic/2)*64 + oc*2 + (ic&1)   HK_WIDX
result     (s, oc)    same layout as the activation
```

Each 128-byte vector holds **two consecutive rows, interleaved**, for all 32 values
of the other index: (0,0) → 0, (1,0) → 1, (0,1) → 2, (1,1) → 3, (2,0) → 64.

```c
hk_hmx_enter();
Q6_bias_mxmem2_A(bias);                                 // output scale 1.0, no bias
Q6_mxclracc_hf();                                       // acc = 0
Q6_activation_hf_mxmem_RR(act_addr, hk_act_rt(1));      // A tile
Q6_weight_hf_mxmem_RR(wgt_addr, hk_wgt_rt(1));          // B tile; multiplies into acc
Q6_mxmem_AR_after_hf(out, hk_st_rt());                  // acc -> FP16 -> VTCM
hk_hmx_exit();
// a scalar read of out[] now waits until HMX has written it
```

Result: 0 of 1024 wrong. Note that activation and weight take a `uint32_t` address,
while the store takes a pointer.

### Step 2: K = 64, two ways

Columns 0–31 and 32–63 of A are two croutons, and rows 0–31 and 32–63 of B are two
weight blocks.

* **(a) one deep pair:** `Q6_activation_hf_mxmem_RR_deep(act, hk_act_rt(2))` +
  `Q6_weight_hf_mxmem_RR(wgt, hk_wgt_rt(2))`. The croutons (and blocks) must be
  **contiguous** in VTCM. One deep pair covers up to **32 croutons = 1024 values
  of k**.
* **(b) two ordinary pairs**, with no `mxclracc` between them. **The accumulator
  keeps adding until `mxclracc`**, which is how K > 1024 works (lesson 4 checks it
  at K = 2048).

Both give 0 of 1024 wrong.

### Step 3: 2×2 tiles

This is lesson 1's tiled loop nest with HMX in the middle. Croutons are stored
`[I][Kb]` and weight blocks `[J][Kb]`, so each C tile is one deep pair over a
contiguous run. Result: 0 of 4096 wrong. Lesson 4 is this loop at 1024³, plus fast
packing.

### Step 4: HMX runs asynchronously; time it by reading its output

Tiles of 32×32 with K = 1024 each (one deep pair per tile), on one thread:

| tiles | issue loop returns | last result readable | TFLOP/s |
|---|---|---|---|
| 1 | 0.0001 ms | 0.0006 ms | 3.66 |
| 4 | 0.0001 ms | 0.0019 ms | 4.47 |
| 16 | 0.0017 ms | 0.0072 ms | 4.67 |
| 64 | 0.0229 ms | 0.0283 ms | 4.74 |
| 1024 | 0.4468 ms | 0.4522 ms | **4.75** |

* A **short burst** (up to about 4 tiles here) returns at once while HMX works. That
  is the room for overlapping HVX work with HMX.
* A **long stream** is throttled to HMX's pace. The issuing thread waits in the loop
  itself, and the queue holds only a few µs of work.
* Either way, **stop the clock after reading HMX's last output.** Otherwise you
  measure only how long it took to issue the instructions.
* **Peak: 4.75 TFLOP/s FP16** (2·32·32·1024 flops per pair, about 0.44 µs per pair).

### v75 vs. the V81 manual

The manual's convert path, `cvt.hf = acc(Rs)` followed by `mxmem(Rs,Rt) = cvt`,
**clamps every negative result to 0 on v75** (we tried all 8 bias "shape" values).
The manual's own example uses only positive data, so it can't catch this. Use the
single instruction `Q6_mxmem_AR_after_hf` (`mxmem(Rs,Rt):after.hf = acc`), as every
lesson here does. These parts of the manual **do** match v75: the crouton and weight
layouts, the register fields, deep activation, and the `mxmem2` bias format.
Through `after_hf`, every bias-register field works as the manual's Figure 15
documents (checked by `ref/bias-probe.c`): per-channel scale and output bias, input
bias, all 8 shape functions, and the extra mantissa bits. Without a scale, a sum
beyond the FP16 range is stored as **NaN bit patterns**, not ±inf. Challenge 1
builds on this. Test with **signed** data. `hk_hmx_selftest` (used by lessons 4 and 5) does that for one
tile at startup.

## Lesson 4: a fast GEMM on HMX (`04-hmx-gemm.c`)

FP32 `C = A·B`, 1024³, row-major in DDR. This is the core operation of AI inference.

### The one rule that makes packing cheap

Lesson 2 showed that `vcvt(Vsf a, Vsf b)` produces exactly HMX's two-rows-per-vector
interleave. So:

> **Rule:** map the dimension that is contiguous in memory to HMX's "32 values"
> axis. Then two contiguous 32-float runs become one HMX vector in **one HVX
> instruction** (`hk_pack_cols`), and one result vector unpacks into two runs with
> one `Q6_Wsf_vcvt_Vhf`.

* **Row-major GEMM** (this lesson): spatial = row of A, input channel = k, output
  channel = column of B. Two rows of A make an activation vector, two rows of B a
  weight vector, and a result vector unpacks into two rows of C. No transposes.
* **Column-major LU** (lesson 5): compute the **transposed** product
  `A22ᵀ −= U12ᵀ·L21ᵀ` (spatial = column). Then two adjacent columns make one vector.

### The ladder

| step | total | GFLOP/s | pack A | pack B | HMX | unpack | vs scalar |
|---|---|---|---|---|---|---|---|
| 0 scalar FP32 | 5416 ms | 0.40 | | | | | 1× |
| 1 HMX, scalar packing | 89.4 ms | 24 | 23.4 | 23.3 | 0.46 | 42.2 | 61× |
| 2 + HVX packing | 1.45 ms | 1476 | 0.48 | 0.41 | 0.45 | 0.10 | 3700× |
| 3 + weights prepacked | 1.04 ms | 2063 | 0.48 | – | 0.46 | 0.10 | 5200× |
| 4 + A/C on 4 HVX threads | **0.78 ms** | **2738** | 0.21 | – | 0.45 | 0.12 | **6900×** |

Max error over max\|C\|: 4.9·10⁻⁴ for every HMX step (FP16 in, FP16 out).

* **Step 1:** HMX by itself is worth 61×, but 99% of that time is scalar data
  movement, the same packing lesson 3 does by hand.
* **Step 2:** HVX layout conversion is the single biggest win (61× over step 1).
* **Step 3:** in inference, weights are fixed. Pack them once at load time; only
  activations are packed per call.
* **Step 4:** activation packing scales across the HVX units. What remains is about
  half HMX and half data movement.

## Lesson 5: a whole application, LINPACK (`05-clinpack-hmx.c`)

`05-clinpack-ir.c` is the scalar starting point: Netlib's clinpack in FP64
(6.6 s, 0.11 GFLOP/s) and an FP32 LU with FP64 iterative refinement (2.0 s).
It also builds for the ARM.

`05-clinpack-hmx.c` uses LU with partial pivoting, n = 1024, NB = 64. The trailing
update `A22 −= L21·U12` (almost all of the 2/3 n³ flops) runs on HMX in FP16. The
panel and the triangular solve stay in FP32. Refinement is in FP64 until the HPL
scaled residual `‖Ax−b‖∞ / (ε (‖A‖∞‖x‖∞ + ‖b‖∞) n)` is below 16. The matrix is
HPL-MxP's diagonally dominant one (`-DDD`, the default): FP16 is not accurate enough
for clinpack's random matrix (cond ≈ 10³–10⁴, so refinement fails to converge).

| stage | total ms | GFLOP/s | × prev | panel | trsm | update | solve | resid | copy |
|---|---|---|---|---|---|---|---|---|---|
| 0 scalar | 1453 | 0.49 | | 67.4 | 73.8 | 1219.0 | 28.7 | 58.4 | 5.6 |
| 1 +HMX (scalar packing) | 511 | 1.40 | 2.84 | 66.8 | 73.0 | 307.9 | 18.9 | 38.9 | 5.6 |
| 2 +HVX pack (transposed) | 206 | 3.48 | 2.48 | 67.3 | 70.2 | **5.1** | 18.8 | 39.0 | 5.5 |
| 3 +HVX panel | 175 | 4.11 | 1.18 | **5.4** | 72.5 | 5.1 | 28.0 | 58.1 | 5.5 |
| 4 +HVX trsm | 79 | 9.05 | 2.20 | 5.4 | **5.3** | 5.1 | 19.0 | 38.9 | 5.5 |
| 5 +HVX solve | 63 | 11.4 | 1.26 | 5.4 | 5.2 | 5.1 | **2.8** | 38.9 | 5.5 |
| 6 +HVX pivot search | 61 | 11.7 | 1.03 | **3.5** | 5.2 | 5.1 | 2.8 | 39.0 | 5.5 |
| 7 +6 threads (FP64) | 25 | 29.0 | 2.48 | 3.5 | 5.2 | 5.1 | 2.8 | **6.8** | **1.2** |
| 8 +trsm on 4 HVX units | 22 | 32.5 | 1.12 | 3.5 | **2.4** | 5.1 | 2.8 | 6.8 | 1.2 |
| 9 +matrix in VTCM | **17.4** | **41.2** | 1.27 | 3.6 | 1.8 | **0.9** | 2.7 | 6.8 | 1.4 |
| 10 +HMX/HVX overlap | 17.4 | 41.3 | 1.00 | 3.6 | 1.8 | 0.9 | 2.7 | 6.8 | 1.4 |

"resid" is the FP64 residuals and "copy" is A → FP32. Stage 3 needed two refinement
steps instead of one, so its solve and resid columns are higher. The step count
shifts like this with small rounding differences.

**Where the 83× came from:**

| technique | stages | speedup | what it says |
|---|---|---|---|
| HMX for the O(n³) part | 1 | 2.8× | Necessary, but on its own HMX barely matters while data movement is scalar. |
| HVX layout conversion | 2 | 2.5× | The update dropped from 308 ms to 5 ms. |
| HVX for the O(n²·NB) kernels (panel, trsm, solve, pivot) | 3–6 | 3.4× | After HMX, **these are the application**. |
| QuRT threads for FP64 | 7 | 2.5× | HVX has no FP64, so the residual runs on scalar threads. |
| Multiple HVX units | 8 | 1.12× | trsm columns are independent. |
| VTCM residency | 9 | 1.27× | Only after every hot scalar loop was off the matrix (see below). |
| HMX/HVX overlap | 10 | 1.0× | No gain: HMX takes about 0.1 ms in total here, so there is nothing to hide. |

### The techniques behind stages 3–9

* **trsm as a small GEMM** (`trsm_hvx`): forward substitution makes each column wait
  on values just computed. Instead, invert the 64×64 unit-lower L11 once per panel.
  Then each U12 column is a sum of aligned vector products, `U12 = L11⁻¹·A12`.
* **Keep accumulators in registers** (`trsm_col`): the first HVX trsm took 21 ms.
  `NB` was a function argument, so clang put the accumulators on the stack
  (`vmem(r29…)` on every operation). With `NB` as a compile-time constant and
  `#pragma clang loop unroll(full)` it took 5 ms (lesson 2 #8 shows the effect in
  isolation). **Look at the asm.** We first blamed scalar-read stalls and DDR
  latency, and an `l2fetch` changed nothing.
* **Blocked triangular solve** (`lu_solve_hvx`): solve each 32×32 diagonal block on
  the scalar core, then apply it to the rest of `b` as an HVX GEMV.
* **Vector pivot search** (`hvx_iamax`): compare the abs bits as integers, keep a
  best value and an index per lane, and reduce 32 lanes at the end.
* **A thread pool** (`hk_pool_*`): creating a thread costs too much to do per call,
  so workers sleep on a `qurt_barrier`. 6 threads were best for scalar FP64 (4: 10 ms,
  6: 8.3 ms, 8: 9.6 ms for two residuals). Use 4 for HVX work, one per HVX unit.
* **FP64 on the scalar core** (`resid_task`): each FP64 multiply is a ~6-packet
  `dfmpyfix/dfmpyll/lh/hh` sequence. Processing 4 columns per pass gives 4
  independent chains: 8.2 → 6.8 ms.
* **VTCM, and its trap:** moving the matrix into VTCM *before* the pivot search was
  vectorized made the run **slower** (28.5 → 38.0 ms). The scalar pivot loop went
  from 5.4 to 20.9 ms on VTCM (lesson 2 #7), while the HVX update went from 5.2 to
  0.9 ms.

### Things that only an application teaches

* **A blocked LU needs LAPACK-style swaps inside each panel.** LINPACK leaves earlier
  L columns unswapped. That only works when swaps and eliminations interleave per
  column.
* **clinpack's `matgen` is singular for n > 128.** Its LCG (`3125·x mod 65536`) has
  period 16384. Both FP64 runs "passed" with a residual of exactly 0. Both files use
  a 64-bit LCG instead.
* **NB = 64 is the best block size** (LU 18.2 / 15.0 / 17.8 ms for NB = 32 / 64 / 128,
  measured on an earlier version).
* `make 05-clinpack-hmx-arm-run` emulates the HMX numerics on the ARM, so you can
  test convergence questions without the DSP.

**What is left (17.4 ms):** FP64 residuals 6.8 (40%, scalar-only by necessity),
panel 3.6, solves 2.7, trsm 1.8, copy 1.4, HMX update with its packing 0.9.
Possible next steps: lookahead (factor the next panel while the trailing update
runs), a larger n, or a residual that reads the matrix less often.

## Lesson 6: moving data without the cores, user DMA (`06-dma.c`)

The DMA engine copies memory on its own. You describe a copy in a 16- or
32-byte **descriptor**, hand a chain of descriptors to the engine, and check or
wait for completion later, while HVX and HMX keep computing. `hexdma.h` wraps
the Hexagon SDK's user-DMA library (`addons/compute/libs/userdma`). The library
is compiled from your SDK install; this repository contains none of its code.
Every wrapper is documented with a usage example, and every limit or behavior
it states is reproduced by this lesson.

```c
static hk_dma_desc d;                              // must outlive the copy
hk_dma_1d(&d, vtcm_buf, ddr_buf, bytes, 0);        // describe
hk_dma_start(&d);                                  // returns in < 1 µs
do_hvx_work();                                     // meanwhile
hk_dma_wait(&d, 1000);                             // done, or HK_DMA_ETIMEDOUT after 1 ms
```

**Bandwidth, DDR → VTCM, source not in cache** (step 2, GB/s):

| size | DMA | DMA, cache bypass | HVX, 1 thread | HVX, 4 threads | `memcpy` |
|---|---|---|---|---|---|
| 256 KB | 22.0 | 29.6 | 8.1 | 17.9 | 0.8 |
| 1 MB | 21.8 | 29.5 | 7.9 | 17.8 | 0.8 |
| 4 MB | 23.5 | 31.8 | 8.0 | 21.2 | 0.8 |

* **DMA beats four HVX threads, and it uses no thread at all.** `memcpy` into
  VTCM is 0.8 GB/s, because its scalar stores pay lesson 2's VTCM penalty.
* **It overlaps fully** (step 3): a 4 MB DMA (0.15 ms) plus an HVX loop on other
  VTCM data (0.18 ms) took 0.18 ms together, against 0.33 ms back to back.
* **Chains** (step 7): 16 descriptors of 256 KB, submitted at once. Panel 1 was
  usable after 0.012 ms, panel 16 after 0.16 ms. A consumer can start on the
  first panel while the rest are still copying. Ordered and unordered chains
  timed the same.
* **2-D descriptors** (step 4) gather a sub-matrix (rows of any width, any
  strides) into contiguous memory, or scatter it back. Byte alignment is free:
  odd offsets work.

**Three traps, each reproduced in the lesson:**

| trap | measured | wrapper's answer |
|---|---|---|
| sizes past the limits fail **silently**: success reported, data wrong | width 65536: 99.6% wrong; rows 65536: 99.6%; stride 131072: rows wrong (step 5) | `hk_dma_2d` checks `HK_DMA_MAX_*` and returns `HK_DMA_EINVAL` |
| **cache bypass** reads stale DDR when the CPU just wrote the source | 95.9% of a 1 MB copy stale; 0 after a flush (step 6) | bypass only with an explicit flag, plus `hk_dma_flush` / `hk_dma_invalidate` |
| a wrong descriptor never completes, so a plain wait loop **hangs** | – | `hk_dma_wait` / `hk_dma_wait_all` take a timeout (step 8) |

Without bypass, DMA is **coherent with the cache**: no flushes are needed
(step 6, third line). The SDK library is single-threaded underneath (one global
"last descriptor"), so `hexdma.h` lets only one thread submit, and returns
`HK_DMA_ETHREAD` to any other (step 8).

**Sources.** The instructions (`dmstart`, `dmlink`, `dmpoll`, `dmwait`,
`dmpause`, `dmresume`) are public: LLVM's `hexagon_protos.h` and the QEMU
Hexagon decoder list them (V68 and later, slot 0, one per packet). The
descriptor format isn't in any public manual we found, which is why
`hexdma.h` sits on the SDK library instead of building descriptors itself.

---

## Pitfalls checklist

| Symptom | Cause | Fix |
|---|---|---|
| cDSP hangs on the first HMX output read | HMX not powered | `HAP_power_set_HMX` before locking (lesson 3, step 0) |
| `hmx_lock` hangs | autonomous-preemption cDSP | `HAP_compute_res_hmx_lock3` + mutex |
| negative HMX results come back as 0 | V81 `cvt` path on v75 | `Q6_mxmem_AR_after_hf` |
| HMX results wrong after some other work | state lost outside the mutex | `hk_hmx_enter` + reload the bias |
| "Cannot select intrinsic … vcvt.hf.sf" | IEEE-float HVX not enabled | `-mhvx-ieee-fp` |
| HVX kernel 3–4× slower than expected | arrays sized at runtime → stack | compile-time sizes + `unroll(full)`; grep the asm for `vmem(r29` |
| moving data to VTCM made things slower | scalar loads/stores on VTCM | vectorize every loop that touches it first |
| HMX "takes 0.0001 ms" | timed only the issue | stop the clock after reading HMX output (lesson 3, step 4) |
| a timed loop is slow on its first run | first-touch page faults | touch the buffers before timing |
| benchmark residual is exactly 0 | clinpack's `matgen` period is 16384 (singular for n > 128) | 64-bit LCG |
| FP16 LU refinement never converges | cond(A) · 2⁻¹¹ ≳ 1 | well-conditioned input (HPL-MxP), or more precision |
| blocked LU wrong, unblocked fine | LINPACK-style swaps don't block | swap whole panel rows; the solve applies each panel's swaps first |
| a file the DSP wrote is empty after a hang | written only on `fclose` | `LOG` (FARF) + `journalctl -f` |
| DMA copy "succeeds" but the data is wrong | size past a DMA limit, or bypass without a flush | use `hexdma.h` (it checks), and `hk_dma_flush` before bypass reads (lesson 6) |

## Toward AI workloads

What carries over directly:

* **Linear layers are GEMMs:** activations are the spatial axis, and weights are HMX
  weights. Use lesson 4's row-major mapping, and prepack the weights once at load
  time (step 3).
* **FP16 output** is the normal case for inference. Lesson 2's convert turns it back
  into FP32 at no extra cost when it's needed.
* **Elementwise work and reductions** (activation functions, softmax, layer norm,
  argmax) belong on HVX: lesson 2 #1, #3 and #6, plus the thread pool.
* **Per-channel scale, bias and ReLU fuse into the HMX convert** through the bias
  register (verified on v75, lesson 3 notes). This is challenge 1. The scale is
  applied to the wide accumulator before rounding to FP16, so int8-style sums that
  overflow FP16 still come out right.

Not covered yet (all unverified on this board):

* **Weights larger than VTCM** (any real model) must be streamed through VTCM. The
  usual approach: store them prepacked in HMX layout in DDR, and copy panels in (HVX
  copy or DMA) while HMX works on the previous panel. Lesson 3 step 4 shows how
  little HMX work the queue holds, so the copy has to run on another thread.
* **INT8 and other HMX data types:** the manual describes them; this directory only
  uses FP16.
* **Attention** is two GEMMs plus a softmax. Its shapes (small M, large K) exercise
  the K > 1024 accumulation from lesson 3 step 2.
