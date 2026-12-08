# Chapter 1: Let HMX finish the job (fused scale, bias and ReLU)

> **Status: ready.** The spec is in [README.md](README.md); grade with `make grade-01`.
> Background: lessons 3 and 4, and the [glossary](../GLOSSARY.md).

## What you will build

A **linear layer**: the matrix multiply at the heart of every neural network,
plus the small per-column correction that real layers apply afterwards:

```
            K                     N                        N
        ┌───────┐             ┌───────┐               ┌───────┐
      M │   A   │   ×       K │   B   │   →         M │   C   │     C[i][j] = f( scale[j]·(A·B)[i][j] + bias[j] )
        └───────┘             └───────┘               └───────┘
   activations (inputs)     weights (fixed)       outputs, one column per
                                                   "output channel" j
                             scale[0..N-1]  bias[0..N-1]   f = identity or ReLU
```

You already know how to compute `A·B` on HMX (lessons 3 and 4). In this
challenge, HMX applies the **scale, the bias and the ReLU itself**, in the same
instruction that writes its result out. It costs no extra pass over the data.
For some inputs it is also the only way to get the right answer at all.

## 1. Why layers have a per-channel scale and bias

Two everyday reasons, one for each challenge track:

**Dequantization (LLMs).** Weights are often stored as small integers to save
memory (challenge 6). Column j of B is stored as integers `q` plus one real
number `scale[j]`, with `B[k][j] ≈ scale[j] × q[k][j]`. Since `scale[j]` is the
same for the whole column, it can be pulled out of the sum:

```
C[i][j] = Σₖ A[i][k] · scale[j]·q[k][j]  =  scale[j] · Σₖ A[i][k]·q[k][j]
                                              ▲            ▲
                                     apply once per    an ordinary matrix
                                     output value      multiply on integers
```

**Batch-norm folding (CNNs).** A trained CNN layer is often followed by "batch
normalization", `y = γ·(x − μ)/σ + β`, with per-channel constants. That is just
`y = (γ/σ)·x + (β − γμ/σ)`: a per-channel scale and bias. (More in chapter 8B.)

**ReLU**, `max(x, 0)`, is the most common activation function. It usually
comes right after the bias.

## 2. The problem: FP16 is a small number system

> **FP16** (half precision): 1 sign bit, 5 exponent bits, 10 fraction bits.
> About 3 significant decimal digits; the largest finite value is **65504**.

HMX multiplies FP16 inputs but **adds them up in a much wider internal format**:
the 37-bit floating-point **accumulator**. Only at the very end does it round the
sum to FP16 and write it to VTCM. That last step is called the **convert**.

Now consider int8-style data: values up to ±127 in A and B, K = 1024. One output
is the sum of 1024 products of up to 127 × 127 = 16129, which can reach millions:

```
                   accumulator (wide)        FP16 output            × scale (1/4096)
  plain store:     2,500,000          ──▶    NaN (overflow)  ──▶     garbage
  fused:           2,500,000  × scale ──▶    610.35          ──▶     (done)
                              └── inside HMX, before rounding to FP16
```

✅ **Measured on this board** (`ref/bias-probe.c`): with scale = 1, an accumulated
value above 65504 is written as **NaN bit patterns**, not ±inf. With the scale
applied inside HMX, the same tile is exact. So for this kind of data, applying
the scale afterwards on HVX is **not an optimization you skipped. It's wrong.**
The grader has tests that check exactly this.

## 3. The convert pipeline

The manual (§2.3, "Convert transfer instruction") describes what happens to
every accumulator value on its way out. Drawn as a pipeline:

```
  ACC (37-bit) ──▶ (+ input bias bᵢ) ──▶ shape( ) ──▶ (× scale s) ──▶ (+ output bias bₒ) ──▶ round ──▶ FP16
                     per channel          per channel   per channel     per channel                    to VTCM
```

As one formula:  **`out = round( shape(ACC + bᵢ) · s + bₒ )`**

Every one of the 32 output channels in a tile has **its own** `bᵢ`, shape, `s`
and `bₒ`. These live in the **bias register**, which you load from VTCM before
the store.

**Shape functions:** the manual lists eight, chosen by a 3-bit field: `x`,
`min(x,0)`, `max(x,0)`, `|x|`, and the negatives of those four.
`max(x, 0)` is ReLU.

✅ Verified on this v75: every field and all 8 shapes behave exactly as the
formula says, through the store you already use, `Q6_mxmem_AR_after_hf`.

## 4. The bias register, byte by byte

A **bias set** is 256 bytes in VTCM: 64 bits for each of 32 output channels. It
is split into two 128-byte vectors, so that each vector holds the same half of
every channel's entry:

```
 VTCM, 256-byte aligned
 ┌──────────── vector 0 (bytes 0..127) ────────────┐┌──────────── vector 1 (bytes 128..255) ───────────┐
 │ word 0   word 1   ...  word 31                  ││ word 32   word 33  ...  word 63                  │
 │ ch 0     ch 1          ch 31   (low 32 bits)    ││ ch 0      ch 1          ch 31  (high 32 bits)    │
 └─────────────────────────────────────────────────┘└──────────────────────────────────────────────────┘

 low word  (word oc):        bits 31..16 = output bias (FP16)      bits 15..0 = scale (FP16)
 high word (word 32 + oc):   bits 31..16 = input bias (FP16)
                             bits 15..11 = input bias: 5 extra mantissa bits
                             bits 10..8  = shape (0..7)
                             bits  7..4  = output bias: 4 extra mantissa bits
                             bits  3..0  = scale: 4 extra mantissa bits
```

**Extra mantissa bits.** The scale isn't limited to FP16 precision. Its 4 extra
bits continue the FP16 fraction, which makes it a 20-bit float: FP16's 10 fraction
bits plus 4 more. ✅ Measured: FP16 1.0 with extra = 5 behaves as 1 + 5/16384.

```c
/* build one channel's entry (pseudo-code; you'll write the real encoder) */
low  = fp16(scale) | fp16(out_bias) << 16;
high = scale_extra | out_bias_extra << 4 | shape << 8 | in_bias_extra << 11 | fp16(in_bias) << 16;
bias_set[oc]      = low;
bias_set[32 + oc] = high;
```

The simplest correct encoder puts the FP16 value in the 16-bit field and zeros
in the extra bits. Use the extra bits only once that works.

## 5. One bias set per 32 columns

One bias set covers 32 output channels, which is exactly one column of tiles.
So the loop over C tiles loads a new set whenever the tile column changes:

```c
hk_hmx_enter();                                   // HMX critical section
for (J = 0; J < N/32; J++) {                      // column of tiles = output channels 32J..32J+31
    Q6_bias_mxmem2_A(bias_sets + J * 256 bytes);  // this column's 32 scale/bias/shape entries
    for (I = 0; I < M/32; I++) {                  // row of tiles
        Q6_mxclracc_hf();
        for (each chunk of up to 32 k-blocks)     // deep: K up to 1024 per pair
            Q6_activation_hf_mxmem_RR_deep(A tile row I, ...);
            Q6_weight_hf_mxmem_RR(B tile column J, ...);
        Q6_mxmem_AR_after_hf(C tile (I,J), ...);  // convert WITH this column's bias set
    }
}
hk_hmx_exit();
```

Compare this with `hmx_all()` in lesson 4. The only differences are the loop
order (J outside, so each bias set is loaded once) and the bias load.

## 6. The puzzle: ReLU when the scale is negative

You want `relu(s·x + b)`, where x is the accumulator. HMX gives you
`shape(x + bᵢ)·s + bₒ`. The shape is applied **before** the scale. Can you
match the two?

Work the positive case first. If `s > 0`, factor out s:

```
relu(s·x + b) = max(s·x + b, 0) = max(s·(x + b/s), 0) = s · max(x + b/s, 0)
                                                        ▲      ▲      ▲
                                                        s   shape=max  bᵢ = b/s,  bₒ = 0
```

Now **you** work out `s < 0` and `s = 0` before asking an LLM. Hint: multiplying
by a negative number flips `max` into something else. The grader uses negative
and zero scales on purpose, and a naive "always use max" solution fails it. We
checked.

> **Check yourself**
> 1. Why can't you simply set shape = max and output bias = b for ReLU?
> 2. What do `bᵢ`, shape, `s` and `bₒ` have to be when `s = 0`?
> 3. The spec limits `|bias / scale| ≤ 2¹⁵` when ReLU is on. Which field would
>    overflow without that limit?

## 7. Where the time goes

Our reference solution, 1024×1024×1024 on this board (✅ measured):

```
 bias table   █ 0.07 ms    (after fixing a 0.53 ms version, see below)
 pack A       ████ 0.20
 pack B       ██████ 0.31
 HMX          █████████ 0.45
 unpack C     ███ 0.13                     total ≈ 1.16 ms ≈ 1.85 TFLOP/s
```

There's a lesson in the first line. The first version built the bias table with
the scalar `f32_to_f16()` helper, about 9 conversions per channel. That took
**0.53 ms, more than HMX itself**. Encoding the bits directly from the FP32
representation brought it down to 0.07 ms. Small "setup" loops on the scalar
core add up.

## 8. Pitfalls

| Symptom | Likely cause |
|---|---|
| Results right for the first 32 columns, wrong after | one bias set reused for every column tile |
| ReLU tests fail only with negative scales | shape = max for every sign (§6) |
| NaN in the int8-style tests | the scale was applied after HMX instead of in the convert |
| Correct the first call, wrong when called again with new scales | the bias table was built once and cached |
| cDSP hangs | HMX used outside `hk_hmx_enter/exit`, or `hx_init` was changed to skip `hk_hmx_open` (see AGENTS.md) |
| Bias load faults or is ignored | bias set not 256-byte aligned in VTCM |

## 9. Working with your LLM

Give your agent the context it can't guess. A good first message:

> Read `AGENTS.md`, `challenges/hx.h`, `challenges/01-scale-bias/README.md` and
> this chapter, plus `04-hmx-gemm.c` for the data path. Implement `hx_linear` in
> `challenges/01-scale-bias/solution.c`. Apply scale, bias and ReLU through the
> HMX bias register, not on HVX. First explain how you'll set the bias fields for
> s > 0, s < 0 and s = 0, and wait for my OK. Then implement it, run
> `make grade-01`, and fix any failures without editing the grader.

Asking for the plan first matters. If the agent's bias-field reasoning is wrong,
it's cheaper to catch it in a paragraph than after a grader run.

## Terms introduced

accumulator · bias register / bias set · convert · dequantization · extra
mantissa bits · linear layer · output channel · shape function. See the
[glossary](../GLOSSARY.md).
