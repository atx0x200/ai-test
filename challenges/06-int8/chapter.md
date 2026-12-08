# Chapter 6: Fewer bits (INT8 weights and quantization)

> **Status: planned.** The concepts below are ready. The spec, grader and tiers
> come after we solve it ourselves. Claims marked ⚠️ are not yet verified on
> this board. Background: chapters 1 and 3.

## What you will build

Linear layers whose weights are stored as **8-bit integers** plus a per-channel
scale. That's 4× smaller than FP32 and 2× smaller than FP16. Chapter 3 showed
that GEMV time is the time to read the weights, so half the bytes means roughly
**half the decode time**. You'll build a path that is guaranteed to work, and
then explore native integer HMX.

## 1. Quantization in one picture

> **Quantization**: represent real values as small integers times a scale:
> `x ≈ scale × q`.

```
 real weights of one output channel:   -0.82  -0.10   0.03   0.41   1.27
 scale = max|w| / 127 = 0.0100
 q = round(w / scale):                   -82    -10      3     41    127      ← int8, 1 byte each
 dequantized  q × scale:               -0.82  -0.10   0.03   0.41   1.27     (error ≤ scale/2)
```

* **Symmetric**: zero maps to q = 0, and the range is ±127. Common for weights.
* **Per-channel**: each output channel (column of B) has its own scale. That's
  much more accurate than one scale for the whole matrix, because channels can
  differ in size by orders of magnitude.
* **Asymmetric** (with a **zero point** z): `x ≈ scale × (q − z)`, with q in
  0..255. Common for activations, which are often all positive (after a ReLU).

The rounding error per weight is at most `scale/2`. Over a dot product of length
K, the errors partly cancel. The challenge has you measure the error, not just
assume it.

## 2. The key fact: int8 fits in FP16 exactly

FP16 represents every integer from −2048 to 2048 exactly, and that covers −127…127
with plenty to spare. Combine this with chapter 1:

```
C[i][j] = Σₖ A[i][k] · scale[j]·q[k][j]  =  scale[j] · Σₖ A[i][k] · q[k][j]
                                              ▲              ▲
                              the bias-register scale     an FP16 HMX product, with q
                              (challenge 1, verified)     converted to FP16 EXACTLY
```

So the **weight-only INT8 path** needs nothing new from HMX:

```
 DDR: q (int8, 1 B/weight) ──HVX: int8 → FP16──▶ VTCM weight blocks ──HMX FP16──▶ acc × scale[j] (bias register)
       stored 2× smaller          (exact)                                  dequant for free
```

HVX has a direct convert: `Q6_Whf_vcvt_Vb` turns 128 int8 lanes into two vectors
of 64 FP16. ⚠️ Its lane order (which bytes land in which vector) hasn't been
checked on this board. Check it the way lesson 2 #2 checked the float converts,
before you pack weights with it.

This combines with chapter 4: stream **int8** panels from DDR, so half the bytes
cross the bus.

## 3. Native integer HMX (exploratory)

The v75 header also has integer HMX instructions: activations as unsigned 8-bit
(`Q6_activation_ub_mxmem_RR…`), several weight formats (`Q6_weight_b_…`, `_sm_`,
`_sc_`, `_n_`, and so on), and integer stores (`Q6_mxmem_AR_after_ub`,
`…_sat_ub`, `…_uh_2x1`).

⚠️ **The manual in `docs/` documents only FP16** (§2.1.2). Layouts, the
accumulator width, how the integer stores use the bias register: all
undocumented here. Treat it the way we treated the bias register: write a
**probe** (one tile, known integer data, compare against exact integer sums),
and change one field at a time. `ref/bias-probe.c` is an example of the method.

If it works, both operands are 8-bit (**W8A8**). Asymmetric activations bring in
a zero point, and the algebra shows where it goes:

```
C[i][j] = s_a·s_w[j] · Σₖ (qa[i][k] − z) · qw[k][j]
        = s_a·s_w[j] · ( Σₖ qa·qw  −  z · Σₖ qw[k][j] )
                         ▲              ▲
                  integer HMX product   a per-column constant: precompute it once
                                        and fold it into the bias (chapter 1 again)
```

## 4. Measuring accuracy

Use an FP64 reference computed from the **original FP32 weights** and report two
numbers:

* **quantization error**: your INT8 result vs the FP64 reference;
* **kernel error**: your INT8 result vs an FP64 computation on the *dequantized*
  weights (`scale × q`). This one should be tiny. If it isn't, the kernel is
  wrong, not the quantization.

Separating the two keeps a kernel bug from hiding behind "quantization is
lossy".

## 5. Pitfalls

| Symptom | Likely cause |
|---|---|
| results off by a constant per column | zero point term missing (asymmetric case) |
| some columns very inaccurate | one scale for the whole matrix instead of per channel |
| values wrapped around (e.g. 200 becomes −56) | int8 treated as unsigned or the reverse; `Vb` vs `Vub` converts |
| weight-only path is no faster | weights still read as FP16 or FP32 from DDR; only the stored copy is int8 |
| int8 output saturates at 127 | the integer store saturates; scale before storing, or use a wider output format |

## 6. Check yourself

1. A column of weights spans −0.5…3.0. What is its symmetric scale, and what is
   the largest rounding error?
2. Why does weight-only INT8 speed up decode (M = 1) more than it speeds up a
   large GEMM?
3. In the W8A8 formula, why is `z · Σₖ qw[k][j]` cheap even though it looks like
   another sum over k?

## 7. Working with your LLM

> Read `AGENTS.md`, this chapter and my challenge 1 and 3 solutions. Step 1:
> write a probe that checks the lane order of `Q6_Whf_vcvt_Vb` on 128 known
> bytes, and show me the output. Step 2: weight-only INT8 linear layer: int8
> weights in DDR, converted to FP16 during packing, scale through the bias
> register. Report both error numbers from the chapter, and GEMV time vs my FP16
> version.

Ask for the probe on its own. An agent that assumes a lane order will produce
plausible-looking but scrambled weights, and only the accuracy numbers would
reveal it.

## Terms introduced

quantization · scale · symmetric / asymmetric · zero point · per-channel ·
weight-only INT8 · W8A8 · probe · quantization error vs kernel error. See the
[glossary](../GLOSSARY.md).
