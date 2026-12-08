# Chapter 8A: A whole transformer block (track A: small LLM)

> **Status: planned.** The concepts below are ready. The spec, grader and tiers
> come after we solve it ourselves. Claims marked ⚠️ are not yet verified on
> this board. Background: chapters 1–7A.

## What you will build

One complete layer of a llama-style transformer (the architecture llama2.c
uses), assembled from your earlier kernels. It is checked against an FP32
reference, with an explicit **error budget**.

## 1. The block

```
 x (one vector per token, width D) ─────────────────────────┐   residual stream (FP32)
   │                                                        │
   ▼  RMSNorm (ch. 2)                                        │
   ▼  Q, K, V = x·Wq, x·Wk, x·Wv     (linear, ch. 1/3/6)     │
   ▼  RoPE on Q and K                (§2)                    │
   ▼  attention with KV cache        (ch. 7A)                │
   ▼  · Wo                           (linear)                │
   ⊕ ◀──────────────────────────────────────────────────────┘   x = x + attn(x)
   │ ───────────────────────────────────────────────────────┐
   ▼  RMSNorm                                                │
   ▼  h = silu(x·W1) ⊙ (x·W3)        SwiGLU (§3)             │
   ▼  · W2                                                   │
   ⊕ ◀──────────────────────────────────────────────────────┘   x = x + ffn(x)
   ▼
 to the next layer
```

> **Residual stream**: the running vector x that every sub-block *adds to*
> instead of replacing. Keeping it in FP32 stops small errors from building up
> layer after layer.
> **⊙**: elementwise multiplication.

Which unit does what:

| step | unit | why |
|---|---|---|
| Q/K/V, Wo, W1, W2, W3 | HMX (prefill) / HVX or HMX (decode, ch. 3) | matrix multiplies |
| RMSNorm, RoPE, SiLU, ⊙, ⊕ | HVX | elementwise and reductions |
| attention | both (ch. 7A) | GEMMs with a softmax in between |

## 2. RoPE: position as rotation

Attention by itself doesn't know token order. **Rotary position embedding
(RoPE)** rotates pairs of elements of q and k by an angle that grows with the
token's position. Rotation preserves lengths, and the dot product `q·k` then
depends on the **difference** between the two positions:

```
 pair (x₀, x₁) at position p, pair index i:      angle θ = p · 10000^(−2i/d)

        x₁ ▲    • rotated                x₀' = x₀ cos θ − x₁ sin θ
           │   ╱                          x₁' = x₀ sin θ + x₁ cos θ
           │  ╱ θ
           │ •── original
           └──────────▶ x₀
```

llama2.c pairs **adjacent** elements (0,1), (2,3), and so on. On HVX, that's
"even lanes with odd lanes", the same interleaving you met in lesson 2. The
cos/sin tables depend only on position and i: compute them once, not per call.
⚠️ Check llama2.c's source for the exact pairing and frequency formula your
checkpoint expects. Other implementations pair i with i + d/2.

## 3. SwiGLU: a gated feed-forward

```
            ┌── x·W1 ──▶ silu ──┐
 x ─────────┤                   ⊙ ──▶ · W2 ──▶ out
            └── x·W3 ───────────┘
```

**Fusion opportunity:** `x·W1` and `x·W3` read the same x. Pack W1 and W3 side by
side as one weight matrix, and one GEMM produces both. Likewise Wq, Wk and Wv can
be one GEMM. Fewer, bigger GEMMs mean better HMX use and fewer calls.

## 4. The error budget

Every FP16 step rounds. Add up where it happens:

```
 FP32 residual ──▶ FP16 (HMX inputs) ──▶ wide accumulate ──▶ FP16 (HMX output) ──▶ FP32 (HVX math) ──▶ ⊕ FP32
                   rounding #1                               rounding #2
```

* Rounding the inputs alone costs about 2.7·10⁻⁴ relative (lesson 1, version d).
* The whole HMX GEMM costs about 4.9·10⁻⁴ (lesson 4). ✅ Both measured.

A block has about 7 such GEMMs plus attention. The challenge compares your block
against an FP32 reference and asks you to **predict, then measure** the error.
Typical metrics:
* max |difference| relative to the largest |x| in the output;
* for whole models (chapter 10A), whether the next token is still the same.

## 5. Pitfalls

| Symptom | Likely cause |
|---|---|
| fine for 1 layer, diverges over 6 | residual stream stored in FP16 |
| attention pattern ignores position | RoPE applied to V (it applies to Q and K only), or wrong pairing |
| error grows with position | RoPE angle computed in FP16, or recomputed with lost precision; use FP32 tables |
| slower than the sum of the parts | many small calls, or re-packing weights per call (ch. 3) |

## 6. Check yourself

1. Why does RoPE make `q·k` depend only on the *difference* of positions?
   (Hint: rotate both by angles, then take the dot product.)
2. Fusing W1 and W3 into one GEMM: what are the new N and the new weight size?
3. Where in the diagram would you place an FP32 checkpoint to tell whether an
   error comes from attention or from the feed-forward?

## 7. Working with your LLM

> Read `AGENTS.md`, this chapter and llama2.c's `run.c` (the `forward`
> function). Write an FP32 scalar reference of one layer that matches
> llama2.c's math exactly (RoPE pairing, RMSNorm ε, SwiGLU), and check it
> against llama2.c's own output for one layer. Then replace one operation at a
> time with my hx_ kernels, measuring the error after each replacement.

"One operation at a time" turns a mysterious end-to-end error into a precise
location.

## Terms introduced

transformer block · residual stream · RMSNorm · RoPE · SwiGLU · gated
feed-forward · fusion (of GEMMs) · error budget. See the
[glossary](../GLOSSARY.md).
