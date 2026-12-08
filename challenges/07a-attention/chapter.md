# Chapter 7A: Attention (track A: small LLM)

> **Status: planned.** The concepts below are ready. The spec, grader and tiers
> come after we solve it ourselves. Claims marked ⚠️ are not yet verified on
> this board. Background: chapters 1–3, and chapter 2's softmax.

## What you will build

The attention step of a transformer, on HMX and HVX together. It works for a
whole prompt at once (**prefill**) and for one new token at a time (**decode**),
reading from a **KV cache**.

## 1. What attention does

A transformer processes a sequence of **tokens** (word pieces). Attention lets
every token gather information from the tokens before it. Each token's vector
x is projected (by linear layers, chapter 1) into three vectors:

> **Query** q: "what am I looking for?"
> **Key** k: "what do I contain?"
> **Value** v: "what do I hand over if chosen?"

```
 token t's output = Σ over earlier tokens u of   weight(t, u) · v_u
 weight(t, ·)     = softmax over u of   (q_t · k_u) / √d          d = head dimension
```

In matrix form, for T tokens and one **head**:

```
        d            T                T              d              d
     ┌─────┐      ┌──────┐         ┌──────┐       ┌─────┐        ┌─────┐
   T │  Q  │  ×  d│  Kᵀ  │  =    T │  S   │ →  softmax(row) → P  │  V  │  =   T │ out │
     └─────┘      └──────┘         └──────┘    (with causal mask) └─────┘        └─────┘
                                   scores T×T                     T × d
```

> **Causal mask**: token t may only look at tokens u ≤ t. Scores for u > t are
> set to −∞, so softmax gives them weight 0.
> **Heads**: the model splits its width into several independent attention
> heads (e.g. 6 heads × 48 = 288), each with its own small d.

Typical llama2.c TinyStories sizes (from the llama2.c project; read the actual
values from the checkpoint header your code loads):

| model | width | layers | heads | head dim d |
|---|---|---|---|---|
| 15M | 288 | 6 | 6 | **48** (not a multiple of 32: pad to 64) |
| 110M | 768 | 12 | 12 | 64 |

## 2. Two phases, two shapes

```
 prefill (prompt of T tokens)            decode (1 new token, t earlier ones)
 Q: T×d, K: t×d  →  S: T×T               q: 1×d, K: t×d  →  s: 1×t
 GEMM-shaped: HMX territory              GEMV-shaped: chapter 3 says HVX may win
```

**KV cache.** In decode, the keys and values of earlier tokens don't change, so
keep them and append one row per new token:

```
 K cache (per layer, per head)            step t: compute k_t, v_t for the new token only
 ┌─────────── d ───────────┐
 │ k_0                     │
 │ k_1                     │              append ─▶  k_t
 │ ...                     │
 └─────────────────────────┘
```

## 3. Mapping attention onto HMX

Use the vocabulary of chapter 1 (spatial = rows of the output, input channel =
the summed index, output channel = columns of the output):

| product | spatial | input channel (summed) | output channel | HMX "weights" |
|---|---|---|---|---|
| `S = Q·Kᵀ` | query position | head dim d | key position | K cache |
| `out = P·V` | query position | key position | head dim d | V cache |

The two caches are used in **opposite orientations**. Recall the weight-block
layout: each 128-byte vector holds two consecutive **input channels**,
interleaved, for 32 output channels.

```
 K as weights for Q·Kᵀ:  input channel = d,    output channel = key position u
     a new token adds one OUTPUT CHANNEL: one column in each of the d/32 blocks of its tile column
 V as weights for P·V:   input channel = u,    output channel = d
     a new token adds one INPUT CHANNEL: half of one 128-byte vector (interleaved with u±1)
```

Design the cache layout so that appending a token is cheap. That's one of the
challenge's real design problems. The scale `1/√d` costs nothing: put it in the
bias-register scale of the `Q·Kᵀ` store (chapter 1).

## 4. Softmax without materializing S: online softmax

For long sequences, S (T×T) is big, and softmax needs a whole row before it can
normalize. **Online softmax** (the idea behind "flash attention") processes keys
in blocks and fixes up earlier work when a new maximum appears:

```c
// one query row, keys in blocks of 32 (one HMX tile column at a time)
m = -inf;  l = 0;  o[0..d) = 0                 // running max, running sum, running output
for each key block b:
    s   = q · K_bᵀ / √d                        // 32 scores (HMX tile, or HVX in decode)
    mb  = max(s);  m_new = max(m, mb)
    c   = exp(m - m_new)                       // rescale what we had so far
    p   = exp(s - m_new)                       // 32 unnormalized weights
    l   = l·c + sum(p)
    o   = o·c + p · V_b                        // HMX tile (P as activation), or HVX
    m   = m_new
out = o / l
```

```
 HMX: S tile ──▶ HVX: max, exp, rescale ──▶ convert P to FP16 crouton ──▶ HMX: P·V tile ──▶ ...
```

HMX output arrives as FP16 tiles in VTCM, so HVX works on them in place (it's
fast on VTCM: lesson 2 #7). Then P goes back to HMX as an **activation crouton**
(spatial = query, input channel = key).

**Causal mask in prefill:** tiles entirely above the diagonal (all keys after all
queries) are skipped completely. That's half the work saved for free. Only
diagonal tiles need an elementwise mask.

```
 key blocks →
 q  ■ □ □ □      ■ = compute (diagonal tiles are masked inside)
 b  ■ ■ □ □      □ = skip: every key is in the future
 l  ■ ■ ■ □
 k  ■ ■ ■ ■
```

## 5. Pitfalls

| Symptom | Likely cause |
|---|---|
| output wrong only after the first key block | running sum or output not rescaled by `exp(m − m_new)` |
| NaN in the first block | `exp(−∞ − (−∞))`: handle m = −∞ before the first block |
| the 15M model is wrong, 110M right | head dim 48 not padded to a multiple of 32 (padding must be zeros) |
| decode slower on HMX than expected | M = 1 per head: chapter 3's crossover; try HVX |
| token t attends to t+1 | off-by-one in the causal mask (u ≤ t is allowed) |

## 6. Check yourself

1. Why does subtracting the running max keep online softmax exact, not just
   approximate?
2. Prefill with T = 256 and blocks of 32: how many of the 8×8 score tiles can be
   skipped?
3. Why is appending to the V cache harder than to the K cache in the layouts of
   §3? (Hint: interleaving.)

## 7. Working with your LLM

> Read `AGENTS.md`, this chapter and my solutions to challenges 1–3. First write
> a scalar FP64 reference attention (causal, one head) and an online-softmax
> scalar version, and show me they agree. Then propose the K and V cache layouts
> in HMX blocks, with the cost of appending one token, before writing any HMX
> code.

The online-softmax rescaling is easy to get subtly wrong. A scalar version that
matches the reference first gives the agent (and you) something solid to compare
the HMX version against.

## Terms introduced

token · query / key / value · head · head dimension · causal mask · prefill ·
decode · KV cache · online softmax (flash attention). See the
[glossary](../GLOSSARY.md).
