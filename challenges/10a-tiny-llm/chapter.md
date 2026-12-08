# Chapter 10A: Capstone: a small LLM on the cDSP (track A)

> **Status: planned.** The concepts below are ready. The spec, grader and tiers
> come after we solve it ourselves. Claims marked ⚠️ are not yet verified on
> this board. Background: every earlier chapter.

## What you will build

Text generation with a real (small) language model: the ARM handles the
tokenizer and the generation loop, and **the forward pass runs on the cDSP**.
You'll measure tokens per second against the same model running on the ARM.

```
 $ ./generate "Once upon a time"
 Once upon a time, there was a little girl named Lily. She loved to play ...
 prefill 52 tok/s · decode 41 tok/s on cDSP   vs   decode 19 tok/s on ARM      (made-up numbers: yours go here)
```

## 1. How an LLM generates text

```
 "Once upon a time"
      │ tokenizer (text → integers)
      ▼
 [t₀, t₁, t₂, t₃]  ──▶ forward pass ──▶ logits: one score per vocabulary entry (32000)
 (illustrative ids)                         │ sample (pick the next token)
                                            ▼
                                          t₄ (",")  ──▶ append, run forward again ──▶ ...
```

> **Logits**: the raw scores the model gives every possible next token.
> **Sampling**: turning logits into a choice. *Greedy* takes the largest (fully
> deterministic, used for testing). *Temperature* and *top-p* add randomness.
> **Vocabulary**: the set of tokens (32000 for llama2.c's tokenizer).

One forward pass = embedding lookup → N transformer blocks (chapter 8A) →
final RMSNorm → one big linear layer to logits (the **classifier**: width ×
32000).

## 2. Starting point: llama2.c

[llama2.c](https://github.com/karpathy/llama2.c) (MIT license) is a single
C file, `run.c`, about 1000 lines: checkpoint loading, tokenizer, forward pass,
sampling. Its TinyStories checkpoints (15M, 42M, 110M parameters) produce simple
children's stories, and they are real transformers.

```
 checkpoint file:  [ header: dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len ]
                   [ FP32 weights, in a fixed order: embeddings, per-layer weights, final norm, ... ]
```

⚠️ Check the header and weight order in `run.c` for the checkpoint version you
download. Some versions share the classifier with the embedding table. Check
the model's license too, separately from the code's.

## 3. Splitting the work between ARM and DSP

```
  ARM (Linux)                                       cDSP
 ┌─────────────────────────────┐                  ┌───────────────────────────────────┐
 │ load checkpoint, tokenizer  │──once: weights──▶│ hx_weights_pack (FP16 or INT8),    │
 │                             │   (rpcmem)       │ kept for the session               │
 │ loop:                       │                  │                                    │
 │   forward(token, pos) ──────┼── 1 call/token ─▶│ embed → 6 blocks → norm → classifier
 │   ◀── logits (32000 floats)─┼──────────────────│ (chapters 1–9A)                    │
 │   sample → next token       │                  │                                    │
 └─────────────────────────────┘                  └───────────────────────────────────┘
```

* **One FastRPC call per token**, not per layer or per GEMM: chapter 5's call
  overhead is paid once per token.
* **Weights stay on the DSP side** between calls, prepacked once (chapter 3).
* The **KV cache** lives on the DSP too (chapter 7A).

**Memory** (FP32 / FP16 / INT8): 15M ≈ 60 / 30 / 15 MB. 110M ≈ 440 / 220 / 110 MB.
None of these fit in VTCM, so weights stream from DDR (chapter 4).
⚠️ How much DDR an unsigned PD can map, and whether rpcmem buffers that large
work, still has to be verified. Start with the 15M model.

## 4. Is it correct?

A bit-identical match with the ARM's FP32 run isn't the goal: FP16 rounding
(chapter 8A) changes the logits slightly. Measure three things, in increasing
strictness:

| metric | how | what it tells you |
|---|---|---|
| logit error | max \|logits_dsp − logits_ref\| / max \|logits_ref\| for the same input | kernel correctness |
| top-1 agreement | for N positions of a fixed text, same argmax as the reference? (target: nearly all) | does the model "choose" the same |
| greedy run length | with greedy sampling, how many tokens until the first different token | end-to-end, practical |

Use **teacher forcing** for the first two: feed the *reference's* tokens, so one
early difference doesn't change every later input.

## 5. Is it fast?

Report decode and prefill separately: they are different kernels (chapter 3).

```
 decode tok/s  = tokens generated ÷ time in the generation loop       (M = 1 every step)
 prefill tok/s = prompt tokens ÷ time to process the prompt            (one GEMM-shaped pass)
```

Build the ARM baseline yourself from the same `run.c` (with `-O3` and OpenMP if
you like). Compare on the same prompt and the same number of tokens.

## 6. A plan that works

```
 1. run.c on the ARM, greedy, fixed prompt → save reference tokens and logits
 2. same forward on the DSP in plain C (scalar) through FastRPC → logits match FP32 closely
 3. swap in hx_ kernels one at a time (chapter 8A's method), checking the 3 metrics each time
 4. profile (chapter 9A), then optimize the biggest bar
```

## 7. Pitfalls

| Symptom | Likely cause |
|---|---|
| garbage text, reasonable speed | weight order or shapes misread from the checkpoint; check step 2 against step 1 |
| first token right, then nonsense | KV cache not stored or indexed by position |
| fine with the 15M model, wrong with 110M | head dim, KV-head count or shared classifier differs between versions |
| slower than the ARM | one call per GEMM, or weights re-packed per token |
| the classifier dominates decode time | 288 × 32000 weights read per token: chapter 3 (memory-bound) and 6 (INT8) apply |

## 8. Check yourself

1. Why is greedy sampling used for testing and not temperature sampling?
2. For the 15M model at decode, roughly how many weight bytes are read per token
   in FP16? Using chapter 3's bandwidth estimate, what is the upper bound on
   decode tokens/s?
3. What does teacher forcing protect your top-1 agreement metric from?

## 9. Working with your LLM

> Read `AGENTS.md`, this chapter, CHALLENGES.md and llama2.c's `run.c`. Plan the
> port as the 4 steps of §6, with the FastRPC interface (one call per token) and
> where every buffer lives. Show me the plan and the interface before writing
> code. We'll do step 1 first: the ARM reference with saved tokens and logits.

This is the largest task in the course. Keep the agent on one step at a time,
with a check at the end of each step.

## Terms introduced

token · tokenizer · vocabulary · logits · sampling (greedy, temperature,
top-p) · classifier · checkpoint · teacher forcing · tokens per second. See the
[glossary](../GLOSSARY.md).
