# Chapter 8B: A whole CNN (track B: camera vision)

> **Status: planned.** The concepts below are ready. The spec, grader and tiers
> come after we solve it ourselves. Claims marked ⚠️ are not yet verified on
> this board. Background: chapters 1, 2, 3 and 7B.

## What you will build

A complete image classifier, **MobileNetV2**, from your kernels: about 50 layers,
from 224×224 RGB pixels to 1000 class scores, checked against an FP32
reference.

## 1. The architecture at a glance

MobileNetV2 is a stack of **inverted residual blocks**. Each block widens the
channels, filters each channel cheaply, then narrows them again:

```
 in: H×W×C ─────────────────────────────────────────────┐   (only if stride 1 and C_in = C_out)
   ▼ 1×1 conv, expand C → 6C        (HMX, ch. 7B §3)     │
   ▼ batch norm + ReLU6             (fused, §2/§3)       │
   ▼ 3×3 depthwise, stride 1 or 2   (HVX, ch. 7B §5)     │
   ▼ batch norm + ReLU6                                  │
   ▼ 1×1 conv, project 6C → C'      (HMX)                │
   ▼ batch norm (no activation: "linear bottleneck")     │
   ⊕ ◀──────────────────────────────────────────────────┘   residual add
 out: H'×W'×C'
```

At the end: global average pooling (one value per channel) → a 1280 → 1000
linear layer (a GEMV, chapter 3) → softmax (chapter 2).

Size, as commonly published for the 1.0 / 224 version: about 3.4 M parameters and
about 300 M multiply-adds per image.

## 2. Batch norm disappears

> **Batch normalization** (at inference time): per channel,
> `y = γ · (x − μ) / √(σ² + ε) + β`, where γ, β, μ and σ² are fixed numbers
> learned during training.

That's a per-channel scale and bias, so fold it into the preceding conv:

```
 y = s · x + b      with   s = γ / √(σ² + ε)     b = β − s · μ
 conv then BN:  y = s · (W·x + conv_bias) + b  =  (s·W)·x + (s·conv_bias + b)
                       ▲
       either scale the weights once at load time, or put s and b in the
       HMX bias register (chapter 1); both cost nothing per inference
```

Worked example: γ = 2, β = 0.5, μ = 1, σ² = 3, ε = 0 → s = 2/√3 ≈ 1.155,
b = 0.5 − 1.155 ≈ −0.655.

## 3. ReLU6 and the missing upper clamp

> **ReLU6** = `min(max(x, 0), 6)`, ReLU with a ceiling, used by MobileNetV2.

The bias register's shape functions (chapter 1) give `max(x, 0)`, but not the
ceiling at 6. Instead of an extra pass over every activation, fold the clamp into
the step that **must** touch the data anyway: the **packing for the next
layer**, which converts each value to FP16 for HMX or reads it into HVX for the
depthwise conv:

```
 HMX: conv + BN + max(x,0)  ──▶  output tile  ──▶  next layer's packing:  v = min(v, 6)  then convert
                                                    (one extra vector instruction, no extra pass)
```

This general idea works for any cheap elementwise op: **fuse it into the next
data movement**.

## 4. Layer by layer: the units alternate

```
 layer:    1×1 expand   3×3 dw    1×1 project   ⊕    1×1 expand   3×3 dw ...
 unit:        HMX        HVX         HMX       HVX      HMX        HVX
 data:   VTCM ──────▶ VTCM ────▶ VTCM ──────▶ VTCM ...       keep feature maps in VTCM
```

Feature maps shrink as the network goes deeper, from 112×112×32 down to 7×7×320.
Many of them fit in VTCM, which matters because HVX is about 6× faster there than
on DDR (lesson 2 #7). Weights (about 7 MB in FP16, chapter 4) are borderline, so
plan which ones stay resident.

## 5. The error budget over 50 layers

Each HMX layer rounds to FP16. Over 50 layers, errors can build up. Measure it:

| metric | target |
|---|---|
| max relative error of the final logits vs the FP32 reference | report it (the spec will set a bound) |
| top-1 class agreement on a fixed set of images | nearly all agree |
| per-layer error (debug aid) | find the first layer where it jumps |

Keep a **per-layer dump** option. When the final answer is off, compare layer by
layer against the reference and the culprit is the first layer that disagrees.

## 6. Getting the weights

Use permissively licensed pretrained weights, for example torchvision's
MobileNetV2 (the code is BSD-licensed; check the weights' own terms). Export them
once, on any machine with PyTorch, to a simple binary file: per layer, the shape,
then the FP32 values, with batch norm already folded. ⚠️ PyTorch may not be
available on the board. Exporting on a PC and copying the file over is fine.

## 7. Pitfalls

| Symptom | Likely cause |
|---|---|
| everything predicted as one class | input not normalized (mean/std, chapter 9B) or channel order BGR vs RGB |
| first layers right, error jumps at a stride-2 layer | stride or padding mismatch (PyTorch pads 3×3 by 1) |
| residual blocks wrong | residual added when shapes differ, or missing where they match |
| depthwise weights scrambled | PyTorch stores conv weights as `[C_out][C_in][kh][kw]`; transpose to your layout at export |
| logits fine, softmax probabilities odd | softmax applied twice, or over the wrong axis |

## 8. Check yourself

1. Fold BN with γ = 1, β = 0, μ = 2, σ² = 0.25, ε = 0 into a conv whose output
   is x. What are s and b?
2. Why does the last 1×1 conv of each block have no ReLU6?
3. Which layers of MobileNetV2 are most likely memory-bound rather than
   compute-bound, and why? (Hint: chapter 3.)

## 9. Working with your LLM

> Read `AGENTS.md`, this chapter, and my chapter 7B kernels. Step 1: a Python
> script (for my PC) that exports torchvision MobileNetV2 with BN folded, plus
> the FP32 outputs of every layer for 3 test images. Step 2: on the DSP, run the
> network layer by layer and compare each layer's output to the saved ones,
> stopping at the first layer that disagrees by more than 1e-2 relative.

Per-layer reference outputs turn "the network is wrong" into "layer 17's
padding is wrong".

## Terms introduced

inverted residual block · expansion · depthwise · linear bottleneck · batch
normalization (folding) · ReLU6 · global average pooling · logits ·
top-1 · per-layer dump. See the [glossary](../GLOSSARY.md).
