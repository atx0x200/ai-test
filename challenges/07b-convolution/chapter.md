# Chapter 7B: Convolution (track B: camera vision)

> **Status: planned.** The concepts below are ready. The spec, grader and tiers
> come after we solve it ourselves. Claims marked ⚠️ are not yet verified on
> this board. Background: chapters 1–3, and lesson 4's packing rule.

## What you will build

The three convolutions a modern mobile CNN is made of, each on the unit that
suits it:

| kind | what it is | unit |
|---|---|---|
| **1×1 (pointwise)** | a GEMM, exactly | HMX |
| **3×3 standard** | a GEMM after rearranging the input (im2col) | HMX |
| **3×3 depthwise** | one small filter per channel: *not* a matrix multiply | HVX |

## 1. Images are tensors

An image (or a feature map inside a network) is a 3-D array: **height × width ×
channels**.

```
             W (width)
         ┌──────────────┐
       ╱ │              │╱│    C channels: 3 for RGB at the input,
      ╱  │              │ │    tens to hundreds inside the network
     ┌──────────────┐   │ │
   H │ one pixel =  │   │ │
     │ C numbers    │   │╱
     └──────────────┘ ──┘
```

> **NHWC layout**: store it as `[height][width][channel]`, so all channels of one
> pixel are contiguous in memory. (N is the batch, which is 1 for a camera.)

NHWC is the right choice here. Lesson 4's rule says to map the dimension that is
contiguous in memory to HMX's "32 values" axis. With NHWC, that's the channels,
and the channels are exactly what convolution sums over.

## 2. What a convolution computes

A **filter** is a small block of weights, `kh × kw × C_in`. It slides over the
image, and at every position it produces one number: the sum of
elementwise products. With `C_out` filters, each position produces `C_out`
numbers, the output channels.

```
 input (one channel shown)        3×3 filter         output
 ┌───┬───┬───┬───┬───┐           ┌───┬───┬───┐      ┌───┬───┬───┐
 │ a │ b │ c │ d │ e │           │ w │ w │ w │      │ ● │   │   │   ● = Σ (3×3 window × filter)
 ├───┼───┼───┼───┼───┤     ×     ├───┼───┼───┤  →   ├───┼───┼───┤       summed over all C_in
 │ f │ g │ h │ i │ j │           │ w │ w │ w │      │   │   │   │       channels too
 ├───┼───┼───┼───┼───┤           ├───┼───┼───┤      └───┴───┴───┘
 │ k │ l │ m │ n │ o │           │ w │ w │ w │
 └───┴───┴───┴───┴───┘           └───┴───┴───┘
     ↑ window moves by the stride
```

> **Stride**: how far the window moves each step (2 halves the output size).
> **Padding**: zeros added around the border so the window can be centered on
> edge pixels.
> Output size: `H_out = (H + 2·pad − kh) / stride + 1`.

Cost: `H_out × W_out × C_out × (kh·kw·C_in)` multiply-adds.

## 3. 1×1 convolution is a GEMM

With a 1×1 filter, each output pixel depends only on the same input pixel:

```
 C[pixel][c_out] = Σ over c_in of  X[pixel][c_in] · Wt[c_in][c_out]

   X:  (H·W) × C_in          Wt: C_in × C_out          C: (H·W) × C_out
   spatial = pixels  ◀── this is why HMX calls its rows "spatial"
```

Your `hx_linear` from chapter 1 already does this. Reshape the NHWC image as a
matrix whose rows are pixels, with no data movement.

## 4. 3×3 convolution: im2col and implicit GEMM

**im2col** ("image to columns") copies each 3×3×C_in window into one row of a
matrix. Then the convolution is one GEMM with `K = 9·C_in`:

```
 pixel p's window (3×3, C_in each)     row p of the im2col matrix
 ┌───┬───┬───┐                         [ ch0..ch31 of (−1,−1) | ch0..31 of (−1,0) | ... | (+1,+1) ]
 │ 1 │ 2 │ 3 │          ──▶            └──────────────────── K = 9 · C_in ──────────────────────┘
 │ 4 │ 5 │ 6 │
 │ 7 │ 8 │ 9 │              C = im2col(X) · W,   W: (9·C_in) × C_out
 └───┴───┴───┘
```

Building the full im2col matrix in memory costs 9× the input size. **Implicit
GEMM** avoids it: you don't build the matrix, you **pack HMX croutons straight
from the shifted windows**. An activation crouton is 32 pixels × 32 input
channels, so for filter tap (dy, dx) and channel block c, read 32 consecutive
pixels shifted by (dy, dx):

```c
for each output tile (32 pixels of one row, 32 output channels):
    clear acc
    for (dy, dx) in 3×3:                              // 9 taps
        for c_block in C_in / 32:
            crouton = pack(X[y+dy][x+dx .. x+dx+31][c_block·32 .. +31])  // contiguous in NHWC
            weights = W block for (dy, dx, c_block, this c_out block)
            HMX: acc += crouton · weights            // accumulates across all 9·C_in/32 pairs
    store tile with bias + activation                // chapter 1: batch-norm folded in
```

Padding is just zero pixels at the borders. The first layer is a special case:
`C_in = 3` (RGB), and padding 3 channels to 32 wastes 90%. A common trick is
to im2col *that* layer into `K = 27` (padded to 32).

⚠️ HMX also has `…_dilate` activation variants, and a "spatial mask" field (the
`0x1C`, "YYYXX", in `hk_act_rt`) that hints at hardware 2-D addressing for
convolution windows. The manual here doesn't explain them for this use, and
nothing about them is verified. They're an exploratory stretch goal.

## 5. Depthwise convolution: one filter per channel

In a **depthwise** convolution, each channel is filtered by its own 3×3 filter,
and **nothing is summed across channels**:

```
 out[y][x][c] = Σ over 3×3 of  X[y+dy][x+dx][c] · Wd[dy][dx][c]       9 multiply-adds per output value
```

There's no long sum to give to HMX (K would be 9). But it's perfect for HVX:
put the **channels along the lanes** (NHWC makes them contiguous), and each tap
is one vector multiply-add:

```
 lanes:  c0  c1  c2 ... c31
 acc  =  0
 acc += X[y-1][x-1][c0..c31] * Wd[0][0][c0..c31]     ┐
 acc += X[y-1][x  ][c0..c31] * Wd[0][1][c0..c31]     │ 9 vector FMAs for 32 channels
 ...                                                 │
 acc += X[y+1][x+1][c0..c31] * Wd[2][2][c0..c31]     ┘
```

## 6. Pitfalls

| Symptom | Likely cause |
|---|---|
| output shifted by one pixel | padding or the window offset off by one |
| correct center, wrong borders | out-of-range reads instead of zero padding |
| channels scrambled | NCHW assumed somewhere (channel-major instead of channel-last) |
| depthwise slow | channels not along the lanes, or a scalar loop over taps |
| first layer very slow | C_in = 3 padded to 32; use the K = 27 im2col trick |

## 7. Check yourself

1. A 3×3 conv, stride 1, pad 1, on 56×56×64 → 56×56×128: how many
   multiply-adds? What are M, N and K of the equivalent GEMM?
2. Why is a depthwise conv a poor fit for HMX even though it does multiply-adds?
3. With stride 2, which pixels does one crouton of 32 "consecutive" output
   pixels read?

## 8. Working with your LLM

> Read `AGENTS.md`, this chapter and my challenge 1 solution. Write a scalar
> FP64 reference conv2d (NHWC, any kh/kw/stride/pad) and a depthwise one first.
> Then implement 1×1 conv using my hx_linear (no new kernel), and show me it
> matches. Only then design the implicit-GEMM packing for 3×3: describe which
> memory each crouton reads before writing code.

Convolution bugs are usually indexing bugs. A trusted scalar reference that
handles every stride and padding saves the most time.

## Terms introduced

tensor · channel · NHWC · filter / kernel · stride · padding · pointwise (1×1)
convolution · im2col · implicit GEMM · depthwise convolution. See the
[glossary](../GLOSSARY.md).
