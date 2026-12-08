# Glossary

Terms used across the lessons and challenge chapters, in plain language. Where
a number is given, it is for **this board's v75 cDSP** and comes from a lesson in
this repository.

---

**Accumulator (ACC).** HMX's internal storage for one 32×32 output tile while it
is being summed. It holds values in a wide (37-bit) floating-point format, so a
sum can grow well past the FP16 range without overflowing. It is cleared by
`mxclracc`, and it keeps adding until then.

**Activation.** In neural networks, the data flowing *through* the network (an
image, a token's embedding), as opposed to the learned **weights**. In HMX
terms, the left-hand matrix A of `A·B`.

**Activation crouton.** A 2 KB block of VTCM holding a 32×32 tile of the
activation matrix in FP16, in HMX's interleaved layout (see **layout**).

**Arithmetic intensity.** Flops performed per byte moved from memory. Low
intensity (GEMV, elementwise ops) means a kernel is limited by memory bandwidth.
High intensity (large GEMM) means it's limited by compute. See **roofline**.

**Batch / batch size (M).** How many inputs are processed together. In LLM
**decode**, M = 1 (one new token). In **prefill**, M = the prompt length.

**Bias register (bias set).** 256 bytes that HMX loads from VTCM with
`Q6_bias_mxmem2_A`. For each of the 32 output channels of a tile it holds a
scale, an output bias, an input bias and a shape function, which HMX applies
while converting the accumulator. Challenge 1 is about using it.

**Cache line.** The unit in which memory moves between DDR and the caches.

**Cache bypass (DMA).** A DMA flag that reads or writes DDR directly instead
of through the cache. Faster (29–32 GB/s against 22–26), but data the CPU just
wrote is still in the cache: flush it first (`hk_dma_flush`), or over 95% of
the copy can be stale (lesson 6, step 6).

**Chain (DMA).** Several descriptors handed to the DMA engine at once
(`hk_dma_submit`). The engine works down the list and marks each one done
separately, so the first can be used while the rest are still copying.

**Channel.** One "feature" index of a tensor. For an RGB image, the 3 colors. In
a network layer, each of its output features. See **input channel** and
**output channel**.

**Convert (convert transfer).** The step that turns HMX's accumulator into FP16
output, applying the bias register on the way:
`out = round( shape(ACC + input_bias) × scale + output_bias )`. On v75, use the
single store `Q6_mxmem_AR_after_hf`.

**Convolution.** Sliding a small filter (e.g. 3×3) over an image and computing
a weighted sum at every position. It can be rewritten as a GEMM (see
**im2col**).

**cDSP.** The *compute* DSP: the Hexagon processor on this board that has
HVX, HMX and VTCM. Lessons run on it through `run_main_on_hexagon`.

**DDR.** The board's main memory (gigabytes). Large but slow compared to VTCM.
The ARM and the cDSP share it.

**Decode / prefill.** The two phases of LLM generation. *Prefill* processes the
whole prompt at once (M = prompt length: GEMMs). *Decode* produces one token at
a time (M = 1: GEMVs).

**Deep (mode).** An HMX activation load that covers up to 32 consecutive
croutons (K up to 1024) in one instruction (`Q6_activation_hf_mxmem_RR_deep`).

**Dequantization.** Turning quantized integers back into real values:
`x ≈ scale × q`.

**DMA (direct memory access).** A copy engine that moves data between memories
while the processor does other work. On this cDSP: 22–26 GB/s DDR → VTCM
(29–32 with cache bypass), fully overlapped with HVX work (lesson 6, `hexdma.h`).

**Descriptor (DMA).** A 16-byte (1-D) or 32-byte (2-D) record describing one
copy: source, destination, sizes, flags. The engine reads it, does the copy,
and marks it done.

**Double buffering.** Two buffers: one is being filled (by DMA) while the
other is being used (by HMX). Then they swap. Chapter 4.

**Elementwise operation.** An operation applied to each value independently
(ReLU, adding a bias, multiplying by a constant).

**FARF.** Hexagon's logging macro. Its output goes to the Linux system journal
at once (`journalctl -f | grep CDSP0`). `LOG()` in `hexkit.h` uses it.

**FastRPC.** The mechanism that lets a program on the ARM (Linux) call a
function that runs on the cDSP, as if it were local. See **stub**, **skel**,
**IDL**. Challenge 5.

**Flush / invalidate (cache).** *Flush* writes cached data back to DDR so that
a reader that bypasses the cache sees it. *Invalidate* drops cached copies so
that the CPU re-reads what a DMA wrote to DDR.

**FLOP / FLOP/s.** One floating-point operation; operations per second. A
multiply-add counts as 2 FLOPs. GFLOP/s = 10⁹/s, TFLOP/s = 10¹²/s.

**FP32 / FP16.** IEEE single precision (32 bits, about 7 decimal digits, range
about 10³⁸) and half precision (16 bits, about 3 digits, max 65504). HMX
multiplies FP16 values.

**GEMM / GEMV.** General matrix-matrix multiply (`C = A·B`) and matrix-vector
multiply (`y = A·x`). A GEMM with M = 1 is a GEMV.

**HMX.** Hexagon Matrix eXtensions: the matrix coprocessor. It computes 32×32
FP16 tiles from VTCM, about 4.7 TFLOP/s measured here (lesson 3).

**HVX.** Hexagon Vector eXtensions: 128-byte SIMD vectors (32 FP32, 64 FP16
or 128 int8 lanes). There are 4 HVX units here. HVX does data movement and
everything that isn't a matrix multiply.

**IDL.** Interface Definition Language: a file that declares the functions the
ARM may call on the DSP. `qaic` compiles it into a stub and a skel.

**im2col.** "Image to columns": copy every filter-sized patch of an image into
a row of a matrix, so that convolution becomes one GEMM.

**Input channel (ic).** HMX's name for the *summed* index, k in `Σₖ A[i][k]·B[k][j]`.

**Intrinsic.** A C function (like `Q6_Vsf_vadd_VsfVsf`) that the compiler turns
into exactly one machine instruction. The full list is in the SDK headers
`hvx_hexagon_protos.h` and `hmx_hexagon_protos.h`.

**KV cache.** In a transformer, the stored keys and values of all earlier
tokens, so that each new token's attention doesn't recompute them.

**Lane.** One element position inside a SIMD vector.

**Layout.** How a matrix's elements are arranged in memory. *Row-major*: rows
are contiguous. HMX's layout puts **two consecutive rows interleaved** in each
128-byte vector: element (s, k) of a crouton is at FP16 index
`(s/2)·64 + k·2 + (s & 1)`.

**MAC.** Multiply-accumulate, `acc += a × b`.

**Output channel (oc).** HMX's name for the column index j of B and C.

**PD (protection domain).** A process on the DSP. Lessons run in an
**unsigned PD**: a sandboxed process that can load code without a signature.

**Panel.** A slice of a weight matrix that fits in VTCM, copied in one piece
(chapter 4).

**Quantization.** Storing values as small integers plus a scale
(`q = round(x / scale)`) to save memory and bandwidth. Challenge 6.

**QuRT.** The real-time OS on the Hexagon DSP: threads, mutexes, barriers,
timers.

**Reduction.** Combining many values into one (sum, max, argmax).

**ReLU (rectified linear unit).** The most common activation function in
neural networks: `ReLU(x) = max(x, 0)`. Positive values pass through unchanged
and negative values become 0. "Rectified" is borrowed from electronics, where a
rectifier passes current in only one direction. "Linear unit" means a neuron
whose output is otherwise linear in its input. Without a nonlinear step like
this between layers, a stack of linear layers would collapse into a single
linear layer. HMX can apply ReLU itself while storing results (challenge 1).
*ReLU6*, `min(max(x, 0), 6)`, also caps values at 6. MobileNet uses it (track B).

**Roofline.** A model of kernel speed: time ≈ max(flops / peak compute,
bytes / bandwidth). It tells you which limit you are hitting.

**rpcmem.** Memory allocated so that both the ARM and the DSP can see it,
which lets FastRPC pass large buffers without copying.

**Scalar core.** The Hexagon's ordinary (non-vector) execution: C code,
control flow, FP64.

**SIMD.** Single instruction, multiple data: one instruction operating on all
lanes of a vector at once.

**Skel / stub.** The two halves `qaic` generates from an IDL. The *stub* (on the
ARM) packs a call's arguments. The *skel* (on the DSP) unpacks them and calls
your implementation.

**Softmax.** Turns scores into probabilities:
`p_i = exp(x_i − max) / Σⱼ exp(x_j − max)`.

**Spatial (s).** HMX's name for the row index i of A and C. The name comes from
images, where rows of the activation matrix are pixel positions.

**Stride.** The distance in bytes from the start of one row to the start of
the next. A 2-D DMA has a source stride and a destination stride, which is how
it gathers a tile out of a larger matrix. At most 65536 on this cDSP (lesson
6, step 5).

**Tile.** A fixed-size block of a matrix (here 32×32), processed as a unit.

**Token.** The unit of text an LLM reads and writes: a word or a piece of a
word, identified by an integer.

**VTCM.** Vector Tightly Coupled Memory: 8 MB of fast on-chip scratchpad.
HMX can only read and write VTCM. HVX is about 6× faster on VTCM than on DDR,
while scalar loads and stores are about 3.6× *slower* (lesson 2 #7).

**Weight block.** A 2 KB block of VTCM holding a 32×32 tile of the weight
matrix B in FP16, in HMX's layout: element (k, j) at
`(k/2)·64 + j·2 + (k & 1)`.

**Weights.** The learned, fixed parameters of a network layer: matrix B in
`C = A·B`.
