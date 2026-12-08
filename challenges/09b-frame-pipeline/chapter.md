# Chapter 9B: From camera frames to the network (track B: camera vision)

> **Status: planned.** The concepts below are ready. The spec, grader and tiers
> come after we solve it ourselves. Claims marked ⚠️ are not yet verified on
> this board. Background: chapters 2, 4, 5 and 8B.

## What you will build

The path from raw camera frames to network input, organized as a **pipeline**
so that while the network runs on frame N, frame N+1 is already being
prepared. You'll measure both **latency** and **throughput**.

## 1. What a camera gives you

> **Frame**: one image from the camera.
> **Pixel format**: how a frame's bytes encode color. USB cameras usually
> deliver **YUYV** (brightness for every pixel, color shared by each pair of
> pixels) or **MJPEG** (each frame JPEG-compressed).

The network wants something else: 224×224, RGB, as normalized floats, in NHWC.
So there are four steps between the camera and the network:

```
 camera ──▶ decode/convert ──▶ resize ──────▶ normalize ──────────▶ pack (FP16, NHWC)
           YUYV/MJPEG → RGB   e.g. 640×480    (v/255 − mean) / std    for the first layer
                               → 224×224       per channel
```

⚠️ This board's camera support hasn't been checked. A USB camera through Linux
V4L2 is the usual route. Without a camera, read frames from a video file: the
rest of the chapter is the same.

## 2. Resizing: bilinear interpolation

Each output pixel maps back to a non-integer position in the input. Blend the
4 nearest input pixels by distance:

```
 input pixels around position (x, y) = (2.3, 5.6):
   p00 = in[5][2]   p01 = in[5][3]
   p10 = in[6][2]   p11 = in[6][3]
   fx = 0.3, fy = 0.6
 out = (1−fy)·((1−fx)·p00 + fx·p01) + fy·((1−fx)·p10 + fx·p11)
```

Each row of output pixels uses the same two input rows. That makes it
vector-friendly: for one output row, blend two input rows horizontally on HVX,
then once vertically.

## 3. Normalization can disappear (almost)

ImageNet-trained models expect, per channel c:
`x = (pixel/255 − mean[c]) / std[c]`. The commonly published values are
mean = (0.485, 0.456, 0.406) and std = (0.229, 0.224, 0.225). That's a
per-channel scale and bias, the same pattern as batch norm (chapter 8B), so it
can be **folded into the first convolution's weights and bias** at load time.

The catch is **padding**. The first conv pads the image border with zeros *in
normalized space*. After folding, zeros in pixel space mean something else. You
can either:
* pad with the value whose normalized form is 0 (pixel = 255·mean[c]); or
* keep normalization as a separate (cheap, HVX) step.

The reference comparison will tell you whether you got the border right.

## 4. Latency vs throughput

> **Latency**: time from capturing a frame to its result.
> **Throughput**: frames finished per second.

Run the stages one after another and the throughput is `1 / (sum of stages)`.
Pipeline them, and each stage works on a different frame at the same time:

```
 time ─────────────────────────────────────────────────────────▶
 capture   │ F1 │ F2 │ F3 │ F4 │ F5 │
 preprocess     │ F1 │ F2 │ F3 │ F4 │ F5 │
 network             │  F1  │  F2  │  F3  │  F4  │             ← slowest stage sets the pace
 display                    │ F1 │  │ F2 │  │ F3 │
                 throughput = 1 / (slowest stage)     latency ≈ sum of stages (+ waiting)
```

Pipelining raises throughput, but it doesn't shorten latency. For a live
display, also decide what happens when frames arrive faster than you can
process them: **drop** old frames, so you always process the newest one,
rather than letting a queue grow.

## 5. Where each stage runs

| stage | ARM | cDSP (HVX) |
|---|---|---|
| capture (V4L2) | ✓ (Linux owns the camera) | – |
| MJPEG decode | ✓ (libraries exist) | hard |
| YUYV → RGB, resize, normalize | possible | ✓ well suited: regular vector math |
| network | – | ✓ (chapters 7B–8B) |

Moving preprocessing to the DSP saves ARM time, but it adds data to each FastRPC
call (chapter 5). Measure both placements. Sending one **raw** 640×480 YUYV
frame is 600 KB, and the 224×224 RGB FP16 result is 300 KB.

## 6. Pitfalls

| Symptom | Likely cause |
|---|---|
| colors look wrong, accuracy drops | BGR vs RGB, or YUYV chroma assigned to the wrong pixel |
| everything predicted as one class | normalization missing, or applied twice |
| accuracy fine at the center, poor near edges | padding value wrong after folding normalization (§3) |
| display lags further and further behind | queue grows instead of dropping old frames |
| throughput no better with pipelining | one stage dominates; pipelining can't beat the slowest stage |

## 7. Check yourself

1. Stages take 5, 8, 20 and 3 ms. What are the latency and throughput, without
   and with pipelining?
2. Why can't normalization be folded into the first conv "for free" at the image
   border?
3. Is it cheaper to send raw YUYV frames to the DSP, or the converted 224×224
   input? (Use the sizes from §5.)

## 8. Working with your LLM

> Read `AGENTS.md`, this chapter and my chapter 8B network. Step 1: on the ARM,
> capture frames (or read a video file if there is no camera) and save 10
> preprocessed 224×224 inputs plus the original frames. Step 2: implement
> resize + normalize on HVX and check it against step 1. Step 3: pipeline the
> four stages with frame dropping, and print latency and throughput every
> second.

## Terms introduced

frame · pixel format (YUYV, MJPEG) · V4L2 · bilinear interpolation ·
normalization (mean/std) · latency · throughput · pipeline stage · frame
dropping. See the [glossary](../GLOSSARY.md).
