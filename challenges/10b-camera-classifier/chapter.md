# Chapter 10B: Capstone: live camera classification on the cDSP (track B)

> **Status: planned.** The concepts below are ready. The spec, grader and tiers
> come after we solve it ourselves. Claims marked ⚠️ are not yet verified on
> this board. Background: every earlier chapter, especially 7B–9B.

## What you will build

A live demo: point the camera at an object, and the board names it, with the
network running on the cDSP. You'll measure frames per second and accuracy
against the same model on the ARM.

```
 [camera] ──▶ ARM: capture ──▶ cDSP: preprocess + MobileNetV2 ──▶ ARM: top-5 labels ──▶ screen / log
                                                                    "coffee mug 0.81"
```

## 1. The whole system

```
  ARM (Linux)                                         cDSP
 ┌──────────────────────────────────┐               ┌─────────────────────────────────────┐
 │ startup: load weights, labels ───┼──── once ────▶│ hx_init; pack & keep weights (ch. 3)│
 │ loop:                            │               │                                     │
 │   capture frame (V4L2 ⚠️)         │               │                                     │
 │   classify(frame) ───────────────┼─ 1 call/frame▶│ resize+normalize (ch. 9B)           │
 │                                  │               │ ~50 layers (ch. 8B)                 │
 │   ◀── 1000 logits ───────────────┼───────────────│ softmax (ch. 2)                     │
 │   top-5 → print / overlay        │               │                                     │
 └──────────────────────────────────┘               └─────────────────────────────────────┘
       pipelined (ch. 9B): capture of frame N+1 overlaps classify(N)
```

**One FastRPC call per frame** (chapter 5). Weights and VTCM-resident buffers
persist between calls.

## 2. Is it correct?

A live camera can't be repeated, so correctness is measured on a **fixed image
set**. Use images you're allowed to use, for example your own photos, or a
validation subset whose license permits it.

| metric | how | target |
|---|---|---|
| logit error | max relative difference vs the FP32 reference, per image | small, reported |
| top-1 agreement | same top class as the FP32 reference | nearly all images |
| top-1 accuracy | correct label (only if your images are labeled) | close to the reference model's |

Agreement with the reference is the fair test of **your implementation**.
Accuracy also depends on the model and the images.

## 3. Is it fast?

```
 fps (throughput)  = frames classified ÷ wall time, over e.g. 30 s, live
 latency           = capture timestamp → labels ready, median and worst case
 network time      = time inside classify() on the DSP alone
```

Report all three, plus the ARM baseline: the same network and the same input
size on the ARM (your FP32 reference implementation, or any ARM runtime you
choose). Build and measure it yourself on this board.

```
 example report (made-up numbers: yours go here)
 ┌──────────────┬─────────┬──────────────┬───────────────┐
 │              │   fps   │ latency (ms) │ network (ms)  │
 ├──────────────┼─────────┼──────────────┼───────────────┤
 │ ARM FP32     │   ...   │     ...      │      ...      │
 │ cDSP (yours) │   ...   │     ...      │      ...      │
 └──────────────┴─────────┴──────────────┴───────────────┘
```

## 4. Showing the result

Printing labels to the terminal is enough for the challenge. Optional
extensions:

* draw the label onto the frame and save or stream it;
* ⚠️ this board also has an Arduino microcontroller with an LED matrix. Sending
  the top class to it (through the board's Arduino tooling, outside this
  repository) makes a self-contained gadget. Not covered or verified here.

## 5. A plan that works

```
 1. ARM: FP32 reference on the fixed image set → save logits (chapter 8B's export)
 2. DSP via FastRPC, one call per image file → logits match the reference (metric table)
 3. add live capture (or a video file), single-threaded → measure fps and latency
 4. pipeline (chapter 9B), then profile (chapter 9A's method) and optimize the largest bar
```

## 6. Pitfalls

| Symptom | Likely cause |
|---|---|
| correct on files, wrong live | camera pixel format or color order differs from the files |
| fps fine, latency grows | frames queued instead of dropped (ch. 9B §4) |
| first frame very slow | weight packing or page faults on the first call; do them at startup |
| labels off by one class | label file indexing (0-based vs 1-based, or a header line) |
| fps lower than the network time suggests | preprocessing or the RPC call is on the critical path; pipeline it |

## 7. Check yourself

1. Network time is 12 ms, preprocessing 4 ms, capture 33 ms per frame (a 30 fps
   camera). What fps can you reach, and what limits it?
2. Why measure top-1 *agreement* with the reference rather than only accuracy?
3. Which numbers in your report would change if you swapped in a faster camera?

## 8. Working with your LLM

> Read `AGENTS.md`, this chapter and CHALLENGES.md. Plan the system as the 4
> steps of §5: the FastRPC interface (one call per frame), where every buffer
> lives, and what is pipelined. Show me the plan before writing code. Step 1
> first: the ARM FP32 reference with saved logits for my image set.

## Terms introduced

fps · latency vs throughput (applied) · top-1 / top-5 · agreement vs accuracy ·
fixed evaluation set · overlay. See the [glossary](../GLOSSARY.md).
