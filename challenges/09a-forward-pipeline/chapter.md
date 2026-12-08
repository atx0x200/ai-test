# Chapter 9A: Profile, then overlap (track A: small LLM)

> **Status: planned.** The concepts below are ready. The spec, grader and tiers
> come after we solve it ourselves. Claims marked ⚠️ are not yet verified on
> this board. Background: chapters 4 and 8A, and lesson 5 (stage 10).

## What you will build

1. A **timeline profiler** for a whole forward pass: every kernel, on every
   thread, with start and end times.
2. A schedule that **overlaps** independent work (HMX, HVX threads, weight
   copies), guided by that profile.

## 1. Measure first: Amdahl's law

> **Amdahl's law**: if a part taking fraction f of the time is made s times
> faster, the total speedup is `1 / ((1 − f) + f/s)`.

```
 forward pass, 10 ms:  [ HMX GEMMs 2 ms ][ HVX elementwise 3 ms ][ attention 4 ms ][ other 1 ms ]
 make the GEMMs infinitely fast:  10 → 8 ms   (only 1.25×)
```

✅ This repository already has a cautionary example. Lesson 5, stage 10 overlapped
HMX with HVX and gained **nothing** (17.4 → 17.4 ms), because HMX was only about
0.1 ms of the total. Overlap pays only for things that are both **large** and
**independent**.

## 2. A timeline profiler

Record events in a buffer (cheap), and print them after the run (expensive):

```c
typedef struct { uint16_t op, thread; uint32_t t0, t1; } ev;
static ev trace[8192]; static int ntrace;            // one writer per slot: use an atomic index
#define TRACE(op, body) do { uint32_t a = ticks(); body; \
        trace[atomic_inc(&ntrace)] = (ev){ op, thread_id(), a, ticks() }; } while (0)

TRACE(OP_QKV, hx_linear_w(...));
```

Then draw it, even as text:

```
 thread 0 (HMX) |qkv███|     |attn▓▓▓▓|  |wo██| |w13████|   |w2██|
 thread 1 (HVX) |      |rope▒|  sm▒▒▒ |  |    | |        |silu▒|
 thread 2 (copy)|▓▓▓▓▓▓▓ layer l+1 weights ▓▓▓▓▓▓▓▓▓▓▓▓▓▓|
                0      1      2      3      4      5      6 ms
```

Gaps on the HMX row are idle time. Long HVX bars between HMX bars are the
serial dependencies. Don't log inside timed regions: `LOG` costs about 1 ms
(✅ lesson 0).

## 3. What can actually overlap

Draw the **dependency graph**. An arrow means "needs the result of":

```
 rmsnorm ─▶ qkv ─▶ rope ─▶ attention ─▶ wo ─▶ ⊕ ─▶ rmsnorm ─▶ w1|w3 ─▶ silu⊙ ─▶ w2 ─▶ ⊕
                         (heads are independent of each other)
 weights of layer l+1 ── no dependency on layer l's math: can stream at any time
```

Within one token's layer, almost everything is a chain. The real opportunities:

| opportunity | why it's independent |
|---|---|
| **prefetch next layer's weights** (ch. 4) | weights don't depend on activations |
| **heads in parallel** | each head's attention is separate |
| **prefill: split tokens** | rows of a GEMM are independent; the HVX work for token block b can run while HMX does block b+1 |
| **pack A for the next GEMM** while HMX finishes this one | only if the next GEMM's input is already known |

## 4. A worker structure

```
                 ┌────────────┐   tasks    ┌────────────────┐
  main thread ──▶│ HMX issuer │◀──────────▶│ HVX workers ×3 │   hk_pool or QuRT threads
  (schedules)    └────────────┘   ready?   └────────────────┘
                        ▲
                        └── weight copier (ch. 4: HVX copy or DMA ⚠️)
```

✅ Two facts from earlier lessons shape it:
* The HMX issuing thread is busy while HMX runs a long stream (lesson 3 step 4).
* There are 4 HVX units (lesson 2 #9).

So: one HMX thread, up to 3 HVX workers, and the copier sharing an HVX unit.

## 5. Pitfalls

| Symptom | Likely cause |
|---|---|
| more threads, slower | DDR saturated (lesson 2 #9: 2 threads already saturate a streaming loop) or threads sharing cache lines |
| timeline shows HMX idle waiting for packing | packing on the critical path; move it earlier or onto another thread |
| results differ run to run | a race between producer and consumer threads (see ch. 4's buffer states) |
| profiler changes the timing | tracing too fine-grained; trace kernels, not loop iterations |

## 6. Check yourself

1. A pass is 40% GEMM, 35% elementwise, 25% attention. You overlap all
   elementwise work perfectly with the GEMMs. What's the best possible speedup?
2. Why is prefetching the next layer's weights almost always worthwhile in
   decode, but sometimes useless in prefill?
3. What does a long gap on the HMX row of the timeline tell you to fix first?

## 7. Working with your LLM

> Read `AGENTS.md` and this chapter. Add the TRACE profiler to my forward pass
> and print an ASCII timeline for one decode step and one 64-token prefill.
> Before changing any scheduling, list the three largest gaps or serial chains
> and estimate (with Amdahl's law) what fixing each could save.

Agents like to parallelize things straight away. Making the agent estimate the
gain first keeps it working on the parts that matter.

## Terms introduced

Amdahl's law · timeline / trace · critical path · dependency graph · prefetch ·
producer/consumer. See the [glossary](../GLOSSARY.md).
