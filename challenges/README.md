# Challenges

AI-programming challenges for the Hexagon v75 HMX/HVX units. They're meant to be
solved **with an LLM coding agent**. The lessons in the parent directory are the
background, and `../AGENTS.md` holds the rules your agent should load.
`../CHALLENGES.md` has the full plan: six shared challenges, then a small-LLM or
camera-vision track.

Each challenge has a **chapter** (`chapter.md`): the concepts from first principles,
with diagrams and pseudo-code, for readers interested in DSP programming but new
to it. Read the chapter, then the spec (`README.md`). Terms are defined in the
[glossary](GLOSSARY.md).

| # | Chapter | Spec and grader |
|---|---|---|
| 1 | [Let HMX finish the job: fused scale, bias and ReLU](01-scale-bias/chapter.md) | [ready](01-scale-bias/README.md) |
| 2 | [Math that HVX doesn't have: norms, activations, softmax](02-hvx-math/chapter.md) | planned |
| 3 | [When not to use HMX: GEMV, small batches, prepacked weights](03-gemv/chapter.md) | planned |
| 4 | [DMA: streaming weights bigger than VTCM while HMX works](04-dma-streaming/chapter.md) | planned |
| 5 | [Calling the DSP from Linux: FastRPC, IDL, shared memory](05-fastrpc/chapter.md) | planned |
| 6 | [Fewer bits: INT8 weights and quantization](06-int8/chapter.md) | planned |

Then choose a track:

| # | Track A: small LLM | # | Track B: camera vision |
|---|---|---|---|
| 7A | [Attention](07a-attention/chapter.md) | 7B | [Convolution](07b-convolution/chapter.md) |
| 8A | [A whole transformer block](08a-transformer-block/chapter.md) | 8B | [A whole CNN](08b-cnn-backbone/chapter.md) |
| 9A | [Profile, then overlap](09a-forward-pipeline/chapter.md) | 9B | [From camera frames to the network](09b-frame-pipeline/chapter.md) |
| 10A | [Capstone: a small LLM on the cDSP](10a-tiny-llm/chapter.md) | 10B | [Capstone: live camera classification](10b-camera-classifier/chapter.md) |

Chapters 2–10 are written ahead of their specs. Hardware claims marked ✅ are
measured on this board, and ⚠️ marks what is not verified yet.

## Working on a challenge

1. Read the challenge's `README.md`, the specification. The API is in `hx.h`.
2. Write your solution in the challenge's `solution.c` (it starts as a stub).
3. `make grade-NN`. It writes `scorecard.md` and `scorecard.json` into the
   challenge directory.
4. Optionally, have a reviewer apply the challenge's `rubric.md`.

## What the grader does

`grade.py` runs these steps every time. A failed step is recorded, and the
scorecard is always written.

1. **Integrity:** the grader files (`hx.h`, `harness.h`, `grade.py`, each
   challenge's `grade.c` and `checks.json`) are compared with `SHA256SUMS`. A
   modified grader fails the verdict. The scorecard records the grader's checksum
   and whether `hexkit.h` was changed (that is allowed).
2. **Static checks:** `-Wall -Werror`, required and banned patterns, and HVX stack
   traffic in the generated asm.
3. **Run on the cDSP** under a 300 s timeout:
   * random data with a new seed every run;
   * an FP64 reference computed by the grader;
   * guard zones around every buffer, and a checksum on every input.
4. **Health:** after `hx_fini`, HMX must reopen and pass its self-test, and
   lesson 00 must run.
5. **Score:** PASS needs every test and check to pass. The performance tier
   (pass / good / excellent) is the lowest one across the timed shapes.

Scorecards are self-reported: nobody but you runs your code on your board. The
grader checksum on the card shows which grader produced it.

**Don't edit the grader files to make a test pass.** If you believe a test is
wrong, say so (open an issue) with the scorecard attached.

## For maintainers

After changing any grader file, run `make grader-sums` to update `SHA256SUMS`.
Calibrate a new challenge's tiers with a reference solution before publishing it.
