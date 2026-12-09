# Challenges (design; not yet published)

Ten AI-programming challenges of increasing difficulty: six shared, then four
in the track the user chooses (small LLM or camera vision). Users are expected to
solve them **with an LLM**, not by hand. Together the solutions build one library
(`hx.h`: HVX/HMX kernels callable from Linux), and challenge 10 uses it to run a
real model: an LLM generating text, or a CNN on a live camera feed. Each challenge is judged by a grader that we write and the solution
only links against.

**Status:** challenge 1 is ready (`challenges/01-scale-bias/`: spec, grader,
rubric, calibrated tiers; reference solution in `ref/`). The rest is design only. Each challenge is solved by us on this board before it is
published. That proves it is possible on v75, sets the performance tiers, and
lets the spec warn about the traps. Challenges marked *unverified* rely on
hardware behaviour nobody has confirmed on v75 yet.

Each challenge has a teaching chapter, `challenges/<dir>/chapter.md`, indexed in
`challenges/README.md`. The directories are `01-scale-bias`, `02-hvx-math`,
`03-gemv`, `04-dma-streaming`, `05-fastrpc`, `06-int8`, then `07a-attention`,
`08a-transformer-block`, `09a-forward-pipeline`, `10a-tiny-llm` (track A) and
`07b-convolution`, `08b-cnn-backbone`, `09b-frame-pipeline`,
`10b-camera-classifier` (track B). `make grade-07a` etc. will work once a
challenge has a grader.

## The ladder: a shared core, then two tracks

Challenges 1–6 are the same for everyone. At challenge 7 the user picks a
track, small LLM (A) or camera vision (B), and finishes that track's 7–10.
Both tracks use the same grader and scorecard format; only the reference
models and the metrics differ.

### Shared core

| # | Challenge | New skill | Why both tracks need it | v75 status |
|---|---|---|---|---|
| 1 | Per-channel scale + bias (+ ReLU) fused into the HMX store | HMX bias register | A: dequant scales. B: batch-norm folding | **verified, ready** |
| 2 | RMSNorm, SiLU/GELU/ReLU6, softmax on HVX, with stated error bounds | HVX math, `exp` approximation, reductions | A: every layer. B: activations, classifier softmax | |
| 3 | GEMV and small-M GEMM; find the HMX vs. HVX crossover | inference shapes; when NOT to use HMX | A: every decode step. B: the FC head | |
| 4 | **The DMA challenge.** Weights larger than VTCM, streamed from DDR by the DMA engine while HMX runs (double buffering) | DMA (`hexdma.h`): descriptors, 1-D/2-D, chains, cache bypass, timeouts; overlap | A: always. B: ResNet-size models | DMA verified (lesson 6); the grader builds the SDK userdma library when `checks.json` has `"dma": true` |
| 5 | FastRPC library: IDL interface, rpcmem buffers, measured call overhead, Python binding | ARM↔DSP integration | tokens / camera frames come from Linux | unverified (custom skel in an unsigned PD) |
| 6 | INT8 weights with per-channel scales | HMX data types, quantization | both; central for vision | unverified |

### Track A: small LLM

| # | Challenge | New skill |
|---|---|---|
| 7A | Attention: tiled QKᵀ → softmax → V, causal mask, K > 1024 | fusing HMX and HVX; KV-cache layout |
| 8A | A full transformer block (RMSNorm, QKV, RoPE, attention, SwiGLU MLP) against an FP32 reference | composition, error budget |
| 9A | Pipeline a whole forward pass: overlap HVX elementwise work with HMX; profile it | threads, scheduling |
| 10A | **Capstone:** llama2.c-style generation (TinyStories 15M–110M) with the forward pass on the cDSP | everything |

Capstone measure: tokens/s on the cDSP vs. the same code on the ARM, with tokens
matching the ARM FP32 reference to a stated tolerance. Model and code: llama2.c
and its TinyStories checkpoints (MIT).

### Track B: camera vision

| # | Challenge | New skill |
|---|---|---|
| 7B | Convolution on HMX via implicit GEMM / im2col into crouton layout; depthwise conv on HVX as the layer that does not fit HMX | conv layouts, choosing the unit per layer |
| 8B | A CNN backbone (e.g. MobileNetV2) against an FP32 reference | composition, error budget across layers |
| 9B | Frame pipeline: resize/normalize on HVX, overlapping frame N+1 preprocessing with frame N inference | threads, scheduling, streaming input |
| 10B | **Capstone:** live USB-camera classification (or detection) with inference on the cDSP | everything |

Capstone measure: frames/s on the cDSP vs. the same model on the ARM, with top-1
labels agreeing with the ARM FP32 reference on a fixed image set (and live
camera as the demo). Use permissively licensed weights (e.g. torchvision
MobileNetV2, BSD). Avoid AGPL models such as Ultralytics YOLO, which users would
inherit.

### Balance between the tracks

Each track keeps one hard data-layout problem (A: KV cache / attention fusion,
B: im2col / conv layouts) and one pipelining problem, so 7–10 should be about
equally hard. Calibration doubles from challenge 7 on: both forks are solved on
this board before publishing.

## Challenge 5 prerequisite: qaic

Generating FastRPC stubs and skels from IDL needs `qaic`. The Hexagon SDK ships
only an **x86-64** `qaic` (`ipc/fastrpc/qaic/Ubuntu/qaic`), which doesn't run on
the board. Check first:

```sh
make qaic-check      # prints the qaic it found, or these instructions
```

If it isn't available, build it from https://github.com/qualcomm/QAIC. The steps
have to be done **in this order**:

```sh
sudo apt-get install make git
git clone https://github.com/qualcomm/QAIC.git ../QAIC        # next to this project
curl --proto '=https' --tlsv1.2 -sSf https://get-ghcup.haskell.org | sh   # only if ~/.ghcup is missing
source ~/.ghcup/env
ghcup install ghc 9.10.3
ghcup set ghc 9.10.3
ghcup install cabal 3.12.1.0
ghcup set cabal 3.12.1.0
cd ../QAIC/src
cabal update
make
```

The binary ends up in `../QAIC/src/Linux_ReleaseG/ship/qaic`. QAIC's README says
`dist-newstyle`, but that's not where it goes. The Makefile looks there and on
`PATH`, or you can pass `QAIC=/path/to/qaic`. Verified with qaic 01.00.51 built
on this board.

## How solutions are judged

Implemented in `challenges/` (`grade.py`, `harness.h`, per-challenge `grade.c` and
`checks.json`); `challenges/README.md` describes it for users.

**1. Grader (`make grade-NN`)**. It decides pass/fail and is fixed code:
- The harness owns the data (random seed at runtime), the FP64 reference, the
  tolerances and the timing (stopped at a read of HMX output).
- Correctness cases: signed data, shapes that aren't multiples of 32, K > 1024,
  repeated calls (stale bias/accumulator state), aliasing where the API allows it.
- Robustness: several runs in a row, then lesson 00, to prove the cDSP is
  healthy and power/locks were released.
- Performance tiers (pass / good / excellent), set from our reference solutions.
- Output: a scorecard (Markdown + JSON).
- Tamper check: a checksum of the harness files, because LLMs do "fix" failing
  tests by editing them.

**2. Static checks.** `-Wall -Werror`, no `vmem(r29` in kernels marked hot, and no
banned patterns (V81 `cvt` store pair, bare `hmx_lock`, HVX float without
`-mhvx-ieee-fp`).

**3. Review rubric**, per challenge, for what tests can't judge: reuse of
`hexkit.h`/`hx.h`, layout reasoning documented, every performance claim backed
by grader output, and whether the next challenge can build on it. It works for a
human or an LLM reviewer. It is advisory; the grader decides.

## Open decisions

* Reference solutions: public repo, private, or a separate branch published
  later. If they're public, users' LLMs will copy them.
* Leaderboard: GitHub CI can't reach the DSP, so scores would be self-reported
  scorecards.
