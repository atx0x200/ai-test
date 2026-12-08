# Challenge 1 review rubric

For a human or an LLM reviewer (e.g. `/code-review` with this file as the brief),
**after** `make grade-01` has passed. The grader decides pass/fail. This rubric
judges what tests can't. Score each item 0 (missing), 1 (partly) or 2 (done),
and give a one-line reason. Cite `file:line`.

| # | Item | What 2 looks like |
|---|---|---|
| 1 | **Fusion is real** | Scale, bias and ReLU are all in the bias register entries. There is no FP32 pass over C apart from the FP16→FP32 unpack. |
| 2 | **ReLU with every scale sign** | The code explains *why* the shape and bias fields are chosen the way they are, given that shape applies before the scale (negative and zero scales are handled on purpose, not by accident). |
| 3 | **Bias encoding** | FP16 + extra mantissa bits encoded correctly, with rounding stated. No per-call cost that grows with M (the table is built once per call, cheaply). |
| 4 | **Bias sets** | One 256-byte, 256-byte-aligned set per 32-channel column tile, loaded inside the HMX critical section before that tile's stores. |
| 5 | **Rules in AGENTS.md** | `hk_hmx_open`/`close`; HMX only inside `hk_hmx_enter`/`exit`; `after_hf` store; signed self-test; compile-time sizes in HVX kernels. |
| 6 | **Limits enforced** | Every limit in `hx.h` is checked before any work, and returns `HX_EINVAL`. VTCM use is computed, not assumed. |
| 7 | **Claims are measured** | Every performance or behaviour claim in comments or notes points to grader output or a timed run on this board. |
| 8 | **Reusable for challenge 2+** | Packing, bias encoding and the HMX tile loop are separate functions a later challenge can call. No globals tied to one call's shapes. |
| 9 | **Readable** | A reader who knows lesson 4 can follow the data path from the comments alone: layouts, which unit does what, and why. |

Report the total out of 18 and the three most valuable improvements.
