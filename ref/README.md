# ref/ (maintainers: calibration material)

Reference solutions and hardware probes used to verify that a challenge can be
done on v75 and to set its tolerances and performance tiers. **Not for people
attempting the challenges.** Whether these get published is an open decision
(CHALLENGES.md).

| File | What it is |
|---|---|
| `bias-probe.c` | Checks every HMX bias-register field through the v75 `after_hf` store, against the manual's equation. |
| `01-scale-bias/solution.c` | Challenge 1 reference: `make grade-01 SOL=ref/01-scale-bias/solution.c` gives PASS / excellent (1.14 / 0.41 / 0.41 ms, 2026-11-29). |

To build the probe: use any HMX lesson's compile line with `-I.`, then
`./run_main_on_hexagon 3 probe.so unsigned_pd=1 stack_size=0x50000`.
