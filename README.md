# Scalar → HVX → HMX on the Hexagon v75 cDSP

A step-by-step course in using the Hexagon **HMX** matrix unit, starting from a
plain C matrix multiply. Every lesson is one self-checking, timed C file that runs
on the board's cDSP. **[GUIDE.md](GUIDE.md)** explains each one, with the
measured results.

| Lesson | Run it | What it covers |
|---|---|---|
| 0 | `make 00-hello-run` | running on the cDSP; output, FARF logging, timing |
| 1 | `make 01-scalar-gemm-run` (`-arm-run` for the ARM) | scalar matmul, loop order, the 32×32 tile loop nest HMX implements |
| 2 | `make 02-hvx-basics-run` | HVX: vector math, FP16 converts, masks, reductions, VTCM, threads |
| 3 | `make 03-hmx-tile-run` | HMX by hand: bring-up, layouts, one tile, deep/accumulate, timing |
| 4 | `make 04-hmx-gemm-run` | FP32 GEMM on HMX: 0.4 → 2738 GFLOP/s in four steps |
| 5 | `make 05-clinpack-hmx-run` | LINPACK with the LU update on HMX, an 11-stage optimization ladder |
| 6 | `make 06-dma-run` | user DMA: copying DDR ↔ VTCM while the cores compute (`hexdma.h`) |

## Setup

On the board (aarch64 Linux), after cloning:

```sh
./setup.sh          # once: downloads and installs the Hexagon SDK and tools here
make 00-hello-run   # should print the arch version (0x8d75) and "Done"
```

`setup.sh` (also `make setup`) downloads the community Hexagon SDK 6.7.0.0 and
the ARM64 Hexagon tools 19.0.02 from Qualcomm's public download site, checks
their SHA-256, and installs them in `Hexagon_SDK/` inside this project (about
12 GB with the downloads in `.downloads/`; both are ignored by git). The SDK
ships only x86-64 tools and expects version 21.0.04, so the script unpacks the
ARM64 tools into its `tools/HEXAGON_Tools/19.0.02` and links `21.0.04` to them.
It's safe to re-run. `make SDK=/path/to/Hexagon_SDK/<version>` uses another
install.

**Lesson 6 and `hexdma.h` need the SDK's userdma library**
(`addons/compute/libs/userdma`), which the community SDK 6.7 doesn't include.
Without it, `make check` skips lesson 6. Install the SDK's compute add-on into
`Hexagon_SDK/6.7.0.0/addons/compute`, or pass `UDMA=/path/to/userdma/utils_lib`.

* `make <lesson>-run` rebuilds and runs a lesson, then prints `output.txt`.
* `DEFS="..."` passes compile-time options, e.g. `make 04-hmx-gemm-run DEFS="-DM=256 -DK=2048"`.
* `make check` runs every lesson (plus the ARM builds) and expects `Done (0 failures)` from each.
* `make lessons` builds everything. `make clean` removes the build output.
* `make html` turns every `.md` file into an `.html` page beside it, for reading in a
  browser. The `.md` files are the source; `make clean` deletes the `.html` files.
* `journalctl -f | grep CDSP0` shows a running lesson's log live, even if it hangs.

## Files

| | |
|---|---|
| `00-…05-*.c` | the lessons |
| `hexkit.h` | the helpers the lessons share: logging/timing, FP16, HVX, thread pool, HMX setup |
| `setup.sh` | installs the Hexagon SDK and the ARM64 tools into `Hexagon_SDK/` (run once after cloning) |
| `hexdma.h` | documented user-DMA wrappers over the SDK's userdma library (built from your SDK install) |
| `lesson-template.c` | the starting point for a new lesson or challenge solution |
| `AGENTS.md` (`CLAUDE.md`) | rules and workflow for AI coding agents working in this repo |
| `CHALLENGES.md` | the plan for the AI-programming challenges |
| `challenges/` | the challenges, ready to attempt, and their grader (`make grade-01`); see `challenges/README.md` |
| `tools/md2html.py` | the Markdown → HTML converter behind `make html` (Python standard library only) |
| `ref/` | maintainers' reference solutions and probes used to calibrate the challenges |
| `docs/` | the Qualcomm Hexagon **V81** HMX Programmer's Reference (newer than this v75; GUIDE.md lesson 3 lists the differences) |
| `*.farf`, `*.debugconfig` | runtime config read by `run_main_on_hexagon` (FARF log levels, RPC timeout) |
