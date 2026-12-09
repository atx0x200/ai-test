# Chapter 5: Calling the DSP from Linux (FastRPC, IDL, shared memory)

> **Status: planned.** The concepts below are ready. The spec, grader and tiers
> come after we solve it ourselves. Claims marked ⚠️ are not yet verified on
> this board. Background: lesson 0, and the [glossary](../GLOSSARY.md).

## What you will build

So far every program has been a DSP `main()` started by `run_main_on_hexagon`.
Real applications run on **Linux** (the ARM side), in C or Python, and need
to *call* the DSP. You'll turn your `hx_*` functions into a library that an
ordinary Linux program can use:

```python
import hx                                    # Python, on the ARM
h = hx.open()
C = hx.linear(h, A, B, scale, bias, relu=True)   # runs on the cDSP's HMX
```

Along the way you'll measure the **cost of a call**, which decides how big a
piece of work has to be before sending it to the DSP is worthwhile.

## 1. The picture: a function call that crosses processors

```
  ARM (Linux)                                         cDSP (unsigned PD)
 ┌───────────────────────────┐                      ┌──────────────────────────────┐
 │ your app (C or Python)    │                      │                              │
 │   hxrpc_linear(h, A, ...) │                      │   hxrpc_linear(...)  ◀─ yours │
 │        │                  │                      │        ▲                     │
 │   ┌────▼─────┐            │                      │   ┌────┴─────┐               │
 │   │  stub    │ pack args  │                      │   │  skel    │ unpack args   │
 │   └────┬─────┘            │                      │   └────▲─────┘               │
 │   libcdsprpc + kernel ────┼──── FastRPC ────────▶│  FastRPC framework           │
 │        ◀──────────────────┼── results ───────────┼──────                        │
 └───────────────────────────┘                      └──────────────────────────────┘
```

> **FastRPC**: Qualcomm's remote procedure call between the application
> processor and a DSP.
> **Stub**: generated code on the caller's side that packs ("marshals") the
> arguments.
> **Skel** (skeleton): generated code on the DSP that unpacks them and calls
> your implementation.
> **IDL**: the interface description that both are generated from.

You don't write the stub or the skel. `qaic` writes them from your IDL file.
(`run_main_on_hexagon` itself is a FastRPC program: its skel is
`librun_main_on_hexagon_skel.so`, linked in this directory.)

## 2. Getting qaic

`qaic` is the IDL compiler. **The Hexagon SDK ships only an x86-64 build**, which
doesn't run on this board (aarch64). Check first:

```sh
make qaic-check      # prints the qaic it found, or these instructions
```

If it isn't available, build it from https://github.com/qualcomm/QAIC. Run the
steps **in this order**:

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

The binary ends up in `../QAIC/src/Linux_ReleaseG/ship/qaic`. (QAIC's README says
`dist-newstyle`, but that's not where it goes.) The Makefile looks there and on
`PATH`, or you can pass `QAIC=/path/to/qaic`. ✅ Verified: qaic 01.00.51, built on
this board.

## 3. Describing the interface (IDL)

An IDL file looks like a C header with **directions** on every pointer argument:

```idl
#include "remote.idl"                       // from the SDK: open/close of a handle

interface hxrpc : remote_handle64 {
    long linear(in  sequence<float> A,       // in:   copied/mapped to the DSP
                in  sequence<float> B,
                in  sequence<float> scale,
                in  sequence<float> bias,
                rout sequence<float> C,      // rout: written by the DSP, returned
                in  long M, in long N, in long K, in long relu);
};
```

> **sequence<T>**: an array whose length travels with it. In the generated C,
> each sequence becomes a pointer plus a length.
> **in / rout / inrout**: data that goes to the DSP, comes back from it, or both.
> Getting the direction right is what lets FastRPC skip unnecessary copies.

```
 qaic -mdll -I $SDK/incs hxrpc.idl
   ├─ hxrpc.h          the C prototypes (both sides include it)
   ├─ hxrpc_stub.c     → build with gcc for the ARM   → libhxrpc.so
   └─ hxrpc_skel.c     → build with hexagon-clang      → libhxrpc_skel.so
                          together with your implementation (your hx_* code)
```

The `remote_handle64` part gives you `hxrpc_open(uri, &handle)` and
`hxrpc_close(handle)`. Opening is what loads your skel onto the DSP: a natural
place to call `hx_init()`. Closing calls `hx_fini()`.

## 4. Where the time goes in a call

```
 ARM                                 DSP
 call ─▶ marshal ─▶ kernel ─▶ (map buffers, cache maintenance) ─▶ skel ─▶ YOUR CODE ─▶ return path
         └──────────────── overhead: paid on every call ─────────────────┘
```

Two things make the overhead small or large:

* **Buffers.** Big arrays that you allocate with **rpcmem** (`rpcmem_alloc`) are
  shared memory that both processors can see. Passing them avoids copying.
  ⚠️ How much this saves on this board is part of the challenge.
* **Call frequency.** Overhead is paid per call, so batch the work. One call per
  layer, or better one per whole forward pass, not one per tile.

The challenge's first measurement is an **empty call**: a function that does
nothing, timed from the ARM. Every later design decision depends on that number.

## 5. Unsigned PDs

Lessons run in an **unsigned PD**, a sandboxed DSP process that may load code
without a Qualcomm signature (`run_main_on_hexagon … unsigned_pd=1`). Your own
skel needs the same, which means requesting unsigned mode before opening the
handle. ⚠️ That a custom skel loads and runs HMX in an unsigned PD on this board
hasn't been verified yet. It's the first milestone of the challenge.

```c
// ARM side, before hxrpc_open (sketch; check remote.h in the SDK for the exact API)
struct remote_rpc_control_unsigned_module ctl = { .domain = CDSP_DOMAIN_ID, .enable = 1 };
remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &ctl, sizeof ctl);
hxrpc_open("file:///libhxrpc_skel.so?hxrpc_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h);
```

## 6. Python on top

Once `libhxrpc.so` exists, Python can call it through `ctypes` with no compiler
involved. NumPy arrays pass their data pointers:

```python
import ctypes, numpy as np
lib = ctypes.CDLL("./libhxrpc.so")
h = ctypes.c_uint64()
lib.hxrpc_open(URI, ctypes.byref(h))
A = np.ascontiguousarray(A, dtype=np.float32)          # row-major, contiguous
C = np.empty((M, N), dtype=np.float32)
fp = ctypes.POINTER(ctypes.c_float)
rc = lib.hxrpc_linear(h, A.ctypes.data_as(fp), A.size, ..., C.ctypes.data_as(fp), C.size, M, N, K, 1)
```

Alignment matters: your DSP code assumes 128-byte-aligned buffers (hx.h). A
plain NumPy array may not be aligned like that, so the binding has to allocate
aligned buffers (rpcmem allocations are) or copy into them.

## 7. Pitfalls

| Symptom | Likely cause |
|---|---|
| `open` fails with an error about signatures | unsigned mode not requested before opening |
| results correct from C, garbage from Python | dtype not float32, array not contiguous, or not aligned |
| everything works but is slower than the DSP-only run | call overhead dominates: too many small calls |
| the second run hangs | `hx_fini` not called on close, so HMX is still locked from the last session |
| qaic not found | see §2. The SDK's copy is x86-64 only. |

## 8. Check yourself

1. Which arguments of `linear` should be `in`, and which `rout`? What goes wrong
   if C is declared `in`?
2. A call costs 100 µs of overhead (a hypothetical number) and a 1024³ layer
   takes 1.2 ms. What overhead fraction does one call per layer have? And one
   call per 32×32 tile?
3. Why does `hxrpc_open` make a good place for `hx_init`?

## 9. Working with your LLM

> Read `AGENTS.md` and this chapter. Milestone 1 only: an IDL with one empty
> function, a skel built for an unsigned PD, a C program on the ARM that opens
> the handle, calls the function 1000 times and prints the mean call time. Run
> `make qaic-check` first. Show me the IDL and the build commands before
> running anything on the DSP.

FastRPC has many moving parts: two compilers, two libraries, a URI, and session
control. Have the agent get a trivial call working before it touches HMX.

## Terms introduced

FastRPC · stub · skel · IDL · marshaling · sequence · in/rout · rpcmem ·
unsigned PD · call overhead · ctypes. See the [glossary](../GLOSSARY.md).
