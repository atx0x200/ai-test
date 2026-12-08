# Chapter 2: Math that HVX doesn't have (norms, activations, softmax)

> **Status: planned.** The concepts below are ready. The spec, grader and tiers
> come after we solve it ourselves. Claims marked ⚠️ are not yet verified on
> this board. Background: lesson 2, and the [glossary](../GLOSSARY.md).

## What you will build

The non-matrix operations every network needs between its matrix multiplies:

| function | formula | used by |
|---|---|---|
| RMSNorm | `y = x / sqrt(mean(x²) + ε) · g` | every LLM layer (track A) |
| softmax | `pᵢ = exp(xᵢ − max) / Σⱼ exp(xⱼ − max)` | attention, classifier output |
| SiLU | `x · σ(x)`, with `σ(x) = 1 / (1 + e⁻ˣ)` | LLM feed-forward (SwiGLU) |
| GELU | `½x(1 + tanh(√(2/π)(x + 0.044715x³)))` | many transformers |
| ReLU6 | `min(max(x, 0), 6)` | MobileNet (track B) |

All of them on **HVX**, in FP32, each with a **stated and tested error bound**.

Proposed API (final form comes with the spec):

```c
int hx_rmsnorm(const float *x, const float *g, float *y, int n, float eps);
int hx_softmax(const float *x, float *p, int n);            // one row
int hx_silu(const float *x, float *y, int n);                // also gelu, relu6
```

## 1. Two kinds of vector work

HVX operates on **128-byte vectors**: 32 FP32 lanes side by side (lesson 2).

**Elementwise** operations treat each lane independently. That's the easy kind:

```
 x: │ x0 │ x1 │ x2 │ ... │ x31 │
       ↓    ↓    ↓          ↓        one instruction, 32 results
 y: │ y0 │ y1 │ y2 │ ... │ y31 │     y = f(x)
```

A **reduction** combines lanes into one value (a sum, a max). Lanes don't talk
to each other directly. You have to rotate the vector and combine it with itself:

```
 start   [ a b c d e f g h ]           (8 lanes shown; HVX FP32 has 32)
 + rot 4 [ e f g h a b c d ]  →  [ a+e b+f c+g d+h  a+e b+f c+g d+h ]
 + rot 2                      →  every lane holds a+c+e+g or b+d+f+h
 + rot 1                      →  every lane holds the total
```

With 32 lanes, that's **5 rotate-and-add steps** (`Q6_V_vror_VR` by 64, 32, 16,
8 and 4 bytes). Then every lane holds the full sum. For a long array, first add
vectors together lane by lane (cheap), and do the 5-step **horizontal** reduction
only once at the end.

```c
acc = 0                                   // 32 partial sums, one per lane
for (i = 0; i < n; i += 32) acc += x[i..i+31]^2
for (r = 64; r >= 4; r /= 2) acc += rotate(acc, r bytes)
mean = lane0(acc) / n
```

## 2. The missing instructions

✅ Checked in the v75 header: HVX has IEEE FP32 **add, subtract, multiply, min
and max** (with `-mhvx-ieee-fp`), and conversions to and from integers. Among its
536 intrinsics there is **no divide, no square root, no exp, and no
reciprocal**. You build them from multiply and add. That's the core of this
chapter.

### 2.1 Reciprocal and reciprocal square root: guess, then refine

Newton's method improves a guess `y` for `1/a`, roughly **doubling the number of
correct digits** each step:

```
y ← y · (2 − a·y)                  converges to 1/a
y ← y · (1.5 − 0.5·a·y²)           converges to 1/sqrt(a)
```

The initial guess comes from a bit trick. An IEEE float's bits are roughly a
scaled logarithm of its value, so integer arithmetic on the bits approximates
arithmetic on the exponent:

```c
guess_bits = MAGIC - (bits(a) >> 1);      // ≈ 1/sqrt(a); MAGIC = 0x5f3759df (well known)
```

```
digits correct:  guess ~1  ──Newton──▶ ~2-3 ──Newton──▶ ~5-6 ──Newton──▶ ~7 (full FP32)
```

All of it is vector integer ops and FP32 multiplies, 32 lanes at a time.

### 2.2 exp(x): range reduction plus a polynomial

A polynomial can only approximate exp on a short interval. So split x into a
part you can do with bits and a small remainder:

```
exp(x) = 2^(x·log₂e) = 2^t          t = x · 1.4426950...
       = 2^n · 2^f                  n = integer part of t,  f = t − n  ∈ [0, 1)
                                    ─┬─   ─┬─
     put n straight into the exponent bits   polynomial on [0, 1): 5-6 terms for FP32
```

```c
t  = clamp(x, -87.3f, 88.7f) * LOG2E;    // outside this range FP32 under/overflows
n  = round_down(t);                      // vector float→int convert (check its rounding mode!)
f  = t - n;
p  = c5; p = p*f + c4; p = p*f + c3; ... p = p*f + c0;   // Horner's rule
y  = as_float( as_int(p) + (n << 23) );  // multiply by 2^n by adding to the exponent field
```

**Horner's rule** evaluates `c0 + c1 f + c2 f² + …` as `c0 + f(c1 + f(c2 + …))`:
one multiply and one add per coefficient. The coefficients (`cᵢ`) are a design
choice. Taylor coefficients work, while "minimax" coefficients fitted to the
interval give more accuracy with the same number of terms.

## 3. Softmax and the overflow trap

FP32's largest value is about 3.4·10³⁸, and `exp(89)` is already larger. Attention
scores can easily be that big. The standard fix costs one extra pass:

```
scores:    [ 95.0   93.5   12.0 ]
− max:     [  0.0   -1.5  -83.0 ]      exp of these can't overflow (all ≤ 0)
exp:       [  1.0   0.223  ~0  ]
÷ sum:     [ 0.818  0.182  ~0  ]       same result as the naive formula, without inf
```

Three passes over the row: **max** (reduction), **exp and sum** (elementwise plus
reduction), **scale by 1/sum** (one reciprocal, then elementwise).

Masked attention (chapter 7A) sets "forbidden" scores to −∞. Your exp has to
return exactly 0 for −∞, not NaN. That's what the clamp above is for.

## 4. Stating an error bound

"Accurate" means nothing until it's measured. Two common yardsticks:

* **Relative error** `|y − exact| / |exact|`. FP32's own rounding is about
  6·10⁻⁸.
* **ULP** (unit in the last place): the spacing between adjacent floats at that
  value. "Within 2 ULP" means at most 2 floats away from the exact answer.

The grader compares against an FP64 reference over the whole input range,
including the awkward values: 0, negatives, very large and very small numbers,
−∞ for softmax, and lengths that aren't multiples of 32 (use lesson 2 #3's masked
partial vectors for the tail).

## 5. Pitfalls

| Symptom | Likely cause |
|---|---|
| inf or NaN in softmax | max not subtracted, or exp(−∞) not handled |
| errors only near 0 for RMSNorm | ε missing or added in the wrong place |
| a slow kernel with plenty of vector math | runtime-sized arrays spilled to the stack (lesson 2 #8): check the asm for `vmem(r29` |
| results differ in the last few elements | tail of a length that isn't a multiple of 32 |
| exp exact at integers, wrong in between | the polynomial evaluated on the wrong interval (f not in [0, 1)) |

## 6. Check yourself

1. How many rotate-and-add steps does a 64-lane FP16 vector need for a full sum?
2. Why does softmax subtract the max and not the mean?
3. If one Newton step for `1/a` doubles the correct digits, how many steps does
   a 3-digit guess need for full FP32 (about 7 digits)?

## 7. Working with your LLM

> Read `AGENTS.md`, lesson `02-hvx-basics.c` and this chapter. Implement
> `hx_softmax` on HVX in FP32: max reduction, then a range-reduced polynomial exp,
> then sum and normalize. Before writing code, tell me which exp polynomial and
> interval you'll use, and what maximum relative error you expect. Then write a
> timed test against an FP64 reference that covers −∞ inputs and n not a
> multiple of 32.

LLMs know these algorithms well, but they often get HVX specifics wrong (which
conversion rounds how, which intrinsics exist). Ask the agent to **grep
`hvx_hexagon_protos.h`** for every intrinsic it plans to use.

## Terms introduced

elementwise · reduction (horizontal) · Newton's method · range reduction ·
Horner's rule · ULP · relative error · RMSNorm · softmax · SiLU · GELU ·
ReLU6. See the [glossary](../GLOSSARY.md).
