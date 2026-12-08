# Scorecard: 01-scale-bias

**Verdict: PASS**, performance tier **excellent**

| | |
|---|---|
| date | 2026-11-29T12:04:12 |
| solution | `ref/01-scale-bias/solution.c` (sha256 `c03556547bc896e9`) |
| grader | sha256 `056559a926e94fc1` (unmodified) |
| hexkit.h | unmodified |
| seed | 3243572001523 |
| cDSP healthy afterwards | yes |

## Static checks

| check | result | note |
|---|---|---|
| uses the HMX bias register (Q6_bias_mxmem2_A) | ok |  |
| uses the v75 store (Q6_mxmem_AR_after_hf) | ok |  |
| avoids the V81 cvt store pair, which clamps negatives on v75 | ok |  |
| avoids the legacy HMX lock, which hangs on this cDSP | ok |  |
| compiles with -Wall -Werror | ok |  |
| HVX stack accesses vmem(r29) in asm | info | 0 (0 is ideal; many in a hot loop costs 3-4x) |

## Tests

| test | result | max err/tol | note |
|---|---|---|---|
| hx_init | ok |  |  |
| one tile 32x32x32, positive scales | ok | 0.179 |  |
| 64x64x64, positive scales | ok | 0.175 |  |
| 64x64x64, relu | ok | 0.179 |  |
| 64x64x64, mixed-sign/zero scales | ok | 0.19 |  |
| 64x64x64, relu, mixed-sign/zero scales | ok | 0.189 |  |
| rectangular 96x160x320, relu | ok | 0.183 |  |
| K = 2048 (beyond one deep pair) | ok | 0.219 |  |
| int8-style dequant, sums > FP16 max | ok | 0.0985 |  |
| int8-style dequant, relu | ok | 0.0963 |  |
| repeated calls, new scale/bias | ok | 0.203 |  |
| rejects out-of-limit shapes | ok |  |  |
| HMX reopens after hx_fini | ok |  |  |

## Performance (median of 5)

| shape | ms | GFLOP/s | tier | good ≤ | excellent ≤ |
|---|---|---|---|---|---|
| 1024 x 1024 x 1024 | 1.144 | 1877 | excellent | 3.0 | 1.3 |
| 128 x 512 x 2048 (prefill-like) | 0.416 | 645 | excellent | 1.1 | 0.48 |
| 32 x 1024 x 1024 (small batch) | 0.435 | 154 | excellent | 1.1 | 0.47 |

## Grader log

```
grade-01: fused linear layer (hx_linear), seed 3243572001523
VTCM: 8388608 bytes total, 8388608 available
VTCM 7340032 bytes at ff000000 (lock3 HMX locking)
power: clock vote rc=0x0, HMX power up rc=0x0
HMX selftest: 0 of 1024 values out of tolerance
  hx_init                                      PASS  
correctness
  one tile 32x32x32, positive scales           PASS  max err/tol 0.179  
  64x64x64, positive scales                    PASS  max err/tol 0.175  
  64x64x64, relu                               PASS  max err/tol 0.179  
  64x64x64, mixed-sign/zero scales             PASS  max err/tol 0.19  
  64x64x64, relu, mixed-sign/zero scales       PASS  max err/tol 0.189  
  rectangular 96x160x320, relu                 PASS  max err/tol 0.183  
  K = 2048 (beyond one deep pair)              PASS  max err/tol 0.219  
  int8-style dequant, sums > FP16 max          PASS  max err/tol 0.0985  
  int8-style dequant, relu                     PASS  max err/tol 0.0963  
  repeated calls, new scale/bias               PASS  max err/tol 0.203  
  rejects out-of-limit shapes                  PASS  
performance (median of 5, relu, after one warm-up call)
  1024 x 1024 x 1024                           ok  median 1.144 ms  1876.7 GFLOP/s  
  128 x 512 x 2048 (prefill-like)              ok  median 0.416 ms  644.7 GFLOP/s  
  32 x 1024 x 1024 (small batch)               ok  median 0.435 ms  154.4 GFLOP/s  
power: clock vote rc=0x0, HMX power down rc=0x0
VTCM: 8388608 bytes total, 8388608 available
VTCM 65536 bytes at ff000000 (lock3 HMX locking)
power: clock vote rc=0x0, HMX power up rc=0x0
HMX selftest: 0 of 1024 values out of tolerance
power: clock vote rc=0x0, HMX power down rc=0x0
  HMX reopens after hx_fini                    PASS  
Done (0 failures)
```
