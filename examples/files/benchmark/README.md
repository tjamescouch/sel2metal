# Benchmark: `sel2metal` vs published `sel` and domain references

[&larr; the gallery](../../README.md) &middot; [the published `sel` benchmark](https://github.com/tjamescouch/sel/blob/main/examples/files/benchmark/README.md)

Compares `sel2metal` against [`sel`'s published Apple M3 Ultra timings](https://github.com/tjamescouch/sel/blob/main/examples/files/benchmark/README.md) (`$SEL_REPO/examples/files/benchmark/results.json`) **without running the `sel` reference implementation**.

* **`sel2metal` active backend**: `cpu-accelerate-f64`
  * *Note*: Metal GPU access was restricted in the sandbox that ran this build, so `sel2metal` ran its IEEE-754 `Accelerate.framework` float64 backend. Run `make bench && make gallery` in macOS Terminal to record live `metal-df64 (Apple M3 Ultra)` GPU timings, or `./build/make_gallery bench --backend cpu` to compare CPU/AMX vs GPU directly.
* **Published `sel` baseline**: Apple M3 Ultra (32 cores, JAX 0.10.2 on CPU float64)
* **Cold protocol**: fresh child process via `posix_spawn` — pays full `.sel` file read, parse, lower, analytical VJP/JVP autodiff, shader compilation, and first solve.
* **Warm protocol**: best of 3 in-process re-runs reusing cached compute pipelines.
* **Numerical agreement**: **28 / 29** benchmark cases verified within tolerance (`sel_published` = direct elementwise check against `results.json`; `cpp_ref` = exact C++ reference solver on local `.npz` fixture).

## Summary speedups (`sel` published time / `sel2metal` time; `> 1.0x` = `sel2metal` faster)

| slice | cases | cold speedup vs `sel` | warm speedup vs `sel` |
|---|---:|---:|---:|
| **like-for-like (`fair`)** | 16 | **18.42x** | **11.45x** |
| **different-method (`caveat`)** | 13 | **45.66x** | **31.63x** |
| **all 29 benchmark cases (geomean)** | 29 | **27.67x** | **18.05x** |

## 1. Like-for-like solves (`fair`)

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | warm speedup | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [`ring`](../ring/README.md) | 16 energy levels of a tight-binding ring (16x16 eigenproblem) | **11.0 ms** | 1.95 s | **176.53x** | **0.63 ms** | 38.8 ms | **61.31x** | 0.07 ms | `PASS 2.2e-15 <= 1e-12 (sel_published)` |
| [`lqr`](../lqr/README.md) | 40-step linear-quadratic regulator, 2 states | **22.6 ms** | 1.65 s | **72.97x** | **10.2 ms** | 0.40 s | **39.78x** | 0.41 ms | `PASS 1.3e-15 <= 1e-09 (sel_published)` |
| [`chirp`](../chirp/README.md) | nonlinear least squares, 160 samples, 8 parameters | **11.8 ms** | 1.43 s | **121.05x** | **2.1 ms** | 0.49 s | **228.59x** | 2.2 ms | `PASS 5.7e-12 <= 1e-06 (sel_published)` |
| [`arbitrage`](../arbitrage/README.md) | currency arbitrage LP, 4 currencies (16 unknowns) | **12.0 ms** | 2.72 s | **226.70x** | **1.3 ms** | 0.30 s | **226.69x** | 0.62 ms | `PASS 2.0e-13 <= 2e-07 (sel_published)` |
| [`blowup`](../blowup/README.md) | second mode of a nonlinear eigenvalue BVP (Bratu-type) | **28.3 ms** | 5.65 s | **199.61x** | **15.6 ms** | 3.50 s | **223.73x** | 24.8 ms | `PASS 0.0e+00 <= 1e-08 (sel_published)` |
| [`frontier`](../frontier/README.md) | long-only mean-variance frontier, 8 assets, 12 target returns | **31.3 ms** | 4.43 s | **141.37x** | **18.2 ms** | 2.06 s | **113.17x** | 24.6 ms | `PASS 6.7e-09 <= 1e-04 (cpp_ref)` |
| [`reforming`](../reforming/README.md) | steam-reforming equilibrium, 13 temperatures x 2 pressures | **80.3 ms** | 13.1 s | **162.65x** | **67.9 ms** | 11.4 s | **168.23x** | 6.8 ms | `PASS 2.0e-09 <= 5e-05 (sel_published)` |
| [`skyrmion`](../solitons/README.md) | energy of the hedgehog Skyrmion (radial profile BVP) | **0.23 s** | 4.61 s | **20.45x** | **0.22 s** | 2.80 s | **12.97x** | 12.7 ms | `PASS 1.2e-14 <= 1e-05 (sel_published)` |
| [`swarm`](../swarm/README.md) | 8 agents, 24 steps, collision-free (368 unknowns, ~700 constraints) | **0.21 s** | 9.97 s | **47.89x** | **0.20 s** | 1.86 s | **9.52x** | 0.74 s | `PASS 6.6e-12 <= 5e-05 (sel_published)` |
| [`transport`](../transport/README.md) | entropic optimal transport, 2200 x 1800 points | **16.6 s** | 2.82 s | **0.17x** | **16.3 s** | 0.99 s | **0.06x** | 34.8 s | `PASS 2.3e-09 <= 1e-05 (cpp_ref)` |
| [`turing`](../turing/README.md) | Gray-Scott reaction-diffusion, 128x128, 400 explicit steps | **0.36 s** | 2.54 s | **6.95x** | **0.33 s** | 1.53 s | **4.65x** | 52.7 ms | `PASS 2.4e-15 <= 1e-11 (cpp_ref)` |
| [`video`](../video/README.md) | Horn-Schunck optical flow, one frame pair (73,728 unknowns) | **29.3 s** | 3.83 s | **0.13x** | **29.4 s** | 2.96 s | **0.10x** | 0.22 s | `PASS 4.1e-04 <= 2e-03 (cpp_ref)` |
| [`denoise`](../denoise/README.md) | total-variation denoising, 48x48 image | **0.26 s** | 1.92 s | **7.36x** | **0.23 s** | 0.18 s | **0.80x** | 15.8 ms | `PASS 6.6e-08 <= 5e-03 (sel_published)` |
| [`ct`](../ct/README.md) | CT reconstruction, 48x48: ridge then total variation | **6.68 s** | 5.74 s | **0.86x** | **6.63 s** | 4.13 s | **0.62x** | 0.63 s | `PASS 5.8e-15 <= 2e-03 (cpp_ref)` |
| [`paths-lp`](../paths/README.md) | shortest-path field on a 32x32 grid, as a linear program | **3.58 s** | 5.69 s | **1.59x** | **3.50 s** | 4.62 s | **1.32x** | 21.8 ms | `PASS 2.1e-07 <= 2e-03 (cpp_ref)` |
| [`momentum`](../optimizers/README.md) | 500 steps of heavy-ball momentum on the Rosenbrock function | **13.6 ms** | 0.97 s | **71.34x** | **1.2 ms** | 80.2 ms | **69.12x** | 0.90 ms | `PASS 2.7e-15 <= 1e-12 (sel_published)` |

## 2. Different-method comparisons (`caveat`)

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | warm speedup | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [`bell`](../bell/README.md) | three lowest modes of a beaded string | **19.4 ms** | 7.63 s | **392.19x** | **8.6 ms** | 4.48 s | **518.46x** | 4.1 ms | `PASS 6.3e-10 <= 1e-03 (sel_published)` |
| [`overdrive`](../overdrive/README.md) | periodic steady state of a clipping op-amp circuit | **0.50 s** | 10.0 s | **20.12x** | **0.49 s** | 7.93 s | **16.27x** | 68.1 ms | `PASS 1.6e-15 <= 2e-03 (sel_published)` |
| [`schmitt`](../schmitt/README.md) | switching waveform of a comparator and a Schmitt trigger | **0.68 s** | 11.3 s | **16.55x** | **0.67 s** | 9.72 s | **14.58x** | 79.3 ms | `PASS 4.4e-13 <= 5e-02 (sel_published)` |
| [`soapfilm`](../soapfilm/README.md) | minimal surface over a square, 48x48 | **0.15 s** | 4.36 s | **28.55x** | **0.14 s** | 1.29 s | **9.19x** | 44.1 ms | `PASS 7.1e-15 <= 2e-03 (sel_published)` |
| [`paths-bellman`](../paths/README.md) | the same field by value iteration, 96 sweeps | **11.7 ms** | 1.06 s | **90.34x** | **1.3 ms** | 51.9 ms | **38.64x** | 1.3 ms | `PASS 0.0e+00 <= 1e-09 (cpp_ref)` |
| [`rectifier`](../circuit/README.md) | half-wave rectifier transient, 801 time points | **0.13 s** | 3.35 s | **25.92x** | **0.12 s** | 1.71 s | **14.32x** | 0.17 s | `PASS 7.7e-14 <= 5e-03 (sel_published)` |
| [`fano`](../tline/README.md) | broadband matching network: minimax gain over a band | **15.2 ms** | 1.38 s | **90.58x** | **6.0 ms** | 0.28 s | **47.50x** | 0.89 s | `PASS 1.5e-09 <= 2e-04 (sel_published)` |
| [`aufbau`](../aufbau/README.md) | screened-atom 2p and 3p energies (radial eigenproblem) | **31.2 ms** | 6.90 s | **220.89x** | **21.4 ms** | 2.99 s | **139.91x** | 28.0 ms | `PASS 8.6e-13 <= 2e-04 (sel_published)` |
| [`maxwell`](../maxwell/README.md) | a dipole's field in 2+1-D spacetime, until half a light-crossing | **7.40 s** | 77.1 s | **10.42x** | **7.29 s** | 73.7 s | **10.11x** | 70.3 ms | `PASS 2.2e-02 <= 3e-02 (sel_published)` |
| [`tsp`](../tsp/README.md) | travelling salesman, 40 cities: tour length | **0.45 s** | 9.98 s | **22.37x** | **0.43 s** | 8.79 s | **20.31x** | 0.26 s | `DIFF 1.6e-01 <= 2e-02 (cpp_ref)` |
| [`pendulum`](../pendulum/README.md) | a damped pendulum's swing from 2.4 rad over 20 s | **30.4 ms** | 6.16 s | **202.46x** | **20.2 ms** | 3.83 s | **189.68x** | 7.5 ms | `PASS 2.2e-15 <= 1e-03 (sel_published)` |
| [`double-well`](../schrodinger/README.md) | the two lowest levels of a quantum double well | **23.0 ms** | 5.95 s | **258.92x** | **12.7 ms** | 3.07 s | **242.25x** | 2.9 ms | `PASS 9.6e-13 <= 1e-04 (sel_published)` |
| [`trefoil`](../trefoil/README.md) | electrostatic energy of a charged trefoil knot in a box | **6.26 s** | 11.0 s | **1.76x** | **6.21 s** | 5.03 s | **0.81x** | 0.12 s | `PASS 1.1e-08 <= 2e-02 (sel_published)` |

