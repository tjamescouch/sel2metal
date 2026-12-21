# Benchmark: `sel2metal` vs published `sel` and domain references

[&larr; the gallery](../../README.md) &middot; [the published `sel` benchmark](https://github.com/tjamescouch/sel/blob/main/examples/files/benchmark/README.md)

Compares `sel2metal` against [`sel`'s published Apple M3 Ultra timings](https://github.com/tjamescouch/sel/blob/main/examples/files/benchmark/README.md) (`$SEL_REPO/examples/files/benchmark/results.json`) **without running the `sel` reference implementation**.

* **`sel2metal` active backend**: `metal-df64 (Apple M3 Ultra) + cpu-accelerate-f64`
* **Published `sel` baseline**: Apple M3 Ultra (32 cores, JAX 0.10.2 on CPU float64)
* **Cold protocol**: fresh child process via `posix_spawn` — pays full `.sel` file read, parse, lower, analytical VJP/JVP autodiff, shader compilation, and first solve.
* **Warm protocol**: best of 3 in-process re-runs reusing cached compute pipelines.
* **Numerical agreement**: **29 / 29** benchmark cases verified within tolerance (`sel_published` = direct elementwise check against `results.json`; `cpp_ref` = exact C++ reference solver on local `.npz` fixture).

## Summary speedups (`sel` published time / `sel2metal` time; `> 1.0x` = `sel2metal` faster)

| slice | cases | cold speedup vs `sel` | warm speedup vs `sel` |
|---|---:|---:|---:|
| **like-for-like (`fair`)** | 16 | **20.99x** | **16.44x** |
| **different-method (`caveat`)** | 13 | **42.15x** | **39.10x** |
| **all 29 benchmark cases (geomean)** | 29 | **28.69x** | **24.24x** |

## 1. Like-for-like solves (`fair`)

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | warm speedup | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [`ring`](../ring/README.md) | 16 energy levels of a tight-binding ring (16x16 eigenproblem) | **20.2 ms** | 1.95 s | **96.72x** | **0.62 ms** | 38.8 ms | **62.92x** | 0.07 ms | `PASS 2.2e-15 <= 1e-12 (sel_published)` |
| [`lqr`](../lqr/README.md) | 40-step linear-quadratic regulator, 2 states | **28.1 ms** | 1.65 s | **58.50x** | **9.6 ms** | 0.40 s | **42.17x** | 0.41 ms | `PASS 1.3e-15 <= 1e-09 (sel_published)` |
| [`chirp`](../chirp/README.md) | nonlinear least squares, 160 samples, 8 parameters | **20.6 ms** | 1.43 s | **69.50x** | **1.9 ms** | 0.49 s | **260.55x** | 2.2 ms | `PASS 5.7e-12 <= 1e-06 (sel_published)` |
| [`arbitrage`](../arbitrage/README.md) | currency arbitrage LP, 4 currencies (16 unknowns) | **19.6 ms** | 2.72 s | **138.87x** | **1.1 ms** | 0.30 s | **256.75x** | 0.62 ms | `PASS 2.0e-13 <= 2e-07 (sel_published)` |
| [`blowup`](../blowup/README.md) | second mode of a nonlinear eigenvalue BVP (Bratu-type) | **32.4 ms** | 5.65 s | **174.37x** | **13.8 ms** | 3.50 s | **253.17x** | 24.8 ms | `PASS 0.0e+00 <= 1e-08 (sel_published)` |
| [`frontier`](../frontier/README.md) | long-only mean-variance frontier, 8 assets, 12 target returns | **38.9 ms** | 4.43 s | **113.75x** | **17.1 ms** | 2.06 s | **120.65x** | 24.6 ms | `PASS 8.2e-09 <= 1e-04 (cpp_ref)` |
| [`reforming`](../reforming/README.md) | steam-reforming equilibrium, 13 temperatures x 2 pressures | **80.6 ms** | 13.1 s | **162.04x** | **61.2 ms** | 11.4 s | **186.64x** | 6.8 ms | `PASS 2.0e-09 <= 5e-05 (sel_published)` |
| [`skyrmion`](../solitons/README.md) | energy of the hedgehog Skyrmion (radial profile BVP) | **0.22 s** | 4.61 s | **21.09x** | **0.20 s** | 2.80 s | **14.02x** | 12.7 ms | `PASS 1.2e-14 <= 1e-05 (sel_published)` |
| [`swarm`](../swarm/README.md) | 8 agents, 24 steps, collision-free (368 unknowns, ~700 constraints) | **0.19 s** | 9.97 s | **51.43x** | **0.17 s** | 1.86 s | **10.65x** | 0.74 s | `PASS 6.6e-12 <= 5e-05 (sel_published)` |
| [`transport`](../transport/README.md) | entropic optimal transport, 2200 x 1800 points | **2.14 s** | 2.82 s | **1.32x** | **1.92 s** | 0.99 s | **0.52x** | 34.8 s | `PASS 4.3e-10 <= 1e-05 (cpp_ref)` |
| [`turing`](../turing/README.md) | Gray-Scott reaction-diffusion, 128x128, 400 explicit steps | **0.35 s** | 2.54 s | **7.29x** | **0.32 s** | 1.53 s | **4.82x** | 52.7 ms | `PASS 2.4e-15 <= 1e-11 (cpp_ref)` |
| [`video`](../video/README.md) | Horn-Schunck optical flow, one frame pair (73,728 unknowns) | **27.6 s** | 3.83 s | **0.14x** | **27.7 s** | 2.96 s | **0.11x** | 0.22 s | `PASS 1.1e-04 <= 2e-03 (cpp_ref)` |
| [`denoise`](../denoise/README.md) | total-variation denoising, 48x48 image | **0.25 s** | 1.92 s | **7.78x** | **0.23 s** | 0.18 s | **0.81x** | 15.8 ms | `PASS 6.6e-08 <= 5e-03 (sel_published)` |
| [`ct`](../ct/README.md) | CT reconstruction, 48x48: ridge then total variation | **0.69 s** | 5.74 s | **8.37x** | **0.48 s** | 4.13 s | **8.67x** | 0.63 s | `PASS 8.0e-15 <= 2e-03 (cpp_ref)` |
| [`paths-lp`](../paths/README.md) | shortest-path field on a 32x32 grid, as a linear program | **3.31 s** | 5.69 s | **1.72x** | **3.27 s** | 4.62 s | **1.41x** | 21.8 ms | `PASS 2.1e-07 <= 2e-03 (cpp_ref)` |
| [`momentum`](../optimizers/README.md) | 500 steps of heavy-ball momentum on the Rosenbrock function | **19.5 ms** | 0.97 s | **49.79x** | **1.1 ms** | 80.2 ms | **71.57x** | 0.90 ms | `PASS 2.7e-15 <= 1e-12 (sel_published)` |

## 2. Different-method comparisons (`caveat`)

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | warm speedup | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [`bell`](../bell/README.md) | three lowest modes of a beaded string | **26.4 ms** | 7.63 s | **289.22x** | **8.0 ms** | 4.48 s | **560.50x** | 4.1 ms | `PASS 6.3e-10 <= 1e-03 (sel_published)` |
| [`overdrive`](../overdrive/README.md) | periodic steady state of a clipping op-amp circuit | **0.50 s** | 10.0 s | **20.20x** | **0.48 s** | 7.93 s | **16.58x** | 68.1 ms | `PASS 1.6e-15 <= 2e-03 (sel_published)` |
| [`schmitt`](../schmitt/README.md) | switching waveform of a comparator and a Schmitt trigger | **1.08 s** | 11.3 s | **10.44x** | **0.64 s** | 9.72 s | **15.22x** | 79.3 ms | `PASS 4.7e-13 <= 5e-02 (sel_published)` |
| [`soapfilm`](../soapfilm/README.md) | minimal surface over a square, 48x48 | **0.16 s** | 4.36 s | **27.37x** | **0.14 s** | 1.29 s | **9.25x** | 44.1 ms | `PASS 7.1e-15 <= 2e-03 (sel_published)` |
| [`paths-bellman`](../paths/README.md) | the same field by value iteration, 96 sweeps | **20.0 ms** | 1.06 s | **53.14x** | **1.3 ms** | 51.9 ms | **39.15x** | 1.3 ms | `PASS 0.0e+00 <= 1e-09 (cpp_ref)` |
| [`rectifier`](../circuit/README.md) | half-wave rectifier transient, 801 time points | **0.14 s** | 3.35 s | **24.57x** | **0.12 s** | 1.71 s | **14.51x** | 0.17 s | `PASS 7.7e-14 <= 5e-03 (sel_published)` |
| [`fano`](../tline/README.md) | broadband matching network: minimax gain over a band | **24.7 ms** | 1.38 s | **55.83x** | **5.5 ms** | 0.28 s | **51.47x** | 0.89 s | `PASS 1.5e-09 <= 2e-04 (sel_published)` |
| [`aufbau`](../aufbau/README.md) | screened-atom 2p and 3p energies (radial eigenproblem) | **42.4 ms** | 6.90 s | **162.80x** | **21.0 ms** | 2.99 s | **141.95x** | 28.0 ms | `PASS 8.6e-13 <= 2e-04 (sel_published)` |
| [`maxwell`](../maxwell/README.md) | a dipole's field in 2+1-D spacetime, until half a light-crossing | **3.53 s** | 77.1 s | **21.84x** | **3.11 s** | 73.7 s | **23.71x** | 70.3 ms | `PASS 2.3e-02 <= 3e-02 (sel_published)` |
| [`tsp`](../tsp/README.md) | travelling salesman, 40 cities: tour length | **0.40 s** | 9.98 s | **24.97x** | **0.38 s** | 8.79 s | **22.97x** | 0.26 s | `PASS 0.0e+00 <= 1e-02 (sel_published)` |
| [`pendulum`](../pendulum/README.md) | a damped pendulum's swing from 2.4 rad over 20 s | **46.0 ms** | 6.16 s | **133.89x** | **18.9 ms** | 3.83 s | **203.28x** | 7.5 ms | `PASS 2.2e-15 <= 1e-03 (sel_published)` |
| [`double-well`](../schrodinger/README.md) | the two lowest levels of a quantum double well | **38.9 ms** | 5.95 s | **152.83x** | **12.3 ms** | 3.07 s | **249.30x** | 2.9 ms | `PASS 9.6e-13 <= 1e-04 (sel_published)` |
| [`trefoil`](../trefoil/README.md) | electrostatic energy of a charged trefoil knot in a box | **1.84 s** | 11.0 s | **6.00x** | **1.51 s** | 5.03 s | **3.33x** | 0.12 s | `PASS 1.1e-08 <= 2e-02 (sel_published)` |

