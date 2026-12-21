# Benchmark: `sel2metal` vs published `sel` and domain references

[&larr; the gallery](../../README.md) &middot; [the published `sel` benchmark](https://github.com/tjamescouch/sel/blob/main/examples/files/benchmark/README.md)

Compares `sel2metal` against [`sel`'s published Apple M3 Ultra timings](https://github.com/tjamescouch/sel/blob/main/examples/files/benchmark/README.md) (`$SEL_REPO/examples/files/benchmark/results.json`) **without running the `sel` reference implementation**.

* **`sel2metal` active backend**: `metal-df64 (Apple M3 Ultra) + cpu-accelerate-f64`
* **Published `sel` baseline**: Apple M3 Ultra (32 cores, JAX 0.10.2 on CPU float64)
* **Cold protocol**: fresh child process via `posix_spawn` — pays full `.sel` file read, parse, lower, analytical VJP/JVP autodiff, shader compilation, and first solve.
* **Warm protocol**: best of 3 in-process re-runs reusing cached compute pipelines.
* **Numerical agreement**: **28 / 29** benchmark cases verified within tolerance (`sel_published` = direct elementwise check against `results.json`; `cpp_ref` = exact C++ reference solver on local `.npz` fixture).

## Summary speedups (`sel` published time / `sel2metal` time; `> 1.0x` = `sel2metal` faster)

| slice | cases | cold speedup vs `sel` | warm speedup vs `sel` |
|---|---:|---:|---:|
| **like-for-like (`fair`)** | 16 | **20.64x** | **16.13x** |
| **different-method (`caveat`)** | 13 | **36.46x** | **38.72x** |
| **all 29 benchmark cases (geomean)** | 29 | **26.63x** | **23.89x** |

## 1. Like-for-like solves (`fair`)

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | warm speedup | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [`ring`](../ring/README.md) | 16 energy levels of a tight-binding ring (16x16 eigenproblem) | **19.2 ms** | 1.95 s | **101.81x** | **0.62 ms** | 38.8 ms | **63.05x** | 0.07 ms | `PASS 2.2e-15 <= 1e-12 (sel_published)` |
| [`lqr`](../lqr/README.md) | 40-step linear-quadratic regulator, 2 states | **34.9 ms** | 1.65 s | **47.16x** | **9.5 ms** | 0.40 s | **42.65x** | 0.41 ms | `PASS 1.3e-15 <= 1e-09 (sel_published)` |
| [`chirp`](../chirp/README.md) | nonlinear least squares, 160 samples, 8 parameters | **19.6 ms** | 1.43 s | **72.91x** | **1.9 ms** | 0.49 s | **253.34x** | 2.2 ms | `PASS 5.7e-12 <= 1e-06 (sel_published)` |
| [`arbitrage`](../arbitrage/README.md) | currency arbitrage LP, 4 currencies (16 unknowns) | **19.0 ms** | 2.72 s | **143.03x** | **1.1 ms** | 0.30 s | **256.92x** | 0.62 ms | `PASS 2.0e-13 <= 2e-07 (sel_published)` |
| [`blowup`](../blowup/README.md) | second mode of a nonlinear eigenvalue BVP (Bratu-type) | **36.1 ms** | 5.65 s | **156.65x** | **14.6 ms** | 3.50 s | **238.80x** | 24.8 ms | `PASS 0.0e+00 <= 1e-08 (sel_published)` |
| [`frontier`](../frontier/README.md) | long-only mean-variance frontier, 8 assets, 12 target returns | **37.3 ms** | 4.43 s | **118.72x** | **18.2 ms** | 2.06 s | **113.59x** | 24.6 ms | `PASS 8.2e-09 <= 1e-04 (cpp_ref)` |
| [`reforming`](../reforming/README.md) | steam-reforming equilibrium, 13 temperatures x 2 pressures | **84.7 ms** | 13.1 s | **154.27x** | **64.8 ms** | 11.4 s | **176.22x** | 6.8 ms | `PASS 2.0e-09 <= 5e-05 (sel_published)` |
| [`skyrmion`](../solitons/README.md) | energy of the hedgehog Skyrmion (radial profile BVP) | **0.22 s** | 4.61 s | **21.01x** | **0.20 s** | 2.80 s | **13.96x** | 12.7 ms | `PASS 1.2e-14 <= 1e-05 (sel_published)` |
| [`swarm`](../swarm/README.md) | 8 agents, 24 steps, collision-free (368 unknowns, ~700 constraints) | **0.20 s** | 9.97 s | **49.59x** | **0.18 s** | 1.86 s | **10.54x** | 0.74 s | `PASS 6.6e-12 <= 5e-05 (sel_published)` |
| [`transport`](../transport/README.md) | entropic optimal transport, 2200 x 1800 points | **2.31 s** | 2.82 s | **1.22x** | **1.93 s** | 0.99 s | **0.51x** | 34.8 s | `PASS 4.3e-10 <= 1e-05 (cpp_ref)` |
| [`turing`](../turing/README.md) | Gray-Scott reaction-diffusion, 128x128, 400 explicit steps | **0.35 s** | 2.54 s | **7.17x** | **0.32 s** | 1.53 s | **4.72x** | 52.7 ms | `PASS 2.4e-15 <= 1e-11 (cpp_ref)` |
| [`video`](../video/README.md) | Horn-Schunck optical flow, one frame pair (73,728 unknowns) | **28.5 s** | 3.83 s | **0.13x** | **28.3 s** | 2.96 s | **0.10x** | 0.22 s | `PASS 1.1e-04 <= 2e-03 (cpp_ref)` |
| [`denoise`](../denoise/README.md) | total-variation denoising, 48x48 image | **0.25 s** | 1.92 s | **7.71x** | **0.22 s** | 0.18 s | **0.81x** | 15.8 ms | `PASS 6.6e-08 <= 5e-03 (sel_published)` |
| [`ct`](../ct/README.md) | CT reconstruction, 48x48: ridge then total variation | **0.60 s** | 5.74 s | **9.65x** | **0.49 s** | 4.13 s | **8.47x** | 0.63 s | `PASS 8.0e-15 <= 2e-03 (cpp_ref)` |
| [`paths-lp`](../paths/README.md) | shortest-path field on a 32x32 grid, as a linear program | **3.43 s** | 5.69 s | **1.66x** | **3.39 s** | 4.62 s | **1.36x** | 21.8 ms | `PASS 2.1e-07 <= 2e-03 (cpp_ref)` |
| [`momentum`](../optimizers/README.md) | 500 steps of heavy-ball momentum on the Rosenbrock function | **19.5 ms** | 0.97 s | **49.81x** | **1.1 ms** | 80.2 ms | **72.01x** | 0.90 ms | `PASS 2.7e-15 <= 1e-12 (sel_published)` |

## 2. Different-method comparisons (`caveat`)

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | warm speedup | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [`bell`](../bell/README.md) | three lowest modes of a beaded string | **26.5 ms** | 7.63 s | **287.41x** | **8.5 ms** | 4.48 s | **525.76x** | 4.1 ms | `PASS 6.3e-10 <= 1e-03 (sel_published)` |
| [`overdrive`](../overdrive/README.md) | periodic steady state of a clipping op-amp circuit | **0.50 s** | 10.0 s | **20.20x** | **0.48 s** | 7.93 s | **16.65x** | 68.1 ms | `PASS 1.6e-15 <= 2e-03 (sel_published)` |
| [`schmitt`](../schmitt/README.md) | switching waveform of a comparator and a Schmitt trigger | **3.80 s** | 11.3 s | **2.97x** | **0.63 s** | 9.72 s | **15.40x** | 79.3 ms | `PASS 4.7e-13 <= 5e-02 (sel_published)` |
| [`soapfilm`](../soapfilm/README.md) | minimal surface over a square, 48x48 | **0.16 s** | 4.36 s | **26.98x** | **0.14 s** | 1.29 s | **9.34x** | 44.1 ms | `PASS 7.1e-15 <= 2e-03 (sel_published)` |
| [`paths-bellman`](../paths/README.md) | the same field by value iteration, 96 sweeps | **19.2 ms** | 1.06 s | **55.24x** | **1.3 ms** | 51.9 ms | **40.24x** | 1.3 ms | `PASS 0.0e+00 <= 1e-09 (cpp_ref)` |
| [`rectifier`](../circuit/README.md) | half-wave rectifier transient, 801 time points | **0.14 s** | 3.35 s | **23.36x** | **0.12 s** | 1.71 s | **14.50x** | 0.17 s | `PASS 7.7e-14 <= 5e-03 (sel_published)` |
| [`fano`](../tline/README.md) | broadband matching network: minimax gain over a band | **33.0 ms** | 1.38 s | **41.72x** | **5.6 ms** | 0.28 s | **50.33x** | 0.89 s | `PASS 1.5e-09 <= 2e-04 (sel_published)` |
| [`aufbau`](../aufbau/README.md) | screened-atom 2p and 3p energies (radial eigenproblem) | **39.6 ms** | 6.90 s | **174.13x** | **20.3 ms** | 2.99 s | **146.99x** | 28.0 ms | `PASS 8.6e-13 <= 2e-04 (sel_published)` |
| [`maxwell`](../maxwell/README.md) | a dipole's field in 2+1-D spacetime, until half a light-crossing | **4.92 s** | 77.1 s | **15.65x** | **2.90 s** | 73.7 s | **25.37x** | 70.3 ms | `PASS 2.3e-02 <= 3e-02 (sel_published)` |
| [`tsp`](../tsp/README.md) | travelling salesman, 40 cities: tour length | **0.44 s** | 9.98 s | **22.59x** | **0.42 s** | 8.79 s | **20.87x** | 0.26 s | `DIFF 1.6e-01 <= 2e-02 (cpp_ref)` |
| [`pendulum`](../pendulum/README.md) | a damped pendulum's swing from 2.4 rad over 20 s | **38.1 ms** | 6.16 s | **162.00x** | **19.3 ms** | 3.83 s | **198.81x** | 7.5 ms | `PASS 2.2e-15 <= 1e-03 (sel_published)` |
| [`double-well`](../schrodinger/README.md) | the two lowest levels of a quantum double well | **31.6 ms** | 5.95 s | **188.41x** | **12.4 ms** | 3.07 s | **247.72x** | 2.9 ms | `PASS 9.6e-13 <= 1e-04 (sel_published)` |
| [`trefoil`](../trefoil/README.md) | electrostatic energy of a charged trefoil knot in a box | **2.57 s** | 11.0 s | **4.28x** | **1.62 s** | 5.03 s | **3.10x** | 0.12 s | `PASS 1.1e-08 <= 2e-02 (sel_published)` |

