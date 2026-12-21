# Benchmark: sel2metal against sel's published timings

[&larr; the gallery](../../README.md) &middot; [sel's own benchmark page](https://github.com/tjamescouch/sel/blob/main/examples/files/benchmark/README.md)

The 29 cases of sel's benchmark, run by sel2metal with `make bench`, beside the times and answers sel publishes for them. This page is generated from [`examples/benchmark.json`](../../benchmark.json); nothing on it is typed by hand.

**Where each side ran**

| | machine | software |
|---|---|---|
| sel2metal | Apple M3 Ultra, 32 cores, 96 GB, macOS 27.3 | commit `817e9d0`; backends used: `metal-df64 (Apple M3 Ultra) + cpu-accelerate-f64` |
| sel, as published | Apple M3 Ultra, 32 cores, Darwin 27.3.0 (arm64); JAX 0.10.2 on cpu, float64, Python 3.11.9 | commit `e7667ba` of sel, its `examples/files/benchmark/results.json` |

sel2metal's numbers were measured on 2026-12-21T13:35Z. sel's were **not measured in this run**: they are the numbers sel publishes. Both were taken on the same model of machine, at different times.

**Read these numbers with this in mind**

- **The cold clocks do not start at the same place.** sel's starts at its process's first import, so it includes loading Python and JAX and compiling with XLA. sel2metal's starts at the first solve in a fresh process: reading the `.sel` file, parsing, lowering, differentiating, compiling Metal pipelines where it uses them, and solving. It leaves out starting the process and loading the input data. sel leaves out preparing its inputs too.
- **Warm** is the best of three further solves in the same process (one, when the cold solve took over 4 s here or over 10 s in sel).
- **sel checks more.** Each sel solve also runs a curvature verdict and saddle and bound checks before it says *certified*. sel2metal runs a gradient test. Part of sel's time buys a stronger statement: see [what a status means](../benchmark/README.md#what-a-status-means).
- **4 of 29 cases used the GPU** for some or all of the solve; sel ran all of them on the CPU. Those rows compare two processors as well as two compilers. They are marked `gpu`.
- **7 cases do not run sel's inputs** (`frontier`, `transport`, `turing`, `video`, `ct`, `paths-lp`, `paths-bellman`). sel2metal makes its own data of the same size, and checks its answer against a C++ reference in `tools/make_gallery.mm`, not against sel. Their times compare the same problem on different numbers. They are marked `own inputs` and kept out of the headline.
- **Agreement is held to sel's own tolerance** for each case, against one thing: sel's published answer, or for `own inputs` cases the C++ reference.
- **Answers that differ: `maxwell`.** Their times are shown and are not counted in any average.
- **Slower than sel when warm: `transport`, `video`, `denoise`.**

**Averages** (geometric mean of sel's time over sel2metal's; above 1 means sel2metal was faster)

| which cases | cases | cold | warm |
|---|---:|---:|---:|
| sel's inputs, answers agree | 21 | **47.2x** | **43.1x** |
| &nbsp;&nbsp;of those, sel calls its own row like for like | 10 | 51.6x | 46.8x |
| &nbsp;&nbsp;of those, sel's reference uses a different method | 11 | 43.5x | 39.9x |
| own inputs, agree with the C++ reference | 7 | 5.0x | 3.8x |
| answers differ | 1 | not averaged | not averaged |

An average over cases this different hides more than it shows: the range is the point. Read the rows.

**Every timed case**

| case | inputs | ran on | sel2metal cold | sel cold | sel / sel2metal | sel2metal warm | sel warm | sel / sel2metal | sel's reference, warm | agreement | solver said |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| [`ring`](../ring/README.md) | sel's | cpu | 29.4 ms | 1.95 s | 66.4x | 0.63 ms | 38.8 ms | 61.3x | 0.06 ms | PASS 2.2e-15 (tol 1e-12) | eigen |
| [`lqr`](../lqr/README.md) | sel's | cpu | 31.5 ms | 1.65 s | 52.2x | 9.5 ms | 0.40 s | 42.4x | 0.41 ms | PASS 8.2e-14 (tol 1e-09) | stationary |
| [`chirp`](../chirp/README.md) | sel's | cpu | 24.1 ms | 1.43 s | 59.4x | 2.0 ms | 0.49 s | 239.8x | 2.2 ms | PASS 5.7e-12 (tol 1e-06) | stationary |
| [`arbitrage`](../arbitrage/README.md) | sel's | cpu | 25.9 ms | 2.72 s | 105.0x | 1.2 ms | 0.30 s | 254.3x | 0.62 ms | PASS 2.0e-13 (tol 2e-07) | stationary |
| [`blowup`](../blowup/README.md) | sel's | cpu | 35.5 ms | 5.65 s | 159.1x | 15.5 ms | 3.50 s | 226.3x | 24.8 ms | PASS 0.0e+00 (tol 1e-08) | stationary |
| [`frontier`](../frontier/README.md) | own inputs | cpu | 42.2 ms | 4.43 s | 104.9x | 18.7 ms | 2.06 s | 110.5x | 24.6 ms | PASS 8.2e-09 (tol 1e-05) | stationary |
| [`reforming`](../reforming/README.md) | sel's | cpu | 90.6 ms | 13.1 s | 144.1x | 66.4 ms | 11.4 s | 171.9x | 6.8 ms | PASS 1.1e-05 (tol 5e-05) | stationary |
| [`skyrmion`](../solitons/README.md) | sel's | cpu | 0.22 s | 4.61 s | 20.6x | 0.20 s | 2.80 s | 13.9x | 12.7 ms | PASS 1.2e-14 (tol 1e-07) | stationary |
| [`swarm`](../swarm/README.md) | sel's | cpu | 0.21 s | 9.97 s | 48.3x | 0.18 s | 1.86 s | 10.1x | 0.74 s | PASS 6.6e-12 (tol 2e-06) | stationary |
| [`transport`](../transport/README.md) | own inputs | gpu | 2.08 s | 2.82 s | 1.4x | 1.95 s | 0.99 s | 0.5x | 34.8 s | PASS 4.3e-10 (tol 1e-07) | stationary, evaluated |
| [`turing`](../turing/README.md) | own inputs | cpu | 0.36 s | 2.54 s | 7.1x | 0.33 s | 1.53 s | 4.7x | 52.7 ms | PASS 2.4e-15 (tol 1e-11) | evaluated |
| [`video`](../video/README.md) | own inputs | cpu | 30.1 s | 3.83 s | 0.1x | 29.3 s | 2.96 s | 0.1x | 0.22 s | PASS 1.1e-04 (tol 1e-03) | stationary |
| [`denoise`](../denoise/README.md) | sel's | cpu | 0.24 s | 1.92 s | 7.9x | 0.22 s | 0.18 s | 0.8x | 15.8 ms | PASS 6.6e-08 (tol 5e-03) | stationary |
| [`ct`](../ct/README.md) | own inputs | gpu | 0.59 s | 5.74 s | 9.7x | 0.50 s | 4.13 s | 8.3x | 0.63 s | PASS 8.0e-15 (tol 1e-05) | stationary |
| [`paths-lp`](../paths/README.md) | own inputs | cpu | 3.55 s | 5.69 s | 1.6x | 3.48 s | 4.62 s | 1.3x | 21.8 ms | PASS 2.1e-07 (tol 1e-04) | stationary |
| [`momentum`](../optimizers/README.md) | sel's | cpu | 27.9 ms | 0.97 s | 34.8x | 1.1 ms | 80.2 ms | 72.1x | 0.90 ms | PASS 2.7e-15 (tol 1e-12) | converged |
| [`bell`](../bell/README.md) | sel's | cpu | 27.8 ms | 7.63 s | 274.5x | 8.5 ms | 4.48 s | 524.0x | 4.1 ms | PASS 6.3e-10 (tol 1e-03) | stationary |
| [`overdrive`](../overdrive/README.md) | sel's | cpu | 0.51 s | 10.0 s | 19.8x | 0.48 s | 7.93 s | 16.5x | 68.1 ms | PASS 1.6e-15 (tol 1e-03) | stationary, evaluated |
| [`schmitt`](../schmitt/README.md) | sel's | cpu | 0.78 s | 11.3 s | 14.5x | 0.64 s | 9.72 s | 15.2x | 79.3 ms | PASS 4.7e-13 (tol 5e-02) | stationary, evaluated |
| [`soapfilm`](../soapfilm/README.md) | sel's | cpu | 0.16 s | 4.36 s | 27.0x | 0.14 s | 1.29 s | 9.3x | 44.1 ms | PASS 7.1e-15 (tol 2e-03) | stationary |
| [`paths-bellman`](../paths/README.md) | own inputs | cpu | 25.6 ms | 1.06 s | 41.4x | 1.3 ms | 51.9 ms | 39.5x | 1.3 ms | PASS 0.0e+00 (tol 1e-09) | evaluated |
| [`rectifier`](../circuit/README.md) | sel's | cpu | 0.14 s | 3.35 s | 23.6x | 0.12 s | 1.71 s | 14.5x | 0.17 s | PASS 7.7e-14 (tol 5e-03) | stationary, evaluated |
| [`fano`](../tline/README.md) | sel's | cpu | 30.8 ms | 1.38 s | 44.8x | 5.6 ms | 0.28 s | 50.2x | 0.89 s | PASS 2.0e-09 (tol 1e-05) | stationary |
| [`aufbau`](../aufbau/README.md) | sel's | cpu | 46.5 ms | 6.90 s | 148.5x | 21.1 ms | 2.99 s | 141.9x | 28.0 ms | PASS 8.6e-13 (tol 2e-04) | eigen |
| [`maxwell`](../maxwell/README.md) | sel's | gpu | 3.24 s | 77.1 s | 23.8x | 3.00 s | 73.7 s | 24.6x | 70.3 ms | **DIFF** 2.3e-02 (tol 2e-02) | converged, evaluated |
| [`tsp`](../tsp/README.md) | sel's | cpu | 0.41 s | 9.98 s | 24.1x | 0.39 s | 8.79 s | 22.7x | 0.26 s | PASS 0.0e+00 (tol 1e-02) | annealed |
| [`pendulum`](../pendulum/README.md) | sel's | cpu | 39.1 ms | 6.16 s | 157.5x | 19.4 ms | 3.83 s | 197.9x | 7.5 ms | PASS 2.2e-15 (tol 1e-03) | stationary, evaluated |
| [`double-well`](../schrodinger/README.md) | sel's | cpu | 44.3 ms | 5.95 s | 134.3x | 13.1 ms | 3.07 s | 234.5x | 2.9 ms | PASS 9.6e-13 (tol 1e-04) | stationary |
| [`trefoil`](../trefoil/README.md) | sel's | gpu | 1.76 s | 11.0 s | 6.2x | 1.62 s | 5.03 s | 3.1x | 0.12 s | PASS 1.1e-08 (tol 2e-02) | stationary |

## What a status means

Every solve reports one of these about itself. They are sel2metal's words, not sel's.

| status | what it claims |
|---|---|
| `stationary` | The gradient test passed (and, where there are constraints, they hold to 1e-6). A first-order claim. |
| `converged` | The solver stopped, and that test did **not** pass. Not a claim about the answer. |
| `saddle` | The solver found a saddle point where it was asked for one. |
| `eigen` | A dense eigensolve. Exact to rounding; nothing iterative to converge. |
| `evaluated` | Nothing was solved: the program only computes values. |
| `annealed` | A sequence of warm-started solves (the travelling salesman); the last one is the answer. |

**`stationary` is weaker than sel's *certified*.** sel also checks curvature, so it
does not certify a saddle or an inflection as a minimum. sel2metal does not check
curvature. `make fuzz` measures the gap, on random small problems with a known
structure: of 996 answers reported `stationary`, 85 had a clearly lower feasible
point next to them (measured 2026-12-21, seeds 1000..1399, five families).

- 58 of the 85: the gradient test is absolute, so an objective scaled by 1e-7 or
  less passes it at the start point.
- 27 of the 85: an inflection. The gradient is zero and the function keeps going
  down.

In the same run, 892 of 2,000 answers broke a constraint by more than 1e-6 and were
reported `converged`. No example on these pages is one of the fuzzer's problems,
and where a case is timed against sel its answer is also compared with sel's. But
a `stationary` here is the solver's own first-order test, and should be read as that.

