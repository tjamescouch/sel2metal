# Benchmark: sel2metal against sel's published timings

[&larr; the gallery](../../README.md) &middot; [sel's own benchmark page](https://github.com/tjamescouch/sel/blob/main/examples/files/benchmark/README.md)

The 29 cases of sel's benchmark, run by sel2metal with `make bench`, beside the times and answers sel publishes for them. This page is generated from [`examples/benchmark.json`](../../benchmark.json); nothing on it is typed by hand.

**Where each side ran**

| | machine | software |
|---|---|---|
| sel2metal | Apple M3 Ultra, 32 cores, 96 GB, macOS 27.3 | commit `ad0de55`; backends used: `metal-df64 (Apple M3 Ultra) + cpu-accelerate-f64` |
| sel, as published | Apple M3 Ultra, 32 cores, Darwin 27.3.0 (arm64); JAX 0.10.2 on cpu, float64, Python 3.11.9 | commit `e7667ba` of sel, its `examples/files/benchmark/results.json` |

sel2metal's numbers were measured on 2026-12-21T14:06Z. sel's were **not measured in this run**: they are the numbers sel publishes. Both were taken on the same model of machine, at different times.

**Read these numbers with this in mind**

- **The cold clocks do not start at the same place.** sel's starts at its process's first import, so it includes loading Python and JAX and compiling with XLA. sel2metal's starts at the first solve in a fresh process: reading the `.sel` file, parsing, lowering, differentiating, compiling Metal pipelines where it uses them, and solving. It leaves out starting the process and loading the input data. sel leaves out preparing its inputs too.
- **Warm** is the best of three further solves in the same process (one, when the cold solve took over 4 s here or over 10 s in sel).
- **sel checks more.** Each sel solve also runs a curvature verdict and saddle and bound checks before it says *certified*. sel2metal runs a gradient test and looks for a lower point nearby. Part of sel's time buys a stronger statement: see [what a status means](../benchmark/README.md#what-a-status-means).
- **4 of 29 cases used the GPU** for some or all of the solve; sel ran all of them on the CPU. Those rows compare two processors as well as two compilers. They are marked `gpu`.
- **7 cases do not run sel's inputs** (`frontier`, `transport`, `turing`, `video`, `ct`, `paths-lp`, `paths-bellman`). sel2metal makes its own data of the same size, and checks its answer against a C++ reference in `tools/make_gallery.mm`, not against sel. Their times compare the same problem on different numbers. They are marked `own inputs` and kept out of the headline.
- **Agreement is held to sel's own tolerance** for each case, against one thing: sel's published answer, or for `own inputs` cases the C++ reference.
- **Answers that differ: `maxwell`.** Their times are shown and are not counted in any average.
- **Slower than sel when warm: `transport`, `video`, `denoise`.**

**Averages** (geometric mean of sel's time over sel2metal's; above 1 means sel2metal was faster)

| which cases | cases | cold | warm |
|---|---:|---:|---:|
| sel's inputs, answers agree | 21 | **44.1x** | **34.7x** |
| &nbsp;&nbsp;of those, sel calls its own row like for like | 10 | 49.7x | 33.6x |
| &nbsp;&nbsp;of those, sel's reference uses a different method | 11 | 39.7x | 35.8x |
| own inputs, agree with the C++ reference | 7 | 3.8x | 2.8x |
| answers differ | 1 | not averaged | not averaged |

An average over cases this different hides more than it shows: the range is the point. Read the rows.

**Every timed case**

| case | inputs | ran on | sel2metal cold | sel cold | sel / sel2metal | sel2metal warm | sel warm | sel / sel2metal | sel's reference, warm | agreement | solver said |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| [`ring`](../ring/README.md) | sel's | cpu | 19.8 ms | 1.95 s | 98.4x | 0.62 ms | 38.8 ms | 62.5x | 0.06 ms | PASS 2.2e-15 (tol 1e-12) | eigen |
| [`lqr`](../lqr/README.md) | sel's | cpu | 55.7 ms | 1.65 s | 29.6x | 33.9 ms | 0.40 s | 11.9x | 0.41 ms | PASS 8.2e-14 (tol 1e-09) | stationary |
| [`chirp`](../chirp/README.md) | sel's | cpu | 26.0 ms | 1.43 s | 55.0x | 5.0 ms | 0.49 s | 97.1x | 2.2 ms | PASS 5.7e-12 (tol 1e-06) | stationary |
| [`arbitrage`](../arbitrage/README.md) | sel's | cpu | 18.4 ms | 2.72 s | 147.7x | 1.4 ms | 0.30 s | 215.5x | 0.62 ms | PASS 2.0e-13 (tol 2e-07) | stationary |
| [`blowup`](../blowup/README.md) | sel's | cpu | 39.5 ms | 5.65 s | 143.0x | 21.5 ms | 3.50 s | 162.5x | 24.8 ms | PASS 0.0e+00 (tol 1e-08) | stationary |
| [`frontier`](../frontier/README.md) | own inputs | cpu | 37.4 ms | 4.43 s | 118.5x | 18.2 ms | 2.06 s | 113.6x | 24.6 ms | PASS 8.2e-09 (tol 1e-05) | stationary |
| [`reforming`](../reforming/README.md) | sel's | cpu | 84.1 ms | 13.1 s | 155.3x | 64.2 ms | 11.4 s | 177.8x | 6.8 ms | PASS 1.1e-05 (tol 5e-05) | stationary |
| [`skyrmion`](../solitons/README.md) | sel's | cpu | 0.25 s | 4.61 s | 18.3x | 0.23 s | 2.80 s | 12.0x | 12.7 ms | PASS 1.2e-14 (tol 1e-07) | stationary |
| [`swarm`](../swarm/README.md) | sel's | cpu | 0.21 s | 9.97 s | 47.5x | 0.19 s | 1.86 s | 10.0x | 0.74 s | PASS 6.6e-12 (tol 2e-06) | stationary |
| [`transport`](../transport/README.md) | own inputs | gpu | 5.14 s | 2.82 s | 0.5x | 5.11 s | 0.99 s | 0.2x | 34.8 s | PASS 4.3e-10 (tol 1e-07) | stationary, evaluated |
| [`turing`](../turing/README.md) | own inputs | cpu | 0.36 s | 2.54 s | 7.0x | 0.33 s | 1.53 s | 4.6x | 52.7 ms | PASS 2.4e-15 (tol 1e-11) | evaluated |
| [`video`](../video/README.md) | own inputs | cpu | 30.9 s | 3.83 s | 0.1x | 30.9 s | 2.96 s | 0.1x | 0.22 s | PASS 1.1e-04 (tol 1e-03) | converged |
| [`denoise`](../denoise/README.md) | sel's | cpu | 0.40 s | 1.92 s | 4.8x | 0.37 s | 0.18 s | 0.5x | 15.8 ms | PASS 6.6e-08 (tol 5e-03) | stationary |
| [`ct`](../ct/README.md) | own inputs | gpu | 1.83 s | 5.74 s | 3.1x | 1.67 s | 4.13 s | 2.5x | 0.63 s | PASS 8.0e-15 (tol 1e-05) | stationary |
| [`paths-lp`](../paths/README.md) | own inputs | cpu | 3.55 s | 5.69 s | 1.6x | 3.53 s | 4.62 s | 1.3x | 21.8 ms | PASS 2.1e-07 (tol 1e-04) | stationary |
| [`momentum`](../optimizers/README.md) | sel's | cpu | 23.3 ms | 0.97 s | 41.8x | 1.2 ms | 80.2 ms | 69.0x | 0.90 ms | PASS 2.7e-15 (tol 1e-12) | converged |
| [`bell`](../bell/README.md) | sel's | cpu | 28.0 ms | 7.63 s | 272.6x | 8.4 ms | 4.48 s | 529.7x | 4.1 ms | PASS 6.3e-10 (tol 1e-03) | stationary |
| [`overdrive`](../overdrive/README.md) | sel's | cpu | 0.50 s | 10.0 s | 20.0x | 0.49 s | 7.93 s | 16.1x | 68.1 ms | PASS 1.6e-15 (tol 1e-03) | stationary, evaluated |
| [`schmitt`](../schmitt/README.md) | sel's | cpu | 0.86 s | 11.3 s | 13.1x | 0.75 s | 9.72 s | 13.0x | 79.3 ms | PASS 4.7e-13 (tol 5e-02) | stationary, evaluated |
| [`soapfilm`](../soapfilm/README.md) | sel's | cpu | 0.21 s | 4.36 s | 20.9x | 0.19 s | 1.29 s | 6.9x | 44.1 ms | PASS 7.1e-15 (tol 2e-03) | stationary |
| [`paths-bellman`](../paths/README.md) | own inputs | cpu | 26.8 ms | 1.06 s | 39.6x | 1.3 ms | 51.9 ms | 38.8x | 1.3 ms | PASS 0.0e+00 (tol 1e-09) | evaluated |
| [`rectifier`](../circuit/README.md) | sel's | cpu | 0.17 s | 3.35 s | 19.9x | 0.14 s | 1.71 s | 12.1x | 0.17 s | PASS 7.7e-14 (tol 5e-03) | stationary, evaluated |
| [`fano`](../tline/README.md) | sel's | cpu | 27.7 ms | 1.38 s | 49.6x | 6.3 ms | 0.28 s | 44.9x | 0.89 s | PASS 2.0e-09 (tol 1e-05) | stationary |
| [`aufbau`](../aufbau/README.md) | sel's | cpu | 57.5 ms | 6.90 s | 120.1x | 20.9 ms | 2.99 s | 142.7x | 28.0 ms | PASS 8.6e-13 (tol 2e-04) | eigen |
| [`maxwell`](../maxwell/README.md) | sel's | gpu | 3.04 s | 77.1 s | 25.4x | 2.86 s | 73.7 s | 25.7x | 70.3 ms | **DIFF** 2.3e-02 (tol 2e-02) | converged, evaluated |
| [`tsp`](../tsp/README.md) | sel's | cpu | 0.50 s | 9.98 s | 20.0x | 0.47 s | 8.79 s | 18.8x | 0.26 s | PASS 0.0e+00 (tol 1e-02) | annealed |
| [`pendulum`](../pendulum/README.md) | sel's | cpu | 45.1 ms | 6.16 s | 136.6x | 19.6 ms | 3.83 s | 195.3x | 7.5 ms | PASS 2.2e-15 (tol 1e-03) | stationary, evaluated |
| [`double-well`](../schrodinger/README.md) | sel's | cpu | 36.0 ms | 5.95 s | 165.4x | 12.6 ms | 3.07 s | 243.8x | 2.9 ms | PASS 9.6e-13 (tol 1e-04) | stationary |
| [`trefoil`](../trefoil/README.md) | sel's | gpu | 2.31 s | 11.0 s | 4.8x | 2.16 s | 5.03 s | 2.3x | 0.12 s | PASS 1.1e-08 (tol 2e-02) | stationary |

## What a status means

Every solve reports one of these about itself. They are sel2metal's words, not sel's.

| status | what it claims |
|---|---|
| `stationary` | The gradient test passed, the constraints hold to 1e-6, and a search around the answer found no lower feasible point. |
| `refuted` | The gradient test passed, and a lower feasible point **was** found next to the answer. Not a minimum. |
| `converged` | The solver stopped, and the gradient test did **not** pass (or the constraints do not hold). Not a claim about the answer. |
| `saddle` | The solver found a saddle point where it was asked for one. |
| `eigen` | A dense eigensolve. Exact to rounding; nothing iterative to converge. |
| `evaluated` | Nothing was solved: the program only computes values. |
| `annealed` | A sequence of warm-started solves (the travelling salesman); the last one is the answer. |

**What the search is.** After the gradient test passes, sel2metal evaluates the
objective at feasible points around the answer (along the axes and in random
directions, at four distances) and withdraws `stationary` if one is clearly
lower and the objective falls all the way to it. It also asks that the gradient
be small beside the objective's own variation over that neighbourhood, not only
below a fixed number. This is sel's last check (`solvers/probe.py`), with sel's
constants. It costs a few hundred evaluations, which is most of the time of a
solve that takes milliseconds. It is not run where there are equality
constraints, or for stochastic objectives.

**`stationary` is still weaker than sel's *certified*.** sel also computes a
curvature verdict. The search here refutes; it does not prove. `make fuzz`
measures what is left, on random small problems with a known structure
(2,000 problems, seeds 1000..1399, five families, measured 2026-12-21):

| | before the search | with it |
|---|---:|---:|
| reported `stationary` | 996 | 903 |
| of those, a clearly lower feasible point next to the answer | 85 | 2 |

The 2 left are objectives in very small units (variables of size 1e-4, or an
objective of size 1e-8) where the answer sits in a basin narrower than the
search's steps. In the same run 892 answers broke a constraint by more than
1e-6 and were reported `converged`: most of the constrained problems.

