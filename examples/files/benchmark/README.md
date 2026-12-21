# Benchmark: sel2metal against sel's published timings

[&larr; the gallery](../../README.md) &middot; [sel's own benchmark page](https://github.com/tjamescouch/sel/blob/main/examples/files/benchmark/README.md)

The 30 cases of sel's benchmark, run by sel2metal with `make bench`, beside the times and answers sel publishes for them. This page is generated from [`examples/benchmark.json`](../../benchmark.json); nothing on it is typed by hand.

**Where each side ran**

| | machine | software |
|---|---|---|
| sel2metal | Apple M3 Ultra, 32 cores, 96 GB, macOS 27.3 | commit `361acac`; backends used: `metal-df64 (Apple M3 Ultra) + cpu-accelerate-f64` |
| sel, as published | Apple M3 Ultra, 32 cores, Darwin 27.3.0 (arm64); JAX 0.10.2 on cpu, float64, Python 3.11.9 | commit `7861e3e` of sel, its `examples/files/benchmark/results.json` |

sel2metal's numbers were measured on 2026-12-21T18:08Z. sel's were **not measured in this run**: they are the numbers sel publishes. Both were taken on the same model of machine, at different times.

**Read these numbers with this in mind**

- **The cold clocks do not start at the same place.** sel's starts at its process's first import, so it includes loading Python and JAX and compiling with XLA. sel2metal's starts at the first solve in a fresh process: reading the `.sel` file, parsing, lowering, differentiating, compiling Metal pipelines where it uses them, and solving. It leaves out starting the process and loading the input data. sel leaves out preparing its inputs too.
- **Warm** is the best of three further solves in the same process (one, when the cold solve took over 4 s here or over 10 s in sel).
- **sel checks more.** Each sel solve also runs a curvature verdict and saddle and bound checks before it says *certified*. sel2metal runs a gradient test and looks for a lower point nearby. Part of sel's time buys a stronger statement: see [what a status means](../benchmark/README.md#what-a-status-means).
- **4 of 30 cases used the GPU** for some or all of the solve; sel ran all of them on the CPU. Those rows compare two processors as well as two compilers. They are marked `gpu`.
- **7 cases do not run sel's inputs** (`frontier`, `transport`, `turing`, `video`, `ct`, `paths-lp`, `paths-bellman`). sel2metal makes its own data of the same size, and checks its answer against a C++ reference in `tools/make_gallery.mm`, not against sel. Their times compare the same problem on different numbers. They are marked `own inputs` and kept out of the headline.
- **Agreement is held to sel's own tolerance** for each case, against one thing: sel's published answer, or for `own inputs` cases the C++ reference.
- **Answers that differ: `maxwell`.** Their times are shown and are not counted in any average.
- **Slower than sel when warm: `transport`, `video`, `denoise`.**

**Averages** (geometric mean of sel's time over sel2metal's; above 1 means sel2metal was faster)

| which cases | cases | cold | warm |
|---|---:|---:|---:|
| sel's inputs, answers agree | 22 | **37.5x** | **29.4x** |
| &nbsp;&nbsp;of those, sel calls its own row like for like | 10 | 44.8x | 32.6x |
| &nbsp;&nbsp;of those, sel's reference uses a different method | 12 | 32.3x | 27.0x |
| own inputs, agree with the C++ reference | 7 | 3.8x | 2.7x |
| answers differ | 1 | not averaged | not averaged |

An average over cases this different hides more than it shows: the range is the point. Read the rows.

**Every timed case**

| case | inputs | ran on | sel2metal cold | sel cold | sel / sel2metal | sel2metal warm | sel warm | sel / sel2metal | sel's reference, warm | agreement | solver said |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| [`ring`](../ring/README.md) | sel's | cpu | 21.4 ms | 1.95 s | 91.1x | 0.64 ms | 38.8 ms | 60.8x | 0.06 ms | PASS 2.2e-15 (tol 1e-12) | eigen |
| [`lqr`](../lqr/README.md) | sel's | cpu | 58.8 ms | 1.65 s | 28.0x | 33.4 ms | 0.40 s | 12.1x | 0.41 ms | PASS 8.2e-14 (tol 1e-09) | stationary |
| [`chirp`](../chirp/README.md) | sel's | cpu | 25.7 ms | 1.43 s | 55.6x | 5.1 ms | 0.49 s | 95.9x | 2.2 ms | PASS 5.7e-12 (tol 1e-06) | stationary |
| [`arbitrage`](../arbitrage/README.md) | sel's | cpu | 27.1 ms | 2.72 s | 100.1x | 1.4 ms | 0.30 s | 205.2x | 0.62 ms | PASS 2.0e-13 (tol 2e-07) | stationary |
| [`blowup`](../blowup/README.md) | sel's | cpu | 52.3 ms | 5.65 s | 108.1x | 26.1 ms | 3.50 s | 133.8x | 24.8 ms | PASS 0.0e+00 (tol 1e-08) | stationary |
| [`frontier`](../frontier/README.md) | own inputs | cpu | 41.7 ms | 4.43 s | 106.3x | 19.2 ms | 2.06 s | 107.6x | 24.6 ms | PASS 8.2e-09 (tol 1e-05) | stationary |
| [`reforming`](../reforming/README.md) | sel's | cpu | 88.8 ms | 13.1 s | 147.2x | 66.6 ms | 11.4 s | 171.4x | 6.8 ms | PASS 1.1e-05 (tol 5e-05) | stationary |
| [`skyrmion`](../solitons/README.md) | sel's | cpu | 0.29 s | 4.61 s | 15.7x | 0.27 s | 2.80 s | 10.3x | 12.7 ms | PASS 1.2e-14 (tol 1e-07) | stationary |
| [`swarm`](../swarm/README.md) | sel's | cpu | 0.16 s | 9.97 s | 64.3x | 0.13 s | 1.86 s | 14.4x | 0.74 s | PASS 6.6e-12 (tol 2e-06) | stationary |
| [`transport`](../transport/README.md) | own inputs | gpu | 5.16 s | 2.82 s | 0.5x | 5.05 s | 0.99 s | 0.2x | 34.8 s | PASS 4.3e-10 (tol 1e-07) | stationary, evaluated |
| [`turing`](../turing/README.md) | own inputs | cpu | 0.36 s | 2.54 s | 7.0x | 0.33 s | 1.53 s | 4.6x | 52.7 ms | PASS 2.4e-15 (tol 1e-11) | evaluated |
| [`video`](../video/README.md) | own inputs | cpu | 31.0 s | 3.83 s | 0.1x | 31.0 s | 2.96 s | 0.1x | 0.22 s | PASS 1.1e-04 (tol 1e-03) | converged |
| [`denoise`](../denoise/README.md) | sel's | cpu | 0.40 s | 1.92 s | 4.8x | 0.38 s | 0.18 s | 0.5x | 15.8 ms | PASS 6.6e-08 (tol 5e-03) | stationary |
| [`ct`](../ct/README.md) | own inputs | gpu | 1.83 s | 5.74 s | 3.1x | 1.55 s | 4.13 s | 2.7x | 0.63 s | PASS 8.0e-15 (tol 1e-05) | stationary |
| [`paths-lp`](../paths/README.md) | own inputs | cpu | 3.56 s | 5.69 s | 1.6x | 3.53 s | 4.62 s | 1.3x | 21.8 ms | PASS 2.1e-07 (tol 1e-04) | stationary |
| [`momentum`](../optimizers/README.md) | sel's | cpu | 33.0 ms | 0.97 s | 29.5x | 1.4 ms | 80.2 ms | 57.6x | 0.90 ms | PASS 2.7e-15 (tol 1e-12) | converged |
| [`bell`](../bell/README.md) | sel's | cpu | 41.5 ms | 7.63 s | 183.6x | 11.5 ms | 4.48 s | 388.0x | 4.1 ms | PASS 6.3e-10 (tol 1e-03) | stationary |
| [`overdrive`](../overdrive/README.md) | sel's | cpu | 0.64 s | 10.0 s | 15.7x | 0.60 s | 7.93 s | 13.2x | 68.1 ms | PASS 1.6e-15 (tol 1e-03) | stationary, evaluated |
| [`schmitt`](../schmitt/README.md) | sel's | cpu | 0.98 s | 11.3 s | 11.5x | 0.84 s | 9.72 s | 11.6x | 79.3 ms | PASS 4.7e-13 (tol 5e-02) | stationary, evaluated |
| [`soapfilm`](../soapfilm/README.md) | sel's | cpu | 0.16 s | 4.36 s | 27.0x | 0.14 s | 1.29 s | 9.3x | 44.1 ms | PASS 7.1e-15 (tol 2e-03) | stationary |
| [`paths-bellman`](../paths/README.md) | own inputs | cpu | 24.6 ms | 1.06 s | 43.1x | 1.4 ms | 51.9 ms | 36.1x | 1.3 ms | PASS 0.0e+00 (tol 1e-09) | evaluated |
| [`rectifier`](../circuit/README.md) | sel's | cpu | 0.18 s | 3.35 s | 18.2x | 0.16 s | 1.71 s | 10.4x | 0.17 s | PASS 7.7e-14 (tol 5e-03) | stationary, evaluated |
| [`fano`](../tline/README.md) | sel's | cpu | 28.1 ms | 1.38 s | 49.1x | 6.5 ms | 0.28 s | 43.3x | 0.89 s | PASS 2.0e-09 (tol 1e-05) | stationary |
| [`aufbau`](../aufbau/README.md) | sel's | cpu | 46.2 ms | 6.90 s | 149.4x | 23.0 ms | 2.99 s | 130.0x | 28.0 ms | PASS 8.6e-13 (tol 2e-04) | eigen |
| [`maxwell`](../maxwell/README.md) | sel's | gpu | 2.98 s | 77.1 s | 25.9x | 2.82 s | 73.7 s | 26.2x | 70.3 ms | **DIFF** 2.3e-02 (tol 2e-02) | converged, evaluated |
| [`tsp`](../tsp/README.md) | sel's | cpu | 0.43 s | 9.98 s | 23.0x | 0.41 s | 8.79 s | 21.3x | 0.26 s | PASS 0.0e+00 (tol 1e-02) | annealed |
| [`pendulum`](../pendulum/README.md) | sel's | cpu | 47.6 ms | 6.16 s | 129.5x | 25.1 ms | 3.83 s | 152.8x | 7.5 ms | PASS 2.2e-15 (tol 1e-03) | stationary, evaluated |
| [`double-well`](../schrodinger/README.md) | sel's | cpu | 37.4 ms | 5.95 s | 159.2x | 17.4 ms | 3.07 s | 176.8x | 2.9 ms | PASS 9.6e-13 (tol 1e-04) | stationary |
| [`trefoil`](../trefoil/README.md) | sel's | gpu | 2.24 s | 11.0 s | 4.9x | 2.05 s | 5.03 s | 2.4x | 0.12 s | PASS 1.1e-08 (tol 2e-02) | stationary |
| [`flow`](../flow/README.md) | sel's | cpu | 1.52 s | 7.11 s | 4.7x | 1.44 s | 4.85 s | 3.4x | 5.53 s | PASS 1.7e-14 (tol 1e-03) | evaluated |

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
solve that takes milliseconds. It is not run for stochastic objectives.

**Equality constraints get a curvature check instead.** There a random step
leaves the constraints, so sel2metal computes the Hessian of the Lagrangian on
the constraints' tangent space. Negative curvature means a saddle: the solver
goes back to its start and minimises, and if what it then returns is still a
saddle the status is `refuted`. This is done for problems of up to 512
unknowns with no bounds. Before it, `qbounce` returned states 1, 3 and 5 of
the bouncing neutron as its three lowest, each `stationary`.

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

