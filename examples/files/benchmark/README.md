# Benchmark: sel2metal against sel's published timings

[&larr; the gallery](../../README.md) &middot; [sel's own benchmark page](https://github.com/tjamescouch/sel/blob/main/examples/files/benchmark/README.md)

The 33 cases of sel's benchmark, run by sel2metal with `make bench`, beside the times and answers sel publishes for them. This page is generated from [`examples/benchmark.json`](../../benchmark.json); nothing on it is typed by hand.

**Speedup over sel** (sel's time over sel2metal's)

| | speedup | how it is measured |
|---|---|---|
| **Small problems, solved again** | **17x** | geometric mean of the warm times of the 26 benchmark cases that run sel's inputs and agree with its answers; sel2metal is the faster on 24 |
| **Small problems, first solve** | **23x** | the same cases, cold; the two clocks do not start at the same place (below) |
| **Heavy work** | **4.1x** | one training step of sel's stories transformer (1.4M weights), float32: 37 ms here on the GPU against 152 ms for sel on the CPU. Two processors as well as two compilers; sel's default float64 takes 274 ms |

sel checks more than sel2metal does and most cases ran on different processors: what these numbers do and do not compare is set out below.

**Where each side ran**

| | machine | software |
|---|---|---|
| sel2metal | Apple M3 Ultra, 32 cores, 96 GB, macOS 27.3 | commit `ffc0d6a`; backends used: `metal-df64 (Apple M3 Ultra) + cpu-accelerate-f64` |
| sel, as published | Apple M3 Ultra, 32 cores, Darwin 27.3.0 (arm64); JAX 0.10.2 on cpu, float64, Python 3.11.9 | commit `38c6fe4` of sel, its `examples/files/benchmark/results.json` |

sel2metal's numbers were measured on 2026-12-24T04:11Z. sel's were **not measured in this run**: they are the numbers sel publishes. Both were taken on the same model of machine, at different times.

**Read these numbers with this in mind**

- **The cold clocks do not start at the same place.** sel's starts at its process's first import, so it includes loading Python and JAX and compiling with XLA. sel2metal's starts at the first solve in a fresh process: reading the `.sel` file, parsing, lowering, differentiating, compiling Metal pipelines where it uses them, and solving. It leaves out starting the process and loading the input data. sel leaves out preparing its inputs too.
- **Warm** is the best of three further solves in the same process (one, when the cold solve took over 4 s here or over 10 s in sel).
- **sel checks more.** Each sel solve also runs a curvature verdict and saddle and bound checks before it says *certified*. sel2metal runs a gradient test and looks for a lower point nearby. Part of sel's time buys a stronger statement: see [what a status means](../benchmark/README.md#what-a-status-means).
- **5 of 33 cases used the GPU** for some or all of the solve; sel ran all of them on the CPU. Those rows compare two processors as well as two compilers. They are marked `gpu`.
- **7 cases do not run sel's inputs** (`frontier`, `transport`, `turing`, `video`, `ct`, `paths-lp`, `paths-bellman`). sel2metal makes its own data of the same size, and checks its answer against a C++ reference in `tools/make_gallery.mm`, not against sel. Their times compare the same problem on different numbers. They are marked `own inputs` and kept out of the headline.
- **Agreement is held to sel's own tolerance** for each case, against one thing: sel's published answer, or for `own inputs` cases the C++ reference.
- **Answers that differ: none.** 
- **Slower than sel when warm: `transport`, `ct`, `magnet`, `trefoil`.**

**Averages** (geometric mean of sel's time over sel2metal's; above 1 means sel2metal was faster)

| which cases | cases | cold | warm |
|---|---:|---:|---:|
| sel's inputs, answers agree | 26 | **22.8x** | **17.3x** |
| &nbsp;&nbsp;of those, sel calls its own row like for like | 13 | 26.3x | 16.0x |
| &nbsp;&nbsp;of those, sel's reference uses a different method | 13 | 19.8x | 18.6x |
| own inputs, agree with the C++ reference | 7 | 4.4x | 3.2x |
| answers differ | 0 | not averaged | not averaged |

An average over cases this different hides more than it shows: the range is the point. Read the rows.

**Every timed case**

| case | inputs | ran on | sel2metal cold | sel cold | sel / sel2metal | sel2metal warm | sel warm | sel / sel2metal | sel's reference, warm | agreement | solver said |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| [`ring`](../ring/README.md) | sel's | cpu | 28.4 ms | 1.82 s | 64.1x | 0.70 ms | 39.2 ms | 55.6x | 0.06 ms | PASS 2.2e-15 (tol 1e-12) | eigen |
| [`lqr`](../lqr/README.md) | sel's | cpu | 77.3 ms | 1.52 s | 19.7x | 44.6 ms | 0.42 s | 9.4x | 0.41 ms | PASS 8.2e-14 (tol 1e-09) | stationary |
| [`chirp`](../chirp/README.md) | sel's | cpu | 29.2 ms | 1.44 s | 49.4x | 5.3 ms | 0.52 s | 97.9x | 2.2 ms | PASS 5.7e-12 (tol 1e-06) | stationary |
| [`arbitrage`](../arbitrage/README.md) | sel's | cpu | 24.9 ms | 2.78 s | 111.6x | 1.7 ms | 0.31 s | 186.4x | 0.61 ms | PASS 2.0e-13 (tol 2e-07) | stationary |
| [`blowup`](../blowup/README.md) | sel's | cpu | 51.2 ms | 5.59 s | 109.1x | 27.1 ms | 3.46 s | 127.6x | 25.5 ms | PASS 0.0e+00 (tol 1e-08) | stationary |
| [`frontier`](../frontier/README.md) | own inputs | cpu | 50.8 ms | 4.43 s | 87.2x | 23.7 ms | 2.09 s | 88.1x | 25.0 ms | PASS 8.2e-09 (tol 1e-05) | stationary |
| [`reforming`](../reforming/README.md) | sel's | cpu | 0.12 s | 13.0 s | 111.2x | 81.0 ms | 11.4 s | 141.2x | 6.8 ms | PASS 1.1e-05 (tol 5e-05) | stationary |
| [`skyrmion`](../solitons/README.md) | sel's | cpu | 0.29 s | 4.62 s | 15.9x | 0.26 s | 2.80 s | 10.8x | 12.7 ms | PASS 1.2e-14 (tol 1e-07) | stationary |
| [`swarm`](../swarm/README.md) | sel's | cpu | 0.14 s | 10.0 s | 73.1x | 0.11 s | 1.94 s | 17.2x | 0.72 s | PASS 3.6e-12 (tol 2e-06) | stationary |
| [`transport`](../transport/README.md) | own inputs | gpu | 9.39 s | 2.78 s | 0.3x | 9.00 s | 1.00 s | 0.1x | 34.9 s | PASS 5.0e-11 (tol 1e-07) | stationary, evaluated |
| [`turing`](../turing/README.md) | own inputs | cpu | 0.30 s | 2.58 s | 8.7x | 0.26 s | 1.54 s | 5.9x | 51.4 ms | PASS 2.1e-15 (tol 1e-11) | evaluated |
| [`video`](../video/README.md) | own inputs | cpu | 1.19 s | 3.98 s | 3.3x | 1.14 s | 3.23 s | 2.8x | 0.23 s | PASS 1.4e-08 (tol 1e-03) | stationary |
| [`denoise`](../denoise/README.md) | sel's | cpu | 0.12 s | 1.94 s | 15.8x | 0.10 s | 0.19 s | 1.9x | 16.1 ms | PASS 2.3e-08 (tol 5e-03) | stationary |
| [`ct`](../ct/README.md) | own inputs | gpu | 5.58 s | 5.77 s | 1.0x | 5.12 s | 4.21 s | 0.8x | 0.64 s | PASS 6.6e-15 (tol 1e-05) | stationary |
| [`paths-lp`](../paths/README.md) | own inputs | cpu | 3.68 s | 5.76 s | 1.6x | 3.66 s | 4.69 s | 1.3x | 21.7 ms | PASS 2.1e-07 (tol 1e-04) | stationary |
| [`momentum`](../optimizers/README.md) | sel's | cpu | 27.7 ms | 0.75 s | 27.0x | 1.5 ms | 70.5 ms | 46.3x | 0.89 ms | PASS 2.9e-15 (tol 1e-12) | not converged |
| [`nurbs`](../nurbs/README.md) | sel's | cpu | 0.49 s | 5.95 s | 12.2x | 0.46 s | 3.63 s | 7.8x | 0.27 s | PASS 3.6e-11 (tol 1e-04) | stationary |
| [`magnet`](../magnet/README.md) | sel's | cpu | 13.9 s | 3.87 s | 0.3x | 15.9 s | 2.76 s | 0.2x | 1.07 s | PASS 3.2e-13 (tol 1e-06) | evaluated |
| [`thinfilm`](../thinfilm/README.md) | sel's | gpu | 0.13 s | 2.58 s | 20.0x | 78.7 ms | 92.2 ms | 1.2x | 69.4 ms | PASS 4.0e-13 (tol 1e-09) | evaluated |
| [`bell`](../bell/README.md) | sel's | cpu | 55.2 ms | 7.87 s | 142.4x | 17.1 ms | 4.66 s | 272.4x | 4.1 ms | PASS 6.3e-10 (tol 1e-03) | stationary |
| [`overdrive`](../overdrive/README.md) | sel's | cpu | 0.79 s | 10.6 s | 13.4x | 0.76 s | 8.77 s | 11.5x | 67.4 ms | PASS 1.0e-15 (tol 1e-03) | stationary, evaluated |
| [`schmitt`](../schmitt/README.md) | sel's | cpu | 1.32 s | 12.4 s | 9.5x | 0.69 s | 10.6 s | 15.4x | 81.7 ms | PASS 4.6e-13 (tol 5e-02) | stationary, evaluated |
| [`soapfilm`](../soapfilm/README.md) | sel's | cpu | 0.16 s | 4.54 s | 27.7x | 0.13 s | 1.38 s | 11.0x | 44.1 ms | PASS 7.1e-15 (tol 2e-03) | stationary |
| [`paths-bellman`](../paths/README.md) | own inputs | cpu | 42.2 ms | 1.06 s | 25.2x | 2.4 ms | 52.6 ms | 22.0x | 1.3 ms | PASS 0.0e+00 (tol 1e-09) | evaluated |
| [`rectifier`](../circuit/README.md) | sel's | cpu | 0.23 s | 3.54 s | 15.3x | 0.19 s | 1.85 s | 9.6x | 0.17 s | PASS 7.7e-14 (tol 5e-03) | stationary, evaluated |
| [`fano`](../tline/README.md) | sel's | cpu | 40.0 ms | 1.41 s | 35.1x | 7.8 ms | 0.30 s | 38.8x | 0.89 s | PASS 2.6e-09 (tol 1e-05) | stationary |
| [`aufbau`](../aufbau/README.md) | sel's | cpu | 56.8 ms | 6.86 s | 120.7x | 27.8 ms | 3.07 s | 110.4x | 28.0 ms | PASS 8.6e-13 (tol 2e-04) | eigen |
| [`maxwell`](../maxwell/README.md) | sel's | gpu | 48.2 s | 77.2 s | 1.6x | 45.9 s | 74.3 s | 1.6x | 70.6 ms | PASS 1.6e-13 (tol 2e-02) | stationary, evaluated |
| [`tsp`](../tsp/README.md) | sel's | cpu | 0.25 s | 11.1 s | 45.1x | 0.22 s | 9.79 s | 45.2x | 0.26 s | PASS 0.0e+00 (tol 1e-02) | annealed |
| [`pendulum`](../pendulum/README.md) | sel's | cpu | 74.5 ms | 6.28 s | 84.2x | 37.3 ms | 3.96 s | 106.3x | 7.6 ms | PASS 4.9e-15 (tol 1e-03) | stationary, evaluated |
| [`double-well`](../schrodinger/README.md) | sel's | cpu | 57.7 ms | 6.15 s | 106.5x | 23.6 ms | 3.24 s | 137.3x | 2.9 ms | PASS 9.6e-13 (tol 1e-04) | stationary |
| [`trefoil`](../trefoil/README.md) | sel's | gpu | 12.9 s | 13.6 s | 1.1x | 12.4 s | 7.63 s | 0.6x | 0.12 s | PASS 1.7e-15 (tol 2e-02) | stationary |
| [`flow`](../flow/README.md) | sel's | cpu | 2.07 s | 6.60 s | 3.2x | 2.01 s | 4.60 s | 2.3x | 4.96 s | PASS 1.7e-14 (tol 1e-03) | evaluated |

## What a status means

Every solve reports one of these about itself. They are sel2metal's words, not sel's.

| status | what it claims |
|---|---|
| `stationary` | The gradient test passed, the constraints hold to 1e-6, and a search around the answer found no lower feasible point. |
| `refuted` | The gradient test passed, and a lower feasible point **was** found next to the answer. Not a minimum. |
| `not converged` | The solver stopped, and the gradient test did **not** pass. Not a claim about the answer. |
| `not finite` | The objective, its gradient or a constraint is `nan` or infinite where the solver stopped. Nothing is claimed. |
| `infeasible` | The bounds leave an unknown no value at all (`x >= 1` with `x <= -1`), or the constraints still fail by more than 1e-6 where the solver stopped. Nothing is claimed. |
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
1e-6 and were not called `stationary` (reported `infeasible`): most of the constrained problems.

