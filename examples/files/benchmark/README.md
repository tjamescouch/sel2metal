# Benchmark: sel2metal against sel's published timings

[&larr; the gallery](../../README.md) &middot; [sel's own benchmark page](https://github.com/tjamescouch/sel/blob/main/examples/files/benchmark/README.md)

The 33 cases of sel's benchmark, run by sel2metal with `make bench`, beside the times and answers sel publishes for them. This page is generated from [`examples/benchmark.json`](../../benchmark.json); nothing on it is typed by hand.

**Speedup over sel** (sel's time over sel2metal's)

| | speedup | how it is measured |
|---|---|---|
| **Small problems, solved again** | **20x** | geometric mean of the warm times of the 26 benchmark cases that run sel's inputs and agree with its answers; sel2metal is the faster on 24 |
| **Small problems, first solve** | **28x** | the same cases, cold; the two clocks do not start at the same place (below) |
| **Heavy work** | **4.1x** | one training step of sel's stories transformer (1.4M weights), float32: 37 ms here on the GPU against 152 ms for sel on the CPU. Two processors as well as two compilers; sel's default float64 takes 274 ms |

sel checks more than sel2metal does and most cases ran on different processors: what these numbers do and do not compare is set out below.

**Where each side ran**

| | machine | software |
|---|---|---|
| sel2metal | Apple M3 Ultra, 32 cores, 96 GB, macOS 27.3 | commit `47374bb`; backends used: `metal-df64 (Apple M3 Ultra) + cpu-accelerate-f64` |
| sel, as published | Apple M3 Ultra, 32 cores, Darwin 27.3.0 (arm64); JAX 0.10.2 on cpu, float64, Python 3.11.9 | commit `38c6fe4` of sel, its `examples/files/benchmark/results.json` |

sel2metal's numbers were measured on 2026-12-24T06:31Z. sel's were **not measured in this run**: they are the numbers sel publishes. Both were taken on the same model of machine, at different times.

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
| sel's inputs, answers agree | 26 | **27.7x** | **20.5x** |
| &nbsp;&nbsp;of those, sel calls its own row like for like | 13 | 28.2x | 16.7x |
| &nbsp;&nbsp;of those, sel's reference uses a different method | 13 | 27.3x | 25.0x |
| own inputs, agree with the C++ reference | 7 | 4.4x | 3.3x |
| answers differ | 0 | not averaged | not averaged |

An average over cases this different hides more than it shows: the range is the point. Read the rows.

**Every timed case**

| case | inputs | ran on | sel2metal cold | sel cold | sel / sel2metal | sel2metal warm | sel warm | sel / sel2metal | sel's reference, warm | agreement | solver said |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| [`ring`](../ring/README.md) | sel's | cpu | 27.5 ms | 1.82 s | 66.3x | 0.72 ms | 39.2 ms | 54.3x | 0.06 ms | PASS 2.2e-15 (tol 1e-12) | eigen |
| [`lqr`](../lqr/README.md) | sel's | cpu | 68.8 ms | 1.52 s | 22.1x | 43.8 ms | 0.42 s | 9.6x | 0.41 ms | PASS 8.2e-14 (tol 1e-09) | stationary |
| [`chirp`](../chirp/README.md) | sel's | cpu | 27.2 ms | 1.44 s | 52.8x | 5.0 ms | 0.52 s | 103.4x | 2.2 ms | PASS 5.7e-12 (tol 1e-06) | stationary |
| [`arbitrage`](../arbitrage/README.md) | sel's | cpu | 26.3 ms | 2.78 s | 105.3x | 1.6 ms | 0.31 s | 190.7x | 0.61 ms | PASS 2.0e-13 (tol 2e-07) | stationary |
| [`blowup`](../blowup/README.md) | sel's | cpu | 48.6 ms | 5.59 s | 115.0x | 26.1 ms | 3.46 s | 132.4x | 25.5 ms | PASS 0.0e+00 (tol 1e-08) | stationary |
| [`frontier`](../frontier/README.md) | own inputs | cpu | 49.7 ms | 4.43 s | 89.0x | 22.8 ms | 2.09 s | 91.4x | 25.0 ms | PASS 8.2e-09 (tol 1e-05) | stationary |
| [`reforming`](../reforming/README.md) | sel's | cpu | 0.10 s | 13.0 s | 127.7x | 77.7 ms | 11.4 s | 147.0x | 6.8 ms | PASS 1.1e-05 (tol 5e-05) | stationary |
| [`skyrmion`](../solitons/README.md) | sel's | cpu | 0.28 s | 4.62 s | 16.5x | 0.26 s | 2.80 s | 10.9x | 12.7 ms | PASS 1.2e-14 (tol 1e-07) | stationary |
| [`swarm`](../swarm/README.md) | sel's | cpu | 0.14 s | 10.0 s | 71.7x | 0.11 s | 1.94 s | 17.4x | 0.72 s | PASS 3.6e-12 (tol 2e-06) | stationary |
| [`transport`](../transport/README.md) | own inputs | gpu | 8.01 s | 2.78 s | 0.3x | 7.84 s | 1.00 s | 0.1x | 34.9 s | PASS 5.0e-11 (tol 1e-07) | stationary, evaluated |
| [`turing`](../turing/README.md) | own inputs | cpu | 0.29 s | 2.58 s | 8.9x | 0.26 s | 1.54 s | 6.0x | 51.4 ms | PASS 2.1e-15 (tol 1e-11) | evaluated |
| [`video`](../video/README.md) | own inputs | cpu | 2.36 s | 3.98 s | 1.7x | 2.28 s | 3.23 s | 1.4x | 0.23 s | PASS 5.5e-08 (tol 1e-03) | stationary |
| [`denoise`](../denoise/README.md) | sel's | cpu | 0.12 s | 1.94 s | 15.8x | 0.10 s | 0.19 s | 1.9x | 16.1 ms | PASS 2.3e-08 (tol 5e-03) | stationary |
| [`ct`](../ct/README.md) | own inputs | gpu | 4.70 s | 5.77 s | 1.2x | 4.61 s | 4.21 s | 0.9x | 0.64 s | PASS 6.6e-15 (tol 1e-05) | stationary |
| [`paths-lp`](../paths/README.md) | own inputs | cpu | 3.63 s | 5.76 s | 1.6x | 3.60 s | 4.69 s | 1.3x | 21.7 ms | PASS 2.1e-07 (tol 1e-04) | stationary |
| [`momentum`](../optimizers/README.md) | sel's | cpu | 22.2 ms | 0.75 s | 33.7x | 1.6 ms | 70.5 ms | 42.9x | 0.89 ms | PASS 2.9e-15 (tol 1e-12) | not converged |
| [`nurbs`](../nurbs/README.md) | sel's | cpu | 0.48 s | 5.95 s | 12.4x | 0.46 s | 3.63 s | 7.9x | 0.27 s | PASS 3.6e-11 (tol 1e-04) | stationary |
| [`magnet`](../magnet/README.md) | sel's | cpu | 13.8 s | 3.87 s | 0.3x | 13.5 s | 2.76 s | 0.2x | 1.07 s | PASS 3.2e-13 (tol 1e-06) | evaluated |
| [`thinfilm`](../thinfilm/README.md) | sel's | gpu | 95.4 ms | 2.58 s | 27.0x | 56.3 ms | 92.2 ms | 1.6x | 69.4 ms | PASS 4.0e-13 (tol 1e-09) | evaluated |
| [`bell`](../bell/README.md) | sel's | cpu | 34.4 ms | 7.87 s | 229.0x | 11.4 ms | 4.66 s | 409.0x | 4.1 ms | PASS 6.3e-10 (tol 1e-03) | stationary |
| [`overdrive`](../overdrive/README.md) | sel's | cpu | 0.63 s | 10.6 s | 16.8x | 0.61 s | 8.77 s | 14.5x | 67.4 ms | PASS 1.0e-15 (tol 1e-03) | stationary, evaluated |
| [`schmitt`](../schmitt/README.md) | sel's | cpu | 0.60 s | 12.4 s | 20.8x | 0.54 s | 10.6 s | 19.8x | 81.7 ms | PASS 4.6e-13 (tol 5e-02) | stationary, evaluated |
| [`soapfilm`](../soapfilm/README.md) | sel's | cpu | 0.13 s | 4.54 s | 36.2x | 98.2 ms | 1.38 s | 14.0x | 44.1 ms | PASS 7.1e-15 (tol 2e-03) | stationary |
| [`paths-bellman`](../paths/README.md) | own inputs | cpu | 30.2 ms | 1.06 s | 35.3x | 1.4 ms | 52.6 ms | 37.7x | 1.3 ms | PASS 0.0e+00 (tol 1e-09) | evaluated |
| [`rectifier`](../circuit/README.md) | sel's | cpu | 0.19 s | 3.54 s | 18.6x | 0.16 s | 1.85 s | 11.6x | 0.17 s | PASS 7.7e-14 (tol 5e-03) | stationary, evaluated |
| [`fano`](../tline/README.md) | sel's | cpu | 33.9 ms | 1.41 s | 41.5x | 5.5 ms | 0.30 s | 55.1x | 0.89 s | PASS 2.6e-09 (tol 1e-05) | stationary |
| [`aufbau`](../aufbau/README.md) | sel's | cpu | 43.0 ms | 6.86 s | 159.7x | 21.9 ms | 3.07 s | 140.1x | 28.0 ms | PASS 8.6e-13 (tol 2e-04) | eigen |
| [`maxwell`](../maxwell/README.md) | sel's | gpu | 36.7 s | 77.2 s | 2.1x | 36.9 s | 74.3 s | 2.0x | 70.6 ms | PASS 1.6e-13 (tol 2e-02) | stationary, evaluated |
| [`tsp`](../tsp/README.md) | sel's | cpu | 0.18 s | 11.1 s | 61.3x | 0.15 s | 9.79 s | 63.7x | 0.26 s | PASS 0.0e+00 (tol 1e-02) | annealed |
| [`pendulum`](../pendulum/README.md) | sel's | cpu | 62.2 ms | 6.28 s | 101.0x | 25.5 ms | 3.96 s | 155.1x | 7.6 ms | PASS 4.9e-15 (tol 1e-03) | stationary, evaluated |
| [`double-well`](../schrodinger/README.md) | sel's | cpu | 38.0 ms | 6.15 s | 161.9x | 16.3 ms | 3.24 s | 199.3x | 2.9 ms | PASS 9.6e-13 (tol 1e-04) | stationary |
| [`trefoil`](../trefoil/README.md) | sel's | gpu | 9.49 s | 13.6 s | 1.4x | 9.40 s | 7.63 s | 0.8x | 0.12 s | PASS 1.7e-15 (tol 2e-02) | stationary |
| [`flow`](../flow/README.md) | sel's | cpu | 1.52 s | 6.60 s | 4.3x | 1.43 s | 4.60 s | 3.2x | 4.96 s | PASS 1.7e-14 (tol 1e-03) | evaluated |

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

