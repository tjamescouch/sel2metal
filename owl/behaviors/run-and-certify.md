# run-and-certify

end-to-end compilation, GPU/CPU/WASM execution, solver loop, and stationarity certification for `sel2metal run` and browser `run()`.

## flow

1. [web-and-cli](../components/web-and-cli.md) reads the `.sel` source, appends any `--via` overrides, and loads explicit `--data` or auto-discovered companion `.safetensors` / `.npz` tensors via [frontend-and-data](../components/frontend-and-data.md).
2. [frontend-and-data](../components/frontend-and-data.md) lexes and parses the source (together with the embedded prelude) into an AST.
3. for each requested target in topological order, [tensor-ir-and-lowering](../components/tensor-ir-and-lowering.md) discovers implicit `?param` shapes, Chebyshev domains, and index ranges, building `forward_graph` and optional equality/inequality residual outputs.
4. for optimization, eigen, and saddle targets, [autodiff](../components/autodiff.md) builds `val_grad_graph` (`build_vjp` + `ScanBwd` BPTT), splits integer RNG recurrences (`split_rng_states`), and prunes dead SSA nodes.
5. [runtimes-and-solvers](../components/runtimes-and-solvers.md) selects the execution backend (`Auto` chooses `metal-df64` on Apple GPUs, `cuda-f64` on NVIDIA GPUs, or float64 `cpu` on small graphs unless `FORCE_GPU_COMPUTATION` is compiled in).
6. if a GPU backend is selected, [shader-codegen](../components/shader-codegen.md) emits and statically validates the `.metal`, `.cu`, or `.wgsl` module, and the hardware runtime compiles and caches the compute pipeline.
7. [runtimes-and-solvers](../components/runtimes-and-solvers.md) evaluates forward tensors or runs the solver chain (`lbfgs`, `newton`, `adam`, `sgd`, `diloco`, `root`, `eigen`, `Saddle`, `nelder`, `grid`, `rule`), testing stationarity via `sel_gradient_test` and probing nearby points (`probe_lower_point`) to reject saddles and local maxima.
8. solved parameter values, Chebyshev functions, and module weights publish into the live session scope for downstream targets; formatted witnesses print to stdout (or return as JSON) and optional `--out` `.npz` archives write to disk.

## failure modes

- unsupported builtin (`sort`, `logdet`), unsupported type (`Z`, `B`), constrained inner bilevel selection, or unavailable backend/image decoder: throws `RefuseError`, prints `refused: <reason>` to stderr, and exits with code `2`.
- syntax error, missing input file, unknown CLI flag, or `SEL2METAL_REQUIRE_GPU=1` with no accessible GPU device: prints `error: <reason>` to stderr and exits with code `1`.
- gradient norm meets stationarity tolerance at a saddle point or local maximum where `probe_lower_point` finds a lower feasible neighbor: sets witness status to `refuted` rather than `stationary`.
- solver stops before meeting gradient or constraint tolerances: sets witness status to `not converged`, `infeasible`, `not a root`, or `not finite` without certifying stationarity.
