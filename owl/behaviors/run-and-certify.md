# run-and-certify

end-to-end parsing, tensor ssa lowering, symbolic differentiation, hardware execution, and stationarity certification for `sel2metal run` and browser `run()`.

## flow

1. [web-and-cli](../components/web-and-cli.md) reads the `.sel` source, applies `--via` overrides, and loads `--data` or companion `.safetensors` / `.npz` tensors via [frontend-and-data](../components/frontend-and-data.md).
2. [frontend-and-data](../components/frontend-and-data.md) lexes and parses the program and embedded prelude into an AST.
3. for each target in topological order, [tensor-ir-and-lowering](../components/tensor-ir-and-lowering.md) discovers `?param` shapes, Chebyshev domains, and index extents, constructing the forward SSA graph and constraint residual outputs.
4. for selection, eigen, and saddle targets, [autodiff](../components/autodiff.md) constructs the analytical VJP graph (`ScanBwd` BPTT included), splits 32-bit integer RNG states into 16-bit exact pairs, and prunes dead SSA nodes.
5. [runtimes-and-solvers](../components/runtimes-and-solvers.md) selects the execution backend (`Auto` picks between float64 `cpu` and the GPU's most precise backend, `metal-df64` on Apple or `cuda-f64` on NVIDIA; it never picks a float32 backend or `webgpu-f32`). the first rule that applies decides:
   - no GPU: `cpu`, or an error under `--require-gpu` or `FORCE_GPU=1`.
   - `--require-gpu` or `FORCE_GPU=1`: the GPU.
   - the solver probes second derivatives one column at a time, or the graph has more than 900 ops: `cpu`.
   - the graph has a recurrence: the GPU when one step carries at least 65,536 values, else `cpu`.
   - otherwise: the GPU when matrix products total at least 4,000,000 multiply-adds or some tensor holds at least 262,144 values, else `cpu`.
6. when running on a GPU backend, [shader-codegen](../components/shader-codegen.md) emits and statically validates the `.metal`, `.cu`, or `.wgsl` module, and the runtime compiles and caches the compute pipeline.
7. [runtimes-and-solvers](../components/runtimes-and-solvers.md) evaluates forward outputs or executes the solver chain, tests stationarity via `sel_gradient_test`, and probes nearby feasible points (`probe_lower_point`) to reject saddles and local maxima. a min-max answer is searched for a better reply and a better move instead, and a selection inside the target is checked around its own answer.
8. solved parameters, Chebyshev functions, and module weights publish into session scope for downstream targets; formatted witnesses print to stdout (or return as JSON) and optional `--out` `.npz` archives write to disk.

## failure modes

- unsupported builtin (`sort`, `logdet`), discrete decision domain (`Z`, `B`), constrained inner bilevel selection, inner selection that is not a quadratic with an optimum, or unavailable backend/image decoder: throws `RefuseError`, prints `refused: <reason>` to stderr, and exits `2`.
- syntax error, missing input file, invalid flag, or `SEL2METAL_REQUIRE_GPU=1` with no accessible GPU: prints `error: <reason>` to stderr and exits `1`.
- gradient norm meets tolerance at a saddle point or local maximum where `probe_lower_point` finds a strictly lower feasible neighbor: marks witness status `refuted` instead of `stationary`.
- solver terminates above gradient or constraint tolerances: marks witness status `not converged`, `infeasible`, `not a root`, or `not finite`.
- a backend the build does not contain, `--require-gpu` with `--backend cpu`, or a value past the backend's range: throws `RefuseError`, prints `refused: <reason>` to stderr, and exits `2`.
