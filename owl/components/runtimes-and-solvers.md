# runtimes-and-solvers

executes compiled tensor ssa graphs across metal, cuda, webgpu, cpu, and webassembly backends and solves optimization, root-finding, eigenproblem, and saddle-point targets to certified witnesses.

## state

- active `EvalBackend` (`Auto`, `MetalDF64`, `MetalF32`, `CudaF64`, `CudaDF64`, `CudaF32`, `CudaTC`, `WebGpuF32`, `CpuRef`) and `FORCE_GPU_COMPUTATION` build mode
- cached `MTLLibrary` Unified Memory buffers (`metal_runtime.mm`), NVRTC + CUDA Driver API contexts and arenas (`cuda_runtime.cpp`), Dawn / browser WebGPU pipelines (`webgpu_runtime.cpp`), or float64 CPU workspaces (`exec_cpu.cpp` on Accelerate, OpenBLAS, or Eigen-backed WASM)
- `TargetResult` witness fields: `active_backend`, `solver_chain`, `status` (`evaluated`, `stationary`, `refuted`, `not converged`, `infeasible`, `not finite`, `eigen`, `saddle`, `root`, `not a root`), `objective`, `grad_inf_norm`, `constraint_violation`, `iterations`, `eval_calls`, `winning_seed`, `spectrum`, `note`, and solved `params` (including optional `opt_m`, `opt_v`, `opt_step` checkpoint state)
- optional `Progress` observer receiving live `(target, evals, objective)` callbacks and per-target completion results

## capabilities

- execute graphs on Apple Silicon Metal Unified Memory (`MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise` so `df64` Knuth `two_sum` is exact), dispatching forward + backward VJP (including multi-step `Scan` and `ScanBwd`) in a single `MTLCommandBuffer` and running device-resident `adam`/`sgd` loops without per-step host weight marshaling
- execute graphs on NVIDIA GPUs (`CUDA=1`) via NVRTC and `libcuda` across `cuda-f64`, `cuda-df64`, `cuda-f32`, and Tensor Core `cuda-tc` with zero-stall pre-staged `adam`/`sgd` updates
- execute graphs on WebGPU (`WEBGPU=1` via Dawn natively, or `WASM=1 WEBGPU=1` in browsers with WebGPU + WebAssembly JSPI), requesting the adapter's maximum storage buffer size and refusing tensors exceeding it with both sizes named [partial: `webgpu-f32` runs `adam` and `sgd` parameter updates through the host each step rather than device-resident optimizer kernels, and has been verified on Apple M3 Ultra Dawn/Chrome only — not yet on Linux, Firefox, or Safari]
- execute the float64 CPU reference across macOS (`Accelerate`), Linux (`PORTABLE=1` with `OpenBLAS`/`LAPACK`, single-threaded elementwise loops), and WebAssembly (`WASM=1` with Eigen 3.4.0 MPL-2.0 implementing the nine required BLAS/LAPACK routines, capped at 4 GB memory)
- optimize selections sequentially, publishing solved values, Chebyshev functions, trained module weights, and iterated selection recurrences into scope for downstream targets
- run `lbfgs` (and L-BFGS-B box bounds), damped Cholesky & conjugate-gradient `newton`/`lsq`, Augmented Lagrangian + KKT SQP polish, `adam`/`sgd` (warmup, cosine decay, decoupled weight decay, L2 grad clipping, optimizer state save/resume), multi-process or in-process `diloco` (`--diloco-dir --worker i/K`), `grid` (1D scalar decision variable), `nelder`, custom `rule(step)`, `eigen` (homogeneous quadratic objective up to 4,096 coefficients with linear + single quadratic unit-norm constraints), `root` (damped SVD Gauss-Newton on host float64 up to 4,096 unknowns), and unconstrained two-player `Saddle` (`gda`, `eg`, or block-linear solve)
- solve constrained two-player min-max games or `via grid(...)` over multi-dimensional variables [not-implemented: refused by name via `RefuseError`]
- run `lbfgs` vector updates directly on GPU buffers [partial: `adam` and `sgd` run device-resident on Metal and CUDA, while `lbfgs`, `newton`, `root`, and `eigen` run their dense linear algebra and iterate updates on the host CPU]
- probe a neighborhood around gradient-stationary points (`probe_lower_point`) to report `refuted` instead of `stationary` when a lower feasible point exists nearby (saddle/maximum trap detection)
- match `sel`'s float32 conformance stationarity verdicts on `metal-f32` and `webgpu-f32` [partial: all numerical values match within `1e-5` relative, but float32 gradient/constraint noise leaves `function/vector-valued` and `select/simplex-projection` (plus `select/nested` on `metal-f32`) short of float64 stationarity thresholds, documented in `tests/conformance_gaps_metal-f32.txt` and `tests/conformance_gaps_webgpu-f32.txt`; 12 of 34 adversarial traps also differ in float32]

## interfaces

exposes:
- `execute_sel_program(src, data, lower_opts, run_opts)` -> `vector<TargetResult>`
- `run_target(target, opts)` / `run_program(prog, opts)` / `format_target_result(res)`
- `set_progress_observer(callback)` / `sel_gradient_test(grad_2norm, objective, f32)`

depends on:
- [tensor-ir-and-lowering](tensor-ir-and-lowering.md)
- [autodiff](autodiff.md)
- [shader-codegen](shader-codegen.md)

## invariants

- requesting a backend not compiled into the binary (`metal-*` in `PORTABLE=1`/`WASM=1`, `cuda-*` without `CUDA=1`, `webgpu-f32` without `WEBGPU=1`, or `cpu` under `FORCE_GPU=1`) always fails loudly with `RefuseError` or runtime error and never silently falls back to CPU
- when `SEL2METAL_REQUIRE_GPU=1` (or `--require-gpu`), a missing or sandbox-hidden GPU fails immediately rather than skipping GPU execution
