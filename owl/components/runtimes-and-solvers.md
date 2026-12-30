# runtimes-and-solvers

executes compiled tensor ssa graphs across metal, cuda, webgpu, portable c++ cpu, and webassembly backends and solves optimization, root-finding, eigenproblem, and saddle-point targets to certified witnesses.

## state

- selected execution backend (`Auto`, `metal-df64`, `metal-f32`, `cuda-f64`, `cuda-df64`, `cuda-f32`, `cuda-tc`, `webgpu-f32`, `cpu-accelerate-f64`, `cpu-openblas-f64`, `cpu-wasm-f64`)
- cached hardware pipelines and buffer arenas on Metal Unified Memory, CUDA Driver API + NVRTC, Dawn / browser WebGPU, or float64 host workspaces
- `TargetResult` witness: `active_backend`, `solver_chain`, `status` (`evaluated`, `stationary`, `refuted`, `not converged`, `infeasible`, `not finite`, `eigen`, `root`, `not a root`), `objective`, `grad_inf_norm`, `constraint_violation`, `iterations`, `eval_calls`, `winning_seed`, `spectrum`, `note`, and solved `params` (plus optional `opt_m`, `opt_v`, `opt_step` state)

## capabilities

- execute graphs on Apple Silicon Metal Unified Memory (`metal-f32`, `metal-df64`), dispatching forward + VJP (`Scan` and `ScanBwd` included) in one `MTLCommandBuffer` with device-resident `adam`/`sgd` parameter updates
- execute graphs on NVIDIA GPUs (`CUDA=1`) via NVRTC and `libcuda` across `cuda-f64`, `cuda-df64`, `cuda-f32`, and Tensor Core `cuda-tc` with device-resident `adam`/`sgd` updates
- execute graphs on WebGPU (`WEBGPU=1` via Dawn on macOS CI and desktop, or `WASM=1 WEBGPU=1` in browsers with WebGPU + WebAssembly JSPI), checking adapter storage-buffer limits up front [partial: `webgpu-f32` stages `adam` and `sgd` parameter updates through the host each step rather than device-resident optimizer kernels, and browser execution is verified on Chrome/Dawn rather than Linux Vulkan, Firefox, or Safari]
- execute the float64 CPU reference across macOS (`Accelerate`), Linux (`PORTABLE=1` with `OpenBLAS` + `LAPACK`), and WebAssembly (`WASM=1` with MPL-2.0 `Eigen` 3.4.0 BLAS/LAPACK routines up to 4 GB memory)
- solve targets sequentially in topological order using `lbfgs` (with L-BFGS-B box bounds), damped Cholesky & conjugate-gradient `newton`/`lsq`, Augmented Lagrangian + KKT SQP polish, `adam`/`sgd` (warmup, cosine decay, weight decay, L2 grad clipping, checkpoint save/resume), multi-worker `diloco`, 1D `grid`, `nelder`, custom `rule(step)`, `eigen` (up to 4,096 unknowns), `root` (damped SVD Gauss-Newton up to 4,096 unknowns), and unconstrained two-player `Saddle` (`gda`, `eg`, block-linear solve)
- accept simple bounds on either player of a min-max game, written in its binder, in an outer `st`, or (for the inner player) in the inner `st`, as an extension to `sel`, which refuses them; the answer satisfies both players' bounds, and bounds that leave a player no value are refused by name:
  ```math
  \arg\min_{x \ge 1}\ \max_{y \ge 0}\ x y - y^2 + x^2
  ```
  `@[x >= 1] ^[y >= 0] x*y - y^2 + x^2` gives `x = 1`, `y = 0.5`
- report a min-max answer as `stationary` only where the inner player has no better reply and the outer player no better move against the inner player's best reply; otherwise report `refuted`, `not converged` or `not finite`, with the reason in `note`. the check is a search for a counterexample. it tries:
  - for the inner player, both ways along each unknown (32 of them at most) and 16 random directions, from 1/1000 of the answer's size (3/100 on float32) to a million times it, inside its bounds
  - for the inner player, a scan of ten times the answer's size each way, and a scan from the lower to the upper bound of every unknown that has both. one unknown: 400 evenly spaced points near, 1000 over the box, and a climb from the highest peaks between them. several: 256 random points a scan, or 32 beyond 8 unknowns
  - for the outer player, steps of up to 1/100 of the answer's size (1/10 on float32), the inner player replying again at each

  "size" is the largest entry of that player's answer, and at least 1. [partial: a search can miss, and the answer is then `stationary` and wrong. it can miss: a peak narrower than the spacing of the points; without both bounds, a peak more than ten times the answer's size away, unless one of the steps lands on it; with two or more inner unknowns, a peak that takes up a small part of the box; an outer move better only further away than its steps, so the outer answer is a local one. in the other direction, a slow finish on bounded games leaves some right answers `not converged` or `refuted`, about 2% in one set of generated games]. a best reply that moves with the outer choice counts:
  ```math
  \arg\min_{x \in \mathbb{R}}\ \max_{y \in \mathbb{R}}\ 4 x y - x^2 - 2 y^2
  ```
  `@[x: R] ^[y: R] 4*x*y - x^2 - 2*y^2` is `stationary` at `x = 0`
- never report a min-max answer as `stationary` where either player sits at the wrong kind of point: the maximizer at a minimum, or the minimizer at a maximum [partial: held as far as the search above sees; a curvature below its threshold, or in many unknowns one that no tried direction meets, is missed]
- refuse every other constraint on a min-max game by name, and with it a variable that belongs to neither player (`?w`), one name used by both players, a chain of solvers, and a range of seeds
- refuse by name a bound that is not a number, and a binder bound that reads another unknown, such as `y >= x` beside an unknown `x`
- certify a target with a selection inside it only where that inner selection was solved: its objective is quadratic in its unknowns and has an optimum [partial: this is sampled, not proved. the gradient is compared with a quadratic's along lines through the answer, both ways, at 17 distances from 0.1 to 1000 times the answer's size (or 1, if that is larger): along every axis and 8 random lines up to 8 unknowns, and along 4 random lines and one step each way per axis beyond that. what can slip through, and is then certified: a bump or a second peak narrower than the gap between two distances, anything beyond the last, a departure off those lines when there are several unknowns, one the gradient shows by less than `1e-6` of its own change (`2e-3` on `metal-f32`), and one that appears only at another value of the outer unknowns, since only the final point is checked]. refuse the rest by name:
  ```math
  1 + \max_{y \in \mathbb{R}} y^2 \qquad\qquad 3 + \min_{y \in \mathbb{R}} \left(y^4 - y\right)
  ```
  `1 + (max[y: R] y^2)` has no maximum, and `3 + (min[y: R] y^4 - y)` is not quadratic
- solve two-player min-max games with constraints other than bounds, or multi-dimensional `via grid(...)` [not-implemented: `via grid(...)` is refused by name for anything but one scalar unknown; min-max as above]
- run `lbfgs`, `newton`, `root`, and `eigen` linear-algebra updates directly on GPU buffers [partial: `adam` and `sgd` update device-resident buffers on Metal and CUDA, whereas dense quasi-Newton, Newton, SVD, and eigensolver linear algebra runs in host float64]
- probe feasible neighbors around gradient-stationary iterates (`probe_lower_point`) to report `refuted` instead of `stationary` at saddle points and local maxima
- match `sel`'s float64 conformance values within `1e-5` relative on `metal-f32` and `webgpu-f32` [partial: float32 gradient/constraint noise leaves `function/vector-valued` and `select/simplex-projection` (plus `select/nested` on `metal-f32`) short of float64 stationarity tolerances, pinned in `tests/conformance_gaps_metal-f32.txt` and `tests/conformance_gaps_webgpu-f32.txt`]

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

- requesting an uncompiled or unavailable backend (`metal-*` on Linux/WASM, `cuda-*` without `CUDA=1`, `webgpu-f32` without `WEBGPU=1`, or `cpu` under `FORCE_GPU=1`) fails loudly and never falls back to CPU
- a backend the build does not contain is a refusal, exit `2`
- a tensor larger than the WebGPU adapter binds as one buffer is refused with both sizes
- `stationary` uses sel's test on the gradient's 2-norm `g` at objective `f`: `g <= max(1e-9, min(1e-6 (1 + |f|), 1e-3))` on float64 and double-float backends, `g <= max(1e-7, min(1e-4 (1 + |f|), 1e-2))` on float32 ones; a non-finite `g` or `f` never passes, nor does a constraint violated by more than `1e-6`; an `lbfgs` answer with no bounds or constraints that fails the gradient test on a float64 or double-float backend may still pass by `sel`'s float64-resolution certificate
- `root` needs every equation's residual within `1e-6`, and each one at that equation's own rounding on the backend: at most 64 times (8 on float32) what the residual moves when the unknowns move by 4 units in the last place. one equation's rounding never excuses another's miss. the solve steps on until it is there, until no step lowers the residual, or until its steps run out (100, or the `n` of `via root(n)`); in the last two cases the answer is `not a root`, and the note says when the residual was still going down. so a double root, which gains one bit a step, may need a larger `n`. an equation with no root is `not a root` however small its residual:
  ```math
  x^2 + 10^{-6} = 0
  ```
  `x^2 + 1e-6 = 0` at `x = 0`
- the equations a function unknown (`u: 0..3 -> R`) takes part in need only `1e-6`, as in `sel`: they are asked at more points than `u` has coefficients, so what is left is the grid's error and not rounding. the note then gives the largest residual and says that this is the rule used. an equation beside them that no function takes part in is still held to its own rounding, whatever the seeds start from [partial: whatever misses by less than `1e-6` is called a `root`: conditions on a function that contradict each other by less, equations scaled down, and an equation of the function that has no solution. with `u(0) = 1` and `u(3) = 1` beside the first, and nothing beside the second, both of these are]
  ```math
  10^{-8}\,(u'(t) - 1) = 0 \qquad\qquad u(t)^2 + 10^{-7} = 0
  ```
  `0.00000001*(u'(t) - 1) = 0` and `u(t)^2 + 0.0000001 = 0`
- two limits of the rounding rule: on `metal-f32` a miss below float32's rounding cannot be seen, so `x^2 + 2e-14 = 0` is a `root` there; and a real root is `not a root` when a small `n` in `via root(n)` ends the solve before it is reached. rows of very different sizes are weighed alike in a last step, which counts only if it reaches rounding
- the rules for required GPUs and for agreement between backends are in [constraints](../constraints.md)
