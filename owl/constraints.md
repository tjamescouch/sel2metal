# constraints

stack, single-emitter closure, refusal discipline, precision, and hygiene rules for `sel2metal`.

## stack and zero-python rule

- C++20 and Objective-C++ (`clang++` on macOS, `c++` on Linux `PORTABLE=1`, `em++` on `WASM=1`)
- macOS default build links only macOS system frameworks (`Foundation`, `Metal`, `Accelerate`, `ImageIO`, `CoreGraphics`, `CoreText`) and `libz`
- platform builds add only unvendored target libraries: `OpenBLAS` + `LAPACK` (`PORTABLE=1` on Linux), `libcuda` + `libnvrtc` (`CUDA=1`), `Eigen` 3.4.0 headers with `EIGEN_MPL2_ONLY` (`WASM=1`), and `Dawn` (`WEBGPU=1`)

> Never introduce any `.py` file anywhere in the repository, and never link or invoke Python (`Python.h`, `pybind11`, `popen`/`system` python subprocesses), JAX, XLA, or `MPSGraph`.

## closed single emitters

> Only `src/msl_codegen.cpp` may emit Metal compute kernel definitions, only `src/cuda_codegen.cpp` may emit CUDA global kernel definitions, and only `src/wgsl_codegen.cpp` may emit WGSL compute entry points; `sh scripts/check_closed.sh` must pass on every change.

## explicit refusals and no silent fallbacks

- throw `RefuseError` naming the exact construct whenever a builtin, type, constraint, discretization basis, solver, `via` option, precision, or hardware backend is unsupported; never drop a constraint or option silently [partial: an `st` on the inner player of a min-max game is dropped, see [runtimes-and-solvers](components/runtimes-and-solvers.md)]
- never fall back silently from an explicitly requested GPU backend (`metal-*`, `cuda-*`, `webgpu-f32`, or `FORCE_GPU=1`) to CPU execution
- run on the backend named by `--backend` or refuse; never substitute another one
- fail immediately when `SEL2METAL_REQUIRE_GPU=1` or `SEL2METAL_REQUIRE_WEBGPU=1` is set and no hardware GPU adapter is available [partial: only the test suite reads `SEL2METAL_REQUIRE_WEBGPU`; `sel2metal run` ignores it, and a software WebGPU adapter counts as hardware]
- refuse `--require-gpu` with `--backend cpu` by name, exit `2`

## numerical verification and falsifiability

- compile Metal `df64` shaders with IEEE-safe floating-point settings (`MTLMathModeSafe` and `MTLMathFloatingPointFunctionsPrecise`) so Knuth `two_sum` error-free transformations are never reassociated away
- hold analytical Tensor SSA reverse-mode VJP gradients within `1e-8` of central finite differences across all smooth IR ops and `Scan` recurrences
- keep every `tests/conformance_gaps*.txt` and `tests/adversarial_gaps.txt` manifest exact: both unexpected failures and unexpected passes fail CI
- keep every mathematical referee falsifiable under the T4 planted-bug hooks (`vjp_sign_scale`, `softmax_temp_scale`, `scan_lag_corrupt`, `planted_const_bias`, and `PLANT=1`)

## agreement between targets

the float64 cpu reference is the standard. a value agrees when it is within the tolerance times `max(1, |reference|)`; a non-finite reference value is matched exactly.

| backend | tolerance on values and gradients of one graph |
|---------|------------------------------------------------|
| `metal-df64`, `cuda-df64` | `1e-10`; `1e-9` for a Chebyshev boundary-value gradient |
| `cuda-f64` | `1e-10` over the runnable `.sel` corpus; `1e-6` for `magnet.sel`, which is chaotic |
| `metal-f32`, `cuda-f32` | `2e-4`; `5e-4` for coupled recurrences, `2e-3` for a Chebyshev boundary-value gradient |
| `webgpu-f32` | `2e-5` elementwise and indexing, `5e-5` reductions, products and recurrences, `2e-4` for a chain of 80 operations |
| `cuda-tc` | `8e-3` of the largest entry, for matrix products |

- hold the `cuda-*` rows on every change [partial: the checks exist but run only on a machine with an NVIDIA GPU; CI has none]
- match non-finite values on `webgpu-f32` as on Metal and CUDA [not-implemented: the infinity, `logsumexp`, `tanh` and zero-base `pow` edge cases run on Metal and CUDA only]
- give the same status on every backend for the same program [partial: the backends differ on the cases counted below]:
  - `metal-df64` agrees with the reference on all 108 conformance cases, with values within `4e-14`, on 32 of 34 adversarial cases, and on 197 of 200 `certfuzz` programs, with objectives within `7e-10` where both certify [partial: measured by hand; `certfuzz` cannot name a backend, and the conformance runner takes only `cpu`, `metal-f32` and `webgpu-f32`]
  - `metal-f32` agrees on 105 of 108 conformance cases and 24 of 34 adversarial cases [partial: no adversarial manifest exists for a float32 backend, so `--suite adversarial --backend metal-f32` aborts and nothing holds these counts]
- never certify on one backend what the reference rejects [partial: a float32 residual is judged against float32's rounding, so a miss smaller than that still reads as a root (`x = 0` with `x = 4e-7` on `metal-f32`); near misses beside `x = 0`, alone and next to a second equation, are tested on every backend; the whole adversarial suite has no such case on `metal-f32` or `metal-df64`, but that was run by hand and CI does not hold it]
- double-float carries float64's digits but float32's range: a magnitude above `3.4e38` overflows on `*-df64`
- never report a value that overflowed double-float's range as a result: refuse the solve or report overflow, naming the range and pointing to `cpu` or `cuda-f64` [partial: an evaluated target whose value is not finite is checked on every size of graph. an overflow on the way that ends in a finite number (`relu`, `min` and `tanh` can hide one), or a nan that float32's `max` or `min` drops (`max(nan, 1)` is `1` on `metal-f32`, nan in `sel` and on `cpu`), is caught by a float64 run of every step, and only for a graph small enough that `auto` would use the cpu; not caught are larger graphs, steps inside a recurrence, a `FORCE_GPU=1` build, and the inside of a solve's objective]. with `x[i: 0..2] = 40*i + 20`, these are refused on `metal-df64` and `metal-f32`:
  ```math
  \sum_{i=0}^{2} \max\!\left(0,\ -\tfrac12 e^{x_i} + e^{x_i}\right) \qquad \sum_{i=0}^{2} \min\!\left(\frac{e^{x_i}}{e^{x_i - 1}},\ 7\right) \qquad \sum_{i=0}^{2} \tanh\!\left(\frac{e^{x_i}}{e^{x_i + 1}}\right)
  ```
  `+[i: 0..2] relu(0-exp(x[i])*0.5+exp(x[i]))`, `+[i: 0..2] min(exp(x[i])/exp(x[i]-1), 7)`, `+[i: 0..2] tanh(exp(x[i])/exp(x[i]+1))`

## repository and license hygiene

- never commit build outputs (`build*/`, `out/`), emitted shaders (`*.metal`, `*.cu`, `*.wgsl`, `*.air`, `*.metallib`), compiled WASM bundles (`web/sel2metal-wasm.mjs`, `web/sel2metal-webgpu.mjs`), or generated fixtures from `make data`
- enforce `-DEIGEN_MPL2_ONLY` on `WASM=1` builds and maintain `web/THIRD-PARTY-NOTICES.md` alongside distributed WASM bundles
