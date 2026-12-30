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
- run on the backend named by `--backend` or refuse; never substitute another one [partial: a `FORCE_GPU=1` build answers a request for `cuda-*` or `webgpu-f32` with `metal-df64` on a Mac, and one for `metal-*` or `webgpu-f32` with a `cuda-*` backend on NVIDIA; the witness names what ran]
- fail immediately when `SEL2METAL_REQUIRE_GPU=1` or `SEL2METAL_REQUIRE_WEBGPU=1` is set and no hardware GPU adapter is available [partial: only the test suite reads `SEL2METAL_REQUIRE_WEBGPU`; `sel2metal run` ignores it, and a software WebGPU adapter counts as hardware]
- refuse `--require-gpu` with `--backend cpu` by name, exit `2` [not-implemented: with a GPU present it runs on the cpu and exits `0`]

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
  - `metal-f32` agrees on 105 of 108 conformance cases and 22 of 34 adversarial cases [partial: no adversarial manifest exists for a float32 backend, so `--suite adversarial --backend metal-f32` aborts and nothing holds these counts]
- never certify on one backend what the reference rejects [partial: `metal-f32` reports `root` on the adversarial `root-no-solution-near`, `x^2 + 1e-6 = 0`, because the residual test is `1e-6` at every precision]
- double-float carries float64's digits but float32's range: a magnitude above `3.4e38` overflows on `*-df64`
- never report a value that overflowed double-float's range as a result: refuse the solve or report overflow, naming the range and pointing to `cpu` or `cuda-f64` [partial: a solve whose objective overflows at its start is refused, as `lse-large-arguments` and `overflow-one-step-away` are, but the message names neither the range nor another backend; an evaluated target is not checked, so `y = exp(100)` prints `nan` as `evaluated` on `metal-df64`, exit `0`]

## repository and license hygiene

- never commit build outputs (`build*/`, `out/`), emitted shaders (`*.metal`, `*.cu`, `*.wgsl`, `*.air`, `*.metallib`), compiled WASM bundles (`web/sel2metal-wasm.mjs`, `web/sel2metal-webgpu.mjs`), or generated fixtures from `make data`
- enforce `-DEIGEN_MPL2_ONLY` on `WASM=1` builds and maintain `web/THIRD-PARTY-NOTICES.md` alongside distributed WASM bundles
