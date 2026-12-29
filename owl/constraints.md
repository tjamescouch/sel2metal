# constraints

global architecture, single-emitter closure, numerical precision, and hygiene rules for `sel2metal`.

## stack and zero-python rule

- C++20 and Objective-C++ (`clang++` on macOS, `c++` on Linux `PORTABLE=1`, `em++` on `WASM=1`)
- macOS default build links only macOS system frameworks (`Foundation`, `Metal`, `Accelerate`, `ImageIO`, `CoreGraphics`, `CoreText`) and `libz`
- platform builds add only unvendored target libraries: `OpenBLAS` + `LAPACK` (`PORTABLE=1` on Linux), `libcuda` + `libnvrtc` (`CUDA=1`), `Eigen` 3.4.0 headers with `EIGEN_MPL2_ONLY` (`WASM=1`), and `Dawn` (`WEBGPU=1`)

> Never introduce any `.py` file anywhere in the repository, and never link or invoke Python (`Python.h`, `pybind11`, `popen`/`system` python subprocesses), JAX, XLA, or `MPSGraph`.

## closed single emitters

> Only `src/msl_codegen.cpp` may emit Metal compute kernel definitions, only `src/cuda_codegen.cpp` may emit CUDA global kernel definitions, and only `src/wgsl_codegen.cpp` may emit WGSL compute entry points; `sh scripts/check_closed.sh` must pass on every change.

## explicit refusals and no silent fallbacks

- throw `RefuseError` naming the exact construct whenever a builtin, type, constraint, discretization basis, solver, `via` option, precision, or hardware backend is unsupported; never drop a constraint or option silently
- never fall back silently from a requested GPU backend (`metal-*`, `cuda-*`, `webgpu-f32`, or `FORCE_GPU=1`) to CPU execution
- never pass GPU verification silently when `SEL2METAL_REQUIRE_GPU=1` and no GPU device is accessible

## numerical verification and falsifiability

- compile Metal `df64` shaders with safe, precise IEEE floating-point math (`MTLMathModeSafe` and `MTLMathFloatingPointFunctionsPrecise`) so Knuth `two_sum` error-free transformations are never optimized away
- hold analytical Tensor SSA reverse-mode VJP gradients within `1e-8` of central finite differences across all smooth IR ops and `Scan` recurrences
- keep every `tests/conformance_gaps*.txt` and `tests/adversarial_gaps.txt` entry exact: both unexpected failures and unexpected passes fail verification
- ensure every mathematical referee remains falsifiable under the T4 planted-bug hooks (`vjp_sign_scale`, `softmax_temp_scale`, `scan_lag_corrupt`, `planted_const_bias`, and `PLANT=1`)

## repository and license hygiene

- never commit generated build directories (`build*/`, `out/`), emitted shaders (`*.metal`, `*.cu`, `*.wgsl`, `*.air`, `*.metallib`), compiled WASM bundles (`web/sel2metal-wasm.mjs`, `web/sel2metal-webgpu.mjs`), or synthetic example fixtures recreated by `make data`
- enforce `-DEIGEN_MPL2_ONLY` on `WASM=1` builds so LGPL Eigen headers can never be included, and keep `web/THIRD-PARTY-NOTICES.md` accurate alongside distributed WASM modules
