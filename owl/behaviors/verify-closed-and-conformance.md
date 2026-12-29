# verify-closed-and-conformance

verifies single-emitter repository closure, analytical AD accuracy, planted-bug falsifiability, and cross-compiler conformance/adversarial parity across native, portable, CUDA, WebGPU, and WASM builds.

## flow

1. `sh scripts/check_closed.sh` scans `src/`, `tools/`, `tests/`, and the full working tree to verify sole shader emitters (`src/msl_codegen.cpp`, `src/cuda_codegen.cpp`, `src/wgsl_codegen.cpp`), zero forbidden framework/interpreter hooks, and zero `.py` files anywhere in the repository.
2. `make data` runs `tools/gen_example_data.mm` to synthesize deterministic `.npz`, text, and PNG fixtures into `build/sel_data/`.
3. `build/test_sel2metal` runs all 37 native C++20 verification suites: 95-local + 90-sibling AST round-trips, 94-file `f32` & `df64` MSL compilation, central finite-difference VJP checks (`< 1e-8`), mathematical referee checks (LAPACK normal equations, KKT slackness, discrete Riccati LQR, Chebyshev Poisson BVP & QHO spectrum, Nash saddle, bilevel identification), live Metal GPU parity (`SEL2METAL_REQUIRE_GPU=1`), and the four T4 planted-bug falsifiability checks.
4. `tests/conformance.cpp` (`make conformance` and `make adversarial`) executes `sel`'s 108-case `conformance/suite.json` and 34-case `adversarial/suite.json` against `tests/conformance_gaps.txt` (3 named refusals: `values/sort`, `values/logdet`, `root/outer-selection-through-a-root`) and `tests/adversarial_gaps.txt` (1 difference: `long-chain`, which `sel2metal` solves via quadratic conjugate gradients).
5. `make PORTABLE=1 portable-check` and `make WASM=1 portable-check` run the conformance suite, adversarial suite, and 200-program `certfuzz` witness fuzzer on OpenBLAS and Eigen/WASM builds (`make WASM=1 PLANT=1 conformance` injects a 0.1% matrix-multiply fault and verifies the suite catches 20 failures).
6. `make check-wgsl` validates emitted WGSL shaders through `naga`, and `web/webgpu-check.html` compares 786,516 numbers across 8 programs between `cpu-wasm-f64` and in-browser `webgpu-f32` within `1e-4` relative [partial: `web/webgpu-check.html` requires a browser WebGPU device and is run manually rather than in headless CI].

## failure modes

- a second file emits shader entry points, references forbidden external frameworks, or introduces a `.py` file anywhere in the repo: `scripts/check_closed.sh` fails the build immediately.
- an unlisted conformance or adversarial case fails, OR a case listed in `tests/conformance_gaps*.txt` or `tests/adversarial_gaps.txt` unexpectedly starts passing without updating the gap manifest: `tests/conformance.cpp` fails the build.
- a T4 planted-bug mutation fails to turn at least one mathematical referee red: `test_planted_bug_falsifiability_t4` fails.
