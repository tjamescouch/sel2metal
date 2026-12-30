# verify-closed-and-conformance

verifies single-emitter closure, analytical VJP accuracy, planted-bug falsifiability, and cross-backend conformance across Metal, CUDA, portable C++, WebAssembly, and WebGPU WGSL.

## flow

1. `sh scripts/check_closed.sh` scans the working tree to enforce sole shader emitters (`src/msl_codegen.cpp`, `src/cuda_codegen.cpp`, `src/wgsl_codegen.cpp`), zero forbidden external frameworks, and zero `.py` files.
2. `make data` synthesizes deterministic `.npz`, text, and PNG test fixtures into `build/sel_data/`.
3. `make test` runs all 48 native C++20 suites on macOS (`SEL2METAL_REQUIRE_GPU=1`), checking AST round-trips and static validation of every emitted form over the local and sibling `.sel` files, central finite-difference VJP agreement (`< 1e-8`), mathematical referees (LAPACK normal equations, KKT slackness, discrete Riccati LQR, Chebyshev Poisson BVP & QHO spectrum, Nash saddle, bilevel identification), live Metal GPU parity, and T4 planted-bug falsifiability.
4. `make WEBGPU=1` on macOS CI executes `test_sel2metal` and `sel`'s 108-case conformance suite live on Dawn (`BACKEND=webgpu-f32` and `BACKEND=metal-f32`, holding values within `1e-5` relative against `tests/conformance_gaps_webgpu-f32.txt` and `tests/conformance_gaps_metal-f32.txt`). before that, `scripts/check_gpu.sh` runs a kernel on each GPU backend and checks the backend named and the sum returned; where a device is missing or wrong the job fails with the reason, and no GPU check is skipped.
5. `make PORTABLE=1 portable-check` and `make WASM=1 portable-check` on Ubuntu CI run `conformance` (105 pass, 3 named refusals), `adversarial` (33 match, 1 conjugate-gradient solve on `long-chain`), `naga` and `nvcc` compilation of emitted shaders (coverage in [shader-codegen](../components/shader-codegen.md)), `PLANT=1` matrix-fault falsification, and exact 200-program `certfuzz` verdict parity between Linux OpenBLAS and Node WASM.
6. run automated cross-backend (`Metal` vs `CUDA` vs portable `C++` vs `WGSL`) differential fuzzing in CI comparing randomized `certfuzz` forward values, VJP gradients, `Scan` trajectories, and solved witness vectors elementwise across all four execution engines [not-implemented: CI currently diffs 200-case `certfuzz` status verdicts between Linux `cpu-openblas-f64` and `cpu-wasm-f64` and compiles CUDA to PTX via `nvcc` without an NVIDIA GPU runner, but does not execute randomized `certfuzz` tensor/witness differential comparisons across live `metal-df64`/`metal-f32`, `cuda-*`, `cpu-*-f64`, and `webgpu-f32` in one CI gate].

## failure modes

- a second source file emits shader kernels, links a forbidden library, or adds a `.py` file: `scripts/check_closed.sh` fails immediately.
- an unlisted conformance or adversarial case fails, or a listed gap in `tests/conformance_gaps*.txt` / `tests/adversarial_gaps.txt` unexpectedly passes without updating the manifest: `tests/conformance.cpp` fails the build.
- any T4 planted-bug mutation or `PLANT=1` matrix fault fails to turn at least one automated referee red: verification fails.
