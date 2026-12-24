# sel2metal — working agreements

## Non-negotiables

1. **Zero Python, zero JAX, zero MPSGraph.** `sel2metal` is a self-contained
   C++20 / Objective-C++ compiler linking only macOS system frameworks
   (`Foundation`, `Metal`, `Accelerate`, `ImageIO`, `CoreGraphics`) and `libz`.
   No `.py` scripts, no Python subprocesses, no XLA, no `MPSGraph` black-box
   autodiff.
   The builds for other machines add what that machine needs and nothing to
   the Mac build: `PORTABLE=1` on Linux links OpenBLAS and LAPACK, `CUDA=1`
   links NVIDIA's driver and NVRTC, and `WASM=1` is compiled by Emscripten
   with Eigen's headers for the nine BLAS and LAPACK routines (there is no
   Fortran compiler for WebAssembly), and `WEBGPU=1` links a Dawn release
   for the WebGPU backend (with `WASM=1`, Emscripten's port of Dawn's
   `webgpu.h`, which em++ fetches). None of these is vendored into the repository.
2. **One closed Metal emitter and one closed CUDA emitter (`THESIS.md` T3).**
   Only `src/msl_codegen.cpp` emits Metal Shading Language (`kernel` definitions)
   and only `src/cuda_codegen.cpp` emits CUDA C++ (`__global__` definitions).
   Enforced on every build by `scripts/check_closed.sh`.
3. **Refuse unsupported constructs by name.** Never drop constraints, options,
   or unhandled AST nodes silently; throw `RefuseError` naming the construct.
4. **Git hygiene.** Generated binaries (`build/`, `out/`), emitted shaders
   (`*.metal`, `*.air`, `*.metallib`), and synthetic example fixtures recreated
   by `tools/gen_example_data.mm` (`examples/*.npz`, `examples/*/*.npz` except
   `!examples/xray/xray.npz`, `examples/corpus.txt`,
   `examples/transformer/markov2.txt`, `examples/imgs/`) stay `.gitignore`d and
   are never committed.
5. **Referees on every build (`THESIS.md` T4).**
   - Native parser round-trip (`parse(to_ascii(parse(src))) == parse(src)` and
     Unicode) across all 95 local `.sel` files and `sel`'s 90-file corpus, plus
     `F32` & `DF64` MSL compilation across all 94 runnable `.sel` files.
   - Analytical Tensor SSA reverse-mode AD (`VJP`) checked against central
     finite differences (`< 1e-8`).
   - Metal GPU execution (`f32` and `df64` double-float) held against the
     `Accelerate` `float64` reference and independent mathematical certificates
     (normal equations, KKT complementary slackness, Riccati LQR, Chebyshev
     Dirichlet BVP & QHO eigenvalues, minimax Nash equilibrium, bilevel system
     identification).
   - A missing GPU never passes silently when `SEL2METAL_REQUIRE_GPU=1`.
6. **Planted-bug falsifiability.** Every referee must turn red when a VJP sign,
   temperature, scan lag, or kernel constant is nudged.

## Commands

- `make -j8` — build `build/sel2metal`
- `make data` — synthesize all gitignored `.npz`, text, and PNG example fixtures natively
- `make test` — build, generate example fixtures, run `check-closed`, and run all 11 C++20 verification suites
- `SEL2METAL_REQUIRE_GPU=1 make test` — enforce live Apple Silicon Metal GPU execution
- `./build/sel2metal emit examples/attn.sel` — emit standalone `.metal` shaders
- `./build/sel2metal run examples/ols.sel` — solve and print a certified witness
