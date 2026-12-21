# sel2metal

Native C++20 / Objective-C++ compiler and runtime that compiles
[Selection Calculus (`sel`)](https://github.com/tjamescouch/sel) programs
directly to standalone **Metal Shading Language (`.metal`)** compute shaders and
solves optimization targets on Apple Silicon Unified Memory — with **zero
Python, zero JAX, zero XLA, and zero `MPSGraph`**.

Links only macOS system frameworks (`Foundation`, `Metal`, `Accelerate`,
`ImageIO`, `CoreGraphics`, `CoreText`) and `libz`.

## Why `df64` + native Tensor SSA?

1. **No Python or graph-framework runtime**: `sel2metal` parses the full `sel`
   surface language (ASCII and Unicode), discovers unknown parameter shapes
   (`?w`), discretizes function-space unknowns (`@[u: R -> R]`, `disc u: cheb(N)`)
   into Chebyshev polynomial bases, lifts indexed definitions and expectations
   (`E[...]`, `int[...]`, `map`) into batched tensor ops, fuses multi-axis
   Einstein contractions into BLAS/Metal `MatMul` and `BatchedMatMul`, folds
   compile-time and static `.npz`-derived constant subgraphs, lowers single and
   mutually coupled recurrences (`x[t] = ... x[t - k]`) to structured `Scan`
   ops, and differentiates the 51-op Ranked Tensor SSA IR directly via
   reverse-mode AD (`build_vjp` + `ScanBwd` BPTT).
2. **Bridging Apple GPU `fp64` with hardware-FMA `df64`**: Apple GPUs lack
   native `fp64` ALUs, which causes second-order, constrained, and quasi-Newton
   solvers (`lbfgs`, `newton`, Augmented Lagrangian + KKT Newton polish) to
   stall around `~1e-4` gradient norms in `float32`. `src/msl_codegen.cpp` — the
   sole `.metal` emitter in the repository, enforced by `scripts/check_closed.sh`
   — emits both:
   - `--precision f32`: native `float` shaders for high-throughput first-order
     training (`adam`, `sgd`), and
   - `--precision df64`: Knuth `two_sum` + hardware `fma()` double-float
     (`struct df64 { float hi; float lo; }`, ~48-bit mantissa, compiled with
     safe IEEE math) shaders so smooth `lbfgs`, `newton`, and constrained solves
     converge to `< 1e-10` directly on the GPU.

## Build & Verify

Requires macOS on Apple Silicon with Xcode Command Line Tools (`clang++` with
C++20, `Metal.framework`, `Accelerate.framework`).

```sh
make -j8
SEL2METAL_REQUIRE_GPU=1 make -j8 test
```

`make data` (invoked automatically by `make test`, `make gallery`, and
`make bench`) builds and runs `tools/gen_example_data.mm` to deterministically
synthesize all gitignored `.npz`, text, and PNG example fixtures into
`build/sel_data/` using `CoreGraphics` + `ImageIO` + `libz` with zero Python.

## Live `sel` Gallery (70 Figures) & 29-Case Benchmark Suite

To prevent duplicated `.sel` sources from drifting stale, `sel2metal` tracks
only its 5 native Stage-1 smoke tests in `examples/` (`attn`, `kmeans`,
`mlp_xor`, `ols`, `recurrence`) and imports all **90 `.sel` files / 70 gallery
examples** live and read-only from `$SEL_REPO` (auto-discovered from
`SEL_REPO` or sibling `../selection-calculus/sel` / `../sel`):

```sh
# Solve and render all 70 sel gallery examples to gallery/images/*.png + gallery/index.html
make gallery
open gallery/index.html

# Run all 29 sel benchmark cases (cold + warm) and compare against sel's published
# Apple M3 Ultra reference results ($SEL_REPO/examples/files/benchmark/results.json)
# without invoking Python sel
make bench
```

Generated artifacts (`build/`, `out/`, `gallery/`) are gitignored:
- `gallery/images/*.png`: 70 dark-themed `1120x760` figures rendered natively via
  `CoreGraphics` + `CoreText` + `ImageIO`.
- `gallery/index.html` & `gallery/README.md`: side-by-side visual comparison
  against `$SEL_REPO/examples/files/<topic>/<topic>.png` with stationarity
  witnesses and solve times.
- `gallery/BENCHMARK.md` & `gallery/benchmark.json`: cold and warm timings,
  numerical agreement checks against independent C++ reference verifiers and
  published `sel` answers, and speedup ratios over `sel`'s published Apple M3
  Ultra JAX timings.

## CLI Usage

```sh
# Solve optimization targets and print certified stationarity witnesses
./build/sel2metal run examples/ols.sel
./build/sel2metal run examples/recurrence.sel
./build/sel2metal run ../selection-calculus/sel/examples/files/curves/catenary.sel
./build/sel2metal run ../selection-calculus/sel/examples/files/schrodinger/schrodinger.sel
./build/sel2metal run examples/attn.sel attn --out build/attn_out.npz

# Emit standalone Metal Shading Language (.metal) compute shaders
./build/sel2metal emit examples/ols.sel w_ols --precision df64 -o build/ols_df64.metal
./build/sel2metal emit examples/attn.sel attn --precision f32 -o build/attn_f32.metal

# Inspect pruned Ranked Tensor SSA IR (forward + analytical VJP backward graph)
./build/sel2metal ir examples/ols.sel w_ols

# Canonical minimal-parenthesis formatter (ASCII or Unicode)
./build/sel2metal parse examples/kmeans.sel --unicode
```

## Architecture

| Component | Files | Role |
| :--- | :--- | :--- |
| **Front-end** | `src/ast.hpp`, `src/lexer.*`, `src/parser.*`, `src/printer.*`, `src/prelude.hpp` | UTF-8 lexer, glue-sensitive Pratt parser, AST equality, ASCII/Unicode printers (100% AST round-trip across all 5 local + 90 live-imported `sel` files). |
| **Archive & Data I/O** | `src/npz.*`, `src/data_loader.*`, `tools/gen_example_data.mm` | Zero-Python `.npy`/`.npz` reader & writer (`libz`), `$SEL_REPO` auto-discovery, native `text`/`corpus`/`windows`/`csv` loaders, `ImageIO` + `CoreGraphics` `images` loader & synthetic fixture generator. |
| **Tensor SSA & Lowering** | `src/ir.hpp`, `src/ir_ops.hpp`, `src/lower.*` | Multi-pass `?param` shape discovery, Chebyshev `disc` bases (1D/2D/3D + exact spectral derivatives), `vmap` batch-axis lifting, multi-axis `MatMul`/`BatchedMatMul` contraction fusion, Gauss-Legendre quadrature, transitive outer-thunk capture across `Scan` recurrences, and unrolled inner bilevel solves. |
| **Reverse-Mode AD** | `src/autodiff.*` | Tensor-level VJP across all 51 IR ops, `ScanBwd` BPTT across arbitrary lag $K$, unified Augmented-Lagrangian & equality-Jacobian VJP graphs, first-class `f'(x)` / `'[x] g`, dead-node pruning, and alias-safe compile-time constant folding. |
| **MSL Codegen** | `src/msl_codegen.*` | Sole closed `.metal` emitter (`f32` and `df64`), 16x16 shared-memory tiled GEMM & Batched GEMM, 256-thread parallel reductions, race-free `ScatterAdd`, and on-GPU `Scan`/`ScanBwd` utility kernels. |
| **Runtimes, Solvers & Gallery** | `src/metal_runtime.*`, `src/exec_cpu.*`, `src/solvers.*`, `tools/make_gallery.mm` | Shared-queue + cached-`MTLLibrary` `Metal.framework` Unified Memory executor, `Accelerate` `float64` executor, `lbfgs`, damped Cholesky & CG `newton`/`lsq`, Augmented Lagrangian + KKT SQP polish, generalized `eigen`, `Saddle`, `nelder`, `grid`, `adam`/`sgd`, custom `via rule(step)`, native 70-figure gallery renderer, and 29-case benchmark runner. |

See [`THESIS.md`](THESIS.md) for the verification criteria, planted-bug
falsifiability checks, and design invariants.

## License

MIT
