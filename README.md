# sel2metal

Native C++20 / Objective-C++ compiler and runtime that compiles
[Selection Calculus (`sel`)](https://github.com/tjamescouch/sel) programs
directly to standalone **Metal Shading Language (`.metal`)** compute shaders and
solves optimization targets on Apple Silicon Unified Memory — with **zero
Python, zero JAX, zero XLA, and zero `MPSGraph`**.

Links only macOS system frameworks (`Foundation`, `Metal`, `Accelerate`,
`ImageIO`, `CoreGraphics`) and `libz`.

## Why `df64` + native Tensor SSA?

1. **No Python or graph-framework runtime**: `sel2metal` parses the full `sel`
   surface language (ASCII and Unicode), discovers unknown parameter shapes
   (`?w`), discretizes function-space unknowns (`@[u: R -> R]`, `disc u: cheb(N)`)
   into Chebyshev polynomial bases, lifts indexed definitions and expectations
   (`E[...]`, `int[...]`, `map`) into batched tensor ops, lowers single and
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
make test
```

`make data` (invoked automatically by `make test`) builds and runs
`tools/gen_example_data.mm` to deterministically synthesize all gitignored
`.npz`, text, and PNG example fixtures using `CoreGraphics` + `ImageIO` + `libz`
with zero Python.

To require live hardware Metal GPU execution (fails loudly if run inside a
sandbox that hides IOKit GPU services):

```sh
SEL2METAL_REQUIRE_GPU=1 make test
```

## Full `sel` Examples Corpus (95 `.sel` files)

`examples/` includes the 5 Stage-1 benchmarks (`ols`, `kmeans`, `mlp_xor`,
`recurrence`, `attn`) plus all **90 `.sel` files** across all 71 topics from
`sel/examples/files/` (94 runnable `.sel` programs + `examples/rosetta.sel`):

- **Variational PDEs, BVPs & Quantum Eigenproblems**: `curves/` (`brachistochrone`,
  `catenary`, `fermat`, `geodesic`, `hanging`), `schrodinger/`, `orbitals/`,
  `helium/`, `h2plus/`, `aufbau/`, `bec/`, `nls3d/`, `minimal/`, `stokes/`,
  `poisson/`, `plate/`.
- **Circuits, RF, Control & Signal Processing**: `circuit/` (`ladder`,
  `rectifier`, `tunnel`), `schmitt/`, `overdrive/`, `pll/`, `tline/` (`fano`,
  `line`, `match`), `ct/`, `xray/`, `merton/`.
- **Constrained Optimization, Games & Bilevel**: `arbitrage/`, `frontier/`,
  `transport/`, `bilevel/` (`imaml`, `oscillator`), `gan/`, `saddle/`,
  `optimizers/` (`via rule(step)`).
- **Neural Models, Language, Vision & Rendering**: `hello/shakespeare.sel`,
  `stories/`, `modern/`, `transformer/`, `router/`, `slowrl/`, `grpo/`,
  `diffusion/ddpm.sel`, `codec/`, `video/`, `turing/`, `raytrace/`, `teapot/`,
  `dualcontour/`.

## CLI Usage

```sh
# Solve optimization targets and print certified stationarity witnesses
./build/sel2metal run examples/ols.sel
./build/sel2metal run examples/curves/catenary.sel
./build/sel2metal run examples/schrodinger/schrodinger.sel
./build/sel2metal run examples/bilevel/oscillator.sel
./build/sel2metal run examples/frontier/frontier.sel
./build/sel2metal run examples/attn.sel attn --out attn_out.npz

# Emit standalone Metal Shading Language (.metal) compute shaders
./build/sel2metal emit examples/ols.sel w_ols --precision df64 -o ols_df64.metal
./build/sel2metal emit examples/schrodinger/schrodinger.sel --precision df64 -o qho.metal
./build/sel2metal emit examples/attn.sel attn --precision f32 -o attn_f32.metal

# Inspect pruned Ranked Tensor SSA IR (forward + analytical VJP backward graph)
./build/sel2metal ir examples/ols.sel w_ols

# Canonical minimal-parenthesis formatter (ASCII or Unicode)
./build/sel2metal parse examples/kmeans.sel --unicode
```

Example output (`./build/sel2metal run examples/recurrence.sel`):

```text
opt_u (argmin):
  u = [8] [-1.6466912, -0.12622611, -0.0096757847, -0.00074169135, -5.6853887e-05, -4.3581003e-06, -3.3405554e-07, -2.545944e-08]
  witness: {objective: 0.296404420832, ||grad||_inf: 1.629e-11, solver: "lbfgs(100) >> newton(25)", status: stationary, iters: 32, evals: 52, backend: "metal-df64 (Apple M3 Ultra)"}
```

## Architecture

| Component | Files | Role |
| :--- | :--- | :--- |
| **Front-end** | `src/ast.hpp`, `src/lexer.*`, `src/parser.*`, `src/printer.*`, `src/prelude.hpp` | UTF-8 lexer, glue-sensitive Pratt parser, AST equality, ASCII/Unicode printers (100% AST round-trip across all 95 local `.sel` files and 90 sibling `sel` files). |
| **Archive & Data I/O** | `src/npz.*`, `src/data_loader.*`, `tools/gen_example_data.mm` | Zero-Python `.npy`/`.npz` reader & writer (`libz`), native `text`/`corpus`/`windows`/`csv` loaders, `ImageIO` + `CoreGraphics` `images` loader & synthetic fixture generator. |
| **Tensor SSA & Lowering** | `src/ir.hpp`, `src/ir_ops.hpp`, `src/lower.*` | Multi-pass `?param` shape discovery, Chebyshev `disc` bases (1D/2D/3D + exact spectral derivatives), `vmap` batch-axis lifting, `MatMul`/`BatchedMatMul` contraction fusion, Gauss-Legendre quadrature, mutual recurrence `Scan` lowering, and unrolled inner bilevel solves. |
| **Reverse-Mode AD** | `src/autodiff.*` | Tensor-level VJP across all 51 IR ops, `ScanBwd` BPTT across arbitrary lag $K$, unified Augmented-Lagrangian & equality-Jacobian VJP graphs, first-class `f'(x)` / `'[x] g`, and dead-node pruning. |
| **MSL Codegen** | `src/msl_codegen.*` | Sole closed `.metal` emitter (`f32` and `df64`), 16x16 shared-memory tiled GEMM & Batched GEMM, 256-thread parallel reductions, race-free `ScatterAdd`, and on-GPU `Scan`/`ScanBwd` utility kernels. |
| **Runtimes & Solvers** | `src/metal_runtime.*`, `src/exec_cpu.*`, `src/solvers.*` | Single-command-buffer `Metal.framework` Unified Memory executor, `Accelerate` `float64` reference executor, projected `lbfgs`, damped Cholesky & matrix-free CG `newton`/`lsq`, Augmented Lagrangian + KKT Newton polish, null-space generalized `eigen`, Korpelevich extragradient + Newton `Saddle`, `nelder`, `grid`, `adam`/`sgd` (`batch B`, `warmup`, `decay cosine`, `seeds a..b`), and custom `via rule(step)`. |

See [`THESIS.md`](THESIS.md) for the verification criteria, planted-bug
falsifiability checks, and remaining performance roadmap.

## License

MIT
