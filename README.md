# sel2metal

Native C++20 / Objective-C++ compiler and runtime that compiles
[Selection Calculus (`sel`)](https://github.com/tjamescouch/sel) programs
directly to standalone **Metal Shading Language (`.metal`)** compute shaders and
solves optimization targets on Apple Silicon Unified Memory — with **zero
Python, zero JAX, zero XLA, and zero `MPSGraph`**.

Links only macOS system frameworks (`Foundation`, `Metal`, `Accelerate`) and
`libz`.

## Why `df64` + native Tensor SSA?

1. **No Python or graph-framework runtime**: `sel2metal` parses the full `sel`
   surface language (ASCII and Unicode), discovers unknown parameter shapes
   (`?w`), lifts indexed definitions and expectations (`E[...]`, `int[...]`,
   `map`) into batched tensor ops, lowers recurrences (`x[t] = ... x[t - k]`)
   to structured `Scan` ops, and differentiates the Ranked Tensor SSA IR directly
   via reverse-mode AD (`build_vjp` + `ScanBwd` BPTT).
2. **Bridging Apple GPU `fp64` with hardware-FMA `df64`**: Apple GPUs lack
   native `fp64` ALUs, which causes second-order and quasi-Newton solvers
   (`lbfgs`, `newton`) to stall around `~1e-4` gradient norms in `float32`.
   `src/msl_codegen.cpp` — the sole `.metal` emitter in the repository, enforced
   by `scripts/check_closed.sh` — emits both:
   - `--precision f32`: native `float` shaders for high-throughput first-order
     training (`adam`, `sgd`), and
   - `--precision df64`: Knuth `two_sum` + hardware `fma()` double-float
     (`struct df64 { float hi; float lo; }`, ~48-bit mantissa, compiled with
     `fastMathEnabled = NO`) shaders so smooth `lbfgs` and `lbfgs >> newton`
     solves converge to `< 1e-10` directly on the GPU.

## Build & Verify

Requires macOS on Apple Silicon with Xcode Command Line Tools (`clang++` with
C++20, `Metal.framework`, `Accelerate.framework`).

```sh
make -j4
make test
```

To require live hardware Metal GPU execution (fails loudly if run inside a
sandbox that hides IOKit GPU services):

```sh
SEL2METAL_REQUIRE_GPU=1 make test
```

## CLI Usage

```sh
# Solve optimization targets and print certified stationarity witnesses
./build/sel2metal run examples/ols.sel
./build/sel2metal run examples/kmeans.sel
./build/sel2metal run examples/mlp_xor.sel
./build/sel2metal run examples/recurrence.sel
./build/sel2metal run examples/attn.sel attn --out attn_out.npz

# Emit standalone Metal Shading Language (.metal) compute shaders
./build/sel2metal emit examples/ols.sel w_ols --precision df64 -o ols_df64.metal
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
  witness: {objective: 0.296404420832, ||grad||_inf: 1.629e-11, solver: "lbfgs(80) >> newton(25)", status: stationary, iters: 32, evals: 52, backend: "metal-df64 (Apple M3 Ultra)"}
```

## Architecture

| Component | Files | Role |
| :--- | :--- | :--- |
| **Front-end** | `src/ast.hpp`, `src/lexer.*`, `src/parser.*`, `src/printer.*`, `src/prelude.hpp` | UTF-8 lexer, glue-sensitive Pratt parser, AST equality, ASCII/Unicode printers (100% AST round-trip across all 90 `.sel` files in `sel/examples/files/`). |
| **Archive I/O** | `src/npz.*` | Zero-Python `.npy` v1/v2 and `.npz` ZIP/DEFLATE tensor reader & writer (`libz`). |
| **Tensor SSA & Lowering** | `src/ir.hpp`, `src/ir_ops.hpp`, `src/lower.*` | Multi-pass `?param` shape discovery, batch-axis lifting (`vmap`), Einstein contraction fusion (`MatMul`/`BatchedMatMul`), Gauss-Legendre quadrature, and recurrence `Scan` lowering. |
| **Reverse-Mode AD** | `src/autodiff.*` | Tensor-level VJP across all 47 IR ops, `ScanBwd` BPTT across arbitrary lag $K$, first-class `f'(x)` / `'[x] g`, and dead-node pruning. |
| **MSL Codegen** | `src/msl_codegen.*` | Sole closed `.metal` emitter (`f32` and `df64`), 16x16 shared-memory tiled GEMM & Batched GEMM, 256-thread parallel reductions, race-free `ScatterAdd`, and on-GPU `Scan`/`ScanBwd` utility kernels. |
| **Runtimes & Solvers** | `src/metal_runtime.*`, `src/exec_cpu.*`, `src/solvers.*` | Single-command-buffer `Metal.framework` Unified Memory executor, `Accelerate.framework` (`cblas_dgemm`) `float64` reference executor, projected `lbfgs`, damped Cholesky `newton`, `adam`/`sgd` (with `batch B` and `seeds a..b`), and LAPACK `dsyev_` `eigen`. |

See [`THESIS.md`](THESIS.md) for the Stage 1 verification criteria, planted-bug
falsifiability checks, and Stage 2 roadmap.

## License

MIT
