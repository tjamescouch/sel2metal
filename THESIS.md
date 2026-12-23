# THESIS.md — what "done" means for `sel2metal`

Status as of 20 Dec 2026 (`Stage 2` full `sel` corpus & solver parity). Each
criterion has an ID, a machine-runnable check, and its current status. A
criterion is `[x]` only when its check runs in `make test` and
`.github/workflows/ci.yml`.

## The thesis

Selection Calculus (`sel`) states an objective, variational PDE, game, bilevel
problem, or recurrence from closed mathematical primitives, and one
self-contained native compiler lowers both the forward value and its exact
reverse-mode adjoint directly to standalone Metal Shading Language (`.metal`)
compute shaders and Unified Memory solvers — with **zero Python, zero JAX, zero
XLA, and zero `MPSGraph`**.

Apple Silicon GPUs lack native IEEE-754 `double` (`fp64`) ALUs, while `sel`'s
quasi-Newton (`lbfgs`), second-order (`newton`), and constrained KKT solvers
rely on smooth stationarity well below single-precision `float32` (`~1e-7`)
noise. Rather than falling back to Python/CPU or hiding behind opaque graph
frameworks, `sel2metal` emits both native `f32` shaders and hardware-FMA
double-float (`df64`, `struct df64 { float hi; float lo; }`, ~48-bit mantissa,
`~4e-15` unit roundoff) shaders from the same 51-op Ranked Tensor SSA IR.

## Core & Stage-2 Corpus Parity (T1–T4)

### T1. Full surface grammar & corpus parity without Python

- [x] Native C++20 UTF-8 lexer, glue-sensitive Pratt parser, AST structural
  equality, and minimal-parenthesis ASCII & Unicode printers (`src/lexer.cpp`,
  `src/parser.cpp`, `src/printer.cpp`) round-trip `sel`'s embedded prelude, the
  **5 local `.sel` files** in `examples/`, and (when a sibling `sel` checkout is
  present) `sel`'s **`.sel` corpus** (`parse(to_ascii(parse(src))) == parse(src)`
  and `parse(to_unicode(parse(src))) == parse(src)`). Verified in
  `test_frontend_grammar_and_roundtrip`, `test_sibling_sel_corpus_90_files`, and
  `test_local_and_imported_sel_corpus`.
- [x] All runnable local `.sel` files in `examples/` and imported `sel` examples
  (`rosetta.sel` is a declaration-only showcase) compile to Ranked Tensor SSA + VJP
  and emit statically validated `F32` and `DF64` Metal Shading Language shaders
  (`test_local_and_imported_sel_corpus`). As an extension to `sel`'s grammar,
  `via` `start` options also accept dotted module parameter names such as
  `start lin0.W: W0`.
- [x] Native `.npy`/`.npz` ZIP/DEFLATE I/O (`src/npz.cpp`), native
  `text`/`corpus`/`windows`/`csv`/`images` loaders (`src/data_loader.mm` via
  `CoreGraphics` + `ImageIO` + `libz`), and `tools/gen_example_data.mm`
  (`make data`) ingest and synthesize every example dataset with zero Python.

### T2. Tensor-level reverse-mode AD (VJP), Chebyshev spectral calculus & `Scan` BPTT

- [x] Batch-axis lifting (`vmap`) lowers pointwise definitions, Einstein
  summations, soft-selection expectations (`E[j ~ %[j; tau] s] v`), dataset and
  Gaussian expectations (`E[(x, y) ~ D]`, `E[z ~ normal(...)]`), `map(f)`,
  1D/2D/3D Chebyshev function-space discretizations (`disc u: cheb(N)` with
  exact spectral derivatives), and Gauss-Legendre integrals (`int[x: a..b]`) to
  Ranked Tensor SSA IR (`MatMul`, `BatchedMatMul`, `Softmax`, `ReduceLse`,
  `Gather`, `ScatterAdd`, `OneHot`) without scalar unrolling.
- [x] Single, higher-lag, and mutually coupled recurrences (`u[t]`, `v[t]`)
  lower to structured `OpKind::Scan`, and `build_vjp` (`src/autodiff.cpp`)
  derives `OpKind::ScanBwd` (reverse-time BPTT across arbitrary lag $K \ge 1$),
  differentiable unrolled inner bilevel selections, and first-class SEL
  derivatives (`f'(x)` and `'[x] g`).
- [x] Analytical VJP gradients match central finite differences to `< 1e-8`
  across all smooth ops (`MatMul`/`BatchedMatMul`, `Softmax`, `ReduceLse`,
  `norm`, `xent`, `Gather`/`ScatterAdd`, `erf`, `atan2`, `log1p`, `expm1`,
  quadrature, lag-1 MPC `Scan`, lag-2 `Scan`, and coupled mutual recurrences).
  Verified in `test_vjp_against_finite_differences` and
  `test_stage2_cheb_constrained_saddle_bilevel_and_mutual_scan`.

### T3. Single closed Metal emitter, zero Python/JAX/MPSGraph

- [x] `scripts/check_closed.sh` runs in `make test` and fails if any file in
  `src/`, `tools/`, or `tests/` other than `src/msl_codegen.cpp` emits Metal
  kernel definitions, if any file in `src/` or `tools/` references Python C-API,
  `pybind11`, `MPSGraph`, or Python subprocesses, or if any `.py` file exists
  anywhere in the repository.
- [x] Out-of-scope constructs fail loudly via `RefuseError` naming the construct
  (discrete decision types `Z`/`B`, 3D+ function-space unknowns without explicit
  `disc`, unsupported non-Chebyshev discretization bases, non-quadratic `eigen`
  objectives, unbound `?param` outside selection, missing recurrence base cases,
  and cyclic definitions). Verified in `test_explicit_named_refusals`.

### T4. Independent referees and planted-bug falsifiability

- [x] End-to-end solves are held against independent mathematical referees in
  `tests/test_main.cpp`:
  - OLS (`@ ||X ?w - y||^2 / 2`) vs direct LAPACK `dpotrf_`/`dpotrs_` normal
    equations (`< 1e-10`).
  - Box-constrained NNLS (`@[w >= 0] ||X w - y||^2 / 2`) vs KKT primal
    feasibility, dual non-negativity, and complementary slackness (`< 1e-9`).
  - Recurrence trajectory optimization (`examples/recurrence.sel`) vs exact
    backward discrete-time Riccati recursion (`< 1e-8`).
  - Scaled dot-product attention, multi-seed soft k-means (`seeds 0..4`),
    2-layer ReLU MLP on XOR (`adam` with `batch 2`), and symmetric `eigen`
    (`||v||_2 = 1`, $A v = \lambda v$ to `< 1e-12`).
  - Chebyshev 1D Dirichlet Poisson BVP (`disc f: cheb(16)`) vs exact
    $u^*(x) = \sin(\pi x)$ and $J[u^*] = -\pi^2 / 4$ (`< 1e-8`).
  - Chebyshev generalized `eigen` quantum harmonic oscillator ground state
    $E_0 = 0.5$ (`< 1e-8`) with boundary null-space projection and integral norm
    whitening.
  - Equality + inequality + box constrained Augmented Lagrangian capped-simplex
    projection vs exact KKT solution `[0.4, 0.6, 0.0]` (`< 1e-5`).
  - Bilinearly coupled minimax `Saddle` game (`@[x: [2]] ^[y: [2]]`) vs exact
    block-linear Nash equilibrium (`< 1e-8`).
  - Nested bilevel inner selection + `Scan` BPTT (`examples/bilevel/oscillator.sel`)
    recovering ground-truth `[0.4, 2.5]` (`< 1e-4`).
- [x] Four planted-bug hooks (`vjp_sign_scale`, `softmax_temp_scale`,
  `scan_lag_corrupt`, `planted_const_bias`) are verified to trip the referees in
  `test_planted_bug_falsifiability_t4`.
- [x] `SEL2METAL_REQUIRE_GPU=1 make test` enforces live Apple Silicon GPU
  compilation (`MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise` so
  Knuth `two_sum` is exact) and numerical parity for both `F32` and `DF64`
  pipelines against `Accelerate` `float64`, refusing to pass silently if the GPU
  device is hidden.

## Stage 3 — Open Performance Roadmap (Not Yet Claimed)

- [ ] **Elementwise kernel fusion & buffer arena reuse**: `sel2metal` currently
  emits one Metal compute kernel per live SSA op (plus 16x16 threadgroup-tiled
  GEMM/BMM and 256-thread tree reductions). Fusing elementwise DAG chains and
  sharing disjoint live-range `MTLBuffer`s will cut memory bandwidth on large
  models.
- [ ] **Top-level zero-arg graph memoization for shared deep DAGs**: caching
  shared zero-parameter tensor definitions per `IRGraph` during lowering will
  speed up multi-channel SDF raytracing compilation (`examples/teapot/teapot.sel`).
- [ ] **On-GPU L-BFGS / Adam state updates & wall-clock tax benchmark (`T5`)**:
  `sel2metal` dispatches the full forward + backward VJP (including multi-step
  `Scan` and `ScanBwd` loops) in a single `MTLCommandBuffer` per evaluation on
  Apple Silicon Unified Memory (`MTLResourceStorageModeShared`), while running
  the solver vector update on the host CPU. Benchmarking and closing the
  wall-clock gap against hand-tuned Metal/MLX transformers is open Stage 3 work.
