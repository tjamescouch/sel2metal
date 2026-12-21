# THESIS.md — what "done" means for `sel2metal`

Status as of 20 Dec 2026 (`Stage 1` foundation). Each criterion has an ID, a
machine-runnable check, and its current status. A criterion is `[x]` only when
its check runs in `make test` and `.github/workflows/ci.yml`.

## The thesis

Selection Calculus (`sel`) states an objective, model, or recurrence from closed
mathematical primitives, and one self-contained native compiler lowers both the
forward value and its exact reverse-mode adjoint directly to standalone Metal
Shading Language (`.metal`) compute shaders and Unified Memory solvers — with
**zero Python, zero JAX, zero XLA, and zero `MPSGraph`**.

Apple Silicon GPUs lack native IEEE-754 `double` (`fp64`) ALUs, while `sel`'s
quasi-Newton (`lbfgs`) and second-order (`newton`) solvers rely on smooth
stationarity well below single-precision `float32` (`~1e-7`) noise. Rather than
falling back to Python/CPU or hiding behind opaque graph frameworks, `sel2metal`
emits both native `f32` shaders and hardware-FMA double-float (`df64`,
`struct df64 { float hi; float lo; }`, ~48-bit mantissa, `~4e-15` unit roundoff)
shaders from the same Ranked Tensor SSA IR.

## Core (T1–T4)

### T1. Full surface grammar parity without Python

- [x] Native C++20 UTF-8 lexer, glue-sensitive Pratt parser, AST structural
  equality, and minimal-parenthesis ASCII & Unicode printers (`src/lexer.cpp`,
  `src/parser.cpp`, `src/printer.cpp`) round-trip `sel`'s embedded prelude and
  all **90 `.sel` files** in `sel/examples/files/` (`parse(to_ascii(parse(src)))
  == parse(src)` and `parse(to_unicode(parse(src))) == parse(src)`).
  Verified in `tests/test_main.cpp` (`test_frontend_grammar_and_roundtrip`,
  `test_sibling_sel_corpus_90_files`).
- [x] Native `.npy` and `.npz` ZIP/DEFLATE loader and `.npz` writer
  (`src/npz.cpp`, using only system `libz`) ingest and emit multi-dimensional
  `float64`/`float32`/`int32`/`int64` archives with zero Python or NumPy.

### T2. Tensor-level reverse-mode AD (VJP) and structured `Scan` BPTT are derived

- [x] Batch-axis lifting (`vmap`) lowers pointwise definitions, Einstein
  summations, soft-selection expectations (`E[j ~ %[j; tau] s] v`), dataset
  expectations (`E[(x, y) ~ D] loss`), `map(f)`, and Gauss-Legendre integrals
  (`int[x: a..b]`) to Ranked Tensor SSA IR (`MatMul`, `BatchedMatMul`,
  `Softmax`, `ReduceLse`, `Gather`, `ScatterAdd`, `OneHot`) without scalar
  unrolling.
- [x] Recurrences (`s[0] = ...`, `s[t] = ... s[t - k]`) lower to structured
  `OpKind::Scan`, and `build_vjp` (`src/autodiff.cpp`) derives `OpKind::ScanBwd`
  (reverse-time backpropagation through time across arbitrary lag $K \ge 1$ and
  time-indexed outer tensors) plus first-class SEL derivatives (`f'(x)` and
  `'[x] g`).
- [x] Analytical VJP gradients match central finite differences to `< 1e-8`
  across elementwise, `MatMul`/`BatchedMatMul`, `Softmax`, `ReduceLse`,
  `LayerNorm` (`norm`), `xent`, `Gather`/`ScatterAdd`, quadrature, lag-1 vector
  MPC `Scan`, and lag-2 `Scan`. Verified in `test_vjp_against_finite_differences`.

### T3. Single closed Metal emitter, zero Python/JAX/MPSGraph

- [x] `scripts/check_closed.sh` runs in `make test` and fails if any file in
  `src/` other than `src/msl_codegen.cpp` emits Metal kernel definitions, or if
  any file in `src/` references Python C-API, `pybind11`, `MPSGraph`, or Python
  subprocesses.
- [x] Every unsupported Stage 1 construct fails loudly via `RefuseError` naming
  the construct (discrete types `Z`/`B`, function discretization `disc`,
  non-sphere equality constraints, nested bilevel selections, non-quadratic
  `eigen` objectives, missing recurrence base cases, cyclic definitions).
  Verified in `test_explicit_named_refusals`.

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
- [x] Four planted-bug hooks (`vjp_sign_scale`, `softmax_temp_scale`,
  `scan_lag_corrupt`, `planted_const_bias`) are verified to trip the referees in
  `test_planted_bug_falsifiability_t4`.
- [x] `SEL2METAL_REQUIRE_GPU=1 make test` enforces live Apple Silicon GPU
  compilation (`MTLCompileOptions.fastMathEnabled = NO` so Knuth `two_sum` is
  exact) and numerical parity for both `F32` and `DF64` pipelines against
  `Accelerate` `float64`, refusing to pass silently if the GPU device is hidden.

## Stage 2 — Open (Not Yet Claimed)

- [ ] **Elementwise kernel fusion & buffer arena reuse**: Stage 1 emits one
  Metal compute kernel per live SSA op (plus 16x16 threadgroup-tiled GEMM/BMM
  and 256-thread tree reductions). Fusing elementwise DAG chains and sharing
  disjoint live-range `MTLBuffer`s will cut memory bandwidth on large models.
- [ ] **Simplex / general constrained solvers (`interior`, `auglag`)**: Stage 1
  supports unconstrained, box-bounded (`@[w >= lo]`, `st w <= hi`), and
  unit-sphere (`st ||v||^2 = 1` via `eigen`) problems.
- [ ] **Chebyshev function-space discretization (`disc u: cheb(N)`)**: currently
  refused by name in `src/lower.cpp`.
- [ ] **Implicit differentiation of nested bilevel selections & GDA games**:
  currently refused by name in `src/lower.cpp`.
- [ ] **On-GPU L-BFGS / Adam state updates & wall-clock tax benchmark (`T5`)**:
  Stage 1 dispatches the full forward + backward VJP (including multi-step
  `Scan` and `ScanBwd` loops) in a single `MTLCommandBuffer` per evaluation on
  Apple Silicon Unified Memory (`MTLResourceStorageModeShared`), while running
  the solver vector update on the host CPU. Benchmarking and closing the
  wall-clock gap against hand-tuned Metal/MLX transformers is Stage 2 work.
