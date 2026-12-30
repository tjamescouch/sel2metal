# tensor-ir-and-lowering

lowers parsed `.sel` definitions, recurrences, Chebyshev function discretizations, integrals, and selections into a statically shaped ranked tensor ssa graph (`IRGraph`).

## state

- 58-op ranked tensor SSA operator vocabulary: `Input`, `Param`, `Const`; 51 algebraic, shape, reduction, matmul and scan ops; `RngStep`, which never reaches a GPU emitter; and the 3 split 16-bit integer RNG ops that replace it (`RngHi`, `RngLo`, `RngMod`)
- topologically ordered `CompiledTarget` records (`Evaluate`, `Selection`, `Eigen`, `Saddle`) carrying parameter bounds, Chebyshev domains, host inputs, and `via` solver plans
- lazy constant-broadcast representation avoiding host materialization of constant fills above 4,096 elements

## capabilities

- infer shapes of untyped `?param` unknowns, implicit index extents, and Einstein contractions, fusing multi-axis contractions directly into `MatMul` and `BatchedMatMul`
- lift pointwise indexed definitions, `map(f)`, dataset/Gaussian/discrete expectations (`E[...]`), and Gauss-Legendre integrals (`int[x: a..b]`) across batch axes
- discretize 1D, 2D, and 3D function-space unknowns (`disc u: cheb(N)`) into Chebyshev spectral bases with analytical spectral derivatives and boundary constraints (`u(0, y) = 0`)
- lower single, lag-$K$ ($K \ge 1$), and mutually coupled temporal recurrences (`s[t-1]`) to structured `Scan` subgraphs, unrolling short recurrences ($\le 64$ steps) inside scalar derivatives so second derivatives propagate through them
- extract top-level definition dependency graphs without executing (`program_definitions(src)`)
- bound an unknown in the binder that declares it, as `st` does: `@[w: R, w >= 4, w <= 9] (w - 3)^2` gives `w = 4`; `sel` takes one such bound. Naming an unknown twice in any other way is refused by name, as are a bound with `=` and a bound on a function or a module
- `.` is only ever the dot product: with `h = @[w: R] (w - 3)^2`, `h.w` is refused by name, since `h` is already the solution and `h . w` would be its square; `w` alone is the solved `w`, which `sel` does not allow outside the selection
- lower `sort` and `logdet` builtins [not-implemented: refused by name via `RefuseError` in `tests/conformance_gaps.txt` (`values/sort`, `values/logdet`)]
- lower constrained or `via root` inner bilevel selections, bounded or multi-tensor inner bilevel unknowns, parameterized recurrences, batched multi-dimensional tensor indexing, and discrete decision domains `Z`/`B` [not-implemented: refused by name via `RefuseError`, including `root/outer-selection-through-a-root`]

## interfaces

exposes:
- `program_definitions(src)` -> `vector<DefinitionInfo>`
- `lower_program(stmts, data, opts)` / `compile_sel_source(src, data, opts)` -> `CompiledProgram`

depends on:
- [frontend-and-data](frontend-and-data.md)
- [autodiff](autodiff.md)

## invariants

- a construct is accepted or refused before a target is chosen, so every target accepts the same programs, but for a program emitted as source ([shader-codegen](shader-codegen.md)); targets differ only in the precisions and tensor sizes [shader-codegen](shader-codegen.md) names
- a real-valued subscript is refused, never rounded: `v[2.5]` and `v[4 / 2]` are errors, `v[floor(k / 2)]` is not
- a subscript outside `-n .. n - 1` on an axis of `n` entries is refused, computed or not, on every backend; the message names the subscript, the index, the axis and its length: `v[2 i]: index 4 is out of bounds for axis 0, which has 3 entries`. negative subscripts count from the end. it is judged
  - before anything runs, where the range the subscript can take or its values settle it, also in each step of a recurrence and inside a selection
  - otherwise in `float64` on the CPU beside the answer, or at the answer of a solve, over every row where it depends on a minibatch. a solver's own steps may leave the axis on the way, as in `sel`
- a subscript that is not a number is refused, where `sel` reads entry 0 for a constant one
- a negative constant to a fractional power, `(-8)^(1/3)`, is refused by name, since its value is complex
- every SSA value carries a statically known rank and shape; rank or extent mismatches fail at IR construction time
- every unsupported construct, builtin, solver, or `via` option throws `RefuseError` naming the construct and never drops constraints silently
