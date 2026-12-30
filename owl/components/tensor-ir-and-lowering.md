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
- `.` is only ever the dot product, never a member: with `h = @[w: R] (w - 3)^2`, `h.w` is refused by name, and so is `k.w` after `k = h`. `sel` refuses it too while `w` is unknown; at its prompt `w` exists once `h` has been run, and `h.w` is then `3*3 = 9`. Here `w` alone is the solved `w`
- a function may return a selection, and the selection keeps the call's arguments: with `g(a) = @[w: R] (w - a)^2`, `g(3)` gives `w = 3` and `g(3) + g(5)` gives `8`; an argument may be a constant, an expression, an array, another solution or a function, and is worked out afresh in each graph that uses it
- `relu(nan)`, and `min` and `max` with a `nan` among their operands, are `nan`, as in `sel` [partial: true on `cpu`; the `min` and `max` kernels can drop the `nan`: `max(1, 0/0)` on `metal-df64`, `min[i: 0..2] sqrt(i - 1)` on `metal-f32` and `metal-df64`]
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

- a construct is accepted or refused before a target is chosen, so every target accepts the same programs; targets differ only in the precisions and tensor sizes [shader-codegen](shader-codegen.md) names
- a real-valued subscript is refused, never rounded: `v[2.5]` and `v[4 / 2]` are errors, `v[floor(k / 2)]` is not
- every SSA value carries a statically known rank and shape; rank or extent mismatches fail at IR construction time
- every unsupported construct, builtin, solver, or `via` option throws `RefuseError` naming the construct and never drops constraints silently
