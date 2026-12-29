# tensor-ir-and-lowering

lowers parsed `.sel` definitions, recurrences, function-space discretizations, integrals, and selections into a ranked tensor ssa intermediate representation (`IRGraph`).

## state

- 56-enum ranked tensor SSA operator set (`OpKind` in `src/ir.hpp`: `Input`, `Param`, `Const`, 51 mathematical/shape/reduction/linear-algebra/scan tensor ops, and 3 split integer RNG ops `RngHi`/`RngLo`/`RngMod`)
- `CompiledProgram` containing topologically ordered `CompiledTarget` records (`TaskKind::Evaluate`, `Selection`, `Eigen`, `Saddle`), parameter metadata (`ParamSpec`, bounds, Chebyshev domains), input bindings (`InputSpec`), and solver `StrategySpec`
- lazy broadcast representation (`kLazyFullNumel = 4096`) avoiding multi-gigabyte materialization of large constant fills

## capabilities

- infer shapes of untyped `?param` decision variables, implicit index bounds, and Einstein contractions, fusing multi-axis contractions into `MatMul` and `BatchedMatMul` without scalar unrolling
- lift pointwise indexed definitions, `map(f)`, dataset/Gaussian/discrete expectations (`E[...]`), and Gauss-Legendre integrals (`int[x: a..b]`) across batch axes (`vmap`)
- discretize 1d/2d/3d function-space unknowns (`disc u: cheb(N)`) into Chebyshev polynomial bases with exact spectral derivatives and axis-sampled boundary constraints (`u(0, y) = 0`)
- lower single, higher-lag ($K \ge 1$), and mutually coupled recurrences to structured `OpKind::Scan` subgraphs (unrolling short recurrences of $\le 64$ steps inside scalar derivatives so second derivatives differentiate through them)
- inspect top-level definition dependency graphs without executing (`program_definitions(src)`)
- lower `sort` and `logdet` builtins [not-implemented: refused by name via `RefuseError` in `tests/conformance_gaps.txt` (`values/sort` and `values/logdet`)]
- lower constrained or `via root` inner bilevel selections, bounded inner bilevel variables, multi-tensor inner bilevel selections, parameterized recurrences, batched multi-dimensional tensor indexing, and discrete decision types `Z`/`B` [not-implemented: refused by name via `RefuseError`, including `root/outer-selection-through-a-root` in `tests/conformance_gaps.txt`]

## interfaces

exposes:
- `program_definitions(src)` -> `vector<DefinitionInfo>`
- `lower_program(stmts, data, opts)` / `compile_sel_source(src, data, opts)` -> `CompiledProgram`

depends on:
- [frontend-and-data](frontend-and-data.md)
- [autodiff](autodiff.md)

## invariants

- every `IRNode` carries a statically known `Shape`; shape or rank mismatches fail immediately during IR construction
- every unsupported construct, builtin, solver, or `via` option throws `RefuseError` naming the construct and never drops constraints or options silently
