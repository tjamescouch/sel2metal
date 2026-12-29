# autodiff

differentiates ranked tensor ssa graphs analytically in reverse mode (`build_vjp`) and forward mode (`build_jvp`), derives reverse-time `ScanBwd` backpropagation through time, and splits integer rng recurrences for precision-safe gpu execution.

## state

- forward-to-cotangent adjoint map across all differentiable `OpKind` nodes
- unified value-and-gradient `IRGraph` (`val_grad_graph`) combining raw objective, minimization or Augmented-Lagrangian loss, parameter gradients, and equality/inequality constraint residuals
- split 16-bit integer-exact RNG state pairs (`RngHi`, `RngLo`, `RngMod`) replacing raw `RngStep` nodes

## capabilities

- construct analytical reverse-mode VJP graphs (`build_vjp`) across elementwise ops, `Where`, `Reshape`/`Broadcast`/`Permute`/`Slice`/`Concat`, `Gather` (lowering adjoints to `ScatterAdd`), `MatMul`/`BatchedMatMul`, `ReduceSum`/`Max`/`Min`/`Prod`/`Lse`, `Softmax`, and `StopGrad`
- preserve 1d tensor-product separability across scalar derivatives (`f'(x)`, `'[x] g`) via forward-mode `build_jvp`
- differentiate arbitrary lag-$K$ `OpKind::Scan` recurrences via `OpKind::ScanBwd` reverse-time BPTT, accumulating cotangents across carry windows, scanned sequences, and captured outer parameters
- prune dead SSA nodes and fold alias-safe constants after VJP construction
- rewrite `rng` / `rngstep` streams into high/low 16-bit components (`split_rng_states`) so float32 and double-float GPU shaders reproduce integer stream states without rounding drift

## interfaces

exposes:
- `build_vjp(...)` / `build_jvp(...)` (`src/autodiff.hpp`)
- `split_rng_states(...)` (`src/rng_split.hpp`)

depends on:
- [tensor-ir-and-lowering](tensor-ir-and-lowering.md)

## invariants

- analytical VJP gradients agree with central finite differences within `1e-8` across all smooth tensor ops, Gauss-Legendre quadrature, lag-1 and lag-2 `Scan`, and coupled mutual recurrences
- nudging any of the four T4 planted-bug hooks (`vjp_sign_scale`, `softmax_temp_scale`, `scan_lag_corrupt`, `planted_const_bias`) causes the automated verification suite to fail
