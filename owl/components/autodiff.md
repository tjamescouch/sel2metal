# autodiff

differentiates ranked tensor ssa graphs analytically in reverse mode and forward mode, derives reverse-time `ScanBwd` backpropagation through time, and splits integer rng streams for exact float32 gpu execution.

## state

- forward-to-cotangent adjoint table covering all differentiable SSA operators
- unified value-and-gradient `IRGraph` emitting raw objective, minimization or Augmented-Lagrangian loss, parameter gradients, and equality/inequality constraint residuals
- split 16-bit integer-exact RNG state pairs (`RngHi`, `RngLo`, `RngMod`) replacing 32-bit `RngStep` ops

## capabilities

- build analytical reverse-mode VJP graphs (`build_vjp`) over elementwise ops, `Where`, shape views, `Gather` (adjoints lowered to race-free `ScatterAdd`), `MatMul`/`BatchedMatMul`, `ReduceSum`/`Max`/`Min`/`Prod`/`Lse`, `Softmax`, and `StopGrad`
- preserve 1D tensor-product separability across scalar derivatives (`f'(x)`, `'[x] g`) via forward-mode `build_jvp`
- differentiate arbitrary lag-$K$ `Scan` recurrences via reverse-time `ScanBwd` BPTT, accumulating cotangents over carry windows, scanned sequences, and captured outer parameters
- eliminate dead SSA nodes and fold alias-safe constants after VJP construction
- split `xorshift32` RNG state transitions (`rng`, `rngstep`) into exact 16-bit `RngHi`/`RngLo` float components so `f32` and `df64` GPU shaders match 32-bit integer RNG streams bit-for-bit

## interfaces

exposes:
- `build_vjp(...)` / `build_jvp(...)`
- `split_rng_states(...)`

depends on:
- [tensor-ir-and-lowering](tensor-ir-and-lowering.md)

## invariants

- analytical VJP gradients match central finite differences within `1e-8` across all smooth tensor ops, Gauss-Legendre quadrature, lag-1 and lag-2 `Scan`, and coupled mutual recurrences
- activating any of the four T4 planted-bug hooks (`vjp_sign_scale`, `softmax_temp_scale`, `scan_lag_corrupt`, `planted_const_bias`) turns the automated test suite red
