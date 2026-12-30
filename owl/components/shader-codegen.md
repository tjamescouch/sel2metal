# shader-codegen

emits standalone, statically validated compute shaders and dispatch plans from ranked tensor ssa graphs for apple metal, nvidia cuda, and webgpu wgsl.

## state

- codegen options: target precision (`f32`, `df64`, `f64`), elementwise fusion, independent-lane scan fusion, buffer live-range reuse, hardware matrix-core toggles, and per-target kernel scoping (`t0`, `t1`, ...)
- graph execution plans scheduling buffer allocations, compute kernel dispatches, and `Scan` / `ScanBwd` recurrence loops

## capabilities

- emit Metal Shading Language (`.metal`) in `f32` and Knuth-`two_sum` + hardware-`fma()` double-float (`df64`, ~48-bit mantissa), with elementwise DAG fusion, independent-lane `Scan` fusion, `simdgroup_matrix` / 16x16 tiled GEMM & BatchedMatMul, fused FlashAttention, 256-thread reductions, race-free `ScatterAdd`, and live-range buffer reuse (refusing `f64` by name)
- emit CUDA C++ (`.cu`) in `f64`, `df64`, `f32`, and block-exponent inline-PTX Tensor Core `wmma` (`cuda-tc`), with elementwise fusion, 64x64 / 32x32 register-tiled GEMM & BatchedMatMul, warp-shuffled reductions/softmax, warp-compacted `ScatterAdd`, and fused multi-tensor `AdamW` / gradient-clipping kernels
- emit WebGPU Shading Language (`.wgsl`) in `f32`, splitting fused elementwise DAGs so no entry point exceeds 8 storage bindings (7 `read` + 1 `read_write`), folding 2D dispatch grids above 65,535 workgroups, and providing negative-base integer `pow`, floored `mod`, `erf`, and near-zero `log1p`/`expm1` series (refusing `f64` and `df64` by name)
- refuse by name, on `wgsl` only, a tensor of 2^32 elements or more, and a differentiated recurrence whose carry window or any captured tensor exceeds 4,194,240 values (65,535 workgroups of 64)
- emit `cuda-tc` kernels to a file [not-implemented: `--precision` takes `f64`, `df64` or `f32`, so Tensor Core source is reached only through `run --backend cuda-tc`, and CI never compiles it with `nvcc`]
- emit `var<workgroup>` shared-memory tiled `MatMul`, `BatchedMatMul`, `Reduce*`, and `Softmax` kernels in WGSL [not-implemented: WGSL codegen currently emits one-thread-per-output-element serial `K`-loops for `MatMul`/`BatchedMatMul` and one-thread-per-row loops for reductions and `Softmax`, leaving shared-memory 16x16 tiled GEMM and tree reductions unimplemented]
- emit standalone JSON kernel dispatch plans (`--target wgsl --plan plan.json`) for pure evaluated forward graphs, refusing by name a constant that is not finite in float32
- lower `Scan` / temporal recurrence (`t-1`) subgraphs, `ScanBwd` reverse-time BPTT steps, and selection `val_grad` / optimizer step schedules natively inside `--target wgsl --plan` JSON plans without requiring host-unrolled JS loops [not-implemented: `emit_wgsl_plan_json` currently throws `RefuseError` whenever a target contains decision unknowns (`g.params`) or a `Scan` recurrence step]
- deduplicate shared scalar helper preambles across multi-target shader modules and validate balanced delimiters, non-aliasing read/write bindings, and dispatch limits before returning shader text
- memoize shared zero-argument top-level subgraphs across multi-channel lowering [not-implemented: deferred Stage 3 optimization in `THESIS.md`]

## interfaces

exposes:
- `compile_msl(graph, opts)` / `validate_msl_static(compiled)`
- `compile_cuda(graph, opts)` / `validate_cuda_static(compiled)` / `emit_targets_source(graphs, names, cuda, opts)`
- `compile_wgsl(graph, opts)` / `validate_wgsl_static(compiled)` / `emit_wgsl_targets_source(...)` / `emit_wgsl_plan_json(...)`

depends on:
- [tensor-ir-and-lowering](tensor-ir-and-lowering.md)

## invariants

- only `src/msl_codegen.cpp` emits Metal compute kernels, only `src/cuda_codegen.cpp` emits CUDA global kernels, and only `src/wgsl_codegen.cpp` emits WGSL compute entry points
- every runnable `.sel` program, local or in `sel/examples/files/`, passes static validation on all six emitted forms: Metal `f32` and `df64`, CUDA `f64`, `df64` and `f32`, WGSL `f32` (100 of 101 today; `rosetta.sel` only declares)
- an emitted program reads no entry in place of one outside its axis: `emit` refuses, naming the subscript, a program with one whose range depends on its unknowns or on named data, which whoever runs the kernels supplies. `v[floor(max(0, min(x, 2)))]` is accepted on an axis of 3; `v[mod(floor(x), 3)]` is not, for an `x` with no bounds [partial: a target that reads an earlier selection's solution is emitted with the starting value in its place, subscripts included]
- static validation bounds each kernel: at most 1,024 threads a threadgroup on Metal and CUDA; on WGSL at most 256 threads, 8 bindings and 65,535 workgroups a dimension
- a vendor compiler accepts what is emitted: `nvcc` compiles 12 programs in `f64`, `f32` and `df64` to PTX in CI (36 modules), and `naga` compiles the 5 local programs' WGSL in CI [partial: the rest of the gallery is checked statically only; `naga` last accepted all 97 gallery modules emitted for it when run by hand]
