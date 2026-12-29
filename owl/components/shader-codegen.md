# shader-codegen

emits standalone, statically validated compute shaders and kernel dispatch plans from ranked tensor ssa graphs for apple metal, nvidia cuda, and webgpu wgsl.

## state

- `CodegenOptions`: target `Precision` (`F32`, `DF64`, `F64`), `fuse_elementwise`, `lane_scans`, `reuse_buffers`, `use_simdgroup_matmul`, `use_cuda_tensor_cores`, and multi-graph `kernel_scope`
- `MetalGraphPlan` / `CudaGraphPlan` scheduling buffer allocations (with disjoint live-range physical buffer reuse), `Kernel` dispatches, and `Scan` / `ScanBwd` loops

## capabilities

- emit Metal Shading Language (`.metal`) in native `f32` and Knuth-`two_sum` + hardware-`fma()` double-float (`df64`, ~48-bit mantissa), including elementwise DAG fusion, independent-lane `Scan` fusion, `simdgroup_matrix` / 16x16 shared-memory tiled GEMM & BatchedMatMul, 256-thread reductions, race-free `ScatterAdd`, and live-range buffer arena reuse (refusing `f64` on Metal by name)
- emit CUDA C++ (`.cu`) in `f64`, `df64`, `f32`, and block-exponent-scaled inline-PTX Tensor Core `wmma` (`cuda-tc`), including elementwise fusion, 64x64 and 32x32 zero-bank-conflict register-tiled GEMM & BatchedMatMul, warp-shuffled reductions/softmax, warp-compacted `ScatterAdd`, and fused multi-tensor `AdamW`/gradient-clipping kernels
- emit WebGPU Shading Language (`.wgsl`) in `f32`, automatically splitting fused elementwise chains so no compute entry point binds more than `kWgslMaxBindings = 8` storage buffers (7 read-only inputs + 1 `read_write` output), and implementing C-compatible negative-base integer `pow`, floored `mod`, `erf`, and near-zero `log1p`/`expm1` series (refusing `f64` and `df64` by name)
- emit standalone JSON kernel dispatch plans (`--target wgsl --plan plan.json`) for evaluated forward targets [partial: targets containing unknowns to solve for or `Scan` recurrences are refused by `--plan` because the host drives its own time loop]
- deduplicate shared preamble helpers across multi-target shader files while scoping per-target kernel names (`t0`, `t1`, ...) and running static syntax/binding/dispatch validation on every emitted module
- memoize shared top-level zero-argument subgraphs across multi-channel lowering [not-implemented: open Stage 3 roadmap item in `THESIS.md`]

## interfaces

exposes:
- `compile_msl(graph, opts)` / `validate_msl_static(compiled)`
- `compile_cuda(graph, opts)` / `validate_cuda_static(compiled)` / `emit_targets_source(graphs, names, cuda, opts)`
- `compile_wgsl(graph, opts)` / `validate_wgsl_static(compiled)` / `emit_wgsl_targets_source(...)` / `emit_wgsl_plan_json(...)`

depends on:
- [tensor-ir-and-lowering](tensor-ir-and-lowering.md)

## invariants

- only `src/msl_codegen.cpp` emits Metal compute entry points, only `src/cuda_codegen.cpp` emits CUDA global entry points, and only `src/wgsl_codegen.cpp` emits WGSL compute entry points
- `compile_msl` (`f32` and `df64`) compiles and validates all 94 runnable `.sel` programs in `examples/`, and `naga` validates emitted WGSL across 97 of 98 `sel` gallery programs (`xray.sel` is refused before codegen on every target)
