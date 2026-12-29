# sel2metal

a closed native compiler and runtime that lowers selection calculus (`.sel`) programs through a ranked tensor ssa ir with analytical reverse-mode ad directly to standalone metal, cuda, and webgpu compute shaders plus cpu, unified-memory, and webassembly solvers.

## components

- [frontend-and-data](components/frontend-and-data.md) - utf-8 lexer, pratt parser, canonical ascii/unicode printers, and native `.npz`, `.safetensors`, text, csv, and image loaders
- [tensor-ir-and-lowering](components/tensor-ir-and-lowering.md) - shape discovery, chebyshev spectral bases, batch lifting, contraction fusion, and structured `Scan` lowering
- [autodiff](components/autodiff.md) - analytical tensor reverse-mode vjp, forward-mode jvp, `ScanBwd` bptt, and 16-bit integer rng-state splitting
- [shader-codegen](components/shader-codegen.md) - closed compute shader emitters for metal (`f32`/`df64`), cuda (`f64`/`df64`/`f32`/`cuda-tc`), and wgsl (`f32` + json dispatch plans)
- [runtimes-and-solvers](components/runtimes-and-solvers.md) - metal, cuda, webgpu, portable c++ cpu, and wasm execution engines and certified solvers
- [web-and-cli](components/web-and-cli.md) - native `sel2metal` cli, gallery/benchmark drivers, and zero-backend browser wasm/webgpu es module and repl

## behaviors

- [run-and-certify](behaviors/run-and-certify.md) - parses, lowers, differentiates, executes on the chosen hardware backend, and prints certified witnesses
- [emit-shaders](behaviors/emit-shaders.md) - lowers targets to pruned tensor ssa graphs and writes validated `.metal`, `.cu`, or `.wgsl` shaders and dispatch plans
- [verify-closed-and-conformance](behaviors/verify-closed-and-conformance.md) - enforces single-emitter closure, planted-bug falsifiability, and conformance/adversarial parity against `sel`

## constraints

see [constraints.md](constraints.md)
