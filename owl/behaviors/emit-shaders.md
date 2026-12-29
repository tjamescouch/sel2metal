# emit-shaders

compiles `.sel` targets to standalone `.metal`, `.cu`, or `.wgsl` compute shader source files and optional JSON dispatch plans without executing a solver loop.

## flow

1. caller invokes `sel2metal emit <file.sel> [target] [--target metal|cuda|wgsl] [--precision df64|f64|f32] [--plan plan.json] [-o out]` or browser `emit(source, target)`.
2. [frontend-and-data](../components/frontend-and-data.md) and [tensor-ir-and-lowering](../components/tensor-ir-and-lowering.md) parse and lower the requested target(s) against any companion or `--data` tensors; [autodiff](../components/autodiff.md) constructs `val_grad_graph` for selection targets.
3. [shader-codegen](../components/shader-codegen.md) resolves effective precision (defaulting to `df64` for `metal`, `f64` for `cuda`, and `f32` for `wgsl`), scopes kernel names (`t0`, `t1`, ...) when multiple graphs share one output file, emits the shared preamble once, and emits fused compute kernels for each graph.
4. [shader-codegen](../components/shader-codegen.md) runs `validate_msl_static`, `validate_cuda_static`, or `validate_wgsl_static` to verify balanced delimiters, contiguous buffer bindings (`<= 8` per WGSL kernel), and valid dispatch dimensions.
5. when `--plan plan.json` is requested with `--target wgsl` (or via browser `emit`), [shader-codegen](../components/shader-codegen.md) serializes buffer sizes, constant arrays, named host inputs, ordered kernel bindings, dispatch sizes, and output buffer indices to JSON.
6. [web-and-cli](../components/web-and-cli.md) writes the shader text (and optional plan JSON) to disk or stdout.

## failure modes

- `--precision f64` requested for `--target metal`, or `--precision f64`/`df64` requested for `--target wgsl`: throws `RefuseError` naming the unsupported precision for that shader language and exits with code `2`.
- `--plan` passed with `--target metal` or `--target cuda`: fails with runtime error stating `--plan` applies to `--target wgsl` only.
- `--plan` requested on a target with decision unknowns or a `Scan` recurrence: throws `RefuseError` explaining that `--plan` covers pure evaluated forward graphs while hosts step their own loops.
- static shader validation detects unbalanced braces, duplicate kernel names, or buffer bindings exceeding WebGPU limits: throws `std::runtime_error` and aborts before writing invalid shader output.
