# emit-shaders

lowers `.sel` targets to standalone `.metal`, `.cu`, or `.wgsl` compute shader modules and optional WGSL JSON dispatch plans without running a solver loop.

## flow

1. caller invokes `sel2metal emit <file.sel> [target] [--target metal|cuda|wgsl] [--precision df64|f64|f32] [--plan plan.json] [-o out]` or browser `emit(source, target)`.
2. [frontend-and-data](../components/frontend-and-data.md) and [tensor-ir-and-lowering](../components/tensor-ir-and-lowering.md) parse and lower the requested target(s) against companion or `--data` tensors; [autodiff](../components/autodiff.md) builds the value-and-gradient SSA graph for selection targets.
3. [shader-codegen](../components/shader-codegen.md) resolves target precision (`df64` default for `metal`, `f64` for `cuda`, `f32` for `wgsl`), scopes kernel prefixes (`t0`, `t1`, ...) across multi-target files, emits the shared scalar preamble once, and emits fused compute kernels.
4. [shader-codegen](../components/shader-codegen.md) runs static validation to check balanced delimiters, non-aliasing read/write bindings (`<= 8` per WGSL entry point), and dispatch grid bounds.
5. when `--plan plan.json` is passed with `--target wgsl` (or via browser `emit`), [shader-codegen](../components/shader-codegen.md) serializes buffer sizes, constant payloads, named host inputs, ordered kernel dispatches, and output shapes to JSON.
6. [web-and-cli](../components/web-and-cli.md) writes the shader source and optional JSON plan to disk or stdout.

## failure modes

- `--precision f64` requested for `--target metal`, or `--precision f64`/`df64` requested for `--target wgsl`: throws `RefuseError` naming the unsupported precision and exits `2`.
- `--plan` passed with `--target metal` or `--target cuda`: exits `1` stating `--plan` applies to `--target wgsl` only.
- `--plan` requested on a target containing decision unknowns or a `Scan` recurrence: throws `RefuseError` and exits `2` until native WGSL `--plan` recurrence and optimizer step serialization are implemented.
- static shader validation detects unbalanced delimiters, read/write buffer aliasing, or >8 WGSL bindings: aborts before writing shader output.
