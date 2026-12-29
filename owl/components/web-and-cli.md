# web-and-cli

exposes the native `sel2metal` command-line driver, 73-figure `:dark` comparison gallery and 33-case benchmark tools, and the zero-backend browser wasm/webgpu es module and interactive repl.

## state

- CLI flags (`--data`, `--data-dir`, `--out`, `--backend`, `--target`, `--plan`, `--precision`, `--via`, `--seed`, `--diloco-dir`, `--worker`, `--unicode`, `--require-gpu`)
- browser module state (`web/sel2metal.mjs`): lazy-loaded `sel2metal-wasm.mjs` (`cpu-wasm-f64`) and `sel2metal-webgpu.mjs` (`webgpu-f32`), versioned `setData` Float64Array store, and virtual `files` byte map
- browser REPL (`web/repl.html`, `web/repl.mjs`, `web/session.mjs`, `web/figure-script.mjs`): live definition session, `unicodify` math input transform, tensor slicer/viewer, and layered `:panel` / `:add` / `:figure` / `:follow` / `:cloud` / `:levels` scientific plotting engine

## capabilities

- execute and print certified witnesses (`sel2metal run`), write `.npz` outputs (including optimizer momentum/step state, narrowing ≥16M-parameter f32 checkpoints to float32), emit standalone `.metal`/`.cu`/`.wgsl` shaders and JSON plans (`sel2metal emit`), dump forward and VJP SSA IR (`sel2metal ir`), format `.sel` source (`sel2metal parse [--unicode]`), and report compiled capabilities and discovered GPUs (`sel2metal info`)
- generate 73 side-by-side `:dark` comparison figures (`make gallery`) and 33 cold/warm benchmark comparisons (`make bench`) directly from `$SEL_REPO` without duplicating `.sel` files [partial: `make gallery`, `make bench`, and the native 37-suite `make test` require macOS Metal/CoreGraphics and do not build on Linux]
- run `.sel` witnesses, read solved `Float64Array` outputs, inspect top-level definition dependencies (`definitions(source)`), and compile WGSL shaders + JSON dispatch plans (`emit(source, target)`) directly inside a browser tab via `web/sel2metal.mjs`
- provide an interactive in-browser `.sel` REPL (`web/repl.html`) with live objective-vs-evaluations progress curves, tensor volume/image/histogram viewers, 2D/3D layered figure scripts, and 36 curated `sel` examples [partial: `fixed` figure-script layers are not drawn yet (flagged in the figure UI), exported `sellab` example data tensors exceeding 400,000 numbers are not auto-bound, 5 compute-heavy gallery examples (`helium`, `maxwell`, `orbitals`, `trefoil`, `flow`) are omitted from the browser menu due to tab runtime budgets, and browser pages have only been tested in Chrome — not Firefox or Safari]

## interfaces

exposes:
- CLI: `sel2metal run|emit|ir|parse|info` (exit code `0` on success, `2` on `RefuseError`, `1` on runtime/usage error)
- ES module (`web/sel2metal.mjs`): `run(source, target, options)`, `values(i)`, `setData(named)`, `emit(source, target, options)`, `definitions(source)`, `webgpuMissing()`
- Browser apps: `web/index.html`, `web/repl.html`, `web/webgpu-check.html`

depends on:
- [frontend-and-data](frontend-and-data.md)
- [tensor-ir-and-lowering](tensor-ir-and-lowering.md)
- [shader-codegen](shader-codegen.md)
- [runtimes-and-solvers](runtimes-and-solvers.md)

## invariants

- nothing under `src/` touches browser DOM APIs; DOM interaction is isolated to `web/*.mjs`
- `make WASM=1 web-check` verifies that `web/sel2metal.mjs` reproduces native CLI witness output and WGSL/JSON plan output character for character
- requesting `{ backend: "webgpu-f32" }` in a browser lacking `navigator.gpu`, `WebAssembly.Suspending` (JSPI), or `sel2metal-webgpu.mjs` returns `{ ok: false, refused: true, message }` naming what is missing and never falls back silently to CPU
