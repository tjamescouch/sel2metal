# web-and-cli

exposes the native `sel2metal` command-line driver, 73-figure `:dark` comparison gallery and 33-case benchmark drivers, and the zero-backend browser wasm/webgpu es module and interactive repl.

## state

- CLI flags (`--data`, `--data-dir`, `--out`, `--backend`, `--target`, `--plan`, `--precision`, `--via`, `--seed`, `--diloco-dir`, `--worker`, `--unicode`, `--require-gpu`)
- browser ES module state (`web/sel2metal.mjs`): lazy-loaded `cpu-wasm-f64` and `webgpu-f32` WASM runtimes, versioned `Float64Array` input store, and virtual `files` byte table
- browser REPL session (`web/repl.html`): live definition store, math `unicodify` input toggle, tensor slicer/viewer, and layered `:panel` / `:add` / `:figure` / `:follow` / `:cloud` / `:levels` plotting canvas

## capabilities

- solve and print certified witnesses (`sel2metal run`), export `.npz` weights and optimizer checkpoints, emit standalone `.metal`/`.cu`/`.wgsl` shaders and WGSL JSON plans (`sel2metal emit`), dump forward and VJP SSA IR (`sel2metal ir`), with every constant it prints reading back as the same float64 and a longer table marked as not shown, format `.sel` source (`sel2metal parse [--unicode]`), and report compiled backends and visible GPUs (`sel2metal info`)
- render 73 side-by-side `:dark` comparison figures (`make gallery`) and 33 cold/warm benchmark tables (`make bench`) from `$SEL_REPO` with zero Python [partial: `make gallery` and `make bench` use macOS Metal and CoreGraphics and do not build on Linux]
- run `.sel` witnesses, read solved `Float64Array` tensors, inspect definition dependencies (`definitions(source)`), and emit WGSL shaders + JSON dispatch plans (`emit(source, target)`) inside a browser tab via `web/sel2metal.mjs`
- serve a zero-backend browser `.sel` REPL (`web/repl.html`) with live objective-vs-evaluation curves, tensor volume/image/histogram viewers, 2D/3D layered figure scripts, and 36 curated `sel` examples [partial: `:add fixed` layers are not rendered in the browser canvas, example tensors exceeding 400,000 floats are not auto-bound, 5 heavy 3D/PDE gallery items (`helium`, `maxwell`, `orbitals`, `trefoil`, `flow`) are omitted from the tab menu, and browser UI testing covers Chrome only]

## interfaces

exposes:
- CLI: `sel2metal run|emit|ir|parse|info` (`0` on success, `2` on `RefuseError`, `1` on runtime or usage error)
- ES module (`web/sel2metal.mjs`): `run(source, target, options)`, `values(i)`, `setData(named)`, `emit(source, target, options)`, `definitions(source)`, `webgpuMissing()`
- browser pages: `web/index.html`, `web/repl.html`, `web/webgpu-check.html`

depends on:
- [frontend-and-data](frontend-and-data.md)
- [tensor-ir-and-lowering](tensor-ir-and-lowering.md)
- [shader-codegen](shader-codegen.md)
- [runtimes-and-solvers](runtimes-and-solvers.md)

## invariants

- files under `src/` never touch browser DOM APIs; all DOM code lives in `web/*.mjs`
- `make WASM=1 web-check` verifies character-for-character equality between `web/sel2metal.mjs` and native CLI witness and WGSL/JSON plan outputs
- requesting `{ backend: "webgpu-f32" }` without `navigator.gpu`, WebAssembly JSPI (`WebAssembly.Suspending`), or `sel2metal-webgpu.mjs` returns `{ ok: false, refused: true, message }` naming the missing capability and never falls back silently to CPU
