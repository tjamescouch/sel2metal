# sel2metal — Technical Reference

Complete compiler internals, backend build guides (`Metal`, `CUDA`, `WebGPU`, `Portable Linux CPU`, `WebAssembly`, and in-browser REPL), conformance/adversarial parity notes, and architecture index. See [`../README.md`](../README.md) for the quickstart and gallery overview, and [`../owl/product.md`](../owl/product.md) for the declarative specification.

Links only macOS system frameworks (`Foundation`, `Metal`, `Accelerate`, `ImageIO`, `CoreGraphics`, `CoreText`) and `libz` on macOS.

---

## Why `df64` + Native Tensor SSA?

1. **No Python or graph-framework runtime**: `sel2metal` parses the full `sel`
   surface language (ASCII and Unicode), discovers unknown parameter shapes
   (`?w`), discretizes function-space unknowns (`@[u: R -> R]`, `disc u: cheb(N)`)
   into Chebyshev polynomial bases, lifts indexed definitions and expectations
   (`E[...]`, `int[...]`, `map`) into batched tensor ops, fuses multi-axis
   Einstein contractions into BLAS/Metal `MatMul` and `BatchedMatMul`, preserves
   1D tensor-product separability across scalar derivatives via forward-mode JVP
   (`build_jvp`), lowers single and mutually coupled recurrences (`x[t] = ... x[t - k]`)
   to structured `Scan` ops, and differentiates the 51-op Ranked Tensor SSA IR
   analytically via reverse-mode AD (`build_vjp` + `ScanBwd` BPTT).
2. **Bridging Apple GPU `fp64` with hardware-FMA `df64`**: Apple GPUs lack
   native `fp64` ALUs, which causes second-order, constrained, and quasi-Newton
   solvers (`lbfgs`, `newton`, Augmented Lagrangian + KKT Newton polish) to
   stall around `~1e-4` gradient norms in `float32`. `src/msl_codegen.cpp` — the
   sole `.metal` emitter in the repository, enforced by `scripts/check_closed.sh`
   — emits both:
   - `--precision f32`: native `float` shaders for high-throughput first-order
     training (`adam`, `sgd`), and
   - `--precision df64`: Knuth `two_sum` + hardware `fma()` double-float
     (`struct df64 { float hi; float lo; }`, ~48-bit mantissa, compiled with
     safe IEEE math) shaders so smooth `lbfgs`, `newton`, and constrained solves
     converge to `< 1e-10` directly on the GPU.

---

## `sel`'s Additions of 21 Dec 2026

- **A domain in a function's type**: `u: 0..L -> R`, `u: (0..1, 0..2) -> R`.
  It parses, prints and reads back, and it is the unknown's domain; with none
  written the domain is read off the integrals, as before.
- **`via root`** (`root`, `root(n)`): solves the equality constraints with
  nothing to minimise, by damped Gauss-Newton with an SVD least-squares step,
  on the host in float64. It reports `root` or `not a root` and says why in a
  note (not isolated; the closest point; stopped early), in sel's words. It
  refuses a non-constant objective and inequalities by name. A selection
  solved `via root` inside another selection is refused, as every constrained
  inner selection is.
- **`acos`, `asin`** in the prelude.
- A boundary condition is sampled over the axis its name is written on
  (`u(0, y) = 0` over y's range), as in sel.
- A short recurrence (64 steps or fewer) inside a derivative is written out
  step by step, so a second derivative through it works; `convection/rolls.sel`
  needs this.

---

## Held to `sel`'s Conformance and Adversarial Suites

`sel` publishes [`conformance/suite.json`](https://github.com/tjamescouch/sel/tree/main/conformance)
and [`adversarial/suite.json`](https://github.com/tjamescouch/sel/tree/main/adversarial):
small programs, each with what must be true of it (a value within a tolerance,
a verdict, a refusal, a syntax error). `make test` runs both suites through
this compiler on the CPU reference, after the unit tests; `make conformance
ONLY=root/` or `make adversarial ONLY=infeasible` runs matching cases. On the
conformance suite, the three gaps are in
[`tests/conformance_gaps.txt`](../tests/conformance_gaps.txt), each refused by
name (`sort`, `logdet`, and a selection through a `via root`). On the 34
adversarial programs, 33 match sel's expectations and the one entry in
[`tests/adversarial_gaps.txt`](../tests/adversarial_gaps.txt) is `long-chain`,
where sel's `via lbfgs` hits its iteration limit while sel2metal recognises the
quadratic and solves it by conjugate gradients. A case that fails and is not on
its list fails the build, and so does a listed case that starts passing.

**On the float32 backends.** `make conformance BACKEND=metal-f32` and
`make WEBGPU=1 DAWN=<dir> conformance BACKEND=webgpu-f32` run the same 110
cases on that backend. A number is held to 1e-5 of its size where the suite
asks for more than float32 carries (most ask for 1e-9 or tighter); a verdict
is held as written. Every number agrees on both. What differs is the verdict
on two cases (three on Metal), where the value is right and the float32 solve
stops short of the test for `stationary`: they are listed with the reason in
[`tests/conformance_gaps_webgpu-f32.txt`](../tests/conformance_gaps_webgpu-f32.txt)
and [`tests/conformance_gaps_metal-f32.txt`](../tests/conformance_gaps_metal-f32.txt).
The adversarial suite is not held on float32: 12 of its 34 programs differ
there, and they have not been gone through.

---

## Build & Verify

Requires macOS with Xcode Command Line Tools (`clang++` with C++20, `Metal.framework`, `Accelerate.framework`) for Metal execution; see [Without a Mac](#without-a-mac-linux-cpu-reference-portable1-and-nvidia-cuda-cuda1) below for Linux CPU builds.

```sh
make -j8
SEL2METAL_REQUIRE_GPU=1 make -j8 test   # runs check-closed + the native test suites + conformance
```

### Benchmarking the GPU Alone: `FORCE_GPU_COMPUTATION`

An ordinary build chooses a backend for each graph: small ones run on the CPU
(Accelerate, float64) because a GPU dispatch costs more than they do, and the
gallery sends a few named examples there too. That is the right default and
the wrong thing to benchmark a GPU with. A build made with
`-DFORCE_GPU_COMPUTATION` has no route to the CPU:

```sh
make FORCE_GPU=1 test     # the flag's own test
make FORCE_GPU=1 bench    # writes examples-gpu/, never examples/
make FORCE_GPU=1 gallery
```

- `auto` always resolves to Metal double-float; `--backend metal-f32` still
  selects float32.
- `--backend cpu`, or a machine with no GPU, is an error, not a fallback.
- It builds into `build-gpu/`, so the two builds do not share objects.
- What still runs on the host in any build: the solver's own loop, its dense
  linear algebra (LAPACK: Newton and KKT solves, eigenproblems), and the
  compiler's evaluation of constants. The flag covers every evaluation of a
  program's graph: objective, gradient, constraints and forward values.
- The rest of the test suite asks for the CPU reference by name, so it runs
  in the ordinary build only.

`make data` (invoked automatically by `make test`, `make bench`, and
`make gallery`) builds and runs `tools/gen_example_data.mm` to deterministically
synthesize all gitignored `.npz`, text, and PNG example fixtures into
`build/sel_data/` using `CoreGraphics` + `ImageIO` + `libz` with zero Python.

### Without a Mac: Linux CPU Reference (`PORTABLE=1`) and NVIDIA CUDA (`CUDA=1`)

`make PORTABLE=1` builds the same sources with no Apple framework in them, and
it is the default on Linux. Without `CUDA=1`, what you get is the CPU reference
backend: the whole language, every solver and the witness, in float64.

With an NVIDIA GPU and the CUDA toolkit (`libcuda` + `libnvrtc`), `make CUDA=1`
compiles and links the closed C++20 NVRTC + CUDA Driver API runtime
(`src/cuda_runtime.cpp`), enabling live GPU execution across `--backend cuda-f64`
(native IEEE-754 `double`), `--backend cuda-df64` (hardware-FMA double-float),
`--backend cuda-f32` (64x64/32x32 register-tiled IEEE-754 `float`), and
`--backend cuda-tc` (block-exponent-scaled inline-PTX Tensor Core `wmma`
FP16->FP32 accumulate with FP32 master state), including live-range buffer arena
reuse and zero-stall pre-staged multi-tensor `adam`/`sgd` updates:

```sh
sudo apt-get install -y libopenblas-dev liblapack-dev zlib1g-dev

# CPU-only portable build & verification
SEL_REPO=/path/to/sel make -j4 portable-check
./build-portable/sel2metal run program.sel

# NVIDIA CUDA GPU build & live hardware verification (f64 + df64 + f32)
SEL_REPO=/path/to/sel SEL2METAL_REQUIRE_GPU=1 make CUDA=1 -j4 cuda-test
./build-cuda/sel2metal run program.sel --backend cuda-f64
./build-cuda/sel2metal run program.sel --backend cuda-f32
./build-cuda/sel2metal run program.sel --backend cuda-tc
```

- Metal is a stub that reports no GPU (`src/metal_stub.cpp`); asking for
  `--backend metal-f32` or `metal-df64` is refused. `emit` still writes the
  shaders.
- `Accelerate` and `dispatch` are the stand-ins in `portable/`: BLAS and
  LAPACK come from OpenBLAS, and the elementwise loops the Mac build splits
  across cores run on one thread, so it is slower than the Mac's CPU
  reference.
- The witness names the BLAS: `backend: "cpu-openblas-f64"`.
- `images(...)` is refused: image files are decoded by Apple's ImageIO.
- Answers are not bit-for-bit a Mac's: the compiler, the maths library and
  the BLAS differ. Over the fuzzer's 200 programs the objectives agree to
  1.5e-9; where a problem has a flat set of minima (the bilinear families),
  the two builds can stop at different points of it.
- `make test` runs the native unit suites and sel's conformance suites on the
  CPU reference. `make data`, the gallery and the benchmark need macOS
  CoreGraphics and stay Mac only; on Linux `make data` is a no-op.

CI builds this on Ubuntu and runs sel's conformance suite and the witness
fuzzer on it. On a Mac, `make PORTABLE=1 portable-check` checks the same
sources against Accelerate.

### In WebAssembly: `WASM=1` (`cpu-wasm-f64`)

`make WASM=1` compiles the portable build to WebAssembly with Emscripten
(`em++` on the `PATH`; CI pins 7.0.5). It is the CPU reference in float64 and
nothing else, run under Node:

```sh
make WASM=1 EIGEN=/usr/include/eigen3 -j4          # build-wasm/sel2metal.js
node build-wasm/sel2metal.js run examples/ols.sel   # backend: "cpu-wasm-f64"
SEL_REPO=<sel> make WASM=1 portable-check           # conformance, adversarial, fuzzer
```

- **Held to the same suites as the Linux build**: sel's conformance suite
  (110 cases, 107 pass, 3 known gaps, 0 wrong) and its adversarial suite (34
  cases, 33 pass, 1 known gap, 0 wrong), the counts the native build gives.
- **No LAPACK.** There is no Fortran compiler for WebAssembly. OpenBLAS built
  without Fortran was tried first and its module does not load: converted
  LAPACK routines call each other with result types that disagree, which a
  native linker lets pass and WebAssembly refuses. The nine routines the
  reference calls are `portable/wasm/lapack_eigen.cpp`, on Eigen's headers
  (3.4.0), behind LAPACK's names. They agree with LAPACK to rounding, not bit
  for bit.
- **The fuzzer's 200 outcomes are the Linux build's, case for case**, and
  where both certify an answer the objectives agree to 1.0e-9. CI compares
  the two on every run. Against a Mac's portable build 3 of 200 differ
  (`bilin` seed 1, `pad` seeds 5 and 17), the same three the Linux build
  differs on: a bilinear problem with bounds where the augmented-Lagrangian
  solve stops about 3e-5 outside a bound on one and inside it on the other.
  Each build refuses the ones it gets wrong; none certifies a wrong answer.
- **A planted fault is caught**: `make WASM=1 PLANT=1 conformance` makes every
  matrix product a thousandth too large, and the suite reports 20 wrong.
- **Limits.** One thread, so slower than the native reference. Memory is
  capped at 4 GB. `exp`, `log` and the rest come from Emscripten's libm, so
  last-bit differences from Accelerate and glibc are expected. `--backend
  metal-*` and `cuda-*` are refused by name.

### In a Browser

`make WASM=1 web` builds the same reference as a module a page can import,
`web/sel2metal-wasm.mjs`, with no file system and no command line.
[`web/sel2metal.mjs`](../web/sel2metal.mjs) is its JavaScript side:

```js
import { run, values } from "./sel2metal.mjs";
const witness = JSON.parse(await run(source, "red, green, blue"));
const red = await values(0);   // Float64Array
```

`run(source, target, options)` gives the witness as a JSON string: for each
target its status, backend, solver, objective and the text the command line
prints. `values(i)` copies out the i-th result's numbers.

**Compiling in the page.** The same module compiles, as well as runs:

```js
import { setData, emit, definitions } from "./sel2metal.mjs";
setData({ q: { shape: [2, nx, ny, 1], values: q0 }, nx: 192 });   // what --data gives
const { wgsl, plan } = await emit(source, "next");   // emit --target wgsl --plan, in the tab
const { definitions: defs } = await definitions(source);  // [{name, function, params, uses}]
```

- `emit` gives what `emit --target wgsl --plan` writes, without a file: the
  page creates the shader module and runs the kernels in the plan's order on
  its own WebGPU device, so nothing of sel2metal runs per step.
  `make WASM=1 web-check` compares the module's WGSL and plan with the
  command line's, character for character (three programs; most of
  `examples/` are selections, which the command line does not emit).
- `setData` is the program's data, for `run` as for `emit`: named float64
  arrays with their shapes, kept until replaced, cleared with `setData({})`.
- `definitions` reads the program without running it: each top-level
  definition, whether it is a function, and the free names it uses, so a page
  can tell what depends on what (for instance, which tables do not depend on
  a state and can be computed once).

[`web/index.html`](../web/index.html) is a demo page: a program on the left,
its picture and witness on the right, solved in the tab. To see it,

```sh
make WASM=1 web-check        # builds the module, checks it, writes web/expected.json
cd web && python3 -m http.server 8000     # then open http://localhost:8000
```

- **The module says what the command line says**: `make WASM=1 web-check`
  runs every program in `examples/` both ways and compares the printed
  witnesses character for character. CI runs it.
- **The page gives Node's numbers, bit for bit.** It prints a fingerprint of
  its results beside the one `web-check` recorded under Node. Seen to match
  in Chrome for the thin film (three 512 by 512 pictures, 2.4 s). Firefox and
  Safari have not been tried.
- **No files.** `text`, `csv`, `npz` and `images` are refused: a page has no
  disk. The thin film, least squares and k-means need none.
- **Licences.** sel2metal's source is MIT and holds no third-party code, but
  the compiled module contains Eigen (MPL-2.0, and only its MPL-2.0 files:
  the build sets `EIGEN_MPL2_ONLY`), Emscripten's runtime, musl, LLVM's C++
  library and zlib. [`web/THIRD-PARTY-NOTICES.md`](../web/THIRD-PARTY-NOTICES.md)
  is published beside it.
- Nothing under `src/` knows about a page; the document is touched only by
  `web/page.mjs`.

**A REPL.** [`web/repl.html`](../web/repl.html) is sel at a prompt, solved in
the tab: type a definition and press Enter, and it joins a session that
later entries can use. An expression alone is evaluated; a name defined
again replaces its entry; an entry that fails is not kept.

- **Every tensor can be looked at.** Each value and each solved unknown is
  listed beside the transcript and opens in a viewer: a line, a picture with
  a window to drag, three cuts through a volume, a histogram, or the
  numbers. `:plot f(x) ; x=0..1` samples an expression, two ranges give a
  field, and `:scatter`, `:hist` and `:rgb` do what they say. Three
  pictures named `red`, `green` and `blue` are shown as one.
- **It writes in the cheat sheet's symbols.** With `unicodify` ticked,
  `@[` becomes `argmin[` as you type, `+[` becomes `∑[`, `R` after a colon
  `ℝ`, `pi` `π`, and so on: the spellings sel's lexer already takes, so the
  program is the same one. A spelling changes when it is finished, never
  under the caret, Backspace straight after takes the change back, and
  strings and comments are left alone.
- **A picture a layer at a time.** `:panel`, `:add` and `:figure` are
  sellab's figure language: `:add curve f(x) ; x=0..1 ; dashed, as a name`,
  and likewise `fill`, `path`, `points`, `bars`, `image`, `lines`
  (contours) and `stream` (drawn as arrows), with its options (`cmap`,
  `color`, `size`, `xlim`, `equal`, `bare`, `logx`, ...). Each layer is
  sampled by the solver from the answer as it stands, so a selection named
  between two layers, or a constant rebound, compares two answers; the
  layers of a figure are otherwise run together, each selection solved
  once. A name from a selection's `where` can be drawn directly. An
  example can carry such a script (`script` in `examples.json`): it is
  put in the box under the program, to be changed like the program.
  `:add follow fit a=0..4 (9) plot expr` (and `:follow`) solves a
  selection again at each value of a constant and draws what was read at
  each; unlike sellab, each solve starts where the program says, not
  from the solve before. `surface` (a height over two ranges, or
  `[x, y, z]` of two parameters), `floor`, `zero` (where a function of
  three variables vanishes) and paths or points of three coordinates
  make a panel with depth: `view=elevation/azimuth`, `zoom`, and drag to
  turn it. `:data name=selection.unknown` binds a solved unknown to a
  name the layers can read (a name the example's export already bound is
  left as it is, and the figure says so). `:cloud f, g` draws each solved function of three variables as the
  points where it is large, coloured by its sign (`:add cloud expr ;
  x=.., y=.., z=..` for any expression). `:add levels fit` draws every level of a selection solved
  via eigen. `fixed` layers are not drawn yet, and the figure
  says so.
- **An example's data.** Many of sel's examples read names their Python
  driver supplies (a sinogram, a point cloud, a size). Where an entry of
  `examples.json` has `data`, the page reads the `index.json` sellab
  exported there and binds each `data.<name>` the program does not define
  as a sel literal before it runs (`web/data.mjs`), and says which. The
  export is float32, so those numbers are that exact; a tensor of more
  than 400000 numbers is not bound.
- **An example's files.** A program may read a file by name
  (`text("markov2.txt")`). The module has no disk, so `run()` takes
  `files: {name: Uint8Array}` and puts them where the program looks; the
  page fetches the ones an entry of `examples.json` lists under `files`.
- **A solve says what it is doing.** While a selection runs, the page shows
  its objective against the count of evaluations, redrawn as it goes, and
  each target's answer appears when that target finishes, not when the
  program does. Stop ends the run.
- **Examples carry a time.** The menu holds 36 of sel's examples, unchanged
  (`web/check.mjs` compares them with sel's), each with the seconds it took
  on the CPU module on an M3 Ultra, one run each; the menu is in
  alphabetical order, those of five seconds or more are marked long, and
  the elapsed time is shown against that figure. The examples left out need what a browser does not have (a
  file to read, or names a Python driver supplies) or did not finish in
  the time they were given here: 40 seconds for `helium`, `maxwell`,
  `orbitals` and `trefoil`, seven minutes for `flow`.

**On the page's GPU.** `make WASM=1 WEBGPU=1 web` builds a second module,
`web/sel2metal-webgpu.mjs`, with the `webgpu-f32` backend: the same runtime
as the native one, on the browser's own WebGPU through Emscripten's port of
Dawn's `webgpu.h` (em++ fetches it, 134 KB, pinned by the Emscripten
release).

```js
const onGpu = JSON.parse(await run(source, "", { backend: "webgpu-f32" }));
```

- **Never a silent CPU run.** The CPU module stays as it was and is the
  default. Asked for `webgpu-f32`, the wrapper loads the second module only
  if the browser has WebGPU and WebAssembly JSPI (the solver waits on the
  device, and JSPI is what lets WebAssembly wait); otherwise the answer is a
  refusal that says which is missing. The demo page has a backend menu.
- **Checked in a browser, by a page.** Node has no WebGPU, so
  [`web/webgpu-check.html`](../web/webgpu-check.html) is the check: it runs
  eight programs on the CPU module and on `webgpu-f32` in the same page and
  compares the numbers to 1e-4 of their size. In Chrome on an M3 Ultra it
  says PASS, 786,516 numbers compared (the thin film's three pictures are
  786,432 of them), and with a fault planted in the recurrence loop it says
  FAIL and names the program. **CI does not run this page**: it builds the
  module and checks under Node that it loads, that its CPU path gives the
  CPU module's witness, and that without a GPU it fails by name.
- **Not tried:** Firefox, Safari (which has no JSPI), any GPU but this one,
  and a program large enough to matter. The thin film took 0.07 to 0.65 s on
  the GPU against 0.84 to 3.2 s on the CPU in the same page; that is two
  runs, not a benchmark.

### WebGPU: `webgpu-f32` (`WEBGPU=1`)

`sel2metal emit <file.sel> --target wgsl` writes WGSL compute shaders in
float32, one module with one entry point a kernel, in every build.

With `--plan plan.json` it also writes the order to run them in, for a page that
drives them itself: each target's buffers (`input` for data the page supplies by
name, `values` for a constant), its kernels with their bindings and dispatch
sizes, and its outputs. A target with unknowns or a recurrence is refused.

`emit`, for every `--target`, refuses a subscript it cannot keep inside its axis:
one that follows the unknowns or the named data, such as `v[idx[i]]` with `idx`
from `--data`, since the kernels carry no check. Keep it in range in the program,
as `v[floor(max(0, min(idx[i], n - 1)))]` does.

`make WEBGPU=1 DAWN=<dir>` adds a backend that runs them: `--backend
webgpu-f32`, through [Dawn](https://github.com/google/dawn), the WebGPU
implementation in Chrome. `DAWN` is an unpacked Dawn release (CI pins
`v20261223.164059`); nothing of Dawn is in this repository. It builds into
`build-webgpu/`. `auto` never chooses this backend: it is asked for by name.

```sh
make WEBGPU=1 DAWN=$HOME/dawn -j8
./build-webgpu/sel2metal run examples/ols.sel --backend webgpu-f32
#   ... backend: "webgpu-f32 (Apple M3 Ultra, Metal)"
```

- **Held to the CPU reference, operation by operation**:
  `make WEBGPU=1 DAWN=<dir> test` runs every operation the emitter writes on
  the device and compares 2,950 values with the float64 reference, to 2e-5
  relative (5e-5 for reductions and products, 2e-4 for an 80-step chain),
  fused and a kernel a node. Included are the cases where WGSL and C differ:
  a negative base to a whole power, the modulus of a negative, an index
  counted from the end, `log1p` and `expm1` of 1e-6 (to 1e-5 relative), and
  a tensor of 4.3 million elements, more than one dispatch row holds.
- **On the examples it tracks `metal-f32`**: `kmeans.sel` gives the same
  objective, iteration for iteration (0.0599999651, 38 iterations);
  `mlp_xor.sel` 0.34685063 against 0.34685060; `ols.sel` matches the CPU's
  answer to 6 digits.
- **Recurrences run**, forward and back: the runtime unrolls the step's
  kernels in one command buffer, as the CUDA runtime does. The suite
  compares the value and the gradient with the CPU reference for a
  recurrence one step back and one two steps back with a data sequence and
  two captured unknowns. `recurrence.sel` gives `metal-f32`'s objective
  (0.296404421).
- **A tensor is one buffer**, so its size is limited by the device: the
  runtime asks for the adapter's largest (4 GB on this Mac, against
  WebGPU's default of 128 MB) and refuses a larger tensor with both sizes.
  sel's `turing` example has a 438 MB tensor: the default limit rejects
  it, and with the adapter's it runs, to an objective of 2.0e-11 where
  the float64 CPU reaches 0, and reports `not converged`.
- **No device-resident optimiser yet**: `adam` and `sgd` steps go through
  the host each step, so this backend is slower than `metal-f32` on training
  loops. Nothing has been timed.
- **Only on this Mac's GPU so far** (Dawn on Metal, M3 Ultra). Not run on
  Linux, on a software adapter, or in a browser.
- **A build without `WEBGPU=1`** refuses `--backend webgpu-f32` by name.

What the emitter does:

- **Every operation is emitted**: elementwise operations (fused into their
  reader, as on Metal and CUDA), reductions, softmax, matrix and batched
  matrix products, slice, concatenation, gather, scatter-add, one-hot and
  argmax. A recurrence is emitted as its step's kernels and a plan for the
  runtime to run them once a step, as on CUDA.
- **Float32 only.** WGSL has no float64; `--precision f64` and `df64` are
  refused.
- **Eight buffers a kernel.** A WebGPU shader may bind 8 storage buffers
  unless the device offers more. Where CUDA fuses an expression into one
  kernel that reads 14, the WGSL emitter splits it so that none reads more
  than 7 and writes 1.
- **Checked by a WGSL compiler**: `make check-wgsl` emits the examples and
  runs [naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga) over each
  module (`cargo install naga-cli`; CI pins 27.0.0). Given sel's example
  programs too (`sh scripts/check_wgsl_compile.sh <files>`), 97 of 98 emit
  and naga accepts all 97; the other, `xray.sel`, is refused before any
  emitter sees it, on every target, because the `xray.npz` beside it has no
  `Ev`; given data that has it, every target emits it. The test suite checks
  the structure without one: an entry point a step, bindings numbered from
  0 with one writable output, dispatch sizes within WebGPU's defaults.
- **Where WGSL has no equivalent of the C**: a maximum starts from the first
  element (no infinity literal), "finite" is `|a| <= 3.4028234e38`, `erf` is
  written out, `log1p` and `expm1` are their series near zero, and `pow` of
  a negative base with a whole exponent is computed from the positive one.
  The usual one-line correction for `log1p` was tried first and failed the
  test above: Metal's shader compiler simplifies it away.

---

## [`examples/`](../examples/README.md): Side-by-Side Visual & Performance Comparison vs `sel`

Modeled after `sellab/examples`, [`examples/README.md`](../examples/README.md)
imports all **73 gallery examples** and **33 benchmark cases** live and
read-only from `$SEL_REPO` (auto-discovered from `SEL_REPO` or sibling
`../selection-calculus/sel` / `../sel`) so no copied `.sel` files ever drift
stale:

```sh
# 1. Run all 33 benchmark cases (cold + warm) against sel's published Apple M3 Ultra
#    timings ($SEL_REPO/examples/files/benchmark/results.json) without invoking Python sel
make bench

# 2. Solve and render all 73 :dark comparison figures + examples/README.md
make gallery
```

- [`examples/README.md`](../examples/README.md): embeds the 33-case performance
  comparison against `sel`, the alphabetical 6-column thumbnail grid, and all
  73 side-by-side `| sel, by hand | sel2metal |` visual comparisons with math,
  certified witnesses, and collapsible live-imported `.sel` programs.
- [`examples/files/benchmark/README.md`](../examples/files/benchmark/README.md) &
  [`examples/benchmark.json`](../examples/benchmark.json): full cold/warm timing
  tables, where each side ran, and whether the answers agree. The counts
  are on those pages, generated; this file does not repeat them.
- `examples/files/<name>/<name>.png` & `examples/files/<name>/README.md`:
  per-example pure-black `:dark` scientific renders and witness pages (zero
  duplicated `.sel` files).

---

## CLI Usage

```sh
# Solve optimization targets and print certified stationarity witnesses
./build/sel2metal run examples/ols.sel
./build/sel2metal run examples/recurrence.sel
./build/sel2metal run ../selection-calculus/sel/examples/files/curves/catenary.sel
./build/sel2metal run ../selection-calculus/sel/examples/files/schrodinger/schrodinger.sel
./build/sel2metal run examples/attn.sel attn --out build/attn_out.npz

# Emit standalone Metal (.metal), CUDA (.cu), or WGSL (.wgsl) compute shaders
./build/sel2metal emit examples/ols.sel w_ols --target metal --precision df64 -o build/ols_df64.metal
./build/sel2metal emit examples/ols.sel w_ols --target cuda --precision f64 -o build/ols_f64.cu
./build/sel2metal emit examples/attn.sel attn --target cuda --precision f32 -o build/attn_f32.cu
./build/sel2metal emit examples/ols.sel w_ols --target wgsl --plan build/ols_plan.json -o build/ols.wgsl

# Inspect pruned Ranked Tensor SSA IR (forward + analytical VJP backward graph)
./build/sel2metal ir examples/ols.sel w_ols

# Canonical minimal-parenthesis formatter (ASCII or Unicode)
./build/sel2metal parse examples/kmeans.sel --unicode
```

---

## Architecture

| Component | Files | Role |
| :--- | :--- | :--- |
| **Front-end** | `src/ast.hpp`, `src/lexer.*`, `src/parser.*`, `src/printer.*`, `src/prelude.hpp` | UTF-8 lexer, glue-sensitive Pratt parser, AST equality, ASCII/Unicode printers (100% AST round-trip across all 5 local + 90 live-imported `sel` files). |
| **Archive & Data I/O** | `src/npz.*`, `src/data_loader.*`, `tools/gen_example_data.mm` | Zero-Python `.npy`/`.npz` & `.safetensors` reader/writer (`libz`), `$SEL_REPO` auto-discovery, native `text`/`corpus`/`windows`/`csv` loaders, `ImageIO` + `CoreGraphics` `images` loader & synthetic fixture generator. |
| **Tensor SSA & Lowering** | `src/ir.hpp`, `src/ir_ops.hpp`, `src/lower.*` | Multi-pass `?param` shape discovery, Chebyshev `disc` bases (1D/2D/3D + exact spectral derivatives), `vmap` batch-axis lifting, multi-axis `MatMul`/`BatchedMatMul` contraction fusion, Gauss-Legendre quadrature (`quad N`, default 64 points on a 1-D integral, 32 on 2-D, 20 on 3-D and above; sel's multi-D default is 32), transitive outer-thunk capture across `Scan` recurrences, and unrolled inner bilevel solves. There is no re-quadrature check: a solve whose integrand is unresolved on the Gauss nodes can still report a finite objective. |
| **Analytical AD (VJP + JVP)** | `src/autodiff.*` | Tensor-level reverse-mode VJP across all 51 IR ops, 1D-separability-preserving forward-mode `build_jvp` for scalar derivatives, `ScanBwd` BPTT across arbitrary lag $K$, unified Augmented-Lagrangian & equality-Jacobian VJP graphs, dead-node pruning, and alias-safe constant folding. |
| **MSL Codegen** | `src/msl_codegen.*` | Sole closed `.metal` emitter (`f32` and `df64`), 16x16 shared-memory tiled GEMM & Batched GEMM, 256-thread parallel reductions, race-free `ScatterAdd`, and on-GPU `Scan`/`ScanBwd` utility kernels. |
| **CUDA Codegen** | `src/cuda_codegen.*` | Sole closed `.cu` emitter (`f64`, `f32`, `df64`, and block-scaled Tensor Core `wmma` `cuda-tc`), covering all 51 IR ops, elementwise fusion, zero-bank-conflict `64x64`/`32x32` register-tiled & inline-PTX Tensor Core GEMM / Batched GEMM, 2D coalesced column reductions, warp-compacted `ScatterAdd`, warp-shuffled `Softmax`/reductions, fused multi-tensor `AdamW`/`clip`, and `Scan`/`ScanBwd` utility kernels. |
| **WGSL Codegen** | `src/wgsl_codegen.*` | Sole closed `.wgsl` compute shader emitter (`f32` + JSON dispatch plan), automatic 8-storage-buffer kernel splitting, naga-verified across 97/98 `sel` examples. |
| **Runtimes, Solvers & Examples** | `src/metal_runtime.*`, `src/cuda_runtime.*`, `src/webgpu_runtime.*`, `src/exec_cpu.*`, `src/solvers.*`, `tools/make_gallery.mm` | Shared-queue + cached-`MTLLibrary` `Metal.framework` Unified Memory executor, closed NVRTC + CUDA Driver API GPU executor (`cuda-f64`, `cuda-df64`, `cuda-f32`, `cuda-tc`), Dawn/Browser `webgpu-f32` executor, `Accelerate` / `OpenBLAS` / `WASM` `float64` executor, `lbfgs`, damped Cholesky & CG `newton`/`lsq`, Augmented Lagrangian + KKT SQP polish, `via root`, generalized `eigen`, `Saddle`, `nelder`, `grid`, device-resident `adam`/`sgd`, custom `via rule(step)`, native 73-figure `:dark` comparison generator, and 33-case benchmark runner. |

See [`THESIS.md`](../THESIS.md) for the verification criteria, planted-bug falsifiability checks, and design invariants.
