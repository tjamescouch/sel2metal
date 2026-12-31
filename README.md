# sel2metal

Native C++20 / Objective-C++ compiler that lowers [Selection Calculus (`.sel`)](https://github.com/tjamescouch/sel) programs through a 51-op Ranked Tensor SSA IR with analytical reverse-mode AD directly to standalone **Metal**, **CUDA**, **WebGPU (`WGSL`)**, **CPU**, and **WebAssembly** — with **zero Python, zero JAX, zero XLA, and zero `MPSGraph`**.

<p align="center">
  <img src="examples/files/bec/bec.png" width="100%" alt="Rotating Bose-Einstein condensate density, superfluid current streamlines, and 2-pi phase pinwheels solved natively by sel2metal">
</p>

| | |
| :---: | :---: |
| <img src="examples/files/thinfilm/thinfilm.png" alt="Thin-film white-light interference rendered on metal-df64 in 66.0 ms"> **Thin-Film Optics** · `metal-df64` (`66.0 ms`) | <img src="examples/files/magnet/magnet.png" alt="Magnetic pendulum fractal basins computed on metal-df64 in 2.05 s"> **Magnetic Pendulum Basins** · `metal-df64` (`2.05 s`) |
| <img src="examples/files/soapfilm/soapfilm.png" alt="Plateau minimal soap film surface solved to 6.6e-17 gradient norm in 98.7 ms"> **Plateau Soap Film** · `‖∇‖∞ = 6.6e-17` (`98.7 ms`) | <img src="examples/files/turing/turing.png" alt="Gray-Scott reaction-diffusion mitosis, coral, and solitons"> **Gray-Scott Turing Patterns** · `128×128` grid |

*All 73 pure-black `:dark` scientific renders compiled live from `$SEL_REPO` with zero Python: **[Browse the 73-Example Visual Gallery →](examples/README.md)***

**How much faster than sel: 22x on sel's small benchmark problems, 4.1x on a
transformer's training step.** On an M3 Ultra, against `sel` on JAX on the same
machine's CPU; full cold/warm methodology and caveats are on [the benchmark page](examples/files/benchmark/README.md).

---

## Targets & Precision Matrix

Every backend is emitted from a single closed emitter (`msl_codegen.cpp`, `cuda_codegen.cpp`, or `wgsl_codegen.cpp`, enforced by [`scripts/check_closed.sh`](scripts/check_closed.sh)):

| Target | Backends & Precision | Execution Runtime | Build Flag |
| :--- | :--- | :--- | :--- |
| **Apple Metal (`f32`)** | `metal-f32` (`simdgroup` GEMM, fused FlashAttention) | macOS Unified Memory (`Metal.framework`) | default (`make`) |
| **Apple Metal (`df64`)** | `metal-df64` (Knuth `two_sum` + `fma()`, ~48-bit mantissa) | macOS Unified Memory — `lbfgs`/`newton`/`AL` `< 1e-10` | default (`make`) |
| **NVIDIA CUDA** | `cuda-f64`, `cuda-df64`, `cuda-f32`, `cuda-tc` (inline-PTX `wmma`) | Closed C++20 NVRTC + CUDA Driver API | `make CUDA=1` |
| **WebGPU (`WGSL`)** | `webgpu-f32` (`--target wgsl --plan`, naga-verified `97/98`) | Native Dawn (`WEBGPU=1`) or Browser WebGPU + JSPI | `make WEBGPU=1 DAWN=...` |
| **WebAssembly** | `cpu-wasm-f64` (Eigen LAPACK, Node & Browser ES module) | `build-wasm/sel2metal.js` & [`web/repl.html`](web/repl.html) | `make WASM=1` |
| **CPU Reference** | `cpu-accelerate-f64` (macOS) · `cpu-openblas-f64` (Linux) | Host `float64` reference + LAPACK/SVD/eigen solvers | `make` / `make PORTABLE=1` |

---

## Quickstart

```sh
# Build native macOS compiler + verify closed emitters, the native unit suites, and sel conformance
make -j8 && SEL2METAL_REQUIRE_GPU=1 make -j8 test

# Solve optimization targets & print certified stationarity witnesses
./build/sel2metal run examples/ols.sel
./build/sel2metal run examples/attn.sel attn --out build/attn_out.npz

# Emit standalone Metal (.metal), CUDA (.cu), or WebGPU (.wgsl + plan.json) shaders
./build/sel2metal emit examples/ols.sel w_ols --target metal --precision df64 -o build/ols_df64.metal
./build/sel2metal emit examples/ols.sel w_ols --target cuda  --precision f64  -o build/ols_f64.cu
./build/sel2metal emit examples/ols.sel w_ols --target wgsl  --plan build/plan.json -o build/ols.wgsl
```

Linux portable (`make PORTABLE=1 portable-check`), CUDA (`make CUDA=1 cuda-test`), WebGPU/Dawn (`make WEBGPU=1`), `FORCE_GPU=1`, and Browser WASM/WebGPU REPL instructions live in [`docs/REFERENCE.md`](docs/REFERENCE.md).

---

## Verification, Specification & Docs

- **Conformance & Adversarial Parity**: Held on every CI push to `sel`'s `110`-case conformance suite (`107` pass, `3` refused-by-name gaps, `0` wrong) and `34`-case adversarial suite (`33` pass, `1` gap, `0` wrong), plus a `200`-program differential witness fuzzer across macOS, Linux, and WASM and planted-fault falsification (`PLANT=1`).
- **[`owl/product.md`](owl/product.md)** — declarative OWL system specification (components, behaviors, constraints).
- **[`docs/REFERENCE.md`](docs/REFERENCE.md)** — complete compiler internals, `df64` + SSA IR architecture, Linux/CUDA/WASM/WebGPU/REPL reference, and file map.
- **[`examples/README.md`](examples/README.md)** & **[`examples/files/benchmark/README.md`](examples/files/benchmark/README.md)** — 73 side-by-side gallery comparisons and 33-case timing tables.
- **[`THESIS.md`](THESIS.md)** — verification criteria, single-emitter closure (`scripts/check_closed.sh`), and design invariants.

---

## License

[MIT](LICENSE) (compiled browser WebAssembly bundle notices: [`web/THIRD-PARTY-NOTICES.md`](web/THIRD-PARTY-NOTICES.md)).
