# CUDA ↔ Metal parity audit

This matrix is taken from the source on branch `cursor/cuda-metal-parity-d8b4`,
not from the README. The VM that produced it has no NVIDIA GPU (`nvidia-smi`
is missing; `cuInit` fails). Codegen, `nvcc --ptx`, and NVRTC compiles were
run here. Every live GPU number is **UNVERIFIED**.

Raw logs: [`docs/cuda-parity/audit-cli.txt`](cuda-parity/audit-cli.txt),
[`docs/cuda-parity/audit-compile.txt`](cuda-parity/audit-compile.txt),
[`docs/cuda-parity/audit-lane-scan.txt`](cuda-parity/audit-lane-scan.txt).

`*.cu` and `*.ptx` are gitignored, so emitted shaders are not committed; the
compile log records the `nvcc` / NVRTC result for each local example.

## How to read a cell

- **yes**: the source implements it
- **no**: the source does not
- **n/a**: the precision or feature has no analogue on that backend
- **opt**: implemented as a backend-specific kernel shape; the IR op still runs

Precisions:

| CLI | Metal | CUDA |
| :--- | :--- | :--- |
| `run --backend metal-f32` / `emit --target metal --precision f32` | yes | n/a |
| `run --backend metal-df64` / `emit --target metal --precision df64` | yes | n/a |
| `emit --target metal --precision f64` | refused (`src/msl_codegen.cpp:3213-3216`) | n/a |
| `run --backend cuda-f32` / `emit --target cuda --precision f32` | n/a | yes |
| `run --backend cuda-df64` / `emit --target cuda --precision df64` | n/a | yes |
| `run --backend cuda-f64` / `emit --target cuda --precision f64` | n/a | yes |
| `run --backend cuda-tc` | n/a | run yes (`src/solvers.cpp:287-291`); **emit no** |

## IR operations

`OpKind` is `src/ir.hpp:35-108` (58 enumerators). `RngStep` is rewritten by
`src/rng_split.cpp` before any GPU emitter sees it; Metal, CUDA, and WGSL
therefore have no `OpKind::RngStep` case, and the CPU executor still does
(`src/exec_cpu.cpp`). Every other op is named in both `src/msl_codegen.cpp`
and `src/cuda_codegen.cpp`. Unhandled ops throw (`src/msl_codegen.cpp:3152-3153`,
`src/cuda_codegen.cpp:2579-2580`).

| Op | metal-f32 | metal-df64 | cuda-f32 | cuda-f64 | cuda-df64 | cuda-tc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Input, Param, Const | yes | yes | yes | yes | yes | yes |
| Neg Exp Log Log1p Expm1 Sqrt Sin Cos Tanh Erf Sigmoid Softplus Relu Abs Floor Sign Step | yes | yes | yes | yes | yes | yes |
| StopGrad | yes | yes | yes | yes | yes | yes |
| Add Sub Mul Div Mod Atan2 Pow MaxElem MinElem CmpEq CmpNe CmpLt CmpLe | yes | yes | yes | yes | yes | yes |
| RngHi RngLo RngMod | yes | yes | yes | yes | yes | yes |
| Where | yes | yes | yes | yes | yes | yes |
| Reshape Broadcast Permute Slice Concat Gather ScatterAdd OneHot | yes | yes | yes | yes | yes | yes |
| MatMul BatchedMatMul | yes (simdgroup when F32 and large) | yes | yes (64/32 tiled when large) | yes (32 tiled when large) | yes | yes (wmma when M,N≥16, K≥8) |
| ReduceSum ReduceMax ReduceMin ReduceProd ReduceLse | yes | yes | yes | yes | yes | yes |
| ArgMax Softmax | yes | yes | yes | yes | yes | yes |
| Scan ScanBwd | yes | yes | yes | yes | yes | yes |
| RngStep | rewritten | rewritten | rewritten | rewritten | rewritten | rewritten |

Local examples `ols`, `attn`, `recurrence`, `kmeans`, `mlp_xor` emit at f64,
f32, and df64 and compile to PTX with `nvcc -arch=sm_75` and with NVRTC
`compute_75` (`docs/cuda-parity/audit-compile.txt`). A 32×32 `MatMul` with
`use_cuda_tensor_cores` emits `wmma` and the PTX contains `wmma` and
`mma.sync`.

## Features

| Feature | metal-f32 | metal-df64 | cuda-f32 | cuda-f64 | cuda-df64 | cuda-tc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Reverse-mode AD / VJP graphs | yes | yes | yes | yes | yes | yes |
| ScanBwd BPTT | yes | yes | yes | yes | yes | yes |
| `lbfgs` / `newton` / AL / eigen / saddle / `via root` (solver loop on host) | yes | yes | yes | yes | yes | yes |
| Device-resident `adam` / `sgd` | yes | yes | yes | yes | yes | yes |
| First-order host offload + last objective (`host_vec_*`, `out_last_*`) | yes | yes | **no** | **no** | **no** | **no** |
| Lane scans (one kernel per independent-lane Scan) | yes | yes | **no** | **no** | **no** | **no** |
| FlashAttention fusion (F32 only) | opt | n/a | **no** (unfused Softmax/MatMul) | n/a | n/a | **no** |
| Elementwise fusion | yes | yes | yes | yes | yes | yes |
| Live-range buffer reuse | yes | yes | yes | yes | yes | yes |
| `SEL2METAL_NO_REUSE` | yes | yes | yes | yes | yes | yes |
| `SEL2METAL_NO_SIMDGROUP` (tiled GEMM off) | yes | n/a | **no** | **no** | n/a | n/a |
| `SEL2METAL_NO_LANE_SCANS` | yes | yes | n/a (no lane scans) | n/a | n/a | n/a |
| CPU `run` statically validates emitted shaders | MSL f32+df64 | MSL | **CUDA not validated** | **no** | **no** | **no** |
| `emit --precision tc` | n/a | n/a | n/a | n/a | n/a | **no** |
| `info` lists the precision | yes | yes | yes | yes | yes | **no** (`cuda-tc` omitted) |
| `conformance --backend` | metal-f32 | n/a | **rejected** | **rejected** | **rejected** | **rejected** |
| `--plan` JSON | n/a (WGSL only) | n/a | n/a | n/a | n/a | n/a |
| Rule-step DF64 CUDA static validation in corpus test | n/a | yes (MSL) | n/a | yes | **skipped** | n/a |

## Gaps, with citations

Each gap below is a Metal interface or a CUDA precision the README already
names, missing or inconsistent in the source.

### G1. CUDA has no lane scans

Metal `Scan` tries `emit_lane_scan` when `opts.lane_scans` is set
(`src/msl_codegen.cpp:3057-3083`, emitter at `1059-1567`). CUDA `Scan` always
builds a per-step `Kind::Scan` plan (`src/cuda_codegen.cpp:2512-2539`).
`compile_cuda` never reads `SEL2METAL_NO_LANE_SCANS`
(`src/cuda_codegen.cpp:2644-2648`); `compile_msl` does
(`src/msl_codegen.cpp:3223-3224`).

Measured on the lane-scan program from `test_metal_lane_scans`: Metal f32
plan has no `Scan` step; CUDA f32/f64/df64 plans still have one
(`docs/cuda-parity/audit-lane-scan.txt`). The per-step path still computes
Scan; the gap is uniformity of the emitted plan and dispatch count.

### G2. CUDA first-order API is missing Metal's offload arguments

`MetalCompiledGraph::run_first_order_steps` takes `host_vec_x/m/v`,
`out_last_raw_obj`, and `out_last_loss` (`src/metal_runtime.hpp:55-76`,
implementation `src/metal_runtime.mm:895-916`). CUDA's signature stops at
`step_cb` (`src/cuda_runtime.hpp:41-57`, `src/cuda_runtime.cpp:890-906`,
stub `src/cuda_stub.cpp:36-41`). The solver passes those extras only on Metal
(`src/solvers.cpp:1578-1588`) and only Metal can skip the final eval for
`D >= 16'777'216` (`src/solvers.cpp:1591-1597`).

### G3. `emit --precision tc` is rejected

`parse_precision` accepts only `df64`, `f64`, `f32` (`src/main.cpp:129-134`).
Tensor cores are a run-time flag (`src/solvers.cpp:287-291`). CLI:
`emit ... --precision tc` → `unknown --precision 'tc'`
(`docs/cuda-parity/audit-cli.txt`).

### G4. CPU `run` validates MSL and skips CUDA

On the CPU path, `GraphRunner` compiles and statically validates F32 and DF64
MSL (`src/solvers.cpp:298-305`). It does not call `compile_cuda` /
`validate_cuda_static`. CUDA emit of a graph that CPU `run` accepted is
unchecked until someone asks for `--target cuda`.

### G5. `compile_cuda` ignores `SEL2METAL_NO_SIMDGROUP`

Metal honours it (`src/msl_codegen.cpp:3217-3218`). CUDA uses the same
`use_simdgroup_matmul` flag for tiled GEMM (`src/cuda_codegen.cpp:1624`,
`1716-1717`) but `compile_cuda` only reads `SEL2METAL_NO_REUSE`
(`src/cuda_codegen.cpp:2646-2648`).

### G6. `info` and FORCE_GPU help omit CUDA

`info` prints `cuda (f64, f32, df64)` and does not mention `cuda-tc`
(`src/main.cpp:161`). FORCE_GPU usage says every graph runs on Metal
(`src/main.cpp:105`). `built_to_force_gpu` comment says the same
(`src/solvers.hpp:27-29`), while `resolve_backend` already falls back to
`CudaF64` (`src/solvers.cpp:183`).

### G7. Conformance cannot name a CUDA backend

`conformance --backend` accepts `cpu`, `metal-f32`, `webgpu-f32` only
(`tests/conformance.cpp:460-469`). `on_f32()` is `g_backend != CpuRef`
(`tests/conformance.cpp:308`), so a future `cuda-f64` / `cuda-df64` run would
also be held to the float32 relative tolerance unless that predicate changes.

### G8. Corpus test skips CUDA DF64 on rule-step graphs

Imported `.sel` targets validate CUDA F64 and F32 for `rule_step_graphs` and
skip DF64 (`tests/test_main.cpp:869-874`). The same graphs validate MSL DF64
(`tests/test_main.cpp:872`).

### G9. FlashAttention fusion is Metal F32 only

`discover_flash_attentions` returns immediately unless precision is F32
(`src/msl_codegen.cpp:685`). CUDA never searches for the pattern. Unfused
`MatMul` / `Softmax` still emit, so this is an optimisation gap, not a
missing IR op. CUDA-tc already accelerates the GEMMs inside attention.

### Not gaps (checked)

- `--plan` is WGSL-only for Metal and CUDA alike (`src/main.cpp:370-371`).
- CUDA Gather/ScatterAdd round indices (`s_to_int`, `src/cuda_codegen.cpp:1320`);
  the CPU reference rounds (`std::llround`, `src/exec_cpu.cpp:662,682`). Metal
  Gather truncates (`src/msl_codegen.cpp:2097`); that is a Metal/CPU mismatch,
  not a CUDA hole.
- `cuda-f64` holding float64 range is already handled
  (`src/solvers.cpp:245-251`).
- Live GPU execution of any of the above is **UNVERIFIED** on this VM.

## Fixes on this branch

| Gap | Change | Evidence on this VM |
| :--- | :--- | :--- |
| G1 lane scans | CUDA `Scan` uses the same lane-scan emitter as Metal (`src/cuda_codegen.cpp`) | plan has no `Scan` step; `nvcc`/`NVRTC` compile f32/f64/df64. Live numbers **UNVERIFIED** |
| G2 first-order offload | CUDA `run_first_order_steps` takes the same trailing arguments as Metal | compiles; live Adam **UNVERIFIED** |
| G3 emit tc | `emit --target cuda --precision tc` | CLI emit + `nvcc --ptx` of `ols` |
| G4 CPU validates CUDA | `GraphRunner` CPU path calls `validate_cuda_static` for f64/f32/df64/tc | CPU `run` of `examples/ols.sel` still succeeds |
| G5 `NO_SIMDGROUP` | `compile_cuda` honours it | tiled `As[16][65]` disappears |
| G6 help/info | `info` lists `tc`; FORCE_GPU help says GPU | `sel2metal info` |
| G7 conformance | `--backend cuda-f64\|cuda-df64\|cuda-f32\|cuda-tc` | flag accepted; live suite **UNVERIFIED** (no GPU) |
| G8 rule-step DF64 | corpus test validates CUDA DF64 rule graphs | static validation |
| G9 FlashAttention | not ported; unfused attention still emits | remaining |

Colab T4 script: [`scripts/cuda_colab_check.sh`](../scripts/cuda_colab_check.sh).

## What this audit did not run

- Any kernel on an NVIDIA GPU
- `sel2metal run --backend cuda-*` with a device present
- `make CUDA=1 cuda-test` live suite
- sel conformance on a CUDA backend (the flag is rejected today)
