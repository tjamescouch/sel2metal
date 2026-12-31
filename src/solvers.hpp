#pragma once
#include "cuda_runtime.hpp"
#include "exec_cpu.hpp"
#include "ir.hpp"
#include "metal_runtime.hpp"
#include "msl_codegen.hpp"
#include <functional>
#include <string>
#include <vector>

namespace sel2metal {

enum class EvalBackend {
  Auto,       // Metal DF64 on Apple GPU, CUDA F64 on NVIDIA GPU, otherwise CPU float64
  MetalDF64,  // Metal GPU double-float (~48-bit mantissa via hardware FMA)
  MetalF32,   // Metal GPU native float32
  CudaF64,    // NVIDIA CUDA GPU native IEEE-754 float64
  CudaDF64,   // NVIDIA CUDA GPU double-float (~48-bit mantissa via hardware FMA)
  CudaF32,    // NVIDIA CUDA GPU native IEEE-754 float32 (register-tiled 64x64/32x32 GEMM)
  CudaTC,     // NVIDIA CUDA GPU Tensor Core AMP (FP16 wmma -> FP32 accumulate, FP32 master state)
  WebGpuF32,  // WebGPU (Dawn, or a browser) native float32; never chosen by Auto
  CpuRef,     // Accelerate / OpenBLAS IEEE-754 float64 reference
};

std::string backend_name(EvalBackend b);

// True in a build made with -DFORCE_GPU_COMPUTATION (`make FORCE_GPU=1`). In
// such a build every evaluation of a program's graph (objective, gradient,
// constraints, forward values) runs on the GPU (Metal or CUDA), whatever its size: `auto` never
// picks the CPU, asking for the CPU backend is an error, and so is a machine
// with no GPU. It exists so that a benchmark measures the GPU and nothing
// else. What stays on the host in any build: the solver's own loop and its
// dense linear algebra (LAPACK), and the compiler's evaluation of constants.
bool built_to_force_gpu();

struct RunOptions {
  EvalBackend backend = EvalBackend::Auto;
  bool require_gpu = false;
  CodegenOptions codegen_opts;
  // After the gradient test passes, look for a lower feasible point next to
  // the answer, and report "refuted" in place of "stationary" if there is one.
  bool probe_lower_point = true;

  // Native multi-process / shared-folder DiLoCo sync (`--diloco-dir <dir> --worker <id>/<K>`).
  // When `diloco_dir` is empty, `>> diloco(eta, mu, H) workers K` runs K persistent inner
  // workers in-process on the compiled GraphRunner.
  std::string diloco_dir;
  int diloco_worker_id = -1;
  int diloco_num_workers = 0;
  double diloco_timeout_sec = 600.0;
};

struct ParamResult {
  std::string name;
  Shape shape;
  std::vector<double> values;
  std::vector<double> opt_m = {};
  std::vector<double> opt_v = {};
};

struct TargetResult {
  std::string name;
  TaskKind kind = TaskKind::Evaluate;
  std::string sel_kind = "argmin";
  std::string active_backend;
  std::string solver_chain;
  std::string status; // "evaluated", "stationary", "refuted", "not converged", "infeasible", "not finite", "eigen", "root", "not a root"
  // `stationary` by sel's float64-resolution certificate, not by the gradient test
  bool resolution_certified = false;

  // For TaskKind::Evaluate, min/max scalar value queries, or single-tensor selections:
  Shape value_shape;
  std::vector<double> value;

  // For TaskKind::Selection, TaskKind::Eigen, and TaskKind::Saddle:
  double objective = 0.0;
  double grad_inf_norm = 0.0;
  double constraint_violation = 0.0;
  int iterations = 0;
  int eval_calls = 0;
  int winning_seed = 0;
  int opt_step = 0;
  std::vector<double> spectrum;
  std::string note;  // via root: what was solved, and whether it is a root
  std::vector<ParamResult> params;
};

// Executes or solves a single CompiledTarget and returns its certified witness / tensor output.
TargetResult run_target(const CompiledTarget& target, const RunOptions& opts = {});

// What a long solve is doing, for whoever is watching (a page shows it; the
// command line does not ask). The observer is called after every evaluation
// of a selection's objective, with `result` null, and once when a target is
// done, with its result. It changes nothing about the solve. One observer
// for the process; pass an empty function to stop.
struct Progress {
  std::string target;                    // the target being solved, or just solved
  int evals = 0;                         // evaluations of its objective so far
  double objective = 0.0;                // the objective at the last one
  const TargetResult* result = nullptr;  // set when the target is done
};
void set_progress_observer(std::function<void(const Progress&)> observer);

// Is a gradient of this 2-norm, at this objective, small enough to call the
// point stationary? sel's rule and sel's numbers, so that sel and sel2metal
// say the same of the same point.
bool sel_gradient_test(double grad_2norm, double objective, bool f32 = false);

// Executes or solves all pre-compiled targets in a CompiledProgram.
std::vector<TargetResult> run_program(const CompiledProgram& prog, const RunOptions& opts = {});

// Formats a human-readable `sel`-style result & optimization witness block.
std::string format_target_result(const TargetResult& res);

}  // namespace sel2metal
