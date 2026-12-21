#pragma once
#include "exec_cpu.hpp"
#include "ir.hpp"
#include "metal_runtime.hpp"
#include "msl_codegen.hpp"
#include <string>
#include <vector>

namespace sel2metal {

enum class EvalBackend {
  Auto,       // Metal DF64 when Apple GPU is accessible, otherwise Accelerate float64
  MetalDF64,  // Metal GPU double-float (~48-bit mantissa via hardware FMA)
  MetalF32,   // Metal GPU native float32
  CpuRef,     // Apple Accelerate.framework IEEE-754 float64 reference
};

std::string backend_name(EvalBackend b);

struct RunOptions {
  EvalBackend backend = EvalBackend::Auto;
  bool require_gpu = false;
  CodegenOptions codegen_opts;
  // After the gradient test passes, look for a lower feasible point next to
  // the answer, and report "refuted" in place of "stationary" if there is one.
  bool probe_lower_point = true;
};

struct ParamResult {
  std::string name;
  Shape shape;
  std::vector<double> values;
};

struct TargetResult {
  std::string name;
  TaskKind kind = TaskKind::Evaluate;
  std::string sel_kind = "argmin";
  std::string active_backend;
  std::string solver_chain;
  std::string status; // "evaluated", "stationary", "refuted", "converged", "eigen", "saddle"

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
  std::vector<double> spectrum;
  std::vector<ParamResult> params;
};

// Executes or solves a single CompiledTarget and returns its certified witness / tensor output.
TargetResult run_target(const CompiledTarget& target, const RunOptions& opts = {});

// Executes or solves all pre-compiled targets in a CompiledProgram.
std::vector<TargetResult> run_program(const CompiledProgram& prog, const RunOptions& opts = {});

// Formats a human-readable `sel`-style result & optimization witness block.
std::string format_target_result(const TargetResult& res);

}  // namespace sel2metal
