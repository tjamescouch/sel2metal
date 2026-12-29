#pragma once
#include "exec_cpu.hpp"
#include "ir.hpp"
#include "msl_codegen.hpp"
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace sel2metal {

// Returns true when an Apple Metal GPU device is accessible in the current process environment.
bool metal_gpu_available();

// Human-readable Apple GPU name (e.g. "Apple M3 Ultra"), or "unavailable" when hidden by sandbox.
std::string metal_device_name();

struct MetalParamBounds {
  double lower = -std::numeric_limits<double>::infinity();
  double upper = std::numeric_limits<double>::infinity();
};

using MetalStepInputCallback = std::function<void(
    int /*step_zero_based*/,
    double& /*lr_out*/,
    double& /*bc1_out*/,
    double& /*bc2_out*/,
    std::vector<std::vector<double>>& /*dynamic_input_vals_out*/)>;

class MetalCompiledGraph {
 public:
  MetalCompiledGraph(const IRGraph& g, const CompiledMSL& compiled);
  ~MetalCompiledGraph();

  MetalCompiledGraph(const MetalCompiledGraph&) = delete;
  MetalCompiledGraph& operator=(const MetalCompiledGraph&) = delete;
  MetalCompiledGraph(MetalCompiledGraph&&) noexcept;
  MetalCompiledGraph& operator=(MetalCompiledGraph&&) noexcept;

  Precision precision() const;
  size_t logical_buffer_count() const;
  size_t physical_buffer_count() const;
  size_t logical_buffer_bytes() const;
  size_t physical_buffer_bytes() const;

  // Executes the compiled Metal compute pipeline on Apple Silicon Unified Memory and reads
  // back the graph outputs as float64 vectors matching `g.outputs`.
  std::vector<std::vector<double>> run(const ExecutionInputs& in);

  // Executes `steps` device-resident first-order optimizer updates ("adam" or "sgd")
  // directly on persistent Metal GPU buffers without per-step host weight/gradient marshaling.
  void run_first_order_steps(
      bool is_adam,
      int steps,
      double beta1,
      double beta2,
      double eps,
      double weight_decay,
      double grad_clip,
      const std::vector<char>& param_decay_mask,
      const std::vector<MetalParamBounds>& param_bounds,
      double* flat_x,
      double* flat_m,
      double* flat_v,
      size_t total_dim,
      const std::unordered_map<std::string, std::vector<double>>& static_inputs,
      const std::vector<std::string>& dynamic_input_names,
      const MetalStepInputCallback& step_cb,
      std::vector<double>* host_vec_x = nullptr,
      std::vector<double>* host_vec_m = nullptr,
      std::vector<double>* host_vec_v = nullptr,
      double* out_last_raw_obj = nullptr,
      double* out_last_loss = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Convenience one-shot compilation + execution on Metal GPU.
std::vector<std::vector<double>> execute_ir_metal(const IRGraph& g,
                                                  const ExecutionInputs& in,
                                                  const CodegenOptions& opts = {});

}  // namespace sel2metal
