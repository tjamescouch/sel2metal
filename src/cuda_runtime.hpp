#pragma once
#include "cuda_codegen.hpp"
#include "exec_cpu.hpp"
#include "ir.hpp"
#include "metal_runtime.hpp"
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace sel2metal {

// Returns true when an NVIDIA CUDA GPU device is accessible in the current process environment.
bool cuda_gpu_available();

// Human-readable NVIDIA GPU name (e.g. "NVIDIA L4" or "NVIDIA A100-SXM4-40GB"), or reason unavailable.
std::string cuda_device_name();

class CudaCompiledGraph {
 public:
  CudaCompiledGraph(const IRGraph& g, const CompiledCUDA& compiled);
  ~CudaCompiledGraph();

  CudaCompiledGraph(const CudaCompiledGraph&) = delete;
  CudaCompiledGraph& operator=(const CudaCompiledGraph&) = delete;
  CudaCompiledGraph(CudaCompiledGraph&&) noexcept;
  CudaCompiledGraph& operator=(CudaCompiledGraph&&) noexcept;

  Precision precision() const;
  size_t logical_buffer_count() const;
  size_t physical_buffer_count() const;
  size_t logical_buffer_bytes() const;
  size_t physical_buffer_bytes() const;

  // Executes the compiled CUDA compute pipeline via CUDA Driver API and reads back
  // the graph outputs as float64 vectors matching `g.outputs`.
  std::vector<std::vector<double>> run(const ExecutionInputs& in);

  // Executes `steps` device-resident first-order optimizer updates ("adam" or "sgd")
  // directly on persistent CUDA device buffers without per-step host weight/gradient marshaling.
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

// Convenience one-shot NVRTC compilation + execution on CUDA GPU.
std::vector<std::vector<double>> execute_ir_cuda(const IRGraph& g,
                                                 const ExecutionInputs& in,
                                                 const CodegenOptions& opts = {Precision::F64});

}  // namespace sel2metal
