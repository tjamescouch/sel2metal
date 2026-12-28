#pragma once
#include "ir.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace sel2metal {

enum class Precision {
  F32,   // Native IEEE-754 float32 (`float`)
  DF64,  // Double-float (`struct df64 { float hi; float lo; };`) ~48-bit mantissa via hardware FMA
  F64,   // Native IEEE-754 float64 (`double`) — supported by CUDA target (refused by Metal)
};

struct MetalBufferSpec {
  int buf_id = -1;
  int64_t numel = 1;
  bool is_const = false;
  std::vector<double> const_values;
  std::string debug_name;
};

struct MetalGraphPlan;

struct MetalStep {
  enum class Kind {
    Kernel,
    Scan,
    ScanBwd,
  };

  Kind kind = Kind::Kernel;

  // For Kind::Kernel
  std::string kernel_name;
  std::vector<int> buffer_args;
  uint32_t groups_x = 1, groups_y = 1, groups_z = 1;
  uint32_t tg_x = 1, tg_y = 1, tg_z = 1;

  // For Kind::Scan & Kind::ScanBwd
  int64_t scan_steps = 0;     // S
  int64_t scan_lag = 1;       // K
  int64_t scan_carry_dim = 0; // D
  int init_window_buf = -1;
  int ys_buf = -1;            // output for Scan, input for ScanBwd
  int d_ys_buf = -1;          // input for ScanBwd
  int packed_out_buf = -1;    // output for ScanBwd
  std::vector<int> outer_seq_bufs;
  std::vector<int64_t> seq_elem_sizes;
  std::vector<int> outer_cap_bufs;
  std::vector<int64_t> cap_elem_sizes;
  std::shared_ptr<MetalGraphPlan> sub_plan;

  // Subgraph interface buffer IDs inside `sub_plan`
  int sub_carry_in_buf = -1;
  int sub_dy_in_buf = -1;
  std::vector<int> sub_seq_in_bufs;
  std::vector<int> sub_cap_in_bufs;
  int sub_step_out_buf = -1;
  int sub_d_carry_out_buf = -1;
  std::vector<int> sub_d_seq_out_bufs;
  std::vector<int> sub_d_cap_out_bufs;
};

struct MetalGraphPlan {
  std::string prefix;
  std::vector<MetalBufferSpec> buffers;
  std::unordered_map<ValueId, int> node_to_buf;
  std::vector<int> param_bufs;        // 1-to-1 with IRGraph::params
  std::unordered_map<std::string, int> input_bufs; // by InputSpec::name
  std::vector<int> output_bufs;       // 1-to-1 with IRGraph::outputs
  std::vector<MetalStep> steps;
};

struct CompiledMSL {
  Precision precision = Precision::F32;
  bool reuse_buffers = true;
  std::string msl_source;
  // msl_source begins with this many characters that are the same for every
  // graph at this precision: the header, the scalar helpers and the k_util_*
  // kernels. A file of several graphs holds them once (emit_targets_source).
  size_t preamble_size = 0;
  MetalGraphPlan root_plan;
};

struct CodegenOptions {
  Precision precision = Precision::F32;
  // Planted-bug hook for THESIS.md T4 falsifiability verification (default 0.0 = exact):
  double planted_const_bias = 0.0;
  // Compute a chain of elementwise operations in one kernel (see fused_into_reader).
  // Off gives one kernel and one buffer per node, as before; the two must agree.
  bool fuse_elementwise = true;
  // Run a Scan whose carry splits into independent lanes as one kernel, one thread per
  // lane looping over the steps (see LaneScanEmitter). Off: one kernel per node per step.
  bool lane_scans = true;
  // Pack non-overlapping transient intermediate buffers into shared physical MTLBuffer slots.
  bool reuse_buffers = true;
  // Emit hardware simdgroup_matrix<float, 8, 8> (Metal) or 64x64/32x32 register-tiled (CUDA) GEMM / BatchedMatMul.
  bool use_simdgroup_matmul = true;
  // Emit NVIDIA Tensor Core mixed-precision wmma (FP16 multiply -> FP32 accumulate) GEMM / BatchedMatMul in F32.
  bool use_cuda_tensor_cores = false;
  // Goes in front of every graph prefix in a kernel's name: with "t1" the
  // kernels are k_t1g0_n7, not k_g0_n7. Empty by default. It keeps the names
  // of several graphs apart when they share one source file.
  std::string kernel_scope = "";
};

CompiledMSL compile_msl(const IRGraph& g, const CodegenOptions& opts = {});

// Statically validates generated MSL syntax invariants, brace balance, buffer bindings,
// and kernel definitions (used both before GPU compilation and in Seatbelt CI).
void validate_msl_static(const CompiledMSL& compiled);

}  // namespace sel2metal
