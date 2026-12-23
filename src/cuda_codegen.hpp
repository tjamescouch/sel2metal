#pragma once
#include "ir.hpp"
#include "msl_codegen.hpp"
#include <string>
#include <vector>

namespace sel2metal {

using CudaBufferSpec = MetalBufferSpec;
using CudaStep = MetalStep;
using CudaGraphPlan = MetalGraphPlan;

struct CompiledCUDA {
  Precision precision = Precision::F64;
  bool reuse_buffers = true;
  std::string cuda_source;
  // as CompiledMSL::preamble_size
  size_t preamble_size = 0;
  CudaGraphPlan root_plan;
};

// Emits standalone CUDA C++ (.cu) compute kernels for `g` (supports F64, F32, and DF64).
CompiledCUDA compile_cuda(const IRGraph& g, const CodegenOptions& opts = {Precision::F64});

// Statically validates generated CUDA syntax invariants, brace balance, launch bounds,
// and extern "C" kernel signatures.
void validate_cuda_static(const CompiledCUDA& compiled);

// One source file for several graphs, as `emit` writes it: the preamble once,
// then each graph's kernels. With more than one graph, graph i's kernels are
// named in the scope "t<i>" (k_t0g0_n3, k_t1g0_n3), so no name is defined
// twice; with one graph the file is that graph's source unchanged. `names`
// label the sections. Every graph is statically validated on the way.
std::string emit_targets_source(const std::vector<const IRGraph*>& graphs,
                                const std::vector<std::string>& names, bool cuda,
                                const CodegenOptions& opts);

}  // namespace sel2metal
