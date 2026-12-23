#pragma once
#include "ir.hpp"
#include "msl_codegen.hpp"
#include <string>

namespace sel2metal {

using CudaBufferSpec = MetalBufferSpec;
using CudaStep = MetalStep;
using CudaGraphPlan = MetalGraphPlan;

struct CompiledCUDA {
  Precision precision = Precision::F64;
  bool reuse_buffers = true;
  std::string cuda_source;
  CudaGraphPlan root_plan;
};

// Emits standalone CUDA C++ (.cu) compute kernels for `g` (supports F64, F32, and DF64).
CompiledCUDA compile_cuda(const IRGraph& g, const CodegenOptions& opts = {Precision::F64});

// Statically validates generated CUDA syntax invariants, brace balance, launch bounds,
// and extern "C" kernel signatures.
void validate_cuda_static(const CompiledCUDA& compiled);

}  // namespace sel2metal
