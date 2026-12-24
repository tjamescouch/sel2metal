#pragma once
#include "ir.hpp"
#include "msl_codegen.hpp"
#include <string>
#include <vector>

namespace sel2metal {

// WebGPU allows a compute shader this many storage buffers unless a device
// offers more, so no kernel emitted here binds more: its inputs and its output.
constexpr int kWgslMaxBindings = 8;

struct CompiledWGSL {
  Precision precision = Precision::F32;
  std::string wgsl_source;
  // as CompiledMSL::preamble_size
  size_t preamble_size = 0;
  // Kernel steps only so far. For a step, buffer_args are the buffers bound at
  // @group(0) @binding(0..): the inputs in order, then the output, read_write.
  MetalGraphPlan root_plan;
};

// Emits WGSL compute shaders for `g`: one module, one @compute entry point a
// step, float32. Operations it does not emit yet are refused by name
// (RefuseError), and so is any precision but F32.
CompiledWGSL compile_wgsl(const IRGraph& g, const CodegenOptions& opts = {Precision::F32});

// What can be checked without a WGSL compiler: every step has one entry
// point, its bindings are numbered 0.. with one writable output and no more
// than kWgslMaxBindings, its dispatch is within WebGPU's default limits, and
// the delimiters balance. Throws std::runtime_error.
void validate_wgsl_static(const CompiledWGSL& compiled);

// One module for several graphs, as `emit --target wgsl` writes it: the
// helpers once, then each graph's kernels (see emit_targets_source).
std::string emit_wgsl_targets_source(const std::vector<const IRGraph*>& graphs,
                                     const std::vector<std::string>& names,
                                     const CodegenOptions& opts);

}  // namespace sel2metal
