#pragma once
#include "exec_cpu.hpp"
#include "ir.hpp"
#include "wgsl_codegen.hpp"
#include <memory>
#include <string>
#include <vector>

namespace sel2metal {

// True when this build has a WebGPU runtime and it finds a device.
bool webgpu_available();

// The adapter's own description and what it runs on ("Apple M3 Ultra, Metal"),
// or "none: ..." with the reason there is none.
std::string webgpu_device_name();

// A graph compiled to WGSL and held on a WebGPU device, float32: buffers,
// one compute pipeline a kernel. Written against webgpu.h, the C header
// Dawn and Emscripten share.
class WebGpuCompiledGraph {
 public:
  WebGpuCompiledGraph(const IRGraph& g, const CompiledWGSL& compiled);
  ~WebGpuCompiledGraph();

  WebGpuCompiledGraph(const WebGpuCompiledGraph&) = delete;
  WebGpuCompiledGraph& operator=(const WebGpuCompiledGraph&) = delete;

  // Writes the parameters and inputs, runs every kernel, and reads back the
  // graph's outputs, widened to float64, one vector an entry of `g.outputs`.
  std::vector<std::vector<double>> run(const ExecutionInputs& in);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Compile and run once.
std::vector<std::vector<double>> execute_ir_webgpu(const IRGraph& g, const ExecutionInputs& in,
                                                   const CodegenOptions& opts = {Precision::F32});

}  // namespace sel2metal
