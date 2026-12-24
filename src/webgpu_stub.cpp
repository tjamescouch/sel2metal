// webgpu_runtime.hpp for a build without a WebGPU implementation (every build
// but WEBGPU=1). Emitting WGSL still works everywhere; asking to run on
// webgpu-f32 here is refused by name.
#include "webgpu_runtime.hpp"

#include "ast.hpp"

namespace sel2metal {

namespace {
[[noreturn]] void no_webgpu() {
  throw RefuseError("this build has no WebGPU execution backend (build with WEBGPU=1); "
                    "use --backend cpu");
}
}  // namespace

bool webgpu_available() { return false; }

std::string webgpu_device_name() { return "none: built without WebGPU"; }

struct WebGpuCompiledGraph::Impl {};

WebGpuCompiledGraph::WebGpuCompiledGraph(const IRGraph&, const CompiledWGSL&) { no_webgpu(); }
WebGpuCompiledGraph::~WebGpuCompiledGraph() = default;

std::vector<std::vector<double>> WebGpuCompiledGraph::run(const ExecutionInputs&) { no_webgpu(); }

std::vector<std::vector<double>> execute_ir_webgpu(const IRGraph&, const ExecutionInputs&,
                                                   const CodegenOptions&) {
  no_webgpu();
}

}  // namespace sel2metal
