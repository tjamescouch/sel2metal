#include "metal_runtime.hpp"
#include "ast.hpp"

namespace sel2metal {

bool metal_gpu_available() { return false; }

std::string metal_device_name() { return "unavailable (non-Apple host)"; }

struct MetalCompiledGraph::Impl {};

MetalCompiledGraph::MetalCompiledGraph(const IRGraph&, const CompiledMSL&) {
  throw RefuseError(
      "Metal GPU runtime is unavailable on this platform (use --backend cpu or emit --target cuda)");
}

MetalCompiledGraph::~MetalCompiledGraph() = default;
MetalCompiledGraph::MetalCompiledGraph(MetalCompiledGraph&&) noexcept = default;
MetalCompiledGraph& MetalCompiledGraph::operator=(MetalCompiledGraph&&) noexcept = default;

Precision MetalCompiledGraph::precision() const { return Precision::DF64; }
size_t MetalCompiledGraph::logical_buffer_count() const { return 0; }
size_t MetalCompiledGraph::physical_buffer_count() const { return 0; }
size_t MetalCompiledGraph::logical_buffer_bytes() const { return 0; }
size_t MetalCompiledGraph::physical_buffer_bytes() const { return 0; }

std::vector<std::vector<double>> MetalCompiledGraph::run(const ExecutionInputs&) {
  throw RefuseError("Metal GPU runtime is unavailable on this platform");
}

void MetalCompiledGraph::run_first_order_steps(
    bool, int, double, double, double, double, double, const std::vector<char>&,
    const std::vector<MetalParamBounds>&, double*, double*, double*, size_t,
    const std::unordered_map<std::string, std::vector<double>>&,
    const std::vector<std::string>&, const MetalStepInputCallback&) {
  throw RefuseError("Metal GPU runtime is unavailable on this platform");
}

std::vector<std::vector<double>> execute_ir_metal(const IRGraph&, const ExecutionInputs&,
                                                  const CodegenOptions&) {
  throw RefuseError(
      "Metal GPU runtime is unavailable on this platform (use --backend cpu or emit --target cuda)");
}

}  // namespace sel2metal
