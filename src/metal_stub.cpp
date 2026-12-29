// metal_runtime.hpp for a build with no Metal (make PORTABLE=1; the default
// on Linux). There is no GPU to ask for: the backend chooser sees none and
// uses the CPU reference, and a run that names a Metal backend is refused.
#include "metal_runtime.hpp"

#include "ast.hpp"

namespace sel2metal {

namespace {
[[noreturn]] void no_metal() {
  throw RefuseError("this build has no Metal backend (it was made with PORTABLE=1); "
                    "use --backend cpu");
}
}  // namespace

bool metal_gpu_available() { return false; }

std::string metal_device_name() { return "none: built without Metal"; }

struct MetalCompiledGraph::Impl {};

MetalCompiledGraph::MetalCompiledGraph(const IRGraph&, const CompiledMSL&) { no_metal(); }
MetalCompiledGraph::~MetalCompiledGraph() = default;
MetalCompiledGraph::MetalCompiledGraph(MetalCompiledGraph&&) noexcept = default;
MetalCompiledGraph& MetalCompiledGraph::operator=(MetalCompiledGraph&&) noexcept = default;

Precision MetalCompiledGraph::precision() const { no_metal(); }
size_t MetalCompiledGraph::logical_buffer_count() const { return 0; }
size_t MetalCompiledGraph::physical_buffer_count() const { return 0; }
size_t MetalCompiledGraph::logical_buffer_bytes() const { return 0; }
size_t MetalCompiledGraph::physical_buffer_bytes() const { return 0; }

std::vector<std::vector<double>> MetalCompiledGraph::run(const ExecutionInputs&) { no_metal(); }

void MetalCompiledGraph::run_first_order_steps(
    bool, int, double, double, double, double, double, const std::vector<char>&,
    const std::vector<MetalParamBounds>&, double*, double*, double*, size_t,
    const std::unordered_map<std::string, std::vector<double>>&, const std::vector<std::string>&,
    const MetalStepInputCallback&, std::vector<double>*, std::vector<double>*,
    std::vector<double>*, double*, double*) {
  no_metal();
}

std::vector<std::vector<double>> execute_ir_metal(const IRGraph&, const ExecutionInputs&,
                                                  const CodegenOptions&) {
  no_metal();
}

}  // namespace sel2metal
