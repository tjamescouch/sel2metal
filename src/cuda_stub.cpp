// cuda_runtime.hpp for a build without CUDA Driver/NVRTC (default on macOS and
// CPU-only PORTABLE=1 builds). Emitting .cu shaders still works everywhere;
// asking to execute on a CUDA backend in a non-CUDA build is refused by name.
#include "cuda_runtime.hpp"

#include "ast.hpp"

namespace sel2metal {

namespace {
[[noreturn]] void no_cuda() {
  throw RefuseError("this build has no CUDA execution backend (build with CUDA=1 on Linux); "
                    "use --backend cpu or metal");
}
}  // namespace

bool cuda_gpu_available() { return false; }

std::string cuda_device_name() { return "none: built without CUDA"; }

struct CudaCompiledGraph::Impl {};

CudaCompiledGraph::CudaCompiledGraph(const IRGraph&, const CompiledCUDA&) { no_cuda(); }
CudaCompiledGraph::~CudaCompiledGraph() = default;
CudaCompiledGraph::CudaCompiledGraph(CudaCompiledGraph&&) noexcept = default;
CudaCompiledGraph& CudaCompiledGraph::operator=(CudaCompiledGraph&&) noexcept = default;

Precision CudaCompiledGraph::precision() const { no_cuda(); }
size_t CudaCompiledGraph::logical_buffer_count() const { return 0; }
size_t CudaCompiledGraph::physical_buffer_count() const { return 0; }
size_t CudaCompiledGraph::logical_buffer_bytes() const { return 0; }
size_t CudaCompiledGraph::physical_buffer_bytes() const { return 0; }

std::vector<std::vector<double>> CudaCompiledGraph::run(const ExecutionInputs&) { no_cuda(); }

void CudaCompiledGraph::run_first_order_steps(
    bool, int, double, double, double, double, double, const std::vector<char>&,
    const std::vector<MetalParamBounds>&, double*, double*, double*, size_t,
    const std::unordered_map<std::string, std::vector<double>>&, const std::vector<std::string>&,
    const MetalStepInputCallback&, std::vector<double>*, std::vector<double>*,
    std::vector<double>*, double*, double*) {
  no_cuda();
}

std::vector<std::vector<double>> execute_ir_cuda(const IRGraph&, const ExecutionInputs&,
                                                 const CodegenOptions&) {
  no_cuda();
}

}  // namespace sel2metal
