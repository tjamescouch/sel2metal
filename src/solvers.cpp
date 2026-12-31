#include "subscripts.hpp"
#include "solvers.hpp"

#ifdef __APPLE__
#include <malloc/malloc.h>
#endif
#include "webgpu_runtime.hpp"
#include "ast.hpp"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#ifndef __EMSCRIPTEN__
#include <thread>
#endif

namespace sel2metal {

// The CPU reference, named for the BLAS it is linked with: Accelerate on a
// Mac, and whatever a portable build was given (the Makefile says which).
#ifndef SEL2METAL_CPU_LABEL
#define SEL2METAL_CPU_LABEL "cpu-accelerate-f64"
#endif

std::string backend_name(EvalBackend b) {
  switch (b) {
    case EvalBackend::Auto: return "auto";
    case EvalBackend::MetalDF64: return "metal-df64";
    case EvalBackend::MetalF32: return "metal-f32";
    case EvalBackend::CudaF64: return "cuda-f64";
    case EvalBackend::CudaDF64: return "cuda-df64";
    case EvalBackend::CudaF32: return "cuda-f32";
    case EvalBackend::CudaTC: return "cuda-tc";
    case EvalBackend::WebGpuF32: return "webgpu-f32";
    case EvalBackend::CpuRef: return SEL2METAL_CPU_LABEL;
  }
  return "unknown";
}

namespace {

inline bool is_f32_backend(EvalBackend b) {
  return b == EvalBackend::MetalF32 || b == EvalBackend::CudaF32 || b == EvalBackend::CudaTC ||
         b == EvalBackend::WebGpuF32;
}

inline bool is_df64_backend(EvalBackend b) {
  return b == EvalBackend::MetalDF64 || b == EvalBackend::CudaDF64;
}

}  // namespace

// sel's test of stationarity, with sel's numbers (sel/values.py, Precision;
// sel/solvers/methods.py, grad_converged): the gradient's 2-norm against a
// tolerance that grows with the objective's size, floored and capped.
bool sel_gradient_test(double grad_2norm, double objective, bool f32) {
  const double tol = f32 ? 1e-4 : 1e-6, floor = f32 ? 1e-7 : 1e-9, cap = f32 ? 1e-2 : 1e-3;
  return std::isfinite(grad_2norm) && std::isfinite(objective) &&
         grad_2norm <= std::max(floor, std::min(tol * (1.0 + std::abs(objective)), cap));
}

namespace {

constexpr double kPi = 3.14159265358979323846;

bool graph_has_scan(const IRGraph& g) {
  for (const auto& n : g.nodes) {
    if (n.op == OpKind::Scan || n.op == OpKind::ScanBwd) return true;
  }
  return false;
}

// Which processor `auto` picks for one graph. A fixed rule on the graph's
// shape, so the same program takes the same route on every run. Measured on
// sel's 33 benchmark cases, each on the CPU and on the GPU:
//  - Hessian probes one column at a time, and very long graphs, go to the CPU.
//  - A recurrence goes to the GPU when one step of it carries 2^16 values:
//    magnet, 102,400 a step, is 6.6x faster there (13.7 s to 2.1 s); flow,
//    29,241 a step, is 2.2x slower. turing, 32,768 a step, is 2x faster on the
//    GPU and stays on the CPU: one step's size does not tell it from flow.
//  - Otherwise the GPU needs 4M multiply-adds of matrix product or an array of
//    2^18 values (video, 36,864 values, is 2x slower on the GPU).
constexpr int64_t kAutoGpuScanStepNumel = 65'536;
constexpr int64_t kAutoGpuNumel = 262'144;
constexpr int64_t kAutoGpuGemmMacs = 4'000'000;

[[maybe_unused]] bool should_auto_use_metal(const IRGraph& g, bool has_serial_hessian_probes) {
  if (has_serial_hessian_probes) return false;
  if (g.nodes.size() > 900) return false;

  int64_t max_numel = 0;
  int64_t total_gemm_macs = 0;
  for (const auto& n : g.nodes) {
    max_numel = std::max(max_numel, shape_numel(n.shape));
    if (n.op == OpKind::MatMul && n.inputs.size() == 2) {
      const auto& sa = g.node(n.inputs[0]).shape;
      const auto& sb = g.node(n.inputs[1]).shape;
      if (sa.size() == 2 && sb.size() >= 1) {
        int64_t m = sa[0];
        int64_t k = sa[1];
        int64_t cols = (sb.size() == 2) ? sb[1] : 1;
        total_gemm_macs += m * k * cols;
      }
    } else if (n.op == OpKind::BatchedMatMul && n.inputs.size() == 2) {
      const auto& sa = g.node(n.inputs[0]).shape;
      const auto& sb = g.node(n.inputs[1]).shape;
      if (sa.size() >= 3 && sb.size() >= 3) {
        int64_t batch = 1;
        for (size_t i = 0; i + 2 < sa.size(); ++i) batch *= sa[i];
        int64_t m = sa[sa.size() - 2];
        int64_t k = sa[sa.size() - 1];
        int64_t cols = sb[sb.size() - 1];
        total_gemm_macs += batch * m * k * cols;
      }
    }
  }
  if (graph_has_scan(g)) {
    int64_t step_numel = 0;   // the values one step of the largest recurrence carries
    for (const auto& n : g.nodes) {
      if ((n.op == OpKind::Scan || n.op == OpKind::ScanBwd) && !n.shape.empty() && n.shape[0] > 0) {
        step_numel = std::max(step_numel, shape_numel(n.shape) / n.shape[0]);
      }
    }
    return step_numel >= kAutoGpuScanStepNumel;
  }
  return total_gemm_macs >= kAutoGpuGemmMacs || max_numel >= kAutoGpuNumel;
}

}  // namespace

bool built_to_force_gpu() {
#ifdef FORCE_GPU_COMPUTATION
  return true;
#else
  return false;
#endif
}

namespace {

EvalBackend resolve_backend(const IRGraph& g, const RunOptions& opts,
                            bool has_serial_hessian_probes = false) {
  const bool has_metal = metal_gpu_available();
  const bool has_cuda = cuda_gpu_available();
  const bool has_any_gpu = has_metal || has_cuda;
#ifdef FORCE_GPU_COMPUTATION
  // No route to the CPU: not by request, not by size, not for want of a GPU.
  (void)g;
  (void)has_serial_hessian_probes;
  if (!has_any_gpu) {
    throw std::runtime_error(
        "built with FORCE_GPU_COMPUTATION, but no Metal or CUDA GPU is available to this process");
  }
  if (opts.backend == EvalBackend::CpuRef) {
    throw RefuseError(
        "built with FORCE_GPU_COMPUTATION: the CPU backend is not available in this build");
  }
  // the backend asked for, or a refusal: never another one in its place
  const bool wants_metal =
      opts.backend == EvalBackend::MetalF32 || opts.backend == EvalBackend::MetalDF64;
  const bool wants_cuda =
      opts.backend == EvalBackend::CudaF64 || opts.backend == EvalBackend::CudaDF64 ||
      opts.backend == EvalBackend::CudaF32 || opts.backend == EvalBackend::CudaTC;
  if ((wants_metal && !has_metal) || (wants_cuda && !has_cuda) ||
      (opts.backend == EvalBackend::WebGpuF32 && !webgpu_available())) {
    throw RefuseError("built with FORCE_GPU_COMPUTATION: " + backend_name(opts.backend) +
                      " is not available here");
  }
  if (wants_metal || wants_cuda || opts.backend == EvalBackend::WebGpuF32) return opts.backend;
  return has_metal ? EvalBackend::MetalDF64 : EvalBackend::CudaF64;
#else
  if (opts.require_gpu && opts.backend == EvalBackend::CpuRef) {
    throw RefuseError("a GPU is required (--require-gpu or SEL2METAL_REQUIRE_GPU=1), and --backend "
                      "cpu asks for the CPU; drop one of the two");
  }
  if (opts.require_gpu && !has_any_gpu) {
    throw std::runtime_error(
        "GPU required (SEL2METAL_REQUIRE_GPU=1 or --require-gpu), "
        "but neither Metal nor CUDA GPU is available");
  }
  if (opts.backend == EvalBackend::MetalDF64 || opts.backend == EvalBackend::MetalF32) {
    if (!has_metal) {
      if (metal_device_name().rfind("none: built without", 0) == 0) {
        throw RefuseError("Metal GPU is unavailable: this build has no Metal backend (it was made with PORTABLE=1); "
                          "use --backend cpu");
      }
      throw std::runtime_error("Requested " + backend_name(opts.backend) +
                               ", but Metal GPU is unavailable in this process sandbox");
    }
    return opts.backend;
  }
  if (opts.backend == EvalBackend::CudaF64 || opts.backend == EvalBackend::CudaDF64 ||
      opts.backend == EvalBackend::CudaF32 || opts.backend == EvalBackend::CudaTC) {
    if (!has_cuda) {
      if (cuda_device_name().rfind("none:", 0) == 0) {
        throw RefuseError("this build has no CUDA execution backend (build with CUDA=1 on Linux); "
                          "use --backend cpu");
      }
      throw std::runtime_error("Requested " + backend_name(opts.backend) +
                               ", but CUDA GPU is unavailable (" + cuda_device_name() + ")");
    }
    return opts.backend;
  }
  // webgpu-f32 is only ever asked for by name: Auto does not choose it
  if (opts.backend == EvalBackend::WebGpuF32) {
    if (!webgpu_available()) {
      if (webgpu_device_name().rfind("none: built without", 0) == 0) {
        throw RefuseError("this build has no WebGPU execution backend (build with WEBGPU=1); "
                          "use --backend cpu");
      }
      throw std::runtime_error("Requested webgpu-f32, but WebGPU is unavailable (" +
                               webgpu_device_name() + ")");
    }
    return EvalBackend::WebGpuF32;
  }
  if (opts.backend == EvalBackend::CpuRef || !has_any_gpu) {
    return EvalBackend::CpuRef;
  }
  if (has_metal) {
    if (opts.require_gpu) return EvalBackend::MetalDF64;
    return should_auto_use_metal(g, has_serial_hessian_probes) ? EvalBackend::MetalDF64
                                                               : EvalBackend::CpuRef;
  }
  if (opts.require_gpu) return EvalBackend::CudaF64;
  return should_auto_use_metal(g, has_serial_hessian_probes) ? EvalBackend::CudaF64
                                                             : EvalBackend::CpuRef;
#endif
}

// Every backend but the two float64 ones has float32's range, double-float
// included: its low half adds digits, not range.
bool has_float32_range(EvalBackend b) {
  return b != EvalBackend::CpuRef && b != EvalBackend::CudaF64;
}

std::string range_advice(EvalBackend b) {
  return backend_name(b) + " holds magnitudes up to 3.4e38, float32's range; --backend cpu or "
         "cuda-f64 holds 1.8e308";
}

class GraphRunner {
 public:
  const IRGraph& graph;
  EvalBackend resolved;
  std::unique_ptr<MetalCompiledGraph> metal_runner;
  std::unique_ptr<CudaCompiledGraph> cuda_runner;
  std::unique_ptr<WebGpuCompiledGraph> webgpu_runner;
  int calls = 0;

  GraphRunner(const IRGraph& g, const RunOptions& opts,
              bool has_serial_hessian_probes = false)
      : graph(g), resolved(resolve_backend(g, opts, has_serial_hessian_probes)) {
    CodegenOptions cg = opts.codegen_opts;
    if (resolved == EvalBackend::MetalDF64) {
      cg.precision = Precision::DF64;
      CompiledMSL msl = compile_msl(g, cg);
      metal_runner = std::make_unique<MetalCompiledGraph>(g, msl);
    } else if (resolved == EvalBackend::MetalF32) {
      cg.precision = Precision::F32;
      CompiledMSL msl = compile_msl(g, cg);
      metal_runner = std::make_unique<MetalCompiledGraph>(g, msl);
    } else if (resolved == EvalBackend::CudaF64) {
      cg.precision = Precision::F64;
      CompiledCUDA cu = compile_cuda(g, cg);
      cuda_runner = std::make_unique<CudaCompiledGraph>(g, cu);
    } else if (resolved == EvalBackend::CudaDF64) {
      cg.precision = Precision::DF64;
      CompiledCUDA cu = compile_cuda(g, cg);
      cuda_runner = std::make_unique<CudaCompiledGraph>(g, cu);
    } else if (resolved == EvalBackend::CudaF32) {
      cg.precision = Precision::F32;
      CompiledCUDA cu = compile_cuda(g, cg);
      cuda_runner = std::make_unique<CudaCompiledGraph>(g, cu);
    } else if (resolved == EvalBackend::CudaTC) {
      cg.precision = Precision::F32;
      cg.use_cuda_tensor_cores = true;
      CompiledCUDA cu = compile_cuda(g, cg);
      cuda_runner = std::make_unique<CudaCompiledGraph>(g, cu);
    } else if (resolved == EvalBackend::WebGpuF32) {
      cg.precision = Precision::F32;
      CompiledWGSL w = compile_wgsl(g, cg);
      validate_wgsl_static(w);
      webgpu_runner = std::make_unique<WebGpuCompiledGraph>(g, w);
    } else {
      // Statically validate emitted MSL and CUDA shaders even on CpuRef, so a
      // graph the CPU accepted is one `emit --target metal|cuda` can write.
      CodegenOptions f32_opts = cg;
      f32_opts.precision = Precision::F32;
      validate_msl_static(compile_msl(g, f32_opts));

      CodegenOptions df64_opts = cg;
      df64_opts.precision = Precision::DF64;
      validate_msl_static(compile_msl(g, df64_opts));

      CodegenOptions cu_f64 = cg;
      cu_f64.precision = Precision::F64;
      validate_cuda_static(compile_cuda(g, cu_f64));
      CodegenOptions cu_f32 = cg;
      cu_f32.precision = Precision::F32;
      validate_cuda_static(compile_cuda(g, cu_f32));
      CodegenOptions cu_df64 = cg;
      cu_df64.precision = Precision::DF64;
      validate_cuda_static(compile_cuda(g, cu_df64));
      CodegenOptions cu_tc = cu_f32;
      cu_tc.use_cuda_tensor_cores = true;
      validate_cuda_static(compile_cuda(g, cu_tc));
    }
  }

  std::string active_label() const {
    if (resolved == EvalBackend::MetalDF64) {
      return "metal-df64 (" + metal_device_name() + ")";
    }
    if (resolved == EvalBackend::MetalF32) {
      return "metal-f32 (" + metal_device_name() + ")";
    }
    if (resolved == EvalBackend::CudaF64) {
      return "cuda-f64 (" + cuda_device_name() + ")";
    }
    if (resolved == EvalBackend::CudaDF64) {
      return "cuda-df64 (" + cuda_device_name() + ")";
    }
    if (resolved == EvalBackend::CudaF32) {
      return "cuda-f32 (" + cuda_device_name() + ")";
    }
    if (resolved == EvalBackend::CudaTC) {
      return "cuda-tc (" + cuda_device_name() + ")";
    }
    if (resolved == EvalBackend::WebGpuF32) {
      return "webgpu-f32 (" + webgpu_device_name() + ")";
    }
    return SEL2METAL_CPU_LABEL;
  }

  double fd_step_for_hessian() const {
    if (is_f32_backend(resolved)) return 1e-3;
    if (is_df64_backend(resolved)) return 2e-5;
    return 1e-6;
  }

  bool sel_gradient_test(double grad_2norm, double objective) const {
    return sel2metal::sel_gradient_test(grad_2norm, objective, is_f32_backend(resolved));
  }

  double grad_tol() const {
    if (is_f32_backend(resolved)) return 5e-5;
    if (is_df64_backend(resolved)) return 1e-11;
    return 1e-12;
  }

  double line_search_ulp_tol() const {
    if (is_f32_backend(resolved)) return 1e-5;
    if (is_df64_backend(resolved)) return 1e-11;
    return 1e-13;
  }

  std::vector<std::vector<double>> eval(const ExecutionInputs& in) {
    ++calls;
    if (metal_runner) {
      return metal_runner->run(in);
    }
    if (cuda_runner) {
      return cuda_runner->run(in);
    }
    if (webgpu_runner) {
      return webgpu_runner->run(in);
    }
#ifdef FORCE_GPU_COMPUTATION
    throw std::logic_error("FORCE_GPU_COMPUTATION: a graph reached the CPU executor");
#else
    return execute_ir_cpu(graph, in);
#endif
  }
};

struct FlatParamLayout {
  size_t total_dim = 0;
  std::vector<size_t> offsets;
  std::vector<size_t> sizes;
  std::vector<MetalParamBounds> param_bounds;
  std::vector<double> lo;
  std::vector<double> hi;
  bool any_bounds = false;
  bool empty_box = false;      // some unknown's lower bound is above its upper bound

  explicit FlatParamLayout(const std::vector<ParamSpec>& params) {
    offsets.reserve(params.size());
    sizes.reserve(params.size());
    param_bounds.reserve(params.size());
    for (const auto& p : params) {
      size_t sz = static_cast<size_t>(shape_numel(p.shape));
      offsets.push_back(total_dim);
      sizes.push_back(sz);
      param_bounds.push_back(MetalParamBounds{p.lower_bound, p.upper_bound});
      total_dim += sz;
      if (p.has_bounds()) any_bounds = true;
      if (p.lower_bound > p.upper_bound) empty_box = true;
    }
    if (any_bounds || total_dim == 1) {
      lo.resize(total_dim);
      hi.resize(total_dim);
      for (size_t p = 0; p < params.size(); ++p) {
        std::fill_n(lo.begin() + static_cast<ptrdiff_t>(offsets[p]), sizes[p],
                    params[p].lower_bound);
        std::fill_n(hi.begin() + static_cast<ptrdiff_t>(offsets[p]), sizes[p],
                    params[p].upper_bound);
      }
    }
  }

  void project(std::vector<double>& x) const {
    if (!any_bounds) return;
    for (size_t i = 0; i < total_dim; ++i) {
      if (x[i] < lo[i]) x[i] = lo[i];
      if (x[i] > hi[i]) x[i] = hi[i];
    }
  }

  bool is_active_bound(size_t i, double xi, double gi) const {
    if (!any_bounds) return false;
    if (std::isfinite(lo[i]) && xi <= lo[i] + 1e-12 && gi > 0.0) return true;
    if (std::isfinite(hi[i]) && xi >= hi[i] - 1e-12 && gi < 0.0) return true;
    return false;
  }

  double projected_grad_2norm(const std::vector<double>& x, const std::vector<double>& g) const {
    if (g.size() < total_dim || x.size() < total_dim) return 0.0;
    double ss = 0.0;
    for (size_t i = 0; i < total_dim; ++i) {
      if (!is_active_bound(i, x[i], g[i])) ss += g[i] * g[i];
    }
    return std::sqrt(ss);
  }

  double projected_grad_inf(const std::vector<double>& x, const std::vector<double>& g) const {
    if (g.size() < total_dim || x.size() < total_dim) return 0.0;
    double mx = 0.0;
    for (size_t i = 0; i < total_dim; ++i) {
      double pg = is_active_bound(i, x[i], g[i]) ? 0.0 : g[i];
      mx = std::max(mx, std::abs(pg));
    }
    return mx;
  }

  std::vector<std::vector<double>> unflatten(const std::vector<double>& x) const {
    std::vector<std::vector<double>> out(sizes.size());
    for (size_t p = 0; p < sizes.size(); ++p) {
      out[p].assign(x.begin() + static_cast<ptrdiff_t>(offsets[p]),
                    x.begin() + static_cast<ptrdiff_t>(offsets[p] + sizes[p]));
    }
    return out;
  }

  std::vector<double> init_for_seed(const std::vector<ParamSpec>& params,
                                    bool use_random_seed,
                                    int seed) const {
    std::vector<double> x(total_dim, 0.0);
    for (size_t p = 0; p < params.size(); ++p) {
      const auto& ps = params[p];
      size_t off = offsets[p];
      size_t sz = sizes[p];
      if (!use_random_seed || ps.has_explicit_start) {
        std::copy(ps.init_values.begin(), ps.init_values.end(),
                  x.begin() + static_cast<ptrdiff_t>(off));
      } else {
        uint64_t s64 = 0x9E3779B97F4A7C15ULL ^
                       (static_cast<uint64_t>(seed + 100) * 0xBF58476D1CE4E5B9ULL) ^
                       (static_cast<uint64_t>(p + 1) * 0x94D049BB133111EBULL);
        std::mt19937_64 rng(s64);
        if (ps.init_kind == "glorot") {
          // sel's rule: normal / sqrt(last dimension), and zeros for a vector
          if (ps.shape.size() >= 2) {
            std::normal_distribution<double> dist(
                0.0, 1.0 / std::sqrt(static_cast<double>(ps.shape.back())));
            for (size_t k = 0; k < sz; ++k) x[off + k] = dist(rng);
          } else {
            std::fill(x.begin() + static_cast<ptrdiff_t>(off),
                      x.begin() + static_cast<ptrdiff_t>(off + sz), 0.0);
          }
        } else {
          std::normal_distribution<double> dist(0.0, 1.0);
          for (size_t k = 0; k < sz; ++k) x[off + k] = dist(rng);
        }
      }
    }
    project(x);
    return x;
  }
};

double dot_vec(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

double norm2_vec(const std::vector<double>& a) { return std::sqrt(dot_vec(a, a)); }

double max_abs_vec(const std::vector<double>& a) {
  double m = 0.0;
  for (double v : a) m = std::max(m, std::abs(v));
  return m;
}

struct ALContext {
  bool active = false;
  double scale = 1.0;
  double rho = 10.0;
  std::vector<double> lam;
  std::vector<double> mu;

  void apply_to(std::unordered_map<std::string, std::vector<double>>& in) const {
    if (!active) return;
    in["__al_scale"] = {scale};
    in["__al_rho"] = {rho};
    in["__al_inv_2rho"] = {rho > 0.0 ? (0.5 / rho) : 0.0};
    if (!lam.empty()) in["__al_lam"] = lam;
    if (!mu.empty()) in["__al_mu"] = mu;
  }
};

struct ValGrad {
  double loss = 0.0;
  double raw_obj = 0.0;
  std::vector<double> grad;
  std::vector<double> eq_res;
  std::vector<double> ineq_res;
};

// The observer of set_progress_observer, and the target it is told about.
std::function<void(const Progress&)> g_progress;
std::string g_progress_target;

ValGrad eval_val_grad(GraphRunner& runner,
                      const FlatParamLayout& layout,
                      const std::vector<double>& x,
                      const std::unordered_map<std::string, std::vector<double>>& extra_inputs = {},
                      const ALContext* al = nullptr,
                      bool has_eq = false,
                      bool has_ineq = false) {
  ExecutionInputs in;
  in.params = layout.unflatten(x);
  in.inputs = extra_inputs;
  if (al && al->active) al->apply_to(in.inputs);
  auto outs = runner.eval(in);

  ValGrad vg;
  vg.loss = outs[0][0];
  vg.raw_obj = outs[1][0];
  vg.grad.resize(layout.total_dim, 0.0);
  size_t np = layout.sizes.size();
  for (size_t p = 0; p < np; ++p) {
    const auto& gp = outs[2 + p];
    std::copy(gp.begin(), gp.end(), vg.grad.begin() + static_cast<ptrdiff_t>(layout.offsets[p]));
  }
  size_t cursor = 2 + np;
  if (has_eq && cursor < outs.size()) vg.eq_res = std::move(outs[cursor++]);
  if (has_ineq && cursor < outs.size()) vg.ineq_res = std::move(outs[cursor++]);
  if (g_progress) {
    Progress p;
    p.target = g_progress_target;
    p.evals = runner.calls;
    p.objective = vg.raw_obj;
    g_progress(p);
  }
  return vg;
}

// Evaluates exact full-dataset (or `measure_rows`-subsampled) expectation when minibatch index inputs exist!
ValGrad eval_full_dataset_val_grad(GraphRunner& runner,
                                   const FlatParamLayout& layout,
                                   const std::vector<double>& x,
                                   const ALContext* al = nullptr,
                                   bool has_eq = false,
                                   bool has_ineq = false,
                                   int measure_rows = 0) {
  std::vector<const InputSpec*> mb_specs;
  for (const auto& inp : runner.graph.inputs) {
    if (inp.is_minibatch_index && inp.dataset_rows > 0) {
      mb_specs.push_back(&inp);
    }
  }
  if (mb_specs.empty()) {
    return eval_val_grad(runner, layout, x, {}, al, has_eq, has_ineq);
  }

  int64_t N = mb_specs[0]->dataset_rows;
  int64_t B = shape_numel(mb_specs[0]->shape);
  int64_t num_tiles = 1;
  bool use_stride = false;
  int64_t stride = B;

  if (measure_rows > 0 && measure_rows < N) {
    num_tiles = std::max<int64_t>(1, (measure_rows + B - 1) / B);
    use_stride = true;
    stride = std::max<int64_t>(1, N / num_tiles);
  } else if (N > 16384) {
    // Cap witness measurement on huge corpora (e.g. 1.1M Shakespeare windows) to 64 deterministic tiles
    num_tiles = 64;
    use_stride = true;
    stride = std::max<int64_t>(1, N / num_tiles);
  } else {
    int64_t g = std::gcd(N, B);
    num_tiles = N / g;
  }

  ValGrad acc;
  acc.grad.assign(layout.total_dim, 0.0);
  for (int64_t t = 0; t < num_tiles; ++t) {
    std::unordered_map<std::string, std::vector<double>> mb_in;
    for (const auto* spec : mb_specs) {
      int64_t bsz = shape_numel(spec->shape);
      std::vector<double> idx(static_cast<size_t>(bsz));
      int64_t base = use_stride ? ((t * stride) % spec->dataset_rows) : (t * bsz);
      for (int64_t b = 0; b < bsz; ++b) {
        idx[static_cast<size_t>(b)] = static_cast<double>((base + b) % spec->dataset_rows);
      }
      mb_in[spec->name] = std::move(idx);
    }
    ValGrad step_vg = eval_val_grad(runner, layout, x, mb_in, al, has_eq, has_ineq);
    acc.loss += step_vg.loss;
    acc.raw_obj += step_vg.raw_obj;
    for (size_t i = 0; i < layout.total_dim; ++i) {
      acc.grad[i] += step_vg.grad[i];
    }
    if (t == 0) {
      acc.eq_res = step_vg.eq_res;
      acc.ineq_res = step_vg.ineq_res;
    } else {
      for (size_t i = 0; i < acc.eq_res.size() && i < step_vg.eq_res.size(); ++i) {
        acc.eq_res[i] += step_vg.eq_res[i];
      }
      for (size_t i = 0; i < acc.ineq_res.size() && i < step_vg.ineq_res.size(); ++i) {
        acc.ineq_res[i] += step_vg.ineq_res[i];
      }
    }
  }
  double inv = 1.0 / static_cast<double>(num_tiles);
  acc.loss *= inv;
  acc.raw_obj *= inv;
  for (double& v : acc.grad) v *= inv;
  for (double& v : acc.eq_res) v *= inv;
  for (double& v : acc.ineq_res) v *= inv;
  return acc;
}

double max_constraint_viol(const ValGrad& vg) {
  double v = 0.0;
  for (double r : vg.eq_res) v = std::max(v, std::abs(r));
  for (double r : vg.ineq_res) v = std::max(v, std::max(0.0, r));
  return v;
}

// ------------------------------------------------------------------ Inner Solvers

// Is the objective quadratic (a constant Hessian: least squares, a PDE
// energy)? Two more gradients along one direction say: the gradient's change
// over two steps is twice its change over one.
bool objective_is_quadratic(GraphRunner& runner,
                            const FlatParamLayout& layout,
                            const std::vector<double>& x,
                            const ValGrad& vg,
                            const ALContext* al,
                            bool has_eq,
                            bool has_ineq) {
  const size_t D = layout.total_dim;
  if (layout.any_bounds || has_ineq || is_f32_backend(runner.resolved)) return false;
  std::vector<double> vp(D), x1(D), x2(D);
  double vn2 = 0.0;
  for (size_t i = 0; i < D; ++i) {
    vp[i] = std::sin(0.73 * static_cast<double>(i + 1));
    vn2 += vp[i] * vp[i];
  }
  double sc = 1.0 / std::max(1e-12, std::sqrt(vn2));
  for (size_t i = 0; i < D; ++i) {
    vp[i] *= sc;
    x1[i] = x[i] + vp[i];
    x2[i] = x[i] + 2.0 * vp[i];
  }
  ValGrad vg1 = eval_full_dataset_val_grad(runner, layout, x1, al, has_eq, has_ineq);
  ValGrad vg2 = eval_full_dataset_val_grad(runner, layout, x2, al, has_eq, has_ineq);
  double max_h1 = 0.0, max_diff = 0.0;
  bool fin = true;
  for (size_t i = 0; i < D; ++i) {
    double h1 = vg1.grad[i] - vg.grad[i];
    double h2 = 0.5 * (vg2.grad[i] - vg.grad[i]);
    if (!std::isfinite(h1) || !std::isfinite(h2)) {
      fin = false;
      break;
    }
    max_h1 = std::max(max_h1, std::abs(h1));
    max_diff = std::max(max_diff, std::abs(h1 - h2));
  }
  return fin && max_diff <= 1e-8 * (max_h1 + 1e-12);
}

int run_newton_cg_stage(GraphRunner& runner,
                        const FlatParamLayout& layout,
                        std::vector<double>& x,
                        ValGrad& vg,
                        int max_iters,
                        double tol,
                        const ALContext* al,
                        bool has_eq,
                        bool has_ineq,
                        int quadratic_cg_budget = 0,
                        int* cg_steps = nullptr);

int run_lbfgs_stage(GraphRunner& runner,
                    const FlatParamLayout& layout,
                    std::vector<double>& x,
                    ValGrad& vg,
                    int max_iters,
                    double tol,
                    const ALContext* al = nullptr,
                    bool has_eq = false,
                    bool has_ineq = false) {
  const size_t D = layout.total_dim;
  const size_t m_hist = 30;    // sel hands scipy the same: maxcor=30
  // A curvature pair (s, y) is kept while s.y is positive at all, as scipy's
  // L-BFGS-B keeps it. The cosine of the angle between s and y is about
  // 2 / sqrt(condition number) at worst, so asking for 1e-4 threw away the
  // pairs an ill-conditioned problem is solved by: kan.sel took 23,455
  // iterations where sel takes 3,525, and ran out of its 8,000. Inside an
  // augmented Lagrangian the old bar stays: without it one of the fuzzer's
  // constrained problems (bilin, seed 18) stops infeasible.
  const double pair_angle = al ? 1e-4 : 1e-12;
  struct Pair {
    std::vector<double> s;
    std::vector<double> y;
    double rho = 0.0;
  };
  std::deque<Pair> hist;

  vg = eval_full_dataset_val_grad(runner, layout, x, al, has_eq, has_ineq);
  int iters_used = 0;

  // Stop when a step no longer lowers the objective: by at most ftol times
  // the objective's own size. sel hands scipy's L-BFGS-B the same number
  // (sel/values.py, Precision.ftol), where it multiplies max(|f|, 1); the 1
  // is left out here so that an objective scaled by 1e-9 stops where the
  // unscaled one does (the certification fuzzer's "scaled" family). Without
  // this rule the only stop was the gradient test, 1e-12 in float64, which
  // rounding can put out of reach: video.sel's gradient settles near 1.6e-10
  // and the stage ran all 2,500 steps where sel takes 305. Inside an
  // augmented Lagrangian the loss changes meaning between rounds and the
  // rule is not applied: two of the fuzzer's constrained problems stopped
  // short with it.
  const double ftol = is_f32_backend(runner.resolved) ? 3e-8 : 1e-15;

  // A quadratic with no constraints is conjugate gradients' problem: each CG
  // step costs one gradient, as an L-BFGS step does, and no method that
  // builds its steps from gradients does better on a quadratic. On
  // video.sel (73,728 unknowns) this stage's own steps were still going
  // after 2,500; scipy's L-BFGS-B, which sel uses, takes 305.
  if (!al && objective_is_quadratic(runner, layout, x, vg, al, has_eq, has_ineq)) {
    int steps = 0;
    run_newton_cg_stage(runner, layout, x, vg, 2, tol, al, has_eq, has_ineq, max_iters, &steps);
    if (layout.projected_grad_inf(x, vg.grad) <= tol) {
      return steps;
    }
    iters_used += steps;
  }

  for (int it = 0; it < max_iters; ++it) {
    double pg_inf = layout.projected_grad_inf(x, vg.grad);
    if (pg_inf <= tol) break;
    ++iters_used;

    std::vector<bool> active(D, false);
    if (layout.any_bounds) {
      for (size_t i = 0; i < D; ++i) {
        active[i] = layout.is_active_bound(i, x[i], vg.grad[i]);
      }
    }

    std::vector<double> q = vg.grad;
    for (size_t i = 0; i < D; ++i) {
      if (active[i]) q[i] = 0.0;
    }

    std::vector<double> rho_h(hist.size(), 0.0);
    for (size_t j = 0; j < hist.size(); ++j) {
      const auto& pr = hist[j];
      double sy_f = 0.0, ss_f = 0.0, yy_f = 0.0;
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) {
          sy_f += pr.s[i] * pr.y[i];
          ss_f += pr.s[i] * pr.s[i];
          yy_f += pr.y[i] * pr.y[i];
        }
      }
      if (sy_f > pair_angle * std::sqrt(ss_f * yy_f)) {
        rho_h[j] = 1.0 / sy_f;
      }
    }

    std::vector<double> alpha_h(hist.size(), 0.0);
    for (int j = static_cast<int>(hist.size()) - 1; j >= 0; --j) {
      size_t uj = static_cast<size_t>(j);
      if (rho_h[uj] == 0.0) continue;
      const auto& pr = hist[uj];
      double sq = 0.0;
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) sq += pr.s[i] * q[i];
      }
      alpha_h[uj] = rho_h[uj] * sq;
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) q[i] -= alpha_h[uj] * pr.y[i];
      }
    }

    double gamma = 1.0;
    bool have_gamma = false;
    for (int j = static_cast<int>(hist.size()) - 1; j >= 0; --j) {
      size_t uj = static_cast<size_t>(j);
      if (rho_h[uj] == 0.0) continue;
      const auto& last = hist[uj];
      double sy = 0.0, yy = 0.0;
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) {
          sy += last.s[i] * last.y[i];
          yy += last.y[i] * last.y[i];
        }
      }
      if (sy > 1e-14 && yy > 1e-14) {
        double hi_cap = (hist.size() <= 3) ? 10.0 : 1e6;
        gamma = std::clamp(sy / yy, 1e-6, hi_cap);
        have_gamma = true;
        break;
      }
    }
    if (!have_gamma) {
      double qq = 0.0;
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) qq += q[i] * q[i];
      }
      double qn = std::sqrt(qq);
      if (qn > 1.0) gamma = 1.0 / qn;
    }

    std::vector<double> r(D, 0.0);
    for (size_t i = 0; i < D; ++i) {
      if (!active[i]) r[i] = gamma * q[i];
    }

    for (size_t j = 0; j < hist.size(); ++j) {
      if (rho_h[j] == 0.0) continue;
      const auto& pr = hist[j];
      double yr = 0.0;
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) yr += pr.y[i] * r[i];
      }
      double beta = rho_h[j] * yr;
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) r[i] += pr.s[i] * (alpha_h[j] - beta);
      }
    }

    std::vector<double> dir(D, 0.0);
    for (size_t i = 0; i < D; ++i) {
      dir[i] = active[i] ? 0.0 : -r[i];
    }

    double g_dot_d = dot_vec(vg.grad, dir);
    if (!(g_dot_d < -1e-15 * norm2_vec(vg.grad) * norm2_vec(dir))) {
      hist.clear();
      double dn2 = 0.0;
      for (size_t i = 0; i < D; ++i) {
        dir[i] = active[i] ? 0.0 : -vg.grad[i];
        dn2 += dir[i] * dir[i];
      }
      double dn = std::sqrt(dn2);
      if (dn > 1.0) {
        for (double& v : dir) v /= dn;
      }
      g_dot_d = dot_vec(vg.grad, dir);
      if (!(g_dot_d < 0.0)) break;
    }

    // Cap early quasi-Newton step length before curvature history matures
    if (hist.size() <= 3) {
      double dn = norm2_vec(dir);
      double max_early = 1.0 + norm2_vec(x);
      if (dn > max_early) {
        double sc = max_early / dn;
        for (double& v : dir) v *= sc;
      }
    }

    double step = 1.0;
    const double c1 = 1e-4;
    const double c2 = 0.9;
    bool accepted = false;
    std::vector<double> x_cand(D);
    ValGrad vg_cand;

    // Projected Strong-Wolfe + Armijo line search
    auto eval_step = [&](double alpha, std::vector<double>& xc, ValGrad& vgc,
                         double& dir_deriv, double& cand_slope, double& sn2) {
      for (size_t i = 0; i < D; ++i) xc[i] = x[i] + alpha * dir[i];
      layout.project(xc);
      dir_deriv = 0.0;
      sn2 = 0.0;
      for (size_t i = 0; i < D; ++i) {
        double dx = xc[i] - x[i];
        dir_deriv += vg.grad[i] * dx;
        sn2 += dx * dx;
      }
      if (sn2 == 0.0) return false;
      vgc = eval_full_dataset_val_grad(runner, layout, xc, al, has_eq, has_ineq);
      cand_slope = 0.0;
      for (size_t i = 0; i < D; ++i) {
        cand_slope += vgc.grad[i] * (xc[i] - x[i]);
      }
      return std::isfinite(vgc.loss);
    };

    double ulp_tol = runner.line_search_ulp_tol() * (1.0 + std::abs(vg.loss));
    double best_armijo_loss = std::numeric_limits<double>::infinity();
    std::vector<double> best_armijo_x;
    ValGrad best_armijo_vg;

    double alo = 0.0, flo = vg.loss;
    double ahi = 0.0;
    bool have_bracket = false;

    for (int ls = 0; ls < 12; ++ls) {
      double directional = 0.0, cand_slope = 0.0, sn2 = 0.0;
      if (!eval_step(step, x_cand, vg_cand, directional, cand_slope, sn2)) {
        ahi = step;
        have_bracket = true;
        break;
      }
      double cand_pg = layout.projected_grad_inf(x_cand, vg_cand.grad);
      bool armijo_ok = (vg_cand.loss <= vg.loss + c1 * directional) ||
                       (vg_cand.loss <= vg.loss + ulp_tol && cand_pg < 0.9 * pg_inf);
      if (armijo_ok && vg_cand.loss < best_armijo_loss) {
        best_armijo_loss = vg_cand.loss;
        best_armijo_x = x_cand;
        best_armijo_vg = vg_cand;
      }
      if (!armijo_ok || (ls > 0 && vg_cand.loss >= flo)) {
        ahi = step;
        have_bracket = true;
        break;
      }
      if (std::abs(cand_slope) <= c2 * std::abs(directional)) {
        accepted = true;
        break;
      }
      if (cand_slope >= 0.0) {
        ahi = alo;
        alo = step;
        flo = vg_cand.loss;
        have_bracket = true;
        break;
      }
      alo = step;
      flo = vg_cand.loss;
      step *= 2.0;
    }

    if (!accepted && have_bracket) {
      for (int zm = 0; zm < 24; ++zm) {
        double aj = 0.5 * (alo + ahi);
        if (std::abs(ahi - alo) <= 1e-14 * (1.0 + aj)) break;
        double directional = 0.0, cand_slope = 0.0, sn2 = 0.0;
        if (!eval_step(aj, x_cand, vg_cand, directional, cand_slope, sn2)) {
          ahi = aj;
          continue;
        }
        double cand_pg = layout.projected_grad_inf(x_cand, vg_cand.grad);
        bool armijo_ok = (vg_cand.loss <= vg.loss + c1 * directional) ||
                         (vg_cand.loss <= vg.loss + ulp_tol && cand_pg < 0.9 * pg_inf);
        if (armijo_ok && vg_cand.loss < best_armijo_loss) {
          best_armijo_loss = vg_cand.loss;
          best_armijo_x = x_cand;
          best_armijo_vg = vg_cand;
        }
        if (!armijo_ok || vg_cand.loss >= flo) {
          ahi = aj;
        } else {
          if (std::abs(cand_slope) <= c2 * std::abs(directional)) {
            accepted = true;
            break;
          }
          if (cand_slope * (ahi - alo) >= 0.0) {
            ahi = alo;
          }
          alo = aj;
          flo = vg_cand.loss;
        }
      }
    }

    if (!accepted && !best_armijo_x.empty()) {
      x_cand = std::move(best_armijo_x);
      vg_cand = std::move(best_armijo_vg);
      accepted = true;
    }

    if (!accepted) {
      if (!hist.empty()) {
        hist.clear();
        continue;
      }
      break;
    }

    std::vector<double> s_vec(D), y_vec(D);
    double s_norm2 = 0.0;
    for (size_t i = 0; i < D; ++i) {
      s_vec[i] = x_cand[i] - x[i];
      y_vec[i] = vg_cand.grad[i] - vg.grad[i];
      s_norm2 += s_vec[i] * s_vec[i];
    }
    double sy = dot_vec(s_vec, y_vec);
    double sn = std::sqrt(s_norm2);
    double yn = norm2_vec(y_vec);

    const double f_before = vg.loss;
    x = std::move(x_cand);
    vg = std::move(vg_cand);

    if (sy > (al ? 1e-6 : pair_angle) * sn * yn) {
      if (hist.size() >= m_hist) hist.pop_front();
      hist.push_back(Pair{std::move(s_vec), std::move(y_vec), 1.0 / sy});
    }

    if (sn <= 1e-15 * (1.0 + norm2_vec(x))) break;
    if (!al && f_before - vg.loss <= ftol * std::max(std::abs(f_before), std::abs(vg.loss))) break;
  }

  return iters_used;
}

// Matrix-free Truncated Conjugate Gradient Newton for D > 256
// The most unknowns a quadratic is solved for directly: its Hessian is D x D
// doubles, 1 GB at this size.
constexpr size_t kDenseQuadraticMaxDim = 11585;

// A quadratic objective that conjugate gradients did not finish (an
// ill-conditioned least-squares problem: maxwell.sel's 9,216 Chebyshev
// coefficients are still far from the minimum after 50,000 CG steps). Its
// Hessian is constant, so build it from D gradients, factor it once, and
// solve; each further round is one gradient and one back-substitution, and
// removes what rounding left. Returns the rounds that moved x.
int solve_quadratic_dense(GraphRunner& runner,
                          const FlatParamLayout& layout,
                          std::vector<double>& x,
                          ValGrad& vg,
                          double tol,
                          const ALContext* al,
                          bool has_eq,
                          bool has_ineq) {
  const size_t D = layout.total_dim;
  std::vector<double> H(D * D);
  {
    std::vector<double> xp = x;
    for (size_t i = 0; i < D; ++i) {
      xp[i] = x[i] + 1.0;
      ValGrad g = eval_full_dataset_val_grad(runner, layout, xp, al, has_eq, has_ineq);
      xp[i] = x[i];
      double* col = H.data() + i * D;
      for (size_t j = 0; j < D; ++j) col[j] = g.grad[j] - vg.grad[j];
    }
  }
  double max_diag = 0.0;
  for (size_t i = 0; i < D; ++i) {
    for (size_t j = i + 1; j < D; ++j) {
      double m = 0.5 * (H[i * D + j] + H[j * D + i]);
      H[i * D + j] = m;
      H[j * D + i] = m;
    }
    if (!std::isfinite(H[i * D + i])) return 0;
    max_diag = std::max(max_diag, std::abs(H[i * D + i]));
  }
  if (max_diag == 0.0) return 0;

  // Cholesky reads and writes one triangle (column-major 'L': H[c * D + r]
  // with r >= c). The other triangle and a copy of the diagonal still hold
  // the matrix if it fails, which it does when the problem leaves a
  // direction undetermined; then a ridge is added and it is tried again.
  std::vector<double> diag(D);
  for (size_t i = 0; i < D; ++i) diag[i] = H[i * D + i];
  __LAPACK_int n = static_cast<__LAPACK_int>(D), info = 1, nrhs = 1;
  char uplo = 'L';
  for (int attempt = 0; attempt < 8 && info != 0; ++attempt) {
    double ridge = attempt == 0 ? 0.0 : max_diag * 1e-14 * std::pow(100.0, attempt - 1);
    if (attempt > 0) {
      for (size_t c = 0; c < D; ++c) {
        for (size_t r = c + 1; r < D; ++r) H[c * D + r] = H[r * D + c];
      }
    }
    for (size_t i = 0; i < D; ++i) H[i * D + i] = diag[i] + ridge;
    dpotrf_(&uplo, &n, H.data(), &n, &info);
  }
  if (info != 0) return 0;

  int rounds = 0;
  double pg = layout.projected_grad_inf(x, vg.grad);
  for (int round = 0; round < 6 && pg > tol; ++round) {
    std::vector<double> step(D);
    for (size_t i = 0; i < D; ++i) step[i] = -vg.grad[i];
    dpotrs_(&uplo, &n, &nrhs, H.data(), &n, step.data(), &n, &info);
    if (info != 0) break;
    std::vector<double> x_cand(D);
    bool finite = true;
    for (size_t i = 0; i < D; ++i) {
      x_cand[i] = x[i] + step[i];
      finite = finite && std::isfinite(x_cand[i]);
    }
    if (!finite) break;
    ValGrad vg_cand = eval_full_dataset_val_grad(runner, layout, x_cand, al, has_eq, has_ineq);
    double pg_cand = layout.projected_grad_inf(x_cand, vg_cand.grad);
    if (!std::isfinite(vg_cand.loss) || !(pg_cand < pg)) break;
    x = std::move(x_cand);
    vg = std::move(vg_cand);
    pg = pg_cand;
    ++rounds;
  }
  return rounds;
}

// quadratic_cg_budget: when positive and the objective is quadratic, the most
// CG steps in all (the L-BFGS stage hands a quadratic here with its own step
// limit); otherwise 1,200 in the first round and 600 in the second.
int run_newton_cg_stage(GraphRunner& runner,
                        const FlatParamLayout& layout,
                        std::vector<double>& x,
                        ValGrad& vg,
                        int max_iters,
                        double tol,
                        const ALContext* al,
                        bool has_eq,
                        bool has_ineq,
                        int quadratic_cg_budget,
                        int* cg_steps) {
  const size_t D = layout.total_dim;
  vg = eval_full_dataset_val_grad(runner, layout, x, al, has_eq, has_ineq);
  int iters_used = 0;
  const double base_h = runner.fd_step_for_hessian();

  bool is_quadratic =
      objective_is_quadratic(runner, layout, x, vg, al, has_eq, has_ineq);

  for (int it = 0; it < max_iters; ++it) {
    double pg_inf = layout.projected_grad_inf(x, vg.grad);
    if (pg_inf <= tol) break;
    if (is_quadratic && it >= 2) {
      is_quadratic = false;
    }
    ++iters_used;

    std::vector<bool> active(D, false);
    if (layout.any_bounds) {
      for (size_t i = 0; i < D; ++i) active[i] = layout.is_active_bound(i, x[i], vg.grad[i]);
    }

    std::vector<double> r(D, 0.0);
    for (size_t i = 0; i < D; ++i) r[i] = active[i] ? 0.0 : -vg.grad[i];
    std::vector<double> p = r;
    std::vector<double> dir(D, 0.0);
    double rr = dot_vec(r, r);
    double r0_norm = std::sqrt(rr);
    double cg_tol = is_quadratic ? std::max(tol * 0.1, 1e-10 * r0_norm)
                                 : (std::min(0.1, std::sqrt(r0_norm)) * r0_norm);
    int max_cg = is_quadratic
                     ? static_cast<int>(std::min<size_t>(D, (it == 0) ? 1200 : 600))
                     : static_cast<int>(std::min<size_t>(D, 60));
    if (is_quadratic && quadratic_cg_budget > 0) {
      max_cg = static_cast<int>(std::min<size_t>(
          D, static_cast<size_t>(std::max(1, it == 0 ? (2 * quadratic_cg_budget) / 3
                                                     : quadratic_cg_budget / 3))));
    }

    std::vector<double> xp(D), xm(D);
    bool cg_ran_out = true;
    for (int cg = 0; cg < max_cg; ++cg) {
      double pn = norm2_vec(p);
      if (pn <= 1e-30) { cg_ran_out = false; break; }
      std::vector<double> Hp(D, 0.0);
      if (is_quadratic) {
        double h = 1.0 / pn;
        for (size_t i = 0; i < D; ++i) xp[i] = x[i] + h * p[i];
        ValGrad vgp = eval_full_dataset_val_grad(runner, layout, xp, al, has_eq, has_ineq);
        for (size_t i = 0; i < D; ++i) {
          if (!active[i]) Hp[i] = (vgp.grad[i] - vg.grad[i]) * pn;
        }
      } else if (!is_f32_backend(runner.resolved)) {
        double h = 1e-7 * (1.0 + norm2_vec(x)) / pn;
        for (size_t i = 0; i < D; ++i) xp[i] = x[i] + h * p[i];
        ValGrad vgp = eval_full_dataset_val_grad(runner, layout, xp, al, has_eq, has_ineq);
        double inv_h = 1.0 / h;
        for (size_t i = 0; i < D; ++i) {
          if (!active[i]) Hp[i] = (vgp.grad[i] - vg.grad[i]) * inv_h + 1e-8 * p[i];
        }
      } else {
        double h = base_h * (1.0 + norm2_vec(x)) / pn;
        for (size_t i = 0; i < D; ++i) {
          xp[i] = x[i] + h * p[i];
          xm[i] = x[i] - h * p[i];
        }
        ValGrad vgp = eval_full_dataset_val_grad(runner, layout, xp, al, has_eq, has_ineq);
        ValGrad vgm = eval_full_dataset_val_grad(runner, layout, xm, al, has_eq, has_ineq);
        double inv_2h = 1.0 / (2.0 * h);
        for (size_t i = 0; i < D; ++i) {
          if (!active[i]) Hp[i] = (vgp.grad[i] - vgm.grad[i]) * inv_2h + 1e-8 * p[i];
        }
      }
      double pHp = dot_vec(p, Hp);
      if (pHp <= 1e-18 * pn * pn) {
        if (cg == 0) dir = r;
        cg_ran_out = false;
        break;
      }
      double alpha = rr / pHp;
      for (size_t i = 0; i < D; ++i) {
        dir[i] += alpha * p[i];
        r[i] -= alpha * Hp[i];
      }
      double rr_new = dot_vec(r, r);
      if (cg_steps) ++*cg_steps;
      if (std::sqrt(rr_new) <= cg_tol) { cg_ran_out = false; break; }
      double beta = rr_new / rr;
      for (size_t i = 0; i < D; ++i) p[i] = r[i] + beta * p[i];
      rr = rr_new;
    }

    if (dot_vec(vg.grad, dir) >= 0.0) {
      for (size_t i = 0; i < D; ++i) dir[i] = active[i] ? 0.0 : -vg.grad[i];
    }

    double step = 1.0;
    bool accepted = false;
    std::vector<double> x_cand(D);
    ValGrad vg_cand;
    for (int ls = 0; ls < 40; ++ls) {
      for (size_t i = 0; i < D; ++i) x_cand[i] = x[i] + step * dir[i];
      layout.project(x_cand);
      double directional = 0.0, step_norm = 0.0;
      for (size_t i = 0; i < D; ++i) {
        double dx = x_cand[i] - x[i];
        directional += vg.grad[i] * dx;
        step_norm += dx * dx;
      }
      if (step_norm == 0.0) {
        step *= 0.5;
        continue;
      }
      vg_cand = eval_full_dataset_val_grad(runner, layout, x_cand, al, has_eq, has_ineq);
      double ulp_tol = runner.line_search_ulp_tol() * (1.0 + std::abs(vg.loss));
      double cand_pg = layout.projected_grad_inf(x_cand, vg_cand.grad);
      if (std::isfinite(vg_cand.loss) &&
          (vg_cand.loss <= vg.loss + 1e-4 * directional ||
           (vg_cand.loss <= vg.loss + ulp_tol && cand_pg < 0.9 * pg_inf))) {
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted) break;
    x = std::move(x_cand);
    vg = std::move(vg_cand);

    // CG ran out of steps on a quadratic: more of them will not finish it
    // (see solve_quadratic_dense), so solve it directly when it fits.
    if (is_quadratic && cg_ran_out && D <= kDenseQuadraticMaxDim &&
        layout.projected_grad_inf(x, vg.grad) > tol) {
      iters_used += solve_quadratic_dense(runner, layout, x, vg, tol, al, has_eq, has_ineq);
      break;
    }
  }
  return iters_used;
}

void sym_eigh(size_t n, const std::vector<double>& sym_mat, std::vector<double>& evals,
              std::vector<double>& evecs_cm);

int run_newton_stage(GraphRunner& runner,
                     const FlatParamLayout& layout,
                     std::vector<double>& x,
                     ValGrad& vg,
                     int max_iters,
                     double tol,
                     const ALContext* al = nullptr,
                     bool has_eq = false,
                     bool has_ineq = false) {
  const size_t D = layout.total_dim;
  if (D > 512) {
    return run_newton_cg_stage(runner, layout, x, vg, max_iters, tol, al, has_eq, has_ineq);
  }

  vg = eval_full_dataset_val_grad(runner, layout, x, al, has_eq, has_ineq);
  int iters_used = 0;
  const double base_h = runner.fd_step_for_hessian();

  for (int it = 0; it < max_iters; ++it) {
    double pg_inf = layout.projected_grad_inf(x, vg.grad);
    if (pg_inf <= tol) break;
    ++iters_used;

    std::vector<bool> active(D, false);
    if (layout.any_bounds) {
      for (size_t i = 0; i < D; ++i) {
        active[i] = layout.is_active_bound(i, x[i], vg.grad[i]);
      }
    }

    std::vector<double> H(D * D, 0.0);
    std::vector<double> xp = x;
    for (size_t j = 0; j < D; ++j) {
      if (active[j]) continue;
      double h = base_h * std::max(1.0, std::abs(x[j]));
      double orig = xp[j];
      xp[j] = orig + h;
      ValGrad vgp = eval_full_dataset_val_grad(runner, layout, xp, al, has_eq, has_ineq);
      xp[j] = orig - h;
      ValGrad vgm = eval_full_dataset_val_grad(runner, layout, xp, al, has_eq, has_ineq);
      xp[j] = orig;

      double inv_2h = 1.0 / (2.0 * h);
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) {
          H[i * D + j] = (vgp.grad[i] - vgm.grad[i]) * inv_2h;
        }
      }
    }

    for (size_t i = 0; i < D; ++i) {
      for (size_t j = i + 1; j < D; ++j) {
        double sym = 0.5 * (H[i * D + j] + H[j * D + i]);
        H[i * D + j] = sym;
        H[j * D + i] = sym;
      }
      if (active[i]) H[i * D + i] = 1.0;
    }

    static const double damps[] = {0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 1e3};
    std::vector<double> dir(D, 0.0);
    bool solved = false;
    __LAPACK_int n_lapack = static_cast<__LAPACK_int>(D);
    __LAPACK_int nrhs = 1;

    for (double damp : damps) {
      if (damp > 0.0 && !solved) {
        // The Hessian is not positive definite. Adding a multiple of the
        // identity until it is makes the step along a direction of negative
        // curvature tiny (curvature -2 needs a shift of 10, and the step is
        // then an eighth of the gradient), so a start a hair off a saddle
        // crept away from it and ran out of iterations. Take the Newton step
        // in the Hessian's own directions with each curvature's size instead
        // (|lambda| for lambda): downhill along every one of them, and a
        // full step away from the saddle along the negative ones.
        std::vector<double> w, V;
        bool have = true;
        try {
          sym_eigh(D, H, w, V);
        } catch (const std::exception&) {
          have = false;
        }
        double wmax = 0.0;
        for (double e : w) wmax = std::max(wmax, std::abs(e));
        if (have && std::isfinite(wmax) && wmax > 0.0) {
          const double floor = 1e-8 * wmax;
          std::vector<double> rhs(D, 0.0);
          for (size_t k = 0; k < D; ++k) {
            double proj = 0.0;
            for (size_t i = 0; i < D; ++i) {
              if (!active[i]) proj += V[k * D + i] * vg.grad[i];
            }
            const double scale = proj / std::max(std::abs(w[k]), floor);
            for (size_t i = 0; i < D; ++i) rhs[i] -= V[k * D + i] * scale;
          }
          bool finite = true;
          for (size_t i = 0; i < D; ++i) {
            if (active[i]) rhs[i] = 0.0;
            finite = finite && std::isfinite(rhs[i]);
          }
          if (finite && dot_vec(vg.grad, rhs) < 0.0) {
            dir = std::move(rhs);
            solved = true;
            break;
          }
        }
      }
      std::vector<double> A = H;
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) A[i * D + i] += damp;
      }
      __LAPACK_int info = 0;
      char uplo = 'U';
      dpotrf_(&uplo, &n_lapack, A.data(), &n_lapack, &info);
      if (info == 0) {
        std::vector<double> rhs(D, 0.0);
        for (size_t i = 0; i < D; ++i) {
          rhs[i] = active[i] ? 0.0 : -vg.grad[i];
        }
        dpotrs_(&uplo, &n_lapack, &nrhs, A.data(), &n_lapack, rhs.data(), &n_lapack, &info);
        if (info == 0) {
          double gd = dot_vec(vg.grad, rhs);
          if (gd < 0.0) {
            dir = std::move(rhs);
            solved = true;
            break;
          }
        }
      }
    }

    if (!solved) {
      for (size_t i = 0; i < D; ++i) dir[i] = active[i] ? 0.0 : -vg.grad[i];
    }

    double step = 1.0;
    bool accepted = false;
    std::vector<double> x_cand(D);
    ValGrad vg_cand;
    for (int ls = 0; ls < 40; ++ls) {
      for (size_t i = 0; i < D; ++i) x_cand[i] = x[i] + step * dir[i];
      layout.project(x_cand);

      double directional = 0.0;
      double step_norm = 0.0;
      for (size_t i = 0; i < D; ++i) {
        double dx = x_cand[i] - x[i];
        directional += vg.grad[i] * dx;
        step_norm += dx * dx;
      }
      if (step_norm == 0.0) {
        step *= 0.5;
        continue;
      }

      vg_cand = eval_full_dataset_val_grad(runner, layout, x_cand, al, has_eq, has_ineq);
      double ulp_tol = runner.line_search_ulp_tol() * (1.0 + std::abs(vg.loss));
      double cand_pg = layout.projected_grad_inf(x_cand, vg_cand.grad);
      if (std::isfinite(vg_cand.loss) &&
          (vg_cand.loss <= vg.loss + 1e-4 * directional ||
           (vg_cand.loss <= vg.loss + ulp_tol && cand_pg < 0.9 * pg_inf))) {
        accepted = true;
        break;
      }
      step *= 0.5;
    }

    if (!accepted) break;
    double diff = 0.0;
    for (size_t i = 0; i < D; ++i) diff += (x_cand[i] - x[i]) * (x_cand[i] - x[i]);
    x = std::move(x_cand);
    vg = std::move(vg_cand);
    if (std::sqrt(diff) <= 1e-15 * (1.0 + norm2_vec(x))) break;
  }

  return iters_used;
}

struct FirstOrderState {
  bool active = false;
  bool has_adam_moments = false;
  int step_offset = 0;
  std::vector<double> m;
  std::vector<double> v;
};

double scheduled_lr(double base_lr, int t, int total_steps, int warmup_steps, bool cosine_decay,
                    double min_lr_ratio = 0.0) {
  if (warmup_steps > 0 && t <= warmup_steps) {
    return base_lr * (static_cast<double>(t) / static_cast<double>(warmup_steps));
  }
  if (cosine_decay && total_steps > warmup_steps) {
    double prog = static_cast<double>(t - warmup_steps) /
                  static_cast<double>(std::max(1, total_steps - warmup_steps));
    prog = std::clamp(prog, 0.0, 1.0);
    if (min_lr_ratio == 0.0) {
      return 0.5 * base_lr * (1.0 + std::cos(kPi * prog));
    }
    double c = 0.5 * (1.0 + std::cos(kPi * prog));
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * c);
  }
  return base_lr;
}

int run_first_order_stage(GraphRunner& runner,
                          const FlatParamLayout& layout,
                          std::vector<double>& x,
                          ValGrad& vg,
                          const std::string& method,
                          double base_lr,
                          int steps,
                          int seed,
                          const StrategySpec& strat,
                          const ALContext* al = nullptr,
                          bool has_eq = false,
                          bool has_ineq = false,
                          FirstOrderState* opt_state = nullptr,
                          bool final_eval = true) {
  const size_t D = layout.total_dim;
  const bool is_adam = (method == "adam");
  std::vector<double> m =
      (opt_state != nullptr && opt_state->m.size() == D) ? std::move(opt_state->m)
                                                           : std::vector<double>(D, 0.0);
  std::vector<double> v;
  if (is_adam) {
    v = (opt_state != nullptr && opt_state->v.size() == D) ? std::move(opt_state->v)
                                                           : std::vector<double>(D, 0.0);
  }
  const int step_offset =
      (opt_state != nullptr) ? std::max(0, opt_state->step_offset) : std::max(0, strat.opt_step_offset);
  const int schedule_total =
      (strat.opt_horizon_steps > 0) ? strat.opt_horizon_steps : (step_offset + steps);
  const double beta1 = 0.9;
  const double beta2 = 0.999;
  const double eps = 1e-8;

  std::vector<const InputSpec*> mb_specs;
  for (const auto& inp : runner.graph.inputs) {
    if (inp.is_minibatch_index && inp.dataset_rows > 0) mb_specs.push_back(&inp);
  }

  // the batches follow the program's seed as the start does (sel: one seed for both)
  std::mt19937_64 rng(0xD1B54A32D192ED03ULL ^ (static_cast<uint64_t>(seed + 17) * 1315423911ULL) ^
                      (static_cast<uint64_t>(strat.program_seed) * 0x9FB21C651E98DF25ULL));

  // Advance minibatch RNG stream past any completed global steps so resumed runs draw
  // the exact continuation of the unchunked minibatch sequence.
  for (int skip = 1; skip <= step_offset; ++skip) {
    for (const auto* spec : mb_specs) {
      int64_t bsz = shape_numel(spec->shape);
      std::uniform_int_distribution<int64_t> dist(0, spec->dataset_rows - 1);
      for (int64_t b = 0; b < bsz; ++b) {
        (void)dist(rng);
      }
    }
  }

  std::vector<char> param_decay_mask(runner.graph.params.size(), 0);
  for (size_t p = 0; p < runner.graph.params.size(); ++p) {
    const auto& ps = runner.graph.params[p];
    if (ps.shape.size() >= 2 && ps.name.find("posenc") == std::string::npos) {
      param_decay_mask[p] = 1;
    }
  }

  if ((runner.metal_runner || runner.cuda_runner) && D > 0 && steps > 0) {
    std::unordered_map<std::string, std::vector<double>> static_in;
    if (al && al->active) al->apply_to(static_in);
    std::vector<std::string> dyn_names;
    dyn_names.reserve(mb_specs.size());
    for (const auto* spec : mb_specs) dyn_names.push_back(spec->name);

    auto step_cb = [&](int step_zero_based, double& lr_out, double& bc1_out, double& bc2_out,
                       std::vector<std::vector<double>>& dyn_vals) {
      const int g_step = step_offset + step_zero_based + 1;
      lr_out = scheduled_lr(base_lr, g_step, schedule_total, strat.warmup_steps,
                            strat.cosine_decay, strat.opt_min_lr_ratio);
      if (is_adam) {
        bc1_out = 1.0 - std::pow(beta1, static_cast<double>(g_step));
        bc2_out = 1.0 - std::pow(beta2, static_cast<double>(g_step));
      } else {
        bc1_out = 1.0;
        bc2_out = 1.0;
      }
      for (size_t k = 0; k < mb_specs.size(); ++k) {
        const auto* spec = mb_specs[k];
        int64_t bsz = shape_numel(spec->shape);
        std::uniform_int_distribution<int64_t> dist(0, spec->dataset_rows - 1);
        auto& idx = dyn_vals[k];
        idx.resize(static_cast<size_t>(bsz));
        for (int64_t b = 0; b < bsz; ++b) {
          idx[static_cast<size_t>(b)] = static_cast<double>(dist(rng));
        }
      }
    };

    double gpu_last_raw_obj = std::numeric_limits<double>::quiet_NaN();
    double gpu_last_loss = std::numeric_limits<double>::quiet_NaN();
    if (runner.metal_runner) {
      runner.metal_runner->run_first_order_steps(
          is_adam, steps, beta1, beta2, eps, strat.weight_decay, strat.grad_clip, param_decay_mask,
          layout.param_bounds, x.data(), m.data(), is_adam ? v.data() : nullptr, D, static_in,
          dyn_names, step_cb, &x, &m, is_adam ? &v : nullptr, &gpu_last_raw_obj,
          &gpu_last_loss);
    } else {
      runner.cuda_runner->run_first_order_steps(
          is_adam, steps, beta1, beta2, eps, strat.weight_decay, strat.grad_clip, param_decay_mask,
          layout.param_bounds, x.data(), m.data(), is_adam ? v.data() : nullptr, D, static_in,
          dyn_names, step_cb, &x, &m, is_adam ? &v : nullptr, &gpu_last_raw_obj,
          &gpu_last_loss);
    }
    runner.calls += steps;
    if ((runner.metal_runner || runner.cuda_runner) && D >= 16'777'216 && !has_eq && !has_ineq &&
        std::isfinite(gpu_last_raw_obj)) {
      // GPU buffers were already streamed back; skip a second full evaluation.
      vg.raw_obj = gpu_last_raw_obj;
      vg.loss = std::isfinite(gpu_last_loss) ? gpu_last_loss : gpu_last_raw_obj;
      vg.grad.clear();
      final_eval = false;
    }
  } else {
    for (int t = 1; t <= steps; ++t) {
      const int g_step = step_offset + t;
      double lr = scheduled_lr(base_lr, g_step, schedule_total, strat.warmup_steps,
                               strat.cosine_decay, strat.opt_min_lr_ratio);
      std::unordered_map<std::string, std::vector<double>> mb_in;
      for (const auto* spec : mb_specs) {
        int64_t bsz = shape_numel(spec->shape);
        std::uniform_int_distribution<int64_t> dist(0, spec->dataset_rows - 1);
        std::vector<double> idx(static_cast<size_t>(bsz));
        for (int64_t b = 0; b < bsz; ++b) {
          idx[static_cast<size_t>(b)] = static_cast<double>(dist(rng));
        }
        mb_in[spec->name] = std::move(idx);
      }

      vg = eval_val_grad(runner, layout, x, mb_in, al, has_eq, has_ineq);
      double clip_scale = 1.0;
      if (strat.grad_clip > 0.0) {
        double sq = 0.0;
        for (size_t i = 0; i < D; ++i) sq += vg.grad[i] * vg.grad[i];
        double gnorm = std::sqrt(sq);
        clip_scale = std::min(1.0, strat.grad_clip / (gnorm + 1e-12));
      }
      if (is_adam) {
        double bc1 = 1.0 - std::pow(beta1, static_cast<double>(g_step));
        double bc2 = 1.0 - std::pow(beta2, static_cast<double>(g_step));
        for (size_t p = 0; p < layout.sizes.size(); ++p) {
          const size_t off = layout.offsets[p];
          const size_t sz = layout.sizes[p];
          const bool do_wd = (strat.weight_decay > 0.0) && (param_decay_mask[p] != 0);
          const double wd_keep = do_wd ? (1.0 - lr * strat.weight_decay) : 1.0;
          for (size_t k = 0; k < sz; ++k) {
            const size_t i = off + k;
            double gi = (strat.grad_clip > 0.0) ? (vg.grad[i] * clip_scale) : vg.grad[i];
            m[i] = beta1 * m[i] + (1.0 - beta1) * gi;
            v[i] = beta2 * v[i] + (1.0 - beta2) * (gi * gi);
            double m_hat = m[i] / bc1;
            double v_hat = v[i] / bc2;
            if (do_wd) x[i] *= wd_keep;
            x[i] -= lr * m_hat / (std::sqrt(v_hat) + eps);
          }
        }
      } else {
        for (size_t p = 0; p < layout.sizes.size(); ++p) {
          const size_t off = layout.offsets[p];
          const size_t sz = layout.sizes[p];
          const bool do_wd = (strat.weight_decay > 0.0) && (param_decay_mask[p] != 0);
          const double wd_keep = do_wd ? (1.0 - lr * strat.weight_decay) : 1.0;
          for (size_t k = 0; k < sz; ++k) {
            const size_t i = off + k;
            double gi = (strat.grad_clip > 0.0) ? (vg.grad[i] * clip_scale) : vg.grad[i];
            m[i] = 0.9 * m[i] + gi;
            if (do_wd) x[i] *= wd_keep;
            x[i] -= lr * m[i];
          }
        }
      }
      layout.project(x);
    }
  }

  if (opt_state != nullptr) {
    opt_state->active = true;
    opt_state->step_offset = step_offset + steps;
    if (is_adam) {
      opt_state->has_adam_moments = true;
      opt_state->m = std::move(m);
      opt_state->v = std::move(v);
    }
  }

  if (final_eval) {
    vg = eval_full_dataset_val_grad(runner, layout, x, al, has_eq, has_ineq, strat.measure_rows);
  }
  return steps;
}

struct DilocoDeltaHeader {
  char magic[8];
  uint32_t round_idx;
  uint32_t worker_id;
  uint32_t num_workers;
  uint32_t local_steps;
  uint64_t dim;
  uint64_t theta_fnv1a;
};
static_assert(sizeof(DilocoDeltaHeader) == 40, "DilocoDeltaHeader must be 40 bytes");

uint64_t fnv1a64_doubles(const std::vector<double>& v) {
  uint64_t h = 14695981039346656037ULL;
  const auto* bytes = reinterpret_cast<const uint8_t*>(v.data());
  const size_t nbytes = v.size() * sizeof(double);
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(bytes[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

std::filesystem::path diloco_delta_path(const std::filesystem::path& dir,
                                        uint32_t round_idx,
                                        uint32_t worker_id) {
  std::ostringstream fn;
  fn << "round_" << std::setw(6) << std::setfill('0') << round_idx << "_worker_" << std::setw(4)
     << std::setfill('0') << worker_id << ".delta";
  return dir / fn.str();
}

int run_diloco_stage(GraphRunner& runner,
                     const FlatParamLayout& layout,
                     std::vector<double>& x,
                     ValGrad& vg,
                     const SolverStageSpec& st,
                     int seed,
                     const StrategySpec& strat,
                     const RunOptions& opts,
                     const ALContext* al = nullptr,
                     bool has_eq = false,
                     bool has_ineq = false,
                     FirstOrderState* opt_state = nullptr) {
  const size_t D = layout.total_dim;
  const int total_steps = std::max(0, st.steps);
  const int H = std::max(1, st.diloco_H);
  const bool folder_sync = !opts.diloco_dir.empty();
  const int K = folder_sync
                    ? (opts.diloco_num_workers > 0 ? opts.diloco_num_workers
                                                   : std::max(1, strat.workers > 0 ? strat.workers : 2))
                    : std::max(1, strat.workers > 0 ? strat.workers : 2);
  if (folder_sync && (opts.diloco_worker_id < 0 || opts.diloco_worker_id >= K)) {
    throw std::runtime_error("--diloco-dir requires valid --worker <id>/<K> with 0 <= id < K");
  }

  const int base_offset =
      (opt_state != nullptr) ? std::max(0, opt_state->step_offset) : std::max(0, strat.opt_step_offset);
  StrategySpec chunk_strat = strat;
  if (chunk_strat.opt_horizon_steps <= 0) {
    chunk_strat.opt_horizon_steps = base_offset + total_steps;
  }

  auto make_worker_state = [&]() -> FirstOrderState {
    FirstOrderState ws;
    ws.step_offset = base_offset;
    if (opt_state != nullptr && opt_state->m.size() == D) {
      ws.m = opt_state->m;
    } else {
      ws.m.assign(D, 0.0);
    }
    if (st.inner_method == "adam") {
      if (opt_state != nullptr && opt_state->v.size() == D) {
        ws.v = opt_state->v;
      } else {
        ws.v.assign(D, 0.0);
      }
    }
    return ws;
  };

  std::vector<double> theta = x;
  std::vector<double> vel(D, 0.0);

  if (!folder_sync) {
    std::vector<FirstOrderState> worker_states(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) worker_states[static_cast<size_t>(k)] = make_worker_state();

    int done = 0;
    while (done < total_steps) {
      const int chunk = std::min(H, total_steps - done);
      std::vector<double> dsum(D, 0.0);
      for (int k = 0; k < K; ++k) {
        std::vector<double> xk = theta;
        ValGrad w_vg;
        const int w_seed = (k == 0) ? seed : (seed + k * 10007);
        run_first_order_stage(runner, layout, xk, w_vg, st.inner_method, st.lr, chunk, w_seed,
                              chunk_strat, al, has_eq, has_ineq,
                              &worker_states[static_cast<size_t>(k)], /*final_eval=*/false);
        for (size_t i = 0; i < D; ++i) {
          dsum[i] += (theta[i] - xk[i]);
        }
      }
      const double inv_K = 1.0 / static_cast<double>(K);
      for (size_t i = 0; i < D; ++i) {
        const double davg = dsum[i] * inv_K;
        vel[i] = st.diloco_mu * vel[i] + davg;
        theta[i] -= st.diloco_eta * (st.diloco_mu * vel[i] + davg);
      }
      layout.project(theta);
      done += chunk;
    }

    if (opt_state != nullptr && !worker_states.empty()) {
      *opt_state = std::move(worker_states[0]);
    }
  } else {
    namespace fs = std::filesystem;
    fs::path dir(opts.diloco_dir);
    std::error_code ec;
    fs::create_directories(dir, ec);

    FirstOrderState local_state = make_worker_state();
    const int wid = opts.diloco_worker_id;
    const int w_seed = (wid == 0) ? seed : (seed + wid * 10007);
    std::random_device rd;
    const uint64_t proc_nonce = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());

    int done = 0;
    uint32_t round_idx = 0;
    while (done < total_steps) {
      const int chunk = std::min(H, total_steps - done);
      const uint64_t theta_hash = fnv1a64_doubles(theta);

      std::vector<double> xk = theta;
      ValGrad w_vg;
      run_first_order_stage(runner, layout, xk, w_vg, st.inner_method, st.lr, chunk, w_seed,
                            chunk_strat, al, has_eq, has_ineq, &local_state,
                            /*final_eval=*/false);

      std::vector<float> delta_f32(D, 0.0f);
      for (size_t i = 0; i < D; ++i) {
        delta_f32[i] = static_cast<float>(theta[i] - xk[i]);
      }

      DilocoDeltaHeader hdr{};
      std::memcpy(hdr.magic, "SELDLCO1", 8);
      hdr.round_idx = round_idx;
      hdr.worker_id = static_cast<uint32_t>(wid);
      hdr.num_workers = static_cast<uint32_t>(K);
      hdr.local_steps = static_cast<uint32_t>(chunk);
      hdr.dim = static_cast<uint64_t>(D);
      hdr.theta_fnv1a = theta_hash;

      fs::path final_path = diloco_delta_path(dir, round_idx, static_cast<uint32_t>(wid));
      fs::path tmp_path =
          dir / (final_path.filename().string() + ".tmp." + std::to_string(proc_nonce));
      {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
          throw std::runtime_error("cannot write DiLoCo delta '" + tmp_path.string() + "'");
        }
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (D > 0) {
          ofs.write(reinterpret_cast<const char*>(delta_f32.data()),
                    static_cast<std::streamsize>(D * sizeof(float)));
        }
        ofs.flush();
        if (!ofs) {
          throw std::runtime_error("short write on DiLoCo delta '" + tmp_path.string() + "'");
        }
      }
      fs::rename(tmp_path, final_path);

      // Gather all K worker deltas in deterministic worker order 0..K-1 so every peer computes
      // a bit-identical IEEE-754 float64 outer Nesterov update.
      const auto t_start = std::chrono::steady_clock::now();
      std::vector<double> raw_delta_sum(D, 0.0);
      double sum_steps = 0.0;
      double sum_steps_sq = 0.0;
      std::vector<float> peer_buf(D, 0.0f);

      for (int k = 0; k < K; ++k) {
        fs::path ppath = diloco_delta_path(dir, round_idx, static_cast<uint32_t>(k));
        while (true) {
          std::error_code fec;
          if (fs::exists(ppath, fec) &&
              fs::file_size(ppath, fec) == sizeof(DilocoDeltaHeader) + D * sizeof(float)) {
            break;
          }
          const double elapsed =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
          if (elapsed > opts.diloco_timeout_sec) {
            throw std::runtime_error("DiLoCo round " + std::to_string(round_idx) +
                                     " timed out waiting for worker " + std::to_string(k) +
                                     " delta at '" + ppath.string() + "'");
          }
#ifndef __EMSCRIPTEN__
          std::this_thread::sleep_for(std::chrono::milliseconds(15));
#endif
        }

        std::ifstream ifs(ppath, std::ios::binary);
        DilocoDeltaHeader phdr{};
        ifs.read(reinterpret_cast<char*>(&phdr), sizeof(phdr));
        if (!ifs || std::memcmp(phdr.magic, "SELDLCO1", 8) != 0 || phdr.round_idx != round_idx ||
            phdr.worker_id != static_cast<uint32_t>(k) ||
            phdr.num_workers != static_cast<uint32_t>(K) || phdr.dim != static_cast<uint64_t>(D) ||
            phdr.local_steps == 0) {
          throw std::runtime_error("corrupt DiLoCo delta header in '" + ppath.string() + "'");
        }
        if (phdr.theta_fnv1a != theta_hash) {
          throw std::runtime_error(
              "DiLoCo starting-weight hash mismatch on round " + std::to_string(round_idx) +
              " from worker " + std::to_string(k) + " (stale or drifted shared weights)");
        }
        if (D > 0) {
          ifs.read(reinterpret_cast<char*>(peer_buf.data()),
                   static_cast<std::streamsize>(D * sizeof(float)));
          if (!ifs) {
            throw std::runtime_error("short read on DiLoCo delta '" + ppath.string() + "'");
          }
        }
        const double tau_k = static_cast<double>(phdr.local_steps);
        sum_steps += tau_k;
        sum_steps_sq += tau_k * tau_k;
        for (size_t i = 0; i < D; ++i) {
          raw_delta_sum[i] += static_cast<double>(peer_buf[i]);
        }
      }

      // FedNova step-normalized outer displacement: reduces to 1/K when all tau_k are equal.
      const double tau_eff = sum_steps_sq / sum_steps;
      const double scale = tau_eff / sum_steps;
      for (size_t i = 0; i < D; ++i) {
        const double davg = raw_delta_sum[i] * scale;
        vel[i] = st.diloco_mu * vel[i] + davg;
        theta[i] -= st.diloco_eta * (st.diloco_mu * vel[i] + davg);
      }
      layout.project(theta);
      done += chunk;
      ++round_idx;
    }

    if (opt_state != nullptr) {
      *opt_state = std::move(local_state);
    }
  }

  x = std::move(theta);
  vg = eval_full_dataset_val_grad(runner, layout, x, al, has_eq, has_ineq, strat.measure_rows);
  return total_steps;
}

int run_nelder_stage(GraphRunner& runner,
                     const FlatParamLayout& layout,
                     std::vector<double>& x,
                     ValGrad& vg,
                     int max_iters,
                     const ALContext* al,
                     bool has_eq,
                     bool has_ineq) {
  const size_t D = layout.total_dim;
  auto eval_f = [&](std::vector<double> pt) -> double {
    layout.project(pt);
    return eval_full_dataset_val_grad(runner, layout, pt, al, has_eq, has_ineq).loss;
  };

  std::vector<std::vector<double>> simplex(D + 1, x);
  std::vector<double> fvals(D + 1, 0.0);
  fvals[0] = eval_f(simplex[0]);
  for (size_t i = 0; i < D; ++i) {
    double delta = (std::abs(x[i]) > 1e-3) ? 0.05 * x[i] : 0.05;
    simplex[i + 1][i] += delta;
    layout.project(simplex[i + 1]);
    fvals[i + 1] = eval_f(simplex[i + 1]);
  }

  int iters = 0;
  std::vector<size_t> ord(D + 1);
  std::iota(ord.begin(), ord.end(), 0);

  for (int it = 0; it < max_iters; ++it) {
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return fvals[a] < fvals[b]; });
    if (std::abs(fvals[ord[D]] - fvals[ord[0]]) <= 1e-12 * (1.0 + std::abs(fvals[ord[0]]))) {
      double diam = 0.0;
      for (size_t k = 1; k <= D; ++k) {
        for (size_t i = 0; i < D; ++i) {
          diam = std::max(diam, std::abs(simplex[ord[k]][i] - simplex[ord[0]][i]));
        }
      }
      if (diam <= 1e-10) break;
    }
    ++iters;

    std::vector<double> centroid(D, 0.0);
    for (size_t k = 0; k < D; ++k) {
      for (size_t i = 0; i < D; ++i) centroid[i] += simplex[ord[k]][i];
    }
    for (double& c : centroid) c /= static_cast<double>(D);

    auto combine = [&](double alpha, const std::vector<double>& base, const std::vector<double>& pt) {
      std::vector<double> res(D);
      for (size_t i = 0; i < D; ++i) res[i] = base[i] + alpha * (base[i] - pt[i]);
      layout.project(res);
      return res;
    };

    std::vector<double> xr = combine(1.0, centroid, simplex[ord[D]]);
    double fr = eval_f(xr);
    if (fr < fvals[ord[0]]) {
      std::vector<double> xe = combine(2.0, centroid, simplex[ord[D]]);
      double fe = eval_f(xe);
      if (fe < fr) {
        simplex[ord[D]] = std::move(xe);
        fvals[ord[D]] = fe;
      } else {
        simplex[ord[D]] = std::move(xr);
        fvals[ord[D]] = fr;
      }
    } else if (fr < fvals[ord[D - 1]]) {
      simplex[ord[D]] = std::move(xr);
      fvals[ord[D]] = fr;
    } else {
      bool outside = (fr < fvals[ord[D]]);
      std::vector<double> xc(D);
      for (size_t i = 0; i < D; ++i) {
        xc[i] = centroid[i] + (outside ? 0.5 * (xr[i] - centroid[i])
                                       : 0.5 * (simplex[ord[D]][i] - centroid[i]));
      }
      layout.project(xc);
      double fc = eval_f(xc);
      if ((outside && fc <= fr) || (!outside && fc < fvals[ord[D]])) {
        simplex[ord[D]] = std::move(xc);
        fvals[ord[D]] = fc;
      } else {
        for (size_t k = 1; k <= D; ++k) {
          for (size_t i = 0; i < D; ++i) {
            simplex[ord[k]][i] = 0.5 * (simplex[ord[0]][i] + simplex[ord[k]][i]);
          }
          layout.project(simplex[ord[k]]);
          fvals[ord[k]] = eval_f(simplex[ord[k]]);
        }
      }
    }
  }

  std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return fvals[a] < fvals[b]; });
  x = simplex[ord[0]];
  vg = eval_full_dataset_val_grad(runner, layout, x, al, has_eq, has_ineq);
  return iters;
}

int run_grid_stage(GraphRunner& runner,
                   const FlatParamLayout& layout,
                   std::vector<double>& x,
                   ValGrad& vg,
                   const StrategySpec& strat,
                   const ALContext* al,
                   bool has_eq,
                   bool has_ineq) {
  if (layout.total_dim != 1) {
    throw RefuseError("via grid(...) requires a single 1D scalar decision variable");
  }
  std::vector<double> grid = strat.grid_values;
  if (grid.empty()) {
    if (strat.grid_positive || (std::isfinite(layout.lo[0]) && layout.lo[0] >= 0.0)) {
      double start_log = -6.0, end_log = 2.0;
      for (int i = 0; i < 49; ++i) {
        double v = std::pow(10.0, start_log + (end_log - start_log) * i / 48.0);
        grid.push_back(std::clamp(v, layout.lo[0], layout.hi[0]));
      }
    } else {
      double a = std::isfinite(layout.lo[0]) ? layout.lo[0] : -10.0;
      double b = std::isfinite(layout.hi[0]) ? layout.hi[0] : 10.0;
      for (int i = 0; i < 81; ++i) {
        grid.push_back(a + (b - a) * i / 80.0);
      }
    }
  }
  std::sort(grid.begin(), grid.end());

  size_t best_idx = 0;
  double best_f = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < grid.size(); ++i) {
    std::vector<double> pt = {grid[i]};
    layout.project(pt);
    ValGrad vgi = eval_full_dataset_val_grad(runner, layout, pt, al, has_eq, has_ineq);
    if (vgi.loss < best_f) {
      best_f = vgi.loss;
      best_idx = i;
    }
  }

  // Golden-section local polish if grid has >= 3 interior neighbors and wasn't an explicit discrete list
  double best_x = grid[best_idx];
  if (strat.grid_values.empty() && grid.size() >= 3) {
    double a = grid[best_idx > 0 ? best_idx - 1 : 0];
    double b = grid[best_idx + 1 < grid.size() ? best_idx + 1 : grid.size() - 1];
    const double gr = 0.6180339887498948482;
    double c = b - gr * (b - a);
    double d = a + gr * (b - a);
    double fc = eval_full_dataset_val_grad(runner, layout, {c}, al, has_eq, has_ineq).loss;
    double fd = eval_full_dataset_val_grad(runner, layout, {d}, al, has_eq, has_ineq).loss;
    for (int it = 0; it < 32; ++it) {
      if (fc < fd) {
        b = d;
        d = c;
        fd = fc;
        c = b - gr * (b - a);
        fc = eval_full_dataset_val_grad(runner, layout, {c}, al, has_eq, has_ineq).loss;
      } else {
        a = c;
        c = d;
        fc = fd;
        d = a + gr * (b - a);
        fd = eval_full_dataset_val_grad(runner, layout, {d}, al, has_eq, has_ineq).loss;
      }
    }
    double mid = 0.5 * (a + b);
    double fmid = eval_full_dataset_val_grad(runner, layout, {mid}, al, has_eq, has_ineq).loss;
    if (fmid < best_f) best_x = mid;
  }

  x = {best_x};
  layout.project(x);
  vg = eval_full_dataset_val_grad(runner, layout, x, al, has_eq, has_ineq);
  return static_cast<int>(grid.size());
}

int run_rule_stage(GraphRunner& runner,
                   const CompiledTarget& target,
                   const RunOptions& opts,
                   const FlatParamLayout& layout,
                   std::vector<double>& x,
                   ValGrad& vg,
                   int steps,
                   int seed,
                   const ALContext* al,
                   bool has_eq,
                   bool has_ineq) {
  const size_t P = target.rule_step_graphs.size();
  const int K = target.rule_num_states;
  if (P != layout.sizes.size()) {
    throw RefuseError("via rule(step): internal parameter count mismatch");
  }

  std::vector<std::unique_ptr<GraphRunner>> step_runners;
  step_runners.reserve(P);
  for (size_t p = 0; p < P; ++p) {
    step_runners.push_back(std::make_unique<GraphRunner>(target.rule_step_graphs[p], opts));
  }

  // states[p][k] has size layout.sizes[p]
  std::vector<std::vector<std::vector<double>>> states(P);
  for (size_t p = 0; p < P; ++p) {
    states[p].assign(static_cast<size_t>(K), std::vector<double>(layout.sizes[p], 0.0));
  }

  std::vector<const InputSpec*> mb_specs;
  for (const auto& inp : runner.graph.inputs) {
    if (inp.is_minibatch_index && inp.dataset_rows > 0) mb_specs.push_back(&inp);
  }
  std::mt19937_64 rng(0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed + 29) * 2654435761ULL) ^
                      (static_cast<uint64_t>(target.strategy.program_seed) * 0x9FB21C651E98DF25ULL));

  for (int t = 1; t <= steps; ++t) {
    std::unordered_map<std::string, std::vector<double>> mb_in;
    for (const auto* spec : mb_specs) {
      int64_t bsz = shape_numel(spec->shape);
      std::uniform_int_distribution<int64_t> dist(0, spec->dataset_rows - 1);
      std::vector<double> idx(static_cast<size_t>(bsz));
      for (int64_t b = 0; b < bsz; ++b) idx[static_cast<size_t>(b)] = static_cast<double>(dist(rng));
      mb_in[spec->name] = std::move(idx);
    }

    vg = eval_val_grad(runner, layout, x, mb_in, al, has_eq, has_ineq);
    auto xs = layout.unflatten(x);
    auto gs = layout.unflatten(vg.grad);

    for (size_t p = 0; p < P; ++p) {
      ExecutionInputs sin;
      sin.inputs["__rule_x"] = xs[p];
      sin.inputs["__rule_g"] = gs[p];
      for (int k = 0; k < K; ++k) {
        sin.inputs["__rule_s" + std::to_string(k)] = states[p][static_cast<size_t>(k)];
      }
      auto souts = step_runners[p]->eval(sin);
      runner.calls += 0; // keep eval count accurate below
      std::copy(souts[0].begin(), souts[0].end(),
                x.begin() + static_cast<ptrdiff_t>(layout.offsets[p]));
      for (int k = 0; k < K; ++k) {
        states[p][static_cast<size_t>(k)] = std::move(souts[static_cast<size_t>(1 + k)]);
      }
    }
    layout.project(x);
  }

  for (const auto& sr : step_runners) runner.calls += sr->calls;
  vg = eval_full_dataset_val_grad(runner, layout, x, al, has_eq, has_ineq,
                                  target.strategy.measure_rows);
  return steps;
}

int dispatch_stage_list(GraphRunner& runner,
                        const CompiledTarget& target,
                        const RunOptions& opts,
                        const FlatParamLayout& layout,
                        const std::vector<SolverStageSpec>& stages,
                        std::vector<double>& x,
                        ValGrad& vg,
                        double tol,
                        int seed,
                        const ALContext* al = nullptr,
                        bool has_eq = false,
                        bool has_ineq = false,
                        FirstOrderState* opt_state = nullptr) {
  int iters = 0;
  for (const auto& st : stages) {
    if (st.method == "lbfgs") {
      iters += run_lbfgs_stage(runner, layout, x, vg, st.steps, tol, al, has_eq, has_ineq);
    } else if (st.method == "newton" || st.method == "lsq") {
      iters += run_newton_stage(runner, layout, x, vg, st.steps, tol, al, has_eq, has_ineq);
    } else if (st.method == "adam" || st.method == "sgd") {
      iters += run_first_order_stage(runner, layout, x, vg, st.method, st.lr, st.steps, seed,
                                     target.strategy, al, has_eq, has_ineq, opt_state);
    } else if (st.method == "diloco") {
      iters += run_diloco_stage(runner, layout, x, vg, st, seed, target.strategy, opts, al, has_eq,
                                has_ineq, opt_state);
    } else if (st.method == "nelder") {
      iters += run_nelder_stage(runner, layout, x, vg, st.steps, al, has_eq, has_ineq);
    } else if (st.method == "grid") {
      iters += run_grid_stage(runner, layout, x, vg, target.strategy, al, has_eq, has_ineq);
    } else if (st.method == "rule") {
      int rsteps = target.strategy.rule_steps > 0 ? target.strategy.rule_steps : st.steps;
      iters += run_rule_stage(runner, target, opts, layout, x, vg, rsteps, seed, al, has_eq,
                              has_ineq);
    } else {
      throw RefuseError("unknown solver stage '" + st.method + "'");
    }
  }
  return iters;
}

// ------------------------------------------------------------------ Constrained AL + SQP Polish

// Exact equality Jacobian J_eq(x) [m x D] using unified VJP graph `(scale=0, rho=0, lam=e_i)`
std::vector<double> eval_eq_jacobian(GraphRunner& runner,
                                     const FlatParamLayout& layout,
                                     const std::vector<double>& x,
                                     size_t m_eq,
                                     size_t m_ineq) {
  const size_t D = layout.total_dim;
  std::vector<double> J(m_eq * D, 0.0);
  ALContext probe_al;
  probe_al.active = true;
  probe_al.scale = 0.0;
  probe_al.rho = 0.0;
  probe_al.lam.assign(m_eq, 0.0);
  probe_al.mu.assign(m_ineq, 0.0);
  for (size_t i = 0; i < m_eq; ++i) {
    probe_al.lam[i] = 1.0;
    ValGrad vgi = eval_full_dataset_val_grad(runner, layout, x, &probe_al, m_eq > 0, m_ineq > 0);
    std::copy(vgi.grad.begin(), vgi.grad.end(), J.begin() + static_cast<ptrdiff_t>(i * D));
    probe_al.lam[i] = 0.0;
  }
  return J;
}

// Exact SQP / KKT Newton polish for smooth equality-constrained problems (D <= 256, m_ineq == 0)
int run_kkt_newton_polish(GraphRunner& runner,
                          const FlatParamLayout& layout,
                          std::vector<double>& x,
                          std::vector<double>& lam,
                          ValGrad& vg_out,
                          size_t m_eq,
                          double tol) {
  const size_t D = layout.total_dim;
  if (D > 512 || m_eq == 0 || m_eq > 256 || layout.any_bounds) return 0;

  const double base_h = runner.fd_step_for_hessian();
  int iters = 0;

  ALContext lag_al;
  lag_al.active = true;
  lag_al.scale = 1.0;
  lag_al.rho = 0.0; // Pure Lagrangian: F(x) + lam . c_eq(x)
  lag_al.lam = lam;

  for (int it = 0; it < 10; ++it) {
    lag_al.lam = lam;
    ValGrad vgl = eval_full_dataset_val_grad(runner, layout, x, &lag_al, true, false);
    double g_inf = max_abs_vec(vgl.grad);
    double c_inf = max_abs_vec(vgl.eq_res);
    if (std::max(g_inf, c_inf) <= tol) {
      vg_out = std::move(vgl);
      return iters;
    }
    ++iters;

    // Assemble J = dc_eq/dx [m_eq x D] and H = d^2 L / dx^2 [D x D]
    std::vector<double> J = eval_eq_jacobian(runner, layout, x, m_eq, 0);
    std::vector<double> H(D * D, 0.0);
    std::vector<double> xp = x;
    for (size_t j = 0; j < D; ++j) {
      double h = base_h * std::max(1.0, std::abs(x[j]));
      double orig = xp[j];
      xp[j] = orig + h;
      ValGrad vgp = eval_full_dataset_val_grad(runner, layout, xp, &lag_al, true, false);
      xp[j] = orig - h;
      ValGrad vgm = eval_full_dataset_val_grad(runner, layout, xp, &lag_al, true, false);
      xp[j] = orig;
      double inv_2h = 1.0 / (2.0 * h);
      for (size_t i = 0; i < D; ++i) {
        H[i * D + j] = (vgp.grad[i] - vgm.grad[i]) * inv_2h;
      }
    }
    for (size_t i = 0; i < D; ++i) {
      for (size_t j = i + 1; j < D; ++j) {
        double s = 0.5 * (H[i * D + j] + H[j * D + i]);
        H[i * D + j] = s;
        H[j * D + i] = s;
      }
    }

    const size_t K = D + m_eq;
    __LAPACK_int kl = static_cast<__LAPACK_int>(K);
    __LAPACK_int nrhs = 1;
    static const double damps[] = {0.0, 1e-12, 1e-9, 1e-6, 1e-3, 1e-1};
    std::vector<double> dx(D, 0.0), dlam(m_eq, 0.0);
    bool solved = false;

    for (double damp : damps) {
      // Build column-major K x K KKT matrix:
      // [ H + damp*I   J^T ]
      // [ J           -1e-14*I ]
      std::vector<double> M(K * K, 0.0);
      for (size_t row = 0; row < D; ++row) {
        for (size_t col = 0; col < D; ++col) {
          M[col * K + row] = H[row * D + col] + (row == col ? damp : 0.0);
        }
      }
      for (size_t i = 0; i < m_eq; ++i) {
        for (size_t j = 0; j < D; ++j) {
          double v = J[i * D + j];
          M[(D + i) * K + j] = v; // upper-right J^T
          M[j * K + (D + i)] = v; // lower-left J
        }
        M[(D + i) * K + (D + i)] = (damp > 0.0) ? -1e-12 : 0.0;
      }

      std::vector<double> rhs(K, 0.0);
      for (size_t j = 0; j < D; ++j) rhs[j] = -vgl.grad[j];
      for (size_t i = 0; i < m_eq; ++i) rhs[D + i] = -vgl.eq_res[i];

      std::vector<__LAPACK_int> ipiv(K, 0);
      __LAPACK_int info = 0;
      dgesv_(&kl, &nrhs, M.data(), &kl, ipiv.data(), rhs.data(), &kl, &info);
      if (info == 0) {
        bool all_fin = true;
        for (double v : rhs) {
          if (!std::isfinite(v)) all_fin = false;
        }
        if (all_fin) {
          dx.assign(rhs.begin(), rhs.begin() + static_cast<ptrdiff_t>(D));
          dlam.assign(rhs.begin() + static_cast<ptrdiff_t>(D), rhs.end());
          solved = true;
          break;
        }
      }
    }
    if (!solved) break;

    // Backtracking on KKT residual norm ||(grad_L, c_eq)||_2
    double cur_merit = std::hypot(norm2_vec(vgl.grad), norm2_vec(vgl.eq_res));
    double step = 1.0;
    bool accepted = false;
    std::vector<double> x_cand(D), lam_cand(m_eq);
    ValGrad vg_cand;

    for (int ls = 0; ls < 20; ++ls) {
      for (size_t j = 0; j < D; ++j) x_cand[j] = x[j] + step * dx[j];
      for (size_t i = 0; i < m_eq; ++i) lam_cand[i] = lam[i] + step * dlam[i];
      lag_al.lam = lam_cand;
      vg_cand = eval_full_dataset_val_grad(runner, layout, x_cand, &lag_al, true, false);
      double cand_merit = std::hypot(norm2_vec(vg_cand.grad), norm2_vec(vg_cand.eq_res));
      if (std::isfinite(cand_merit) && cand_merit < cur_merit * (1.0 - 1e-4 * step) + 1e-15) {
        accepted = true;
        break;
      }
      step *= 0.5;
    }

    if (!accepted) break;
    x = std::move(x_cand);
    lam = std::move(lam_cand);
    vg_out = std::move(vg_cand);
  }

  lag_al.lam = lam;
  vg_out = eval_full_dataset_val_grad(runner, layout, x, &lag_al, true, false);
  return iters;
}

std::vector<double> compute_null_space(const std::vector<std::vector<double>>& rows, size_t N,
                                       size_t& out_k);

// The curvature of an equality-constrained point: the lowest eigenvalue of the
// Lagrangian's Hessian on the constraints' tangent space, over the largest in
// size. A KKT point is a minimum only if this is not negative; Newton on the
// KKT system converges to saddles as readily as to minima, so the gradient and
// the residuals being zero does not tell them apart. NaN where it cannot be
// computed (too large, or bounds present).
double tangent_curvature(GraphRunner& runner, const FlatParamLayout& layout,
                         const std::vector<double>& x, const std::vector<double>& lam,
                         size_t m_eq) {
  const size_t D = layout.total_dim;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  if (D > 512 || m_eq == 0 || m_eq > 256 || m_eq >= D || layout.any_bounds) return nan;

  ALContext lag;                       // the pure Lagrangian: F(x) + lam . c(x)
  lag.active = true;
  lag.scale = 1.0;
  lag.rho = 0.0;
  lag.lam = lam;

  std::vector<double> J = eval_eq_jacobian(runner, layout, x, m_eq, 0);
  std::vector<double> H(D * D, 0.0);
  const double base_h = runner.fd_step_for_hessian();
  std::vector<double> xp = x;
  for (size_t j = 0; j < D; ++j) {
    const double h = base_h * std::max(1.0, std::abs(x[j]));
    xp[j] = x[j] + h;
    ValGrad up = eval_full_dataset_val_grad(runner, layout, xp, &lag, true, false);
    xp[j] = x[j] - h;
    ValGrad dn = eval_full_dataset_val_grad(runner, layout, xp, &lag, true, false);
    xp[j] = x[j];
    for (size_t i = 0; i < D; ++i) H[i * D + j] = (up.grad[i] - dn.grad[i]) / (2.0 * h);
  }
  for (double v : H) {
    if (!std::isfinite(v)) return nan;
  }

  std::vector<std::vector<double>> rows(m_eq, std::vector<double>(D));
  for (size_t r = 0; r < m_eq; ++r) {
    for (size_t j = 0; j < D; ++j) rows[r][j] = J[r * D + j];
  }
  size_t K = 0;
  std::vector<double> Z = compute_null_space(rows, D, K);     // column k at k * D + row
  if (K == 0) return nan;                                      // the constraints pin the point

  // R = Z^T (H + H^T)/2 Z, K x K
  std::vector<double> HZ(D * K, 0.0), R(K * K, 0.0);
  for (size_t k = 0; k < K; ++k) {
    for (size_t i = 0; i < D; ++i) {
      double acc = 0.0;
      for (size_t j = 0; j < D; ++j) acc += 0.5 * (H[i * D + j] + H[j * D + i]) * Z[k * D + j];
      HZ[k * D + i] = acc;
    }
  }
  for (size_t a = 0; a < K; ++a) {
    for (size_t b = 0; b < K; ++b) {
      double acc = 0.0;
      for (size_t i = 0; i < D; ++i) acc += Z[a * D + i] * HZ[b * D + i];
      R[b * K + a] = acc;
    }
  }
  __LAPACK_int n = static_cast<__LAPACK_int>(K), lwork = -1, info = 0;
  std::vector<double> w(K, 0.0);
  char jobz = 'N', uplo = 'U';
  double wq = 0.0;
  dsyev_(&jobz, &uplo, &n, R.data(), &n, w.data(), &wq, &lwork, &info);
  lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(wq));
  std::vector<double> work(static_cast<size_t>(lwork), 0.0);
  dsyev_(&jobz, &uplo, &n, R.data(), &n, w.data(), work.data(), &lwork, &info);
  if (info != 0) return nan;
  const double largest = std::max(std::abs(w.front()), std::abs(w.back()));
  return largest > 0.0 ? w.front() / largest : 0.0;
}

// Clearly negative curvature, by sel's threshold (its curvature_verdict): the
// band down to -1e-5 is left alone, because a symmetry's zero mode sits there.
bool is_constrained_saddle(double curvature) { return curvature < -1e-5; }

int run_augmented_lagrangian(GraphRunner& runner,
                             const CompiledTarget& target,
                             const RunOptions& opts,
                             const FlatParamLayout& layout,
                             const std::vector<SolverStageSpec>& stages,
                             std::vector<double>& x,
                             ValGrad& vg_out,
                             double tol,
                             int seed,
                             bool* not_minimum = nullptr) {
  if (not_minimum) *not_minimum = false;
  const size_t m_eq = static_cast<size_t>(target.num_eq);
  const size_t m_ineq = static_cast<size_t>(target.num_ineq);
  const bool has_eq = m_eq > 0;
  const bool has_ineq = m_ineq > 0;

  ALContext al;
  al.active = true;
  al.scale = 1.0;
  al.rho = 10.0;
  al.lam.assign(m_eq, 0.0);
  al.mu.assign(m_ineq, 0.0);

  // Least-squares initial multiplier estimate at x0 when m_eq > 0 and m_eq <= 64
  if (has_eq && m_eq <= 64) {
    ALContext obj_only = al;
    obj_only.rho = 0.0;
    ValGrad vg0 = eval_full_dataset_val_grad(runner, layout, x, &obj_only, has_eq, has_ineq);
    std::vector<double> J0 = eval_eq_jacobian(runner, layout, x, m_eq, m_ineq);
    // Solve min_lam ||J0^T lam + g0||_2 via dgels_ (column-major J0^T has shape D x m_eq, matching row-major J0!)
    if (layout.total_dim >= m_eq) {
      __LAPACK_int m_rows = static_cast<__LAPACK_int>(layout.total_dim);
      __LAPACK_int n_cols = static_cast<__LAPACK_int>(m_eq);
      __LAPACK_int nrhs = 1;
      std::vector<double> A_cm = J0; // row-major [m_eq x D] == col-major [D x m_eq] = J0^T!
      std::vector<double> rhs(std::max<size_t>(layout.total_dim, m_eq), 0.0);
      for (size_t j = 0; j < layout.total_dim; ++j) rhs[j] = -vg0.grad[j];
      __LAPACK_int ldb = static_cast<__LAPACK_int>(rhs.size());
      char trans = 'N';
      __LAPACK_int lwork = -1, info = 0;
      double wq = 0.0;
      dgels_(&trans, &m_rows, &n_cols, &nrhs, A_cm.data(), &m_rows, rhs.data(), &ldb, &wq, &lwork,
             &info);
      lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(wq));
      std::vector<double> work(static_cast<size_t>(lwork), 0.0);
      dgels_(&trans, &m_rows, &n_cols, &nrhs, A_cm.data(), &m_rows, rhs.data(), &ldb, work.data(),
             &lwork, &info);
      if (info == 0) {
        bool ok = true;
        for (size_t i = 0; i < m_eq; ++i) {
          if (!std::isfinite(rhs[i]) || std::abs(rhs[i]) > 1e6) ok = false;
        }
        if (ok) al.lam.assign(rhs.begin(), rhs.begin() + static_cast<ptrdiff_t>(m_eq));
      }
    }
  }

  // Fast direct KKT path when problem is low-dimensional equality-only and solver is pure newton/lsq!
  bool wants_direct_newton =
      stages.size() == 1 && (stages[0].method == "newton" || stages[0].method == "lsq");
  if (has_eq && !has_ineq && !layout.any_bounds && layout.total_dim <= 512 && m_eq <= 256 &&
      wants_direct_newton) {
    std::vector<double> lam = al.lam;
    const std::vector<double> x_start = x;
    ValGrad vgk;
    int kkt_it = run_kkt_newton_polish(runner, layout, x, lam, vgk, m_eq, tol);
    if (std::max(max_abs_vec(vgk.grad), max_abs_vec(vgk.eq_res)) <= std::max(1e-8, tol * 100.0)) {
      // Newton on the KKT system stops at saddles too. Keep its answer only if
      // the curvature on the constraints is not negative; otherwise go back to
      // the start and minimise.
      if (!is_constrained_saddle(tangent_curvature(runner, layout, x, lam, m_eq))) {
        vg_out = std::move(vgk);
        return kkt_it;
      }
      x = x_start;
    }
  }

  // When equality-only and unbounded with D <= 512, run_kkt_newton_polish handles exact
  // second-order constrained Newton at the end; skip redundant dense penalty Newton inside outer AL.
  std::vector<SolverStageSpec> al_stages = stages;
  if (has_eq && !has_ineq && !layout.any_bounds && layout.total_dim <= 512 && m_eq <= 256 &&
      al_stages.size() > 1 && al_stages.back().method == "newton") {
    al_stages.pop_back();
  }

  int total_iters = 0;
  double prev_viol = std::numeric_limits<double>::infinity();
  const double c_tol = is_f32_backend(runner.resolved) ? 1e-4 : 1e-9;

  for (int outer = 0; outer < 25; ++outer) {
    double inner_tol = std::max(tol, 1e-7 * std::pow(0.2, static_cast<double>(outer)));
    total_iters += dispatch_stage_list(runner, target, opts, layout, al_stages, x, vg_out,
                                       inner_tol, seed, &al, has_eq, has_ineq);

    double viol = max_constraint_viol(vg_out);
    double pg = layout.projected_grad_inf(x, vg_out.grad);

    // Update multipliers before checking final Lagrangian stationarity
    for (size_t i = 0; i < m_eq; ++i) {
      al.lam[i] += al.rho * vg_out.eq_res[i];
    }
    for (size_t i = 0; i < m_ineq; ++i) {
      al.mu[i] = std::max(0.0, al.mu[i] + al.rho * vg_out.ineq_res[i]);
    }

    if (viol <= c_tol && pg <= std::max(1e-7, tol * 20.0)) {
      break;
    }
    if (viol > 0.25 * prev_viol) {
      al.rho = std::min(1e9, al.rho * 10.0);
    }
    prev_viol = viol;
  }

  if (has_ineq) {
    auto compute_slack_gap = [&](double rho_val) {
      double gap = 0.0;
      for (size_t i = 0; i < m_ineq; ++i) {
        double m_eff = std::max(0.0, al.mu[i] + rho_val * vg_out.ineq_res[i]);
        gap += m_eff * std::max(0.0, -vg_out.ineq_res[i]);
      }
      return gap;
    };
    auto slack_met = [&](double gap) {
      double bar = std::max(1e-9, std::min(1e-6 * (1.0 + std::abs(vg_out.raw_obj)), 1e-2));
      return gap <= (is_f32_backend(runner.resolved) ? 1e-3 : bar);
    };

    ALContext pol_al = al;
    pol_al.rho = 10.0;
    total_iters += dispatch_stage_list(runner, target, opts, layout, al_stages, x, vg_out,
                                       tol, seed, &pol_al, has_eq, has_ineq);
    double viol = max_constraint_viol(vg_out);
    if (viol > std::max(c_tol, 1e-7)) {
      total_iters += dispatch_stage_list(runner, target, opts, layout, al_stages, x, vg_out,
                                         tol, seed, &al, has_eq, has_ineq);
      viol = max_constraint_viol(vg_out);
    }
    double rho3 = 10.0;
    double gap = compute_slack_gap(rho3);
    if (!slack_met(gap)) {
      double prev_gap = gap;
      for (int k = 0; k < 20; ++k) {
        for (size_t i = 0; i < m_eq; ++i) al.lam[i] += rho3 * vg_out.eq_res[i];
        for (size_t i = 0; i < m_ineq; ++i) {
          al.mu[i] = std::max(0.0, al.mu[i] + rho3 * vg_out.ineq_res[i]);
        }
        if (k > 0 && gap > 0.25 * prev_gap) {
          rho3 = std::min(1e4, rho3 * 10.0);
        }
        prev_gap = gap;
        ALContext cs_al = al;
        cs_al.rho = rho3;
        total_iters += dispatch_stage_list(runner, target, opts, layout, al_stages, x, vg_out,
                                           tol, seed, &cs_al, has_eq, has_ineq);
        viol = max_constraint_viol(vg_out);
        gap = compute_slack_gap(rho3);
        if (viol <= std::max(c_tol, 1e-7) && slack_met(gap)) break;
      }
    }
  }

  // Final KKT Newton polish when equality-only, unbounded, and D <= 512
  if (has_eq && !has_ineq && !layout.any_bounds && layout.total_dim <= 512 && m_eq <= 256) {
    std::vector<double> x_pol = x;
    std::vector<double> lam_pol = al.lam;
    ValGrad vg_pol;
    int pit = run_kkt_newton_polish(runner, layout, x_pol, lam_pol, vg_pol, m_eq, tol);
    if (max_constraint_viol(vg_pol) <= max_constraint_viol(vg_out) + 1e-12 &&
        layout.projected_grad_inf(x_pol, vg_pol.grad) <=
            layout.projected_grad_inf(x, vg_out.grad) + 1e-8) {
      x = std::move(x_pol);
      al.lam = std::move(lam_pol);
      vg_out = std::move(vg_pol);
      total_iters += pit;
    }
    // what is returned is judged where it stands
    if (not_minimum && opts.probe_lower_point) {
      *not_minimum = is_constrained_saddle(tangent_curvature(runner, layout, x, al.lam, m_eq));
    }
  } else {
    // Evaluate pure Lagrangian gradient (rho = 0) at final (x, lam, mu) for accurate KKT witness!
    ALContext kkt_al = al;
    if (!has_ineq) {
      kkt_al.rho = 0.0;
      vg_out = eval_full_dataset_val_grad(runner, layout, x, &kkt_al, has_eq, has_ineq,
                                          target.strategy.measure_rows);
    }
  }

  return total_iters;
}

// ------------------------------------------------------------------ Generalized Eigen Solver

// Orthonormal null-space basis Z [N x K_null] (column-major: col k at k*N + row) of M_rows [R x N]
std::vector<double> compute_null_space(const std::vector<std::vector<double>>& rows, size_t N,
                                       size_t& out_k) {
  const size_t R = rows.size();
  if (R == 0) {
    out_k = N;
    std::vector<double> eye(N * N, 0.0);
    for (size_t i = 0; i < N; ++i) eye[i * N + i] = 1.0;
    return eye;
  }

  // Column-major A_cm [R x N]
  std::vector<double> A_cm(R * N, 0.0);
  for (size_t r = 0; r < R; ++r) {
    for (size_t c = 0; c < N; ++c) {
      A_cm[c * R + r] = rows[r][c];
    }
  }

  __LAPACK_int m = static_cast<__LAPACK_int>(R);
  __LAPACK_int n = static_cast<__LAPACK_int>(N);
  __LAPACK_int mn = std::min(m, n);
  std::vector<double> s(static_cast<size_t>(mn), 0.0);
  std::vector<double> vt(N * N, 0.0); // col-major V^T [N x N]: row i of V^T is at vt[col * N + i]
  double dummy_u = 0.0;
  __LAPACK_int ldu = 1;
  char jobu = 'N';
  char jobvt = 'A';
  __LAPACK_int lwork = -1, info = 0;
  double wq = 0.0;
  dgesvd_(&jobu, &jobvt, &m, &n, A_cm.data(), &m, s.data(), &dummy_u, &ldu, vt.data(), &n, &wq,
          &lwork, &info);
  lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(wq));
  std::vector<double> work(static_cast<size_t>(lwork), 0.0);
  dgesvd_(&jobu, &jobvt, &m, &n, A_cm.data(), &m, s.data(), &dummy_u, &ldu, vt.data(), &n,
          work.data(), &lwork, &info);
  if (info != 0) {
    throw std::runtime_error("LAPACK dgesvd_ failed in eigen null-space projection");
  }

  double smax = s.empty() ? 0.0 : s[0];
  double thresh = std::max(static_cast<double>(std::max(R, N)) * 2.220446049250313e-16, 1e-12) *
                  std::max(smax, 1e-300);
  size_t rank = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] > thresh) ++rank;
  }
  if (rank >= N) {
    out_k = 0;
    return {};
  }
  out_k = N - rank;
  // Null-space columns are rows [rank .. N-1] of V^T
  std::vector<double> Z(N * out_k, 0.0); // col-major [N x out_k]
  for (size_t k = 0; k < out_k; ++k) {
    size_t vt_row = rank + k;
    for (size_t j = 0; j < N; ++j) {
      Z[k * N + j] = vt[j * N + vt_row];
    }
  }
  return Z;
}

void sym_eigh(size_t n, const std::vector<double>& sym_mat, std::vector<double>& evals,
              std::vector<double>& evecs_cm) {
  evecs_cm = sym_mat;
  evals.assign(n, 0.0);
  __LAPACK_int nl = static_cast<__LAPACK_int>(n);
  char jobz = 'V', uplo = 'U';
  __LAPACK_int lwork = -1, info = 0;
  double wq = 0.0;
  dsyev_(&jobz, &uplo, &nl, evecs_cm.data(), &nl, evals.data(), &wq, &lwork, &info);
  lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(wq));
  std::vector<double> work(static_cast<size_t>(lwork), 0.0);
  dsyev_(&jobz, &uplo, &nl, evecs_cm.data(), &nl, evals.data(), work.data(), &lwork, &info);
  if (info != 0) {
    throw std::runtime_error("LAPACK dsyev_ failed with info = " + std::to_string(info));
  }
}

// Computes Z^T * M * Z where M is symmetric [N x N] and Z is col-major [N x K]
std::vector<double> project_quadratic(const std::vector<double>& M, const std::vector<double>& Z,
                                      size_t N, size_t K) {
  // MZ [N x K] col-major: MZ = M * Z
  std::vector<double> MZ(N * K, 0.0);
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(N), static_cast<int>(K),
              static_cast<int>(N), 1.0, M.data(), static_cast<int>(N), Z.data(),
              static_cast<int>(N), 0.0, MZ.data(), static_cast<int>(N));
  // Out [K x K] col-major: Out = Z^T * MZ
  std::vector<double> out(K * K, 0.0);
  cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, static_cast<int>(K), static_cast<int>(K),
              static_cast<int>(N), 1.0, Z.data(), static_cast<int>(N), MZ.data(),
              static_cast<int>(N), 0.0, out.data(), static_cast<int>(K));
  for (size_t i = 0; i < K; ++i) {
    for (size_t j = i + 1; j < K; ++j) {
      double s = 0.5 * (out[j * K + i] + out[i * K + j]);
      out[j * K + i] = s;
      out[i * K + j] = s;
    }
  }
  return out;
}

TargetResult solve_eigen_target(const CompiledTarget& target, const RunOptions& opts) {
  const auto& g = target.val_grad_graph;
  FlatParamLayout layout(g.params);
  const size_t N = layout.total_dim;
  if (N == 0 || layout.any_bounds || target.num_ineq > 0) {
    throw RefuseError("eigen requires unconstrained decision variable(s) with no inequalities");
  }
  if (N > 4096) {
    throw RefuseError("eigen supports up to 4096 discretized coefficients (got " +
                      std::to_string(N) + ")");
  }

  GraphRunner runner(g, opts, true);
  const size_t m_eq = static_cast<size_t>(target.num_eq);
  const bool has_eq = m_eq > 0;

  ALContext obj_al;
  obj_al.active = has_eq;
  obj_al.scale = 1.0;
  obj_al.rho = 0.0;
  obj_al.lam.assign(m_eq, 0.0);

  // 1. Check objective homogeneity at x = 0 (F(x) is already sign-folded minimization loss!)
  std::vector<double> x0(N, 0.0);
  ValGrad vg0 = eval_val_grad(runner, layout, x0, {}, &obj_al, has_eq, false);

  // 2. Assemble objective Hessian A where grad_F(x) = A x
  std::vector<double> A(N * N, 0.0);
  for (size_t k = 0; k < N; ++k) {
    std::vector<double> ek(N, 0.0);
    ek[k] = 1.0;
    ValGrad vgk = eval_val_grad(runner, layout, ek, {}, &obj_al, has_eq, false);
    for (size_t i = 0; i < N; ++i) {
      A[k * N + i] = vgk.grad[i] - vg0.grad[i];
    }
  }
  double sA = 0.0;
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = i + 1; j < N; ++j) {
      double s = 0.5 * (A[j * N + i] + A[i * N + j]);
      A[j * N + i] = s;
      A[i * N + j] = s;
    }
  }
  for (double v : A) sA = std::max(sA, std::abs(v));
  if (sA == 0.0 || !std::isfinite(sA)) {
    throw RefuseError("eigen: objective has zero quadratic curvature");
  }
  double hom_tol = is_f32_backend(runner.resolved) ? 1e-4 : 1e-8;
  if (std::abs(vg0.loss) > hom_tol * (1.0 + sA) || max_abs_vec(vg0.grad) > hom_tol * (1.0 + sA)) {
    throw RefuseError("eigen requires a homogeneous quadratic objective q(v) with q(0) = 0 and grad q(0) = 0");
  }

  // Verify pure quadratic form on a probe vector u
  std::vector<double> u(N, 0.0);
  for (size_t i = 0; i < N; ++i) u[i] = std::sin(static_cast<double>(i + 1) * 1.37);
  double un = norm2_vec(u);
  for (double& ui : u) ui /= un;
  ValGrad vgu = eval_val_grad(runner, layout, u, {}, &obj_al, has_eq, false);
  double quad_pred = 0.0;
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < N; ++j) {
      quad_pred += 0.5 * u[i] * A[j * N + i] * u[j];
    }
  }
  double q_tol = is_f32_backend(runner.resolved) ? 1e-3 : 1e-7;
  if (std::abs(vgu.loss - quad_pred) > q_tol * (1.0 + std::abs(quad_pred))) {
    throw RefuseError("eigen requires a pure quadratic objective");
  }

  // 3. Classify constraints into homogeneous linear rows J0 and positive unit-norm quadratic B
  std::vector<std::vector<double>> lin_rows;
  std::vector<double> B(N * N, 0.0);
  int norm_i = -1;
  double norm_r0 = -1.0;

  if (!has_eq) {
    // Implicit Euclidean unit sphere x^T x = 1
    for (size_t i = 0; i < N; ++i) B[i * N + i] = 1.0;
  } else {
    const auto& r0 = vg0.eq_res;
    for (size_t i = 0; i < m_eq; ++i) {
      ALContext ci_al;
      ci_al.active = true;
      ci_al.scale = 0.0;
      ci_al.rho = 0.0;
      ci_al.lam.assign(m_eq, 0.0);
      ci_al.lam[i] = 1.0;

      ValGrad vgi0 = eval_val_grad(runner, layout, x0, {}, &ci_al, true, false);
      double jn = max_abs_vec(vgi0.grad);

      if (std::abs(r0[i]) <= hom_tol * std::max(1.0, jn) && jn > 0.0) {
        // Check linearity on probe u: r_eq_i(u) ~= g_i0 . u
        double lin_pred = dot_vec(vgi0.grad, u);
        if (std::abs(vgu.eq_res[i] - lin_pred) > q_tol * (1.0 + std::abs(lin_pred))) {
          throw RefuseError("eigen: constraint " + std::to_string(i + 1) +
                            " is neither homogeneous linear nor a unit norm");
        }
        lin_rows.push_back(vgi0.grad);
      } else if (std::abs(r0[i]) > hom_tol && jn <= hom_tol * (1.0 + std::abs(r0[i]))) {
        if (norm_i >= 0) {
          throw RefuseError("eigen: multiple quadratic norm constraints are not supported");
        }
        norm_i = static_cast<int>(i);
        double sign_c = (r0[i] < 0.0) ? 1.0 : -1.0; // ensure r(x) = x^T B x - |r0| = 0
        norm_r0 = -std::abs(r0[i]);
        ci_al.lam[i] = sign_c;

        std::vector<double> Hc(N * N, 0.0);
        for (size_t k = 0; k < N; ++k) {
          std::vector<double> ek(N, 0.0);
          ek[k] = 1.0;
          ValGrad vgck = eval_val_grad(runner, layout, ek, {}, &ci_al, true, false);
          for (size_t r = 0; r < N; ++r) {
            Hc[k * N + r] = vgck.grad[r];
          }
        }
        double denom = 2.0 * (-norm_r0);
        for (size_t r = 0; r < N; ++r) {
          for (size_t c = r; c < N; ++c) {
            double sym = 0.5 * (Hc[c * N + r] + Hc[r * N + c]) / denom;
            B[c * N + r] = sym;
            B[r * N + c] = sym;
          }
        }
      } else {
        throw RefuseError("eigen: constraint " + std::to_string(i + 1) +
                          " is neither homogeneous linear nor a positive unit norm");
      }
    }
    if (norm_i < 0) {
      throw RefuseError("eigen requires a unit-norm quadratic constraint (e.g. st ||v||^2 = 1)");
    }
  }

  // 4. Project onto null space Z of linear rows, whiten B_p, and solve symmetric eigenproblem
  size_t K = 0;
  std::vector<double> Z = compute_null_space(lin_rows, N, K);
  if (K == 0) {
    throw RefuseError("eigen: linear constraints leave no degrees of freedom");
  }

  std::vector<double> Ap = (lin_rows.empty()) ? A : project_quadratic(A, Z, N, K);
  std::vector<double> Bp = (lin_rows.empty()) ? B : project_quadratic(B, Z, N, K);

  std::vector<double> S, U;
  sym_eigh(K, Bp, S, U);
  double smax = S.empty() ? 0.0 : S.back();
  if (smax <= 0.0) {
    throw RefuseError("eigen: norm quadratic form is not positive on the feasible subspace");
  }
  for (double si : S) {
    if (si < -1e-7 * smax) {
      throw RefuseError("eigen: norm quadratic form is indefinite (negative eigenvalue)");
    }
  }

  double keep_thresh = std::max(static_cast<double>(K) * 2.220446049250313e-16, 1e-13) * smax;
  std::vector<size_t> keep_idx, drop_idx;
  for (size_t k = 0; k < K; ++k) {
    if (S[k] > keep_thresh) keep_idx.push_back(k);
    else drop_idx.push_back(k);
  }
  if (keep_idx.empty()) {
    throw RefuseError("eigen: norm form is numerically zero");
  }

  const size_t K1 = keep_idx.size();
  // P1 [K x K1] col-major
  std::vector<double> P1(K * K1, 0.0);
  std::vector<double> rt(K1, 0.0);
  for (size_t j = 0; j < K1; ++j) {
    size_t col = keep_idx[j];
    rt[j] = std::sqrt(S[col]);
    for (size_t r = 0; r < K; ++r) P1[j * K + r] = U[col * K + r];
  }

  std::vector<double> A11 = project_quadratic(Ap, P1, K, K1);

  // Whiten M = A11 / outer(rt, rt)
  std::vector<double> M_wh(K1 * K1, 0.0);
  for (size_t c = 0; c < K1; ++c) {
    for (size_t r = 0; r < K1; ++r) {
      M_wh[c * K1 + r] = A11[c * K1 + r] / (rt[r] * rt[c]);
    }
  }
  std::vector<double> lam, V_wh;
  sym_eigh(K1, M_wh, lam, V_wh);

  // Lowest eigenpair (column 0 of V_wh, since loss F is already sign-folded!)
  std::vector<double> ya(K1, 0.0);
  for (size_t j = 0; j < K1; ++j) ya[j] = V_wh[j] / rt[j];

  // y = P1 * ya [K]
  std::vector<double> y(K, 0.0);
  for (size_t j = 0; j < K1; ++j) {
    for (size_t r = 0; r < K; ++r) y[r] += P1[j * K + r] * ya[j];
  }

  // x = Z * y [N]
  std::vector<double> v_star(N, 0.0);
  if (lin_rows.empty()) {
    v_star = std::move(y);
  } else {
    for (size_t k = 0; k < K; ++k) {
      for (size_t r = 0; r < N; ++r) v_star[r] += Z[k * N + r] * y[k];
    }
  }

  // Deterministic sign orientation
  size_t max_idx = 0;
  for (size_t i = 1; i < N; ++i) {
    if (std::abs(v_star[i]) > std::abs(v_star[max_idx])) max_idx = i;
  }
  if (v_star[max_idx] < 0.0) {
    for (double& vi : v_star) vi = -vi;
  }

  // 5. Closing exact norm rescaling in active backend arithmetic
  if (norm_i >= 0) {
    for (int pass = 0; pass < 2; ++pass) {
      ValGrad vgx = eval_val_grad(runner, layout, v_star, {}, &obj_al, true, false);
      double rx = vgx.eq_res[static_cast<size_t>(norm_i)];
      double sign_c = (vg0.eq_res[static_cast<size_t>(norm_i)] < 0.0) ? 1.0 : -1.0;
      double q = (sign_c * rx) / (-norm_r0) + 1.0;
      if (std::isfinite(q) && q > 0.0) {
        double inv_sq = 1.0 / std::sqrt(q);
        for (double& vi : v_star) vi *= inv_sq;
      }
    }
  }

  // 6. Certified evaluation & generalized eigenpair residual ||A11 ya - lam0 S1 ya||_inf
  ValGrad vg_star = eval_val_grad(runner, layout, v_star, {}, &obj_al, has_eq, false);
  double lam0 = lam[0];
  double eig_res_inf = 0.0;
  for (size_t r = 0; r < K1; ++r) {
    double lhs = 0.0;
    for (size_t c = 0; c < K1; ++c) lhs += A11[c * K1 + r] * ya[c];
    double rhs = lam0 * S[keep_idx[r]] * ya[r];
    eig_res_inf = std::max(eig_res_inf, std::abs(lhs - rhs));
  }

  TargetResult res;
  res.name = target.name;
  res.kind = TaskKind::Eigen;
  res.sel_kind = target.sel_kind;
  res.active_backend = runner.active_label();
  res.solver_chain = "eigen";
  res.status = "eigen";
  res.objective = vg_star.raw_obj;
  res.grad_inf_norm = eig_res_inf;
  res.constraint_violation = max_constraint_viol(vg_star);
  res.iterations = 1;
  res.eval_calls = runner.calls;
  double eig_obj_scale = 0.5 * ((norm_i >= 0) ? (-norm_r0) : 1.0) * (target.maximize ? -1.0 : 1.0);
  res.spectrum.resize(lam.size());
  for (size_t i = 0; i < lam.size(); ++i) {
    res.spectrum[i] = eig_obj_scale * lam[i];
  }

  auto unflat = layout.unflatten(v_star);
  for (size_t p = 0; p < g.params.size(); ++p) {
    res.params.push_back(ParamResult{g.params[p].name, g.params[p].shape, unflat[p]});
  }

  if (target.sel_kind == "min" || target.sel_kind == "max") {
    res.value_shape = {};
    res.value = {res.objective};
  } else if (res.params.size() == 1) {
    res.value_shape = res.params[0].shape;
    res.value = res.params[0].values;
  }
  return res;
}

// ------------------------------------------------------------------ Root Solver

// via root: solve the equality constraints, F(x) = 0, with nothing to
// minimise. Damped Gauss-Newton on the residual itself: a least-squares step
// on the Jacobian by SVD (never on J^T J), halved until the residual's norm
// falls. The same method, tolerances and words as sel's solvers/root.py.
TargetResult solve_root_target(const CompiledTarget& target, const RunOptions& opts) {
  const auto& g = target.val_grad_graph;
  FlatParamLayout layout(g.params);
  const size_t N = layout.total_dim;
  const size_t m = static_cast<size_t>(target.num_eq);
  if (target.num_ineq > 0 || layout.any_bounds) {
    throw RefuseError("'" + target.name +
                      "': via root solves equations; it has inequality constraints");
  }
  if (m == 0) throw RefuseError("'" + target.name + "': via root has no equations to solve");
  if (N > 4096) {
    throw RefuseError("'" + target.name + "': via root supports up to 4096 unknowns (got " +
                      std::to_string(N) + ")");
  }

  GraphRunner runner(g, opts, true);
  ALContext off;  // objective and multipliers off: the gradient is J^T lam
  off.active = true;
  off.scale = 0.0;
  off.rho = 0.0;
  off.lam.assign(m, 0.0);
  ALContext on = off;  // objective on, to read its value
  on.scale = 1.0;

  std::vector<double> x = layout.init_for_seed(g.params, false, 0);
  {
    std::mt19937_64 rng(0);
    std::normal_distribution<double> nd(0.0, 1.0);
    double f0 = eval_full_dataset_val_grad(runner, layout, x, &on, true, false).raw_obj;
    for (int k = 0; k < 2; ++k) {
      std::vector<double> q = x;
      for (double& v : q) v += nd(rng);
      double fq = eval_full_dataset_val_grad(runner, layout, q, &on, true, false).raw_obj;
      if (fq != f0) {
        throw RefuseError("'" + target.name +
                          "': via root needs a constant objective, e.g. @[x] 0 st f(x) = 0");
      }
    }
  }

  auto residual = [&](const std::vector<double>& at) {
    return eval_full_dataset_val_grad(runner, layout, at, &off, true, false).eq_res;
  };
  auto norm2 = [](const std::vector<double>& v) {
    double s = 0.0;
    for (double e : v) s += e * e;
    return std::sqrt(s);
  };
  auto all_finite = [](const std::vector<double>& v) {
    for (double e : v) {
      if (!std::isfinite(e)) return false;
    }
    return true;
  };

  // p = argmin ||J p + r|| of smallest norm, and what it leaves, J p + r
  auto least_squares_step = [&](const std::vector<double>& J, const std::vector<double>& at_r,
                                std::vector<double>& p, std::vector<double>& left) {
    __LAPACK_int mm = static_cast<__LAPACK_int>(m), nn = static_cast<__LAPACK_int>(N), nrhs = 1;
    __LAPACK_int ldb = std::max(mm, nn), lrank = 0, lwork = -1, info = 0, iwq = 0;
    std::vector<double> A(m * N), b(static_cast<size_t>(ldb), 0.0), sv(std::min(m, N));
    for (size_t i = 0; i < m; ++i) {
      for (size_t j = 0; j < N; ++j) A[j * m + i] = J[i * N + j];
      b[i] = -at_r[i];
    }
    double rcond = -1.0, wq = 0.0;
    dgelsd_(&mm, &nn, &nrhs, A.data(), &mm, b.data(), &ldb, sv.data(), &rcond, &lrank, &wq, &lwork,
            &iwq, &info);
    lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(wq));
    std::vector<double> work(static_cast<size_t>(lwork));
    std::vector<__LAPACK_int> iwork(static_cast<size_t>(std::max<__LAPACK_int>(1, iwq)));
    dgelsd_(&mm, &nn, &nrhs, A.data(), &mm, b.data(), &ldb, sv.data(), &rcond, &lrank, work.data(),
            &lwork, iwork.data(), &info);
    if (info != 0) return -1;
    p.assign(b.begin(), b.begin() + static_cast<ptrdiff_t>(N));
    left = at_r;
    for (size_t i = 0; i < m; ++i) {
      for (size_t j = 0; j < N; ++j) left[i] += J[i * N + j] * p[j];
    }
    return static_cast<int>(lrank);
  };

  // Is every residual at its own equation's rounding? sel asks only for 1e-6,
  // which passes a near miss: the residual of x^2 + 1e-7 is 1e-7 at x = 0, and
  // nowhere less. Rounding is how far a residual moves when x does by a few
  // units in the last place, equation by equation, so that one equation's never
  // excuses another's miss. A small step that shrinks the residual proves
  // nothing: on the way down to a near miss every step does.
  const bool f32 = is_f32_backend(runner.resolved);
  const double ulp = f32 ? static_cast<double>(std::numeric_limits<float>::epsilon())
                     : is_df64_backend(runner.resolved) ? 0x1p-46
                                                        : std::numeric_limits<double>::epsilon();
  const double units = f32 ? 8.0 : 64.0;
  // With a function unknown, u: 0..1 -> R, the equations hold at more points
  // than u has coefficients, and what is left is the error of the grid, which
  // rounding does not bound. Those equations keep sel's 1e-6. One that no
  // function takes part in is held to its own rounding, as everywhere else.
  // Asked where a seed's solve ends: elsewhere an equation may be undefined, and
  // nan differs from nan. Only a residual within 1e-6, so a number, uses it.
  std::vector<char> on_grid(m, 0);
  auto find_grid_equations = [&](const std::vector<double>& at, const std::vector<double>& at_r) {
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> u(0.5, 1.5);
    std::vector<double> moved = at;
    bool any = false;
    size_t off_p = 0;
    for (size_t p = 0; p < g.params.size(); ++p) {
      for (size_t j = 0; j < layout.sizes[p]; ++j) {
        if (g.params[p].cheb_meta.is_cheb) moved[off_p + j] += u(rng);
      }
      any = any || g.params[p].cheb_meta.is_cheb;
      off_p += layout.sizes[p];
    }
    if (!any) return;
    const std::vector<double> rm = residual(moved);
    for (size_t i = 0; i < m && i < rm.size(); ++i) on_grid[i] = rm[i] != at_r[i];
  };
  auto at_rounding = [&](const std::vector<double>& at, const std::vector<double>& at_r,
                         bool grid_too = true) {
    double worst = 0.0;
    for (double e : at_r) worst = std::max(worst, std::isfinite(e) ? std::abs(e) : 1.0);
    if (worst == 0.0) return true;
    if (worst > 1e-6) return false;
    std::vector<double> noise(m, 0.0);
    std::mt19937_64 rng(0);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (int k = 0; k < 8; ++k) {
      std::vector<double> near = at;
      for (double& v : near) v += 4.0 * ulp * u(rng) * std::max(1.0, std::abs(v));
      const std::vector<double> rn = residual(near);
      for (size_t i = 0; i < m && i < rn.size(); ++i) {
        noise[i] = std::max(noise[i], std::abs(rn[i] - at_r[i]));
      }
    }
    for (size_t i = 0; i < m; ++i) {
      if (!grid_too && on_grid[i]) continue;
      if (!(std::abs(at_r[i]) <= units * noise[i])) return false;
    }
    return true;
  };

  const int max_iter = (!target.strategy.stages.empty() && target.strategy.stages[0].steps > 0)
                           ? target.strategy.stages[0].steps
                           : 100;
  // one solve from each seed's start; the smallest residual is the answer
  const int seed_lo = target.strategy.has_seeds ? target.strategy.seed_lo : 0;
  const int seed_hi = target.strategy.has_seeds ? target.strategy.seed_hi : 0;
  std::vector<double> best_x, best_r;
  int best_it = 0, best_rank = -1, best_seed = seed_lo;
  double best_viol = std::numeric_limits<double>::infinity();
  bool best_grid = false;
  bool best_ok = false, best_spent = false;  // at rounding; still going down when the steps ran out
  for (int seed = seed_lo; seed <= seed_hi; ++seed) {
  if (target.strategy.has_seeds) x = layout.init_for_seed(g.params, true, seed);
  bool ok = false, spent = true;
  std::vector<double> r = residual(x);
  if (r.size() != m) throw std::runtime_error("via root: residual size mismatch");
  int it = 0;
  int rank = -1;
  for (it = 1; it <= max_iter; ++it) {
    std::vector<double> J = eval_eq_jacobian(runner, layout, x, m, 0);  // row-major [m x N]
    spent = false;
    if (!all_finite(J)) break;
    std::vector<double> p, left;
    const int lrank = least_squares_step(J, r, p, left);
    if (lrank < 0) break;
    rank = lrank;

    const double n0 = norm2(r);
    double t = 1.0;
    std::vector<double> cand(N), rn;
    bool stepped = false;
    while (t > 1e-10) {
      for (size_t j = 0; j < N; ++j) cand[j] = x[j] + t * p[j];
      rn = residual(cand);
      if (all_finite(rn) && norm2(rn) <= (1.0 - 1e-4 * t) * n0) {
        stepped = true;
        break;
      }
      t *= 0.5;
    }
    if (!stepped) break;
    x = cand;
    r = rn;
    if (at_rounding(x, r)) break;
    spent = true;
  }
  ok = at_rounding(x, r);
  // Rows of very different sizes: the rounding of the largest hides what is
  // left in the smallest, and no step lowers the norm. Weigh them alike, and
  // take such a step only if it arrives.
  if (!ok && !spent) {
    std::vector<double> J = eval_eq_jacobian(runner, layout, x, m, 0);
    std::vector<double> rs = r, p, left;
    for (size_t i = 0; i < m; ++i) {
      double big = 0.0;
      for (size_t c = 0; c < N; ++c) big = std::max(big, std::abs(J[i * N + c]));
      if (big == 0.0) continue;
      for (size_t c = 0; c < N; ++c) J[i * N + c] /= big;
      rs[i] /= big;
    }
    if (all_finite(J) && all_finite(rs) && least_squares_step(J, rs, p, left) >= 0) {
      std::vector<double> cand = x;
      for (size_t c = 0; c < N; ++c) cand[c] += p[c];
      const std::vector<double> rn = residual(cand);
      if (all_finite(rn) && at_rounding(cand, rn)) {
        x = cand;
        r = rn;
        ok = true;
      }
    }
  }
  bool grid = false;  // a root only up to the grid's error
  if (!ok) {
    find_grid_equations(x, r);
    ok = grid = at_rounding(x, r, false);
  }
  it = std::min(it, max_iter);
  double seed_viol = 0.0;
  for (double e : r) seed_viol = std::max(seed_viol, std::abs(e));
  if (best_x.empty() || (ok && !best_ok) || (ok == best_ok && seed_viol < best_viol)) {
    best_viol = seed_viol;
    best_ok = ok;
    best_grid = grid;
    best_spent = spent;
    best_x = x;
    best_r = r;
    best_it = it;
    best_rank = rank;
    best_seed = seed;
  }
  }
  x = best_x;
  const std::vector<double>& r = best_r;
  const int it = best_it, rank = best_rank;

  // with more equations than unknowns the best point has a residual: say whether this is it
  std::vector<double> J = eval_eq_jacobian(runner, layout, x, m, 0);
  std::vector<double> jtr(N, 0.0);
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < N; ++j) jtr[j] += J[i * N + j] * r[i];
  }
  const double slope = norm2(jtr) / std::max(norm2(J) * norm2(r), 1e-300);
  const bool stationary = std::isfinite(slope) && slope <= 1e-6;
  double viol = 0.0;
  for (double e : r) viol = std::max(viol, std::abs(e));
  const bool converged = best_ok;

  TargetResult res;
  res.name = target.name;
  res.kind = TaskKind::Selection;
  res.sel_kind = target.sel_kind;
  res.active_backend = runner.active_label();
  res.solver_chain = "root";
  res.objective = eval_full_dataset_val_grad(runner, layout, x, &on, true, false).raw_obj;
  res.grad_inf_norm = 0.0;
  res.constraint_violation = viol;
  res.iterations = it;
  res.eval_calls = runner.calls;
  res.winning_seed = best_seed;
  const std::string size = std::to_string(m) + " equations, " + std::to_string(N) + " unknowns";
  if (converged) {
    res.status = "root";
    res.note = "a root: " + size;
    if (rank >= 0 && static_cast<size_t>(rank) < N) {
      res.note += ", Jacobian rank " + std::to_string(rank) + ", so the root is not isolated";
    }
    if (best_grid) {
      std::ostringstream os;
      os << ", largest residual " << std::scientific << std::setprecision(1) << viol
         << ": within 1e-6, which is all that is asked of a function on a grid";
      res.note += os.str();
    }
  } else {
    res.status = "not a root";
    std::ostringstream os;
    if (stationary && !best_spent) {
      os << "not a root: the closest point, largest residual " << std::scientific
         << std::setprecision(1) << viol << "; " << size;
    } else if (best_spent) {
      os << "not a root: the residual was still going down after " << it << " steps, largest "
         << std::scientific << std::setprecision(1) << viol << "; " << size
         << "; via root(n) sets the number of steps";
    } else {
      os << "not a root: stopped early; " << size;
    }
    res.note = os.str();
  }

  auto unflat = layout.unflatten(x);
  for (size_t p = 0; p < g.params.size(); ++p) {
    res.params.push_back(ParamResult{g.params[p].name, g.params[p].shape, unflat[p]});
  }
  if (target.sel_kind == "min" || target.sel_kind == "max") {
    res.value_shape = {};
    res.value = {res.objective};
  } else if (res.params.size() == 1) {
    res.value_shape = res.params[0].shape;
    res.value = res.params[0].values;
  }
  return res;
}

// ------------------------------------------------------------------ Min-max: the last check

// The answer (x, y) of `@[x] ^[y] f` claims two things: y maximises f(x, .),
// and x minimises phi(x) = max over y of f(x, y). A vanishing gradient says
// neither (0 - x^2 - y^2 has one at its x-maximum, x^2 + y^2 at its
// y-minimum), so both are searched for a counterexample:
//  - a y' with f(x, y') above f(x, y). Near and far: the outer player's
//    problem is stated on the maximum, so a second-best peak is a wrong answer.
//  - an x' next to x with phi(x') below f(x, y). f(x', y) alone does not say:
//    the maximiser answers a move of x, so y is raised again at each x' that
//    looks lower. In 4 x y - x^2 - 2 y^2, x = 0 is a maximum of f(., 0) and is
//    the right answer, because phi(x) = x^2.
// Like probe_around, this is a falsifier. For x it is a local one, as it is for
// a plain minimum. Where y could not be raised to a maximum, nothing is claimed.
struct GameCheck {
  bool ok = false;
  std::string status;       // what to report when it is not
  std::string note;
  std::vector<double> y_better;  // whole point, with a y that beats the answer's
};

class GameChecker {
 public:
  // `maximize`: max over x of min over y, checked as the same game on -f, whose
  // gradient is the one the graph gives.
  GameChecker(GraphRunner& r, const FlatParamLayout& l, size_t outer, int rows, bool maximize)
      : runner(r), layout(l), nx(outer), n(l.total_dim), measure_rows(rows),
        sign(maximize ? -1.0 : 1.0), f32(is_f32_backend(r.resolved)) {}

  GameCheck check(const std::vector<double>& z, const ValGrad& at) {
    GameCheck out;
    const double f0 = sign * at.raw_obj;
    const double base_y = scale_of(z, nx, n), base_x = scale_of(z, 0, nx);
    std::mt19937_64 rng(0);

    // ---- the maximiser
    std::vector<std::vector<double>> starts;
    std::vector<double> start_f;
    double floor = 0.0;
    auto higher_y = [&](const std::vector<double>& zp) {
      out.status = "refuted";
      out.note = "the inner player is not at an optimum: a better point was found";
      out.y_better = zp;
      return out;
    };
    const auto dirs_y = directions(nx, n, rng);
    const auto dirs_x = directions(0, nx, rng);
    const double sp_y = spread(ring(z, dirs_y, base_y), f0);
    const double sp_x = spread(ring(z, dirs_x, base_x), f0);
    floor = (f32 ? 1e-6 : 1e-12) * sp_y;
    // what rounding leaves of a gradient, times a step: at the answer of a game
    // linear in y, the objective does not depend on y at all
    const double flat = 1.5 * rounding(spread(ring(z, dirs_y, 0.1 * base_y), f0),
                                       spread(ring(z, dirs_x, 0.1 * base_x), f0));
    const std::vector<double> radii = f32 ? std::vector<double>{3e-2, 1e-1, 1.0, 10.0, 1e2, 1e4, 1e6}
                                          : std::vector<double>{1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e4, 1e6};
    for (double r : radii) {
      overflowed = false;
      const std::vector<Probed> g = ring(z, dirs_y, r * base_y);
      if (overflowed) {
        out.status = "refuted";
        out.note = "the inner player's objective grows without bound";
        return out;
      }
      const double sp = spread(g, f0);
      const double rel = r < 0.1 ? (f32 ? 1e-3 : 1e-5) : (f32 ? 1e-5 : 1e-9);
      for (const Probed& p : g) {
        if (p.f - f0 > std::max({rel * sp, floor, flat * r, rounding(f0, p.f)})) return higher_y(p.z);
        if (r >= 1.0 && r <= 1e2) {
          starts.push_back(p.z);
          start_f.push_back(p.f);
        }
      }
      if (r == radii.front() || r == 1e-2) {
        const double pg = layout_part_inf(z, at.grad, nx, n);
        if (pg * r * base_y > std::max((f32 ? 1e-1 : 1e-2) * sp, flat * r)) {
          out.status = "not converged";
          out.note = "the inner player's gradient is not small beside the objective's own change";
          return out;
        }
      }
    }
    // A scan near the answer, ten times its size each way, and one of the whole
    // box: along each unknown with both bounds, from the one to the other.
    {
      const size_t ny = n - nx;
      bool wider = false;  // the box reaches past the near scan
      std::vector<double> near_lo(n), near_hi(n), box_lo(n), box_hi(n);
      for (size_t i = nx; i < n; ++i) {
        near_lo[i] = std::max(lower(i), std::min(z[i], upper(i)) - 10.0 * base_y);
        near_hi[i] = std::min(upper(i), std::max(z[i], lower(i)) + 10.0 * base_y);
        const bool boxed = std::isfinite(lower(i)) && std::isfinite(upper(i));
        box_lo[i] = boxed ? lower(i) : near_lo[i];
        box_hi[i] = boxed ? upper(i) : near_hi[i];
        wider = wider || box_lo[i] < near_lo[i] || box_hi[i] > near_hi[i];
      }
      std::uniform_real_distribution<double> u(0.0, 1.0);
      std::vector<std::vector<double>> peaks;  // where a scan along one unknown turns down
      std::vector<double> peak_f;
      for (int whole = 0; whole < (wider ? 2 : 1); ++whole) {
        const auto& lo = whole ? box_lo : near_lo;
        const auto& hi = whole ? box_hi : near_hi;
        const int count = ny == 1 ? (whole ? 1000 : 400) : (ny <= 8 ? 256 : 32);
        std::vector<Probed> g;
        for (int k = 0; k < count; ++k) {
          std::vector<double> zp = z;
          for (size_t i = nx; i < n; ++i) {
            const double t = ny == 1 ? static_cast<double>(k) / (count - 1) : u(rng);
            zp[i] = lo[i] + t * (hi[i] - lo[i]);
          }
          const double f = value(zp);
          if (std::isfinite(f)) g.push_back({std::move(zp), f});
          else if (f > 0.0) return higher_y(zp);
        }
        const double sp = spread(g, f0);
        for (size_t k = 0; k < g.size(); ++k) {
          const Probed& p = g[k];
          if (p.f - f0 > std::max({(f32 ? 1e-5 : 1e-9) * sp, floor, 10.0 * flat, rounding(f0, p.f)})) {
            return higher_y(p.z);
          }
          starts.push_back(p.z);
          start_f.push_back(p.f);
          if (ny == 1 && k > 0 && k + 1 < g.size() && p.f > g[k - 1].f && p.f >= g[k + 1].f) {
            peaks.push_back(p.z);
            peak_f.push_back(p.f);
          }
        }
      }
      // and uphill from the best of what was seen, for a narrow peak
      std::vector<size_t> order(starts.size());
      std::iota(order.begin(), order.end(), size_t{0});
      std::sort(order.begin(), order.end(),
                [&](size_t a, size_t b) { return start_f[a] > start_f[b]; });
      const double goal = f0 + std::max({(f32 ? 1e-5 : 1e-7) * (1.0 + std::abs(f0)), floor});
      for (size_t k = 0; k < order.size() && k < 24; k += 4) {
        std::vector<double> zp = starts[order[k]];
        if (raise_y(zp, goal) == Raise::reached) return higher_y(zp);
      }
      // the best starts can all sit on the answer's own hill, so the highest of
      // the scan's other peaks are climbed too
      order.resize(peaks.size());
      std::iota(order.begin(), order.end(), size_t{0});
      std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return peak_f[a] > peak_f[b]; });
      for (size_t k = 0; k < order.size() && k < 8; ++k) {
        std::vector<double> zp = peaks[order[k]];
        if (raise_y(zp, goal) == Raise::reached) return higher_y(zp);
      }
    }

    // ---- the minimiser, against the maximiser's best reply
    const double floor_x = (f32 ? 1e-6 : 1e-12) * sp_x;
    bool unresolved = false;
    for (double r : f32 ? std::vector<double>{3e-2, 1e-1} : std::vector<double>{1e-4, 1e-3, 1e-2}) {
      const std::vector<Probed> g = ring(z, dirs_x, r * base_x);
      const double sp = spread(g, f0);
      const double pg = layout_part_inf(z, at.grad, 0, nx);
      if (pg * r * base_x > std::max((f32 ? 1e-1 : 1e-2) * sp, flat * r)) {
        out.status = "not converged";
        out.note = "the outer player's gradient is not small beside the objective's own change";
        return out;
      }
      for (const Probed& p : g) {
        const double thr = std::max({(f32 ? 1e-3 : 1e-5) * sp, floor_x, rounding(f0, p.f)});
        if (p.f >= f0 - thr) continue;
        std::vector<double> zp = p.z;
        const Raise got = raise_y(zp, f0 - thr);
        if (got == Raise::reached) continue;
        if (got == Raise::at_maximum) {
          out.status = "refuted";
          out.note = "the outer player is not at an optimum against the inner player's best reply: "
                     "a better point was found";
          return out;
        }
        unresolved = true;
      }
    }
    if (unresolved) {
      out.status = "not converged";
      out.note = "not certified: the inner player's best reply next to the answer was not found";
      return out;
    }
    out.ok = true;
    return out;
  }

 private:
  struct Probed {
    std::vector<double> z;
    double f;
  };
  enum class Raise { reached, at_maximum, stopped };

  GraphRunner& runner;
  const FlatParamLayout& layout;
  size_t nx, n;
  int measure_rows;
  double sign;
  bool f32;
  bool overflowed = false;  // a value of +infinity was met in the last ring

  double lower(size_t i) const { return layout.any_bounds ? layout.lo[i] : -HUGE_VAL; }
  double upper(size_t i) const { return layout.any_bounds ? layout.hi[i] : HUGE_VAL; }

  ValGrad eval(const std::vector<double>& z) {
    ValGrad v = eval_full_dataset_val_grad(runner, layout, z, nullptr, false, false, measure_rows);
    v.raw_obj *= sign;
    return v;
  }
  double value(const std::vector<double>& z) { return eval(z).raw_obj; }

  double rounding(double a, double b) const {
    return 450.0 * (f32 ? static_cast<double>(std::numeric_limits<float>::epsilon())
                        : std::numeric_limits<double>::epsilon()) *
           std::max(std::abs(a), std::abs(b));
  }
  static double scale_of(const std::vector<double>& z, size_t from, size_t to) {
    double b = 1.0;
    for (size_t i = from; i < to; ++i) b = std::max(b, std::abs(z[i]));
    return b;
  }
  static double spread(const std::vector<Probed>& g, double f0) {
    double lo = f0, hi = f0;
    for (const Probed& p : g) {
      lo = std::min(lo, p.f);
      hi = std::max(hi, p.f);
    }
    return hi - lo;
  }
  // the projected gradient of one player's own problem, in its largest entry
  double layout_part_inf(const std::vector<double>& z, const std::vector<double>& grad, size_t from,
                         size_t to) const {
    const double way = from == 0 ? 1.0 : -1.0;
    double mx = 0.0;
    for (size_t i = from; i < to; ++i) {
      if (!layout.is_active_bound(i, z[i], way * grad[i])) mx = std::max(mx, std::abs(grad[i]));
    }
    return mx;
  }

  std::vector<std::vector<double>> directions(size_t from, size_t to, std::mt19937_64& rng) const {
    std::vector<std::vector<double>> dirs;
    std::vector<size_t> axes(to - from);
    std::iota(axes.begin(), axes.end(), from);
    if (axes.size() > 32) {
      std::shuffle(axes.begin(), axes.end(), rng);
      axes.resize(32);
    }
    for (size_t a : axes) {
      std::vector<double> d(n, 0.0);
      d[a] = 1.0;
      dirs.push_back(std::move(d));
    }
    std::normal_distribution<double> normal(0.0, 1.0);
    for (int k = 0; k < 16 && to - from > 1; ++k) {
      std::vector<double> d(n, 0.0);
      double nn = 0.0;
      for (size_t i = from; i < to; ++i) {
        d[i] = normal(rng);
        nn += d[i] * d[i];
      }
      for (size_t i = from; i < to; ++i) d[i] /= std::sqrt(nn);
      dirs.push_back(std::move(d));
    }
    return dirs;
  }
  // the objective a step r away in each direction, both ways, kept in the box
  std::vector<Probed> ring(const std::vector<double>& z, const std::vector<std::vector<double>>& dirs,
                           double r) {
    std::vector<Probed> out;
    for (const auto& d : dirs) {
      for (double way : {1.0, -1.0}) {
        std::vector<double> zp(n);
        for (size_t i = 0; i < n; ++i) zp[i] = z[i] + way * r * d[i];
        layout.project(zp);
        if (zp == z) continue;
        const double f = value(zp);
        if (std::isfinite(f)) out.push_back({std::move(zp), f});
        else if (f > 0.0) overflowed = true;
      }
    }
    return out;
  }

  // Raises f over y from z, x held: Newton steps on |H|, which go uphill
  // whatever the curvature, inside the box. Stops as soon as f reaches `goal`.
  Raise raise_y(std::vector<double>& z, double goal) {
    const size_t ny = n - nx;
    double step0 = 1.0;
    ValGrad v = eval(z);
    for (int it = 0; it < 60; ++it) {
      if (!std::isfinite(v.raw_obj)) return Raise::stopped;
      if (v.raw_obj >= goal) return Raise::reached;
      std::vector<size_t> free;
      double pg = 0.0;
      for (size_t i = nx; i < n; ++i) {
        if (layout.is_active_bound(i, z[i], -v.grad[i])) continue;
        free.push_back(i);
        pg = std::max(pg, std::abs(v.grad[i]));
      }
      const double small = f32 ? 1e-4 : 1e-9;
      if (free.empty() || pg <= small * std::min(1.0, goal - v.raw_obj)) return Raise::at_maximum;
      std::vector<double> p(n, 0.0);
      if (ny <= 64) {
        const size_t m = free.size();
        std::vector<double> H(m * m, 0.0), w, V;
        for (size_t j = 0; j < m; ++j) {
          const double h = runner.fd_step_for_hessian() * std::max(1.0, std::abs(z[free[j]]));
          std::vector<double> zp = z;
          zp[free[j]] += h;
          const ValGrad a = eval(zp);
          zp[free[j]] = z[free[j]] - h;
          const ValGrad b = eval(zp);
          for (size_t i = 0; i < m; ++i) {
            const double e = (a.grad[free[i]] - b.grad[free[i]]) / (2.0 * h);
            if (!std::isfinite(e)) return Raise::stopped;
            H[i * m + j] += 0.5 * e;
            H[j * m + i] += 0.5 * e;
          }
        }
        sym_eigh(m, H, w, V);
        double wmax = 0.0;
        for (double e : w) wmax = std::max(wmax, std::abs(e));
        for (size_t k = 0; k < m; ++k) {
          double proj = 0.0;
          for (size_t i = 0; i < m; ++i) proj += V[k * m + i] * v.grad[free[i]];
          const double lam = std::max({std::abs(w[k]), 1e-7 * wmax, 1e-10});
          for (size_t i = 0; i < m; ++i) p[free[i]] += V[k * m + i] * proj / lam;
        }
      } else {
        for (size_t i : free) p[i] = v.grad[i];
      }
      bool moved = false;
      double t = step0;
      for (int ls = 0; ls < 50; ++ls, t *= 0.5) {
        std::vector<double> zp(n);
        for (size_t i = 0; i < n; ++i) zp[i] = z[i] + t * p[i];
        layout.project(zp);
        double gain = 0.0;
        for (size_t i = nx; i < n; ++i) gain += v.grad[i] * (zp[i] - z[i]);
        ValGrad vp = eval(zp);
        if (std::isfinite(vp.raw_obj) && vp.raw_obj > v.raw_obj &&
            vp.raw_obj >= v.raw_obj + 1e-4 * gain) {
          z = std::move(zp);
          v = std::move(vp);
          moved = true;
          break;
        }
      }
      if (ny > 64) step0 = std::min(1e6, 4.0 * t);
      if (!moved) {
        // no step rises any more: a maximum to rounding, if the gradient agrees
        return pg <= (f32 ? 1e-2 : 1e-5) * (1.0 + std::abs(v.raw_obj)) ? Raise::at_maximum
                                                                       : Raise::stopped;
      }
    }
    return Raise::stopped;
  }
};

// ------------------------------------------------------------------ Selections inside a target

// A selection inside another expression is solved by conjugate gradients or a
// three-point parabola, written into the graph. Both are exact where its
// objective is quadratic with an optimum, and give a plain wrong number where
// it is not: min[y] (y - 2)^4, or max[y] x y + y^2, which has no maximum. This
// evaluates the inner objective around the inner answer, at the target's own
// answer, and refuses the target unless the rule was exact there.
void require_inner_selections_solved(const CompiledTarget& target, const TargetResult& res,
                                     const RunOptions& opts) {
  auto refuse = [&](const std::string& label, const std::string& why) {
    throw RefuseError("'" + target.name + "': the selection " + label + " inside it " + why +
                      ", so the answer cannot be certified; a selection inside another expression "
                      "is supported where its objective is quadratic and has an optimum");
  };
  if (!target.inner_uncheckable.empty()) {
    refuse(target.inner_uncheckable, "sits inside a recurrence, where its answer cannot be checked");
  }
  if (target.inner_checks.empty()) return;
  RunOptions plain = opts;
  GraphRunner runner(target.inner_check_graph, plain);
  const bool f32 = is_f32_backend(runner.resolved);
  const double kRel = f32 ? 2e-3 : 1e-6;     // departure from a quadratic, and of the answer
  const double kNoise = f32 ? 2e-5 : 1e-11;  // rounding, against the largest value in play

  ExecutionInputs in;
  for (const auto& p : res.params) in.params.push_back(p.values);
  if (in.params.size() != target.inner_check_graph.params.size()) {
    refuse(target.inner_checks[0].label, "could not be evaluated again");
  }

  for (const auto& chk : target.inner_checks) {
    const size_t D = static_cast<size_t>(shape_numel(chk.item));
    if (D > 512) refuse(chk.label, "has more than 512 unknowns, too many to check");
    auto eval_at = [&](const std::vector<double>& delta) {
      in.inputs[chk.delta_name] = delta;
      auto outs = runner.eval(in);
      in.inputs.erase(chk.delta_name);
      for (int o : {chk.value_out, chk.grad_out}) {
        if (o < 0) continue;
        for (double v : outs[static_cast<size_t>(o)]) {
          if (!std::isfinite(v)) refuse(chk.label, "is not finite around its answer");
        }
      }
      return outs;
    };
    const auto at0 = eval_at(std::vector<double>(D, 0.0));
    const std::vector<double>& point = at0[static_cast<size_t>(chk.point_out)];
    const size_t B = at0[static_cast<size_t>(chk.value_out)].size();
    double base = 1.0;
    for (double v : point) {
      if (!std::isfinite(v)) refuse(chk.label, "has no finite answer");
      base = std::max(base, std::abs(v));
    }

    if (chk.grad_out < 0) {
      // one unknown and a recurrence in the body: values only
      if (D != 1) refuse(chk.label, "has a recurrence and several unknowns");
      for (double r : {0.1 * base, 0.3 * base, base, 3.0 * base, 10.0 * base, 100.0 * base}) {
        std::vector<std::vector<double>> f;
        for (double t : {-2.0, -1.0, 0.0, 1.0, 2.0}) {
          f.push_back(eval_at({t * r})[static_cast<size_t>(chk.value_out)]);
        }
        for (size_t b = 0; b < B; ++b) {
          double big = 0.0;
          for (const auto& row : f) big = std::max(big, std::abs(row[b]));
          const double curv = f[3][b] + f[1][b] - 2.0 * f[2][b];
          const double slope = 0.5 * (f[3][b] - f[1][b]);
          const double third = f[4][b] - f[0][b] - 2.0 * (f[3][b] - f[1][b]);
          const double fourth = f[4][b] + f[0][b] - 2.0 * f[2][b] - 4.0 * curv;
          const double tol = kRel * std::abs(curv) + kNoise * big;
          if (std::abs(third) > tol || std::abs(fourth) > tol) refuse(chk.label, "is not quadratic");
          if (curv < -kNoise * big || (curv <= kNoise * big && std::abs(slope) > kNoise * big)) {
            refuse(chk.label, "has no optimum");
          }
          if (std::abs(slope) > kRel * curv + kNoise * big) refuse(chk.label, "was not solved");
        }
      }
      continue;
    }

    const std::vector<double>& g0 = at0[static_cast<size_t>(chk.grad_out)];
    std::vector<std::vector<double>> cols(D);   // cols[j]: gradient change for a step in j, [B, D]
    double big = 0.0;
    for (double v : g0) big = std::max(big, std::abs(v));
    for (size_t j = 0; j < D; ++j) {
      std::vector<double> d(D, 0.0);
      d[j] = base;
      cols[j] = eval_at(d)[static_cast<size_t>(chk.grad_out)];
      for (size_t k = 0; k < cols[j].size(); ++k) {
        big = std::max(big, std::abs(cols[j][k]));
        cols[j][k] -= g0[k];
      }
    }
    // Along a line the gradient of a quadratic is straight. It is tried both
    // ways from the answer, since a kink or a second peak may lie on one side
    // only, at distances close enough that a bump of the answer's own size
    // cannot sit between two of them.
    auto check_step = [&](const std::vector<double>& d) {  // d in units of `base`
      std::vector<double> step(D);
      double r = 0.0;
      for (size_t j = 0; j < D; ++j) {
        step[j] = d[j] * base;
        r += d[j] * d[j];
      }
      r = std::sqrt(r);
      const auto gd = eval_at(step)[static_cast<size_t>(chk.grad_out)];
      for (size_t b = 0; b < B; ++b) {
        double err = 0.0, seen = 0.0;
        for (size_t i = 0; i < D; ++i) {
          double want = 0.0;
          for (size_t j = 0; j < D; ++j) want += cols[j][b * D + i] * d[j];
          err = std::max(err, std::abs(gd[b * D + i] - g0[b * D + i] - want));
          seen = std::max(seen, std::abs(want));
        }
        if (err > kRel * seen + kNoise * big * std::max(1.0, r) * static_cast<double>(D)) {
          refuse(chk.label, "is not quadratic");
        }
      }
    };
    std::vector<std::vector<double>> lines;
    if (D <= 8) {
      for (size_t j = 0; j < D; ++j) {
        lines.emplace_back(D, 0.0);
        lines.back()[j] = 1.0;
      }
    } else {
      for (size_t j = 0; j < D; ++j) {
        std::vector<double> back(D, 0.0);
        back[j] = -1.0;
        check_step(back);
      }
    }
    std::mt19937_64 rng(0);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (int k = 0; D > 1 && k < (D <= 8 ? 8 : 4); ++k) {
      std::vector<double> d(D);
      double nn = 0.0;
      for (double& v : d) {
        v = normal(rng);
        nn += v * v;
      }
      for (double& v : d) v /= std::sqrt(nn);
      lines.push_back(std::move(d));
    }
    for (const auto& line : lines) {
      for (double r : {0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 30.0,
                       100.0, 1000.0}) {
        for (double way : {r, -r}) {
          std::vector<double> d = line;
          for (double& v : d) v *= way;
          check_step(d);
        }
      }
    }
    for (size_t b = 0; b < B; ++b) {
      std::vector<double> H(D * D), w, V;
      for (size_t i = 0; i < D; ++i) {
        for (size_t j = 0; j < D; ++j) {
          H[i * D + j] = 0.5 * (cols[j][b * D + i] + cols[i][b * D + j]);  // per step of `base`
        }
      }
      sym_eigh(D, H, w, V);
      double wmax = 0.0;
      for (double e : w) wmax = std::max(wmax, std::abs(e));
      const double cut = std::max((f32 ? 1e-5 : 1e-10) * wmax, kNoise * big);
      double left = 0.0, off = 0.0;  // a slope with no curvature; the distance to the optimum
      for (size_t k = 0; k < D; ++k) {
        if (w[k] < -cut) refuse(chk.label, "has no optimum");
        double proj = 0.0;
        for (size_t i = 0; i < D; ++i) proj += V[k * D + i] * g0[b * D + i];
        if (w[k] <= cut) left += proj * proj;
        else off += (proj / w[k]) * (proj / w[k]);
      }
      if (std::sqrt(left) > 10.0 * kNoise * big + kRel * wmax) {
        refuse(chk.label, "has a slope with no curvature");
      }
      if (std::sqrt(off) > kRel) refuse(chk.label, "was not solved to its optimum");
    }
  }
}

// ------------------------------------------------------------------ Saddle Solver

TargetResult solve_saddle_target(const CompiledTarget& target, const RunOptions& opts) {
  if (target.num_eq > 0 || target.num_ineq > 0) {
    throw RefuseError("'" + target.name + "': constraints on a min-max game are not supported");
  }
  const auto& g = target.val_grad_graph;
  FlatParamLayout layout(g.params);
  if (layout.empty_box) {
    for (const auto& p : g.params) {
      if (!(p.lower_bound > p.upper_bound)) continue;
      std::ostringstream why;
      why << "'" << target.name << "': the bounds on '" << p.name << "' leave it no value ("
          << p.lower_bound << " to " << p.upper_bound << ")";
      throw RefuseError(why.str());
    }
  }
  if (target.strategy.stages.size() > 1) {
    throw RefuseError("'" + target.name + "': a min-max game takes one solver, not a chain");
  }
  if (target.strategy.has_seeds && target.strategy.seed_hi > target.strategy.seed_lo) {
    throw RefuseError("'" + target.name + "': a min-max game takes one seed, not a range: the "
                      "lowest value over the seeds is not the better answer of a game");
  }
  GraphRunner runner(g, opts, layout.total_dim <= 128);
  const size_t D = layout.total_dim;
  size_t outer_dim = 0;
  for (size_t p = 0; p < target.num_outer_params && p < layout.sizes.size(); ++p) {
    outer_dim += layout.sizes[p];
  }

  auto signed_grad = [&](const std::vector<double>& grad) {
    std::vector<double> F = grad;
    for (size_t i = outer_dim; i < D; ++i) F[i] = -F[i];
    return F;
  };

  std::string method = "eg";
  double lr = 0.05;
  int steps = 400;
  if (!target.strategy.stages.empty() && target.strategy.stages[0].method != "auto") {
    method = target.strategy.stages[0].method;
    lr = target.strategy.stages[0].lr;
    steps = target.strategy.stages[0].steps > 0 ? target.strategy.stages[0].steps : 1000;
    if (method != "eg" && method != "gda" && method != "adam" && method != "sgd") {
      throw RefuseError("'" + target.name + "': min-max game does not support solver '" + method + "'");
    }
  }

  std::vector<const InputSpec*> mb_specs;
  for (const auto& inp : g.inputs) {
    if (inp.is_minibatch_index && inp.dataset_rows > 0) mb_specs.push_back(&inp);
  }
  bool is_stochastic = !mb_specs.empty();
  if (is_stochastic && (target.strategy.stages.empty() || target.strategy.stages[0].method == "auto")) {
    method = "adam";
    lr = 1e-2;
    steps = 1500;
  }

  int seed = target.strategy.has_seeds ? target.strategy.seed_lo : 0;
  std::vector<double> z = layout.init_for_seed(g.params, target.strategy.has_seeds, seed);
  std::mt19937_64 rng(0xB5297A4D594F6E6DULL ^ static_cast<uint64_t>(seed + 13) ^
                      (static_cast<uint64_t>(target.strategy.program_seed) * 0x9FB21C651E98DF25ULL));

  auto sample_mb = [&]() {
    std::unordered_map<std::string, std::vector<double>> mb_in;
    for (const auto* spec : mb_specs) {
      int64_t bsz = shape_numel(spec->shape);
      std::uniform_int_distribution<int64_t> dist(0, spec->dataset_rows - 1);
      std::vector<double> idx(static_cast<size_t>(bsz));
      for (int64_t b = 0; b < bsz; ++b) idx[static_cast<size_t>(b)] = static_cast<double>(dist(rng));
      mb_in[spec->name] = std::move(idx);
    }
    return mb_in;
  };

  int iters_used = 0;
  const double tol = runner.grad_tol();

  auto play = [&]() {
    if (method == "adam" || method == "gda" || method == "sgd") {
      std::vector<double> m(D, 0.0), v(D, 0.0);
      for (int t = 1; t <= steps; ++t) {
        ++iters_used;
        auto mb = sample_mb();
        ValGrad vg = eval_val_grad(runner, layout, z, mb);
        auto F = signed_grad(vg.grad);
        if (!is_stochastic && layout.projected_grad_inf(z, F) <= tol) break;

        if (method == "adam") {
          double bc1 = 1.0 - std::pow(0.9, static_cast<double>(t));
          double bc2 = 1.0 - std::pow(0.999, static_cast<double>(t));
          for (size_t i = 0; i < D; ++i) {
            m[i] = 0.9 * m[i] + 0.1 * F[i];
            v[i] = 0.999 * v[i] + 0.001 * F[i] * F[i];
            z[i] -= lr * (m[i] / bc1) / (std::sqrt(v[i] / bc2) + 1e-8);
          }
        } else {
          for (size_t i = 0; i < D; ++i) z[i] -= lr * F[i];
        }
        layout.project(z);
      }
    } else {
      // Korpelevich Extragradient ("eg")
      for (int t = 1; t <= steps; ++t) {
        auto mb = sample_mb();
        ValGrad vg = eval_val_grad(runner, layout, z, mb);
        auto F = signed_grad(vg.grad);
        if (!is_stochastic && layout.projected_grad_inf(z, F) <= tol) break;
        ++iters_used;

        std::vector<double> z_mid(D);
        for (size_t i = 0; i < D; ++i) z_mid[i] = z[i] - lr * F[i];
        layout.project(z_mid);

        ValGrad vg_mid = eval_val_grad(runner, layout, z_mid, mb);
        auto F_mid = signed_grad(vg_mid.grad);
        for (size_t i = 0; i < D; ++i) z[i] -= lr * F_mid[i];
        layout.project(z);
      }
    }

    // Exact Saddle-Newton polish on deterministic unconstrained low-dimensional games (D <= 128)
    if (!is_stochastic && !layout.any_bounds && D <= 128 &&
        (target.strategy.stages.empty() || target.strategy.stages[0].method == "auto" ||
         method == "eg" || method == "newton")) {
      const double base_h = runner.fd_step_for_hessian();
      for (int it = 0; it < 12; ++it) {
        ValGrad vg = eval_full_dataset_val_grad(runner, layout, z);
        auto F = signed_grad(vg.grad);
        double f_norm = norm2_vec(F);
        if (max_abs_vec(F) <= 1e-3 * tol) break;  // a step past the tolerance costs little here
        ++iters_used;

        // Column-major Jacobian J_F [D x D]
        std::vector<double> J_cm(D * D, 0.0);
        std::vector<double> zp = z;
        for (size_t j = 0; j < D; ++j) {
          double h = base_h * std::max(1.0, std::abs(z[j]));
          double orig = zp[j];
          zp[j] = orig + h;
          auto Fp = signed_grad(eval_full_dataset_val_grad(runner, layout, zp).grad);
          zp[j] = orig - h;
          auto Fm = signed_grad(eval_full_dataset_val_grad(runner, layout, zp).grad);
          zp[j] = orig;
          double inv_2h = 1.0 / (2.0 * h);
          for (size_t i = 0; i < D; ++i) {
            J_cm[j * D + i] = (Fp[i] - Fm[i]) * inv_2h;
          }
        }

        std::vector<double> rhs(D);
        for (size_t i = 0; i < D; ++i) rhs[i] = -F[i];
        __LAPACK_int dl = static_cast<__LAPACK_int>(D), nrhs = 1, info = 0;
        std::vector<__LAPACK_int> ipiv(D, 0);
        dgesv_(&dl, &nrhs, J_cm.data(), &dl, ipiv.data(), rhs.data(), &dl, &info);
        if (info != 0) break;

        double step = 1.0;
        bool accepted = false;
        std::vector<double> z_cand(D);
        for (int ls = 0; ls < 16; ++ls) {
          for (size_t i = 0; i < D; ++i) z_cand[i] = z[i] + step * rhs[i];
          auto Fc = signed_grad(eval_full_dataset_val_grad(runner, layout, z_cand).grad);
          double cn = norm2_vec(Fc);
          if (std::isfinite(cn) && cn < f_norm * (1.0 - 1e-4 * step) + 1e-15) {
            accepted = true;
            break;
          }
          step *= 0.5;
        }
        if (!accepted) break;
        z = std::move(z_cand);
      }
    }
  };

  ValGrad vg_final;
  double pg_inf = 0.0;
  GameCheck verdict;
  GameChecker checker(runner, layout, outer_dim, target.strategy.measure_rows,
                      target.maximize);
  // A maximizing player found beside a higher point plays again from there.
  for (int round = 0; round < 4; ++round) {
    play();
    vg_final = eval_full_dataset_val_grad(runner, layout, z, nullptr, false, false,
                                          target.strategy.measure_rows);
    const auto F_final = signed_grad(vg_final.grad);
    pg_inf = layout.projected_grad_inf(z, F_final);
    verdict = GameCheck{};
    if (!std::isfinite(vg_final.raw_obj) || !std::isfinite(pg_inf)) {
      verdict.status = "not finite";
      break;
    }
    if (!runner.sel_gradient_test(layout.projected_grad_2norm(z, F_final), vg_final.raw_obj)) {
      verdict.status = "not converged";
      break;
    }
    verdict = checker.check(z, vg_final);
    if (verdict.ok || verdict.y_better.empty() || round == 3) break;
    z = verdict.y_better;
  }

  TargetResult res;
  res.name = target.name;
  res.kind = TaskKind::Saddle;
  res.sel_kind = target.sel_kind;
  res.active_backend = runner.active_label();
  res.solver_chain = method + "(" + std::to_string(steps) + ")";
  res.objective = vg_final.raw_obj;
  res.grad_inf_norm = pg_inf;
  res.iterations = iters_used;
  res.eval_calls = runner.calls;
  res.winning_seed = seed;
  res.status = verdict.ok ? "stationary" : verdict.status;
  res.note = verdict.note;

  auto unflat = layout.unflatten(z);
  for (size_t p = 0; p < g.params.size(); ++p) {
    res.params.push_back(ParamResult{g.params[p].name, g.params[p].shape, unflat[p]});
  }
  if (target.sel_kind == "min" || target.sel_kind == "max") {
    res.value_shape = {};
    res.value = {res.objective};
  } else if (target.num_outer_params == 1) {
    res.value_shape = res.params[0].shape;
    res.value = res.params[0].values;
  }
  return res;
}

std::vector<SolverStageSpec> resolve_stages(const CompiledTarget& target, size_t total_dim) {
  std::vector<SolverStageSpec> out;
  for (const auto& st : target.strategy.stages) {
    if (st.method == "auto") {
      if (target.strategy.batch_size > 0) {
        out.push_back(SolverStageSpec{"adam", 1e-2, 1000});
      } else {
        bool any_bounds = false;
        for (const auto& p : target.val_grad_graph.params) {
          if (p.has_bounds()) any_bounds = true;
        }
        if (target.non_smooth || any_bounds || total_dim > 96 || target.num_ineq > 0) {
          out.push_back(SolverStageSpec{"lbfgs", 1.0, 1500});
        } else {
          out.push_back(SolverStageSpec{"lbfgs", 1.0, 100});
          out.push_back(SolverStageSpec{"newton", 1.0, 25});
        }
      }
    } else {
      SolverStageSpec copy = st;
      if (copy.steps <= 0) {
        if (copy.method == "lbfgs") copy.steps = 2500;
        else if (copy.method == "newton" || copy.method == "lsq") copy.steps = 30;
        else if (copy.method == "nelder") copy.steps = static_cast<int>(500 * std::max<size_t>(1, total_dim));
        else if (copy.method == "rule") copy.steps = target.strategy.rule_steps > 0 ? target.strategy.rule_steps : 1000;
        else copy.steps = 1000;
      }
      out.push_back(copy);
    }
  }
  return out;
}

std::string format_stage_chain(const std::vector<SolverStageSpec>& stages) {
  std::ostringstream os;
  for (size_t i = 0; i < stages.size(); ++i) {
    if (i > 0) os << " >> ";
    const auto& s = stages[i];
    if (s.method == "adam" || s.method == "sgd") {
      os << s.method << "(lr=" << s.lr << ", steps=" << s.steps << ")";
    } else if (s.method == "diloco") {
      os << s.inner_method << "(lr=" << s.lr << ", steps=" << s.steps << ") >> diloco(eta="
         << s.diloco_eta << ", mu=" << s.diloco_mu << ", H=" << s.diloco_H << ")";
    } else if (s.method == "grid") {
      os << "grid";
    } else {
      os << s.method << "(" << s.steps << ")";
    }
  }
  return os.str();
}

}  // namespace

// ------------------------------------------------------------------ The last check
// Look for a feasible point next to x with a clearly lower objective. After
// sel's solvers/probe.py, with its constants. The gradient test proves a point
// stationary only when the tolerance suits the objective's scale and the
// curvature is not zero; when either fails there is a lower point next to the
// answer, and this finds it. It is a falsifier: finding one refutes
// `stationary`, finding none proves nothing more.
//
// Not attempted (returns false) where there are equality constraints: a random
// step leaves them, and sel's tangent-space step is not ported.
//
// The same evaluations give the gradient test a scale. `pg_inf` is the
// projected gradient the first-order test passed with an absolute tolerance;
// here it must also be small beside the objective's own variation: the change
// it predicts across the widest probe radius may be at most kGradRel of the
// change actually seen there. An objective scaled by 1e-10 passes any absolute
// tolerance at its start point, and fails this.
enum class Probe { nothing, lower_point, gradient_not_small };

Probe probe_around(GraphRunner& runner, const CompiledTarget& target,
                   const FlatParamLayout& layout, const std::vector<double>& x,
                   const ValGrad& at_x, double pg_inf) {
  const size_t n = x.size();
  if (n == 0 || target.num_eq > 0) return Probe::nothing;
  const double sign = target.maximize ? -1.0 : 1.0;
  const double fx = sign * at_x.raw_obj;
  if (!std::isfinite(fx)) return Probe::nothing;
  const bool has_ineq = target.num_ineq > 0;
  const double in_slack = max_constraint_viol(at_x);

  ALContext al;                       // multipliers at zero: only the residuals are read
  al.active = has_ineq;
  al.scale = 1.0;
  al.rho = 10.0;
  al.mu.assign(static_cast<size_t>(target.num_ineq), 0.0);

  double base = 1.0;                  // 1 in the units the program is written in
  for (double v : x) base = std::max(base, std::abs(v));
  const double ftol = 1e-9 * (1.0 + base);

  // the objective at z in minimisation form, or NaN where z is not feasible
  auto value = [&](const std::vector<double>& z) {
    std::vector<double> inside = z;
    layout.project(inside);
    for (size_t i = 0; i < n; ++i) {
      if (inside[i] != z[i]) return std::numeric_limits<double>::quiet_NaN();   // outside the box
    }
    ValGrad v = eval_val_grad(runner, layout, z, {}, has_ineq ? &al : nullptr, false, has_ineq);
    if (has_ineq && max_constraint_viol(v) > in_slack + ftol) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return sign * v.raw_obj;
  };

  // directions: the axes (they reach the faces of a box) and random ones
  std::mt19937_64 rng(0);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<std::vector<double>> dirs;
  const size_t kMaxAxes = 64, kRandom = 16;
  std::vector<size_t> axes(n);
  std::iota(axes.begin(), axes.end(), size_t{0});
  if (n > kMaxAxes) {
    std::shuffle(axes.begin(), axes.end(), rng);
    axes.resize(kMaxAxes);
  }
  for (size_t a : axes) {
    std::vector<double> d(n, 0.0);
    d[a] = 1.0;
    dirs.push_back(std::move(d));
  }
  for (size_t k = 0; k < kRandom && n > 1; ++k) {
    std::vector<double> d(n);
    double nn = 0.0;
    for (double& v : d) {
      v = normal(rng);
      nn += v * v;
    }
    nn = std::sqrt(nn);
    for (double& v : d) v /= nn;
    dirs.push_back(std::move(d));
  }

  std::vector<double> vals;
  std::vector<std::vector<double>> pts;
  double widest_lo = fx, widest_hi = fx;   // the objective's range at the widest radius
  for (double r : {1e-2, 1e-3, 1e-4, 1e-5}) {
    for (const auto& d : dirs) {
      for (double way : {1.0, -1.0}) {
        std::vector<double> z(n);
        for (size_t i = 0; i < n; ++i) z[i] = x[i] + way * r * base * d[i];
        double fz = value(z);
        if (std::isfinite(fz)) {
          if (r == 1e-2) {
            widest_lo = std::min(widest_lo, fz);
            widest_hi = std::max(widest_hi, fz);
          }
          vals.push_back(fz);
          pts.push_back(std::move(z));
        }
      }
    }
  }
  if (vals.empty()) return Probe::nothing;
  double lo = fx, hi = vals[0];
  for (double v : vals) {
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
  const double spread = hi - lo;
  const double kDropRel = 1e-5;       // under this share of the local variation: solver precision
  // rounding in the arithmetic the objective was evaluated in: on a float32
  // backend a probe one float32 step lower is rounding, not a lower point
  const double kRounding =
      450.0 * (is_f32_backend(runner.resolved)
                   ? static_cast<double>(std::numeric_limits<float>::epsilon())
                   : std::numeric_limits<double>::epsilon());

  std::vector<size_t> order(vals.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return vals[a] < vals[b]; });
  for (size_t k = 0; k < order.size() && k < 20; ++k) {
    const size_t j = order[k];
    const double drop = fx - vals[j];
    if (!(drop > kDropRel * spread && drop > kRounding * std::abs(fx))) break;
    // it counts only if the objective keeps going down on the way there: a
    // probe that jumped a hill into the next basin refutes nothing
    const double slack = 1e-3 * drop;
    double prev = fx;
    bool downhill = true;
    for (double t : {0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0}) {
      std::vector<double> z(n);
      for (size_t i = 0; i < n; ++i) z[i] = x[i] + t * (pts[j][i] - x[i]);
      double fz = (t == 1.0) ? vals[j] : value(z);
      if (!(fz <= prev + slack)) {
        downhill = false;
        break;
      }
      prev = fz;
    }
    if (downhill) return Probe::lower_point;
  }
  const double kGradRel = 1e-3;
  const double seen = widest_hi - widest_lo;
  if (seen > 0.0 && pg_inf * 1e-2 * base > kGradRel * seen) return Probe::gradient_not_small;
  return Probe::nothing;
}

// sel's certificate for a point that sits within its objective's own float64
// noise of a minimum (sel/solvers/methods.py, resolution_certified, ported
// line for line). Such a point can hold a gradient a little above the bar for
// ever: no step can lower the objective by more than its noise. It is not a
// looser bar. It demands (a) the gradient within sel's loose tolerance, (b)
// that no step along -g lowers the objective by what the gradient predicts,
// above the measured noise, and (c) that neither a short L-BFGS restart nor
// the Newton direction finds a decrease above that noise.
bool resolution_certified(GraphRunner& runner, const FlatParamLayout& layout,
                          const std::vector<double>& xs, const std::vector<double>& gs,
                          double fx, double gn, double lbfgs_tol) {
  if (!(std::isfinite(gn) && std::isfinite(fx) && gn > 0.0)) return false;
  // sel's loose tolerance: 1e-4 (1 + |f|), floored at 1e-9 and capped at 1e-3
  if (!(gn <= std::max(1e-9, std::min(1e-4 * (1.0 + std::abs(fx)), 1e-3)))) return false;
  const size_t n = xs.size();
  auto norm = [](const std::vector<double>& v) {
    double ss = 0.0;
    for (double e : v) ss += e * e;
    return std::sqrt(ss);
  };
  auto dot = [](const std::vector<double>& u, const std::vector<double>& v) {
    double ss = 0.0;
    for (size_t i = 0; i < u.size(); ++i) ss += u[i] * v[i];
    return ss;
  };
  auto along = [&](double t, const std::vector<double>& d) {
    std::vector<double> z(n);
    for (size_t i = 0; i < n; ++i) z[i] = xs[i] + t * d[i];
    return z;
  };
  auto probe = [&](const std::vector<double>& z) { return eval_val_grad(runner, layout, z); };
  auto val = [&](const std::vector<double>& z) {
    const double v = probe(z).loss;
    return std::isfinite(v) ? v : fx;
  };
  const double xn = norm(xs);

  // the objective's own noise, measured where the true change is nil, with
  // the smooth part (predicted from the gradients) taken out
  std::vector<double> gdir(n), alt(n);
  for (size_t i = 0; i < n; ++i) {
    gdir[i] = gs[i] / gn;
    alt[i] = (i % 2 == 0 ? 1.0 : -1.0) / std::sqrt(static_cast<double>(n));
  }
  double noise = 64.0 * std::numeric_limits<double>::epsilon() * (1.0 + std::abs(fx));
  for (const auto* d : {&gdir, &alt}) {
    for (double sc : {1.0, 2.0, 4.0}) {
      const double delta = sc * 1e-9 * (1.0 + xn);
      const ValGrad vp = probe(along(delta, *d)), vm = probe(along(-delta, *d));
      const double mp = (std::isfinite(vp.loss) ? vp.loss : fx) - fx;
      const double mm = (std::isfinite(vm.loss) ? vm.loss : fx) - fx;
      double gpd = 0.0, gmd = 0.0, g0d = 0.0;
      for (size_t i = 0; i < n; ++i) {
        gpd += vp.grad[i] * (*d)[i];
        gmd += vm.grad[i] * (*d)[i];
        g0d += gs[i] * (*d)[i];
      }
      const double even = 0.5 * (mp + mm) - delta * (gpd - gmd) / 4.0;
      const double odd = 0.5 * (mp - mm) - delta * (gmd + 4.0 * g0d + gpd) / 6.0;
      noise = std::max({noise, std::abs(even), std::abs(odd)});
    }
  }

  for (double c : {1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8}) {
    const double t = c * (1.0 + xn) / gn;
    const double predicted = t * gn * gn;
    if (predicted < 4.0 * noise) continue;                     // a noise dip is not a descent
    if (val(along(-t, gs)) < fx - std::max(2.0 * noise, 0.5 * predicted)) return false;
  }

  const double resolvable = std::max(4.0 * noise, 1e-10 * (1.0 + std::abs(fx)));
  {
    std::vector<double> z = xs;                                // a short restart
    ValGrad vg;
    run_lbfgs_stage(runner, layout, z, vg, 25, lbfgs_tol);
    if (std::isfinite(vg.loss) && vg.loss < fx - resolvable) return false;
  }

  // the Newton direction follows a curved valley's floor where -g sees only
  // its walls: a finite-difference Hessian up to 64 unknowns, conjugate
  // gradients on Hessian-vector products above
  const double h = 1e-6 * (1.0 + xn);
  const std::vector<double> g0 = probe(xs).grad;
  std::vector<double> p(n, 0.0);
  if (n <= 64) {
    std::vector<double> H(n * n, 0.0);
    for (size_t i = 0; i < n; ++i) {
      std::vector<double> zi = xs;
      zi[i] += h;
      const std::vector<double> gi = probe(zi).grad;
      for (size_t r = 0; r < n; ++r) H[r * n + i] = (gi[r] - g0[r]) / h;
    }
    for (size_t r = 0; r < n; ++r) {
      for (size_t c2 = r + 1; c2 < n; ++c2) {
        const double m = 0.5 * (H[r * n + c2] + H[c2 * n + r]);
        H[r * n + c2] = H[c2 * n + r] = m;
      }
    }
    // least squares, as numpy's lstsq with its default cut: the pseudo-inverse
    std::vector<double> w, V;
    sym_eigh(n, H, w, V);
    double wmax = 0.0;
    for (double e : w) wmax = std::max(wmax, std::abs(e));
    const double cut = std::numeric_limits<double>::epsilon() * static_cast<double>(n) * wmax;
    for (size_t k = 0; k < n; ++k) {
      if (!(std::abs(w[k]) > cut)) continue;
      double proj = 0.0;
      for (size_t i = 0; i < n; ++i) proj += V[k * n + i] * (-g0[i]);
      for (size_t i = 0; i < n; ++i) p[i] += V[k * n + i] * proj / w[k];
    }
  } else {
    auto hv = [&](const std::vector<double>& v) {
      const double vn = norm(v);
      std::vector<double> out(n, 0.0);
      if (!(vn > 0.0)) return out;
      const std::vector<double> gz = probe(along(h / vn, v)).grad;
      for (size_t i = 0; i < n; ++i) out[i] = (gz[i] - g0[i]) * (vn / h);
      return out;
    };
    std::vector<double> r(n), dcg(n);
    for (size_t i = 0; i < n; ++i) r[i] = dcg[i] = -g0[i];
    double rr = dot(r, r);
    for (size_t it = 0; it < std::min<size_t>(40, n); ++it) {
      if (!std::isfinite(rr) || rr <= 1e-20 * (gn * gn)) break;
      const std::vector<double> Hd = hv(dcg);
      const double dHd = dot(dcg, Hd);
      if (!std::isfinite(dHd) || std::abs(dHd) <= 1e-300) break;
      const double a = rr / dHd;
      for (size_t i = 0; i < n; ++i) {
        p[i] += a * dcg[i];
        r[i] -= a * Hd[i];
      }
      const double rr2 = dot(r, r);
      for (size_t i = 0; i < n; ++i) dcg[i] = r[i] + (rr2 / rr) * dcg[i];
      rr = rr2;
    }
  }
  bool finite = true;
  for (double e : p) finite = finite && std::isfinite(e);
  if (finite && norm(p) > 0.0) {
    for (double sign : {1.0, -1.0}) {                          // an indefinite H can flip the step
      for (double t : {1.0, 0.5, 0.1, 1e-2, 1e-3}) {
        if (val(along(sign * t, p)) < fx - resolvable) return false;
      }
    }
  }
  return true;
}

namespace {
TargetResult run_target_unwatched(const CompiledTarget& target, const RunOptions& opts);

// A subscript that depends on the unknowns is asked about at the answer, as in
// sel: on the way there a solver may leave the axis. This runs in float64 on
// the CPU whatever the backend. A kernel in another precision can round the
// other way at the edge of a floor and read the entry beside, or be held at the
// end of the axis; at such an edge the two can disagree in both directions.
void require_subscripts_in_axis(const CompiledTarget& target, const TargetResult& res) {
  if (target.subscript_graph.nodes.empty()) return;
  ExecutionInputs in;
  for (const auto& p : res.params) in.params.push_back(p.values);
  if (in.params.size() != target.subscript_graph.params.size()) {
    throw RefuseError("'" + target.name + "': " + any_subscript(target.subscript_graph) +
                      " could not be checked against its axis at the answer");
  }
  check_subscripts(target.subscript_graph, in);
}

// ... and an answer that claims something is held to the selections inside it
TargetResult run_target_checked(const CompiledTarget& target, const RunOptions& opts) {
  TargetResult res = run_target_unwatched(target, opts);
  require_subscripts_in_axis(target, res);
  static const std::set<std::string> claims = {"evaluated", "stationary", "eigen", "root"};
  if (claims.count(res.status)) require_inner_selections_solved(target, res, opts);
  return res;
}
}  // namespace

TargetResult run_target(const CompiledTarget& target, const RunOptions& opts) {
  if (!g_progress) return run_target_checked(target, opts);
  // a selection inside this one reports under its own name, then this
  // target's name comes back
  const std::string outer = g_progress_target;
  g_progress_target = target.name;
  TargetResult res;
  try {
    res = run_target_checked(target, opts);
  } catch (...) {
    g_progress_target = outer;
    throw;
  }
  g_progress_target = outer;
  Progress p;
  p.target = res.name;
  p.evals = res.eval_calls;
  p.objective = res.objective;
  p.result = &res;
  g_progress(p);
  return res;
}

void set_progress_observer(std::function<void(const Progress&)> observer) {
  g_progress = std::move(observer);
}

namespace {
#ifndef FORCE_GPU_COMPUTATION
// Is a step not a number in float64 as well? Asked only of a graph small enough
// to keep every step.
bool has_undefined_step(const IRGraph& g, const ExecutionInputs& in) {
  if (should_auto_use_metal(g, false)) return false;
  IRGraph steps = g;
  steps.outputs.clear();
  for (size_t k = 0; k < g.nodes.size(); ++k) steps.outputs.push_back(static_cast<int>(k));
  for (const auto& step : execute_ir_cpu(steps, in)) {
    for (double v : step) {
      if (std::isnan(v)) return true;
    }
  }
  return false;
}

// A value that overflowed on the way can still end finite: relu, min and tanh
// turn the infinity or the nan into a plain wrong number, and on float32
// max(nan, 1) is 1 whatever made the nan. Where the graph is
// small enough that `auto` would have used the CPU, the float64 reference is
// asked for every step, and the target is refused when a step left float32's
// range and the value came out different, or a number came out of an undefined one.
void refuse_hidden_overflow(const CompiledTarget& target, EvalBackend backend,
                            const ExecutionInputs& in, const TargetResult& res) {
  const IRGraph& g = target.forward_graph;
  if (!has_float32_range(backend) || should_auto_use_metal(g, false)) return;
  IRGraph steps = g;
  for (size_t k = 0; k < g.nodes.size(); ++k) steps.outputs.push_back(static_cast<int>(k));
  const auto all = execute_ir_cpu(steps, in);
  const std::vector<double>& ref = all.at(0);
  const double tol = is_df64_backend(backend) ? 1e-9 : 2e-4;
  size_t worst = ref.size();
  for (size_t i = 0; i < ref.size() && worst == ref.size(); ++i) {
    const double got = res.value.at(i);
    if (got == ref[i] || (std::isnan(got) && std::isnan(ref[i]))) continue;
    if (!(std::abs(got - ref[i]) <= tol * std::max(1.0, std::abs(ref[i])))) worst = i;
  }
  if (worst == ref.size()) return;
  if (std::isfinite(res.value[worst]) && !std::isfinite(ref[worst])) {
    std::ostringstream why;
    why << "'" << target.name << "' is " << ref[worst] << " in float64, and " << backend_name(backend)
        << " gave " << res.value[worst] << ": an operation there (min and max do) drops a value "
        << "that is not a number; use --backend cpu to see where it is undefined";
    throw RefuseError(why.str());
  }
  double largest = 0.0;
  for (size_t k = g.outputs.size(); k < all.size(); ++k) {
    for (double v : all[k]) {
      if (std::isfinite(v)) largest = std::max(largest, std::abs(v));
    }
  }
  if (largest <= static_cast<double>(std::numeric_limits<float>::max())) return;
  std::ostringstream why;
  why << "'" << target.name << "' overflowed on the way: a step reaches " << largest
      << ", and a value is " << res.value[worst] << " on " << backend_name(backend) << " and "
      << ref[worst] << " in float64; " << range_advice(backend);
  throw RefuseError(why.str());
}
#endif

TargetResult run_target_unwatched(const CompiledTarget& target, const RunOptions& opts) {
  if (target.kind == TaskKind::Evaluate) {
    GraphRunner runner(target.forward_graph, opts);
    ExecutionInputs in;
    auto outs = runner.eval(in);

    TargetResult res;
    res.name = target.name;
    res.kind = TaskKind::Evaluate;
    res.active_backend = runner.active_label();
    res.status = "evaluated";
    res.eval_calls = runner.calls;
    res.value_shape = target.forward_graph.node(target.primary_output).shape;
    res.value = std::move(outs[0]);
    // A value that is not finite may be the program's own (the square root of a
    // negative number) or this backend's overflow. The float64 reference tells.
    const auto not_finite = [](double v) { return !std::isfinite(v); };
    if (has_float32_range(runner.resolved) &&
        std::any_of(res.value.begin(), res.value.end(), not_finite)) {
#ifdef FORCE_GPU_COMPUTATION
      // no CPU to ask in this build
      res.status = "not finite";
      res.note = "undefined, or out of range: " + range_advice(runner.resolved);
#else
      const std::vector<double> ref = execute_ir_cpu(target.forward_graph, in).at(0);
      for (size_t i = 0; i < res.value.size(); ++i) {
        const double got = res.value[i], want = ref.at(i);
        if (std::isfinite(got) || got == want || (std::isnan(got) && std::isnan(want))) continue;
        std::ostringstream why;
        if (std::isnan(got) && has_undefined_step(target.forward_graph, in)) {
          // max(1, nan) is nan on this backend and 1 on the CPU
          why << "'" << target.name << "' uses a value that is not a number: it is " << got << " on "
              << backend_name(runner.resolved) << " and " << want << " in float64, where an "
              << "operation (min and max do) dropped that value; find the step that is undefined, "
              << "such as 0/0 or the square root of a negative number";
          throw RefuseError(why.str());
        }
        why << "'" << target.name << "' overflowed: a value is " << got << " on "
            << backend_name(runner.resolved) << " and " << want << " in float64; "
            << range_advice(runner.resolved);
        throw RefuseError(why.str());
      }
#endif
    }
#ifndef FORCE_GPU_COMPUTATION
    refuse_hidden_overflow(target, runner.resolved, in, res);
#endif
    return res;
  }

  if (target.kind == TaskKind::Eigen) {
    try {
      return solve_eigen_target(target, opts);
    } catch (const RefuseError&) {
      if (!target.strategy.stages.empty() && target.strategy.stages[0].method == "eigen") {
        throw;
      }
      // If eigen was auto-selected (e.g. a . b = 1), fall back to general constrained selection
      CompiledTarget fallback = target;
      fallback.kind = TaskKind::Selection;
      fallback.strategy.stages = {SolverStageSpec{"auto", 1e-2, 0}};
      return run_target(fallback, opts);
    }
  }

  if (target.kind == TaskKind::Saddle) {
    return solve_saddle_target(target, opts);
  }

  if (!target.strategy.stages.empty() && target.strategy.stages[0].method == "root") {
    if (target.strategy.stages.size() > 1) {
      throw RefuseError("'" + target.name + "': via root does not chain with other solvers");
    }
    return solve_root_target(target, opts);
  }

  // TaskKind::Selection (unconstrained, box-bounded, or Augmented-Lagrangian constrained)
  FlatParamLayout layout(target.val_grad_graph.params);
  auto stages = resolve_stages(target, layout.total_dim);
  bool serial_probes = false;
  if (layout.total_dim <= 512) {
    if (target.num_eq > 0 && target.num_ineq == 0) serial_probes = true;
    for (const auto& st : stages) {
      if (st.method == "newton" || st.method == "lsq" || st.method == "nelder") {
        serial_probes = true;
      }
    }
  }
  int seed_lo = target.strategy.has_seeds ? target.strategy.seed_lo : 0;
  int seed_hi = target.strategy.has_seeds ? target.strategy.seed_hi : 0;

  // For single-seed runs, materialize (x, m, v) and drop duplicate ParamSpec init buffers
  // (~21 GiB at 943M) BEFORE GraphRunner allocates Metal/CUDA device buffers!
  std::vector<double> pre_x;
  FirstOrderState pre_opt_state;
  bool has_pre_init = false;
  if (seed_lo == seed_hi && layout.total_dim >= 65536) {
    bool random_seed = target.strategy.has_seeds;
    auto& mut_params = const_cast<CompiledTarget&>(target).val_grad_graph.params;
    if (!random_seed) {
      pre_x.assign(layout.total_dim, 0.0);
      for (size_t p = 0; p < mut_params.size(); ++p) {
        auto& ps = mut_params[p];
        if (ps.init_values.size() == layout.sizes[p]) {
          std::copy(ps.init_values.begin(), ps.init_values.end(),
                    pre_x.begin() + static_cast<ptrdiff_t>(layout.offsets[p]));
        }
        ps.init_values.clear();
        ps.init_values.shrink_to_fit();
      }
    } else {
      pre_x = layout.init_for_seed(target.val_grad_graph.params, random_seed, seed_lo);
      for (auto& ps : mut_params) {
        ps.init_values.clear();
        ps.init_values.shrink_to_fit();
      }
    }
#ifdef __APPLE__
    malloc_zone_pressure_relief(nullptr, 0);
#endif
    pre_opt_state.step_offset = std::max(0, target.strategy.opt_step_offset);
    pre_opt_state.m.assign(layout.total_dim, 0.0);
    for (size_t p = 0; p < mut_params.size(); ++p) {
      auto& ps = mut_params[p];
      if ((!random_seed || ps.has_explicit_start) && ps.init_opt_m.size() == layout.sizes[p]) {
        std::copy(ps.init_opt_m.begin(), ps.init_opt_m.end(),
                  pre_opt_state.m.begin() + static_cast<ptrdiff_t>(layout.offsets[p]));
      }
      ps.init_opt_m.clear();
      ps.init_opt_m.shrink_to_fit();
    }
#ifdef __APPLE__
    malloc_zone_pressure_relief(nullptr, 0);
#endif
    pre_opt_state.v.assign(layout.total_dim, 0.0);
    for (size_t p = 0; p < mut_params.size(); ++p) {
      auto& ps = mut_params[p];
      if ((!random_seed || ps.has_explicit_start) && ps.init_opt_v.size() == layout.sizes[p]) {
        std::copy(ps.init_opt_v.begin(), ps.init_opt_v.end(),
                  pre_opt_state.v.begin() + static_cast<ptrdiff_t>(layout.offsets[p]));
      }
      ps.init_opt_v.clear();
      ps.init_opt_v.shrink_to_fit();
    }
#ifdef __APPLE__
    malloc_zone_pressure_relief(nullptr, 0);
#endif
    has_pre_init = true;
  }

  GraphRunner runner(target.val_grad_graph, opts, serial_probes);
  double tol = runner.grad_tol();
  const bool is_constrained = (target.num_eq > 0 || target.num_ineq > 0);

  double best_merit = std::numeric_limits<double>::infinity();
  std::vector<double> best_x;
  ValGrad best_vg;
  FirstOrderState best_opt_state;
  int best_seed = seed_lo;
  bool best_not_minimum = false;       // negative curvature on the constraints at the answer
  int total_iters = 0;

  for (int seed = seed_lo; seed <= seed_hi; ++seed) {
    bool random_seed = target.strategy.has_seeds;
    std::vector<double> x;
    FirstOrderState seed_opt_state;
    if (has_pre_init) {
      x = std::move(pre_x);
      seed_opt_state = std::move(pre_opt_state);
      has_pre_init = false;
    } else {
      x = layout.init_for_seed(target.val_grad_graph.params, random_seed, seed);
      seed_opt_state.step_offset = std::max(0, target.strategy.opt_step_offset);
      seed_opt_state.m.assign(layout.total_dim, 0.0);
      seed_opt_state.v.assign(layout.total_dim, 0.0);
      for (size_t p = 0; p < target.val_grad_graph.params.size(); ++p) {
        const auto& ps = target.val_grad_graph.params[p];
        if (random_seed && !ps.has_explicit_start) continue;
        if (ps.init_opt_m.size() == layout.sizes[p]) {
          std::copy(ps.init_opt_m.begin(), ps.init_opt_m.end(),
                    seed_opt_state.m.begin() + static_cast<ptrdiff_t>(layout.offsets[p]));
        }
        if (ps.init_opt_v.size() == layout.sizes[p]) {
          std::copy(ps.init_opt_v.begin(), ps.init_opt_v.end(),
                    seed_opt_state.v.begin() + static_cast<ptrdiff_t>(layout.offsets[p]));
        }
      }
    }
    if (!random_seed && target.strategy.batch_size == 0) {
      bool any_zero_default = false;
      for (size_t p = 0; p < target.val_grad_graph.params.size(); ++p) {
        if (!target.val_grad_graph.params[p].has_explicit_start) {
          bool all_z = true;
          for (size_t k = 0; k < layout.sizes[p]; ++k) {
            if (x[layout.offsets[p] + k] != 0.0) all_z = false;
          }
          if (all_z) any_zero_default = true;
        }
      }
      if (any_zero_default) {
        ALContext probe_al;
        probe_al.active = is_constrained;
        probe_al.scale = 1.0;
        probe_al.rho = 10.0;
        probe_al.lam.assign(static_cast<size_t>(target.num_eq), 0.0);
        probe_al.mu.assign(static_cast<size_t>(target.num_ineq), 0.0);
        ValGrad pvg = eval_val_grad(runner, layout, x, {}, is_constrained ? &probe_al : nullptr,
                                    target.num_eq > 0, target.num_ineq > 0);
        bool finite_init = std::isfinite(pvg.loss) && std::isfinite(pvg.raw_obj);
        if (finite_init) {
          for (double gi : pvg.grad) {
            if (!std::isfinite(gi)) {
              finite_init = false;
              break;
            }
          }
        }
        if (!finite_init) {
          for (size_t p = 0; p < target.val_grad_graph.params.size(); ++p) {
            if (target.val_grad_graph.params[p].has_explicit_start) continue;
            size_t off = layout.offsets[p];
            size_t sz = layout.sizes[p];
            double fill = 1.0 / static_cast<double>(std::max<size_t>(1, sz));
            for (size_t k = 0; k < sz; ++k) x[off + k] = fill;
          }
          layout.project(x);
        }
      }
    }
    // An objective that is not a number where the solve starts gives a
    // gradient method nothing to follow: say so, as sel does, and do not run.
    if (!random_seed && !is_constrained && target.strategy.batch_size == 0) {
      const ValGrad at_start = eval_val_grad(runner, layout, x);
      if (!std::isfinite(at_start.raw_obj)) {
        std::ostringstream why;
        why << "the objective of '" << target.name << "' is " << at_start.raw_obj
            << " at its starting point, so a gradient method cannot begin; it is probably "
               "undefined there (a log or a division at zero, or an overflow): shift the "
               "start or rewrite the objective";
        if (has_float32_range(runner.resolved)) why << "; " << range_advice(runner.resolved);
        throw RefuseError(why.str());
      }
    }
    ValGrad vg;

    bool seed_not_minimum = false;
    if (is_constrained) {
      total_iters += run_augmented_lagrangian(runner, target, opts, layout, stages, x, vg, tol,
                                              seed, &seed_not_minimum);
    } else {
      total_iters += dispatch_stage_list(runner, target, opts, layout, stages, x, vg, tol, seed,
                                         nullptr, false, false, &seed_opt_state);
    }

    double viol = max_constraint_viol(vg);
    double merit = vg.raw_obj * (target.maximize ? -1.0 : 1.0) + 1e6 * viol;
    if (!is_constrained) merit = vg.loss;
    if (!std::isfinite(merit)) merit = std::numeric_limits<double>::infinity();

    if (best_x.empty() || merit < best_merit ||
        (std::isfinite(merit) && !std::isfinite(best_merit))) {
      best_merit = merit;
      if (seed == seed_hi) {
        best_x = std::move(x);
        best_vg = std::move(vg);
      } else {
        best_x = x;
        best_vg = vg;
      }
      best_opt_state = std::move(seed_opt_state);
      best_seed = seed;
      best_not_minimum = seed_not_minimum;
    }
  }

  double pg_inf = layout.projected_grad_inf(best_x, best_vg.grad);
  double c_viol = max_constraint_viol(best_vg);

  TargetResult res;
  res.name = target.name;
  res.kind = TaskKind::Selection;
  res.sel_kind = target.sel_kind;
  res.active_backend = runner.active_label();
  res.solver_chain = is_constrained ? ("AL[" + format_stage_chain(stages) + "]")
                                    : format_stage_chain(stages);
  res.objective = best_vg.raw_obj;
  res.grad_inf_norm = pg_inf;
  res.constraint_violation = c_viol;
  res.iterations = total_iters;
  res.eval_calls = runner.calls;
  res.winning_seed = best_seed;
  if (best_opt_state.active) {
    res.opt_step = best_opt_state.step_offset;
  }
  // The gradient test is sel's, so that the two say the same of the same point.
  const double pg_2 = layout.projected_grad_2norm(best_x, best_vg.grad);
  const bool grad_skipped_large = (best_vg.grad.size() < layout.total_dim && layout.total_dim > 0);
  res.status = (!grad_skipped_large && runner.sel_gradient_test(pg_2, best_vg.raw_obj) && c_viol <= 1e-6)
                   ? "stationary" : "not converged";
  // sel's second way to pass, where sel offers it: a deterministic L-BFGS
  // solve with no bounds or constraints, in float64, stopped within its
  // objective's own noise of a minimum.
  if (res.status == "not converged" && !is_constrained && !layout.any_bounds &&
      target.strategy.batch_size == 0 && !target.strategy.has_seeds && !stages.empty() &&
      (stages.back().method == "lbfgs" || stages.back().method == "auto") &&
      !is_f32_backend(runner.resolved)) {
    try {
      if (resolution_certified(runner, layout, best_x, best_vg.grad, best_vg.loss, pg_2, tol)) {
        res.status = "stationary";
        res.resolution_certified = true;
      }
    } catch (const std::exception&) {
      // a point that cannot be probed earns no certificate
    }
  }
  // Checks no test above may pass over: an objective or gradient that is
  // not a number (the comparisons above are false for nan, and a zero
  // gradient beside a nan objective read as stationary), bounds that leave
  // an unknown no value at all (x >= 1 with x <= -1), and constraints that
  // still fail where the solver stopped (x = 0 with x = 1).
  if (!std::isfinite(best_vg.raw_obj) || !std::isfinite(pg_inf) || !std::isfinite(c_viol)) {
    res.status = "not finite";
    if (has_float32_range(runner.resolved)) {
      if (!res.note.empty()) res.note += "; ";
      res.note += "undefined, or out of range: " + range_advice(runner.resolved);
    }
  } else if (layout.empty_box) {
    res.status = "infeasible";
  } else if (c_viol > 1e-6) {
    res.status = (pg_inf <= 1.0 && c_viol <= 1e6) ? "infeasible" : "not converged";
  }
  // The gradient test passed. Before saying so, look for a lower point next to
  // the answer: one is there when the tolerance does not suit the objective's
  // scale, and at an inflection. Not for stochastic objectives, whose value
  // changes from one evaluation to the next.
  if (res.status == "stationary" && best_not_minimum) res.status = "refuted";
  if (res.status == "stationary" && opts.probe_lower_point && target.strategy.batch_size == 0) {
    Probe found = probe_around(runner, target, layout, best_x, best_vg, pg_inf);
    if (found == Probe::lower_point) res.status = "refuted";
    if (found == Probe::gradient_not_small) res.status = "not converged";
  }

  // Release Metal/CUDA/WebGPU device buffers (~22 GiB at 943M) BEFORE unpacking host parameter vectors!
  runner.metal_runner.reset();
  runner.cuda_runner.reset();
  runner.webgpu_runner.reset();

  res.params.resize(target.val_grad_graph.params.size());
  {
    for (size_t p = 0; p < target.val_grad_graph.params.size(); ++p) {
      const auto& ps = target.val_grad_graph.params[p];
      res.params[p].name = ps.name;
      res.params[p].shape = ps.shape;
      res.params[p].values.assign(
          best_x.begin() + static_cast<ptrdiff_t>(layout.offsets[p]),
          best_x.begin() + static_cast<ptrdiff_t>(layout.offsets[p] + layout.sizes[p]));
    }
    best_x.clear();
    best_x.shrink_to_fit();
#ifdef __APPLE__
    malloc_zone_pressure_relief(nullptr, 0);
#endif
  }
  if (best_opt_state.has_adam_moments) {
    {
      for (size_t p = 0; p < res.params.size(); ++p) {
        res.params[p].opt_m.assign(
            best_opt_state.m.begin() + static_cast<ptrdiff_t>(layout.offsets[p]),
            best_opt_state.m.begin() + static_cast<ptrdiff_t>(layout.offsets[p] + layout.sizes[p]));
      }
      best_opt_state.m.clear();
      best_opt_state.m.shrink_to_fit();
#ifdef __APPLE__
      malloc_zone_pressure_relief(nullptr, 0);
#endif
    }
    {
      for (size_t p = 0; p < res.params.size(); ++p) {
        res.params[p].opt_v.assign(
            best_opt_state.v.begin() + static_cast<ptrdiff_t>(layout.offsets[p]),
            best_opt_state.v.begin() + static_cast<ptrdiff_t>(layout.offsets[p] + layout.sizes[p]));
      }
      best_opt_state.v.clear();
      best_opt_state.v.shrink_to_fit();
#ifdef __APPLE__
      malloc_zone_pressure_relief(nullptr, 0);
#endif
    }
  }

  if (target.sel_kind == "min" || target.sel_kind == "max") {
    res.value_shape = {};
    res.value = {res.objective};
  } else if (res.params.size() == 1) {
    res.value_shape = res.params[0].shape;
    res.value = res.params[0].values;
  }
  return res;
}
}  // namespace

std::vector<TargetResult> run_program(const CompiledProgram& prog, const RunOptions& opts) {
  std::vector<TargetResult> out;
  out.reserve(prog.targets.size());
  for (const auto& t : prog.targets) {
    out.push_back(run_target(t, opts));
  }
  return out;
}

namespace {

void format_tensor_preview(std::ostringstream& os, const Shape& s, const std::vector<double>& vals) {
  if (s.empty() && vals.size() == 1) {
    os << std::setprecision(10) << vals[0];
    return;
  }
  os << format_shape(s) << " [";
  size_t limit = std::min<size_t>(vals.size(), 12);
  for (size_t i = 0; i < limit; ++i) {
    if (i > 0) os << ", ";
    os << std::setprecision(8) << vals[i];
  }
  if (vals.size() > limit) os << ", ... (" << vals.size() << " total)";
  os << "]";
}

}  // namespace

std::string format_target_result(const TargetResult& res) {
  std::ostringstream os;
  if (res.kind == TaskKind::Evaluate) {
    os << res.name << " = ";
    format_tensor_preview(os, res.value_shape, res.value);
    os << "\n  witness: {backend: " << res.active_backend << ", status: " << res.status << "}\n";
    return os.str();
  }

  os << res.name << " (" << res.sel_kind << "):\n";
  if (res.sel_kind == "min" || res.sel_kind == "max") {
    os << "  value = " << std::setprecision(12) << res.objective << "\n";
  }
  for (const auto& p : res.params) {
    os << "  " << p.name << " = ";
    format_tensor_preview(os, p.shape, p.values);
    os << "\n";
  }
  os << "  witness: {objective: " << std::setprecision(12) << res.objective
     << ", ||grad||_inf: " << std::scientific << std::setprecision(3) << res.grad_inf_norm;
  if (res.constraint_violation > 0.0) {
    os << ", c_viol: " << std::scientific << std::setprecision(2) << res.constraint_violation;
  }
  os << std::defaultfloat << ", solver: \"" << res.solver_chain << "\""
     << ", status: " << res.status << ", iters: " << res.iterations
     << ", evals: " << res.eval_calls << ", backend: \"" << res.active_backend << "\"";
  if (!res.note.empty()) os << ", note: \"" << res.note << "\"";
  os << "}\n";
  return os.str();
}

}  // namespace sel2metal
