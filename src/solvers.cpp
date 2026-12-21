#include "solvers.hpp"
#include "ast.hpp"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace sel2metal {

std::string backend_name(EvalBackend b) {
  switch (b) {
    case EvalBackend::Auto: return "auto";
    case EvalBackend::MetalDF64: return "metal-df64";
    case EvalBackend::MetalF32: return "metal-f32";
    case EvalBackend::CpuRef: return "cpu-accelerate-f64";
  }
  return "unknown";
}

namespace {

EvalBackend resolve_backend(const RunOptions& opts) {
  bool has_gpu = metal_gpu_available();
  if (opts.require_gpu && !has_gpu) {
    throw std::runtime_error(
        "Metal GPU required (SEL2METAL_REQUIRE_GPU=1 or explicit metal backend), "
        "but MTLCreateSystemDefaultDevice() returned nil");
  }
  if (opts.backend == EvalBackend::MetalDF64 || opts.backend == EvalBackend::MetalF32) {
    if (!has_gpu) {
      throw std::runtime_error("Requested " + backend_name(opts.backend) +
                               ", but Metal GPU is unavailable in this process sandbox");
    }
    return opts.backend;
  }
  if (opts.backend == EvalBackend::CpuRef) {
    return EvalBackend::CpuRef;
  }
  return has_gpu ? EvalBackend::MetalDF64 : EvalBackend::CpuRef;
}

class GraphRunner {
 public:
  const IRGraph& graph;
  EvalBackend resolved;
  std::unique_ptr<MetalCompiledGraph> metal_runner;
  int calls = 0;

  GraphRunner(const IRGraph& g, const RunOptions& opts)
      : graph(g), resolved(resolve_backend(opts)) {
    CodegenOptions cg = opts.codegen_opts;
    if (resolved == EvalBackend::MetalDF64) {
      cg.precision = Precision::DF64;
      CompiledMSL msl = compile_msl(g, cg);
      metal_runner = std::make_unique<MetalCompiledGraph>(g, msl);
    } else if (resolved == EvalBackend::MetalF32) {
      cg.precision = Precision::F32;
      CompiledMSL msl = compile_msl(g, cg);
      metal_runner = std::make_unique<MetalCompiledGraph>(g, msl);
    } else {
      // Even when running on CpuRef (e.g. inside Seatbelt sandbox), statically validate both
      // F32 and DF64 emitted MSL shaders so codegen bugs never hide!
      CodegenOptions f32_opts = cg;
      f32_opts.precision = Precision::F32;
      validate_msl_static(compile_msl(g, f32_opts));

      CodegenOptions df64_opts = cg;
      df64_opts.precision = Precision::DF64;
      validate_msl_static(compile_msl(g, df64_opts));
    }
  }

  std::string active_label() const {
    if (resolved == EvalBackend::MetalDF64) {
      return "metal-df64 (" + metal_device_name() + ")";
    }
    if (resolved == EvalBackend::MetalF32) {
      return "metal-f32 (" + metal_device_name() + ")";
    }
    return "cpu-accelerate-f64";
  }

  double fd_step_for_hessian() const {
    if (resolved == EvalBackend::MetalF32) return 1e-3;
    if (resolved == EvalBackend::MetalDF64) return 2e-5;
    return 1e-6;
  }

  double grad_tol() const {
    if (resolved == EvalBackend::MetalF32) return 5e-5;
    if (resolved == EvalBackend::MetalDF64) return 1e-11;
    return 1e-12;
  }

  double line_search_ulp_tol() const {
    if (resolved == EvalBackend::MetalF32) return 1e-5;
    if (resolved == EvalBackend::MetalDF64) return 1e-11;
    return 1e-13;
  }

  std::vector<std::vector<double>> eval(const ExecutionInputs& in) {
    ++calls;
    if (metal_runner) {
      return metal_runner->run(in);
    }
    return execute_ir_cpu(graph, in);
  }
};

struct FlatParamLayout {
  size_t total_dim = 0;
  std::vector<size_t> offsets;
  std::vector<size_t> sizes;
  std::vector<double> lo;
  std::vector<double> hi;
  bool any_bounds = false;

  explicit FlatParamLayout(const std::vector<ParamSpec>& params) {
    for (const auto& p : params) {
      size_t sz = static_cast<size_t>(shape_numel(p.shape));
      offsets.push_back(total_dim);
      sizes.push_back(sz);
      total_dim += sz;
      if (p.has_bounds()) any_bounds = true;
      for (size_t k = 0; k < sz; ++k) {
        lo.push_back(p.lower_bound);
        hi.push_back(p.upper_bound);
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

  double projected_grad_inf(const std::vector<double>& x, const std::vector<double>& g) const {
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
      if (!use_random_seed) {
        std::copy(ps.init_values.begin(), ps.init_values.end(),
                  x.begin() + static_cast<ptrdiff_t>(off));
      } else {
        uint64_t s64 = 0x9E3779B97F4A7C15ULL ^
                       (static_cast<uint64_t>(seed + 100) * 0xBF58476D1CE4E5B9ULL) ^
                       (static_cast<uint64_t>(p + 1) * 0x94D049BB133111EBULL);
        std::mt19937_64 rng(s64);
        if (ps.init_kind == "glorot") {
          double fan_in = ps.shape.size() >= 2
                              ? static_cast<double>(ps.shape[1])
                              : (ps.shape.size() == 1 ? static_cast<double>(ps.shape[0]) : 1.0);
          double fan_out = ps.shape.size() >= 1 ? static_cast<double>(ps.shape[0]) : 1.0;
          double limit = std::sqrt(6.0 / (fan_in + fan_out));
          std::uniform_real_distribution<double> dist(-limit, limit);
          for (size_t k = 0; k < sz; ++k) x[off + k] = dist(rng);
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

struct ValGrad {
  double loss = 0.0;
  double raw_obj = 0.0;
  std::vector<double> grad;
};

ValGrad eval_val_grad(GraphRunner& runner,
                      const FlatParamLayout& layout,
                      const std::vector<double>& x,
                      const std::unordered_map<std::string, std::vector<double>>& extra_inputs = {}) {
  ExecutionInputs in;
  in.params = layout.unflatten(x);
  in.inputs = extra_inputs;
  auto outs = runner.eval(in);

  ValGrad vg;
  vg.loss = outs[0][0];
  vg.raw_obj = outs[1][0];
  vg.grad.resize(layout.total_dim, 0.0);
  for (size_t p = 0; p < layout.sizes.size(); ++p) {
    const auto& gp = outs[2 + p];
    std::copy(gp.begin(), gp.end(), vg.grad.begin() + static_cast<ptrdiff_t>(layout.offsets[p]));
  }
  return vg;
}

// Evaluates exact full-dataset expectation when minibatch index inputs exist!
ValGrad eval_full_dataset_val_grad(GraphRunner& runner,
                                   const FlatParamLayout& layout,
                                   const std::vector<double>& x) {
  std::vector<const InputSpec*> mb_specs;
  for (const auto& inp : runner.graph.inputs) {
    if (inp.is_minibatch_index && inp.dataset_rows > 0) {
      mb_specs.push_back(&inp);
    }
  }
  if (mb_specs.empty()) {
    return eval_val_grad(runner, layout, x);
  }

  int64_t N = mb_specs[0]->dataset_rows;
  int64_t B = shape_numel(mb_specs[0]->shape);
  int64_t g = std::gcd(N, B);
  int64_t num_tiles = N / g;

  ValGrad acc;
  acc.grad.assign(layout.total_dim, 0.0);
  for (int64_t t = 0; t < num_tiles; ++t) {
    std::unordered_map<std::string, std::vector<double>> mb_in;
    for (const auto* spec : mb_specs) {
      int64_t bsz = shape_numel(spec->shape);
      std::vector<double> idx(static_cast<size_t>(bsz));
      for (int64_t b = 0; b < bsz; ++b) {
        idx[static_cast<size_t>(b)] = static_cast<double>((t * bsz + b) % spec->dataset_rows);
      }
      mb_in[spec->name] = std::move(idx);
    }
    ValGrad step_vg = eval_val_grad(runner, layout, x, mb_in);
    acc.loss += step_vg.loss;
    acc.raw_obj += step_vg.raw_obj;
    for (size_t i = 0; i < layout.total_dim; ++i) {
      acc.grad[i] += step_vg.grad[i];
    }
  }
  double inv = 1.0 / static_cast<double>(num_tiles);
  acc.loss *= inv;
  acc.raw_obj *= inv;
  for (double& v : acc.grad) v *= inv;
  return acc;
}

// ------------------------------------------------------------------ Solvers

int run_lbfgs_stage(GraphRunner& runner,
                    const FlatParamLayout& layout,
                    std::vector<double>& x,
                    ValGrad& vg,
                    int max_iters,
                    double tol) {
  const size_t D = layout.total_dim;
  const size_t m_hist = 10;
  struct Pair {
    std::vector<double> s;
    std::vector<double> y;
    double rho = 0.0;
  };
  std::deque<Pair> hist;

  vg = eval_full_dataset_val_grad(runner, layout, x);
  int iters_used = 0;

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

    // Two-loop L-BFGS recursion (masked on active bound set when bounded)
    std::vector<double> q = vg.grad;
    for (size_t i = 0; i < D; ++i) {
      if (active[i]) q[i] = 0.0;
    }

    std::vector<double> alpha_h(hist.size(), 0.0);
    for (int j = static_cast<int>(hist.size()) - 1; j >= 0; --j) {
      const auto& pr = hist[static_cast<size_t>(j)];
      double sq = 0.0;
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) sq += pr.s[i] * q[i];
      }
      alpha_h[static_cast<size_t>(j)] = pr.rho * sq;
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) q[i] -= alpha_h[static_cast<size_t>(j)] * pr.y[i];
      }
    }

    double gamma = 1.0;
    if (!hist.empty()) {
      const auto& last = hist.back();
      double sy = 0.0, yy = 0.0;
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) {
          sy += last.s[i] * last.y[i];
          yy += last.y[i] * last.y[i];
        }
      }
      if (sy > 1e-14 && yy > 1e-14) gamma = sy / yy;
    }

    std::vector<double> r(D, 0.0);
    for (size_t i = 0; i < D; ++i) {
      if (!active[i]) r[i] = gamma * q[i];
    }

    for (size_t j = 0; j < hist.size(); ++j) {
      const auto& pr = hist[j];
      double yr = 0.0;
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) yr += pr.y[i] * r[i];
      }
      double beta = pr.rho * yr;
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
      for (size_t i = 0; i < D; ++i) {
        dir[i] = active[i] ? 0.0 : -vg.grad[i];
      }
      g_dot_d = dot_vec(vg.grad, dir);
      if (!(g_dot_d < 0.0)) break;
    }

    // Backtracking projected Armijo line search
    double step = 1.0;
    const double c1 = 1e-4;
    bool accepted = false;
    std::vector<double> x_cand(D);
    ValGrad vg_cand;

    for (int ls = 0; ls < 45; ++ls) {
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

      vg_cand = eval_full_dataset_val_grad(runner, layout, x_cand);
      double ulp_tol = runner.line_search_ulp_tol() * (1.0 + std::abs(vg.loss));
      double cand_pg = layout.projected_grad_inf(x_cand, vg_cand.grad);
      if (std::isfinite(vg_cand.loss) &&
          (vg_cand.loss <= vg.loss + c1 * directional ||
           (vg_cand.loss <= vg.loss + ulp_tol && cand_pg < 0.9 * pg_inf))) {
        accepted = true;
        break;
      }
      step *= 0.5;
    }

    if (!accepted) {
      if (!hist.empty()) {
        // Reset quasi-Newton history and retry steepest descent on next iteration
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

    x = std::move(x_cand);
    vg = std::move(vg_cand);

    if (sy > 1e-12 * sn * yn) {
      if (hist.size() >= m_hist) hist.pop_front();
      hist.push_back(Pair{std::move(s_vec), std::move(y_vec), 1.0 / sy});
    }

    if (sn <= 1e-15 * (1.0 + norm2_vec(x))) break;
  }

  return iters_used;
}

int run_newton_stage(GraphRunner& runner,
                     const FlatParamLayout& layout,
                     std::vector<double>& x,
                     ValGrad& vg,
                     int max_iters,
                     double tol) {
  const size_t D = layout.total_dim;
  if (D > 256) {
    throw RefuseError("newton solver supports up to 256 parameters (got " + std::to_string(D) +
                      "); use lbfgs or adam instead");
  }

  vg = eval_full_dataset_val_grad(runner, layout, x);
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

    // Central finite-difference Hessian from exact analytical VJP gradients
    std::vector<double> H(D * D, 0.0);
    std::vector<double> xp = x;
    for (size_t j = 0; j < D; ++j) {
      if (active[j]) continue;
      double h = base_h * std::max(1.0, std::abs(x[j]));
      double orig = xp[j];
      xp[j] = orig + h;
      ValGrad vgp = eval_full_dataset_val_grad(runner, layout, xp);
      xp[j] = orig - h;
      ValGrad vgm = eval_full_dataset_val_grad(runner, layout, xp);
      xp[j] = orig;

      double inv_2h = 1.0 / (2.0 * h);
      for (size_t i = 0; i < D; ++i) {
        if (!active[i]) {
          H[i * D + j] = (vgp.grad[i] - vgm.grad[i]) * inv_2h;
        }
      }
    }

    // Symmetrize H and set identity on active bounds
    for (size_t i = 0; i < D; ++i) {
      for (size_t j = i + 1; j < D; ++j) {
        double sym = 0.5 * (H[i * D + j] + H[j * D + i]);
        H[i * D + j] = sym;
        H[j * D + i] = sym;
      }
      if (active[i]) H[i * D + i] = 1.0;
    }

    // Damped Cholesky solve (H + damp * I) d = -g_free via Accelerate LAPACK dpotrf_ + dpotrs_
    static const double damps[] = {0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e4};
    std::vector<double> dir(D, 0.0);
    bool solved = false;
    __LAPACK_int n_lapack = static_cast<__LAPACK_int>(D);
    __LAPACK_int nrhs = 1;

    for (double damp : damps) {
      // Column-major copy (symmetric, so row-major == col-major!)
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

    // Backtracking projected Armijo line search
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

      vg_cand = eval_full_dataset_val_grad(runner, layout, x_cand);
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

int run_first_order_stage(GraphRunner& runner,
                          const FlatParamLayout& layout,
                          std::vector<double>& x,
                          ValGrad& vg,
                          const std::string& method,
                          double lr,
                          int steps,
                          int seed) {
  const size_t D = layout.total_dim;
  std::vector<double> m(D, 0.0);
  std::vector<double> v(D, 0.0);
  const double beta1 = 0.9;
  const double beta2 = 0.999;
  const double eps = 1e-8;

  std::vector<const InputSpec*> mb_specs;
  for (const auto& inp : runner.graph.inputs) {
    if (inp.is_minibatch_index && inp.dataset_rows > 0) mb_specs.push_back(&inp);
  }

  std::mt19937_64 rng(0xD1B54A32D192ED03ULL ^ (static_cast<uint64_t>(seed + 17) * 1315423911ULL));

  for (int t = 1; t <= steps; ++t) {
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

    vg = eval_val_grad(runner, layout, x, mb_in);
    if (method == "adam") {
      double bc1 = 1.0 - std::pow(beta1, static_cast<double>(t));
      double bc2 = 1.0 - std::pow(beta2, static_cast<double>(t));
      for (size_t i = 0; i < D; ++i) {
        double gi = vg.grad[i];
        m[i] = beta1 * m[i] + (1.0 - beta1) * gi;
        v[i] = beta2 * v[i] + (1.0 - beta2) * (gi * gi);
        double m_hat = m[i] / bc1;
        double v_hat = v[i] / bc2;
        x[i] -= lr * m_hat / (std::sqrt(v_hat) + eps);
      }
    } else {
      for (size_t i = 0; i < D; ++i) {
        x[i] -= lr * vg.grad[i];
      }
    }
    layout.project(x);
  }

  vg = eval_full_dataset_val_grad(runner, layout, x);
  return steps;
}

TargetResult solve_eigen_target(const CompiledTarget& target, const RunOptions& opts) {
  const auto& g = target.val_grad_graph;
  if (g.params.size() != 1 || g.params[0].shape.size() != 1 || g.params[0].has_bounds()) {
    throw RefuseError("eigen requires a single unconstrained 1D decision vector @[v: [n]]");
  }
  const size_t N = static_cast<size_t>(g.params[0].shape[0]);
  if (N == 0) throw RefuseError("eigen vector dimension must be >= 1");

  GraphRunner runner(g, opts);
  FlatParamLayout layout(g.params);
  double sign = target.maximize ? -1.0 : 1.0; // convert d(loss)/dv back to d(raw_obj)/dv

  // 1. Check homogeneity at v = 0
  std::vector<double> v0(N, 0.0);
  ValGrad vg0 = eval_val_grad(runner, layout, v0);
  double g0_inf = 0.0;
  for (double gi : vg0.grad) g0_inf = std::max(g0_inf, std::abs(gi));
  if (std::abs(vg0.raw_obj) > 1e-6 || g0_inf > 1e-6) {
    throw RefuseError(
        "eigen requires a homogeneous quadratic objective q(v) with q(0) = 0 and grad q(0) = 0");
  }

  // 2. Extract Hessian H where grad_raw(v) = H v by probing basis vectors e_k
  std::vector<double> H(N * N, 0.0);
  for (size_t k = 0; k < N; ++k) {
    std::vector<double> ek(N, 0.0);
    ek[k] = 1.0;
    ValGrad vgk = eval_val_grad(runner, layout, ek);
    for (size_t i = 0; i < N; ++i) {
      H[i * N + k] = sign * vgk.grad[i];
    }
  }

  // Symmetrize H
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = i + 1; j < N; ++j) {
      double s = 0.5 * (H[i * N + j] + H[j * N + i]);
      H[i * N + j] = s;
      H[j * N + i] = s;
    }
  }

  // 3. Verify pure quadratic form on a non-trivial unit probe vector u
  std::vector<double> u(N, 0.0);
  for (size_t i = 0; i < N; ++i) u[i] = std::sin(static_cast<double>(i + 1) * 1.37);
  double un = norm2_vec(u);
  for (double& ui : u) ui /= un;
  ValGrad vgu = eval_val_grad(runner, layout, u);
  double quad_pred = 0.0;
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < N; ++j) {
      quad_pred += 0.5 * u[i] * H[i * N + j] * u[j];
    }
  }
  double q_tol = (runner.resolved == EvalBackend::MetalF32) ? 1e-3 : 1e-7;
  if (std::abs(vgu.raw_obj - quad_pred) > q_tol * (1.0 + std::abs(quad_pred))) {
    throw RefuseError("eigen requires a pure quadratic objective q(v) = v . (M v)");
  }

  // 4. Solve symmetric eigenproblem H V = V diag(w) via Accelerate LAPACK dsyev_
  __LAPACK_int n_lapack = static_cast<__LAPACK_int>(N);
  std::vector<double> eigvecs = H; // symmetric -> col-major == row-major
  std::vector<double> eigvals(N, 0.0);
  char jobz = 'V';
  char uplo = 'U';
  __LAPACK_int lwork = -1;
  __LAPACK_int info = 0;
  double work_query = 0.0;
  dsyev_(&jobz, &uplo, &n_lapack, eigvecs.data(), &n_lapack, eigvals.data(), &work_query, &lwork,
         &info);
  lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(work_query));
  std::vector<double> work(static_cast<size_t>(lwork), 0.0);
  dsyev_(&jobz, &uplo, &n_lapack, eigvecs.data(), &n_lapack, eigvals.data(), work.data(), &lwork,
         &info);
  if (info != 0) {
    throw std::runtime_error("LAPACK dsyev_ failed with info = " + std::to_string(info));
  }

  size_t pick = target.maximize ? (N - 1) : 0;
  std::vector<double> v_star(N, 0.0);
  size_t max_idx = 0;
  for (size_t i = 0; i < N; ++i) {
    // Column `pick` in col-major `eigvecs` is at `pick * N + i`
    v_star[i] = eigvecs[pick * N + i];
    if (std::abs(v_star[i]) > std::abs(v_star[max_idx])) max_idx = i;
  }
  if (v_star[max_idx] < 0.0) {
    for (double& vi : v_star) vi = -vi;
  }

  // 5. Certified evaluation on active backend + Riemannian sphere stationarity ||g - (g.v) v||_inf
  ValGrad vg_star = eval_val_grad(runner, layout, v_star);
  std::vector<double> g_raw(N);
  for (size_t i = 0; i < N; ++i) g_raw[i] = sign * vg_star.grad[i];
  double gv = dot_vec(g_raw, v_star);
  double tan_inf = 0.0;
  for (size_t i = 0; i < N; ++i) {
    tan_inf = std::max(tan_inf, std::abs(g_raw[i] - gv * v_star[i]));
  }

  TargetResult res;
  res.name = target.name;
  res.kind = TaskKind::Eigen;
  res.sel_kind = target.sel_kind;
  res.active_backend = runner.active_label();
  res.solver_chain = "eigen";
  res.status = "eigen";
  res.objective = vg_star.raw_obj;
  res.grad_inf_norm = tan_inf;
  res.iterations = 1;
  res.eval_calls = runner.calls;
  res.params.push_back(ParamResult{g.params[0].name, g.params[0].shape, v_star});

  if (target.sel_kind == "min" || target.sel_kind == "max") {
    res.value_shape = {};
    res.value = {res.objective};
  } else {
    res.value_shape = g.params[0].shape;
    res.value = v_star;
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
        if (target.non_smooth || any_bounds || total_dim > 64) {
          out.push_back(SolverStageSpec{"lbfgs", 1.0, 250});
        } else {
          out.push_back(SolverStageSpec{"lbfgs", 1.0, 80});
          out.push_back(SolverStageSpec{"newton", 1.0, 25});
        }
      }
    } else {
      SolverStageSpec copy = st;
      if (copy.steps <= 0) {
        if (copy.method == "lbfgs") copy.steps = 250;
        else if (copy.method == "newton") copy.steps = 30;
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
    } else {
      os << s.method << "(" << s.steps << ")";
    }
  }
  return os.str();
}

}  // namespace

TargetResult run_target(const CompiledTarget& target, const RunOptions& opts) {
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
    return res;
  }

  if (target.kind == TaskKind::Eigen) {
    return solve_eigen_target(target, opts);
  }

  // TaskKind::Selection
  GraphRunner runner(target.val_grad_graph, opts);
  FlatParamLayout layout(target.val_grad_graph.params);
  auto stages = resolve_stages(target, layout.total_dim);
  double tol = runner.grad_tol();

  int seed_lo = target.strategy.has_seeds ? target.strategy.seed_lo : 0;
  int seed_hi = target.strategy.has_seeds ? target.strategy.seed_hi : 0;

  double best_loss = std::numeric_limits<double>::infinity();
  std::vector<double> best_x;
  ValGrad best_vg;
  int best_seed = seed_lo;
  int total_iters = 0;

  for (int seed = seed_lo; seed <= seed_hi; ++seed) {
    bool random_seed = target.strategy.has_seeds;
    std::vector<double> x = layout.init_for_seed(target.val_grad_graph.params, random_seed, seed);
    ValGrad vg;

    for (const auto& st : stages) {
      if (st.method == "lbfgs") {
        total_iters += run_lbfgs_stage(runner, layout, x, vg, st.steps, tol);
      } else if (st.method == "newton") {
        total_iters += run_newton_stage(runner, layout, x, vg, st.steps, tol);
      } else if (st.method == "adam" || st.method == "sgd") {
        total_iters += run_first_order_stage(runner, layout, x, vg, st.method, st.lr, st.steps, seed);
      } else {
        throw RefuseError("unknown solver stage '" + st.method + "'");
      }
    }

    if (vg.loss < best_loss || best_x.empty()) {
      best_loss = vg.loss;
      best_x = x;
      best_vg = vg;
      best_seed = seed;
    }
  }

  double pg_inf = layout.projected_grad_inf(best_x, best_vg.grad);

  TargetResult res;
  res.name = target.name;
  res.kind = TaskKind::Selection;
  res.sel_kind = target.sel_kind;
  res.active_backend = runner.active_label();
  res.solver_chain = format_stage_chain(stages);
  res.objective = best_vg.raw_obj;
  res.grad_inf_norm = pg_inf;
  res.iterations = total_iters;
  res.eval_calls = runner.calls;
  res.winning_seed = best_seed;
  res.status = (pg_inf <= std::max(1e-6, tol * 10.0)) ? "stationary" : "converged";

  auto unflat = layout.unflatten(best_x);
  for (size_t p = 0; p < target.val_grad_graph.params.size(); ++p) {
    const auto& ps = target.val_grad_graph.params[p];
    res.params.push_back(ParamResult{ps.name, ps.shape, unflat[p]});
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
     << ", ||grad||_inf: " << std::scientific << std::setprecision(3) << res.grad_inf_norm
     << std::defaultfloat << ", solver: \"" << res.solver_chain << "\""
     << ", status: " << res.status << ", iters: " << res.iterations
     << ", evals: " << res.eval_calls << ", backend: \"" << res.active_backend << "\"}\n";
  return os.str();
}

}  // namespace sel2metal
