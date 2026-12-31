#include "exec_cpu.hpp"
#include "ast.hpp"
#include "rng_split.hpp"
#include "subscripts.hpp"
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace sel2metal {

namespace {

// Large element-wise work is split over threads. Each element is computed
// by the same instruction as before, so results are bit for bit what one
// thread gives; only arrays of 2^18 values or more are split, where the
// work outweighs starting the threads (transport.sel's 2,200 x 1,800 matrix
// took 10 ms an exp on one thread).
constexpr size_t kParallelMin = size_t{1} << 18;
constexpr size_t kParallelChunks = 8;

bool g_cpu_parallel = true;
bool g_cpu_free_early = true;

// On while a graph is evaluated for its subscripts, not for its answer: a
// solver's own steps may leave an axis on the way, as in sel.
thread_local bool g_check_subscripts = false;

struct CheckSubscripts {
  bool was;
  explicit CheckSubscripts(bool on) : was(g_check_subscripts) { g_check_subscripts = on; }
  ~CheckSubscripts() { g_check_subscripts = was; }
};

void require_in_axis(const IRNode& n, const std::vector<double>& values) {
  for (const auto& b : n.subscripts) {
    for (double v : values) {
      if (!(v >= static_cast<double>(-b.length) && v < static_cast<double>(b.length))) {
        throw RefuseError(out_of_axis(b.where, v, b.axis, b.length));
      }
      if (v != std::floor(v)) throw RefuseError(not_whole(b.where, v));
    }
  }
}

template <class F>
void for_chunks(size_t n, size_t work, F&& f) {
  if (!g_cpu_parallel || work < kParallelMin || n < kParallelChunks) {
    f(size_t{0}, n);
    return;
  }
  struct Ctx {
    std::remove_reference_t<F>* f;
    size_t n;
  } ctx{&f, n};
  dispatch_apply_f(kParallelChunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
                   [](void* p, size_t c) {
                     auto* x = static_cast<Ctx*>(p);
                     (*x->f)(x->n * c / kParallelChunks, x->n * (c + 1) / kParallelChunks);
                   });
}

// The larger and the smaller of two numbers, and nan when either is nan, as in
// sel: std::max(1, nan) is 1.
inline double nan_max(double a, double b) { return a >= b || a != a ? a : b; }
inline double nan_min(double a, double b) { return a <= b || a != a ? a : b; }

std::vector<int64_t> compute_strides(const Shape& s) {
  std::vector<int64_t> st(s.size(), 1);
  for (int i = static_cast<int>(s.size()) - 2; i >= 0; --i) {
    st[static_cast<size_t>(i)] = st[static_cast<size_t>(i + 1)] * s[static_cast<size_t>(i + 1)];
  }
  return st;
}

void split_axis_dims(const Shape& s, int axis, int64_t& outer, int64_t& dim, int64_t& inner) {
  outer = 1;
  for (int i = 0; i < axis; ++i) outer *= s[static_cast<size_t>(i)];
  dim = s[static_cast<size_t>(axis)];
  inner = 1;
  for (size_t i = static_cast<size_t>(axis) + 1; i < s.size(); ++i) inner *= s[i];
}

std::vector<std::vector<double>> eval_graph_internal(
    const IRGraph& g, const std::unordered_map<ValueId, const std::vector<double>*>& bindings);

// Broadcast x (shape sx, same rank as so, each dimension equal or 1) into out.
// The trailing dimensions that are not stretched are one contiguous run, so
// they are copied whole; a run of trailing stretched dimensions is a fill.
// What is left is walked one index at a time, with no division per element.
void broadcast_copy(const double* x, const Shape& sx, double* out, const Shape& so) {
  const size_t rank = so.size();
  size_t tail = rank;                       // dimensions [tail, rank) match
  while (tail > 0 && sx[tail - 1] == so[tail - 1]) --tail;
  int64_t run = 1;
  for (size_t d = tail; d < rank; ++d) run *= so[d];
  size_t mid = tail;                        // dimensions [mid, tail) are stretched from 1
  while (mid > 0 && sx[mid - 1] == 1) --mid;
  int64_t reps = 1;
  for (size_t d = mid; d < tail; ++d) reps *= so[d];
  // one block: `run` values of x, repeated `reps` times
  auto in_strides = compute_strides(sx);
  std::vector<int64_t> idx(mid, 0);
  int64_t in_off = 0;
  double* dst = out;
  for (;;) {
    const double* src = x + in_off;
    if (run == 1) {
      std::fill(dst, dst + reps, src[0]);
      dst += reps;
    } else {
      for (int64_t r = 0; r < reps; ++r) {
        std::memcpy(dst, src, static_cast<size_t>(run) * sizeof(double));
        dst += run;
      }
    }
    // next index of the leading dimensions
    size_t d = mid;
    while (d > 0) {
      --d;
      if (++idx[d] < so[d]) {
        if (sx[d] > 1) in_off += in_strides[d];
        break;
      }
      if (sx[d] > 1) in_off -= in_strides[d] * (so[d] - 1);
      idx[d] = 0;
      if (d == 0) return;
    }
    if (mid == 0) return;
  }
}

// out[i0, i1, ...] = x[at perm]: out's dimension d is x's dimension perm[d].
// Trailing dimensions the permutation leaves in place are copied as one run;
// otherwise the innermost dimension is a strided copy.
void permute_copy(const double* x, const Shape& sx, const std::vector<int>& perm, double* out,
                  const Shape& so) {
  const size_t rank = so.size();
  if (rank == 0) {
    out[0] = x[0];
    return;
  }
  auto in_strides = compute_strides(sx);
  std::vector<int64_t> step(rank);          // x's stride for a step along out's dimension d
  for (size_t d = 0; d < rank; ++d) step[d] = in_strides[static_cast<size_t>(perm[d])];
  size_t tail = rank;                       // dimensions [tail, rank) are where they were
  while (tail > 0 && perm[tail - 1] == static_cast<int>(tail - 1)) --tail;
  int64_t run = 1;
  for (size_t d = tail; d < rank; ++d) run *= so[d];
  if (tail == 0) {
    std::memcpy(out, x, static_cast<size_t>(run) * sizeof(double));
    return;
  }
  const size_t inner = tail - 1;            // the innermost dimension that moves
  const int64_t n_inner = so[inner];
  const int64_t s_inner = step[inner];
  std::vector<int64_t> idx(inner, 0);
  int64_t in_off = 0;
  double* dst = out;
  for (;;) {
    const double* src = x + in_off;
    if (run == 1) {
      cblas_dcopy(static_cast<int>(n_inner), src, static_cast<int>(s_inner), dst, 1);
      dst += n_inner;
    } else {
      for (int64_t k = 0; k < n_inner; ++k) {
        std::memcpy(dst, src + k * s_inner, static_cast<size_t>(run) * sizeof(double));
        dst += run;
      }
    }
    size_t d = inner;
    while (d > 0) {
      --d;
      if (++idx[d] < so[d]) {
        in_off += step[d];
        break;
      }
      in_off -= step[d] * (so[d] - 1);
      idx[d] = 0;
      if (d == 0) return;
    }
    if (inner == 0) return;
  }
}

// The transposes that need not be written out: a Permute that swaps the two
// matrix dimensions, read only by matrix products. BLAS takes a transposed
// operand as a flag, so the product reads the original and the copy is never
// made. Anything read by another kind of node, or returned, is written.
std::vector<char> unwritten_transposes(const IRGraph& g) {
  std::vector<char> ok(g.nodes.size(), 0);
  for (size_t i = 0; i < g.nodes.size(); ++i) {
    const IRNode& n = g.nodes[i];
    if (n.op != OpKind::Permute) continue;
    ok[i] = (n.perm == std::vector<int>{1, 0}) ? 2 : (n.perm == std::vector<int>{0, 2, 1}) ? 3 : 0;
  }
  for (const IRNode& n : g.nodes) {
    for (ValueId in : n.inputs) {
      char& k = ok[static_cast<size_t>(in)];
      if (!k) continue;
      const bool reads_it = (k == 2 && n.op == OpKind::MatMul) ||
                            (k == 3 && n.op == OpKind::BatchedMatMul);
      if (!reads_it) k = 0;
    }
  }
  for (ValueId out : g.outputs) ok[static_cast<size_t>(out)] = 0;
  // a transpose of a transpose that was itself left unwritten has nothing to read
  for (size_t i = 0; i < g.nodes.size(); ++i) {
    if (ok[i] && ok[static_cast<size_t>(g.nodes[i].inputs[0])]) ok[i] = 0;
  }
  return ok;
}

// SEL2METAL_PROFILE=1: where the CPU executor's time goes, by operation,
// printed to stderr when the process ends. Scan bodies are counted inside
// their Scan node as well as on their own rows.
struct OpProfile {
  struct Row {
    double seconds = 0.0, calls = 0.0, elements = 0.0;
  };
  std::map<std::string, Row> rows;
  ~OpProfile() {
    std::vector<std::pair<std::string, Row>> v(rows.begin(), rows.end());
    std::sort(v.begin(), v.end(),
              [](const auto& a, const auto& b) { return a.second.seconds > b.second.seconds; });
    double total = 0.0;
    for (const auto& [k, r] : v) total += r.seconds;
    std::fprintf(stderr, "\nCPU executor, by operation (%.3f s in nodes):\n", total);
    std::fprintf(stderr, "  %-16s %9s %7s %10s %14s\n", "op", "seconds", "share", "calls",
                 "M values written");
    for (const auto& [k, r] : v) {
      if (r.seconds < 0.002 * total) continue;
      std::fprintf(stderr, "  %-16s %9.3f %6.1f%% %10.0f %14.1f\n", k.c_str(), r.seconds,
                   100.0 * r.seconds / total, r.calls, r.elements / 1e6);
    }
  }
};

OpProfile* op_profile() {
  static OpProfile* p = [] {
    const char* e = std::getenv("SEL2METAL_PROFILE");
    static std::unique_ptr<OpProfile> held;
    if (e && std::string(e) == "1") held = std::make_unique<OpProfile>();
    return held.get();
  }();
  return p;
}

// A large result is 32 MB for transport.sel's matrix, and a new vector of
// that size is zeroed and paged in before the operation writes over it:
// about as long as the operation itself. So the buffers of one evaluation
// are kept for the next, for the operations that write every element and
// read none of what was there. At most 512 MB is kept, per thread.
struct BufferPool {
  static constexpr size_t kMinValues = size_t{1} << 16;
  static constexpr size_t kMaxKeptValues = size_t{64} << 20;     // 512 MB of doubles
  std::unordered_map<size_t, std::vector<std::vector<double>>> by_size;
  size_t kept = 0;

  void take(std::vector<double>& out, size_t n) {
    if (n < kMinValues) return;
    auto it = by_size.find(n);
    if (it == by_size.end() || it->second.empty()) return;
    out = std::move(it->second.back());
    it->second.pop_back();
    kept -= n;
  }
  void give(std::vector<double>&& buf) {
    const size_t n = buf.size();
    if (n < kMinValues || kept + n > kMaxKeptValues) return;
    by_size[n].push_back(std::move(buf));
    kept += n;
  }
};

BufferPool& buffer_pool() {
  thread_local BufferPool pool;
  return pool;
}

bool writes_every_element(OpKind op) {
  return op == OpKind::Exp || op == OpKind::Add || op == OpKind::Sub || op == OpKind::Mul ||
         op == OpKind::Div;
}

void eval_single_node(const IRGraph& g, const IRNode& n,
                      const std::vector<const std::vector<double>*>& ptrs,
                      const std::unordered_map<ValueId, const std::vector<double>*>& bindings,
                      std::vector<double>& out, const std::vector<double>*& out_ptr) {
  const size_t nelem = static_cast<size_t>(shape_numel(n.shape));

  switch (n.op) {
    case OpKind::Input:
    case OpKind::Param: {
      auto it = bindings.find(n.id);
      if (it == bindings.end() || !it->second) {
        throw std::runtime_error("CPU executor missing binding for ValueId %" +
                                 std::to_string(n.id) + " (" + n.name + ")");
      }
      if (it->second->size() != nelem) {
        throw std::runtime_error("CPU executor size mismatch for '" + n.name + "'");
      }
      out_ptr = it->second;
      return;
    }

    case OpKind::Const:
      out_ptr = &n.const_data;
      return;

    case OpKind::Reshape:
    case OpKind::StopGrad:
      out_ptr = ptrs[static_cast<size_t>(n.inputs[0])];
      return;

    case OpKind::Neg: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = -x[i];
      break;
    }
    case OpKind::Exp: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for_chunks(nelem, nelem, [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; ++i) out[i] = std::exp(x[i]);
      });
      break;
    }
    case OpKind::Log: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = std::log(x[i]);
      break;
    }
    case OpKind::Log1p: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = std::log1p(x[i]);
      break;
    }
    case OpKind::Expm1: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = std::expm1(x[i]);
      break;
    }
    case OpKind::Sqrt: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = std::sqrt(x[i]);
      break;
    }
    case OpKind::Sin: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = std::sin(x[i]);
      break;
    }
    case OpKind::Cos: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = std::cos(x[i]);
      break;
    }
    case OpKind::Tanh: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = std::tanh(x[i]);
      break;
    }
    case OpKind::Erf: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = std::erf(x[i]);
      break;
    }
    case OpKind::Sigmoid: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) {
        double v = x[i];
        out[i] = v >= 0.0 ? (1.0 / (1.0 + std::exp(-v))) : (std::exp(v) / (1.0 + std::exp(v)));
      }
      break;
    }
    case OpKind::Softplus: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) {
        double v = x[i];
        out[i] = std::max(v, 0.0) + std::log1p(std::exp(-std::abs(v)));
      }
      break;
    }
    case OpKind::Relu: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = x[i] <= 0.0 ? 0.0 : x[i];  // nan stays nan
      break;
    }
    case OpKind::Abs: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = std::abs(x[i]);
      break;
    }
    case OpKind::Floor: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = std::floor(x[i]);
      break;
    }
    case OpKind::Sign: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = (x[i] > 0.0) ? 1.0 : (x[i] < 0.0 ? -1.0 : 0.0);
      break;
    }
    case OpKind::Step: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = (x[i] > 0.0) ? 1.0 : 0.0;
      break;
    }

    case OpKind::RngStep: {
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = rng_step(static_cast<uint32_t>(x[i]));
      break;
    }
    case OpKind::RngHi:
    case OpKind::RngLo: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      const uint32_t keep = n.op == OpKind::RngHi ? 0xFFFF0000u : 0xFFFFu;
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) {
        out[i] = rng_step(static_cast<uint32_t>(a[i]) + static_cast<uint32_t>(static_cast<int32_t>(b[i]))) & keep;
      }
      break;
    }
    case OpKind::RngMod: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) {
        const int64_t m = static_cast<int64_t>(b[i]), r = static_cast<int64_t>(a[i]) % m;
        out[i] = static_cast<double>(r < 0 ? r + m : r);
      }
      break;
    }

    case OpKind::Add: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      for_chunks(nelem, nelem, [&](size_t lo, size_t hi) {
        if (hi > lo) {
          vDSP_vaddD(a.data() + lo, 1, b.data() + lo, 1, out.data() + lo, 1, static_cast<vDSP_Length>(hi - lo));
        }
      });
      break;
    }
    case OpKind::Sub: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      for_chunks(nelem, nelem, [&](size_t lo, size_t hi) {
        if (hi > lo) {
          vDSP_vsubD(b.data() + lo, 1, a.data() + lo, 1, out.data() + lo, 1, static_cast<vDSP_Length>(hi - lo));
        }
      });
      break;
    }
    case OpKind::Mul: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      for_chunks(nelem, nelem, [&](size_t lo, size_t hi) {
        if (hi > lo) {
          vDSP_vmulD(a.data() + lo, 1, b.data() + lo, 1, out.data() + lo, 1, static_cast<vDSP_Length>(hi - lo));
        }
      });
      break;
    }
    case OpKind::Div: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      // Plain IEEE division, not vDSP_vdivD: vDSP's double divide is not correctly rounded on long vectors
      // (measured: k / 100 for 1,000 two-decimal values was 1 ulp off in 266 of them), which breaks exact
      // float64 agreement with other runtimes (e.g. JavaScript's `/`). The compiler still vectorizes this loop.
      for_chunks(nelem, nelem, [&](size_t lo, size_t hi) {
        const double* ap = a.data();
        const double* bp = b.data();
        double* op = out.data();
        for (size_t i = lo; i < hi; ++i) op[i] = ap[i] / bp[i];
      });
      break;
    }
    case OpKind::Mod: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      // FMA keeps the remainder that a separate multiply would round away:
      // at 1e17, 1e17 - 3*floor(1e17/3) is 4, and a plain product rounds to 0.
      for (size_t i = 0; i < nelem; ++i) out[i] = std::fma(-b[i], std::floor(a[i] / b[i]), a[i]);
      break;
    }
    case OpKind::Atan2: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = std::atan2(a[i], b[i]);
      break;
    }
    case OpKind::Pow: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      // x^2 is most of the powers a program writes, and pow() costs about
      // ten multiplications: when every exponent is 2, multiply. x * x is the
      // correctly rounded square, which is what pow(x, 2) returns.
      bool squares = nelem > 0;
      for (size_t i = 0; i < nelem && squares; ++i) squares = (b[i] == 2.0);
      for_chunks(nelem, nelem, [&](size_t lo, size_t hi) {
        if (squares) {
          for (size_t i = lo; i < hi; ++i) out[i] = a[i] * a[i];
        } else {
          for (size_t i = lo; i < hi; ++i) out[i] = std::pow(a[i], b[i]);
        }
      });
      break;
    }
    case OpKind::MaxElem: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = nan_max(a[i], b[i]);
      break;
    }
    case OpKind::MinElem: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = nan_min(a[i], b[i]);
      break;
    }
    case OpKind::CmpEq: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = (a[i] == b[i]) ? 1.0 : 0.0;
      break;
    }
    case OpKind::CmpNe: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = (a[i] != b[i]) ? 1.0 : 0.0;
      break;
    }
    case OpKind::CmpLt: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = (a[i] < b[i]) ? 1.0 : 0.0;
      break;
    }
    case OpKind::CmpLe: {
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[1])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = (a[i] <= b[i]) ? 1.0 : 0.0;
      break;
    }
    case OpKind::Where: {
      const auto& c = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& a = *ptrs[static_cast<size_t>(n.inputs[1])];
      const auto& b = *ptrs[static_cast<size_t>(n.inputs[2])];
      out.resize(nelem);
      for (size_t i = 0; i < nelem; ++i) out[i] = (c[i] != 0.0) ? a[i] : b[i];
      break;
    }

    case OpKind::Broadcast: {
      const Shape& sx = g.node(n.inputs[0]).shape;
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      if (x.size() == 1) {
        std::fill(out.begin(), out.end(), x[0]);
        break;
      }
      broadcast_copy(x.data(), sx, out.data(), n.shape);
      break;
    }

    case OpKind::Permute: {
      const Shape& sx = g.node(n.inputs[0]).shape;
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(nelem);
      permute_copy(x.data(), sx, n.perm, out.data(), n.shape);
      break;
    }

    case OpKind::Slice: {
      const Shape& sx = g.node(n.inputs[0]).shape;
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      int64_t outer, dim, inner;
      split_axis_dims(sx, n.axis, outer, dim, inner);
      int64_t slen = n.slice_end - n.slice_start;
      out.resize(nelem);
      for (int64_t o = 0; o < outer; ++o) {
        for (int64_t s = 0; s < slen; ++s) {
          const double* src = &x[static_cast<size_t>(((o * dim) + (n.slice_start + s)) * inner)];
          double* dst = &out[static_cast<size_t>(((o * slen) + s) * inner)];
          std::memcpy(dst, src, static_cast<size_t>(inner) * sizeof(double));
        }
      }
      break;
    }

    case OpKind::Concat: {
      int64_t outer, total_dim, inner;
      split_axis_dims(n.shape, n.axis, outer, total_dim, inner);
      out.resize(nelem);
      int64_t offset = 0;
      for (ValueId inp : n.inputs) {
        int64_t sub_dim = g.node(inp).shape[static_cast<size_t>(n.axis)];
        const auto& x = *ptrs[static_cast<size_t>(inp)];
        for (int64_t o = 0; o < outer; ++o) {
          const double* src = &x[static_cast<size_t>(o * sub_dim * inner)];
          double* dst = &out[static_cast<size_t>(((o * total_dim) + offset) * inner)];
          std::memcpy(dst, src, static_cast<size_t>(sub_dim * inner) * sizeof(double));
        }
        offset += sub_dim;
      }
      break;
    }

    case OpKind::Gather: {
      const Shape& st = g.node(n.inputs[0]).shape;
      const auto& table = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& indices = *ptrs[static_cast<size_t>(n.inputs[1])];
      int64_t outer, dim, inner;
      split_axis_dims(st, n.axis, outer, dim, inner);
      int64_t idx_n = static_cast<int64_t>(indices.size());
      out.resize(nelem);
      for (int64_t o = 0; o < outer; ++o) {
        for (int64_t k = 0; k < idx_n; ++k) {
          int64_t ix = static_cast<int64_t>(std::llround(indices[static_cast<size_t>(k)]));
          if (ix < 0) ix += dim;
          ix = std::clamp<int64_t>(ix, 0, dim - 1);
          const double* src = &table[static_cast<size_t>(((o * dim) + ix) * inner)];
          double* dst = &out[static_cast<size_t>(((o * idx_n) + k) * inner)];
          std::memcpy(dst, src, static_cast<size_t>(inner) * sizeof(double));
        }
      }
      break;
    }

    case OpKind::ScatterAdd: {
      out = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& indices = *ptrs[static_cast<size_t>(n.inputs[1])];
      const auto& updates = *ptrs[static_cast<size_t>(n.inputs[2])];
      int64_t outer, dim, inner;
      split_axis_dims(n.shape, n.axis, outer, dim, inner);
      int64_t idx_n = static_cast<int64_t>(indices.size());
      for (int64_t o = 0; o < outer; ++o) {
        for (int64_t k = 0; k < idx_n; ++k) {
          int64_t ix = static_cast<int64_t>(std::llround(indices[static_cast<size_t>(k)]));
          if (ix < 0) ix += dim;
          ix = std::clamp<int64_t>(ix, 0, dim - 1);
          const double* src = &updates[static_cast<size_t>(((o * idx_n) + k) * inner)];
          double* dst = &out[static_cast<size_t>(((o * dim) + ix) * inner)];
          for (int64_t i = 0; i < inner; ++i) dst[i] += src[i];
        }
      }
      break;
    }

    case OpKind::OneHot: {
      const auto& indices = *ptrs[static_cast<size_t>(n.inputs[0])];
      int64_t V = n.num_classes;
      out.assign(nelem, 0.0);
      for (size_t k = 0; k < indices.size(); ++k) {
        int64_t ix = static_cast<int64_t>(std::trunc(indices[k]));
        if (ix >= 0 && ix < V) {
          out[k * static_cast<size_t>(V) + static_cast<size_t>(ix)] = 1.0;
        }
      }
      break;
    }

    case OpKind::MatMul: {
      const Shape& sa = g.node(n.inputs[0]).shape;
      const Shape& sb = g.node(n.inputs[1]).shape;
      int M = static_cast<int>(sa[0]);
      int K = static_cast<int>(sa[1]);
      int N = static_cast<int>(sb[1]);
      // an operand that is a transpose nobody else reads was not written out:
      // the product reads the original, transposed (see unwritten_transposes)
      const bool ta = ptrs[static_cast<size_t>(n.inputs[0])] == nullptr;
      const bool tb = ptrs[static_cast<size_t>(n.inputs[1])] == nullptr;
      const auto& A = *ptrs[static_cast<size_t>(ta ? g.node(n.inputs[0]).inputs[0] : n.inputs[0])];
      const auto& B = *ptrs[static_cast<size_t>(tb ? g.node(n.inputs[1]).inputs[0] : n.inputs[1])];
      out.assign(nelem, 0.0);
      if (M > 0 && N > 0 && K > 0) {
        cblas_dgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans,
                    M, N, K, 1.0, A.data(), ta ? M : K, B.data(), tb ? K : N, 0.0, out.data(), N);
      }
      break;
    }

    case OpKind::BatchedMatMul: {
      const Shape& sa = g.node(n.inputs[0]).shape;
      const Shape& sb = g.node(n.inputs[1]).shape;
      int S = static_cast<int>(sa[0]);
      int M = static_cast<int>(sa[1]);
      int K = static_cast<int>(sa[2]);
      int N = static_cast<int>(sb[2]);
      const bool ta = ptrs[static_cast<size_t>(n.inputs[0])] == nullptr;
      const bool tb = ptrs[static_cast<size_t>(n.inputs[1])] == nullptr;
      const auto& A = *ptrs[static_cast<size_t>(ta ? g.node(n.inputs[0]).inputs[0] : n.inputs[0])];
      const auto& B = *ptrs[static_cast<size_t>(tb ? g.node(n.inputs[1]).inputs[0] : n.inputs[1])];
      out.assign(nelem, 0.0);
      if (S > 0 && M > 0 && N > 0 && K > 0) {
        size_t stride_a = static_cast<size_t>(M) * static_cast<size_t>(K);
        size_t stride_b = static_cast<size_t>(K) * static_cast<size_t>(N);
        size_t stride_c = static_cast<size_t>(M) * static_cast<size_t>(N);
        // many small products (a row-wise dot is S of 1 x K by K x 1): one
        // dgemm each, the batches shared between threads
        for_chunks(static_cast<size_t>(S), static_cast<size_t>(S) * stride_a,
                   [&](size_t lo, size_t hi) {
          for (size_t s = lo; s < hi; ++s) {
            cblas_dgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans,
                        tb ? CblasTrans : CblasNoTrans, M, N, K, 1.0,
                        A.data() + s * stride_a, ta ? M : K,
                        B.data() + s * stride_b, tb ? K : N, 0.0,
                        out.data() + s * stride_c, N);
          }
        });
      }
      break;
    }

    case OpKind::ReduceSum:
    case OpKind::ReduceMax:
    case OpKind::ReduceMin:
    case OpKind::ReduceProd:
    case OpKind::ReduceLse: {
      const Shape& sx = g.node(n.inputs[0]).shape;
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      int64_t outer, dim, inner;
      split_axis_dims(sx, n.axis, outer, dim, inner);
      out.resize(nelem);
      if (n.op == OpKind::ReduceSum && inner == 1 && dim > 0) {
        for_chunks(static_cast<size_t>(outer), static_cast<size_t>(outer * dim),
                   [&](size_t lo, size_t hi) {
          for (size_t o = lo; o < hi; ++o) {
            double acc = 0.0;
            vDSP_sveD(x.data() + o * static_cast<size_t>(dim), 1, &acc,
                      static_cast<vDSP_Length>(dim));
            out[o] = acc;
          }
        });
        break;
      }
      if (n.op == OpKind::ReduceSum && dim > 0 && inner >= 8) {
        // a sum over a leading axis, a slab at a time: each output element
        // still adds its terms in the same order (d = 0, 1, ...), read in
        // the order memory holds them and not one stride apart
        const size_t in = static_cast<size_t>(inner);
        for_chunks(in, static_cast<size_t>(outer * dim * inner), [&](size_t lo, size_t hi) {
          if (hi == lo) return;
          for (int64_t o = 0; o < outer; ++o) {
            double* dst = out.data() + static_cast<size_t>(o) * in + lo;
            std::fill(dst, dst + (hi - lo), 0.0);
            for (int64_t d = 0; d < dim; ++d) {
              const double* src = x.data() + static_cast<size_t>(o * dim + d) * in + lo;
              vDSP_vaddD(dst, 1, src, 1, dst, 1, static_cast<vDSP_Length>(hi - lo));
            }
          }
        });
        break;
      }
      for (int64_t o = 0; o < outer; ++o) {
        for (int64_t i = 0; i < inner; ++i) {
          size_t out_ix = static_cast<size_t>(o * inner + i);
          if (n.op == OpKind::ReduceSum) {
            double acc = 0.0;
            for (int64_t d = 0; d < dim; ++d) {
              acc += x[static_cast<size_t>((o * dim + d) * inner + i)];
            }
            out[out_ix] = acc;
          } else if (n.op == OpKind::ReduceProd) {
            double acc = 1.0;
            for (int64_t d = 0; d < dim; ++d) {
              acc *= x[static_cast<size_t>((o * dim + d) * inner + i)];
            }
            out[out_ix] = acc;
          } else if (n.op == OpKind::ReduceMax) {
            double acc = -std::numeric_limits<double>::infinity();
            for (int64_t d = 0; d < dim; ++d) {
              acc = nan_max(acc, x[static_cast<size_t>((o * dim + d) * inner + i)]);
            }
            out[out_ix] = acc;
          } else if (n.op == OpKind::ReduceMin) {
            double acc = std::numeric_limits<double>::infinity();
            for (int64_t d = 0; d < dim; ++d) {
              acc = nan_min(acc, x[static_cast<size_t>((o * dim + d) * inner + i)]);
            }
            out[out_ix] = acc;
          } else if (n.op == OpKind::ReduceLse) {
            double mx = -std::numeric_limits<double>::infinity();
            for (int64_t d = 0; d < dim; ++d) {
              mx = std::max(mx, x[static_cast<size_t>((o * dim + d) * inner + i)]);
            }
            if (!std::isfinite(mx)) {
              out[out_ix] = mx;
            } else {
              double sum_e = 0.0;
              for (int64_t d = 0; d < dim; ++d) {
                sum_e += std::exp(x[static_cast<size_t>((o * dim + d) * inner + i)] - mx);
              }
              out[out_ix] = mx + std::log(sum_e);
            }
          }
        }
      }
      break;
    }

    case OpKind::ArgMax: {
      const Shape& sx = g.node(n.inputs[0]).shape;
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      int64_t outer, dim, inner;
      split_axis_dims(sx, n.axis, outer, dim, inner);
      out.resize(nelem);
      for (int64_t o = 0; o < outer; ++o) {
        for (int64_t i = 0; i < inner; ++i) {
          double best = x[static_cast<size_t>((o * dim) * inner + i)];
          int64_t best_d = 0;
          for (int64_t d = 1; d < dim; ++d) {
            double v = x[static_cast<size_t>((o * dim + d) * inner + i)];
            if (v > best) {
              best = v;
              best_d = d;
            }
          }
          out[static_cast<size_t>(o * inner + i)] = static_cast<double>(best_d);
        }
      }
      break;
    }

    case OpKind::Softmax: {
      const Shape& sx = g.node(n.inputs[0]).shape;
      const auto& x = *ptrs[static_cast<size_t>(n.inputs[0])];
      int64_t outer, dim, inner;
      split_axis_dims(sx, n.axis, outer, dim, inner);
      out.resize(nelem);
      for (int64_t o = 0; o < outer; ++o) {
        for (int64_t i = 0; i < inner; ++i) {
          double mx = -std::numeric_limits<double>::infinity();
          for (int64_t d = 0; d < dim; ++d) {
            mx = std::max(mx, x[static_cast<size_t>((o * dim + d) * inner + i)]);
          }
          double sum_e = 0.0;
          for (int64_t d = 0; d < dim; ++d) {
            double ev = std::exp(x[static_cast<size_t>((o * dim + d) * inner + i)] - mx);
            out[static_cast<size_t>((o * dim + d) * inner + i)] = ev;
            sum_e += ev;
          }
          double inv = 1.0 / sum_e;
          for (int64_t d = 0; d < dim; ++d) {
            out[static_cast<size_t>((o * dim + d) * inner + i)] *= inv;
          }
        }
      }
      break;
    }

    case OpKind::Scan: {
      const auto& sub = *n.scan_sub;
      const int64_t S = n.scan_steps;
      const int64_t K = n.scan_lag;
      const int64_t D = n.scan_carry_dim;
      const int M = n.scan_num_seqs;
      const int C = n.scan_num_caps;

      std::vector<double> carry = *ptrs[static_cast<size_t>(n.inputs[0])];
      out.resize(static_cast<size_t>(S * D), 0.0);

      std::vector<std::vector<double>> seq_slices(static_cast<size_t>(M));
      std::vector<size_t> seq_elem_sizes(static_cast<size_t>(M));
      for (int m = 0; m < M; ++m) {
        seq_elem_sizes[static_cast<size_t>(m)] =
            static_cast<size_t>(shape_numel(sub.graph->node(sub.seq_in[static_cast<size_t>(m)]).shape));
        seq_slices[static_cast<size_t>(m)].resize(seq_elem_sizes[static_cast<size_t>(m)]);
      }

      std::unordered_map<ValueId, const std::vector<double>*> sub_bind;
      sub_bind[sub.carry_in] = &carry;
      for (int m = 0; m < M; ++m) {
        sub_bind[sub.seq_in[static_cast<size_t>(m)]] = &seq_slices[static_cast<size_t>(m)];
      }
      for (int c = 0; c < C; ++c) {
        ValueId outer_cap = n.inputs[static_cast<size_t>(1 + M + c)];
        sub_bind[sub.cap_in[static_cast<size_t>(c)]] = ptrs[static_cast<size_t>(outer_cap)];
      }

      for (int64_t s = 0; s < S; ++s) {
        for (int m = 0; m < M; ++m) {
          const auto& full_seq = *ptrs[static_cast<size_t>(n.inputs[static_cast<size_t>(1 + m)])];
          size_t esz = seq_elem_sizes[static_cast<size_t>(m)];
          std::memcpy(seq_slices[static_cast<size_t>(m)].data(),
                      full_seq.data() + static_cast<size_t>(s) * esz, esz * sizeof(double));
        }
        auto step_outs = eval_graph_internal(*sub.graph, sub_bind);
        const auto& y_s = step_outs[0];
        std::memcpy(out.data() + static_cast<size_t>(s * D), y_s.data(),
                    static_cast<size_t>(D) * sizeof(double));
        if (K > 1) {
          std::memmove(carry.data(), carry.data() + D,
                       static_cast<size_t>((K - 1) * D) * sizeof(double));
        }
        std::memcpy(carry.data() + static_cast<size_t>((K - 1) * D), y_s.data(),
                    static_cast<size_t>(D) * sizeof(double));
      }
      break;
    }

    case OpKind::ScanBwd: {
      const auto& sub = *n.scan_sub;
      const int64_t S = n.scan_steps;
      const int64_t K = n.scan_lag;
      const int64_t D = n.scan_carry_dim;
      const int M = n.scan_num_seqs;
      const int C = n.scan_num_caps;

      const auto& init_window = *ptrs[static_cast<size_t>(n.inputs[0])];
      const auto& ys = *ptrs[static_cast<size_t>(n.inputs[1])];
      const auto& d_ys = *ptrs[static_cast<size_t>(n.inputs[2])];

      std::vector<double> full_traj(static_cast<size_t>((K + S) * D));
      std::memcpy(full_traj.data(), init_window.data(),
                  static_cast<size_t>(K * D) * sizeof(double));
      std::memcpy(full_traj.data() + static_cast<size_t>(K * D), ys.data(),
                  static_cast<size_t>(S * D) * sizeof(double));

      std::vector<double> adj_carry(static_cast<size_t>(K * D), 0.0);
      std::vector<double> carry_s(static_cast<size_t>(K * D), 0.0);
      std::vector<double> dy_total(static_cast<size_t>(D), 0.0);

      std::vector<std::vector<double>> seq_slices(static_cast<size_t>(M));
      std::vector<size_t> seq_elem_sizes(static_cast<size_t>(M));
      std::vector<std::vector<double>> d_seqs(static_cast<size_t>(M));
      for (int m = 0; m < M; ++m) {
        seq_elem_sizes[static_cast<size_t>(m)] =
            static_cast<size_t>(shape_numel(sub.graph->node(sub.seq_in[static_cast<size_t>(m)]).shape));
        seq_slices[static_cast<size_t>(m)].resize(seq_elem_sizes[static_cast<size_t>(m)]);
        d_seqs[static_cast<size_t>(m)].assign(
            static_cast<size_t>(S) * seq_elem_sizes[static_cast<size_t>(m)], 0.0);
      }

      std::vector<std::vector<double>> d_caps(static_cast<size_t>(C));
      for (int c = 0; c < C; ++c) {
        ValueId outer_cap = n.inputs[static_cast<size_t>(3 + M + c)];
        d_caps[static_cast<size_t>(c)].assign(ptrs[static_cast<size_t>(outer_cap)]->size(), 0.0);
      }

      std::unordered_map<ValueId, const std::vector<double>*> sub_bind;
      sub_bind[sub.carry_in] = &carry_s;
      sub_bind[sub.dy_in] = &dy_total;
      for (int m = 0; m < M; ++m) {
        sub_bind[sub.seq_in[static_cast<size_t>(m)]] = &seq_slices[static_cast<size_t>(m)];
      }
      for (int c = 0; c < C; ++c) {
        ValueId outer_cap = n.inputs[static_cast<size_t>(3 + M + c)];
        sub_bind[sub.cap_in[static_cast<size_t>(c)]] = ptrs[static_cast<size_t>(outer_cap)];
      }

      for (int64_t s = S - 1; s >= 0; --s) {
        std::memcpy(carry_s.data(), full_traj.data() + static_cast<size_t>(s * D),
                    static_cast<size_t>(K * D) * sizeof(double));
        for (int64_t j = 0; j < D; ++j) {
          dy_total[static_cast<size_t>(j)] =
              d_ys[static_cast<size_t>(s * D + j)] +
              adj_carry[static_cast<size_t>((K - 1) * D + j)];
        }
        for (int m = 0; m < M; ++m) {
          const auto& full_seq = *ptrs[static_cast<size_t>(n.inputs[static_cast<size_t>(3 + m)])];
          size_t esz = seq_elem_sizes[static_cast<size_t>(m)];
          std::memcpy(seq_slices[static_cast<size_t>(m)].data(),
                      full_seq.data() + static_cast<size_t>(s) * esz, esz * sizeof(double));
        }

        auto bwd_outs = eval_graph_internal(*sub.graph, sub_bind);
        const auto& d_carry_s = bwd_outs[0];
        std::vector<double> next_adj(static_cast<size_t>(K * D), 0.0);
        for (int64_t j = 0; j < D; ++j) {
          next_adj[static_cast<size_t>(j)] = d_carry_s[static_cast<size_t>(j)];
        }
        for (int64_t r = 1; r < K; ++r) {
          for (int64_t j = 0; j < D; ++j) {
            next_adj[static_cast<size_t>(r * D + j)] =
                d_carry_s[static_cast<size_t>(r * D + j)] +
                adj_carry[static_cast<size_t>((r - 1) * D + j)];
          }
        }
        adj_carry = std::move(next_adj);

        size_t out_idx = 1;
        for (int m = 0; m < M; ++m) {
          const auto& ds = bwd_outs[out_idx++];
          size_t esz = seq_elem_sizes[static_cast<size_t>(m)];
          std::memcpy(d_seqs[static_cast<size_t>(m)].data() + static_cast<size_t>(s) * esz,
                      ds.data(), esz * sizeof(double));
        }
        for (int c = 0; c < C; ++c) {
          const auto& dc = bwd_outs[out_idx++];
          auto& acc_c = d_caps[static_cast<size_t>(c)];
          for (size_t i = 0; i < acc_c.size(); ++i) acc_c[i] += dc[i];
        }
      }

      out.clear();
      out.reserve(nelem);
      out.insert(out.end(), adj_carry.begin(), adj_carry.end());
      for (int m = 0; m < M; ++m) {
        out.insert(out.end(), d_seqs[static_cast<size_t>(m)].begin(),
                   d_seqs[static_cast<size_t>(m)].end());
      }
      for (int c = 0; c < C; ++c) {
        out.insert(out.end(), d_caps[static_cast<size_t>(c)].begin(),
                   d_caps[static_cast<size_t>(c)].end());
      }
      break;
    }
  }
  out_ptr = &out;
}

std::vector<std::vector<double>> eval_graph_internal(
    const IRGraph& g, const std::unordered_map<ValueId, const std::vector<double>*>& bindings) {
  const size_t N = g.nodes.size();
  std::vector<std::vector<double>> scratch(N);
  std::vector<const std::vector<double>*> ptrs(N, nullptr);

  OpProfile* prof = op_profile();
  const std::vector<char> unwritten = unwritten_transposes(g);
  BufferPool& pool = buffer_pool();

  // A node's values are dropped once the last node that reads them has run,
  // so memory follows what is still needed and not the length of the graph
  // (a 200-step recurrence written out is 100,000 nodes). holder[i] is the
  // node whose buffer i's values sit in: i itself, or, for a node that only
  // renames its operand (and a transpose left unwritten), that operand's.
  std::vector<size_t> holder(N), last_read(N, 0);
  std::vector<char> is_read(N, 0);
  for (size_t idx = 0; idx < N; ++idx) {
    const IRNode& n = g.nodes[idx];
    const bool renames = n.op == OpKind::Reshape || n.op == OpKind::StopGrad || unwritten[idx];
    holder[idx] = renames ? holder[static_cast<size_t>(n.inputs[0])] : idx;
    for (ValueId in : n.inputs) {
      const size_t h = holder[static_cast<size_t>(in)];
      last_read[h] = idx;
      is_read[h] = 1;
    }
  }
  for (ValueId oid : g.outputs) last_read[holder[static_cast<size_t>(oid)]] = N;   // kept to the end

  for (size_t idx = 0; idx < N; ++idx) {
    if (unwritten[idx]) continue;       // ptrs[idx] stays null: its products read through it
    const IRNode& n = g.nodes[idx];
    if (writes_every_element(n.op)) {
      pool.take(scratch[idx], static_cast<size_t>(shape_numel(n.shape)));
    }
    if (!prof) {
      eval_single_node(g, n, ptrs, bindings, scratch[idx], ptrs[idx]);
    } else {
      const auto t0 = std::chrono::steady_clock::now();
      eval_single_node(g, n, ptrs, bindings, scratch[idx], ptrs[idx]);
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      auto& row = prof->rows[op_kind_name(n.op)];
      row.seconds += dt;
      row.calls += 1;
      // what the node wrote, as against what it only renamed
      if (!scratch[idx].empty()) row.elements += static_cast<double>(scratch[idx].size());
    }
    if (g_check_subscripts && !n.subscripts.empty()) require_in_axis(n, *ptrs[idx]);
    if (!g_cpu_free_early) continue;
    auto drop = [&](size_t h) {
      if (scratch[h].empty()) return;
      pool.give(std::move(scratch[h]));
      std::vector<double>().swap(scratch[h]);
    };
    for (ValueId in : n.inputs) {
      const size_t h = holder[static_cast<size_t>(in)];
      if (last_read[h] == idx) drop(h);
    }
    if (!is_read[idx] && last_read[idx] != N) drop(idx);   // nothing reads it
  }

  std::vector<std::vector<double>> results;
  results.reserve(g.outputs.size());
  for (ValueId oid : g.outputs) {
    results.push_back(*ptrs[static_cast<size_t>(oid)]);
  }
  for (auto& buf : scratch) pool.give(std::move(buf));
  return results;
}

}  // namespace

bool is_known_input(const InputSpec& in) {
  return !in.is_minibatch_index && in.name.rfind("__", 0) != 0 &&
         static_cast<int64_t>(in.default_values.size()) == shape_numel(in.shape);
}

void fold_constants(IRGraph& g) {
  const size_t N = g.nodes.size();
  if (N == 0) return;

  std::unordered_map<ValueId, const std::vector<double>*> static_bind;
  for (const auto& inp : g.inputs) {
    if (inp.value_id >= 0 && static_cast<size_t>(inp.value_id) < N && is_known_input(inp)) {
      static_bind[inp.value_id] = &inp.default_values;
    }
  }

  std::vector<bool> is_const(N, false);
  bool any_foldable = false;
  for (size_t i = 0; i < N; ++i) {
    const IRNode& n = g.nodes[i];
    if ((n.op == OpKind::Scan || n.op == OpKind::ScanBwd) && n.scan_sub && n.scan_sub->graph) {
      fold_constants(*n.scan_sub->graph);
    }
    if (n.op == OpKind::Const) {
      is_const[i] = true;
      continue;
    }
    if (n.op == OpKind::Input) {
      if (static_bind.count(n.id) > 0) is_const[i] = true;
      continue;
    }
    if (n.op == OpKind::Param || n.op == OpKind::Scan || n.op == OpKind::ScanBwd) {
      continue;
    }
    if (shape_numel(n.shape) > 32000000) continue;
    // One number spread over an array is cheaper to fill in when it is read
    // than to keep: a program with 50,000 of them over 21,600 rays would hold
    // 9 GB of copies of single numbers.
    if (n.op == OpKind::Broadcast && shape_numel(n.shape) >= 4096 &&
        shape_numel(g.nodes[static_cast<size_t>(n.inputs[0])].shape) == 1) {
      continue;
    }
    bool all_c = true;
    for (ValueId in_id : n.inputs) {
      if (!is_const[static_cast<size_t>(in_id)]) {
        all_c = false;
        break;
      }
    }
    if (all_c) {
      is_const[i] = true;
      any_foldable = true;
    }
  }
  if (!any_foldable) return;

  // Identify frontier constant nodes (derived constant/data expressions consumed by live ops)
  std::vector<bool> is_frontier(N, false);
  for (ValueId oid : g.outputs) {
    if (oid >= 0 && static_cast<size_t>(oid) < N) {
      size_t oi = static_cast<size_t>(oid);
      if (is_const[oi] && g.nodes[oi].op != OpKind::Const && g.nodes[oi].op != OpKind::Input) {
        is_frontier[oi] = true;
      }
    }
  }
  for (size_t j = 0; j < N; ++j) {
    if (is_const[j]) continue;
    for (ValueId in_id : g.nodes[j].inputs) {
      size_t ii = static_cast<size_t>(in_id);
      if (is_const[ii] && g.nodes[ii].op != OpKind::Const && g.nodes[ii].op != OpKind::Input) {
        is_frontier[ii] = true;
      }
    }
  }

  // Mark backwards from frontier nodes so only live constant subgraphs are evaluated
  std::vector<bool> needed(N, false);
  bool any_frontier = false;
  for (size_t i = N; i-- > 0;) {
    if (is_frontier[i]) {
      needed[i] = true;
      any_frontier = true;
    }
    if (needed[i]) {
      for (ValueId in_id : g.nodes[i].inputs) {
        needed[static_cast<size_t>(in_id)] = true;
      }
    }
  }
  if (!any_frontier) return;

  // Track root scratch-buffer owners across Reshape/StopGrad aliases for safe early reclamation
  std::vector<size_t> owner(N, N);
  for (size_t i = 0; i < N; ++i) {
    if (!needed[i]) continue;
    const IRNode& n = g.nodes[i];
    if (n.op == OpKind::Const || n.op == OpKind::Input) {
      owner[i] = N;
    } else if (n.op == OpKind::Reshape || n.op == OpKind::StopGrad) {
      owner[i] = owner[static_cast<size_t>(n.inputs[0])];
    } else {
      owner[i] = i;
    }
  }
  std::vector<bool> keep_owner(N + 1, false);
  for (size_t i = 0; i < N; ++i) {
    if (is_frontier[i]) keep_owner[owner[i]] = true;
  }
  std::vector<int> rem_owner_uses(N + 1, 0);
  for (size_t j = 0; j < N; ++j) {
    if (!needed[j]) continue;
    const OpKind op = g.nodes[j].op;
    if (op == OpKind::Const || op == OpKind::Input || op == OpKind::Reshape ||
        op == OpKind::StopGrad) {
      continue;
    }
    for (ValueId in_id : g.nodes[j].inputs) {
      ++rem_owner_uses[owner[static_cast<size_t>(in_id)]];
    }
  }

  std::vector<std::vector<double>> scratch(N);
  std::vector<const std::vector<double>*> ptrs(N, nullptr);

  for (size_t i = 0; i < N; ++i) {
    if (!needed[i]) continue;
    eval_single_node(g, g.nodes[i], ptrs, static_bind, scratch[i], ptrs[i]);
    const OpKind op = g.nodes[i].op;
    if (op != OpKind::Const && op != OpKind::Input && op != OpKind::Reshape &&
        op != OpKind::StopGrad) {
      for (ValueId in_id : g.nodes[i].inputs) {
        size_t ow = owner[static_cast<size_t>(in_id)];
        if (ow < N && --rem_owner_uses[ow] == 0 && !keep_owner[ow]) {
          std::vector<double>().swap(scratch[ow]);
        }
      }
    }
  }

  // Materialize all frontier constant vectors before mutating any node in place
  std::vector<std::vector<double>> frontier_vals(N);
  for (size_t i = 0; i < N; ++i) {
    if (!is_frontier[i]) continue;
    frontier_vals[i] = *ptrs[i];
  }

  for (size_t i = 0; i < N; ++i) {
    if (!is_frontier[i]) continue;
    IRNode& fn = g.nodes[i];
    fn.op = OpKind::Const;
    fn.inputs.clear();
    fn.const_data = std::move(frontier_vals[i]);
  }
}

namespace {

struct ScanChecks {
  std::map<size_t, ScanChecks> inside;   // by the node that is the recurrence
  std::vector<size_t> settled;           // nodes whose subscripts were checked
};

// Evaluates what can be known of `g` from `bindings`, as far as its subscripts
// need it, checks those and returns which nodes they are on. What a recurrence
// carries may not be known; what each step computes from its number is.
ScanChecks check_known(const IRGraph& g,
                       const std::unordered_map<ValueId, const std::vector<double>*>& bindings) {
  ScanChecks out;
  const size_t N = g.nodes.size();
  std::vector<char> needed(N, 0);
  for (size_t i = N; i-- > 0;) {
    const IRNode& n = g.nodes[i];
    if (computes_subscript(n)) needed[i] = 1;
    if (!needed[i]) continue;
    for (ValueId in : n.inputs) needed[static_cast<size_t>(in)] = 1;
  }
  std::vector<std::vector<double>> scratch(N);
  std::vector<const std::vector<double>*> ptrs(N, nullptr);
  for (size_t i = 0; i < N; ++i) {
    if (!needed[i]) continue;
    const IRNode& n = g.nodes[i];
    if (n.op == OpKind::Input || n.op == OpKind::Param) {
      auto it = bindings.find(static_cast<ValueId>(i));
      if (it != bindings.end()) ptrs[i] = it->second;
    } else {
      bool known = true;
      for (ValueId in : n.inputs) known = known && ptrs[static_cast<size_t>(in)];
      if (known) {
        if (writes_every_element(n.op)) scratch[i].resize(static_cast<size_t>(shape_numel(n.shape)));
        CheckSubscripts off(false);
        eval_single_node(g, n, ptrs, bindings, scratch[i], ptrs[i]);
      }
      if (n.op == OpKind::Scan && computes_subscript(n)) {
        const ScanSubgraph& sub = *n.scan_sub;
        std::vector<ValueId> ids = sub.seq_in;
        ids.insert(ids.end(), sub.cap_in.begin(), sub.cap_in.end());
        const size_t M = sub.seq_in.size();
        std::vector<double> window;            // what the step reads, once the run is known
        if (known) window = *ptrs[static_cast<size_t>(n.inputs[0])];
        for (int64_t s = 0; s < n.scan_steps; ++s) {
          std::vector<std::vector<double>> rows(M);
          std::unordered_map<ValueId, const std::vector<double>*> step;
          if (known) step[sub.carry_in] = &window;
          for (size_t k = 0; k < ids.size(); ++k) {
            const std::vector<double>* v = ptrs[static_cast<size_t>(n.inputs[1 + k])];
            if (!v) continue;
            if (k < M) {
              const auto len = static_cast<ptrdiff_t>(shape_numel(sub.graph->node(ids[k]).shape));
              rows[k].assign(v->begin() + s * len, v->begin() + (s + 1) * len);
              v = &rows[k];
            }
            step[ids[k]] = v;
          }
          out.inside[i] = check_known(*sub.graph, step);
          if (known) {
            const auto D = static_cast<ptrdiff_t>(n.scan_carry_dim);
            window.erase(window.begin(), window.begin() + D);
            window.insert(window.end(), ptrs[i]->begin() + s * D, ptrs[i]->begin() + (s + 1) * D);
          }
        }
      }
    }
    if (ptrs[i] && !n.subscripts.empty()) {
      require_in_axis(n, *ptrs[i]);
      out.settled.push_back(i);
    }
  }
  return out;
}

void clear_settled(IRGraph& g, const ScanChecks& done) {
  for (size_t i : done.settled) g.nodes[i].subscripts.clear();
  for (const auto& [i, inner] : done.inside) clear_settled(*g.nodes[i].scan_sub->graph, inner);
}

}  // namespace

void settle_known_subscripts(IRGraph& g, bool data_may_change) {
  std::unordered_map<ValueId, const std::vector<double>*> known;
  for (const auto& in : g.inputs) {
    if (!data_may_change && is_known_input(in)) known[in.value_id] = &in.default_values;
  }
  clear_settled(g, check_known(g, known));
}

void check_subscripts(const IRGraph& g, const ExecutionInputs& in) {
  CheckSubscripts on(true);
  // a minibatch is asked about whole passes, not only the rows it starts with
  int64_t passes = 1;
  for (const auto& s : g.inputs) {
    const int64_t B = shape_numel(s.shape);
    if (s.is_minibatch_index && B > 0) passes = std::max(passes, (s.dataset_rows + B - 1) / B);
  }
  ExecutionInputs at = in;
  for (int64_t k = 0; k < passes; ++k) {
    for (const auto& s : g.inputs) {
      if (!s.is_minibatch_index) continue;
      std::vector<double> rows(s.default_values.size());
      for (size_t j = 0; j < rows.size(); ++j) {
        rows[j] = static_cast<double>((k * static_cast<int64_t>(rows.size()) +
                                       static_cast<int64_t>(j)) % s.dataset_rows);
      }
      at.inputs[s.name] = std::move(rows);
    }
    (void)execute_ir_cpu(g, at);
  }
}

void set_cpu_parallel(bool on) { g_cpu_parallel = on; }
void set_cpu_free_early(bool on) { g_cpu_free_early = on; }

std::vector<std::vector<double>> execute_ir_cpu(const IRGraph& g, const ExecutionInputs& in) {
  std::unordered_map<ValueId, const std::vector<double>*> bindings;
  if (!in.params.empty() && in.params.size() != g.params.size()) {
    throw std::runtime_error("execute_ir_cpu: param count mismatch");
  }
  for (size_t i = 0; i < g.params.size(); ++i) {
    bindings[g.params[i].value_id] =
        in.params.empty() ? &g.params[i].init_values : &in.params[i];
  }
  for (const auto& inp : g.inputs) {
    auto it = in.inputs.find(inp.name);
    bindings[inp.value_id] = (it != in.inputs.end()) ? &it->second : &inp.default_values;
  }
  return eval_graph_internal(g, bindings);
}

}  // namespace sel2metal
