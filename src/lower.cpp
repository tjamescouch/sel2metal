#include "lower.hpp"
#include "autodiff.hpp"
#include "data_loader.hpp"
#include "exec_cpu.hpp"
#include "subscripts.hpp"
#include "ir_ops.hpp"
#include "rng_split.hpp"
#include "parser.hpp"
#include "prelude.hpp"
#include "printer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <variant>

namespace sel2metal {

namespace {

constexpr double kPi = 3.14159265358979323846;

// ------------------------------------------------------------------ Gauss-Legendre quadrature

void gauss_legendre(int n, std::vector<double>& nodes, std::vector<double>& weights) {
  if (n < 1) throw RefuseError("Gauss-Legendre quadrature needs at least 1 point");
  nodes.assign(static_cast<size_t>(n), 0.0);
  weights.assign(static_cast<size_t>(n), 0.0);
  int m = (n + 1) / 2;
  for (int i = 0; i < m; ++i) {
    double z = std::cos(kPi * (static_cast<double>(i) + 0.75) / (static_cast<double>(n) + 0.5));
    double pp = 0.0;
    for (int it = 0; it < 64; ++it) {
      double p1 = 1.0;
      double p2 = 0.0;
      for (int j = 1; j <= n; ++j) {
        double p3 = p2;
        p2 = p1;
        p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / static_cast<double>(j);
      }
      pp = static_cast<double>(n) * (z * p1 - p2) / (z * z - 1.0);
      double z1 = z;
      z = z1 - p1 / pp;
      if (std::abs(z - z1) <= 1e-15) break;
    }
    nodes[static_cast<size_t>(i)] = -z;
    nodes[static_cast<size_t>(n - 1 - i)] = z;
    double w = 2.0 / ((1.0 - z * z) * pp * pp);
    weights[static_cast<size_t>(i)] = w;
    weights[static_cast<size_t>(n - 1 - i)] = w;
  }
}

// ------------------------------------------------------------------ Deterministic Glorot init

std::vector<double> make_param_init(const Shape& s, const std::string& kind, uint64_t seed) {
  size_t n = static_cast<size_t>(shape_numel(s));
  std::vector<double> out(n, 0.0);
  if (kind == "zero") return out;
  std::mt19937_64 rng(seed);
  if (kind == "glorot") {
    // sel's rule (values.py, Slot.initial): normal / sqrt(last dimension) for
    // a matrix or larger, zeros for a vector. The numbers are not sel's (its
    // generator is JAX's), the distribution is.
    if (s.size() < 2) return out;
    std::normal_distribution<double> dist(0.0, 1.0 / std::sqrt(static_cast<double>(s.back())));
    for (size_t i = 0; i < n; ++i) out[i] = dist(rng);
  } else {
    std::normal_distribution<double> dist(0.0, 0.1);
    for (size_t i = 0; i < n; ++i) out[i] = dist(rng);
  }
  return out;
}

// Chebyshev-Gauss DCT-II projection of sampled nodal values along axis 0
void cheb_dct_axis0(std::vector<double>& arr, const Shape& shape, int axis) {
  int rank = static_cast<int>(shape.size());
  int64_t outer = 1, n = shape[static_cast<size_t>(axis)], inner = 1;
  for (int i = 0; i < axis; ++i) outer *= shape[static_cast<size_t>(i)];
  for (int i = axis + 1; i < rank; ++i) inner *= shape[static_cast<size_t>(i)];

  std::vector<double> C(static_cast<size_t>(n * n), 0.0);
  for (int64_t j = 0; j < n; ++j) {
    for (int64_t k = 0; k < n; ++k) {
      C[static_cast<size_t>(j * n + k)] =
          std::cos(kPi * static_cast<double>(j) * (static_cast<double>(k) + 0.5) /
                   static_cast<double>(n));
    }
  }

  std::vector<double> out(arr.size(), 0.0);
  double scale = 2.0 / static_cast<double>(n);
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t in = 0; in < inner; ++in) {
      for (int64_t j = 0; j < n; ++j) {
        double acc = 0.0;
        for (int64_t k = 0; k < n; ++k) {
          acc += C[static_cast<size_t>(j * n + k)] *
                 arr[static_cast<size_t>((o * n + k) * inner + in)];
        }
        double c = scale * acc;
        if (j == 0) c *= 0.5;
        out[static_cast<size_t>((o * n + j) * inner + in)] = c;
      }
    }
  }
  arr = std::move(out);
}

// ------------------------------------------------------------------ Batch-axis registry

struct BatchAxisInfo {
  int id = 0;
  std::string debug_name;
  int64_t size = 1;
};

struct AxisRegistry {
  std::vector<BatchAxisInfo> axes;

  int create(const std::string& name, int64_t sz) {
    int id = static_cast<int>(axes.size());
    axes.push_back(BatchAxisInfo{id, name, sz});
    return id;
  }

  int64_t size(int id) const { return axes.at(static_cast<size_t>(id)).size; }
};

struct BatchedTensor {
  ValueId val = -1;
  std::vector<int> batch_axes;
  std::optional<double> scalar_const;
  std::optional<std::vector<double>> host_const;
  int pure_axis_id = -1;
  int64_t pure_axis_offset = 0;

  Shape full_shape(const IRGraph& g) const { return g.node(val).shape; }

  Shape item_shape(const IRGraph& g) const {
    const Shape& fs = g.node(val).shape;
    if (batch_axes.size() > fs.size()) {
      throw std::runtime_error("BatchedTensor: batch_axes exceeds IR tensor rank");
    }
    return Shape(fs.begin() + static_cast<ptrdiff_t>(batch_axes.size()), fs.end());
  }
};

BatchedTensor align_batch_axes(IRGraph& g, const BatchedTensor& t,
                               const std::vector<int>& target_batch, const AxisRegistry& reg) {
  if (t.batch_axes == target_batch) return t;
  const Shape item = t.item_shape(g);

  std::vector<int> present_in_target;
  for (int a : target_batch) {
    if (std::find(t.batch_axes.begin(), t.batch_axes.end(), a) != t.batch_axes.end()) {
      present_in_target.push_back(a);
    }
  }
  if (present_in_target.size() != t.batch_axes.size()) {
    throw std::runtime_error("align_batch_axes: target_batch missing an existing batch axis");
  }

  ValueId cur = t.val;
  if (present_in_target != t.batch_axes) {
    std::vector<int> perm;
    for (int a : present_in_target) {
      auto it = std::find(t.batch_axes.begin(), t.batch_axes.end(), a);
      perm.push_back(static_cast<int>(it - t.batch_axes.begin()));
    }
    for (size_t k = 0; k < item.size(); ++k) {
      perm.push_back(static_cast<int>(t.batch_axes.size() + k));
    }
    cur = ir_permute(g, cur, perm);
  }

  Shape reshaped;
  Shape bcast_target;
  for (int a : target_batch) {
    bool has = std::find(present_in_target.begin(), present_in_target.end(), a) !=
               present_in_target.end();
    reshaped.push_back(has ? reg.size(a) : 1);
    bcast_target.push_back(reg.size(a));
  }
  for (int64_t d : item) {
    reshaped.push_back(d);
    bcast_target.push_back(d);
  }
  cur = ir_reshape(g, cur, reshaped);
  cur = ir_broadcast(g, cur, bcast_target);

  BatchedTensor out;
  out.val = cur;
  out.batch_axes = target_batch;
  return out;
}

std::vector<int> union_batch_axes(const std::vector<int>& a, const std::vector<int>& b) {
  std::vector<int> out = a;
  for (int x : b) {
    if (std::find(out.begin(), out.end(), x) == out.end()) out.push_back(x);
  }
  return out;
}

int64_t batch_axes_numel(const std::vector<int>& b, const AxisRegistry& reg) {
  int64_t n = 1;
  for (int ax : b) n *= std::max<int64_t>(1, reg.size(ax));
  return n;
}

// Preserves the batch-axis layout of the larger batched operand so broadcasting a small
// mask/bias (e.g. `M[i, j] - q[h, i] . k[h, j]` or `alibi[h, i, j] - q[h, i] . k[h, j]`)
// onto a 4D attention tensor never triggers a giant 4D Permute.
std::vector<int> preferred_batch_union(const std::vector<int>& a, const std::vector<int>& b,
                                       const AxisRegistry& reg) {
  if (batch_axes_numel(b, reg) > batch_axes_numel(a, reg)) {
    return union_batch_axes(b, a);
  }
  return union_batch_axes(a, b);
}

bool axes_disjoint(const std::vector<int>& a, const std::vector<int>& b) {
  for (int x : a) {
    if (std::find(b.begin(), b.end(), x) != b.end()) return false;
  }
  return true;
}

Shape broadcast_item_shapes(const Shape& a, const Shape& b) {
  size_t r = std::max(a.size(), b.size());
  Shape out(r, 1);
  for (size_t i = 0; i < r; ++i) {
    int64_t da = (i < r - a.size()) ? 1 : a[i - (r - a.size())];
    int64_t db = (i < r - b.size()) ? 1 : b[i - (r - b.size())];
    if (da != db && da != 1 && db != 1) {
      throw RefuseError("incompatible tensor shapes for broadcasting: " + format_shape(a) +
                        " vs " + format_shape(b));
    }
    out[i] = std::max(da, db);
  }
  return out;
}

BatchedTensor broadcast_item_to(IRGraph& g, const BatchedTensor& t, const Shape& target_item,
                                const AxisRegistry& reg) {
  Shape cur_item = t.item_shape(g);
  if (cur_item == target_item) return t;
  Shape batch_prefix;
  for (int a : t.batch_axes) batch_prefix.push_back(reg.size(a));

  Shape padded = batch_prefix;
  size_t diff = target_item.size() - cur_item.size();
  for (size_t i = 0; i < diff; ++i) padded.push_back(1);
  for (int64_t d : cur_item) padded.push_back(d);

  Shape full_target = batch_prefix;
  for (int64_t d : target_item) full_target.push_back(d);

  BatchedTensor out;
  out.val = ir_broadcast(g, ir_reshape(g, t.val, padded), full_target);
  out.batch_axes = t.batch_axes;
  return out;
}

std::pair<BatchedTensor, BatchedTensor> align_pair(IRGraph& g, const BatchedTensor& a,
                                                   const BatchedTensor& b,
                                                   const AxisRegistry& reg) {
  std::vector<int> ub = preferred_batch_union(a.batch_axes, b.batch_axes, reg);
  BatchedTensor aa = align_batch_axes(g, a, ub, reg);
  BatchedTensor bb = align_batch_axes(g, b, ub, reg);
  Shape target_item = broadcast_item_shapes(aa.item_shape(g), bb.item_shape(g));
  return {broadcast_item_to(g, aa, target_item, reg),
          broadcast_item_to(g, bb, target_item, reg)};
}

// ------------------------------------------------------------------ Lowering Values & Env

struct ProbeRecord {
  std::string name;
  int64_t lo = 0;
  std::optional<int64_t> hi;

  void record(int64_t axis_len, int64_t offset) {
    lo = std::max(lo, -offset);
    int64_t cand_hi = axis_len - offset;
    hi = hi.has_value() ? std::min(*hi, cand_hi) : cand_hi;
  }
};

struct ProbeVal {
  std::shared_ptr<ProbeRecord> rec;
  int64_t offset = 0;
};

struct SlotDef {
  std::string name;
  std::optional<Shape> shape;
  std::optional<Shape> fallback;
  double lo = -std::numeric_limits<double>::infinity();
  double hi = std::numeric_limits<double>::infinity();
  std::string init_kind = "zero";
  uint64_t init_seed = 0;
  bool is_module_slot = false;
  bool is_noise_probe = false; // for bare `E[z ~ N]` shape inference without Param creation
  std::optional<std::vector<double>> explicit_start;
  std::optional<std::vector<double>> init_opt_m;
  std::optional<std::vector<double>> init_opt_v;
  std::optional<std::vector<double>> solved_values; // populated after a selection solves this slot
  ChebFuncMeta cheb_meta;
};

struct UninitVal {
  std::shared_ptr<SlotDef> slot;
};

struct PoisonVal {};

struct RangeVal {
  double lo_f = 0.0;
  double hi_f = 0.0;
  int64_t lo = 0;
  int64_t hi = 0;
  bool is_int = true;
};

struct StringVal {
  std::string value;
};

struct CorpusVal {
  std::shared_ptr<CorpusData> corpus;
};

struct DataSetVal {
  std::vector<TensorData> columns;
  int64_t num_rows = 0;
};

struct WindowSetVal {
  std::shared_ptr<std::vector<double>> tokens;
  int64_t start_offset = 0;
  int64_t total_len = 0; // slice length in `tokens`; num_rows = total_len - width
  int64_t width = 1;
  int64_t num_rows() const { return total_len - width; }
};

struct DiscreteDistVal {
  BatchedTensor probs;     // item_shape = [N]
  BatchedTensor log_probs; // item_shape = [N], exact log-softmax
  int64_t lo = 0;
};

struct NormalFamilyVal {};
struct UniformFamilyVal {};

struct NormalDistVal {
  BatchedTensor mu;
  BatchedTensor sigma;
};

struct UniformDistVal {
  BatchedTensor lo;
  BatchedTensor hi;
};

struct LVal;

struct LogDensityVal {
  std::shared_ptr<LVal> dist;
};

struct RecViewVal {
  std::string name;
  std::string time_var;
  int64_t max_lag = 1;
  Shape item_shape;
  std::vector<int> rec_batch_axes;
  ValueId carry_in = -1; // [K, total_carry_dim]
  int64_t col_offset = 0;
  int64_t col_len = 0;
};

struct LEnv;
using LEnvPtr = std::shared_ptr<LEnv>;

struct SelectionVal {
  EBinder binder;
  LEnvPtr env;
  std::string label;
  std::vector<SDef> where_defs;
};

struct IteratedSelectionVal {
  std::string name;
  std::vector<SDef> defs;
  LEnvPtr env;
};

struct BuiltinFn {
  std::string name;
};

struct ClosureFn {
  std::vector<std::string> params;
  std::optional<std::vector<IndexItem>> index;
  ExprPtr body;
  LEnvPtr env;
  std::string name;
};

struct ModuleCtorFn {
  SModule stmt;
  LEnvPtr env;
  std::shared_ptr<int> counter = std::make_shared<int>(0);
};

struct FnVal;

struct ModuleInstFn {
  std::string inst_name;
  std::vector<std::shared_ptr<SlotDef>> slots;
  std::shared_ptr<FnVal> inner;
};

struct ComposeFn {
  std::vector<std::shared_ptr<FnVal>> parts;
};

struct FanOutFn {
  std::shared_ptr<FnVal> left;
  std::shared_ptr<FnVal> right;
};

struct ParFn {
  std::vector<std::shared_ptr<FnVal>> branches;
};

struct MappedFn {
  std::shared_ptr<FnVal> inner;
};

struct DerivFn {
  std::shared_ptr<FnVal> inner;
};

struct ChebFnVal {
  std::string name;
  std::shared_ptr<SlotDef> slot; // used while selecting
  std::optional<TensorData> fixed_coeffs; // used once published
  std::vector<std::pair<double, double>> domains;
  Shape grid_ns;
  int out_dim = 0; // 0 for scalar R, k > 0 for R[k]
};

struct FnArithFn {
  std::string op; // "neg", "+", "-", "*", "/"
  std::shared_ptr<FnVal> fn_a;
  std::shared_ptr<FnVal> fn_b; // optional for binary fn op fn
  double scalar = 1.0;         // used when fn_b == nullptr
  bool scalar_on_left = false;
};

struct FnVal {
  using Variant = std::variant<BuiltinFn, ClosureFn, ModuleCtorFn, ModuleInstFn, ComposeFn,
                               FanOutFn, ParFn, MappedFn, DerivFn, ChebFnVal, FnArithFn>;
  Variant v;
  explicit FnVal(Variant var) : v(std::move(var)) {}
};

struct TupleVal {
  std::vector<LVal> items;
};

struct SlotRefVal {
  std::shared_ptr<SlotDef> slot;
};

struct LVal {
  using Variant =
      std::variant<BatchedTensor, ProbeVal, UninitVal, PoisonVal, RangeVal, StringVal, CorpusVal,
                   DataSetVal, WindowSetVal, DiscreteDistVal, NormalFamilyVal, UniformFamilyVal,
                   NormalDistVal, UniformDistVal, LogDensityVal, RecViewVal, SelectionVal,
                   IteratedSelectionVal, std::shared_ptr<FnVal>, TupleVal, SlotRefVal>;
  Variant v;
  LVal() : v(PoisonVal{}) {}
  template <typename T>
  LVal(T x) : v(std::move(x)) {}
};

struct ThunkEntry {
  std::function<LVal()> compute;
  bool running = false;
  std::optional<LVal> plain_cached = std::nullopt;
  IRGraph* cached_graph = nullptr;
  uint64_t cached_epoch = 0;
  size_t cached_min_nodes = 0;
  std::optional<LVal> graph_cached = std::nullopt;
  // The body of a plain definition (`u = ...`, `u[k: 0..4] = ...`), kept so
  // that a subscript can be asked whether it is a whole number.
  ExprPtr def_body = nullptr;
  explicit ThunkEntry(std::function<LVal()> fn) : compute(std::move(fn)) {}
};

static thread_local IRGraph* g_current_env_graph = nullptr;

struct LEnv;
// Every environment made while a Lowerer is alive. A definition's thunk holds
// the environment it was written in and that environment holds the thunk, so
// none of them would ever be freed: the Lowerer empties them all when it goes.
static thread_local std::vector<std::weak_ptr<LEnv>>* g_env_registry = nullptr;

struct LEnv : public std::enable_shared_from_this<LEnv> {
  std::unordered_map<std::string, LVal> vars;
  std::unordered_map<std::string, std::shared_ptr<ThunkEntry>> thunks;
  LEnvPtr parent;
  IRGraph* created_graph = g_current_env_graph;

  // A function's arguments are nodes of the graph the call was made in. A
  // selection or a function that the call returns outlives that graph, so how
  // to work each argument out again is kept too, for the graphs after it.
  std::unordered_map<std::string, std::shared_ptr<ThunkEntry>> arg_sources;
  uint64_t args_epoch = 0;    // the graph the values in `vars` belong to
  size_t args_rewinds = 0;    // and how often it had been cut back by then

  LEnvPtr child() {
    auto c = std::make_shared<LEnv>();
    c->parent = shared_from_this();
    c->created_graph = g_current_env_graph;
    if (g_env_registry) g_env_registry->push_back(c);
    return c;
  }

  bool has(const std::string& name) const {
    if (vars.count(name) || thunks.count(name)) return true;
    return parent ? parent->has(name) : false;
  }
};

// ------------------------------------------------------------------ AST helpers

std::set<std::string> binder_bound_names(const EBinder& b) {
  std::set<std::string> out;
  for (const auto& bp : b.binds) {
    std::visit(
        [&](const auto& node) {
          using T = std::decay_t<decltype(node)>;
          if constexpr (std::is_same_v<T, BindVar> || std::is_same_v<T, BindType> ||
                        std::is_same_v<T, BindIn> || std::is_same_v<T, BindRel>) {
            out.insert(node.name);
          } else if constexpr (std::is_same_v<T, BindDraw>) {
            for (const auto& nm : node.names) out.insert(nm);
          }
        },
        bp->v);
  }
  return out;
}

void walk_expr(const ExprPtr& e, const std::function<void(const ExprPtr&)>& fn) {
  if (!e) return;
  fn(e);
  std::visit(
      [&](const auto& n) {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, ETup> || std::is_same_v<T, EVec>) {
          for (const auto& it : n.items) walk_expr(it, fn);
        } else if constexpr (std::is_same_v<T, ENorm> || std::is_same_v<T, ENeg> ||
                             std::is_same_v<T, ENot> || std::is_same_v<T, EDeriv>) {
          walk_expr(n.expr, fn);
        } else if constexpr (std::is_same_v<T, EBinOp>) {
          walk_expr(n.left, fn);
          walk_expr(n.right, fn);
        } else if constexpr (std::is_same_v<T, EApp>) {
          walk_expr(n.fn, fn);
          walk_expr(n.arg, fn);
        } else if constexpr (std::is_same_v<T, ECall>) {
          walk_expr(n.fn, fn);
          for (const auto& a : n.args) walk_expr(a, fn);
        } else if constexpr (std::is_same_v<T, EIndex>) {
          walk_expr(n.base, fn);
          for (const auto& a : n.args) walk_expr(a, fn);
        } else if constexpr (std::is_same_v<T, ELambda>) {
          walk_expr(n.body, fn);
        } else if constexpr (std::is_same_v<T, EBinder>) {
          for (const auto& b : n.binds) {
            std::visit(
                [&](const auto& bn) {
                  using BT = std::decay_t<decltype(bn)>;
                  if constexpr (std::is_same_v<BT, BindIn>) walk_expr(bn.domain, fn);
                  else if constexpr (std::is_same_v<BT, BindRel>) walk_expr(bn.expr, fn);
                  else if constexpr (std::is_same_v<BT, BindDraw>) walk_expr(bn.dist, fn);
                },
                b->v);
          }
          if (n.temp) walk_expr(n.temp, fn);
          walk_expr(n.body, fn);
          for (const auto& c : n.constraints) walk_expr(c, fn);
        }
      },
      e->v);
}

// Collects free names inside `e` (excluding binder-bound and lambda-bound names)
std::set<std::string> expr_free_names(const ExprPtr& e) {
  std::set<std::string> out;
  std::function<void(const ExprPtr&, std::set<std::string>)> rec =
      [&](const ExprPtr& cur, std::set<std::string> bound) {
        if (!cur) return;
        std::visit(
            [&](const auto& n) {
              using T = std::decay_t<decltype(n)>;
              if constexpr (std::is_same_v<T, EName>) {
                if (!bound.count(n.id)) out.insert(n.id);
              } else if constexpr (std::is_same_v<T, ETup> || std::is_same_v<T, EVec>) {
                for (const auto& it : n.items) rec(it, bound);
              } else if constexpr (std::is_same_v<T, ENorm> || std::is_same_v<T, ENeg> ||
                                   std::is_same_v<T, ENot> || std::is_same_v<T, EDeriv>) {
                rec(n.expr, bound);
              } else if constexpr (std::is_same_v<T, EBinOp>) {
                rec(n.left, bound);
                rec(n.right, bound);
              } else if constexpr (std::is_same_v<T, EApp>) {
                rec(n.fn, bound);
                rec(n.arg, bound);
              } else if constexpr (std::is_same_v<T, ECall>) {
                rec(n.fn, bound);
                for (const auto& a : n.args) rec(a, bound);
              } else if constexpr (std::is_same_v<T, EIndex>) {
                rec(n.base, bound);
                for (const auto& a : n.args) rec(a, bound);
              } else if constexpr (std::is_same_v<T, ELambda>) {
                for (const auto& p : n.params) bound.insert(p);
                rec(n.body, bound);
              } else if constexpr (std::is_same_v<T, EBinder>) {
                for (const auto& b : n.binds) {
                  std::visit(
                      [&](const auto& bn) {
                        using BT = std::decay_t<decltype(bn)>;
                        if constexpr (std::is_same_v<BT, BindIn>) rec(bn.domain, bound);
                        else if constexpr (std::is_same_v<BT, BindRel>) rec(bn.expr, bound);
                        else if constexpr (std::is_same_v<BT, BindDraw>) rec(bn.dist, bound);
                      },
                      b->v);
                }
                auto nb = binder_bound_names(n);
                bound.insert(nb.begin(), nb.end());
                if (n.temp) rec(n.temp, bound);
                rec(n.body, bound);
                for (const auto& c : n.constraints) rec(c, bound);
              }
            },
            cur->v);
      };
  rec(e, {});
  return out;
}

// Collects free names that appear inside `EIndex.args` (excluding binder/lambda bound names)
std::set<std::string> expr_index_names(const ExprPtr& e) {
  std::set<std::string> names;
  std::function<void(const ExprPtr&, std::set<std::string>, bool)> rec =
      [&](const ExprPtr& cur, std::set<std::string> bound, bool in_idx) {
        if (!cur) return;
        std::visit(
            [&](const auto& n) {
              using T = std::decay_t<decltype(n)>;
              if constexpr (std::is_same_v<T, EName>) {
                if (in_idx && !bound.count(n.id)) names.insert(n.id);
              } else if constexpr (std::is_same_v<T, ETup> || std::is_same_v<T, EVec>) {
                for (const auto& it : n.items) rec(it, bound, in_idx);
              } else if constexpr (std::is_same_v<T, ENorm> || std::is_same_v<T, ENeg> ||
                                   std::is_same_v<T, ENot> || std::is_same_v<T, EDeriv>) {
                rec(n.expr, bound, in_idx);
              } else if constexpr (std::is_same_v<T, EBinOp>) {
                rec(n.left, bound, in_idx);
                rec(n.right, bound, in_idx);
              } else if constexpr (std::is_same_v<T, EApp>) {
                rec(n.fn, bound, in_idx);
                rec(n.arg, bound, in_idx);
              } else if constexpr (std::is_same_v<T, ECall>) {
                rec(n.fn, bound, in_idx);
                for (const auto& a : n.args) rec(a, bound, in_idx);
              } else if constexpr (std::is_same_v<T, EIndex>) {
                rec(n.base, bound, in_idx);
                for (const auto& a : n.args) {
                  // Only bare index expressions like `A[i]`, `A[i+1]`, `A[2*j]` introduce free
                  // index variables (`x[t+1] = A x[t]` has `t` directly in `x[t+1]`!).
                  if (auto* nm = std::get_if<EName>(&a->v)) {
                    if (!bound.count(nm->id)) names.insert(nm->id);
                  } else {
                    rec(a, bound, true);
                  }
                }
              } else if constexpr (std::is_same_v<T, ELambda>) {
                for (const auto& p : n.params) bound.insert(p);
                rec(n.body, bound, in_idx);
              } else if constexpr (std::is_same_v<T, EBinder>) {
                auto nb = binder_bound_names(n);
                bound.insert(nb.begin(), nb.end());
                if (n.temp) rec(n.temp, bound, in_idx);
                rec(n.body, bound, in_idx);
                for (const auto& c : n.constraints) rec(c, bound, in_idx);
              }
            },
            cur->v);
      };
  rec(e, {}, false);
  return names;
}

// Stage-1 Einstein summation rewrite (exact match on bare index names `A[j]`)
std::set<std::string> expr_bare_index_names(const ExprPtr& e) {
  std::set<std::string> names;
  std::set<std::string> bound;
  walk_expr(e, [&](const ExprPtr& sub) {
    if (auto* ix = std::get_if<EIndex>(&sub->v)) {
      for (const auto& a : ix->args) {
        if (auto* nm = std::get_if<EName>(&a->v)) names.insert(nm->id);
      }
    } else if (auto* bd = std::get_if<EBinder>(&sub->v)) {
      auto bnames = binder_bound_names(*bd);
      bound.insert(bnames.begin(), bnames.end());
    }
  });
  for (const auto& b : bound) names.erase(b);
  return names;
}

ExprPtr rewrite_einstein(const ExprPtr& body, const std::set<std::string>& bound,
                         const LEnvPtr& env) {
  std::vector<std::pair<int, ExprPtr>> terms;
  std::function<void(const ExprPtr&, int)> split = [&](const ExprPtr& e, int sign) {
    if (auto* bo = std::get_if<EBinOp>(&e->v)) {
      if (bo->op == "+" || bo->op == "-") {
        split(bo->left, sign);
        split(bo->right, bo->op == "+" ? sign : -sign);
        return;
      }
    }
    terms.push_back({sign, e});
  };
  split(body, 1);

  bool changed = false;
  ExprPtr out = nullptr;
  for (auto& [sign, t] : terms) {
    std::vector<std::string> free_idx;
    for (const auto& nm : expr_bare_index_names(t)) {
      if (!bound.count(nm) && !env->has(nm)) free_idx.push_back(nm);
    }
    if (!free_idx.empty()) {
      changed = true;
      std::vector<BindPtr> binds;
      for (const auto& nm : free_idx) binds.push_back(make_bind(BindVar{nm}));
      t = make_expr(EBinder{"sum", std::move(binds), t, nullptr, {}, false});
    }
    if (!out) {
      out = (sign > 0) ? t : make_expr(ENeg{t});
    } else {
      out = make_expr(EBinOp{sign > 0 ? "+" : "-", out, t});
    }
  }
  return changed ? out : body;
}

std::optional<int64_t> lag_of_expr(const ExprPtr& arg, const std::string& t_name) {
  if (auto* bo = std::get_if<EBinOp>(&arg->v)) {
    if (bo->op == "-") {
      if (auto* ln = std::get_if<EName>(&bo->left->v)) {
        if (auto* rn = std::get_if<ENum>(&bo->right->v)) {
          if (ln->id == t_name) {
            bool digits =
                !rn->text.empty() && std::all_of(rn->text.begin(), rn->text.end(), ::isdigit);
            if (digits) return std::stoll(rn->text);
          }
        }
      }
    }
  }
  return std::nullopt;
}

bool is_poison(const LVal& v) { return std::holds_alternative<PoisonVal>(v.v); }
bool is_uninit(const LVal& v) { return std::holds_alternative<UninitVal>(v.v); }
bool is_probe(const LVal& v) { return std::holds_alternative<ProbeVal>(v.v); }

// ------------------------------------------------------------------ Lowerer Class

class Lowerer {
 public:
  const DataMap& ext_data;
  LowerOptions opts;

  IRGraph* g = nullptr;
  AxisRegistry axes;

  bool discovery = false;
  bool inferred = false;
  bool non_smooth_seen = false;
  int probe_depth = 0;
  int quad_override = 0;
  // which draw this is, in the order the program makes them: the noise is
  // the same on every run, and does not depend on what else the process ran
  uint64_t mc_draws = 0;
  // Selections met inside another expression. While `inner_sink` is set, each
  // one also writes its check (InnerSelectionCheck) into that target's graph.
  bool inner_selection_seen = false;
  CompiledTarget* inner_sink = nullptr;
  int batch_override = 0;
  int samples_override = 64;
  uint64_t param_seed_counter = 1001;
  uint64_t draw_seed_counter = 7001;

  // How many derivatives ('[x] f or f') enclose the expression being lowered.
  // A short recurrence met inside one is written out step by step, as plain
  // nodes, where it would otherwise be a Scan: the adjoint of a Scan is a
  // ScanBwd, which cannot be differentiated again, so a second derivative
  // through a recurrence (convection/rolls.sel's f2 = '[z] '[z] f0, with a
  // Chebyshev recurrence inside f0) was refused.
  int deriv_depth = 0;
  static constexpr int64_t kUnrollMaxSteps = 64;
  struct DerivScope {
    int& d;
    explicit DerivScope(int& depth) : d(depth) { ++d; }
    ~DerivScope() { --d; }
  };

  // The S outputs of a recurrence, [S, D], as S copies of its step graph in
  // the current graph. nullopt if the step reads an input this does not know.
  std::optional<ValueId> unroll_scan(const ScanSubgraph& sub, ValueId init_window,
                                     const std::vector<ValueId>& caps, int64_t K, int64_t S,
                                     int64_t D) {
    const IRGraph& sg = *sub.graph;
    if (sub.seq_in.size() != 1 || sub.cap_in.size() != caps.size()) return std::nullopt;
    std::vector<ValueId> fixed(sg.nodes.size(), -1);
    for (size_t c = 0; c < caps.size(); ++c) fixed[static_cast<size_t>(sub.cap_in[c])] = caps[c];
    for (const auto& n : sg.nodes) {
      if ((n.op == OpKind::Input || n.op == OpKind::Param) && n.id != sub.carry_in &&
          n.id != sub.seq_in[0] && fixed[static_cast<size_t>(n.id)] < 0) {
        return std::nullopt;
      }
    }
    ValueId window = init_window;
    std::vector<ValueId> rows;
    for (int64_t s = 0; s < S; ++s) {
      std::vector<ValueId> at = fixed;
      at[static_cast<size_t>(sub.carry_in)] = window;
      at[static_cast<size_t>(sub.seq_in[0])] = g->add_scalar(static_cast<double>(K + s));
      for (const auto& n : sg.nodes) {   // a subscript that is itself read from outside the step
        if (at[static_cast<size_t>(n.id)] < 0) continue;
        auto& to = g->node(at[static_cast<size_t>(n.id)]).subscripts;
        to.insert(to.end(), n.subscripts.begin(), n.subscripts.end());
      }
      for (const auto& n : sg.nodes) {
        if (at[static_cast<size_t>(n.id)] >= 0) continue;
        IRNode copy = n;
        for (ValueId& in : copy.inputs) in = at[static_cast<size_t>(in)];
        at[static_cast<size_t>(n.id)] = g->add_node(std::move(copy));
      }
      ValueId row = ir_reshape(*g, at[static_cast<size_t>(sub.step_out)], {1, D});
      rows.push_back(row);
      window = (K == 1) ? row : ir_concat(*g, {ir_slice(*g, window, 0, 1, K), row}, 0);
    }
    return ir_concat(*g, rows, 0);
  }

  std::unordered_map<std::string, ValueId> data_input_cache;
  std::unordered_map<SlotDef*, ValueId> slot_param_cache;
  std::vector<std::shared_ptr<SlotDef>> touched_slots;
  std::set<SlotDef*> uninit_slots;
  std::set<SlotDef*> active_decision_set; // slots currently being optimized by active selection

  // Published decision variables from solved selections (fallback-only, invisible to env->has()!)
  std::unordered_map<std::string, LVal> published_vars;

  // Map from Bind* -> probe SlotDef for bare `E[z ~ N]` shape inference
  std::unordered_map<const Bind*, std::shared_ptr<SlotDef>> mc_noise_slots;

  // Caches for loaded disk corpora / tables / images so multi-target files read disk once
  std::map<std::pair<std::string, std::string>, std::shared_ptr<CorpusData>> corpus_cache;
  std::unordered_map<std::string, TensorData> csv_cache;
  std::map<std::tuple<std::string, int, int, std::string>, std::pair<TensorData, TensorData>>
      img_cache;

  // Map from target name -> SStrategy
  std::unordered_map<std::string, SStrategy> strategies;

  // Side-table mapping cloned Expr* -> `where` definitions
  std::unordered_map<const Expr*, std::vector<SDef>> expr_where_map;

  std::vector<std::weak_ptr<LEnv>> envs_made;
  std::vector<std::weak_ptr<LEnv>>* outer_envs = nullptr;

  ~Lowerer() {
    g_env_registry = outer_envs;
    // take each environment's contents out before destroying them, so that a
    // thunk dying cannot reach back into a map that is being emptied
    std::vector<std::unordered_map<std::string, std::shared_ptr<ThunkEntry>>> thunks;
    std::vector<std::unordered_map<std::string, LVal>> vars;
    for (auto& w : envs_made) {
      if (auto e = w.lock()) {
        thunks.push_back(std::move(e->thunks));
        thunks.push_back(std::move(e->arg_sources));
        vars.push_back(std::move(e->vars));
        e->thunks.clear();
        e->arg_sources.clear();
        e->vars.clear();
      }
    }
    for (auto& t : thunks) {
      for (auto& kv : t) {
        if (kv.second) {
          kv.second->compute = nullptr;
          kv.second->plain_cached.reset();
          kv.second->graph_cached.reset();
        }
      }
    }
  }
  Lowerer(const Lowerer&) = delete;
  Lowerer& operator=(const Lowerer&) = delete;

  Lowerer(const DataMap& d, LowerOptions o) : ext_data(d), opts(std::move(o)) {
    outer_envs = g_env_registry;
    g_env_registry = &envs_made;
    param_seed_counter = 1001 + static_cast<uint64_t>(opts.seed) * 10007ULL;
    draw_seed_counter = 7001 + static_cast<uint64_t>(opts.seed) * 9973ULL;
  }

  uint64_t graph_epoch_counter = 0;
  uint64_t current_graph_epoch = 0;

  void reset_graph_context(IRGraph* new_g) {
    g = new_g;
    g_current_env_graph = new_g;
    current_graph_epoch = ++graph_epoch_counter;
    axes.axes.clear();
    data_input_cache.clear();
    slot_param_cache.clear();
    non_smooth_seen = false;
  }

  // Where each graph was cut back to by try_rewind_probe_nodes, oldest first.
  std::map<std::pair<IRGraph*, uint64_t>, std::vector<size_t>> rewinds;

  size_t rewinds_so_far() const {
    auto it = rewinds.find({g, current_graph_epoch});
    return it == rewinds.end() ? 0 : it->second.size();
  }

  // Whether an argument bound in `env` still names a node of the graph being
  // built. Functions and selections hold no nodes themselves.
  bool argument_is_current(const LEnv& env, const LVal& v) const {
    if (std::holds_alternative<std::shared_ptr<FnVal>>(v.v) ||
        std::holds_alternative<SelectionVal>(v.v) ||
        std::holds_alternative<IteratedSelectionVal>(v.v)) {
      return true;
    }
    if (env.args_epoch != current_graph_epoch) return false;
    if (env.created_graph != g) return outer_graph_for_capture != nullptr;
    auto it = rewinds.find({g, current_graph_epoch});
    if (it == rewinds.end()) return true;
    auto* bt = std::get_if<BatchedTensor>(&v.v);
    for (size_t k = env.args_rewinds; k < it->second.size(); ++k) {
      if (!bt || static_cast<size_t>(bt->val) >= it->second[k]) return false;
    }
    return true;
  }

  void try_rewind_probe_nodes(size_t saved_nodes) {
    for (size_t idx = saved_nodes; idx < g->nodes.size(); ++idx) {
      if (g->nodes[idx].op == OpKind::Param || g->nodes[idx].op == OpKind::Input) {
        return;
      }
    }
    for (auto it = slot_param_cache.begin(); it != slot_param_cache.end();) {
      if (it->second >= static_cast<ValueId>(saved_nodes)) {
        it = slot_param_cache.erase(it);
      } else {
        ++it;
      }
    }
    if (saved_nodes < g->nodes.size()) {
      rewinds[{g, current_graph_epoch}].push_back(saved_nodes);
    }
    g->nodes.resize(saved_nodes);
  }

  BatchedTensor make_scalar(double v) {
    BatchedTensor t;
    t.val = g->add_scalar(v);
    t.scalar_const = v;
    t.host_const = std::vector<double>{v};
    return t;
  }

  BatchedTensor make_const_tensor(const Shape& s, const std::vector<double>& vals) {
    BatchedTensor t;
    t.val = g->add_const(s, vals);
    if (s.empty() && vals.size() == 1) t.scalar_const = vals[0];
    t.host_const = vals;
    return t;
  }

  std::vector<double> extract_host_tensor(const BatchedTensor& bt, const std::string& ctx) {
    if (!bt.batch_axes.empty()) {
      throw RefuseError(ctx + ": cannot extract host constant from a batched tensor");
    }
    if (bt.host_const.has_value()) return *bt.host_const;
    const auto& n = g->node(bt.val);
    if (n.op == OpKind::Const) return n.const_data;
    // Evaluate concrete subgraph via CPU referee!
    IRGraph tmp = *g;
    tmp.outputs = {bt.val};
    prune_dead_nodes(tmp, {});
    settle_known_subscripts(tmp);
    ExecutionInputs in;
    auto outs = execute_ir_cpu(tmp, in);
    return outs[0];
  }

  int64_t eval_int_const(const ExprPtr& e, const LEnvPtr& env) {
    LVal v = coerce_value(eval(e, env));
    if (auto* bt = std::get_if<BatchedTensor>(&v.v)) {
      auto as_int = [&](double v) -> int64_t {
        if (!std::isfinite(v) || std::abs(v - std::round(v)) > 1e-12) {
          throw RefuseError("expected compile-time integer constant in '" + to_ascii(e) + "'");
        }
        return static_cast<int64_t>(std::llround(v));
      };
      if (bt->scalar_const.has_value()) return as_int(*bt->scalar_const);
      auto vals = extract_host_tensor(*bt, to_ascii(e));
      if (vals.size() == 1) return as_int(vals[0]);
    }
    throw RefuseError("expected compile-time integer constant in '" + to_ascii(e) + "'");
  }

  double eval_float_const(const ExprPtr& e, const LEnvPtr& env) {
    LVal v = coerce_value(eval(e, env));
    if (auto* bt = std::get_if<BatchedTensor>(&v.v)) {
      if (bt->scalar_const.has_value()) return *bt->scalar_const;
      auto vals = extract_host_tensor(*bt, to_ascii(e));
      if (vals.size() == 1) return vals[0];
    }
    throw RefuseError("expected compile-time scalar constant in '" + to_ascii(e) + "'");
  }

  Shape eval_shape_type(const TypePtr& tp, const LEnvPtr& env) {
    return std::visit(
        [&](const auto& tn) -> Shape {
          using T = std::decay_t<decltype(tn)>;
          if constexpr (std::is_same_v<T, TBase>) {
            if (tn.name != "R") {
              throw RefuseError("discrete or boolean decision type '" + tn.name +
                                "' is not supported on Metal continuous solvers");
            }
            if (!tn.shape.has_value()) return {};
            Shape s;
            for (const auto& de : *tn.shape) s.push_back(eval_int_const(de, env));
            return s;
          } else if constexpr (std::is_same_v<T, TShape>) {
            Shape s;
            for (const auto& de : tn.shape) s.push_back(eval_int_const(de, env));
            return s;
          } else {
            throw RefuseError("unsupported type annotation in selection binder");
          }
        },
        tp->v);
  }

  ValueId materialize_slot_in(IRGraph* target_g,
                              std::unordered_map<SlotDef*, ValueId>& cache,
                              const std::shared_ptr<SlotDef>& slot) {
    auto it = cache.find(slot.get());
    if (it != cache.end()) return it->second;

    if (!slot->shape.has_value()) {
      throw RefuseError("cannot infer the shape of '" + slot->name + "'; give it a type, e.g. @[" +
                        slot->name + ": R] or @[" + slot->name + ": [n]]");
    }

    // If this slot already has solved_values AND is NOT an active decision variable of the
    // current selection (e.g. evaluating `acc = E[...] (top(clf x) = y)` after `fit` trained `clf`),
    // emit its solved values as a Const tensor!
    if (!active_decision_set.count(slot.get()) && slot->solved_values.has_value()) {
      ValueId cid = target_g->add_const(*slot->shape, *slot->solved_values);
      cache[slot.get()] = cid;
      return cid;
    }

    IRNode n;
    n.op = OpKind::Param;
    n.name = slot->name;
    n.shape = *slot->shape;
    ValueId id = target_g->add_node(std::move(n));
    cache[slot.get()] = id;

    ParamSpec ps;
    ps.name = slot->name;
    ps.value_id = id;
    ps.shape = *slot->shape;
    ps.lower_bound = slot->lo;
    ps.upper_bound = slot->hi;
    ps.init_kind = slot->init_kind;
    ps.cheb_meta = slot->cheb_meta;
    if (slot->explicit_start.has_value()) {
      if (!discovery && probe_depth == 0 && slot->explicit_start->size() >= 65536) {
        ps.init_values = std::move(*slot->explicit_start);
        slot->explicit_start.reset();
      } else {
        ps.init_values = *slot->explicit_start;
      }
      ps.has_explicit_start = true;
    } else if (slot->solved_values.has_value()) {
      ps.init_values = *slot->solved_values;
      ps.has_explicit_start = true;
    } else {
      ps.init_values = make_param_init(*slot->shape, slot->init_kind, slot->init_seed);
    }
    if (slot->init_opt_m.has_value()) {
      if (!discovery && probe_depth == 0 && slot->init_opt_m->size() >= 65536) {
        ps.init_opt_m = std::move(*slot->init_opt_m);
        slot->init_opt_m.reset();
      } else {
        ps.init_opt_m = *slot->init_opt_m;
      }
    }
    if (slot->init_opt_v.has_value()) {
      if (!discovery && probe_depth == 0 && slot->init_opt_v->size() >= 65536) {
        ps.init_opt_v = std::move(*slot->init_opt_v);
        slot->init_opt_v.reset();
      } else {
        ps.init_opt_v = *slot->init_opt_v;
      }
    }
    if (ps.has_bounds()) {
      for (double& v : ps.init_values) {
        if (v < ps.lower_bound) v = ps.lower_bound;
        if (v > ps.upper_bound) v = ps.upper_bound;
      }
    }
    target_g->params.push_back(std::move(ps));
    return id;
  }

  ValueId materialize_slot(const std::shared_ptr<SlotDef>& slot) {
    if (outer_graph_for_capture && g != outer_graph_for_capture && outer_materialize_slot_fn) {
      ValueId outer_id = outer_materialize_slot_fn(slot);
      return capture_outer_value(outer_id);
    }
    return materialize_slot_in(g, slot_param_cache, slot);
  }

  LVal read_slot(const std::shared_ptr<SlotDef>& slot) {
    if (!slot->is_noise_probe) {
      if (std::find(touched_slots.begin(), touched_slots.end(), slot) == touched_slots.end()) {
        touched_slots.push_back(slot);
      }
    }
    if (!slot->shape.has_value()) {
      if (!discovery) {
        throw RefuseError("cannot infer the shape of '" + slot->name +
                          "'; give it a type, e.g. @[" + slot->name + ": R] or @[" + slot->name +
                          ": [n]]");
      }
      uninit_slots.insert(slot.get());
      return UninitVal{slot};
    }
    if (slot->is_noise_probe) {
      BatchedTensor bt;
      bt.val = ir_zeros(*g, *slot->shape);
      return bt;
    }
    BatchedTensor bt;
    bt.val = materialize_slot(slot);
    if (!active_decision_set.count(slot.get()) && slot->solved_values.has_value()) {
      bt.host_const = *slot->solved_values;
      if (slot->shape->empty() && slot->solved_values->size() == 1) {
        bt.scalar_const = (*slot->solved_values)[0];
      }
    }
    return bt;
  }

  BatchedTensor infer_slot(const std::shared_ptr<SlotDef>& slot, const Shape& s) {
    if (!slot->shape.has_value()) {
      slot->shape = s;
      inferred = true;
      uninit_slots.erase(slot.get());
    }
    if (slot->is_noise_probe) {
      BatchedTensor bt;
      bt.val = ir_zeros(*g, *slot->shape);
      return bt;
    }
    BatchedTensor bt;
    bt.val = materialize_slot(slot);
    return bt;
  }

  ValueId get_data_input_in(IRGraph* target_g,
                            std::unordered_map<std::string, ValueId>& cache,
                            const std::string& name, const TensorData& td) {
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    IRNode n;
    n.op = OpKind::Input;
    n.name = name;
    n.shape = td.shape;
    ValueId id = target_g->add_node(std::move(n));
    cache[name] = id;

    InputSpec is;
    is.name = name;
    is.value_id = id;
    is.shape = td.shape;
    is.default_values = td.values;
    target_g->inputs.push_back(std::move(is));
    return id;
  }

  ValueId get_data_input(const std::string& name, const TensorData& td) {
    if (outer_graph_for_capture && g != outer_graph_for_capture && outer_get_data_input_fn) {
      ValueId outer_id = outer_get_data_input_fn(name, td);
      return capture_outer_value(outer_id);
    }
    return get_data_input_in(g, data_input_cache, name, td);
  }

  LVal coerce_value(const LVal& v) {
    if (auto* pv = std::get_if<ProbeVal>(&v.v)) {
      return make_scalar(static_cast<double>(pv->offset));
    }
    if (auto* dd = std::get_if<DiscreteDistVal>(&v.v)) {
      return dd->probs;
    }
    if (auto* sr = std::get_if<SlotRefVal>(&v.v)) {
      return read_slot(sr->slot);
    }
    if (auto* sv = std::get_if<SelectionVal>(&v.v)) {
      return eval_inner_bilevel_selection(*sv);
    }
    return v;
  }

  BatchedTensor require_tensor(const LVal& raw, const std::string& ctx) {
    LVal v = coerce_value(raw);
    if (auto* bt = std::get_if<BatchedTensor>(&v.v)) return *bt;
    throw RefuseError("expected tensor value in " + ctx);
  }

  // ------------------------------------------------------------------ Scope Hierarchy

  // Order matching `sel` (`program.py` lines 163-168):
  //   builtins -> prelude -> ext_data -> program_defs (+ published_vars fallback in lookup)
  LEnvPtr make_root_env() {
    auto builtins_env = std::make_shared<LEnv>();
    if (g_env_registry) g_env_registry->push_back(builtins_env);
    const char* builtins[] = {
        "relu",    "tanh",     "exp",      "log",       "log1p",    "expm1",   "sqrt",
        "sigmoid", "softplus", "abs",      "sin",       "cos",      "erf",     "atan2",
        "sign",    "sg",       "min",      "max",       "clip",     "mod",     "floor",
        "select",  "sum",      "prod",     "mean",      "var",      "std",     "softmax",
        "logsumexp","H",       "xent",     "norm",      "top",      "topk",    "concat",
        "reshape", "len",      "linspace", "logspace",  "zeros",    "ones",    "data",
        "map",     "flat",     "fst",      "snd",       "onehot",   "standard","train",
        "test",    "inputs",   "targets",  "rows",      "classes",  "column",  "csv",
        "npz",     "text",     "corpus",   "vocab",     "windows",  "images",  "KL",
        "draw",    "par",      "rng",      "rngstep",
    };
    for (const char* b : builtins) {
      builtins_env->vars[b] = std::make_shared<FnVal>(BuiltinFn{b});
    }
    builtins_env->vars["N"] = NormalFamilyVal{};
    builtins_env->vars["U"] = UniformFamilyVal{};
    builtins_env->thunks["pi"] = std::make_shared<ThunkEntry>(
        ThunkEntry{[this]() -> LVal { return make_scalar(kPi); }});
    builtins_env->thunks["inf"] = std::make_shared<ThunkEntry>(ThunkEntry{
        [this]() -> LVal { return make_scalar(std::numeric_limits<double>::infinity()); }});

    // Prelude scope (child of builtins)
    auto prelude_env = builtins_env->child();
    auto prelude_stmts = parse_program(std::string(kPreludeSel));
    std::vector<SDef> pdefs;
    for (const auto& st : prelude_stmts) {
      if (auto* sd = std::get_if<SDef>(&st->v)) pdefs.push_back(*sd);
    }
    bind_defs(prelude_env, pdefs);

    // External data scope (child of prelude so data arrays like `dx`, `dy`, `sg` override prelude!)
    auto data_env = prelude_env->child();
    for (const auto& [k, td] : ext_data) {
      TensorData copy = td;
      std::string name = k;
      data_env->thunks[name] = std::make_shared<ThunkEntry>(ThunkEntry{[this, name, copy]() -> LVal {
        BatchedTensor bt;
        bt.val = get_data_input(name, copy);
        if (copy.shape.empty() && copy.values.size() == 1) {
          bt.scalar_const = copy.values[0];
        }
        bt.host_const = copy.values;
        return bt;
      }});
    }

    // Program scope (child of data_env)
    return data_env->child();
  }

  LVal lookup(const LEnvPtr& env, const std::string& name) {
    return lookup_from_raw(env.get(), name);
  }

  // The value of a definition in the graph being built, worked out at most once in it.
  LVal force(ThunkEntry& th, const std::string& name) {
    if (th.plain_cached.has_value()) {
      return *th.plain_cached;
    }
    if (!discovery && th.graph_cached.has_value() &&
        th.cached_graph == g && th.cached_epoch == current_graph_epoch && g &&
        g->nodes.size() >= th.cached_min_nodes) {
      return *th.graph_cached;
    }
    if (th.running) {
      throw RefuseError("'" + name + "' is defined in terms of itself without a base case");
    }
    th.running = true;
    struct Reset {
      bool& r;
      ~Reset() { r = false; }
    } reset{th.running};
    LVal computed = th.compute();
    if (std::holds_alternative<std::shared_ptr<FnVal>>(computed.v) ||
        std::holds_alternative<DataSetVal>(computed.v) ||
        std::holds_alternative<WindowSetVal>(computed.v) ||
        std::holds_alternative<CorpusVal>(computed.v) ||
        std::holds_alternative<StringVal>(computed.v) ||
        std::holds_alternative<RangeVal>(computed.v) ||
        std::holds_alternative<SelectionVal>(computed.v) ||
        std::holds_alternative<IteratedSelectionVal>(computed.v)) {
      th.plain_cached = computed;
    } else if (!discovery && probe_depth == 0 && g &&
               (std::holds_alternative<BatchedTensor>(computed.v) ||
                std::holds_alternative<DiscreteDistVal>(computed.v) ||
                std::holds_alternative<TupleVal>(computed.v) ||
                std::holds_alternative<NormalDistVal>(computed.v) ||
                std::holds_alternative<UniformDistVal>(computed.v))) {
      th.cached_graph = g;
      th.cached_epoch = current_graph_epoch;
      th.cached_min_nodes = g->nodes.size();
      th.graph_cached = computed;
    }
    return computed;
  }

  LVal lookup_from_raw(LEnv* cur, const std::string& name) {
    while (cur) {
      auto vit = cur->vars.find(name);
      if (vit != cur->vars.end()) {
        if (auto* sr = std::get_if<SlotRefVal>(&vit->second.v)) return read_slot(sr->slot);
        auto src = cur->arg_sources.find(name);
        if (src != cur->arg_sources.end() && !argument_is_current(*cur, vit->second)) {
          return force(*src->second, name);
        }
        return vit->second;
      }
      auto tit = cur->thunks.find(name);
      if (tit != cur->thunks.end()) {
        return force(*tit->second, name);
      }
      cur = cur->parent.get();
    }

    auto tit_pub = published_tensors.find(name);
    if (tit_pub != published_tensors.end()) {
      return make_const_tensor(tit_pub->second.shape, tit_pub->second.values);
    }
    auto pit = published_vars.find(name);
    if (pit != published_vars.end()) return pit->second;

    throw RefuseError("unknown name '" + name + "'");
  }

  // Published tensors stored as host TensorData so they materialize fresh in any target IRGraph!
  std::unordered_map<std::string, TensorData> published_tensors;
  std::unordered_map<std::string, std::vector<std::string>> solved_unknowns;  // by selection name

  LVal lookup_with_published(const LEnvPtr& env, const std::string& name) {
    if (env->has(name)) return lookup(env, name);
    auto tit = published_tensors.find(name);
    if (tit != published_tensors.end()) {
      return make_const_tensor(tit->second.shape, tit->second.values);
    }
    auto pit = published_vars.find(name);
    if (pit != published_vars.end()) return pit->second;
    throw RefuseError("unknown name '" + name + "'");
  }

  // ------------------------------------------------------------------ Mutual Recurrences & Defs

  bool is_selection_recurrence(const std::vector<SDef>& gdefs, const LEnvPtr& env) {
    if (gdefs.size() <= 1) return false;
    for (const auto& d : gdefs) {
      if (!d.index.has_value() || d.index->size() != 1) return false;
      bool is_var = std::holds_alternative<BindIn>((*d.index)[0]);
      if (auto* ep = std::get_if<ExprPtr>(&(*d.index)[0])) {
        if (std::holds_alternative<EName>((*ep)->v)) is_var = true;
      }
      if (is_var) {
        if (auto* bd = std::get_if<EBinder>(&d.body->v)) {
          if (is_continuous_selection(*bd, env)) return true;
        }
      }
    }
    return false;
  }

  struct MutualCache {
    IRGraph* graph = nullptr;
    uint64_t epoch = 0;
    size_t min_nodes = 0;
    std::unordered_map<std::string, BatchedTensor> results;
  };

  void bind_defs(const LEnvPtr& env, const std::vector<SDef>& defs) {
    std::vector<std::string> order;
    std::unordered_map<std::string, std::vector<SDef>> groups;
    for (const auto& d : defs) {
      if (!groups.count(d.name)) order.push_back(d.name);
      groups[d.name].push_back(d);
    }

    // Identify candidate recurrence groups (excluding iterated selections)
    std::set<std::string> rec_names;
    for (const auto& nm : order) {
      if (groups[nm].size() > 1 && !is_selection_recurrence(groups[nm], env)) {
        rec_names.insert(nm);
      }
    }

    // Build dependencies among recurrence groups in this scope
    std::unordered_map<std::string, std::set<std::string>> rec_deps;
    for (const auto& nm : rec_names) {
      for (const auto& d : groups[nm]) {
        walk_expr(d.body, [&](const ExprPtr& sub) {
          if (auto* ix = std::get_if<EIndex>(&sub->v)) {
            if (auto* bn = std::get_if<EName>(&ix->base->v)) {
              if (rec_names.count(bn->id) && bn->id != nm) {
                rec_deps[nm].insert(bn->id);
              }
            }
          }
        });
      }
    }

    // Tarjan SCC on rec_names
    std::unordered_map<std::string, int> disc_idx, low_link;
    std::vector<std::string> st;
    std::set<std::string> on_stack;
    int timer = 0;
    std::unordered_map<std::string, std::vector<std::string>> member_to_scc;

    std::function<void(const std::string&)> dfs = [&](const std::string& u) {
      disc_idx[u] = low_link[u] = ++timer;
      st.push_back(u);
      on_stack.insert(u);
      for (const auto& v : rec_deps[u]) {
        if (!disc_idx.count(v)) {
          dfs(v);
          low_link[u] = std::min(low_link[u], low_link[v]);
        } else if (on_stack.count(v)) {
          low_link[u] = std::min(low_link[u], disc_idx[v]);
        }
      }
      if (low_link[u] == disc_idx[u]) {
        std::vector<std::string> scc;
        while (true) {
          std::string w = st.back();
          st.pop_back();
          on_stack.erase(w);
          scc.push_back(w);
          if (w == u) break;
        }
        // Order SCC members by declaration `order`
        std::sort(scc.begin(), scc.end(), [&](const std::string& a, const std::string& b) {
          return std::find(order.begin(), order.end(), a) <
                 std::find(order.begin(), order.end(), b);
        });
        if (scc.size() >= 2) {
          for (const auto& m : scc) member_to_scc[m] = scc;
        }
      }
    };
    for (const auto& nm : order) {
      if (rec_names.count(nm) && !disc_idx.count(nm)) dfs(nm);
    }

    // Create shared MutualCache per multi-variable SCC
    std::map<std::vector<std::string>, std::shared_ptr<MutualCache>> scc_caches;
    for (const auto& [m, scc] : member_to_scc) {
      if (!scc_caches.count(scc)) scc_caches[scc] = std::make_shared<MutualCache>();
    }

    for (const auto& name : order) {
      auto gdefs = groups[name];
      env->vars.erase(name);

      if (member_to_scc.count(name)) {
        auto scc = member_to_scc[name];
        auto mcache = scc_caches[scc];
        std::vector<std::vector<SDef>> scc_defs;
        for (const auto& m : scc) scc_defs.push_back(groups[m]);

        env->thunks[name] =
            std::make_shared<ThunkEntry>(ThunkEntry{[this, name, scc_defs, mcache, env]() -> LVal {
              if (!discovery && probe_depth == 0 && mcache->graph == g &&
                  mcache->epoch == current_graph_epoch && g &&
                  g->nodes.size() >= mcache->min_nodes && mcache->results.count(name)) {
                return mcache->results.at(name);
              }
              auto res_map = eval_mutual_recurrence(scc_defs, env);
              if (!res_map.has_value()) return PoisonVal{};
              if (!discovery && probe_depth == 0 && g) {
                mcache->graph = g;
                mcache->epoch = current_graph_epoch;
                mcache->min_nodes = g->nodes.size();
                mcache->results = *res_map;
              }
              return res_map->at(name);
            }});
        continue;
      }

      env->thunks[name] =
          std::make_shared<ThunkEntry>(ThunkEntry{[this, name, gdefs, env]() -> LVal {
            if (gdefs.size() > 1) {
              if (is_selection_recurrence(gdefs, env)) {
                return IteratedSelectionVal{name, gdefs, env};
              }
              auto res_map = eval_mutual_recurrence({gdefs}, env);
              if (!res_map.has_value()) return PoisonVal{};
              return res_map->at(name);
            }
            return eval_single_def(gdefs[0], env);
          }});
      if (gdefs.size() == 1 && !gdefs[0].params.has_value()) {
        env->thunks[name]->def_body = gdefs[0].body;
      }
    }
  }

  void bind_module(const LEnvPtr& env, const SModule& m) {
    env->thunks.erase(m.name);
    env->vars[m.name] = std::make_shared<FnVal>(ModuleCtorFn{m, env});
  }

  static std::set<std::string> defs_free_names(const std::vector<SDef>& defs) {
    std::set<std::string> defined;
    for (const auto& d : defs) defined.insert(d.name);
    std::set<std::string> out;
    for (const auto& d : defs) {
      std::set<std::string> local_bound = defined;
      if (d.params.has_value()) {
        for (const auto& p : *d.params) local_bound.insert(p);
      }
      if (d.index.has_value()) {
        for (const auto& it : *d.index) {
          if (auto* ep = std::get_if<ExprPtr>(&it)) {
            if (auto* nm = std::get_if<EName>(&(*ep)->v)) local_bound.insert(nm->id);
          } else if (auto* bi = std::get_if<BindIn>(&it)) {
            for (const auto& dfn : expr_free_names(bi->domain)) {
              if (!defined.count(dfn)) out.insert(dfn);
            }
            local_bound.insert(bi->name);
          }
        }
      }
      std::set<std::string> body_free = expr_free_names(d.body);
      if (!d.where.empty()) {
        for (const auto& wd : d.where) local_bound.insert(wd.name);
        for (const auto& wfn : defs_free_names(d.where)) body_free.insert(wfn);
      }
      for (const auto& fn : body_free) {
        if (!local_bound.count(fn)) out.insert(fn);
      }
    }
    return out;
  }

  static bool defs_mention_any(const std::vector<SDef>& defs,
                               const std::set<std::string>& target_names) {
    if (target_names.empty()) return false;
    for (const auto& fn : defs_free_names(defs)) {
      if (target_names.count(fn)) return true;
    }
    return false;
  }

  ExprPtr make_where_wrapped_body(const ExprPtr& inner, const std::vector<SDef>& where) {
    if (where.empty()) return inner;
    if (auto* lam = std::get_if<ELambda>(&inner->v)) {
      // Push `where` inside lambda body so `f = \x. y where y = ...` binds `where` per call!
      auto wrapped_inner = make_where_wrapped_body(lam->body, where);
      return make_expr(ELambda{lam->params, wrapped_inner});
    }
    if (auto* bd = std::get_if<EBinder>(&inner->v)) {
      if (!is_selection_kind(bd->kind) || bd->kind == "soft") {
        auto bnames = binder_bound_names(*bd);
        if (defs_mention_any(where, bnames)) {
          EBinder copy = *bd;
          copy.body = make_where_wrapped_body(bd->body, where);
          return make_expr(std::move(copy));
        }
      }
    }
    auto cloned = std::make_shared<const Expr>(inner->v);
    expr_where_map[cloned.get()] = where;
    return cloned;
  }

  LVal eval_single_def(const SDef& d, const LEnvPtr& env) {
    ExprPtr body = make_where_wrapped_body(d.body, d.where);
    if (d.index.has_value()) {
      for (const auto& it : *d.index) {
        if (auto* ep = std::get_if<ExprPtr>(&it)) {
          if (!std::holds_alternative<EName>((*ep)->v)) {
            throw RefuseError("'" + d.name +
                              "': base-case index requires a recurrence general equation");
          }
        }
      }
      if (d.params.has_value()) {
        return std::make_shared<FnVal>(ClosureFn{*d.params, d.index, body, env, d.name});
      }
      return eval_pointwise(*d.index, body, env, d.name);
    }
    if (d.params.has_value()) {
      return std::make_shared<FnVal>(ClosureFn{*d.params, std::nullopt, body, env, d.name});
    }
    // Notice: if `d.body` is a selection (`@ ... where ...`), keep `d.where` on `SelectionVal`
    // rather than evaluating `d.where` outside the selection's decision variables!
    if (auto* bd = std::get_if<EBinder>(&d.body->v)) {
      if (is_continuous_selection(*bd, env)) {
        return SelectionVal{*bd, env, d.name, d.where};
      }
    }
    LVal val = eval(body, env);
    if (auto* sv = std::get_if<SelectionVal>(&val.v)) {
      SelectionVal copy = *sv;
      if (copy.label.empty()) copy.label = d.name;
      if (!d.where.empty()) copy.where_defs = d.where;
      return copy;
    }
    return val;
  }

  // ------------------------------------------------------------------ Index Grid & Pointwise

  RangeVal eval_range_expr(const ExprPtr& dom_expr, const LEnvPtr& env, const std::string& ctx) {
    LVal dom = eval(dom_expr, env);
    if (auto* rv = std::get_if<RangeVal>(&dom.v)) return *rv;
    throw RefuseError(ctx + ": domain must be a..b");
  }

  void parse_index_items(const std::vector<IndexItem>& items, const LEnvPtr& env,
                         const std::string& ctx_name, std::vector<std::string>& names,
                         std::unordered_map<std::string, std::pair<int64_t, int64_t>>& fixed) {
    for (const auto& item : items) {
      if (auto* ep = std::get_if<ExprPtr>(&item)) {
        auto* nm = std::get_if<EName>(&(*ep)->v);
        if (!nm) throw RefuseError("expected index variable name in '" + ctx_name + "'");
        names.push_back(nm->id);
      } else if (auto* bi = std::get_if<BindIn>(&item)) {
        names.push_back(bi->name);
        RangeVal rv = eval_range_expr(bi->domain, env, ctx_name);
        if (rv.lo != 0) {
          throw RefuseError("'" + ctx_name + "': explicit definition range must start at 0");
        }
        fixed[bi->name] = {0, rv.hi + 1};
      }
    }
  }

  struct GridEvalResult {
    bool poisoned = false;
    LVal poison_rep;
    std::string missing_index_name;
    std::vector<int> created_axes;
    std::vector<std::pair<int64_t, int64_t>> ranges;
    LVal body_val;
  };

  GridEvalResult eval_over_index_grid(
      const std::vector<std::string>& names,
      const std::unordered_map<std::string, std::pair<int64_t, int64_t>>& fixed,
      const ExprPtr& body, const LEnvPtr& env, bool allow_missing_range = false) {
    GridEvalResult res;
    std::unordered_map<std::string, std::shared_ptr<ProbeRecord>> probes;
    auto probe_env = env->child();
    for (const auto& nm : names) {
      auto rec = std::make_shared<ProbeRecord>();
      rec->name = nm;
      probes[nm] = rec;
      probe_env->vars[nm] = ProbeVal{rec, 0};
    }

    size_t saved_nodes = g->nodes.size();
    LVal rep;
    {
      ++probe_depth;
      struct Dec {
        int& d;
        ~Dec() { --d; }
      } dec{probe_depth};
      rep = coerce_value(eval(body, probe_env));
    }
    if (discovery && (is_poison(rep) || is_uninit(rep))) {
      bool missing_range = false;
      for (const auto& nm : names) {
        if (!probes[nm]->hi.has_value() && !fixed.count(nm)) missing_range = true;
      }
      if (missing_range) {
        res.poisoned = true;
        res.poison_rep = rep;
        return res;
      }
    }

    for (const auto& nm : names) {
      auto& p = *probes[nm];
      int64_t lo = 0, hi = 0;
      auto fit = fixed.find(nm);
      if (fit != fixed.end()) {
        lo = fit->second.first;
        hi = fit->second.second;
        if (p.hi.has_value() && hi > *p.hi) {
          throw RefuseError("index '" + nm + "' runs past axis length " + std::to_string(*p.hi));
        }
      } else {
        if (!p.hi.has_value()) {
          if (allow_missing_range) {
            res.missing_index_name = nm;
            return res;
          }
          throw RefuseError("cannot infer range of index '" + nm + "' in '" + to_ascii(body) +
                            "'; index a tensor with it or specify " + nm + ": 0..n");
        }
        lo = p.lo;
        hi = *p.hi;
      }
      if (hi <= lo) {
        throw RefuseError("index '" + nm + "' has empty range [" + std::to_string(lo) + ", " +
                          std::to_string(hi) + ")");
      }
      res.ranges.push_back({lo, hi});
    }

    if (is_poison(rep) || is_uninit(rep)) {
      res.poisoned = true;
      res.poison_rep = rep;
      return res;
    }

    try_rewind_probe_nodes(saved_nodes);

    auto vec_env = env->child();
    for (size_t k = 0; k < names.size(); ++k) {
      auto [lo, hi] = res.ranges[k];
      int64_t len = hi - lo;
      int ax_id = axes.create(names[k], len);
      res.created_axes.push_back(ax_id);

      std::vector<double> coords(static_cast<size_t>(len));
      for (int64_t j = 0; j < len; ++j) {
        coords[static_cast<size_t>(j)] = static_cast<double>(lo + j);
      }

      BatchedTensor coord_bt;
      coord_bt.val = g->add_const({len}, std::move(coords));
      coord_bt.batch_axes = {ax_id};
      coord_bt.pure_axis_id = ax_id;
      coord_bt.pure_axis_offset = lo;
      vec_env->vars[names[k]] = coord_bt;
    }

    res.body_val = coerce_value(eval(body, vec_env));
    if (is_poison(res.body_val) || is_uninit(res.body_val)) {
      res.poisoned = true;
      res.poison_rep = res.body_val;
    }
    return res;
  }

  LVal eval_pointwise(const std::vector<IndexItem>& items, const ExprPtr& raw_body,
                      const LEnvPtr& env, const std::string& def_name) {
    std::vector<std::string> names;
    std::unordered_map<std::string, std::pair<int64_t, int64_t>> fixed;
    parse_index_items(items, env, def_name, names, fixed);

    std::set<std::string> bound_set(names.begin(), names.end());
    ExprPtr body = rewrite_einstein(raw_body, bound_set, env);

    GridEvalResult gr = eval_over_index_grid(names, fixed, body, env);
    if (gr.poisoned) return PoisonVal{};

    for (size_t k = 0; k < names.size(); ++k) {
      if (gr.ranges[k].first != 0) {
        throw RefuseError("'" + def_name + "[" + names[k] + "]': refers below index 0 (e.g. " +
                          names[k] + " - 1); add a base case such as " + def_name +
                          "[0] = ... to make it a recurrence");
      }
    }

    BatchedTensor bt = require_tensor(gr.body_val, "pointwise definition '" + def_name + "'");
    std::vector<int> outer_axes;
    for (int a : bt.batch_axes) {
      if (std::find(gr.created_axes.begin(), gr.created_axes.end(), a) == gr.created_axes.end()) {
        outer_axes.push_back(a);
      }
    }
    std::vector<int> target_axes = outer_axes;
    target_axes.insert(target_axes.end(), gr.created_axes.begin(), gr.created_axes.end());
    BatchedTensor aligned = align_batch_axes(*g, bt, target_axes, axes);

    aligned.batch_axes = outer_axes;
    aligned.pure_axis_id = -1;
    aligned.scalar_const.reset();
    aligned.host_const.reset();
    return aligned;
  }

  // ------------------------------------------------------------------ Unified Single & Mutual Recurrences

  // Supports M >= 1 coupled recurrences AND enclosing batch axes (e.g. 4096 MC paths in kelly/hedge)!
  std::optional<std::unordered_map<std::string, BatchedTensor>> eval_mutual_recurrence(
      const std::vector<std::vector<SDef>>& member_defs, const LEnvPtr& env) {
    const size_t M = member_defs.size();
    struct MemberSpec {
      std::string name;
      std::string t_var;
      std::optional<int64_t> explicit_T;
      ExprPtr body;
      std::map<int64_t, BatchedTensor> base_map;
      Shape item_shape;
      int64_t D_elem = 1;
      int64_t col_offset = 0;
    };

    std::vector<MemberSpec> members(M);
    std::set<std::string> group_names;
    for (size_t m = 0; m < M; ++m) group_names.insert(member_defs[m][0].name);

    for (size_t m = 0; m < M; ++m) {
      const auto& defs = member_defs[m];
      MemberSpec& ms = members[m];
      ms.name = defs[0].name;
      std::vector<SDef> general, bases;
      for (const auto& d : defs) {
        if (d.params.has_value()) {
          throw RefuseError("'" + ms.name + "': parameterized recurrence is not supported");
        }
        if (!d.index.has_value() || d.index->size() != 1) {
          throw RefuseError("'" + ms.name + "': recurrence equations take a single time index");
        }
        const auto& idx0 = (*d.index)[0];
        bool is_var = std::holds_alternative<BindIn>(idx0);
        if (auto* ep = std::get_if<ExprPtr>(&idx0)) {
          if (std::holds_alternative<EName>((*ep)->v)) is_var = true;
        }
        if (is_var) general.push_back(d);
        else bases.push_back(d);
      }
      if (general.size() != 1) {
        throw RefuseError("'" + ms.name + "': recurrence needs one general equation " + ms.name +
                          "[t] = ... plus base cases " + ms.name + "[0] = ...");
      }

      const SDef& gdef = general[0];
      if (auto* bi = std::get_if<BindIn>(&(*gdef.index)[0])) {
        ms.t_var = bi->name;
        RangeVal rv = eval_range_expr(bi->domain, env, ms.name);
        if (rv.lo != 0) {
          throw RefuseError("'" + ms.name + "': recurrence explicit range must start at 0");
        }
        ms.explicit_T = rv.hi + 1;
      } else {
        ms.t_var = std::get<EName>(std::get<ExprPtr>((*gdef.index)[0])->v).id;
      }

      std::set<std::string> bound_set = {ms.t_var};
      ms.body = rewrite_einstein(make_where_wrapped_body(gdef.body, gdef.where), bound_set, env);

      for (const auto& bd : bases) {
        auto* ep = std::get_if<ExprPtr>(&(*bd.index)[0]);
        auto* num = ep ? std::get_if<ENum>(&(*ep)->v) : nullptr;
        if (!num || !std::all_of(num->text.begin(), num->text.end(), ::isdigit)) {
          throw RefuseError("'" + ms.name +
                            "': base cases must be non-negative integer literals like " + ms.name +
                            "[0] = ...");
        }
        int64_t k = std::stoll(num->text);
        if (ms.base_map.count(k)) {
          throw RefuseError("'" + ms.name + "[" + std::to_string(k) + "]' is defined twice");
        }
        LVal bv = coerce_value(eval(make_where_wrapped_body(bd.body, bd.where), env));
        if (is_poison(bv) || is_uninit(bv)) return std::nullopt;
        ms.base_map[k] = require_tensor(bv, "base case of '" + ms.name + "'");
      }
    }

    // Find max lag K across all members reading any member of the SCC
    std::vector<int64_t> lags;
    for (size_t m = 0; m < M; ++m) {
      walk_expr(members[m].body, [&](const ExprPtr& sub) {
        if (auto* ix = std::get_if<EIndex>(&sub->v)) {
          if (auto* bn = std::get_if<EName>(&ix->base->v)) {
            if (group_names.count(bn->id) && ix->args.size() == 1) {
              auto lg = lag_of_expr(ix->args[0], members[m].t_var);
              lags.push_back(lg.value_or(-1));
            }
          }
        }
      });
    }
    if (lags.empty() || std::any_of(lags.begin(), lags.end(), [](int64_t k) { return k < 1; })) {
      throw RefuseError("'" + members[0].name +
                        "': inside a recurrence equation, state variables may only be read at "
                        "earlier steps ([t - 1], [t - 2], ...)");
    }
    const int64_t K = *std::max_element(lags.begin(), lags.end());

    std::vector<int> rec_batch_axes;
    for (size_t m = 0; m < M; ++m) {
      auto& ms = members[m];
      for (int64_t k = 0; k < K; ++k) {
        if (!ms.base_map.count(k)) {
          throw RefuseError("'" + ms.name + "' looks back " + std::to_string(K) +
                            " step(s) and is missing base case " + ms.name + "[" +
                            std::to_string(k) + "]");
        }
        rec_batch_axes = union_batch_axes(rec_batch_axes, ms.base_map[k].batch_axes);
      }
      ms.item_shape = ms.base_map[0].item_shape(*g);
      for (int64_t k = 1; k < K; ++k) {
        ms.item_shape = broadcast_item_shapes(ms.item_shape, ms.base_map[k].item_shape(*g));
      }
    }

    // Probe sequence length T AND discover any enclosing batch axes referenced in step bodies!
    std::optional<int64_t> inferred_hi;
    std::optional<int64_t> explicit_T;
    for (size_t m = 0; m < M; ++m) {
      if (members[m].explicit_T.has_value()) {
        if (explicit_T.has_value() && *explicit_T != *members[m].explicit_T) {
          throw RefuseError("coupled recurrences have mismatched explicit lengths");
        }
        explicit_T = members[m].explicit_T;
      }
    }

    for (size_t m = 0; m < M; ++m) {
      auto probe_rec = std::make_shared<ProbeRecord>();
      probe_rec->name = members[m].t_var;
      auto probe_env = env->child();
      probe_env->vars[members[m].t_var] = ProbeVal{probe_rec, 0};
      for (size_t j = 0; j < M; ++j) {
        probe_env->vars[members[j].name] =
            RecViewVal{members[j].name, members[m].t_var, K, members[j].item_shape, {}, -1, 0, 0};
      }
      LVal probe_rep;
      {
        ++probe_depth;
        struct Dec {
          int& d;
          ~Dec() { --d; }
        } dec{probe_depth};
        probe_rep = coerce_value(eval(members[m].body, probe_env));
      }
      if (is_poison(probe_rep) || is_uninit(probe_rep)) return std::nullopt;
      BatchedTensor pbt = require_tensor(probe_rep, "recurrence probe '" + members[m].name + "'");
      rec_batch_axes = union_batch_axes(rec_batch_axes, pbt.batch_axes);
      members[m].item_shape = broadcast_item_shapes(members[m].item_shape, pbt.item_shape(*g));
      if (probe_rec->hi.has_value()) {
        inferred_hi = inferred_hi.has_value() ? std::min(*inferred_hi, *probe_rec->hi)
                                              : *probe_rec->hi;
      }
    }

    int64_t T = 0;
    if (explicit_T.has_value()) {
      if (inferred_hi.has_value() && *explicit_T > *inferred_hi) {
        throw RefuseError("'" + members[0].name +
                          "' explicit range exceeds indexed sequence length");
      }
      T = *explicit_T;
    } else if (inferred_hi.has_value()) {
      T = *inferred_hi;
    } else {
      throw RefuseError("cannot infer total length of recurrence '" + members[0].name +
                        "'; give an explicit range " + members[0].name + "[t: 0..T] = ...");
    }

    int64_t batch_numel = 1;
    Shape batch_prefix;
    for (int a : rec_batch_axes) {
      int64_t d = axes.size(a);
      batch_numel *= d;
      batch_prefix.push_back(d);
    }

    int64_t total_D_carry = 0;
    for (size_t m = 0; m < M; ++m) {
      auto& ms = members[m];
      for (int64_t k = 0; k < K; ++k) {
        ms.base_map[k] = align_batch_axes(*g, ms.base_map[k], rec_batch_axes, axes);
        ms.base_map[k] = broadcast_item_to(*g, ms.base_map[k], ms.item_shape, axes);
      }
      ms.col_offset = total_D_carry;
      ms.D_elem = batch_numel * shape_numel(ms.item_shape);
      total_D_carry += ms.D_elem;
    }

    auto unpack_member_traj = [&](ValueId full_member_2d, const MemberSpec& ms) -> BatchedTensor {
      // full_member_2d has shape [T, ms.D_elem] where ms.D_elem = prod(batch_prefix) * prod(item_shape)
      if (rec_batch_axes.empty()) {
        Shape fs = {T};
        fs.insert(fs.end(), ms.item_shape.begin(), ms.item_shape.end());
        BatchedTensor out;
        out.val = ir_reshape(*g, full_member_2d, fs);
        return out;
      }
      // Reshape to [T, B_0..B_{r-1}, item...], permute to [B_0..B_{r-1}, T, item...]!
      Shape t_first = {T};
      t_first.insert(t_first.end(), batch_prefix.begin(), batch_prefix.end());
      t_first.insert(t_first.end(), ms.item_shape.begin(), ms.item_shape.end());
      ValueId r_id = ir_reshape(*g, full_member_2d, t_first);

      int nb = static_cast<int>(rec_batch_axes.size());
      int rank = static_cast<int>(t_first.size());
      std::vector<int> perm;
      for (int b = 0; b < nb; ++b) perm.push_back(1 + b);
      perm.push_back(0);
      for (int r = 1 + nb; r < rank; ++r) perm.push_back(r);

      BatchedTensor out;
      out.val = ir_permute(*g, r_id, perm);
      out.batch_axes = rec_batch_axes;
      return out;
    };

    if (T <= K) {
      std::unordered_map<std::string, BatchedTensor> outs;
      for (size_t m = 0; m < M; ++m) {
        std::vector<ValueId> rows;
        for (int64_t k = 0; k < T; ++k) {
          rows.push_back(ir_reshape(*g, members[m].base_map[k].val, {1, members[m].D_elem}));
        }
        outs[members[m].name] = unpack_member_traj(ir_concat(*g, rows, 0), members[m]);
      }
      return outs;
    }

    const int64_t S = T - K;

    // Build packed init_window: [K, total_D_carry]
    std::vector<ValueId> init_rows;
    for (int64_t k = 0; k < K; ++k) {
      std::vector<ValueId> cols;
      for (size_t m = 0; m < M; ++m) {
        cols.push_back(ir_reshape(*g, members[m].base_map[k].val, {1, members[m].D_elem}));
      }
      init_rows.push_back(ir_concat(*g, cols, 1));
    }
    ValueId init_window = ir_concat(*g, init_rows, 0);

    // Build ScanSubgraph
    IRGraph* outer_g = g;
    AxisRegistry saved_axes = axes;
    auto saved_data_cache = data_input_cache;
    auto saved_slot_cache = slot_param_cache;

    auto sub = std::make_shared<ScanSubgraph>();
    sub->graph = std::make_shared<IRGraph>();

    // Preserve outer `axes` inside `sub->graph` so enclosing batch axes stay valid!
    g = sub->graph.get();
    g_current_env_graph = g;
    data_input_cache.clear();
    slot_param_cache.clear();

    IRNode carry_node;
    carry_node.op = OpKind::Input;
    carry_node.name = "__scan_carry_in";
    carry_node.shape = {K, total_D_carry};
    sub->carry_in = g->add_node(std::move(carry_node));

    IRNode t_in_node;
    t_in_node.op = OpKind::Input;
    t_in_node.name = "__scan_t_in";
    t_in_node.shape = {};
    ValueId sub_t_id = g->add_node(std::move(t_in_node));
    sub->seq_in.push_back(sub_t_id);

    std::vector<ValueId> outer_cap_ids;
    std::unordered_map<ValueId, ValueId> outer_to_sub_cap;

    auto prev_capture_hook = outer_graph_for_capture;
    auto prev_data_ptr = outer_data_cache_for_capture;
    auto prev_slot_ptr = outer_slot_cache_for_capture;
    auto prev_scan_root = scan_root_env;
    auto prev_capture_fn = capture_outer_value;
    auto prev_mat_fn = outer_materialize_slot_fn;
    auto prev_gdi_fn = outer_get_data_input_fn;
    auto prev_eth_fn = eval_outer_thunk_fn;

    auto step_root_env = env->child();

    auto restore_outer = [&]() {
      g = outer_g;
      g_current_env_graph = outer_g;
      data_input_cache = saved_data_cache;
      slot_param_cache = saved_slot_cache;
      outer_graph_for_capture = prev_capture_hook;
      outer_data_cache_for_capture = prev_data_ptr;
      outer_slot_cache_for_capture = prev_slot_ptr;
      scan_root_env = prev_scan_root;
      capture_outer_value = prev_capture_fn;
      outer_materialize_slot_fn = prev_mat_fn;
      outer_get_data_input_fn = prev_gdi_fn;
      eval_outer_thunk_fn = prev_eth_fn;
    };

    auto run_in_outer = [&](auto&& fn) {
      IRGraph* sub_g = g;
      auto sub_dc = data_input_cache;
      auto sub_sc = slot_param_cache;
      auto cur_cap_hook = outer_graph_for_capture;
      auto cur_data_ptr = outer_data_cache_for_capture;
      auto cur_slot_ptr = outer_slot_cache_for_capture;
      auto cur_scan_root = scan_root_env;
      auto cur_cap_fn = capture_outer_value;
      auto cur_mat_fn = outer_materialize_slot_fn;
      auto cur_gdi_fn = outer_get_data_input_fn;
      auto cur_eth_fn = eval_outer_thunk_fn;
      restore_outer();
      struct Reenter {
        Lowerer* self;
        std::unordered_map<std::string, ValueId>& saved_dc_ref;
        std::unordered_map<SlotDef*, ValueId>& saved_sc_ref;
        IRGraph* sub_g;
        std::unordered_map<std::string, ValueId> sub_dc;
        std::unordered_map<SlotDef*, ValueId> sub_sc;
        IRGraph* cur_cap_hook;
        std::unordered_map<std::string, ValueId>* cur_data_ptr;
        std::unordered_map<SlotDef*, ValueId>* cur_slot_ptr;
        const LEnv* cur_scan_root;
        std::function<ValueId(ValueId)> cur_cap_fn;
        std::function<ValueId(const std::shared_ptr<SlotDef>&)> cur_mat_fn;
        std::function<ValueId(const std::string&, const TensorData&)> cur_gdi_fn;
        std::function<LVal(LEnv*, const std::string&)> cur_eth_fn;
        ~Reenter() {
          saved_dc_ref = self->data_input_cache;
          saved_sc_ref = self->slot_param_cache;
          self->g = sub_g;
          g_current_env_graph = sub_g;
          self->data_input_cache = std::move(sub_dc);
          self->slot_param_cache = std::move(sub_sc);
          self->outer_graph_for_capture = cur_cap_hook;
          self->outer_data_cache_for_capture = cur_data_ptr;
          self->outer_slot_cache_for_capture = cur_slot_ptr;
          self->scan_root_env = cur_scan_root;
          self->capture_outer_value = std::move(cur_cap_fn);
          self->outer_materialize_slot_fn = std::move(cur_mat_fn);
          self->outer_get_data_input_fn = std::move(cur_gdi_fn);
          self->eval_outer_thunk_fn = std::move(cur_eth_fn);
        }
      } reenter{this,          saved_data_cache, saved_slot_cache, sub_g,       std::move(sub_dc),
                std::move(sub_sc), cur_cap_hook,     cur_data_ptr,     cur_slot_ptr, cur_scan_root,
                std::move(cur_cap_fn), std::move(cur_mat_fn), std::move(cur_gdi_fn),
                std::move(cur_eth_fn)};
      return fn();
    };

    outer_graph_for_capture = outer_g;
    outer_data_cache_for_capture = &saved_data_cache;
    outer_slot_cache_for_capture = &saved_slot_cache;
    scan_root_env = step_root_env.get();
    capture_outer_value = [&](ValueId outer_vid) -> ValueId {
      auto it = outer_to_sub_cap.find(outer_vid);
      if (it != outer_to_sub_cap.end()) return it->second;
      IRNode cn;
      cn.op = OpKind::Input;
      cn.name = "__scan_cap_" + std::to_string(outer_cap_ids.size());
      cn.shape = outer_g->node(outer_vid).shape;
      ValueId sub_cid = g->add_node(std::move(cn));
      outer_to_sub_cap[outer_vid] = sub_cid;
      outer_cap_ids.push_back(outer_vid);
      sub->cap_in.push_back(sub_cid);
      return sub_cid;
    };
    outer_materialize_slot_fn = [&](const std::shared_ptr<SlotDef>& sl) -> ValueId {
      return run_in_outer([&]() { return materialize_slot(sl); });
    };
    outer_get_data_input_fn = [&](const std::string& nm, const TensorData& td) -> ValueId {
      return run_in_outer([&]() { return get_data_input(nm, td); });
    };
    eval_outer_thunk_fn = [&](LEnv* outer_cur, const std::string& nm) -> LVal {
      LVal outer_lv = run_in_outer([&]() { return lookup_from_raw(outer_cur, nm); });
      return capture_lval_from_outer(outer_lv);
    };

    std::vector<ValueId> step_out_parts;
    try {
      for (size_t m = 0; m < M; ++m) {
        auto step_env = step_root_env->child();
        BatchedTensor t_bt;
        t_bt.val = sub_t_id;
        step_env->vars[members[m].t_var] = t_bt;
        for (size_t j = 0; j < M; ++j) {
          step_env->vars[members[j].name] = RecViewVal{members[j].name,
                                                       members[m].t_var,
                                                       K,
                                                       members[j].item_shape,
                                                       rec_batch_axes,
                                                       sub->carry_in,
                                                       members[j].col_offset,
                                                       members[j].D_elem};
        }
        LVal step_res = coerce_value(eval(members[m].body, step_env));
        if (is_poison(step_res) || is_uninit(step_res)) {
          restore_outer();
          return std::nullopt;
        }
        BatchedTensor step_bt =
            require_tensor(step_res, "recurrence body '" + members[m].name + "'");
        for (int a : step_bt.batch_axes) {
          if (std::find(rec_batch_axes.begin(), rec_batch_axes.end(), a) == rec_batch_axes.end()) {
            restore_outer();
            throw RefuseError("recurrence '" + members[m].name +
                              "' step body returned leaked batch axes");
          }
        }
        step_bt = align_batch_axes(*g, step_bt, rec_batch_axes, axes);
        step_bt = broadcast_item_to(*g, step_bt, members[m].item_shape, axes);
        step_out_parts.push_back(ir_reshape(*g, step_bt.val, {members[m].D_elem}));
      }
    } catch (...) {
      restore_outer();
      throw;
    }

    sub->step_out = (step_out_parts.size() == 1) ? step_out_parts[0]
                                                 : ir_concat(*g, step_out_parts, 0);
    sub->graph->outputs = {sub->step_out};

    restore_outer();

    std::vector<double> t_vals(static_cast<size_t>(S));
    for (int64_t s = 0; s < S; ++s) t_vals[static_cast<size_t>(s)] = static_cast<double>(K + s);
    ValueId t_seq_id = g->add_const({S}, std::move(t_vals));

    ValueId ys_id = -1;
    if (deriv_depth > 0 && S <= kUnrollMaxSteps) {
      if (auto rows = unroll_scan(*sub, init_window, outer_cap_ids, K, S, total_D_carry)) {
        ys_id = *rows;
      }
    }
    if (ys_id < 0) {
      IRNode scan_node;
      scan_node.op = OpKind::Scan;
      scan_node.shape = {S, total_D_carry};
      scan_node.inputs.push_back(init_window);
      scan_node.inputs.push_back(t_seq_id);
      for (ValueId cap_id : outer_cap_ids) scan_node.inputs.push_back(cap_id);
      scan_node.scan_steps = S;
      scan_node.scan_lag = K;
      scan_node.scan_carry_dim = total_D_carry;
      scan_node.scan_num_seqs = 1;
      scan_node.scan_num_caps = static_cast<int>(outer_cap_ids.size());
      scan_node.scan_sub = sub;
      ys_id = g->add_node(std::move(scan_node));
    }

    ValueId full_2d = ir_concat(*g, {init_window, ys_id}, 0); // [T, total_D_carry]

    std::unordered_map<std::string, BatchedTensor> outs;
    for (size_t m = 0; m < M; ++m) {
      ValueId m_2d =
          (M == 1) ? full_2d
                   : ir_slice(*g, full_2d, 1, members[m].col_offset,
                              members[m].col_offset + members[m].D_elem);
      outs[members[m].name] = unpack_member_traj(m_2d, members[m]);
    }
    return outs;
  }

  // Capture hooks when building ScanSubgraph
  IRGraph* outer_graph_for_capture = nullptr;
  std::unordered_map<std::string, ValueId>* outer_data_cache_for_capture = nullptr;
  std::unordered_map<SlotDef*, ValueId>* outer_slot_cache_for_capture = nullptr;
  const LEnv* scan_root_env = nullptr;
  std::function<ValueId(ValueId)> capture_outer_value;
  std::function<ValueId(const std::shared_ptr<SlotDef>&)> outer_materialize_slot_fn;
  std::function<ValueId(const std::string&, const TensorData&)> outer_get_data_input_fn;
  std::function<LVal(LEnv*, const std::string&)> eval_outer_thunk_fn;

  static bool is_strict_ancestor_env(const LEnv* anc, const LEnv* desc) {
    if (!anc || !desc || anc == desc) return false;
    const LEnv* p = desc->parent.get();
    while (p) {
      if (p == anc) return true;
      p = p->parent.get();
    }
    return false;
  }

  LVal capture_lval_from_outer(const LVal& lv) {
    if (auto* bt = std::get_if<BatchedTensor>(&lv.v)) {
      if (bt->scalar_const.has_value() && bt->batch_axes.empty() && outer_graph_for_capture &&
          outer_graph_for_capture->node(bt->val).op == OpKind::Const) {
        return make_scalar(*bt->scalar_const);
      }
      BatchedTensor cap = *bt;
      cap.val = capture_outer_value(bt->val);
      return cap;
    }
    if (auto* sr = std::get_if<SlotRefVal>(&lv.v)) {
      return read_slot(sr->slot);
    }
    if (auto* tv = std::get_if<TupleVal>(&lv.v)) {
      TupleVal out;
      for (const auto& it : tv->items) out.items.push_back(capture_lval_from_outer(it));
      return out;
    }
    if (auto* nd = std::get_if<NormalDistVal>(&lv.v)) {
      return NormalDistVal{std::get<BatchedTensor>(capture_lval_from_outer(nd->mu).v),
                           std::get<BatchedTensor>(capture_lval_from_outer(nd->sigma).v)};
    }
    if (auto* ud = std::get_if<UniformDistVal>(&lv.v)) {
      return UniformDistVal{std::get<BatchedTensor>(capture_lval_from_outer(ud->lo).v),
                            std::get<BatchedTensor>(capture_lval_from_outer(ud->hi).v)};
    }
    if (auto* dd = std::get_if<DiscreteDistVal>(&lv.v)) {
      return DiscreteDistVal{std::get<BatchedTensor>(capture_lval_from_outer(dd->probs).v),
                             std::get<BatchedTensor>(capture_lval_from_outer(dd->log_probs).v),
                             dd->lo};
    }
    return lv;
  }

  // ------------------------------------------------------------------ Chebyshev Evaluation

  LVal eval_cheb_call(const ChebFnVal& cf, const std::vector<LVal>& raw_args) {
    const size_t d = cf.domains.size();
    if (raw_args.size() != d) {
      throw RefuseError("Chebyshev function '" + cf.name + "' expects " + std::to_string(d) +
                        " argument(s), got " + std::to_string(raw_args.size()));
    }

    std::vector<BatchedTensor> args;
    args.reserve(d);
    for (const auto& ra : raw_args) {
      LVal cv = coerce_value(ra);
      if (is_poison(cv) || is_uninit(cv)) return PoisonVal{};
      BatchedTensor t = require_tensor(cv, "Chebyshev evaluation '" + cf.name + "'");
      if (!t.item_shape(*g).empty()) {
        throw RefuseError("Chebyshev function '" + cf.name + "' arguments must be scalars");
      }
      args.push_back(std::move(t));
    }

    BatchedTensor c_bt;
    if (cf.fixed_coeffs.has_value() && (!cf.slot || !active_decision_set.count(cf.slot.get()))) {
      c_bt = make_const_tensor(cf.fixed_coeffs->shape, cf.fixed_coeffs->values);
    } else {
      LVal sv = read_slot(cf.slot);
      if (is_poison(sv) || is_uninit(sv)) return PoisonVal{};
      c_bt = require_tensor(sv, cf.name);
    }

    // Build 1D Chebyshev basis Phi_k [M_Bk, n_k] for each coordinate k on its own batch axes!
    std::vector<BatchedTensor> phis(d);
    for (size_t k = 0; k < d; ++k) {
      int64_t nk = cf.grid_ns[k];
      auto [ak, bk] = cf.domains[k];
      int64_t mb = 1;
      for (int ax : args[k].batch_axes) mb *= axes.size(ax);

      ValueId tk_col = ir_reshape(*g, args[k].val, {mb, 1});
      // x_k = (2 * t_k - (a + b)) / (b - a)
      ValueId two = ir_full(*g, {mb, 1}, 2.0);
      ValueId sum_ab = ir_full(*g, {mb, 1}, ak + bk);
      ValueId inv_len = ir_full(*g, {mb, 1}, 1.0 / (bk - ak));
      ValueId xk = ir_binary(
          *g, OpKind::Mul,
          ir_binary(*g, OpKind::Sub, ir_binary(*g, OpKind::Mul, two, tk_col), sum_ab), inv_len);

      std::vector<ValueId> cols;
      cols.reserve(static_cast<size_t>(nk));
      ValueId t0 = ir_ones(*g, {mb, 1});
      cols.push_back(t0);
      if (nk >= 2) {
        cols.push_back(xk);
        ValueId two_xk = ir_binary(*g, OpKind::Mul, two, xk);
        for (int64_t m = 2; m < nk; ++m) {
          ValueId tm = ir_binary(*g, OpKind::Sub,
                                 ir_binary(*g, OpKind::Mul, two_xk, cols[static_cast<size_t>(m - 1)]),
                                 cols[static_cast<size_t>(m - 2)]);
          cols.push_back(tm);
        }
      }
      ValueId phi_2d = ir_concat(*g, cols, 1); // [mb, nk]
      Shape phi_s;
      for (int ax : args[k].batch_axes) phi_s.push_back(axes.size(ax));
      phi_s.push_back(nk);
      phis[k].val = ir_reshape(*g, phi_2d, phi_s);
      phis[k].batch_axes = args[k].batch_axes;
    }

    // Sequentially contract `c_bt` (`[(out_dim), n_0, ..., n_{d-1}]`) along n_0, n_1, ..., n_{d-1}!
    BatchedTensor cur = c_bt;
    const int64_t o_dim = (cf.out_dim > 0) ? cf.out_dim : 1;

    for (size_t k = 0; k < d; ++k) {
      int64_t nk = cf.grid_ns[k];
      int64_t r_rest = 1;
      for (size_t j = k + 1; j < d; ++j) r_rest *= cf.grid_ns[j];

      if (axes_disjoint(cur.batch_axes, phis[k].batch_axes)) {
        int64_t m_cb = 1;
        for (int ax : cur.batch_axes) m_cb *= axes.size(ax);
        int64_t m_bk = 1;
        for (int ax : phis[k].batch_axes) m_bk *= axes.size(ax);

        ValueId cur3 = ir_reshape(*g, cur.val, {m_cb * o_dim, nk, r_rest});
        ValueId cur2 =
            ir_reshape(*g, ir_permute(*g, cur3, {1, 0, 2}), {nk, m_cb * o_dim * r_rest});
        ValueId phi2 = ir_reshape(*g, phis[k].val, {m_bk, nk});
        ValueId mm = ir_matmul(*g, phi2, cur2); // [m_bk, m_cb * o_dim * r_rest]
        ValueId mm3 = ir_reshape(*g, mm, {m_bk, m_cb, o_dim * r_rest});
        ValueId perm3 = ir_permute(*g, mm3, {1, 0, 2}); // [m_cb, m_bk, o_dim * r_rest]

        std::vector<int> next_b = cur.batch_axes;
        next_b.insert(next_b.end(), phis[k].batch_axes.begin(), phis[k].batch_axes.end());
        Shape next_s;
        for (int ax : next_b) next_s.push_back(axes.size(ax));
        if (cf.out_dim > 0) next_s.push_back(cf.out_dim);
        for (size_t j = k + 1; j < d; ++j) next_s.push_back(cf.grid_ns[j]);

        cur.val = ir_reshape(*g, perm3, next_s);
        cur.batch_axes = std::move(next_b);
      } else {
        std::vector<int> ub = union_batch_axes(cur.batch_axes, phis[k].batch_axes);
        BatchedTensor ca = align_batch_axes(*g, cur, ub, axes);
        BatchedTensor pa = align_batch_axes(*g, phis[k], ub, axes);
        int64_t S = 1;
        for (int ax : ub) S *= axes.size(ax);

        ValueId ca4 = ir_reshape(*g, ca.val, {S, o_dim, nk, r_rest});
        ValueId ca3 = ir_reshape(*g, ir_permute(*g, ca4, {0, 2, 1, 3}), {S, nk, o_dim * r_rest});
        ValueId pa3 = ir_reshape(*g, pa.val, {S, 1, nk});
        ValueId bmm = ir_bmm(*g, pa3, ca3); // [S, 1, o_dim * r_rest]

        Shape next_s;
        for (int ax : ub) next_s.push_back(axes.size(ax));
        if (cf.out_dim > 0) next_s.push_back(cf.out_dim);
        for (size_t j = k + 1; j < d; ++j) next_s.push_back(cf.grid_ns[j]);

        cur.val = ir_reshape(*g, bmm, next_s);
        cur.batch_axes = std::move(ub);
      }
      cur.scalar_const.reset();
      cur.host_const.reset();
    }
    return cur;
  }

  // ------------------------------------------------------------------ Inner Bilevel Selections

  // Lowers an unconstrained quadratic / smooth inner selection directly into differentiable SSA IR!
  LVal eval_inner_bilevel_selection(const SelectionVal& sv) {
    inner_selection_seen = true;
    // the evaluations the rule itself makes are not the ones to check
    CompiledTarget* const sink = inner_sink;
    inner_sink = nullptr;
    struct RestoreSink {
      CompiledTarget*& at;
      CompiledTarget* was;
      ~RestoreSink() { at = was; }
    } restore_sink{inner_sink, sink};
    if (!sv.binder.constraints.empty()) {
      throw RefuseError("constrained inner bilevel selection is not supported");
    }

    // Collect inner decision slots
    std::vector<std::shared_ptr<SlotDef>> inner_slots;
    auto inner_env = sv.env->child();

    for (const auto& b : sv.binder.binds) {
      std::visit(
          [&](const auto& bn) {
            using BT = std::decay_t<decltype(bn)>;
            if constexpr (std::is_same_v<BT, BindVar>) {
              auto slot = std::make_shared<SlotDef>();
              slot->name = bn.name;
              slot->is_noise_probe = true;
              inner_slots.push_back(slot);
              inner_env->vars[bn.name] = SlotRefVal{slot};
            } else if constexpr (std::is_same_v<BT, BindType>) {
              auto slot = std::make_shared<SlotDef>();
              slot->name = bn.name;
              slot->shape = eval_shape_type(bn.type, sv.env);
              slot->is_noise_probe = true;
              inner_slots.push_back(slot);
              inner_env->vars[bn.name] = SlotRefVal{slot};
            } else {
              throw RefuseError("bounded inner bilevel selection variable is not supported");
            }
          },
          b->v);
    }

    std::set<std::string> seen;
    for (const auto& s : inner_slots) seen.insert(s->name);
    walk_expr(sv.binder.body, [&](const ExprPtr& sub) {
      if (auto* ep = std::get_if<EParam>(&sub->v)) {
        if (!seen.count(ep->name)) {
          seen.insert(ep->name);
          auto slot = std::make_shared<SlotDef>();
          slot->name = ep->name;
          slot->is_noise_probe = true;
          inner_slots.push_back(slot);
          inner_env->vars[ep->name] = SlotRefVal{slot};
        }
      }
    });

    if (inner_slots.size() != 1) {
      throw RefuseError("inner bilevel selection currently requires a single decision tensor");
    }
    auto slot = inner_slots[0];

    auto make_inner_body_env = [&](const LEnvPtr& base) -> LEnvPtr {
      if (sv.where_defs.empty()) return base;
      auto benv = base->child();
      bind_defs(benv, sv.where_defs);
      return benv;
    };

    // Infer inner slot shape if untyped (e.g. `R(l) = @ ||y - X ?w||^2 + l ||w||^2`)
    if (!slot->shape.has_value()) {
      bool prev_disc = discovery;
      bool prev_inferred = inferred;
      auto prev_uninit = uninit_slots;
      auto prev_touched = touched_slots;
      discovery = true;
      for (int pass = 0; pass < 4 && !slot->shape.has_value(); ++pass) {
        ++probe_depth;
        struct Dec {
          int& d;
          ~Dec() { --d; }
        } dec{probe_depth};
        (void)coerce_value(eval(sv.binder.body, make_inner_body_env(inner_env)));
      }
      discovery = prev_disc;
      inferred = prev_inferred;
      uninit_slots = std::move(prev_uninit);
      touched_slots = std::move(prev_touched);
      if (!slot->shape.has_value()) {
        if (discovery) return PoisonVal{};
        throw RefuseError("cannot infer inner selection variable shape '" + slot->name + "'");
      }
    }

    const Shape item_s = *slot->shape;
    const int64_t D = shape_numel(item_s);

    // During outer shape discovery, touch outer variables inside body once and return zero tensor!
    if (discovery) {
      BatchedTensor dummy;
      dummy.val = ir_zeros(*g, item_s);
      auto cenv = sv.env->child();
      cenv->vars[slot->name] = dummy;
      ++probe_depth;
      {
        struct Dec {
          int& d;
          ~Dec() { --d; }
        } dec{probe_depth};
        (void)coerce_value(eval(sv.binder.body, make_inner_body_env(cenv)));
      }
      return (sv.binder.kind == "min" || sv.binder.kind == "max") ? make_scalar(0.0) : dummy;
    }

    const bool maximize = (sv.binder.kind == "argmax" || sv.binder.kind == "max");

    // The steps to the answer evaluate the body at points that are not the
    // answer: a direction, 0, 1 or -1. What a subscript is there says nothing,
    // so it is judged only `at_answer`.
    bool held = false;
    auto eval_f_at = [&](const BatchedTensor& p_bt, bool& has_scan,
                         bool at_answer = false) -> BatchedTensor {
      size_t start_n = g->nodes.size();
      auto cenv = sv.env->child();
      cenv->vars[slot->name] = p_bt;
      LVal fv = coerce_value(eval(sv.binder.body, make_inner_body_env(cenv)));
      for (size_t idx = start_n; idx < g->nodes.size(); ++idx) {
        if (g->nodes[idx].op == OpKind::Scan) has_scan = true;
      }
      if (!at_answer && clear_subscripts_that_follow(*g, p_bt.val, start_n)) held = true;
      BatchedTensor fbt = require_tensor(fv, "inner selection objective");
      if (!fbt.item_shape(*g).empty()) {
        throw RefuseError("inner selection objective must be scalar");
      }
      if (maximize) {
        fbt.val = ir_unary(*g, OpKind::Neg, fbt.val);
        fbt.scalar_const.reset();
      }
      return fbt;
    };

    // Probe at p = 0 to discover enclosing batch axes (e.g. `E[T ~ tasks]` -> `[task_ax]`) and Scan presence!
    bool body_has_scan = false;
    // For an answer that is a point, nothing else evaluates the body there. The
    // nodes this adds are read by judge_subscripts only, and pruned after it.
    auto judge_at_answer = [&](const BatchedTensor& p_star) {
      if (!held || discovery || probe_depth > 0) return;
      const auto draws = mc_draws;
      const auto params = param_seed_counter, seeds = draw_seed_counter;
      bool dummy_s = false;
      (void)eval_f_at(p_star, dummy_s, /*at_answer=*/true);
      mc_draws = draws;
      param_seed_counter = params;
      draw_seed_counter = seeds;
    };
    BatchedTensor z0;
    z0.val = ir_zeros(*g, item_s);
    // the first look at the body: whatever it keeps for later is kept here
    inner_sink = (!discovery && probe_depth == 0) ? sink : nullptr;
    BatchedTensor f0 = eval_f_at(z0, body_has_scan);
    inner_sink = nullptr;
    std::vector<int> b_axes = f0.batch_axes;

    Shape full_p_shape;
    for (int ax : b_axes) full_p_shape.push_back(axes.size(ax));
    for (int64_t d : item_s) full_p_shape.push_back(d);

    // The graph that says whether `p_star` is an optimum at all: the objective a
    // step `delta` away from it, and its gradient there.
    auto record_check = [&](const BatchedTensor& p_star, bool with_grad) {
      if (!sink || discovery || probe_depth > 0) return;
      const std::string label = sv.binder.kind + "[" + slot->name + "]";
      if (g != &sink->inner_check_graph) {
        sink->inner_uncheckable = label;
        return;
      }
      InnerSelectionCheck chk;
      chk.label = label;
      chk.item = item_s;
      chk.delta_name = "__inner_delta" + std::to_string(sink->inner_checks.size());
      IRNode dn;
      dn.op = OpKind::Input;
      dn.name = chk.delta_name;
      dn.shape = item_s;
      const ValueId delta = g->add_node(std::move(dn));
      InputSpec is;
      is.name = chk.delta_name;
      is.value_id = delta;
      is.shape = item_s;
      is.default_values.assign(static_cast<size_t>(D), 0.0);
      g->inputs.push_back(std::move(is));

      BatchedTensor at;
      at.val = ir_binary(*g, OpKind::Add, p_star.val, ir_broadcast(*g, delta, full_p_shape));
      at.batch_axes = b_axes;
      sink->inner_checks.push_back(chk);
      const size_t mine = sink->inner_checks.size() - 1;
      inner_sink = sink;  // a selection inside this one is checked here, at this one's answer
      bool dummy_s = false;
      BatchedTensor f_bt = align_batch_axes(*g, eval_f_at(at, dummy_s), b_axes, axes);
      inner_sink = nullptr;
      auto add_out = [&](ValueId v) {
        g->outputs.push_back(v);
        return static_cast<int>(g->outputs.size()) - 1;
      };
      sink->inner_checks[mine].value_out = add_out(f_bt.val);
      sink->inner_checks[mine].point_out = add_out(p_star.val);
      if (with_grad) {
        ValueId seed = ir_ones(*g, g->node(f_bt.val).shape);
        sink->inner_checks[mine].grad_out =
            add_out(build_vjp(*g, f_bt.val, seed, {at.val}, 1.0)[0]);
      }
    };

    // Fast exact 3-point parabola vertex formula for 1D scalar inner selection (`D == 1`)!
    // Uses ZERO `ScanBwd` nodes in the forward graph, so outer BPTT (`bilevel/oscillator.sel`)
    // differentiates through `OpKind::Scan` cleanly without second-order `ScanBwd`!
    if (D == 1 && body_has_scan) {
      BatchedTensor p_pos, p_neg;
      p_pos.val = ir_ones(*g, full_p_shape);
      p_pos.batch_axes = b_axes;
      p_neg.val = ir_full(*g, full_p_shape, -1.0);
      p_neg.batch_axes = b_axes;

      bool dummy_s = false;
      BatchedTensor f_pos = align_batch_axes(*g, eval_f_at(p_pos, dummy_s), b_axes, axes);
      BatchedTensor f_neg = align_batch_axes(*g, eval_f_at(p_neg, dummy_s), b_axes, axes);
      BatchedTensor f_zero = align_batch_axes(*g, f0, b_axes, axes);

      // p* = -(f(1) - f(-1)) / (2 * (f(1) + f(-1) - 2*f(0)))
      Shape bs = g->node(f_zero.val).shape;
      ValueId num = ir_binary(*g, OpKind::Sub, f_neg.val, f_pos.val);
      ValueId two_f0 = ir_binary(*g, OpKind::Mul, ir_full(*g, bs, 2.0), f_zero.val);
      ValueId curvature = ir_binary(
          *g, OpKind::Sub, ir_binary(*g, OpKind::Add, f_pos.val, f_neg.val), two_f0);
      ValueId denom = ir_binary(*g, OpKind::Mul, ir_full(*g, bs, 2.0), curvature);
      ValueId p_star_scalar = ir_binary(*g, OpKind::Div, num, denom);

      BatchedTensor p_star;
      p_star.val = ir_reshape(*g, p_star_scalar, full_p_shape);
      p_star.batch_axes = b_axes;
      record_check(p_star, /*with_grad=*/false);
      if (sv.binder.kind == "min" || sv.binder.kind == "max") {
        BatchedTensor f_opt = eval_f_at(p_star, dummy_s, /*at_answer=*/true);
        if (maximize) f_opt.val = ir_unary(*g, OpKind::Neg, f_opt.val);
        return f_opt;
      }
      judge_at_answer(p_star);
      return p_star;
    }

    // Vectorized Unrolled Conjugate Gradient in SSA IR (exact in D steps on strongly convex quadratics!)
    auto grad_at = [&](ValueId p_val) -> ValueId {
      IRNode zn;
      zn.op = OpKind::Reshape;
      zn.shape = full_p_shape;
      zn.inputs = {p_val};
      ValueId z_id = g->add_node(std::move(zn));

      BatchedTensor z_bt;
      z_bt.val = z_id;
      z_bt.batch_axes = b_axes;
      bool dummy_s = false;
      BatchedTensor f_bt = align_batch_axes(*g, eval_f_at(z_bt, dummy_s), b_axes, axes);
      ValueId seed = ir_ones(*g, g->node(f_bt.val).shape);
      return build_vjp(*g, f_bt.val, seed, {z_id}, 1.0)[0];
    };

    auto sum_item = [&](ValueId v) -> ValueId {
      ValueId cur = v;
      for (int k = static_cast<int>(item_s.size()) - 1; k >= 0; --k) {
        cur = ir_reduce(*g, OpKind::ReduceSum, cur, static_cast<int>(b_axes.size()) + k, true);
      }
      return cur; // shape has 1s on all item_s axes, ready to broadcast to full_p_shape!
    };

    ValueId p_cur = ir_zeros(*g, full_p_shape);
    ValueId g0 = grad_at(p_cur);
    ValueId r_cur = ir_unary(*g, OpKind::Neg, g0);
    ValueId d_cur = r_cur;
    ValueId rr_cur = sum_item(ir_binary(*g, OpKind::Mul, r_cur, r_cur));
    Shape unit_s = g->node(rr_cur).shape;
    ValueId tiny = ir_full(*g, unit_s, 1e-30);
    ValueId zero_u = ir_zeros(*g, unit_s);

    int cg_steps = static_cast<int>(std::min<int64_t>(D, 32));
    for (int k = 0; k < cg_steps; ++k) {
      // Exact quadratic Hessian-vector product: H d = grad(d) - grad(0) = grad(d) - g0!
      ValueId gd = grad_at(d_cur);
      ValueId Hd = ir_binary(*g, OpKind::Sub, gd, g0);
      ValueId dHd = sum_item(ir_binary(*g, OpKind::Mul, d_cur, Hd));
      ValueId pos = ir_binary(*g, OpKind::CmpLt, tiny, dHd);
      ValueId safe_dHd = ir_where(*g, pos, dHd, ir_ones(*g, unit_s));
      ValueId alpha_u = ir_where(*g, pos, ir_binary(*g, OpKind::Div, rr_cur, safe_dHd), zero_u);
      ValueId alpha = ir_broadcast(*g, alpha_u, full_p_shape);

      p_cur = ir_binary(*g, OpKind::Add, p_cur, ir_binary(*g, OpKind::Mul, alpha, d_cur));
      if (k + 1 < cg_steps) {
        ValueId r_next =
            ir_binary(*g, OpKind::Sub, r_cur, ir_binary(*g, OpKind::Mul, alpha, Hd));
        ValueId rr_next = sum_item(ir_binary(*g, OpKind::Mul, r_next, r_next));
        ValueId r_pos = ir_binary(*g, OpKind::CmpLt, tiny, rr_cur);
        ValueId safe_rr = ir_where(*g, r_pos, rr_cur, ir_ones(*g, unit_s));
        ValueId beta_u =
            ir_where(*g, r_pos, ir_binary(*g, OpKind::Div, rr_next, safe_rr), zero_u);
        ValueId beta = ir_broadcast(*g, beta_u, full_p_shape);
        d_cur = ir_binary(*g, OpKind::Add, r_next, ir_binary(*g, OpKind::Mul, beta, d_cur));
        r_cur = r_next;
        rr_cur = rr_next;
      }
    }

    BatchedTensor p_star;
    p_star.val = p_cur;
    p_star.batch_axes = b_axes;
    record_check(p_star, /*with_grad=*/true);
    if (sv.binder.kind == "min" || sv.binder.kind == "max") {
      bool dummy_s = false;
      BatchedTensor f_opt = eval_f_at(p_star, dummy_s, /*at_answer=*/true);
      if (maximize) f_opt.val = ir_unary(*g, OpKind::Neg, f_opt.val);
      return f_opt;
    }
    judge_at_answer(p_star);
    return p_star;
  }

  // ------------------------------------------------------------------ Tensor Operations

  // General rank-(>=1) @ rank-(>=1) tensor contraction: [A..., K] @ [K, B...] -> [A..., B...]
  BatchedTensor apply_tensors(const BatchedTensor& f, const BatchedTensor& x) {
    Shape sf = f.item_shape(*g);
    Shape sx = x.item_shape(*g);
    if (sf.empty() || sx.empty()) {
      return arith_tensors("*", f, x);
    }
    if (sf.back() != sx.front()) {
      throw RefuseError("cannot apply tensor of shape " + format_shape(sf) + " to shape " +
                        format_shape(sx) + " (" + std::to_string(sf.back()) +
                        " != " + std::to_string(sx.front()) + ")");
    }
    if (sf.size() == 1 && sx.size() == 1) {
      return contract_tensors(f, x);
    }

    const int64_t K = sf.back();
    Shape a_dims(sf.begin(), sf.end() - 1);
    Shape b_dims(sx.begin() + 1, sx.end());
    const int64_t M = shape_numel(a_dims);
    const int64_t N = shape_numel(b_dims);

    // Fast unbatched-f applied to batched-x when sx is 1D (`W x` across batch rows!)
    if (f.batch_axes.empty() && N == 1) {
      if (x.batch_axes.empty()) {
        ValueId f2 = ir_reshape(*g, f.val, {M, K});
        ValueId x2 = ir_reshape(*g, x.val, {K, 1});
        ValueId y2 = ir_matmul(*g, f2, x2);
        BatchedTensor out;
        out.val = ir_reshape(*g, y2, a_dims);
        return out;
      } else {
        int64_t nb = 1;
        Shape out_s;
        for (int a : x.batch_axes) {
          int64_t d = axes.size(a);
          nb *= d;
          out_s.push_back(d);
        }
        out_s.insert(out_s.end(), a_dims.begin(), a_dims.end());
        ValueId x2 = ir_reshape(*g, x.val, {nb, K});
        ValueId ft = ir_permute(*g, ir_reshape(*g, f.val, {M, K}), {1, 0});
        ValueId y2 = ir_matmul(*g, x2, ft);
        BatchedTensor out;
        out.val = ir_reshape(*g, y2, out_s);
        out.batch_axes = x.batch_axes;
        return out;
      }
    }

    if (f.batch_axes.empty() && x.batch_axes.empty()) {
      ValueId f2 = ir_reshape(*g, f.val, {M, K});
      ValueId x2 = ir_reshape(*g, x.val, {K, N});
      Shape out_s = a_dims;
      out_s.insert(out_s.end(), b_dims.begin(), b_dims.end());
      BatchedTensor out;
      out.val = ir_reshape(*g, ir_matmul(*g, f2, x2), out_s);
      return out;
    }

    // The general case: f and x each carry batch axes. An axis they share is a
    // true batch (one product per index). An axis only one of them has is not:
    // it folds into that operand's side of the product. So
    //     f [shared, f-only, a_dims, K]  ->  [S, F*M, K]
    //     x [shared, x-only, K, b_dims]  ->  [S, X, K] (b_dims empty), or [S, K, X*N]
    // and one product per shared index does all of it. Nothing is broadcast:
    // a weight applied at every position of a batch stays one copy of itself.
    // (Aligning both to the union of the axes first made a copy of f for every
    // x-only index: for an attention weight, one per row and position.)
    std::vector<int> shared, f_only, x_only;
    for (int ax : f.batch_axes) {
      if (std::find(x.batch_axes.begin(), x.batch_axes.end(), ax) != x.batch_axes.end()) {
        shared.push_back(ax);
      } else {
        f_only.push_back(ax);
      }
    }
    for (int ax : x.batch_axes) {
      if (std::find(shared.begin(), shared.end(), ax) == shared.end()) x_only.push_back(ax);
    }
    std::vector<int> ord_f = shared;
    ord_f.insert(ord_f.end(), f_only.begin(), f_only.end());
    std::vector<int> ord_x = shared;
    ord_x.insert(ord_x.end(), x_only.begin(), x_only.end());
    BatchedTensor fa = align_batch_axes(*g, f, ord_f, axes);   // a permutation at most
    BatchedTensor xa = align_batch_axes(*g, x, ord_x, axes);

    int64_t S = 1, F = 1, X = 1;
    Shape shared_s, f_only_s, x_only_s;
    for (int ax : shared) {
      S *= axes.size(ax);
      shared_s.push_back(axes.size(ax));
    }
    for (int ax : f_only) {
      F *= axes.size(ax);
      f_only_s.push_back(axes.size(ax));
    }
    for (int ax : x_only) {
      X *= axes.size(ax);
      x_only_s.push_back(axes.size(ax));
    }
    auto product = [&](ValueId lhs, ValueId rhs, int64_t rows, int64_t inner, int64_t cols) {
      if (S == 1) {
        return ir_matmul(*g, ir_reshape(*g, lhs, {rows, inner}), ir_reshape(*g, rhs, {inner, cols}));
      }
      return ir_bmm(*g, ir_reshape(*g, lhs, {S, rows, inner}),
                    ir_reshape(*g, rhs, {S, inner, cols}));
    };

    BatchedTensor out;
    Shape laid = shared_s;        // the layout the product comes out in
    if (N == 1) {
      // y^T = x^T f^T: the small operand (the weight) is the one transposed
      ValueId f3 = ir_reshape(*g, fa.val, {S, F * M, K});
      ValueId ft = ir_permute(*g, f3, {0, 2, 1});                       // [S, K, F*M]
      ValueId y = product(xa.val, ft, X, K, F * M);                      // [S, X, F*M]
      laid.insert(laid.end(), x_only_s.begin(), x_only_s.end());
      laid.insert(laid.end(), f_only_s.begin(), f_only_s.end());
      laid.insert(laid.end(), a_dims.begin(), a_dims.end());
      laid.insert(laid.end(), b_dims.begin(), b_dims.end());
      out.val = ir_reshape(*g, y, laid);
      out.batch_axes = shared;
      out.batch_axes.insert(out.batch_axes.end(), x_only.begin(), x_only.end());
      out.batch_axes.insert(out.batch_axes.end(), f_only.begin(), f_only.end());
      return out;
    }

    // x's own batch axes move behind K, so that they sit on the column side
    ValueId xk = xa.val;
    if (!x_only.empty()) {
      std::vector<int> perm;
      const int ns = static_cast<int>(shared.size());
      const int nx = static_cast<int>(x_only.size());
      const int nb = static_cast<int>(b_dims.size());
      for (int i = 0; i < ns; ++i) perm.push_back(i);
      perm.push_back(ns + nx);                                           // K
      for (int i = 0; i < nx; ++i) perm.push_back(ns + i);
      for (int i = 0; i < nb; ++i) perm.push_back(ns + nx + 1 + i);
      xk = ir_permute(*g, xk, perm);
    }
    ValueId y = product(fa.val, xk, F * M, K, X * N);                    // [S, F*M, X*N]
    laid.insert(laid.end(), f_only_s.begin(), f_only_s.end());
    laid.insert(laid.end(), a_dims.begin(), a_dims.end());
    laid.insert(laid.end(), x_only_s.begin(), x_only_s.end());
    laid.insert(laid.end(), b_dims.begin(), b_dims.end());
    ValueId yl = ir_reshape(*g, y, laid);
    if (!x_only.empty() && !a_dims.empty()) {
      // [shared, f-only, a_dims, x-only, b_dims] -> [shared, f-only, x-only, a_dims, b_dims]
      std::vector<int> perm;
      const int ns = static_cast<int>(shared.size()), nf = static_cast<int>(f_only.size());
      const int na = static_cast<int>(a_dims.size()), nx = static_cast<int>(x_only.size());
      const int nb = static_cast<int>(b_dims.size());
      for (int i = 0; i < ns + nf; ++i) perm.push_back(i);
      for (int i = 0; i < nx; ++i) perm.push_back(ns + nf + na + i);
      for (int i = 0; i < na; ++i) perm.push_back(ns + nf + i);
      for (int i = 0; i < nb; ++i) perm.push_back(ns + nf + na + nx + i);
      yl = ir_permute(*g, yl, perm);
    }
    out.val = yl;
    out.batch_axes = shared;
    out.batch_axes.insert(out.batch_axes.end(), f_only.begin(), f_only.end());
    out.batch_axes.insert(out.batch_axes.end(), x_only.begin(), x_only.end());
    return out;
  }

  BatchedTensor contract_tensors(const BatchedTensor& a, const BatchedTensor& b) {
    Shape sa = a.item_shape(*g);
    Shape sb = b.item_shape(*g);
    if (sa.empty() || sb.empty()) return arith_tensors("*", a, b);
    if (sa != sb) return apply_tensors(a, b);

    int64_t K = shape_numel(sa);
    std::vector<int> b_shared, b_a, b_b;
    for (int ax : a.batch_axes) {
      if (std::find(b.batch_axes.begin(), b.batch_axes.end(), ax) != b.batch_axes.end()) {
        b_shared.push_back(ax);
      } else {
        b_a.push_back(ax);
      }
    }
    for (int ax : b.batch_axes) {
      if (std::find(b_shared.begin(), b_shared.end(), ax) == b_shared.end()) {
        b_b.push_back(ax);
      }
    }

    std::vector<int> ord_a = b_shared;
    ord_a.insert(ord_a.end(), b_a.begin(), b_a.end());
    std::vector<int> ord_b = b_shared;
    ord_b.insert(ord_b.end(), b_b.begin(), b_b.end());

    BatchedTensor aa = align_batch_axes(*g, a, ord_a, axes);
    BatchedTensor bb = align_batch_axes(*g, b, ord_b, axes);

    int64_t S = 1, M = 1, N = 1;
    Shape out_s;
    for (int ax : b_shared) {
      int64_t d = axes.size(ax);
      S *= d;
      out_s.push_back(d);
    }
    for (int ax : b_a) {
      int64_t d = axes.size(ax);
      M *= d;
      out_s.push_back(d);
    }
    for (int ax : b_b) {
      int64_t d = axes.size(ax);
      N *= d;
      out_s.push_back(d);
    }

    ValueId out_id = -1;
    if (S == 1) {
      ValueId a2 = ir_reshape(*g, aa.val, {M, K});
      ValueId b2 = ir_permute(*g, ir_reshape(*g, bb.val, {N, K}), {1, 0});
      out_id = ir_reshape(*g, ir_matmul(*g, a2, b2), out_s);
    } else {
      ValueId a3 = ir_reshape(*g, aa.val, {S, M, K});
      ValueId b3 = ir_permute(*g, ir_reshape(*g, bb.val, {S, N, K}), {0, 2, 1});
      out_id = ir_reshape(*g, ir_bmm(*g, a3, b3), out_s);
    }

    BatchedTensor out;
    out.val = out_id;
    out.batch_axes = b_shared;
    out.batch_axes.insert(out.batch_axes.end(), b_a.begin(), b_a.end());
    out.batch_axes.insert(out.batch_axes.end(), b_b.begin(), b_b.end());
    return out;
  }

  std::optional<BatchedTensor> try_contract_over_axes(
      const BatchedTensor& u, const BatchedTensor& v, const std::vector<int>& contract_axes) {
    if (contract_axes.empty()) return std::nullopt;
    auto in_contract = [&](int ax) {
      return std::find(contract_axes.begin(), contract_axes.end(), ax) != contract_axes.end();
    };
    for (int cax : contract_axes) {
      bool u_has = std::find(u.batch_axes.begin(), u.batch_axes.end(), cax) != u.batch_axes.end();
      bool v_has = std::find(v.batch_axes.begin(), v.batch_axes.end(), cax) != v.batch_axes.end();
      if (!u_has || !v_has) return std::nullopt;
    }

    Shape iu = u.item_shape(*g);
    Shape iv = v.item_shape(*g);
    if (!iu.empty() && !iv.empty()) return std::nullopt;
    if (!iu.empty()) return try_contract_over_axes(v, u, contract_axes);

    int64_t K = 1;
    for (int cax : contract_axes) K *= axes.size(cax);
    std::vector<int> b_shared, b_u, b_v;
    for (int ax : u.batch_axes) {
      if (in_contract(ax)) continue;
      if (std::find(v.batch_axes.begin(), v.batch_axes.end(), ax) != v.batch_axes.end()) {
        b_shared.push_back(ax);
      } else {
        b_u.push_back(ax);
      }
    }
    for (int ax : v.batch_axes) {
      if (in_contract(ax)) continue;
      if (std::find(b_shared.begin(), b_shared.end(), ax) == b_shared.end()) {
        b_v.push_back(ax);
      }
    }

    std::vector<int> ord_u = b_shared;
    ord_u.insert(ord_u.end(), b_u.begin(), b_u.end());
    ord_u.insert(ord_u.end(), contract_axes.begin(), contract_axes.end());

    std::vector<int> ord_v = b_shared;
    ord_v.insert(ord_v.end(), contract_axes.begin(), contract_axes.end());
    ord_v.insert(ord_v.end(), b_v.begin(), b_v.end());

    BatchedTensor ua = align_batch_axes(*g, u, ord_u, axes);
    BatchedTensor va = align_batch_axes(*g, v, ord_v, axes);

    int64_t S = 1, M = 1, N = shape_numel(iv);
    Shape out_s;
    for (int ax : b_shared) {
      int64_t d = axes.size(ax);
      S *= d;
      out_s.push_back(d);
    }
    for (int ax : b_u) {
      int64_t d = axes.size(ax);
      M *= d;
      out_s.push_back(d);
    }
    for (int ax : b_v) {
      int64_t d = axes.size(ax);
      N *= d;
      out_s.push_back(d);
    }
    for (int64_t d : iv) out_s.push_back(d);

    ValueId out_id = -1;
    if (S == 1) {
      ValueId u2 = ir_reshape(*g, ua.val, {M, K});
      ValueId v2 = ir_reshape(*g, va.val, {K, N});
      out_id = ir_reshape(*g, ir_matmul(*g, u2, v2), out_s);
    } else {
      ValueId u3 = ir_reshape(*g, ua.val, {S, M, K});
      ValueId v3 = ir_reshape(*g, va.val, {S, K, N});
      out_id = ir_reshape(*g, ir_bmm(*g, u3, v3), out_s);
    }

    BatchedTensor out;
    out.val = out_id;
    out.batch_axes = b_shared;
    out.batch_axes.insert(out.batch_axes.end(), b_u.begin(), b_u.end());
    out.batch_axes.insert(out.batch_axes.end(), b_v.begin(), b_v.end());
    return out;
  }

  std::optional<BatchedTensor> try_contract_over_axis(const BatchedTensor& u,
                                                      const BatchedTensor& v, int contract_ax) {
    return try_contract_over_axes(u, v, {contract_ax});
  }

  BatchedTensor arith_tensors(const std::string& op, const BatchedTensor& a,
                              const BatchedTensor& b) {
    if (op == ".") return contract_tensors(a, b);

    int next_pure_ax = -1;
    int64_t next_pure_off = 0;
    if ((op == "+" || op == "-") && a.pure_axis_id >= 0 && b.scalar_const.has_value()) {
      double cv = *b.scalar_const;
      if (std::floor(cv) == cv) {
        int64_t ci = static_cast<int64_t>(cv);
        next_pure_ax = a.pure_axis_id;
        next_pure_off = (op == "+") ? (a.pure_axis_offset + ci) : (a.pure_axis_offset - ci);
      }
    }

    std::optional<double> sc;
    if (a.scalar_const.has_value() && b.scalar_const.has_value() && a.batch_axes.empty() &&
        b.batch_axes.empty()) {
      double va = *a.scalar_const, vb = *b.scalar_const;
      if (op == "+") sc = va + vb;
      else if (op == "-") sc = va - vb;
      else if (op == "*") sc = va * vb;
      else if (op == "/") sc = va / vb;
      else if (op == "^" || op == "**") {
        if (va < 0.0 && std::isfinite(va) && std::isfinite(vb) && vb != std::floor(vb) &&
            !discovery && probe_depth == 0) {
          std::ostringstream os;
          os << "(" << va << ")^" << vb << " is a complex number, and only real ones are supported";
          throw RefuseError(os.str());
        }
        sc = std::pow(va, vb);
      }
      else if (op == "=") sc = (va == vb) ? 1.0 : 0.0;
      else if (op == "!=") sc = (va != vb) ? 1.0 : 0.0;
      else if (op == "<") sc = (va < vb) ? 1.0 : 0.0;
      else if (op == "<=") sc = (va <= vb) ? 1.0 : 0.0;
      else if (op == ">") sc = (va > vb) ? 1.0 : 0.0;
      else if (op == ">=") sc = (va >= vb) ? 1.0 : 0.0;
      if (sc.has_value()) return make_scalar(*sc);
    }

    auto [aa, bb] = align_pair(*g, a, b, axes);
    ValueId res_id = -1;
    if (op == "+") res_id = ir_binary(*g, OpKind::Add, aa.val, bb.val);
    else if (op == "-") res_id = ir_binary(*g, OpKind::Sub, aa.val, bb.val);
    else if (op == "*") res_id = ir_binary(*g, OpKind::Mul, aa.val, bb.val);
    else if (op == "/") res_id = ir_binary(*g, OpKind::Div, aa.val, bb.val);
    else if (op == "^" || op == "**") res_id = ir_binary(*g, OpKind::Pow, aa.val, bb.val);
    else if (op == "=") res_id = ir_binary(*g, OpKind::CmpEq, aa.val, bb.val);
    else if (op == "!=") res_id = ir_binary(*g, OpKind::CmpNe, aa.val, bb.val);
    else if (op == "<") res_id = ir_binary(*g, OpKind::CmpLt, aa.val, bb.val);
    else if (op == "<=") res_id = ir_binary(*g, OpKind::CmpLe, aa.val, bb.val);
    else if (op == ">") res_id = ir_binary(*g, OpKind::CmpLt, bb.val, aa.val);
    else if (op == ">=") res_id = ir_binary(*g, OpKind::CmpLe, bb.val, aa.val);
    else if (op == "and") res_id = ir_binary(*g, OpKind::Mul, aa.val, bb.val);
    else if (op == "or") {
      ValueId sum = ir_binary(*g, OpKind::Add, aa.val, bb.val);
      ValueId zero = ir_zeros(*g, g->node(sum).shape);
      res_id = ir_binary(*g, OpKind::CmpLt, zero, sum);
    } else {
      throw RefuseError("unsupported binary operator '" + op + "'");
    }

    BatchedTensor out;
    out.val = res_id;
    out.batch_axes = aa.batch_axes;
    out.pure_axis_id = next_pure_ax;
    out.pure_axis_offset = next_pure_off;
    return out;
  }

  LVal eval_arith(const std::string& op, const LVal& raw_a, const LVal& raw_b) {
    if (is_probe(raw_a) || is_probe(raw_b)) {
      if ((op == "+" || op == "-") && is_probe(raw_a)) {
        LVal cb = coerce_value(raw_b);
        if (auto* bt = std::get_if<BatchedTensor>(&cb.v)) {
          if (bt->scalar_const.has_value() && std::floor(*bt->scalar_const) == *bt->scalar_const) {
            auto pv = std::get<ProbeVal>(raw_a.v);
            int64_t k = static_cast<int64_t>(*bt->scalar_const);
            return ProbeVal{pv.rec, op == "+" ? (pv.offset + k) : (pv.offset - k)};
          }
        }
      }
      if (op == "+" && is_probe(raw_b)) {
        LVal ca = coerce_value(raw_a);
        if (auto* bt = std::get_if<BatchedTensor>(&ca.v)) {
          if (bt->scalar_const.has_value() && std::floor(*bt->scalar_const) == *bt->scalar_const) {
            auto pv = std::get<ProbeVal>(raw_b.v);
            int64_t k = static_cast<int64_t>(*bt->scalar_const);
            return ProbeVal{pv.rec, pv.offset + k};
          }
        }
      }
    }

    // Function algebra (`f + g`, `f - g`, `c * f`, `f * c`, `f / c`)
    auto* fa = std::get_if<std::shared_ptr<FnVal>>(&raw_a.v);
    auto* fb = std::get_if<std::shared_ptr<FnVal>>(&raw_b.v);
    if (fa || fb) {
      if (fa && fb && (op == "+" || op == "-" || op == "*")) {
        return std::make_shared<FnVal>(FnArithFn{op, *fa, *fb, 1.0, false});
      }
      if (fa && !fb && (op == "*" || op == "/" || op == "+" || op == "-")) {
        LVal cb = coerce_value(raw_b);
        if (auto* btb = std::get_if<BatchedTensor>(&cb.v)) {
          if (btb->scalar_const.has_value()) {
            return std::make_shared<FnVal>(FnArithFn{op, *fa, nullptr, *btb->scalar_const, false});
          }
        }
      }
      if (!fa && fb && (op == "*" || op == "+" || op == "-")) {
        LVal ca = coerce_value(raw_a);
        if (auto* bta = std::get_if<BatchedTensor>(&ca.v)) {
          if (bta->scalar_const.has_value()) {
            return std::make_shared<FnVal>(FnArithFn{op, *fb, nullptr, *bta->scalar_const, true});
          }
        }
      }
    }

    LVal a = coerce_value(raw_a);
    LVal b = coerce_value(raw_b);
    if (is_poison(a) || is_poison(b)) return PoisonVal{};

    bool ua = is_uninit(a), ub = is_uninit(b);
    if (ua || ub) {
      if ((op == "*" || op == "/") && ua && !ub) {
        auto bt_b = require_tensor(b, op);
        if (bt_b.item_shape(*g).empty()) return a;
      }
      if (op == "*" && ub && !ua) {
        auto bt_a = require_tensor(a, op);
        if (bt_a.item_shape(*g).empty()) return b;
      }
      if (ua && ub) {
        if (op == "+" || op == "-") return a;
        return PoisonVal{};
      }
      if (ua) {
        auto bt_b = require_tensor(b, op);
        a = infer_slot(std::get<UninitVal>(a.v).slot, bt_b.item_shape(*g));
      } else if (ub) {
        auto bt_a = require_tensor(a, op);
        b = infer_slot(std::get<UninitVal>(b.v).slot, bt_a.item_shape(*g));
      }
    }

    return arith_tensors(op, require_tensor(a, op), require_tensor(b, op));
  }

  // Evaluates density or log-density of a distribution `dist` at `raw_x`
  LVal eval_dist_density(const LVal& dist, const LVal& raw_x, bool take_log) {
    LVal xv = coerce_value(raw_x);
    if (is_poison(xv) || is_uninit(xv)) return PoisonVal{};
    BatchedTensor x = require_tensor(xv, "distribution density argument");

    if (auto* dd = std::get_if<DiscreteDistVal>(&dist.v)) {
      if (!x.item_shape(*g).empty()) {
        throw RefuseError("discrete distribution density takes a scalar outcome index");
      }
      BatchedTensor shifted =
          (dd->lo == 0) ? x : arith_tensors("-", x, make_scalar(static_cast<double>(dd->lo)));
      const BatchedTensor& tbl = take_log ? dd->log_probs : dd->probs;
      Shape ps = tbl.item_shape(*g);
      int64_t axis_len = ps[0];

      if (tbl.batch_axes.empty()) {
        BatchedTensor out;
        out.val = ir_gather(*g, tbl.val, shifted.val, 0);
        out.batch_axes = shifted.batch_axes;
        return out;
      }
      std::vector<int> ub = union_batch_axes(tbl.batch_axes, shifted.batch_axes);
      BatchedTensor ta = align_batch_axes(*g, tbl, ub, axes);
      BatchedTensor sa = align_batch_axes(*g, shifted, ub, axes);
      int ir_ax = static_cast<int>(ub.size());
      ValueId oh = ir_one_hot(*g, sa.val, axis_len);
      ValueId prod = ir_binary(*g, OpKind::Mul, ta.val, oh);
      BatchedTensor out;
      out.val = ir_reduce(*g, OpKind::ReduceSum, prod, ir_ax, false);
      out.batch_axes = ub;
      return out;
    }

    if (std::holds_alternative<NormalFamilyVal>(dist.v) ||
        std::holds_alternative<NormalDistVal>(dist.v)) {
      BatchedTensor mu = make_scalar(0.0);
      BatchedTensor sig = make_scalar(1.0);
      if (auto* nd = std::get_if<NormalDistVal>(&dist.v)) {
        mu = nd->mu;
        sig = nd->sigma;
      }
      BatchedTensor z = arith_tensors("/", arith_tensors("-", x, mu), sig);
      BatchedTensor z2 = arith_tensors("*", z, z);
      BatchedTensor lsig = require_tensor(call_builtin("log", {sig}), "log sigma");
      BatchedTensor term =
          arith_tensors("-", arith_tensors("-", arith_tensors("*", make_scalar(-0.5), z2), lsig),
                        make_scalar(0.5 * std::log(2.0 * kPi)));
      BatchedTensor lp = require_tensor(call_builtin("sum", {term}), "normal log-density");
      return take_log ? LVal(lp) : call_builtin("exp", {lp});
    }

    if (std::holds_alternative<UniformFamilyVal>(dist.v) ||
        std::holds_alternative<UniformDistVal>(dist.v)) {
      BatchedTensor lo = make_scalar(0.0), hi = make_scalar(1.0);
      if (auto* ud = std::get_if<UniformDistVal>(&dist.v)) {
        lo = ud->lo;
        hi = ud->hi;
      }
      BatchedTensor width = arith_tensors("-", hi, lo);
      BatchedTensor lwidth = require_tensor(call_builtin("log", {width}), "uniform log-density");
      BatchedTensor neg_lw;
      neg_lw.val = ir_unary(*g, OpKind::Neg, lwidth.val);
      neg_lw.batch_axes = lwidth.batch_axes;
      BatchedTensor lp = require_tensor(call_builtin("sum", {neg_lw}), "uniform log-density");
      return take_log ? LVal(lp) : call_builtin("exp", {lp});
    }

    throw RefuseError("value is not a probability distribution");
  }

  // Works an argument out again, in whatever graph is being built then.
  using ArgSource = std::function<LVal()>;

  LVal apply_fn_or_tensor(const LVal& raw_f, const LVal& raw_x, const ArgSource& x_src = nullptr) {
    // Distribution densities (`pi(W, c) a`, `N(mu, s) x`, `(log pi(W, c)) a`, `(log N(mu, s)) x`)
    if (auto* ld = std::get_if<LogDensityVal>(&raw_f.v)) {
      return eval_dist_density(*ld->dist, raw_x, /*take_log=*/true);
    }
    if (std::holds_alternative<DiscreteDistVal>(raw_f.v) ||
        std::holds_alternative<NormalFamilyVal>(raw_f.v) ||
        std::holds_alternative<NormalDistVal>(raw_f.v) ||
        std::holds_alternative<UniformFamilyVal>(raw_f.v) ||
        std::holds_alternative<UniformDistVal>(raw_f.v)) {
      return eval_dist_density(raw_f, raw_x, /*take_log=*/false);
    }

    if (auto* fn_ptr = std::get_if<std::shared_ptr<FnVal>>(&raw_f.v)) {
      const FnVal& fn = **fn_ptr;
      if (auto* x_fn = std::get_if<std::shared_ptr<FnVal>>(&raw_x.v)) {
        if (auto* bf = std::get_if<BuiltinFn>(&fn.v)) {
          if (bf->name == "map") return call_fn(*fn_ptr, {raw_x});
        }
        if (auto* cf = std::get_if<ClosureFn>(&fn.v)) {
          if (cf->name == "dx" || cf->name == "dy" || cf->name == "lap" || cf->name == "lap3" ||
              cf->name == "div" || cf->name == "div3" || cf->name == "curl") {
            return call_fn(*fn_ptr, {raw_x});
          }
        }
        return std::make_shared<FnVal>(ComposeFn{{*x_fn, *fn_ptr}});
      }
      if (auto* tup = std::get_if<TupleVal>(&raw_x.v)) {
        return call_fn(*fn_ptr, tup->items, item_sources(x_src, tup->items.size()));
      }
      return call_fn(*fn_ptr, {raw_x}, {x_src});
    }

    if (is_probe(raw_f) || is_probe(raw_x)) {
      return eval_arith("*", raw_f, raw_x);
    }

    LVal f = coerce_value(raw_f);
    LVal x = coerce_value(raw_x);
    if (is_poison(f) || is_poison(x)) return PoisonVal{};
    if (is_uninit(f)) return PoisonVal{};
    if (is_uninit(x)) {
      BatchedTensor bf = require_tensor(f, "juxtaposition");
      Shape sf = bf.item_shape(*g);
      if (sf.empty()) return x;
      x = infer_slot(std::get<UninitVal>(x.v).slot, {sf.back()});
    }
    return apply_tensors(require_tensor(f, "juxtaposition"), require_tensor(x, "juxtaposition"));
  }

  // ------------------------------------------------------------------ Function Calls & Builtins

  static std::vector<ArgSource> item_sources(const ArgSource& tuple, size_t n) {
    std::vector<ArgSource> out(n);
    if (!tuple) return out;
    for (size_t i = 0; i < n; ++i) {
      out[i] = [tuple, i]() -> LVal {
        LVal v = tuple();
        auto* t = std::get_if<TupleVal>(&v.v);
        return t ? t->items.at(i) : LVal(PoisonVal{});
      };
    }
    return out;
  }

  // For a call with no source for an argument: a constant is copied, and
  // anything else is refused rather than read from the wrong graph.
  ArgSource value_source(const LVal& v, const std::string& name) {
    if (auto* bt = std::get_if<BatchedTensor>(&v.v); bt && bt->batch_axes.empty()) {
      if (bt->host_const.has_value()) {
        return [this, sh = g->node(bt->val).shape, vals = *bt->host_const]() -> LVal {
          return make_const_tensor(sh, vals);
        };
      }
    }
    return [name]() -> LVal {
      throw RefuseError("the argument '" + name +
                        "' is used by a selection after the call it was passed to: give the "
                        "argument a name of its own first");
    };
  }

  LVal call_fn(const std::shared_ptr<FnVal>& fn_ptr, const std::vector<LVal>& args,
               const std::vector<ArgSource>& sources = {}) {
    return std::visit(
        [&](const auto& fn) -> LVal {
          using T = std::decay_t<decltype(fn)>;
          if constexpr (std::is_same_v<T, BuiltinFn>) {
            return call_builtin(fn.name, args);
          } else if constexpr (std::is_same_v<T, ChebFnVal>) {
            return eval_cheb_call(fn, args);
          } else if constexpr (std::is_same_v<T, FnArithFn>) {
            if (fn.op == "neg") {
              LVal va = call_fn(fn.fn_a, args, sources);
              return eval_arith("*", make_scalar(-1.0), va);
            }
            LVal va = call_fn(fn.fn_a, args, sources);
            if (fn.fn_b) {
              LVal vb = call_fn(fn.fn_b, args, sources);
              return eval_arith(fn.op, va, vb);
            }
            LVal sc = make_scalar(fn.scalar);
            return fn.scalar_on_left ? eval_arith(fn.op, sc, va) : eval_arith(fn.op, va, sc);
          } else if constexpr (std::is_same_v<T, ClosureFn>) {
            if (args.size() != fn.params.size()) {
              throw RefuseError("function '" + (fn.name.empty() ? "<lambda>" : fn.name) +
                                "' expects " + std::to_string(fn.params.size()) + " arg(s), got " +
                                std::to_string(args.size()));
            }
            auto cenv = fn.env->child();
            for (size_t i = 0; i < args.size(); ++i) {
              const std::string& pname = fn.params[i];
              cenv->vars[pname] = args[i];
              cenv->arg_sources[pname] = std::make_shared<ThunkEntry>(
                  i < sources.size() && sources[i] ? sources[i] : value_source(args[i], pname));
            }
            cenv->args_epoch = current_graph_epoch;
            cenv->args_rewinds = rewinds_so_far();
            if (fn.index.has_value()) {
              return eval_pointwise(*fn.index, fn.body, cenv, fn.name);
            }
            return eval(fn.body, cenv);
          } else if constexpr (std::is_same_v<T, ModuleCtorFn>) {
            if (args.size() != fn.stmt.params.size()) {
              throw RefuseError("module '" + fn.stmt.name + "' expects " +
                                std::to_string(fn.stmt.params.size()) + " arg(s), got " +
                                std::to_string(args.size()));
            }
            auto cenv = fn.env->child();
            for (size_t i = 0; i < args.size(); ++i) {
              LVal cv = coerce_value(args[i]);
              if (auto* bt = std::get_if<BatchedTensor>(&cv.v)) {
                if (bt->batch_axes.empty()) {
                  Shape sh = g->node(bt->val).shape;
                  auto vals = extract_host_tensor(*bt, "module arg '" + fn.stmt.params[i] + "'");
                  cenv->thunks[fn.stmt.params[i]] = std::make_shared<ThunkEntry>(
                      ThunkEntry{[this, sh, vals]() -> LVal { return make_const_tensor(sh, vals); }});
                  continue;
                }
              }
              cenv->vars[fn.stmt.params[i]] = std::move(cv);
            }
            int k = (*fn.counter)++;
            std::string inst_name = fn.stmt.name + std::to_string(k);
            std::vector<std::shared_ptr<SlotDef>> own_slots;
            auto body_env = cenv->child();
            for (const auto& decl : fn.stmt.decls) {
              Shape s;
              for (const auto& se : decl.shape) s.push_back(eval_int_const(se, cenv));
              auto slot = std::make_shared<SlotDef>();
              slot->name = inst_name + "." + decl.name;
              slot->shape = s;
              slot->init_kind = "glorot";
              slot->init_seed = param_seed_counter++;
              slot->is_module_slot = true;
              own_slots.push_back(slot);
              body_env->vars[decl.name] = SlotRefVal{slot};
            }
            ExprPtr mbody = make_where_wrapped_body(fn.stmt.body, fn.stmt.where);
            LVal inner_v = eval(mbody, body_env);
            auto* inner_fn = std::get_if<std::shared_ptr<FnVal>>(&inner_v.v);
            if (!inner_fn) {
              throw RefuseError("module '" + fn.stmt.name + "' must evaluate to a function");
            }
            return std::make_shared<FnVal>(ModuleInstFn{inst_name, std::move(own_slots), *inner_fn});
          } else if constexpr (std::is_same_v<T, ModuleInstFn>) {
            return call_fn(fn.inner, args, sources);
          } else if constexpr (std::is_same_v<T, ComposeFn>) {
            if (fn.parts.empty()) throw RefuseError("empty ComposeFn");
            LVal cur = call_fn(fn.parts[0], args, sources);
            ArgSource cur_src;
            if (!sources.empty()) {
              cur_src = [this, f = fn.parts[0], sources]() -> LVal {
                std::vector<LVal> again;
                for (const auto& s : sources) {
                  if (!s) return PoisonVal{};
                  again.push_back(s());
                }
                return call_fn(f, again, sources);
              };
            }
            for (size_t i = 1; i < fn.parts.size(); ++i) {
              const auto& part = fn.parts[i];
              ArgSource next;
              if (cur_src) {
                next = [this, part, cur_src]() -> LVal {
                  LVal v = cur_src();
                  if (auto* tup = std::get_if<TupleVal>(&v.v)) {
                    return call_fn(part, tup->items, item_sources(cur_src, tup->items.size()));
                  }
                  return call_fn(part, {v}, {cur_src});
                };
              }
              if (auto* tup = std::get_if<TupleVal>(&cur.v)) {
                cur = call_fn(part, tup->items, item_sources(cur_src, tup->items.size()));
              } else {
                cur = call_fn(part, {cur}, {cur_src});
              }
              cur_src = next;
            }
            return cur;
          } else if constexpr (std::is_same_v<T, FanOutFn>) {
            LVal lv = call_fn(fn.left, args, sources);
            LVal rv = call_fn(fn.right, args, sources);
            return call_builtin("concat", {lv, rv});
          } else if constexpr (std::is_same_v<T, ParFn>) {
            std::vector<LVal> outs;
            outs.reserve(fn.branches.size());
            for (const auto& br : fn.branches) outs.push_back(call_fn(br, args, sources));
            if (outs.size() == 1) return outs[0];
            return call_builtin("concat", outs);
          } else if constexpr (std::is_same_v<T, MappedFn>) {
            if (args.size() != 1) throw RefuseError("map(f) takes 1 sequence argument");
            LVal xv = coerce_value(args[0]);
            if (is_poison(xv) || is_uninit(xv)) return PoisonVal{};
            BatchedTensor bt = require_tensor(xv, "map(f)");
            Shape is = bt.item_shape(*g);
            if (is.empty()) throw RefuseError("map(f) requires a tensor with rank >= 1");
            int map_ax = axes.create("map", is[0]);
            BatchedTensor elem = bt;
            elem.batch_axes.push_back(map_ax);
            elem.pure_axis_id = -1;
            elem.scalar_const.reset();
            elem.host_const.reset();

            LVal res = coerce_value(call_fn(fn.inner, {elem}));
            if (is_poison(res) || is_uninit(res)) return PoisonVal{};
            BatchedTensor rbt = require_tensor(res, "map(f) result");

            std::vector<int> target_axes = bt.batch_axes;
            for (int a : rbt.batch_axes) {
              if (a != map_ax &&
                  std::find(target_axes.begin(), target_axes.end(), a) == target_axes.end()) {
                target_axes.push_back(a);
              }
            }
            std::vector<int> outer_axes = target_axes;
            target_axes.push_back(map_ax);
            BatchedTensor aligned = align_batch_axes(*g, rbt, target_axes, axes);
            aligned.batch_axes = outer_axes;
            return aligned;
          } else if constexpr (std::is_same_v<T, DerivFn>) {
            if (args.size() != 1) throw RefuseError("f'(x) takes 1 scalar argument");
            LVal xv = coerce_value(args[0]);
            if (is_poison(xv) || is_uninit(xv)) return PoisonVal{};
            BatchedTensor xbt = require_tensor(xv, "f'(x)");
            if (!xbt.item_shape(*g).empty()) {
              throw RefuseError("f'(x) requires a scalar argument; use '[x] f(x) for gradients");
            }
            auto run_d = [&](const BatchedTensor& xin, ValueId& z_out,
                             BatchedTensor& y_out) -> LVal {
              IRNode zn;
              zn.op = OpKind::Reshape;
              zn.shape = g->node(xin.val).shape;
              zn.inputs = {xin.val};
              z_out = g->add_node(std::move(zn));
              BatchedTensor z_bt = xin;
              z_bt.val = z_out;
              z_bt.pure_axis_id = -1;
              z_bt.scalar_const.reset();
              z_bt.host_const.reset();
              DerivScope in_derivative(deriv_depth);
              LVal yv = coerce_value(call_fn(fn.inner, {z_bt}));
              if (is_poison(yv) || is_uninit(yv)) return PoisonVal{};
              y_out = require_tensor(yv, "f'(x) output");
              if (!y_out.item_shape(*g).empty()) {
                throw RefuseError("f'(x) requires a scalar-valued function");
              }
              return y_out;
            };
            ValueId z_id = -1;
            BatchedTensor ybt;
            if (is_poison(run_d(xbt, z_id, ybt))) return PoisonVal{};
            std::vector<int> ub = union_batch_axes(xbt.batch_axes, ybt.batch_axes);
            ValueId tan_seed = ir_ones(*g, g->node(z_id).shape);
            if (auto jvp_id = build_jvp(*g, z_id, tan_seed, ybt.val, opts.vjp_sign_scale)) {
              BatchedTensor dbt;
              dbt.val = *jvp_id;
              dbt.batch_axes = ybt.batch_axes;
              if (dbt.batch_axes != ub) {
                dbt = align_batch_axes(*g, dbt, ub, axes);
              }
              return dbt;
            }
            if (ub != xbt.batch_axes) {
              BatchedTensor x_ub = align_batch_axes(*g, xbt, ub, axes);
              if (is_poison(run_d(x_ub, z_id, ybt))) return PoisonVal{};
            }
            ybt = align_batch_axes(*g, ybt, ub, axes);
            ValueId seed = ir_ones(*g, g->node(ybt.val).shape);
            auto grads = build_vjp(*g, ybt.val, seed, {z_id}, opts.vjp_sign_scale);
            BatchedTensor dbt;
            dbt.val = grads[0];
            dbt.batch_axes = ub;
            return dbt;
          }
        },
        fn_ptr->v);
  }

  LVal eval_draw_builtin(const std::vector<LVal>& raw_args) {
    if (raw_args.empty() || raw_args.size() > 2) {
      throw RefuseError("draw(P, [G]) takes 1 or 2 arguments");
    }
    int64_t G = 1;
    bool has_g = (raw_args.size() == 2);
    if (has_g) {
      BatchedTensor gbt = require_tensor(raw_args[1], "draw count G");
      auto gvals = extract_host_tensor(gbt, "draw count G");
      if (gvals.size() != 1) throw RefuseError("draw(P, G): G must be a scalar integer");
      G = static_cast<int64_t>(std::llround(gvals[0]));
      if (G < 1) throw RefuseError("draw(P, G): G must be >= 1");
    }

    const LVal& dist = raw_args[0];
    std::mt19937_64 rng(0x9E3779B97F4A7C15ULL ^ ((draw_seed_counter++) * 0xBF58476D1CE4E5B9ULL));

    // Discrete distribution inverse-CDF sampling in pure SSA IR!
    if (auto* dd = std::get_if<DiscreteDistVal>(&dist.v)) {
      Shape ps = dd->probs.item_shape(*g);
      int64_t K = ps[0];
      std::vector<int> b_axes = dd->probs.batch_axes;
      int64_t B = 1;
      Shape out_s;
      for (int ax : b_axes) {
        int64_t d = axes.size(ax);
        B *= d;
        out_s.push_back(d);
      }
      if (has_g) out_s.push_back(G);

      // Upper-triangular ones [K, K] so F = probs @ UpperTriOnes gives cumulative probs [B, K]
      std::vector<double> ut(static_cast<size_t>(K * K), 0.0);
      for (int64_t r = 0; r < K; ++r) {
        for (int64_t c = r; c < K; ++c) ut[static_cast<size_t>(r * K + c)] = 1.0;
      }
      ValueId ut_id = g->add_const({K, K}, std::move(ut));
      ValueId p2 = ir_reshape(*g, dd->probs.val, {B, K});
      ValueId cdf = ir_matmul(*g, p2, ut_id); // [B, K]

      std::uniform_real_distribution<double> udist(1e-7, 1.0 - 1e-7);
      std::vector<double> uvals(static_cast<size_t>(B * G));
      for (double& uv : uvals) uv = udist(rng);

      ValueId idx_bg;
      if (K <= 1) {
        idx_bg = ir_full(*g, {B, G}, static_cast<double>(dd->lo));
      } else {
        ValueId cdf_trim = ir_slice(*g, cdf, 1, 0, K - 1); // [B, K-1]
        ValueId cdf_3d = ir_broadcast(*g, ir_reshape(*g, cdf_trim, {B, 1, K - 1}), {B, G, K - 1});
        ValueId u_3d =
            ir_broadcast(*g, g->add_const({B, G, 1}, std::move(uvals)), {B, G, K - 1});
        // idx = lo + sum_{j=0}^{K-2} (cdf_j <= u)
        ValueId ge = ir_binary(*g, OpKind::CmpLe, cdf_3d, u_3d);
        idx_bg = ir_reduce(*g, OpKind::ReduceSum, ge, 2, false); // [B, G]
        if (dd->lo != 0) {
          idx_bg = ir_binary(*g, OpKind::Add, idx_bg,
                             ir_full(*g, {B, G}, static_cast<double>(dd->lo)));
        }
      }

      BatchedTensor out;
      out.val = ir_reshape(*g, idx_bg, out_s);
      out.batch_axes = b_axes;
      return out;
    }

    // Normal distribution draw
    if (std::holds_alternative<NormalFamilyVal>(dist.v) ||
        std::holds_alternative<NormalDistVal>(dist.v)) {
      BatchedTensor mu = make_scalar(0.0), sig = make_scalar(1.0);
      if (auto* nd = std::get_if<NormalDistVal>(&dist.v)) {
        auto [ma, sa] = align_pair(*g, nd->mu, nd->sigma, axes);
        mu = ma;
        sig = sa;
      }
      Shape is = mu.item_shape(*g);
      Shape z_s;
      for (int ax : mu.batch_axes) z_s.push_back(axes.size(ax));
      if (has_g) z_s.push_back(G);
      for (int64_t d : is) z_s.push_back(d);

      std::normal_distribution<double> ndist(0.0, 1.0);
      std::vector<double> zvals(static_cast<size_t>(shape_numel(z_s)));
      for (double& zv : zvals) zv = ndist(rng);
      BatchedTensor z;
      z.val = g->add_const(z_s, std::move(zvals));
      z.batch_axes = mu.batch_axes;

      if (has_g) {
        Shape target_item = {G};
        target_item.insert(target_item.end(), is.begin(), is.end());
        Shape pad;
        for (int ax : mu.batch_axes) pad.push_back(axes.size(ax));
        pad.push_back(1);
        for (int64_t d : is) pad.push_back(d);
        mu.val = ir_broadcast(*g, ir_reshape(*g, mu.val, pad), z_s);
        sig.val = ir_broadcast(*g, ir_reshape(*g, sig.val, pad), z_s);
      }
      return arith_tensors("+", mu, arith_tensors("*", sig, z));
    }

    // Uniform distribution draw
    if (std::holds_alternative<UniformFamilyVal>(dist.v) ||
        std::holds_alternative<UniformDistVal>(dist.v)) {
      BatchedTensor lo = make_scalar(0.0), hi = make_scalar(1.0);
      if (auto* ud = std::get_if<UniformDistVal>(&dist.v)) {
        auto [la, ha] = align_pair(*g, ud->lo, ud->hi, axes);
        lo = la;
        hi = ha;
      }
      Shape is = lo.item_shape(*g);
      Shape u_s;
      for (int ax : lo.batch_axes) u_s.push_back(axes.size(ax));
      if (has_g) u_s.push_back(G);
      for (int64_t d : is) u_s.push_back(d);

      std::uniform_real_distribution<double> udist(0.0, 1.0);
      std::vector<double> uvals(static_cast<size_t>(shape_numel(u_s)));
      for (double& uv : uvals) uv = udist(rng);
      BatchedTensor u;
      u.val = g->add_const(u_s, std::move(uvals));
      u.batch_axes = lo.batch_axes;

      if (has_g) {
        Shape pad;
        for (int ax : lo.batch_axes) pad.push_back(axes.size(ax));
        pad.push_back(1);
        for (int64_t d : is) pad.push_back(d);
        lo.val = ir_broadcast(*g, ir_reshape(*g, lo.val, pad), u_s);
        hi.val = ir_broadcast(*g, ir_reshape(*g, hi.val, pad), u_s);
      }
      return arith_tensors("+", lo, arith_tensors("*", arith_tensors("-", hi, lo), u));
    }

    throw RefuseError("draw(...) expects a discrete, normal (N), or uniform (U) distribution");
  }

  LVal call_builtin(const std::string& name, const std::vector<LVal>& raw_args) {
    // Higher-order & non-tensor builtins first (before coercing raw_args!)
    if (name == "map") {
      if (raw_args.size() != 1) throw RefuseError("map(f) takes 1 function argument");
      auto* fn = std::get_if<std::shared_ptr<FnVal>>(&raw_args[0].v);
      if (!fn) throw RefuseError("map(f): argument must be a function");
      return std::make_shared<FnVal>(MappedFn{*fn});
    }
    if (name == "par") {
      if (raw_args.size() != 2) throw RefuseError("par(n, f) takes 2 arguments");
      const LVal* fn_arg = &raw_args[1];
      const LVal* n_arg = &raw_args[0];
      if (std::holds_alternative<std::shared_ptr<FnVal>>(raw_args[0].v)) {
        std::swap(fn_arg, n_arg);
      }
      auto* fn = std::get_if<std::shared_ptr<FnVal>>(&fn_arg->v);
      if (!fn) throw RefuseError("par(n, f): expected function/module constructor");
      BatchedTensor nbt = require_tensor(*n_arg, "par count n");
      auto nvals = extract_host_tensor(nbt, "par count n");
      int64_t n = static_cast<int64_t>(std::llround(nvals.at(0)));
      if (n < 1) throw RefuseError("par(n, f): n must be >= 1");
      std::vector<std::shared_ptr<FnVal>> branches;
      for (int64_t i = 0; i < n; ++i) {
        if (std::holds_alternative<ModuleCtorFn>((*fn)->v)) {
          LVal inst = call_fn(*fn, {});
          branches.push_back(std::get<std::shared_ptr<FnVal>>(inst.v));
        } else {
          branches.push_back(*fn);
        }
      }
      return std::make_shared<FnVal>(ParFn{std::move(branches)});
    }
    if (name == "fst" || name == "snd") {
      if (raw_args.size() != 1) throw RefuseError(name + " takes 1 tuple argument");
      auto* tup = std::get_if<TupleVal>(&raw_args[0].v);
      if (!tup || tup->items.size() < 2) {
        throw RefuseError(name + " requires a tuple of >= 2 items");
      }
      return name == "fst" ? tup->items[0] : tup->items[1];
    }

    // `log` applied to a probability distribution returns `LogDensityVal`!
    if (name == "log" && raw_args.size() == 1) {
      if (std::holds_alternative<DiscreteDistVal>(raw_args[0].v) ||
          std::holds_alternative<NormalFamilyVal>(raw_args[0].v) ||
          std::holds_alternative<NormalDistVal>(raw_args[0].v) ||
          std::holds_alternative<UniformFamilyVal>(raw_args[0].v) ||
          std::holds_alternative<UniformDistVal>(raw_args[0].v)) {
        return LogDensityVal{std::make_shared<LVal>(raw_args[0])};
      }
    }

    if (name == "KL") {
      if (raw_args.size() != 2) throw RefuseError("KL(p, q) takes 2 normal distributions");
      auto unpack_norm = [&](const LVal& v) -> std::pair<BatchedTensor, BatchedTensor> {
        if (std::holds_alternative<NormalFamilyVal>(v.v)) {
          return {make_scalar(0.0), make_scalar(1.0)};
        }
        if (auto* nd = std::get_if<NormalDistVal>(&v.v)) return {nd->mu, nd->sigma};
        throw RefuseError("KL(p, q) is implemented for normal distributions N(mu, sigma)");
      };
      auto [mp, sp] = unpack_norm(raw_args[0]);
      auto [mq, sq] = unpack_norm(raw_args[1]);
      BatchedTensor lratio =
          require_tensor(call_builtin("log", {arith_tensors("/", sq, sp)}), "KL");
      BatchedTensor diff = arith_tensors("-", mp, mq);
      BatchedTensor num =
          arith_tensors("+", arith_tensors("*", sp, sp), arith_tensors("*", diff, diff));
      BatchedTensor den = arith_tensors("*", make_scalar(2.0), arith_tensors("*", sq, sq));
      BatchedTensor term =
          arith_tensors("-", arith_tensors("+", lratio, arith_tensors("/", num, den)),
                        make_scalar(0.5));
      return call_builtin("sum", {term});
    }

    if (name == "draw") {
      return eval_draw_builtin(raw_args);
    }

    // Native file/corpus/image loaders & dataset transformations
    if (name == "text" || name == "corpus") {
      if (raw_args.empty() || raw_args.size() > 2) {
        throw RefuseError(name + "(path, [level]) takes 1 or 2 string arguments");
      }
      auto* s0 = std::get_if<StringVal>(&raw_args[0].v);
      if (!s0) throw RefuseError(name + ": first argument must be a string");
      std::string level = "char";
      if (raw_args.size() == 2) {
        auto* s1 = std::get_if<StringVal>(&raw_args[1].v);
        if (!s1) throw RefuseError(name + ": level must be \"char\" or \"word\"");
        level = s1->value;
      }
      std::string key_path =
          (name == "text") ? resolve_data_path(opts.base_dir, s0->value, opts.fallback_dir)
                           : ("@corpus:" + s0->value);
      auto cache_key = std::make_pair(key_path, level);
      auto it = corpus_cache.find(cache_key);
      if (it == corpus_cache.end()) {
        CorpusData cd = (name == "text")
                            ? load_text_corpus(key_path, level)
                            : load_named_corpus(s0->value, opts.base_dir, level, opts.fallback_dir);
        auto ptr = std::make_shared<CorpusData>(std::move(cd));
        corpus_cache[cache_key] = ptr;
        return CorpusVal{ptr};
      }
      return CorpusVal{it->second};
    }

    if (name == "vocab") {
      if (raw_args.size() != 1) throw RefuseError("vocab(C) takes 1 corpus argument");
      auto* cv = std::get_if<CorpusVal>(&raw_args[0].v);
      if (!cv) throw RefuseError("vocab(C) requires a corpus from text(...) or corpus(...)");
      return make_scalar(static_cast<double>(cv->corpus->vocab.size()));
    }

    if (name == "windows") {
      if (raw_args.size() != 2) throw RefuseError("windows(source, n) takes 2 arguments");
      int64_t width = static_cast<int64_t>(
          std::llround(extract_host_tensor(require_tensor(raw_args[1], "windows width"), "windows")
                           .at(0)));
      if (width < 1) throw RefuseError("windows(source, n): n must be >= 1");
      auto toks = std::make_shared<std::vector<double>>();
      if (auto* cv = std::get_if<CorpusVal>(&raw_args[0].v)) {
        toks->resize(cv->corpus->ids.size());
        for (size_t i = 0; i < cv->corpus->ids.size(); ++i) {
          (*toks)[i] = static_cast<double>(cv->corpus->ids[i]);
        }
      } else {
        BatchedTensor tbt = require_tensor(raw_args[0], "windows source");
        *toks = extract_host_tensor(tbt, "windows source");
      }
      if (static_cast<int64_t>(toks->size()) <= width) {
        throw RefuseError("windows(source, " + std::to_string(width) +
                          "): corpus is shorter than window width");
      }
      WindowSetVal ws;
      ws.tokens = toks;
      ws.start_offset = 0;
      ws.total_len = static_cast<int64_t>(toks->size());
      ws.width = width;
      return ws;
    }

    if (name == "csv") {
      if (raw_args.size() != 1 || !std::holds_alternative<StringVal>(raw_args[0].v)) {
        throw RefuseError("csv(path) takes 1 string path");
      }
      std::string p = resolve_data_path(opts.base_dir, std::get<StringVal>(raw_args[0].v).value,
                                        opts.fallback_dir);
      auto it = csv_cache.find(p);
      if (it == csv_cache.end()) {
        it = csv_cache.emplace(p, load_csv_table(p)).first;
      }
      return make_const_tensor(it->second.shape, it->second.values);
    }

    if (name == "npz") {
      if (raw_args.empty() || raw_args.size() > 2 ||
          !std::holds_alternative<StringVal>(raw_args[0].v)) {
        throw RefuseError("npz(path, [key]) takes a path string and optional key string");
      }
      std::string p = resolve_data_path(opts.base_dir, std::get<StringVal>(raw_args[0].v).value,
                                        opts.fallback_dir);
      DataMap dm = load_data_file(p);
      if (raw_args.size() == 2) {
        auto* ks = std::get_if<StringVal>(&raw_args[1].v);
        if (!ks) throw RefuseError("npz(path, key): key must be a string");
        auto it = dm.find(ks->value);
        if (it == dm.end()) throw RefuseError("npz: key '" + ks->value + "' not found in " + p);
        return make_const_tensor(it->second.shape, it->second.values);
      }
      if (dm.size() != 1) {
        throw RefuseError("npz(\"" + p + "\") contains multiple arrays; pass key as 2nd arg");
      }
      const auto& td = dm.begin()->second;
      return make_const_tensor(td.shape, td.values);
    }

    if (name == "images") {
      if (raw_args.empty() || raw_args.size() > 3 ||
          !std::holds_alternative<StringVal>(raw_args[0].v)) {
        throw RefuseError("images(path, [size], [mode]) expects a directory path string");
      }
      std::string p = resolve_data_path(opts.base_dir, std::get<StringVal>(raw_args[0].v).value,
                                        opts.fallback_dir);
      int tw = 0, th = 0;
      if (raw_args.size() >= 2) {
        if (auto* tup = std::get_if<TupleVal>(&raw_args[1].v)) {
          if (tup->items.size() != 2) throw RefuseError("images size tuple must be (w, h)");
          tw = static_cast<int>(std::llround(
              extract_host_tensor(require_tensor(tup->items[0], "images w"), "images").at(0)));
          th = static_cast<int>(std::llround(
              extract_host_tensor(require_tensor(tup->items[1], "images h"), "images").at(0)));
        } else {
          int sz = static_cast<int>(std::llround(
              extract_host_tensor(require_tensor(raw_args[1], "images size"), "images").at(0)));
          tw = th = sz;
        }
      }
      std::string mode;
      if (raw_args.size() == 3) {
        auto* ms = std::get_if<StringVal>(&raw_args[2].v);
        if (!ms) throw RefuseError("images mode must be \"gray\" or \"rgb\"");
        mode = ms->value;
      }
      auto key = std::make_tuple(p, tw, th, mode);
      auto it = img_cache.find(key);
      if (it == img_cache.end()) {
        it = img_cache.emplace(key, load_images_dataset(p, tw, th, mode)).first;
      }
      DataSetVal ds;
      ds.num_rows = it->second.first.shape[0];
      ds.columns = {it->second.first, it->second.second};
      return ds;
    }

    if (name == "data") {
      if (raw_args.empty()) throw RefuseError("data(...) takes >= 1 tensor argument");
      DataSetVal ds;
      for (size_t i = 0; i < raw_args.size(); ++i) {
        BatchedTensor bt = require_tensor(raw_args[i], "data(...)");
        if (!bt.batch_axes.empty()) throw RefuseError("data(...) cannot wrap batched tensors");
        Shape s = g->node(bt.val).shape;
        if (s.empty()) throw RefuseError("data(...) requires tensors with a leading row axis");
        if (i == 0) ds.num_rows = s[0];
        else if (s[0] != ds.num_rows) {
          throw RefuseError("data(...) columns have mismatched row counts");
        }
        TensorData td;
        td.shape = s;
        td.values = extract_host_tensor(bt, "data(...)");
        ds.columns.push_back(std::move(td));
      }
      return ds;
    }

    if (name == "train" || name == "test") {
      if (raw_args.size() != 2) throw RefuseError(name + "(D, frac) takes 2 arguments");
      double frac =
          extract_host_tensor(require_tensor(raw_args[1], name + " frac"), name).at(0);
      if (!(frac > 0.0 && frac < 1.0)) {
        throw RefuseError(name + "(D, f): fraction f must be between 0 and 1");
      }
      bool is_train = (name == "train");

      // WindowSet contiguous stream split (matching SEL-7 / SEL-18 in sel/data.py!)
      if (auto* ws = std::get_if<WindowSetVal>(&raw_args[0].v)) {
        int64_t n = ws->num_rows();
        int64_t cut = static_cast<int64_t>(std::llround(frac * static_cast<double>(n)));
        int64_t sub_start = is_train ? ws->start_offset : (ws->start_offset + cut);
        int64_t sub_len = is_train ? cut : (ws->total_len - cut);
        if (sub_len > ws->width) {
          WindowSetVal out_ws = *ws;
          out_ws.start_offset = sub_start;
          out_ws.total_len = sub_len;
          return out_ws;
        }
        // Fallback when split stream is shorter than width: materialize non-straddling rows
        int64_t r_lo = is_train ? 0 : cut;
        int64_t r_hi = is_train ? std::max<int64_t>(0, cut - ws->width) : n;
        int64_t nrows = std::max<int64_t>(1, r_hi - r_lo);
        TensorData x_td, y_td;
        x_td.shape = (ws->width == 1) ? Shape{nrows} : Shape{nrows, ws->width};
        y_td.shape = x_td.shape;
        x_td.values.resize(static_cast<size_t>(nrows * ws->width));
        y_td.values.resize(static_cast<size_t>(nrows * ws->width));
        for (int64_t r = 0; r < nrows; ++r) {
          int64_t base = ws->start_offset + std::min<int64_t>(r_lo + r, n - 1);
          for (int64_t w = 0; w < ws->width; ++w) {
            x_td.values[static_cast<size_t>(r * ws->width + w)] = (*ws->tokens)[static_cast<size_t>(base + w)];
            y_td.values[static_cast<size_t>(r * ws->width + w)] = (*ws->tokens)[static_cast<size_t>(base + 1 + w)];
          }
        }
        return DataSetVal{{std::move(x_td), std::move(y_td)}, nrows};
      }

      // Deterministic shuffled split for DataSetVal or Tensor
      auto make_split_indices = [&](int64_t n) -> std::vector<int64_t> {
        int64_t cut = static_cast<int64_t>(std::llround(frac * static_cast<double>(n)));
        std::vector<int64_t> perm(static_cast<size_t>(n));
        std::iota(perm.begin(), perm.end(), 0);
        std::mt19937_64 rng(0x517CC1B727220A95ULL); // fixed seed 0
        std::shuffle(perm.begin(), perm.end(), rng);
        if (is_train) return std::vector<int64_t>(perm.begin(), perm.begin() + cut);
        return std::vector<int64_t>(perm.begin() + cut, perm.end());
      };

      auto slice_rows = [](const TensorData& col, const std::vector<int64_t>& idx) -> TensorData {
        TensorData out;
        out.shape = col.shape;
        out.shape[0] = static_cast<int64_t>(idx.size());
        size_t row_sz = static_cast<size_t>(shape_numel(col.shape) / col.shape[0]);
        out.values.resize(idx.size() * row_sz);
        for (size_t r = 0; r < idx.size(); ++r) {
          size_t src_off = static_cast<size_t>(idx[r]) * row_sz;
          std::copy(col.values.begin() + static_cast<ptrdiff_t>(src_off),
                    col.values.begin() + static_cast<ptrdiff_t>(src_off + row_sz),
                    out.values.begin() + static_cast<ptrdiff_t>(r * row_sz));
        }
        return out;
      };

      if (auto* ds = std::get_if<DataSetVal>(&raw_args[0].v)) {
        auto idx = make_split_indices(ds->num_rows);
        DataSetVal out_ds;
        out_ds.num_rows = static_cast<int64_t>(idx.size());
        for (const auto& col : ds->columns) out_ds.columns.push_back(slice_rows(col, idx));
        return out_ds;
      }

      BatchedTensor bt = require_tensor(raw_args[0], name);
      TensorData td{g->node(bt.val).shape, extract_host_tensor(bt, name)};
      if (td.shape.empty()) throw RefuseError(name + " requires rank >= 1");
      TensorData sub = slice_rows(td, make_split_indices(td.shape[0]));
      return make_const_tensor(sub.shape, sub.values);
    }

    if (name == "rows") {
      if (raw_args.size() != 1) throw RefuseError("rows(D) takes 1 argument");
      if (auto* ds = std::get_if<DataSetVal>(&raw_args[0].v)) {
        return make_scalar(static_cast<double>(ds->num_rows));
      }
      if (auto* ws = std::get_if<WindowSetVal>(&raw_args[0].v)) {
        return make_scalar(static_cast<double>(ws->num_rows()));
      }
      BatchedTensor bt = require_tensor(raw_args[0], "rows");
      Shape is = bt.item_shape(*g);
      if (is.empty()) throw RefuseError("rows(x) requires rank >= 1");
      return make_scalar(static_cast<double>(is[0]));
    }

    if (name == "inputs" || name == "targets") {
      if (raw_args.size() != 1) throw RefuseError(name + "(D) takes 1 dataset argument");
      auto* ds = std::get_if<DataSetVal>(&raw_args[0].v);
      if (!ds || ds->columns.empty()) {
        throw RefuseError(name + "(D) requires a dataset from data(...) or images(...)");
      }
      const TensorData& col = (name == "inputs") ? ds->columns.front() : ds->columns.back();
      return make_const_tensor(col.shape, col.values);
    }

    if (name == "classes") {
      if (raw_args.size() != 1) throw RefuseError("classes(D) takes 1 dataset argument");
      auto* ds = std::get_if<DataSetVal>(&raw_args[0].v);
      if (!ds || ds->columns.empty()) throw RefuseError("classes(D) requires a dataset");
      const auto& y = ds->columns.back().values;
      double mx = 0.0;
      for (double v : y) mx = std::max(mx, v);
      return make_scalar(std::floor(mx) + 1.0);
    }

    if (name == "column") {
      if (raw_args.size() != 2) throw RefuseError("column(A, j) takes 2 arguments");
      BatchedTensor a = require_tensor(raw_args[0], "column");
      int64_t j = static_cast<int64_t>(
          std::llround(extract_host_tensor(require_tensor(raw_args[1], "column index"), "column")
                           .at(0)));
      Shape is = a.item_shape(*g);
      if (is.size() < 2) throw RefuseError("column(A, j) requires a matrix with rank >= 2");
      if (j < 0) j += is[1];
      if (j < 0 || j >= is[1]) throw RefuseError("column(A, j): column index out of bounds");
      int ir_ax = static_cast<int>(a.batch_axes.size()) + 1;
      ValueId sl = ir_slice(*g, a.val, ir_ax, j, j + 1);
      Shape ns = g->node(a.val).shape;
      ns.erase(ns.begin() + ir_ax);
      BatchedTensor out;
      out.val = ir_reshape(*g, sl, ns);
      out.batch_axes = a.batch_axes;
      return out;
    }

    // A random stream the program carries (sel's GUIDE.md, section 12)
    if (name == "rng" || name == "rngstep") {
      const size_t want = name == "rng" ? 2 : 1;
      if (raw_args.size() != want) {
        throw RefuseError(name == "rng" ? "rng(seed, n) takes 2 arguments"
                                        : "rngstep(x) takes 1 argument");
      }
      for (const auto& a : raw_args) {
        if (is_probe(a)) return make_scalar(0.0);
      }
      std::vector<BatchedTensor> xs;
      for (const auto& a : raw_args) {
        LVal cv = coerce_value(a);
        if (is_poison(cv) || is_uninit(cv)) return PoisonVal{};
        xs.push_back(require_tensor(cv, name));
      }
      BatchedTensor out;
      if (name == "rng") {
        if (!xs[0].scalar_const || !xs[1].scalar_const) {
          throw RefuseError("rng(seed, n): the seed and n must be constants");
        }
        auto states = rng_states(*xs[0].scalar_const, *xs[1].scalar_const);
        const Shape shape = {static_cast<int64_t>(states.size())};
        out.val = g->add_const(shape, std::move(states));
        g->node(out.val).name = kRngStateName;
        return out;
      }
      out.val = ir_unary(*g, OpKind::RngStep, xs[0].val);
      out.batch_axes = xs[0].batch_axes;
      return out;
    }

    // Probe guards for `mod` and `floor` inside index expressions!
    if ((name == "mod" || name == "floor") && !raw_args.empty() &&
        (is_probe(raw_args[0]) || (raw_args.size() > 1 && is_probe(raw_args[1])))) {
      return make_scalar(0.0);
    }

    std::vector<LVal> args;
    args.reserve(raw_args.size());
    for (const auto& a : raw_args) {
      LVal cv = coerce_value(a);
      if (is_poison(cv)) return PoisonVal{};
      args.push_back(std::move(cv));
    }

    static const std::set<std::string> elem_names = {
        "relu",   "tanh",     "exp",   "log",  "log1p", "expm1", "sqrt",
        "sigmoid","softplus", "abs",   "sin",  "cos",   "erf",   "floor",
        "sign",   "sg",
    };
    if (args.size() == 1 && elem_names.count(name) && is_uninit(args[0])) {
      if (name == "relu" || name == "abs" || name == "sign" || name == "floor") {
        non_smooth_seen = true;
      }
      return args[0];
    }
    for (const auto& a : args) {
      if (is_uninit(a)) return PoisonVal{};
    }

    if (args.size() == 1 && elem_names.count(name)) {
      BatchedTensor x = require_tensor(args[0], name);
      if (name == "relu" || name == "abs" || name == "sign" || name == "floor") {
        non_smooth_seen = true;
      }
      if (x.scalar_const.has_value() && x.batch_axes.empty()) {
        double v = *x.scalar_const;
        if (name == "sqrt") return make_scalar(std::sqrt(v));
        if (name == "exp") return make_scalar(std::exp(v));
        if (name == "expm1") return make_scalar(std::expm1(v));
        if (name == "log") return make_scalar(std::log(v));
        if (name == "log1p") return make_scalar(std::log1p(v));
        if (name == "sin") return make_scalar(std::sin(v));
        if (name == "cos") return make_scalar(std::cos(v));
        if (name == "tanh") return make_scalar(std::tanh(v));
        if (name == "erf") return make_scalar(std::erf(v));
        if (name == "abs") return make_scalar(std::abs(v));
        if (name == "floor") return make_scalar(std::floor(v));
        if (name == "relu") return make_scalar(v <= 0.0 ? 0.0 : v);  // nan stays nan
      }
      OpKind op = OpKind::Relu;
      if (name == "relu") op = OpKind::Relu;
      else if (name == "tanh") op = OpKind::Tanh;
      else if (name == "exp") op = OpKind::Exp;
      else if (name == "expm1") op = OpKind::Expm1;
      else if (name == "log") op = OpKind::Log;
      else if (name == "log1p") op = OpKind::Log1p;
      else if (name == "sqrt") op = OpKind::Sqrt;
      else if (name == "sigmoid") op = OpKind::Sigmoid;
      else if (name == "softplus") op = OpKind::Softplus;
      else if (name == "abs") op = OpKind::Abs;
      else if (name == "floor") op = OpKind::Floor;
      else if (name == "sin") op = OpKind::Sin;
      else if (name == "cos") op = OpKind::Cos;
      else if (name == "erf") op = OpKind::Erf;
      else if (name == "sign") op = OpKind::Sign;
      else if (name == "sg") op = OpKind::StopGrad;
      BatchedTensor out;
      out.val = ir_unary(*g, op, x.val);
      out.batch_axes = x.batch_axes;
      return out;
    }

    if (name == "mod" || name == "atan2") {
      if (args.size() != 2) throw RefuseError(name + "(a, b) takes 2 arguments");
      if (name == "mod") non_smooth_seen = true;
      auto [aa, bb] = align_pair(*g, require_tensor(args[0], name), require_tensor(args[1], name),
                                 axes);
      if (aa.scalar_const && bb.scalar_const && aa.batch_axes.empty()) {
        double va = *aa.scalar_const, vb = *bb.scalar_const;
        return make_scalar(name == "mod" ? std::fma(-vb, std::floor(va / vb), va) : std::atan2(va, vb));
      }
      BatchedTensor out;
      out.val = ir_binary(*g, name == "mod" ? OpKind::Mod : OpKind::Atan2, aa.val, bb.val);
      out.batch_axes = aa.batch_axes;
      return out;
    }

    if (name == "min" || name == "max") {
      non_smooth_seen = true;
      OpKind red_op = (name == "min") ? OpKind::ReduceMin : OpKind::ReduceMax;
      OpKind elem_op = (name == "min") ? OpKind::MinElem : OpKind::MaxElem;
      if (args.size() == 1) {
        BatchedTensor x = require_tensor(args[0], name);
        Shape is = x.item_shape(*g);
        ValueId cur = x.val;
        for (int k = static_cast<int>(is.size()) - 1; k >= 0; --k) {
          cur = ir_reduce(*g, red_op, cur, static_cast<int>(x.batch_axes.size()) + k, false);
        }
        BatchedTensor out;
        out.val = cur;
        out.batch_axes = x.batch_axes;
        return out;
      } else if (args.size() == 2) {
        auto [aa, bb] = align_pair(*g, require_tensor(args[0], name), require_tensor(args[1], name),
                                   axes);
        BatchedTensor out;
        out.val = ir_binary(*g, elem_op, aa.val, bb.val);
        out.batch_axes = aa.batch_axes;
        return out;
      }
      throw RefuseError(name + " takes 1 or 2 arguments");
    }

    if (name == "clip") {
      if (args.size() != 3) throw RefuseError("clip(x, lo, hi) takes 3 arguments");
      non_smooth_seen = true;
      LVal hi_clipped = call_builtin("max", {args[0], args[1]});
      return call_builtin("min", {hi_clipped, args[2]});
    }

    if (name == "select") {
      if (args.size() != 3) throw RefuseError("select(cond, a, b) takes 3 arguments");
      BatchedTensor c = require_tensor(args[0], "select");
      BatchedTensor a = require_tensor(args[1], "select");
      BatchedTensor b = require_tensor(args[2], "select");
      std::vector<int> ub = preferred_batch_union(
          preferred_batch_union(c.batch_axes, a.batch_axes, axes), b.batch_axes, axes);
      c = align_batch_axes(*g, c, ub, axes);
      a = align_batch_axes(*g, a, ub, axes);
      b = align_batch_axes(*g, b, ub, axes);
      Shape ti = broadcast_item_shapes(broadcast_item_shapes(c.item_shape(*g), a.item_shape(*g)),
                                       b.item_shape(*g));
      c = broadcast_item_to(*g, c, ti, axes);
      a = broadcast_item_to(*g, a, ti, axes);
      b = broadcast_item_to(*g, b, ti, axes);
      BatchedTensor out;
      out.val = ir_where(*g, c.val, a.val, b.val);
      out.batch_axes = ub;
      return out;
    }

    if (name == "sum" || name == "prod" || name == "mean") {
      if (args.size() != 1) throw RefuseError(name + "(x) takes 1 argument");
      BatchedTensor x = require_tensor(args[0], name);
      Shape is = x.item_shape(*g);
      int64_t count = shape_numel(is);
      OpKind rop = (name == "prod") ? OpKind::ReduceProd : OpKind::ReduceSum;
      ValueId cur = x.val;
      for (int k = static_cast<int>(is.size()) - 1; k >= 0; --k) {
        cur = ir_reduce(*g, rop, cur, static_cast<int>(x.batch_axes.size()) + k, false);
      }
      if (name == "mean" && count > 1) {
        ValueId denom = ir_full(*g, g->node(cur).shape, static_cast<double>(count));
        cur = ir_binary(*g, OpKind::Div, cur, denom);
      }
      BatchedTensor out;
      out.val = cur;
      out.batch_axes = x.batch_axes;
      return out;
    }

    if (name == "var" || name == "std") {
      if (args.size() != 1) throw RefuseError(name + "(x) takes 1 argument");
      BatchedTensor x = require_tensor(args[0], name);
      BatchedTensor mu = require_tensor(call_builtin("mean", {x}), name);
      BatchedTensor diff = arith_tensors("-", x, mu);
      BatchedTensor v = require_tensor(call_builtin("mean", {arith_tensors("*", diff, diff)}), name);
      if (name == "var") return v;
      Shape fs = g->node(v.val).shape;
      ValueId zero = ir_zeros(*g, fs);
      ValueId pos = ir_binary(*g, OpKind::CmpLt, zero, v.val);
      ValueId safe_v = ir_where(*g, pos, v.val, ir_ones(*g, fs));
      BatchedTensor out;
      out.val = ir_where(*g, pos, ir_unary(*g, OpKind::Sqrt, safe_v), zero);
      out.batch_axes = v.batch_axes;
      return out;
    }

    if (name == "top") {
      if (args.size() != 1) throw RefuseError("top(x) takes 1 argument");
      non_smooth_seen = true;
      BatchedTensor x = require_tensor(args[0], "top");
      if (x.item_shape(*g).empty()) throw RefuseError("top(x) requires rank >= 1");
      int last_ax = static_cast<int>(g->node(x.val).shape.size()) - 1;
      BatchedTensor out;
      out.val = ir_argmax(*g, x.val, last_ax);
      out.batch_axes = x.batch_axes;
      return out;
    }

    if (name == "topk") {
      if (args.size() != 2) throw RefuseError("topk(v, k) takes 2 arguments");
      non_smooth_seen = true;
      BatchedTensor x = require_tensor(args[0], "topk");
      Shape is = x.item_shape(*g);
      if (is.empty()) throw RefuseError("topk(v, k) requires rank >= 1");
      int64_t V = is.back();
      int64_t k = static_cast<int64_t>(
          std::llround(extract_host_tensor(require_tensor(args[1], "topk k"), "topk").at(0)));
      if (k < 1 || k > V) throw RefuseError("topk(v, k): k out of range");
      Shape fs = g->node(x.val).shape;
      int last_ax = static_cast<int>(fs.size()) - 1;
      ValueId cur = x.val;
      ValueId mask = ir_zeros(*g, fs);
      ValueId neg_huge = ir_full(*g, fs, -1e30);
      for (int64_t step = 0; step < k; ++step) {
        ValueId idx = ir_argmax(*g, cur, last_ax);
        ValueId oh = ir_one_hot(*g, idx, V);
        mask = ir_binary(*g, OpKind::Add, mask, oh);
        cur = ir_where(*g, oh, neg_huge, cur);
      }
      BatchedTensor out;
      out.val = mask;
      out.batch_axes = x.batch_axes;
      return out;
    }

    if (name == "onehot") {
      if (args.size() != 2) throw RefuseError("onehot(i, k) takes 2 arguments");
      BatchedTensor ibt = require_tensor(args[0], "onehot");
      int64_t k = static_cast<int64_t>(
          std::llround(extract_host_tensor(require_tensor(args[1], "onehot k"), "onehot").at(0)));
      if (k < 1) throw RefuseError("onehot(i, k): k must be >= 1");
      BatchedTensor out;
      out.val = ir_one_hot(*g, ibt.val, k);
      out.batch_axes = ibt.batch_axes;
      return out;
    }

    if (name == "reshape") {
      if (args.size() < 2) throw RefuseError("reshape(x, d0, ...) takes >= 2 arguments");
      BatchedTensor x = require_tensor(args[0], "reshape");
      int64_t item_elems = shape_numel(x.item_shape(*g));
      Shape dims;
      int neg_pos = -1;
      int64_t known = 1;
      for (size_t i = 1; i < args.size(); ++i) {
        int64_t d = static_cast<int64_t>(
            std::llround(extract_host_tensor(require_tensor(args[i], "reshape dim"), "reshape")
                             .at(0)));
        if (d == -1) {
          if (neg_pos >= 0) throw RefuseError("reshape: at most one dimension may be -1");
          neg_pos = static_cast<int>(dims.size());
          dims.push_back(-1);
        } else {
          if (d <= 0) throw RefuseError("reshape: dimensions must be positive");
          known *= d;
          dims.push_back(d);
        }
      }
      if (neg_pos >= 0) {
        if (known == 0 || item_elems % known != 0) {
          throw RefuseError("reshape: incompatible size for -1 dimension");
        }
        dims[static_cast<size_t>(neg_pos)] = item_elems / known;
      } else if (known != item_elems) {
        throw RefuseError("reshape: element count mismatch");
      }
      Shape full_s;
      for (int ax : x.batch_axes) full_s.push_back(axes.size(ax));
      full_s.insert(full_s.end(), dims.begin(), dims.end());
      BatchedTensor out;
      out.val = ir_reshape(*g, x.val, full_s);
      out.batch_axes = x.batch_axes;
      return out;
    }

    if (name == "standard") {
      if (args.size() != 1) throw RefuseError("standard(x) takes 1 argument");
      BatchedTensor x = require_tensor(args[0], "standard");
      if (!x.batch_axes.empty()) throw RefuseError("standard(x) expects an unbatched table");
      Shape fs = g->node(x.val).shape;
      if (fs.empty()) throw RefuseError("standard(x) requires rank >= 1");
      double inv_n = 1.0 / static_cast<double>(fs[0]);
      Shape unit0 = shape_with_unit_axis(fs, 0);
      ValueId mu = ir_broadcast(
          *g,
          ir_binary(*g, OpKind::Mul, ir_reduce(*g, OpKind::ReduceSum, x.val, 0, true),
                    ir_full(*g, unit0, inv_n)),
          fs);
      ValueId centered = ir_binary(*g, OpKind::Sub, x.val, mu);
      ValueId var0 = ir_binary(
          *g, OpKind::Mul,
          ir_reduce(*g, OpKind::ReduceSum, ir_binary(*g, OpKind::Mul, centered, centered), 0, true),
          ir_full(*g, unit0, inv_n));
      ValueId zero = ir_zeros(*g, unit0);
      ValueId pos = ir_binary(*g, OpKind::CmpLt, zero, var0);
      ValueId safe_sd =
          ir_where(*g, pos, ir_unary(*g, OpKind::Sqrt, ir_where(*g, pos, var0, ir_ones(*g, unit0))),
                   ir_ones(*g, unit0));
      BatchedTensor out;
      out.val = ir_binary(*g, OpKind::Div, centered, ir_broadcast(*g, safe_sd, fs));
      return out;
    }

    if (name == "softmax" || name == "logsumexp") {
      if (args.size() != 1) throw RefuseError(name + "(x) takes 1 argument");
      BatchedTensor x = require_tensor(args[0], name);
      Shape is = x.item_shape(*g);
      if (is.empty()) throw RefuseError(name + "(x) requires rank >= 1");
      BatchedTensor out;
      if (name == "softmax") {
        int last_ax = static_cast<int>(g->node(x.val).shape.size()) - 1;
        out.val = ir_softmax(*g, x.val, last_ax);
      } else {
        ValueId xv = x.val;
        if (is.size() > 1) {
          Shape fs = g->node(xv).shape;
          Shape flat_s(fs.begin(), fs.begin() + static_cast<ptrdiff_t>(x.batch_axes.size()));
          flat_s.push_back(shape_numel(is));
          xv = ir_reshape(*g, xv, flat_s);
        }
        int last_ax = static_cast<int>(g->node(xv).shape.size()) - 1;
        out.val = ir_reduce(*g, OpKind::ReduceLse, xv, last_ax, false);
      }
      out.batch_axes = x.batch_axes;
      return out;
    }

    if (name == "norm") {
      if (args.size() != 1) throw RefuseError("norm(x) takes 1 argument");
      BatchedTensor x = require_tensor(args[0], "norm");
      Shape is = x.item_shape(*g);
      if (is.empty()) throw RefuseError("norm(x) requires rank >= 1");
      Shape fs = g->node(x.val).shape;
      int last_ax = static_cast<int>(fs.size()) - 1;
      double inv_d = 1.0 / static_cast<double>(fs.back());
      Shape unit_s = shape_with_unit_axis(fs, last_ax);

      ValueId sum_x = ir_reduce(*g, OpKind::ReduceSum, x.val, last_ax, true);
      ValueId mu = ir_broadcast(*g, ir_binary(*g, OpKind::Mul, sum_x, ir_full(*g, unit_s, inv_d)),
                                fs);
      ValueId centered = ir_binary(*g, OpKind::Sub, x.val, mu);
      ValueId sq = ir_binary(*g, OpKind::Mul, centered, centered);
      ValueId sum_sq = ir_reduce(*g, OpKind::ReduceSum, sq, last_ax, true);
      ValueId var = ir_binary(*g, OpKind::Mul, sum_sq, ir_full(*g, unit_s, inv_d));
      ValueId eps = ir_full(*g, unit_s, 1e-5);
      ValueId inv_std = ir_broadcast(
          *g, ir_unary(*g, OpKind::Sqrt, ir_binary(*g, OpKind::Add, var, eps)), fs);

      BatchedTensor out;
      out.val = ir_binary(*g, OpKind::Div, centered, inv_std);
      out.batch_axes = x.batch_axes;
      return out;
    }

    if (name == "xent") {
      if (args.size() != 2) throw RefuseError("xent(logits, y) takes 2 arguments");
      BatchedTensor logits = require_tensor(args[0], "xent logits");
      BatchedTensor label = require_tensor(args[1], "xent label");
      Shape l_item = logits.item_shape(*g);
      Shape y_item = label.item_shape(*g);
      if (l_item.size() != 1) {
        throw RefuseError("xent(logits, y): logits must be a 1D class vector, got " +
                          format_shape(l_item));
      }
      if (!y_item.empty()) {
        throw RefuseError("xent(logits, y): label y must be a scalar class index, got " +
                          format_shape(y_item));
      }
      int64_t V = l_item[0];
      std::vector<int> ub = preferred_batch_union(logits.batch_axes, label.batch_axes, axes);
      logits = align_batch_axes(*g, logits, ub, axes);
      label = align_batch_axes(*g, label, ub, axes);

      int last_ax = static_cast<int>(g->node(logits.val).shape.size()) - 1;
      ValueId lse = ir_reduce(*g, OpKind::ReduceLse, logits.val, last_ax, false);
      ValueId oh = ir_one_hot(*g, label.val, V);
      ValueId picked =
          ir_reduce(*g, OpKind::ReduceSum, ir_binary(*g, OpKind::Mul, logits.val, oh), last_ax,
                    false);
      BatchedTensor out;
      out.val = ir_binary(*g, OpKind::Sub, lse, picked);
      out.batch_axes = ub;
      return out;
    }

    if (name == "len") {
      if (args.size() != 1) throw RefuseError("len(x) takes 1 argument");
      BatchedTensor x = require_tensor(args[0], "len");
      Shape is = x.item_shape(*g);
      if (is.empty()) throw RefuseError("len(x) requires rank >= 1");
      return make_scalar(static_cast<double>(is[0]));
    }

    if (name == "flat") {
      if (args.size() != 1) throw RefuseError("flat(x) takes 1 argument");
      BatchedTensor x = require_tensor(args[0], "flat");
      Shape is = x.item_shape(*g);
      Shape target;
      for (int a : x.batch_axes) target.push_back(axes.size(a));
      target.push_back(shape_numel(is));
      BatchedTensor out;
      out.val = ir_reshape(*g, x.val, target);
      out.batch_axes = x.batch_axes;
      return out;
    }

    if (name == "linspace" || name == "logspace") {
      if (args.size() != 3) throw RefuseError(name + "(a, b, n) takes 3 arguments");
      double lo = extract_host_tensor(require_tensor(args[0], name), name).at(0);
      double hi = extract_host_tensor(require_tensor(args[1], name), name).at(0);
      int64_t n = static_cast<int64_t>(
          std::llround(extract_host_tensor(require_tensor(args[2], name), name).at(0)));
      if (n < 1) throw RefuseError(name + " requires n >= 1");
      std::vector<double> vals(static_cast<size_t>(n));
      for (int64_t i = 0; i < n; ++i) {
        double t = (n == 1) ? 0.0 : static_cast<double>(i) / static_cast<double>(n - 1);
        double v = lo + t * (hi - lo);
        vals[static_cast<size_t>(i)] = (name == "logspace") ? std::pow(10.0, v) : v;
      }
      return make_const_tensor({n}, vals);
    }

    if (name == "zeros" || name == "ones") {
      Shape s;
      for (const auto& a : args) {
        BatchedTensor bt = require_tensor(a, name);
        s.push_back(static_cast<int64_t>(std::llround(extract_host_tensor(bt, name).at(0))));
      }
      double fill = (name == "ones") ? 1.0 : 0.0;
      std::vector<double> vals(static_cast<size_t>(shape_numel(s)), fill);
      return make_const_tensor(s, vals);
    }

    if (name == "concat") {
      if (args.size() < 2) throw RefuseError("concat takes >= 2 arguments");
      std::vector<BatchedTensor> bts;
      std::vector<int> ub;
      for (const auto& a : args) {
        BatchedTensor bt = require_tensor(a, "concat");
        if (bt.item_shape(*g).empty()) {
          Shape s;
          for (int ax : bt.batch_axes) s.push_back(axes.size(ax));
          s.push_back(1);
          bt.val = ir_reshape(*g, bt.val, s);
        }
        ub = union_batch_axes(ub, bt.batch_axes);
        bts.push_back(bt);
      }
      std::vector<ValueId> ids;
      for (auto& bt : bts) {
        bt = align_batch_axes(*g, bt, ub, axes);
        ids.push_back(bt.val);
      }
      int last_ax = static_cast<int>(g->node(ids[0]).shape.size()) - 1;
      BatchedTensor out;
      out.val = ir_concat(*g, ids, last_ax);
      out.batch_axes = ub;
      return out;
    }

    if (name == "H") {
      if (args.size() != 1) throw RefuseError("H(p) takes 1 argument");
      BatchedTensor p = require_tensor(args[0], "H");
      Shape fs = g->node(p.val).shape;
      ValueId zero = ir_zeros(*g, fs);
      ValueId one = ir_ones(*g, fs);
      ValueId pos = ir_binary(*g, OpKind::CmpLt, zero, p.val);
      ValueId safe_p = ir_where(*g, pos, p.val, one);
      ValueId plogp = ir_where(
          *g, pos, ir_binary(*g, OpKind::Mul, p.val, ir_unary(*g, OpKind::Log, safe_p)), zero);
      BatchedTensor term;
      term.val = ir_unary(*g, OpKind::Neg, plogp);
      term.batch_axes = p.batch_axes;
      return call_builtin("sum", {term});
    }

    throw RefuseError("builtin '" + name + "' is not supported in sel2metal");
  }

  // ------------------------------------------------------------------ Expression Evaluation

  LVal eval(const ExprPtr& expr, const LEnvPtr& env) {
    auto wit = expr_where_map.find(expr.get());
    if (wit != expr_where_map.end()) {
      auto cenv = env->child();
      bind_defs(cenv, wit->second);
      return eval_inner(expr, cenv);
    }
    return eval_inner(expr, env);
  }

  ArgSource source_of(const ExprPtr& arg, const LEnvPtr& env) {
    return [this, arg, env]() -> LVal { return eval(arg, env); };
  }

  LVal eval_inner(const ExprPtr& expr, const LEnvPtr& env) {
    return std::visit(
        [&](const auto& node) -> LVal {
          using T = std::decay_t<decltype(node)>;
          if constexpr (std::is_same_v<T, EName>) {
            if (outer_graph_for_capture && g != outer_graph_for_capture) {
              const LEnv* cur = env.get();
              while (cur) {
                auto vit = cur->vars.find(node.id);
                if (vit != cur->vars.end()) {
                  if (cur->arg_sources.count(node.id) && cur->args_epoch != current_graph_epoch) break;
                  if (cur->created_graph == outer_graph_for_capture ||
                      is_strict_ancestor_env(cur, scan_root_env)) {
                    return capture_lval_from_outer(vit->second);
                  }
                  break;
                }
                if (cur->thunks.count(node.id)) {
                  if (probe_depth == 0 && eval_outer_thunk_fn &&
                      is_strict_ancestor_env(cur, scan_root_env)) {
                    return eval_outer_thunk_fn(const_cast<LEnv*>(cur), node.id);
                  }
                  break;
                }
                cur = cur->parent.get();
              }
            }
            return lookup_with_published(env, node.id);
          } else if constexpr (std::is_same_v<T, EParam>) {
            if (!env->has(node.name)) {
              throw RefuseError("?" + node.name +
                                " is a decision variable and must appear inside a selection (@ ...)");
            }
            return lookup(env, node.name);
          } else if constexpr (std::is_same_v<T, ENum>) {
            return make_scalar(std::stod(node.text));
          } else if constexpr (std::is_same_v<T, EStr>) {
            return StringVal{node.value};
          } else if constexpr (std::is_same_v<T, ETup>) {
            TupleVal tv;
            for (const auto& it : node.items) tv.items.push_back(eval(it, env));
            return tv;
          } else if constexpr (std::is_same_v<T, EVec>) {
            if (node.items.empty()) throw RefuseError("empty vector literal [] has no shape");
            std::vector<BatchedTensor> items;
            std::vector<int> ub;
            bool all_host_const = true;
            for (const auto& it : node.items) {
              LVal v = coerce_value(eval(it, env));
              if (is_poison(v) || is_uninit(v)) return PoisonVal{};
              BatchedTensor bt = require_tensor(v, "vector literal");
              ub = union_batch_axes(ub, bt.batch_axes);
              if (!bt.host_const.has_value() || !bt.batch_axes.empty()) all_host_const = false;
              items.push_back(bt);
            }
            Shape common_item = items[0].item_shape(*g);
            for (size_t i = 1; i < items.size(); ++i) {
              common_item = broadcast_item_shapes(common_item, items[i].item_shape(*g));
            }
            for (auto& bt : items) {
              if (bt.item_shape(*g) != common_item) {
                all_host_const = false;
                bt = broadcast_item_to(*g, bt, common_item, axes);
              }
            }
            if (all_host_const) {
              Shape stacked = {static_cast<int64_t>(items.size())};
              stacked.insert(stacked.end(), common_item.begin(), common_item.end());
              std::vector<double> const_vals;
              const_vals.reserve(static_cast<size_t>(shape_numel(stacked)));
              for (const auto& bt : items) {
                const_vals.insert(const_vals.end(), bt.host_const->begin(), bt.host_const->end());
              }
              return make_const_tensor(stacked, const_vals);
            }
            std::vector<ValueId> pieces;
            int stack_ax = static_cast<int>(ub.size());
            for (auto& bt : items) {
              bt = align_batch_axes(*g, bt, ub, axes);
              Shape rs;
              for (int a : ub) rs.push_back(axes.size(a));
              rs.push_back(1);
              for (int64_t d : common_item) rs.push_back(d);
              pieces.push_back(ir_reshape(*g, bt.val, rs));
            }
            BatchedTensor out;
            out.val = ir_concat(*g, pieces, stack_ax);
            out.batch_axes = ub;
            return out;
          } else if constexpr (std::is_same_v<T, ENorm>) {
            LVal xv = coerce_value(eval(node.expr, env));
            if (is_poison(xv) || is_uninit(xv)) return PoisonVal{};
            BatchedTensor x = require_tensor(xv, "norm ||x||");
            if (!node.sub.has_value()) {
              BatchedTensor sq = arith_tensors("*", x, x);
              BatchedTensor s = require_tensor(call_builtin("sum", {sq}), "||x||");
              Shape fs = g->node(s.val).shape;
              ValueId zero = ir_zeros(*g, fs);
              ValueId one = ir_ones(*g, fs);
              ValueId pos = ir_binary(*g, OpKind::CmpLt, zero, s.val);
              ValueId safe_s = ir_where(*g, pos, s.val, one);
              BatchedTensor out;
              out.val = ir_where(*g, pos, ir_unary(*g, OpKind::Sqrt, safe_s), zero);
              out.batch_axes = s.batch_axes;
              return out;
            }
            if (*node.sub == "inf") {
              non_smooth_seen = true;
              LVal ab = call_builtin("abs", {x});
              return call_builtin("max", {ab});
            }
            double p = std::stod(*node.sub);
            if (p == 1.0) {
              non_smooth_seen = true;
              LVal ab = call_builtin("abs", {x});
              return call_builtin("sum", {ab});
            }
            LVal ab = call_builtin("abs", {x});
            LVal pw = eval_arith("^", ab, make_scalar(p));
            LVal sm = call_builtin("sum", {pw});
            return eval_arith("^", sm, make_scalar(1.0 / p));
          } else if constexpr (std::is_same_v<T, ENeg>) {
            LVal raw_v = eval(node.expr, env);
            if (auto* fn = std::get_if<std::shared_ptr<FnVal>>(&raw_v.v)) {
              return std::make_shared<FnVal>(FnArithFn{"neg", *fn, nullptr, -1.0, false});
            }
            LVal v = coerce_value(raw_v);
            if (is_poison(v)) return PoisonVal{};
            if (is_uninit(v)) return v;
            BatchedTensor bt = require_tensor(v, "unary -");
            if (bt.scalar_const.has_value() && bt.batch_axes.empty()) {
              return make_scalar(-(*bt.scalar_const));
            }
            BatchedTensor out;
            out.val = ir_unary(*g, OpKind::Neg, bt.val);
            out.batch_axes = bt.batch_axes;
            return out;
          } else if constexpr (std::is_same_v<T, ENot>) {
            LVal v = coerce_value(eval(node.expr, env));
            if (is_poison(v) || is_uninit(v)) return PoisonVal{};
            BatchedTensor bt = require_tensor(v, "not");
            ValueId zero = ir_zeros(*g, g->node(bt.val).shape);
            BatchedTensor out;
            out.val = ir_binary(*g, OpKind::CmpEq, bt.val, zero);
            out.batch_axes = bt.batch_axes;
            return out;
          } else if constexpr (std::is_same_v<T, EBinOp>) {
            return eval_binop(node, env);
          } else if constexpr (std::is_same_v<T, EApp>) {
            return apply_fn_or_tensor(eval(node.fn, env), eval(node.arg, env), source_of(node.arg, env));
          } else if constexpr (std::is_same_v<T, ECall>) {
            LVal f = eval(node.fn, env);
            std::vector<LVal> args;
            for (const auto& a : node.args) args.push_back(eval(a, env));
            if (std::holds_alternative<NormalFamilyVal>(f.v)) {
              if (args.size() != 2) throw RefuseError("N(mu, sigma) takes 2 arguments");
              LVal c0 = coerce_value(args[0]), c1 = coerce_value(args[1]);
              if (is_poison(c0) || is_uninit(c0) || is_poison(c1) || is_uninit(c1)) {
                return PoisonVal{};
              }
              return NormalDistVal{require_tensor(c0, "N mu"), require_tensor(c1, "N sigma")};
            }
            if (std::holds_alternative<UniformFamilyVal>(f.v)) {
              if (args.size() != 2) throw RefuseError("U(a, b) takes 2 arguments");
              LVal c0 = coerce_value(args[0]), c1 = coerce_value(args[1]);
              if (is_poison(c0) || is_uninit(c0) || is_poison(c1) || is_uninit(c1)) {
                return PoisonVal{};
              }
              return UniformDistVal{require_tensor(c0, "U a"), require_tensor(c1, "U b")};
            }
            auto* fn_ptr = std::get_if<std::shared_ptr<FnVal>>(&f.v);
            if (!fn_ptr) {
              throw RefuseError("'" + to_ascii(node.fn) + "' is not callable");
            }
            std::vector<ArgSource> sources;
            for (const auto& a : node.args) sources.push_back(source_of(a, env));
            return call_fn(*fn_ptr, args, sources);
          } else if constexpr (std::is_same_v<T, EIndex>) {
            return eval_index(node, env);
          } else if constexpr (std::is_same_v<T, EAll>) {
            throw RefuseError("unexpected bare ':' outside slice");
          } else if constexpr (std::is_same_v<T, EDeriv>) {
            LVal f = eval(node.expr, env);
            auto* fn_ptr = std::get_if<std::shared_ptr<FnVal>>(&f.v);
            if (!fn_ptr) {
              throw RefuseError("' takes the derivative of a function; write '[x] f for gradients");
            }
            return std::make_shared<FnVal>(DerivFn{*fn_ptr});
          } else if constexpr (std::is_same_v<T, ELambda>) {
            return std::make_shared<FnVal>(
                ClosureFn{node.params, std::nullopt, node.body, env, ""});
          } else if constexpr (std::is_same_v<T, EBinder>) {
            return eval_binder(node, env);
          }
        },
        expr->v);
  }

  // After h = @[w: R] ..., `h.w` reads like the w of h, but '.' is the dot
  // product and h already is w: the answer would be w^2.
  void refuse_member_access(const EBinOp& node, const LEnvPtr& env) {
    const Expr* l = node.left.get();
    const Expr* r = node.right.get();
    while (true) {  // the name just before the dot: 2 h.w, x*h.w
      if (auto* a = std::get_if<EApp>(&l->v)) l = a->arg.get();
      else if (auto* n = std::get_if<ENeg>(&l->v)) l = n->expr.get();
      else if (auto* b = std::get_if<EBinOp>(&l->v); b && b->op != "^" && b->op != "**") l = b->right.get();
      else break;
    }
    while (true) {  // and just after it: h.w^2, h.w[0]
      if (auto* a = std::get_if<EApp>(&r->v)) r = a->fn.get();
      else if (auto* i = std::get_if<EIndex>(&r->v)) r = i->base.get();
      else if (auto* c = std::get_if<ECall>(&r->v)) r = c->fn.get();
      else if (auto* b = std::get_if<EBinOp>(&r->v)) r = b->left.get();
      else break;
    }
    auto* h = std::get_if<EName>(&l->v);
    auto* w = std::get_if<EName>(&r->v);
    if (!h || !w || env->has(w->id)) return;
    // after k = h, k.w is refused as h.w is
    std::string solved = h->id;
    for (int hops = 0; hops < 64 && !solved_unknowns.count(solved); ++hops) {
      const ThunkEntry* def = nullptr;
      for (const LEnv* e = env.get(); e && !def && !e->vars.count(solved); e = e->parent.get()) {
        auto t = e->thunks.find(solved);
        if (t != e->thunks.end()) def = t->second.get();
      }
      auto* next = def && def->def_body ? std::get_if<EName>(&def->def_body->v) : nullptr;
      if (!next) break;
      solved = next->id;
    }
    auto it = solved_unknowns.find(solved);
    if (it == solved_unknowns.end() ||
        std::find(it->second.begin(), it->second.end(), w->id) == it->second.end()) {
      return;
    }
    throw RefuseError("'" + h->id + "." + w->id + "' is the dot product of '" + h->id + "' and '" +
                      w->id + "', not the '" + w->id + "' that '" + h->id + "' solved for: write '" +
                      w->id + "' for that");
  }

  LVal eval_binop(const EBinOp& node, const LEnvPtr& env) {
    if (node.op == ".") refuse_member_access(node, env);
    if ((node.op == "^" || node.op == "**")) {
      if (auto* nm = std::get_if<ENorm>(&node.left->v)) {
        if (!nm->sub.has_value()) {
          if (auto* rn = std::get_if<ENum>(&node.right->v)) {
            if (rn->text == "2" || rn->text == "2.0") {
              LVal xv = coerce_value(eval(nm->expr, env));
              if (is_poison(xv) || is_uninit(xv)) return PoisonVal{};
              BatchedTensor x = require_tensor(xv, "||x||^2");
              BatchedTensor sq = arith_tensors("*", x, x);
              return call_builtin("sum", {sq});
            }
          }
        }
      }
    }

    if (node.op == ">>") {
      LVal a = eval(node.left, env);
      LVal b = eval(node.right, env);
      auto* fa = std::get_if<std::shared_ptr<FnVal>>(&a.v);
      auto* fb = std::get_if<std::shared_ptr<FnVal>>(&b.v);
      if (!fa || !fb) throw RefuseError("'>>' composes functions or modules");
      std::vector<std::shared_ptr<FnVal>> parts;
      if (auto* ca = std::get_if<ComposeFn>(&(*fa)->v)) {
        parts.insert(parts.end(), ca->parts.begin(), ca->parts.end());
      } else {
        parts.push_back(*fa);
      }
      if (auto* cb = std::get_if<ComposeFn>(&(*fb)->v)) {
        parts.insert(parts.end(), cb->parts.begin(), cb->parts.end());
      } else {
        parts.push_back(*fb);
      }
      return std::make_shared<FnVal>(ComposeFn{std::move(parts)});
    }

    if (node.op == "&") {
      LVal a = eval(node.left, env);
      LVal b = eval(node.right, env);
      auto* fa = std::get_if<std::shared_ptr<FnVal>>(&a.v);
      auto* fb = std::get_if<std::shared_ptr<FnVal>>(&b.v);
      if (!fa || !fb) throw RefuseError("'&' combines functions in parallel (fan-out)");
      return std::make_shared<FnVal>(FanOutFn{*fa, *fb});
    }

    if (node.op == "..") {
      double lo_f = eval_float_const(node.left, env);
      double hi_f = eval_float_const(node.right, env);
      bool is_i = (std::abs(lo_f - std::round(lo_f)) <= 1e-12 &&
                   std::abs(hi_f - std::round(hi_f)) <= 1e-12);
      return RangeVal{lo_f, hi_f, static_cast<int64_t>(std::llround(lo_f)),
                      static_cast<int64_t>(std::llround(hi_f)), is_i};
    }

    LVal left = eval(node.left, env);
    if ((node.op == "**" || node.op == "^") &&
        std::holds_alternative<std::shared_ptr<FnVal>>(left.v)) {
      int64_t n = eval_int_const(node.right, env);
      if (n < 1) throw RefuseError("function power requires n >= 1");
      auto f0 = std::get<std::shared_ptr<FnVal>>(left.v);
      if (node.op == "**" && std::holds_alternative<ModuleCtorFn>(f0->v)) {
        f0 = std::get<std::shared_ptr<FnVal>>(call_fn(f0, {}).v);
      }
      std::vector<std::shared_ptr<FnVal>> parts = {f0};
      for (int64_t k = 1; k < n; ++k) {
        if (node.op == "**") {
          LVal lv = eval(node.left, env);
          auto fk = std::get<std::shared_ptr<FnVal>>(lv.v);
          if (std::holds_alternative<ModuleCtorFn>(fk->v)) {
            fk = std::get<std::shared_ptr<FnVal>>(call_fn(fk, {}).v);
          }
          parts.push_back(fk);
        } else {
          parts.push_back(f0);
        }
      }
      return std::make_shared<FnVal>(ComposeFn{std::move(parts)});
    }

    LVal right = eval(node.right, env);
    return eval_arith(node.op, left, right);
  }

  // Is this subscript a whole number? sel keeps whole numbers and reals
  // apart and refuses a real subscript; everything here is a double, so the
  // answer is read from how the subscript is written. `no` is sure: a
  // literal with a point, a division, an unknown, a definition that is one of
  // those, a constant with a fractional value. `yes` is a whole literal, an
  // index, floor(...), and sums, differences, products and powers of those.
  // Anything else is `unknown`, and is let through as before.
  enum class Whole { yes, no, unknown };

  static Whole both_whole(Whole a, Whole b) {
    if (a == Whole::no || b == Whole::no) return Whole::no;
    return (a == Whole::yes && b == Whole::yes) ? Whole::yes : Whole::unknown;
  }

  Whole whole_value(const LVal& v) {
    if (std::holds_alternative<SlotRefVal>(v.v) || std::holds_alternative<UninitVal>(v.v)) {
      return Whole::no;                                     // an unknown is real
    }
    if (std::holds_alternative<ProbeVal>(v.v)) return Whole::yes;   // an index, being ranged
    if (auto* bt = std::get_if<BatchedTensor>(&v.v)) {
      if (bt->pure_axis_id >= 0) return Whole::yes;         // an index
      auto is_whole = [](double x) { return std::isfinite(x) && x == std::floor(x); };
      if (bt->scalar_const.has_value()) return is_whole(*bt->scalar_const) ? Whole::yes : Whole::no;
      if (bt->host_const.has_value()) {
        for (double x : *bt->host_const) {
          if (!is_whole(x)) return Whole::no;
        }
        return Whole::yes;
      }
      if (bt->val >= 0 && g->node(bt->val).op == OpKind::Param) return Whole::no;
    }
    return Whole::unknown;
  }

  Whole wholeness(const ExprPtr& e, LEnv* env, int depth = 0) {
    if (!e || depth > 16) return Whole::unknown;
    if (auto* n = std::get_if<ENum>(&e->v)) {
      return n->text.find_first_not_of("0123456789") == std::string::npos ? Whole::yes : Whole::no;
    }
    if (auto* n = std::get_if<ENeg>(&e->v)) return wholeness(n->expr, env, depth + 1);
    if (auto* n = std::get_if<EVec>(&e->v)) {               // one real entry makes them all real
      Whole all = Whole::yes;
      for (const auto& item : n->items) all = both_whole(all, wholeness(item, env, depth + 1));
      return all;
    }
    if (auto* b = std::get_if<EBinOp>(&e->v)) {
      if (b->op == "/") return Whole::no;
      if (b->op == "+" || b->op == "-" || b->op == "*" || b->op == "^") {
        return both_whole(wholeness(b->left, env, depth + 1), wholeness(b->right, env, depth + 1));
      }
      return Whole::unknown;
    }
    if (auto* a = std::get_if<EApp>(&e->v)) {               // 2 floor(x): a product
      if (std::holds_alternative<ENum>(a->fn->v)) {
        return both_whole(wholeness(a->fn, env, depth + 1), wholeness(a->arg, env, depth + 1));
      }
      return Whole::unknown;
    }
    if (auto* c = std::get_if<ECall>(&e->v)) {
      if (auto* fn = std::get_if<EName>(&c->fn->v)) {
        if (fn->id == "floor") return Whole::yes;
        if (fn->id == "mod" && c->args.size() == 2) {
          return both_whole(wholeness(c->args[0], env, depth + 1),
                            wholeness(c->args[1], env, depth + 1));
        }
      }
      return Whole::unknown;
    }
    if (auto* ix = std::get_if<EIndex>(&e->v)) return wholeness(ix->base, env, depth + 1);
    if (auto* nm = std::get_if<EName>(&e->v)) {
      for (LEnv* cur = env; cur; cur = cur->parent.get()) {
        auto vit = cur->vars.find(nm->id);
        if (vit != cur->vars.end()) return whole_value(vit->second);
        auto tit = cur->thunks.find(nm->id);
        if (tit != cur->thunks.end()) {
          if (tit->second->def_body) return wholeness(tit->second->def_body, cur, depth + 1);
          return Whole::unknown;
        }
      }
    }
    return Whole::unknown;
  }

  std::string index_text(const EIndex& node) {
    std::string s = to_ascii(node.base) + "[";
    for (size_t k = 0; k < node.args.size(); ++k) s += (k ? ", " : "") + to_ascii(node.args[k]);
    return s + "]";
  }

  // `idx` is about to pick entries of an axis of `length`: what it may be is
  // written on the node, for judge_subscripts. A probe's index is a stand-in.
  void bound_subscript(const EIndex& node, size_t axis, const BatchedTensor& idx, int64_t length) {
    if (discovery || probe_depth > 0) return;
    auto& on = g->node(idx.val).subscripts;
    const std::string where = index_text(node);
    for (const auto& b : on) {
      if (b.where == where && b.axis == static_cast<int>(axis) && b.length == length) return;
    }
    on.push_back(SubscriptBound{where, static_cast<int>(axis), length});
  }

  LVal eval_index(const EIndex& node, const LEnvPtr& env) {
    LVal base_raw = eval(node.base, env);
    if (auto* rv = std::get_if<RecViewVal>(&base_raw.v)) {
      if (node.args.size() != 1) {
        throw RefuseError("recurrence '" + rv->name + "' takes 1 time lag index");
      }
      auto lg = lag_of_expr(node.args[0], rv->time_var);
      if (!lg.has_value() || *lg < 1 || *lg > rv->max_lag) {
        throw RefuseError("inside recurrence '" + rv->name + "', read earlier steps as " +
                          rv->name + "[" + rv->time_var + " - k]");
      }
      LVal off_v = eval(node.args[0], env);
      if (auto* pv = std::get_if<ProbeVal>(&off_v.v)) {
        pv->rec->lo = std::max(pv->rec->lo, -pv->offset);
      }
      if (rv->carry_in < 0) {
        return make_const_tensor(
            rv->item_shape,
            std::vector<double>(static_cast<size_t>(shape_numel(rv->item_shape)), 0.0));
      }
      int64_t k = *lg;
      int64_t row = rv->max_lag - k;
      Shape step_full_s;
      for (int ax : rv->rec_batch_axes) step_full_s.push_back(axes.size(ax));
      for (int64_t d : rv->item_shape) step_full_s.push_back(d);

      if (opts.scan_lag_corrupt != 0 && rv->max_lag >= 2) {
        row = (row + 1) % rv->max_lag;
      } else if (opts.scan_lag_corrupt != 0) {
        BatchedTensor z;
        z.val = ir_zeros(*g, step_full_s);
        z.batch_axes = rv->rec_batch_axes;
        return z;
      }
      ValueId sl = ir_slice(*g, rv->carry_in, 0, row, row + 1); // [1, total_carry_dim]
      if (rv->col_len > 0 && (rv->col_offset > 0 || rv->col_len < g->node(sl).shape[1])) {
        sl = ir_slice(*g, sl, 1, rv->col_offset, rv->col_offset + rv->col_len);
      }
      BatchedTensor out;
      out.val = ir_reshape(*g, sl, step_full_s);
      out.batch_axes = rv->rec_batch_axes;
      return out;
    }

    LVal bv = coerce_value(base_raw);
    if (is_poison(bv) || is_uninit(bv)) return PoisonVal{};
    BatchedTensor cur = require_tensor(bv, "indexing '" + to_ascii(node.base) + "'");
    Shape is = cur.item_shape(*g);
    if (node.args.size() > is.size()) {
      throw RefuseError("too many indices (" + std::to_string(node.args.size()) +
                        ") for tensor of shape " + format_shape(is));
    }

    int item_pos = 0;
    for (size_t k = 0; k < node.args.size(); ++k) {
      Shape cur_is = cur.item_shape(*g);
      int64_t axis_len = cur_is[static_cast<size_t>(item_pos)];
      int ir_ax = static_cast<int>(cur.batch_axes.size()) + item_pos;

      if (std::holds_alternative<EAll>(node.args[k]->v)) {
        item_pos++;
        continue;
      }

      if (!std::holds_alternative<EBinOp>(node.args[k]->v) ||
          std::get<EBinOp>(node.args[k]->v).op != "..") {
        if (wholeness(node.args[k], env.get()) == Whole::no) {
          const std::string what = to_ascii(node.args[k]);
          throw RefuseError(to_ascii(node.base) + "[...]: a subscript must be a whole number, and " +
                            what + " is real; write floor(" + what + ") to round it down");
        }
      }
      LVal iv = eval(node.args[k], env);
      if (auto* pv = std::get_if<ProbeVal>(&iv.v)) {
        pv->rec->record(axis_len, pv->offset);
        ValueId sl = ir_slice(*g, cur.val, ir_ax, 0, 1);
        Shape ns = g->node(cur.val).shape;
        ns.erase(ns.begin() + ir_ax);
        cur.val = ir_reshape(*g, sl, ns);
        cur.scalar_const.reset();
        cur.host_const.reset();
        continue;
      }

      if (auto* rng = std::get_if<RangeVal>(&iv.v)) {
        int64_t lo = rng->lo < 0 ? rng->lo + axis_len : rng->lo;
        int64_t hi = rng->hi < 0 ? rng->hi + axis_len : rng->hi;
        if (lo < 0 || hi >= axis_len || hi < lo) {
          throw RefuseError(index_text(node) + ": the slice " + std::to_string(rng->lo) + ".." +
                            std::to_string(rng->hi) +
                            (hi < lo ? " runs backwards on axis " : " runs past axis ") +
                            std::to_string(k) + ", which has " + std::to_string(axis_len) +
                            (axis_len == 1 ? " entry" : " entries"));
        }
        cur.val = ir_slice(*g, cur.val, ir_ax, lo, hi + 1);
        cur.scalar_const.reset();
        cur.host_const.reset();
        item_pos++;
        continue;
      }

      LVal ic = coerce_value(iv);
      if (is_poison(ic) || is_uninit(ic)) return PoisonVal{};
      BatchedTensor ibt = require_tensor(ic, "index argument");

      // Case 1: Constant integer scalar index
      if (ibt.batch_axes.empty() && ibt.item_shape(*g).empty() && ibt.scalar_const.has_value()) {
        const double at = *ibt.scalar_const;
        const bool inside = at >= static_cast<double>(-axis_len) && at < static_cast<double>(axis_len);
        int64_t idx = inside ? static_cast<int64_t>(std::llround(at)) : 0;
        if (!inside) {
          // an index being ranged stands at 0 here: v[3 - i] over i: 1..2 is in range
          if (!discovery && probe_depth == 0) {
            throw RefuseError(out_of_axis(index_text(node), at, static_cast<int>(k), axis_len));
          }
        }
        if (inside && at != std::floor(at) && !discovery && probe_depth == 0) {
          throw RefuseError(not_whole(index_text(node), at));
        }
        if (idx < 0) idx += axis_len;
        ValueId sl = ir_slice(*g, cur.val, ir_ax, idx, idx + 1);
        Shape ns = g->node(cur.val).shape;
        ns.erase(ns.begin() + ir_ax);
        cur.val = ir_reshape(*g, sl, ns);
        cur.scalar_const.reset();
        cur.host_const.reset();
        continue;
      }

      // Case 1b: Static negative offset on a loop/range index (`v[t - 1]` with `t: 0..3`)
      if (ibt.pure_axis_id >= 0 && ibt.pure_axis_offset < 0) {
        throw RefuseError("index '" + to_ascii(node.args[k]) + "' goes below 0 in " +
                          to_ascii(node.base) + "[" + to_ascii(node.args[k]) + "]");
      }

      // Case 2: Zero-copy batch-axis view `X[i]`
      if (ibt.pure_axis_id >= 0 && ibt.pure_axis_offset == 0 && item_pos == 0 &&
          axes.size(ibt.pure_axis_id) == axis_len &&
          std::find(cur.batch_axes.begin(), cur.batch_axes.end(), ibt.pure_axis_id) ==
              cur.batch_axes.end()) {
        cur.batch_axes.push_back(ibt.pure_axis_id);
        cur.scalar_const.reset();
        cur.host_const.reset();
        continue;
      }

      bound_subscript(node, k, ibt, axis_len);

      // Case 3a: Unbatched index `ibt` into (possibly batched!) tensor `cur` (e.g. `z[t-1]` in batched MC Scan!)
      if (ibt.batch_axes.empty()) {
        ValueId gathered = ir_gather(*g, cur.val, ibt.val, ir_ax);
        cur.val = gathered;
        cur.scalar_const.reset();
        cur.host_const.reset();
        item_pos += static_cast<int>(ibt.item_shape(*g).size());
        continue;
      }

      // Case 3b: Unbatched lookup table `cur` indexed by batched `ibt` (`Em[x]`)
      if (cur.batch_axes.empty()) {
        ValueId gathered = ir_gather(*g, cur.val, ibt.val, item_pos);
        int nb = static_cast<int>(ibt.batch_axes.size());
        if (item_pos > 0 && nb > 0) {
          int rank = static_cast<int>(g->node(gathered).shape.size());
          std::vector<int> perm;
          for (int b = 0; b < nb; ++b) perm.push_back(item_pos + b);
          for (int p = 0; p < item_pos; ++p) perm.push_back(p);
          for (int r = item_pos + nb; r < rank; ++r) perm.push_back(r);
          gathered = ir_permute(*g, gathered, perm);
        }
        cur.val = gathered;
        cur.batch_axes = ibt.batch_axes;
        cur.scalar_const.reset();
        cur.host_const.reset();
        item_pos += static_cast<int>(ibt.item_shape(*g).size());
        continue;
      }

      // Case 4: Both `cur` and `ibt` are batched (disjoint `W[i, f(j)]`, diagonal `A[i, i]`, or `r[c, s[g]]`)
      if (!ibt.item_shape(*g).empty()) {
        throw RefuseError("batched multi-dimensional tensor indexing is not supported");
      }

      // Fast O(N^2) gather path when `cur.batch_axes` and `ibt.batch_axes` are disjoint!
      if (axes_disjoint(cur.batch_axes, ibt.batch_axes)) {
        ValueId gathered = ir_gather(*g, cur.val, ibt.val, ir_ax);
        int nb_cur = static_cast<int>(cur.batch_axes.size());
        int nb_idx = static_cast<int>(ibt.batch_axes.size());
        if (item_pos > 0 && nb_idx > 0) {
          int rank = static_cast<int>(g->node(gathered).shape.size());
          std::vector<int> perm;
          for (int b = 0; b < nb_cur; ++b) perm.push_back(b);
          for (int b = 0; b < nb_idx; ++b) perm.push_back(nb_cur + item_pos + b);
          for (int p = 0; p < item_pos; ++p) perm.push_back(nb_cur + p);
          for (int r = nb_cur + item_pos + nb_idx; r < rank; ++r) perm.push_back(r);
          gathered = ir_permute(*g, gathered, perm);
        }
        cur.val = gathered;
        cur.batch_axes.insert(cur.batch_axes.end(), ibt.batch_axes.begin(), ibt.batch_axes.end());
        cur.scalar_const.reset();
        cur.host_const.reset();
        continue;
      }

      std::vector<int> ub = union_batch_axes(cur.batch_axes, ibt.batch_axes);
      cur = align_batch_axes(*g, cur, ub, axes);
      ibt = align_batch_axes(*g, ibt, ub, axes);
      ir_ax = static_cast<int>(ub.size()) + item_pos;

      // Wrap negative indices cleanly: `wrapped = where(ibt < 0, ibt + axis_len, ibt)`
      Shape is_b = g->node(ibt.val).shape;
      ValueId zero_i = ir_zeros(*g, is_b);
      ValueId neg_m = ir_binary(*g, OpKind::CmpLt, ibt.val, zero_i);
      ValueId wrapped = ir_where(
          *g, neg_m,
          ir_binary(*g, OpKind::Add, ibt.val, ir_full(*g, is_b, static_cast<double>(axis_len))),
          ibt.val);

      ValueId oh = ir_one_hot(*g, wrapped, axis_len);
      Shape cs = g->node(cur.val).shape;
      Shape oh_rs;
      for (int a : ub) oh_rs.push_back(axes.size(a));
      for (size_t d = 0; d < cur_is.size(); ++d) {
        oh_rs.push_back(static_cast<int>(d) == item_pos ? axis_len : 1);
      }
      ValueId oh_b = ir_broadcast(*g, ir_reshape(*g, oh, oh_rs), cs);
      ValueId prod = ir_binary(*g, OpKind::Mul, cur.val, oh_b);
      cur.val = ir_reduce(*g, OpKind::ReduceSum, prod, ir_ax, false);
      cur.batch_axes = ub;
      cur.scalar_const.reset();
      cur.host_const.reset();
    }

    return cur;
  }

  // ------------------------------------------------------------------ Binders

  bool is_continuous_selection(const EBinder& node, const LEnvPtr& env) {
    if (node.kind == "argmin" || node.kind == "argmax") return true;
    if (node.kind == "min" || node.kind == "max") {
      if (node.bare) return true;
      for (const auto& b : node.binds) {
        if (std::holds_alternative<BindType>(b->v) || std::holds_alternative<BindRel>(b->v)) {
          return true;
        }
        if (auto* bv = std::get_if<BindVar>(&b->v)) {
          if (env->has(bv->name)) {
            LVal v = lookup(env, bv->name);
            if (auto* fn = std::get_if<std::shared_ptr<FnVal>>(&v.v)) {
              if (!collect_fn_slots(*fn).empty()) return true;
            }
          }
        }
      }
    }
    return false;
  }

  LVal eval_binder(const EBinder& node, const LEnvPtr& env) {
    if (is_continuous_selection(node, env)) {
      return SelectionVal{node, env, "", {}};
    }

    if (node.kind == "sum" || node.kind == "prod" || node.kind == "min" || node.kind == "max" ||
        node.kind == "lse" || node.kind == "all" || node.kind == "any") {
      return eval_reduce_binder(node, env);
    }
    if (node.kind == "soft") {
      return eval_soft_binder(node, env);
    }
    if (node.kind == "E") {
      return eval_expect_binder(node, env);
    }
    if (node.kind == "int") {
      return eval_integrate_binder(node, env);
    }
    if (node.kind == "grad") {
      return eval_grad_binder(node, env);
    }

    throw RefuseError("unsupported binder '" + node.kind + "'");
  }

  void parse_binder_index_ranges(
      const EBinder& node, const LEnvPtr& env, std::vector<std::string>& names,
      std::unordered_map<std::string, std::pair<int64_t, int64_t>>& fixed) {
    for (const auto& b : node.binds) {
      if (auto* bv = std::get_if<BindVar>(&b->v)) {
        names.push_back(bv->name);
      } else if (auto* bi = std::get_if<BindIn>(&b->v)) {
        names.push_back(bi->name);
        RangeVal rv = eval_range_expr(bi->domain, env, bi->name);
        fixed[bi->name] = {rv.lo, rv.hi + 1};
      } else {
        throw RefuseError("reduction binder expects index names or explicit ranges i: a..b");
      }
    }
  }

  LVal eval_reduce_binder(const EBinder& node, const LEnvPtr& env) {
    if (node.kind == "min" || node.kind == "max") non_smooth_seen = true;
    std::vector<std::string> names;
    std::unordered_map<std::string, std::pair<int64_t, int64_t>> fixed;
    parse_binder_index_ranges(node, env, names, fixed);

    if (node.kind == "sum" && !names.empty()) {
      ExprPtr lhs_ptr, rhs_ptr;
      if (auto* bo = std::get_if<EBinOp>(&node.body->v)) {
        if (bo->op == "*") {
          lhs_ptr = bo->left;
          rhs_ptr = bo->right;
        }
      } else if (auto* ap = std::get_if<EApp>(&node.body->v)) {
        lhs_ptr = ap->fn;
        rhs_ptr = ap->arg;
      }
      if (lhs_ptr && rhs_ptr) {
        auto penv = env->child();
        std::vector<std::shared_ptr<ProbeRecord>> recs(names.size());
        for (size_t m = 0; m < names.size(); ++m) {
          recs[m] = std::make_shared<ProbeRecord>();
          recs[m]->name = names[m];
          penv->vars[names[m]] = ProbeVal{recs[m], 0};
        }
        size_t saved = g->nodes.size();
        LVal rep;
        {
          ++probe_depth;
          struct Dec {
            int& d;
            ~Dec() { --d; }
          } dec{probe_depth};
          rep = coerce_value(eval(node.body, penv));
        }
        bool ok_probe = !is_poison(rep) && !is_uninit(rep);
        for (size_t m = 0; ok_probe && m < names.size(); ++m) {
          if (!fixed.count(names[m]) && !recs[m]->hi.has_value()) ok_probe = false;
        }
        if (ok_probe) {
          try_rewind_probe_nodes(saved);

          auto venv = env->child();
          std::vector<int> ax_ids;
          ax_ids.reserve(names.size());
          for (size_t m = 0; m < names.size(); ++m) {
            auto [lo, hi] = fixed.count(names[m])
                                ? fixed[names[m]]
                                : std::make_pair(recs[m]->lo, *recs[m]->hi);
            int64_t len = hi - lo;
            int ax_id = axes.create(names[m], len);
            ax_ids.push_back(ax_id);
            std::vector<double> coords(static_cast<size_t>(len));
            for (int64_t j = 0; j < len; ++j) {
              coords[static_cast<size_t>(j)] = static_cast<double>(lo + j);
            }
            BatchedTensor cbt;
            cbt.val = g->add_const({len}, std::move(coords));
            cbt.batch_axes = {ax_id};
            cbt.pure_axis_id = ax_id;
            cbt.pure_axis_offset = lo;
            venv->vars[names[m]] = cbt;
          }

          auto wit = expr_where_map.find(node.body.get());
          if (wit != expr_where_map.end()) {
            venv = venv->child();
            bind_defs(venv, wit->second);
          }

          LVal lv = eval(lhs_ptr, venv);
          LVal rv = eval(rhs_ptr, venv);
          LVal cl = coerce_value(lv), cr = coerce_value(rv);
          if (std::holds_alternative<BatchedTensor>(cl.v) &&
              std::holds_alternative<BatchedTensor>(cr.v)) {
            const auto& btl = std::get<BatchedTensor>(cl.v);
            const auto& btr = std::get<BatchedTensor>(cr.v);
            if (btl.item_shape(*g).empty() || btr.item_shape(*g).empty()) {
              if (auto contracted = try_contract_over_axes(btl, btr, ax_ids)) {
                return *contracted;
              }
            }
          }
          LVal prod_v = std::holds_alternative<EApp>(node.body->v) ? apply_fn_or_tensor(lv, rv)
                                                                   : eval_arith("*", lv, rv);
          BatchedTensor pbt = require_tensor(prod_v, "sum body");
          return reduce_over_batch_axes(node.kind, pbt, ax_ids);
        }
      }
    }

    GridEvalResult gr = eval_over_index_grid(names, fixed, node.body, env);
    if (gr.poisoned) return gr.poison_rep;
    BatchedTensor bt = require_tensor(gr.body_val, "reduction '" + node.kind + "'");
    return reduce_over_batch_axes(node.kind, bt, gr.created_axes);
  }

  BatchedTensor reduce_over_batch_axes(const std::string& kind, BatchedTensor bt,
                                       const std::vector<int>& red_axes) {
    OpKind op = OpKind::ReduceSum;
    if (kind == "sum" || kind == "any") op = OpKind::ReduceSum;
    else if (kind == "prod" || kind == "all") op = OpKind::ReduceProd;
    else if (kind == "min") op = OpKind::ReduceMin;
    else if (kind == "max") op = OpKind::ReduceMax;
    else if (kind == "lse") op = OpKind::ReduceLse;

    for (int rax : red_axes) {
      auto it = std::find(bt.batch_axes.begin(), bt.batch_axes.end(), rax);
      int64_t len = axes.size(rax);
      if (it != bt.batch_axes.end()) {
        int pos = static_cast<int>(it - bt.batch_axes.begin());
        bt.val = ir_reduce(*g, op, bt.val, pos, false);
        bt.batch_axes.erase(it);
      } else {
        if (kind == "sum") {
          ValueId factor = ir_full(*g, g->node(bt.val).shape, static_cast<double>(len));
          bt.val = ir_binary(*g, OpKind::Mul, bt.val, factor);
        } else if (kind == "prod") {
          ValueId exp_v = ir_full(*g, g->node(bt.val).shape, static_cast<double>(len));
          bt.val = ir_binary(*g, OpKind::Pow, bt.val, exp_v);
        } else if (kind == "lse") {
          ValueId lgn = ir_full(*g, g->node(bt.val).shape, std::log(static_cast<double>(len)));
          bt.val = ir_binary(*g, OpKind::Add, bt.val, lgn);
        }
      }
    }
    if (kind == "any" || kind == "all") {
      ValueId zero = ir_zeros(*g, g->node(bt.val).shape);
      bt.val = ir_binary(*g, OpKind::CmpLt, zero, bt.val);
    }
    bt.pure_axis_id = -1;
    bt.scalar_const.reset();
    bt.host_const.reset();
    return bt;
  }

  LVal eval_soft_binder(const EBinder& node, const LEnvPtr& env) {
    std::vector<std::string> names;
    std::unordered_map<std::string, std::pair<int64_t, int64_t>> fixed;
    parse_binder_index_ranges(node, env, names, fixed);
    if (names.size() != 1) {
      throw RefuseError("soft selection (%[j; tau]) takes a single index variable");
    }

    BatchedTensor temp_bt = make_scalar(1.0);
    if (node.temp) {
      LVal tv = coerce_value(eval(node.temp, env));
      if (is_poison(tv) || is_uninit(tv)) return PoisonVal{};
      temp_bt = require_tensor(tv, "soft selection temperature");
    }
    if (opts.softmax_temp_scale != 1.0) {
      temp_bt = arith_tensors("*", temp_bt, make_scalar(opts.softmax_temp_scale));
    }

    GridEvalResult gr = eval_over_index_grid(names, fixed, node.body, env);
    if (gr.poisoned) return PoisonVal{};

    BatchedTensor scores = require_tensor(gr.body_val, "soft selection score");
    if (!scores.item_shape(*g).empty()) {
      throw RefuseError("soft selection requires a scalar score per outcome");
    }

    int j_ax = gr.created_axes[0];
    std::vector<int> outer_axes;
    for (int a : scores.batch_axes) {
      if (a != j_ax) outer_axes.push_back(a);
    }
    for (int a : temp_bt.batch_axes) {
      if (a != j_ax &&
          std::find(outer_axes.begin(), outer_axes.end(), a) == outer_axes.end()) {
        outer_axes.push_back(a);
      }
    }
    std::vector<int> full_axes = outer_axes;
    full_axes.push_back(j_ax);

    scores = align_batch_axes(*g, scores, full_axes, axes);
    BatchedTensor neg_scores;
    neg_scores.val = ir_unary(*g, OpKind::Neg, scores.val);
    neg_scores.batch_axes = full_axes;

    BatchedTensor logits = arith_tensors("/", neg_scores, temp_bt);
    logits = align_batch_axes(*g, logits, full_axes, axes);

    int sm_axis = static_cast<int>(full_axes.size()) - 1;
    BatchedTensor probs;
    probs.val = ir_softmax(*g, logits.val, sm_axis);
    probs.batch_axes = outer_axes;

    ValueId lse = ir_reduce(*g, OpKind::ReduceLse, logits.val, sm_axis, /*keepdims=*/true);
    BatchedTensor log_probs;
    log_probs.val =
        ir_binary(*g, OpKind::Sub, logits.val, ir_broadcast(*g, lse, g->node(logits.val).shape));
    log_probs.batch_axes = outer_axes;

    return DiscreteDistVal{probs, log_probs, gr.ranges[0].first};
  }

  LVal eval_expect_binder(const EBinder& node, const LEnvPtr& env) {
    return eval_expect_step(node.binds, 0, node.body, env);
  }

  ValueId add_minibatch_input(int64_t B, int64_t N) {
    std::string mb_name = "__batch_idx_" + std::to_string(g->inputs.size());
    IRNode in_n;
    in_n.op = OpKind::Input;
    in_n.name = mb_name;
    in_n.shape = {B};
    ValueId mb_idx_id = g->add_node(std::move(in_n));

    InputSpec is;
    is.name = mb_name;
    is.value_id = mb_idx_id;
    is.shape = {B};
    is.is_minibatch_index = true;
    is.dataset_rows = N;
    is.default_values.resize(static_cast<size_t>(B));
    for (int64_t r = 0; r < B; ++r) {
      is.default_values[static_cast<size_t>(r)] = static_cast<double>(r % N);
    }
    g->inputs.push_back(std::move(is));
    return mb_idx_id;
  }

  LVal eval_expect_step(const std::vector<BindPtr>& binds, size_t idx, const ExprPtr& body,
                        const LEnvPtr& env) {
    if (idx >= binds.size()) return eval(body, env);
    auto* bd = std::get_if<BindDraw>(&binds[idx]->v);
    if (!bd) throw RefuseError("E[...] requires draw bindings like x ~ D");

    LVal dist_v = eval(bd->dist, env);
    if (is_poison(dist_v) || is_uninit(dist_v)) return PoisonVal{};

    // Case 1: Discrete distribution (`E[j ~ %[j; tau] score] val`)
    if (auto* dd = std::get_if<DiscreteDistVal>(&dist_v.v)) {
      if (bd->tupled || bd->names.size() != 1) {
        throw RefuseError("discrete soft-selection draw binds a single index name");
      }
      Shape ps = dd->probs.item_shape(*g);
      int64_t N = ps[0];
      int j_ax = axes.create(bd->names[0], N);

      std::vector<double> coords(static_cast<size_t>(N));
      for (int64_t k = 0; k < N; ++k) {
        coords[static_cast<size_t>(k)] = static_cast<double>(dd->lo + k);
      }
      BatchedTensor j_bt;
      j_bt.val = g->add_const({N}, std::move(coords));
      j_bt.batch_axes = {j_ax};
      j_bt.pure_axis_id = j_ax;
      j_bt.pure_axis_offset = dd->lo;

      auto cenv = env->child();
      cenv->vars[bd->names[0]] = j_bt;
      LVal inner_v = coerce_value(eval_expect_step(binds, idx + 1, body, cenv));
      if (is_poison(inner_v) || is_uninit(inner_v)) return PoisonVal{};
      BatchedTensor val_bt = require_tensor(inner_v, "E[...] body");

      BatchedTensor p_batched = dd->probs;
      p_batched.batch_axes.push_back(j_ax);

      if (auto contracted = try_contract_over_axis(p_batched, val_bt, j_ax)) {
        return *contracted;
      }
      BatchedTensor prod = arith_tensors("*", p_batched, val_bt);
      return reduce_over_batch_axes("sum", prod, {j_ax});
    }

    // Case 2: Lazy 1D token WindowSet (`E[(x, y) ~ windows(C, L)] ...`)
    if (auto* ws = std::get_if<WindowSetVal>(&dist_v.v)) {
      int64_t N = ws->num_rows();
      // For pure evaluations on huge test corpora (> 65536 rows), deterministically stride to 8192 rows
      // unless training with minibatches or smaller dataset!
      bool use_minibatch = (!discovery && batch_override > 0 && batch_override < N);
      int64_t B = use_minibatch ? static_cast<int64_t>(batch_override)
                                : (discovery ? 1 : std::min<int64_t>(N, 16384));
      int row_ax = axes.create("win_row", B);

      ValueId row_idx_id = -1;
      if (use_minibatch) {
        row_idx_id = add_minibatch_input(B, N);
      } else {
        std::vector<double> ridx(static_cast<size_t>(B));
        for (int64_t r = 0; r < B; ++r) {
          int64_t pos = (B < N) ? ((r * N) / B) : r;
          ridx[static_cast<size_t>(r)] = static_cast<double>(pos);
        }
        row_idx_id = g->add_const({B}, std::move(ridx));
      }

      // Upload only the contiguous slice `tokens[start_offset .. start_offset + total_len]` once!
      std::vector<double> slice_toks(
          ws->tokens->begin() + static_cast<ptrdiff_t>(ws->start_offset),
          ws->tokens->begin() + static_cast<ptrdiff_t>(ws->start_offset + ws->total_len));
      ValueId tok_1d = g->add_const({ws->total_len}, std::move(slice_toks));

      BatchedTensor x_bt, y_bt;
      x_bt.batch_axes = {row_ax};
      y_bt.batch_axes = {row_ax};
      if (ws->width == 1) {
        x_bt.val = ir_gather(*g, tok_1d, row_idx_id, 0);
        ValueId row_p1 = ir_binary(*g, OpKind::Add, row_idx_id, ir_ones(*g, {B}));
        y_bt.val = ir_gather(*g, tok_1d, row_p1, 0);
      } else {
        const int64_t W = ws->width;
        std::vector<double> offs_x(static_cast<size_t>(W)), offs_y(static_cast<size_t>(W));
        for (int64_t w = 0; w < W; ++w) {
          offs_x[static_cast<size_t>(w)] = static_cast<double>(w);
          offs_y[static_cast<size_t>(w)] = static_cast<double>(w + 1);
        }
        ValueId base_2d = ir_broadcast(*g, ir_reshape(*g, row_idx_id, {B, 1}), {B, W});
        ValueId ix_2d = ir_binary(
            *g, OpKind::Add, base_2d, ir_broadcast(*g, g->add_const({1, W}, std::move(offs_x)), {B, W}));
        ValueId iy_2d = ir_binary(
            *g, OpKind::Add, base_2d, ir_broadcast(*g, g->add_const({1, W}, std::move(offs_y)), {B, W}));
        x_bt.val = ir_gather(*g, tok_1d, ix_2d, 0); // [B, W]
        y_bt.val = ir_gather(*g, tok_1d, iy_2d, 0); // [B, W]
      }

      auto cenv = env->child();
      if (bd->tupled) {
        if (bd->names.size() != 2) throw RefuseError("windows(...) yields 2 columns (x, y)");
        cenv->vars[bd->names[0]] = x_bt;
        cenv->vars[bd->names[1]] = y_bt;
      } else {
        cenv->vars[bd->names[0]] = TupleVal{{x_bt, y_bt}};
      }

      LVal inner_v = coerce_value(eval_expect_step(binds, idx + 1, body, cenv));
      if (is_poison(inner_v) || is_uninit(inner_v)) return PoisonVal{};
      BatchedTensor val_bt = require_tensor(inner_v, "E[... ~ windows] body");

      BatchedTensor summed = reduce_over_batch_axes("sum", val_bt, {row_ax});
      ValueId denom = ir_full(*g, g->node(summed.val).shape, static_cast<double>(B));
      summed.val = ir_binary(*g, OpKind::Div, summed.val, denom);
      return summed;
    }

    // Case 3: DataSet (`E[(x, y) ~ D] loss`)
    if (auto* ds = std::get_if<DataSetVal>(&dist_v.v)) {
      int64_t N = ds->num_rows;
      bool use_minibatch = (!discovery && batch_override > 0 && batch_override < N);
      int64_t B = use_minibatch ? static_cast<int64_t>(batch_override) : N;
      int row_ax = axes.create("batch_row", B);

      ValueId mb_idx_id = use_minibatch ? add_minibatch_input(B, N) : -1;

      std::vector<LVal> col_vals;
      for (size_t c = 0; c < ds->columns.size(); ++c) {
        ValueId col_id = g->add_const(ds->columns[c].shape, ds->columns[c].values);
        if (use_minibatch) {
          col_id = ir_gather(*g, col_id, mb_idx_id, 0);
        }
        BatchedTensor cbt;
        cbt.val = col_id;
        cbt.batch_axes = {row_ax};
        col_vals.push_back(cbt);
      }

      auto cenv = env->child();
      if (bd->tupled) {
        if (bd->names.size() != col_vals.size()) {
          throw RefuseError("tuple draw (" + std::to_string(bd->names.size()) +
                            " names) does not match dataset with " +
                            std::to_string(col_vals.size()) + " column(s)");
        }
        for (size_t c = 0; c < col_vals.size(); ++c) cenv->vars[bd->names[c]] = col_vals[c];
      } else {
        if (col_vals.size() == 1) cenv->vars[bd->names[0]] = col_vals[0];
        else cenv->vars[bd->names[0]] = TupleVal{col_vals};
      }

      LVal inner_v = coerce_value(eval_expect_step(binds, idx + 1, body, cenv));
      if (is_poison(inner_v) || is_uninit(inner_v)) return PoisonVal{};
      BatchedTensor val_bt = require_tensor(inner_v, "E[... ~ D] body");

      BatchedTensor summed = reduce_over_batch_axes("sum", val_bt, {row_ax});
      ValueId denom = ir_full(*g, g->node(summed.val).shape, static_cast<double>(B));
      summed.val = ir_binary(*g, OpKind::Div, summed.val, denom);
      return summed;
    }

    // Case 4: Continuous Monte Carlo (`E[z ~ N]`, `E[z ~ N(mu, s)]`, `E[u ~ U]`, `E[u ~ U(a, b)]`)
    if (std::holds_alternative<NormalFamilyVal>(dist_v.v) ||
        std::holds_alternative<NormalDistVal>(dist_v.v) ||
        std::holds_alternative<UniformFamilyVal>(dist_v.v) ||
        std::holds_alternative<UniformDistVal>(dist_v.v)) {
      if (bd->tupled || bd->names.size() != 1) {
        throw RefuseError("continuous distribution draw binds a single variable name");
      }
      const Bind* bind_key = binds[idx].get();
      bool is_bare_family = std::holds_alternative<NormalFamilyVal>(dist_v.v) ||
                            std::holds_alternative<UniformFamilyVal>(dist_v.v);
      bool is_normal = std::holds_alternative<NormalFamilyVal>(dist_v.v) ||
                       std::holds_alternative<NormalDistVal>(dist_v.v);

      if (is_bare_family && discovery) {
        auto& nslot = mc_noise_slots[bind_key];
        if (!nslot) {
          nslot = std::make_shared<SlotDef>();
          nslot->name = "__mc_" + bd->names[0];
          nslot->fallback = Shape{};
          nslot->is_noise_probe = true;
        }
        auto cenv = env->child();
        cenv->vars[bd->names[0]] = read_slot(nslot);
        return eval_expect_step(binds, idx + 1, body, cenv);
      }

      Shape item_s;
      std::vector<int> param_b_axes;
      BatchedTensor p0 = make_scalar(0.0), p1 = make_scalar(1.0);
      if (!is_bare_family) {
        if (auto* nd = std::get_if<NormalDistVal>(&dist_v.v)) {
          auto [a, b] = align_pair(*g, nd->mu, nd->sigma, axes);
          p0 = a;
          p1 = b;
        } else {
          const auto& ud = std::get<UniformDistVal>(dist_v.v);
          auto [a, b] = align_pair(*g, ud.lo, ud.hi, axes);
          p0 = a;
          p1 = b;
        }
        item_s = p0.item_shape(*g);
        param_b_axes = p0.batch_axes;
      } else {
        auto it = mc_noise_slots.find(bind_key);
        if (it != mc_noise_slots.end() && it->second->shape.has_value()) {
          item_s = *it->second->shape;
        }
      }

      if (discovery) {
        BatchedTensor dummy;
        Shape fs;
        for (int ax : param_b_axes) fs.push_back(axes.size(ax));
        for (int64_t d : item_s) fs.push_back(d);
        dummy.val = ir_zeros(*g, fs);
        dummy.batch_axes = param_b_axes;
        auto cenv = env->child();
        cenv->vars[bd->names[0]] = dummy;
        return eval_expect_step(binds, idx + 1, body, cenv);
      }

      int64_t S = std::max(1, samples_override);
      int mc_ax = axes.create("mc_" + bd->names[0], S);
      std::vector<int> z_axes = param_b_axes;
      z_axes.push_back(mc_ax);

      Shape z_full_s;
      for (int ax : z_axes) z_full_s.push_back(axes.size(ax));
      for (int64_t d : item_s) z_full_s.push_back(d);

      std::mt19937_64 rng(0xD1B54A32D192ED03ULL ^
                           (static_cast<uint64_t>(opts.seed + 37) * 0x94D049BB133111EBULL) ^
                           (++mc_draws * 0x9E3779B97F4A7C15ULL));
      std::vector<double> eps_vals(static_cast<size_t>(shape_numel(z_full_s)));
      if (is_normal) {
        std::normal_distribution<double> nd(0.0, 1.0);
        for (double& v : eps_vals) v = nd(rng);
      } else {
        std::uniform_real_distribution<double> ud(0.0, 1.0);
        for (double& v : eps_vals) v = ud(rng);
      }

      BatchedTensor z_bt;
      z_bt.val = g->add_const(z_full_s, std::move(eps_vals));
      z_bt.batch_axes = z_axes;

      if (!is_bare_family) {
        if (is_normal) {
          z_bt = arith_tensors("+", p0, arith_tensors("*", p1, z_bt));
        } else {
          z_bt = arith_tensors("+", p0, arith_tensors("*", arith_tensors("-", p1, p0), z_bt));
        }
      }

      auto cenv = env->child();
      cenv->vars[bd->names[0]] = z_bt;
      LVal inner_v = coerce_value(eval_expect_step(binds, idx + 1, body, cenv));
      if (is_poison(inner_v) || is_uninit(inner_v)) return PoisonVal{};
      BatchedTensor val_bt = require_tensor(inner_v, "E[z ~ N/U] body");

      BatchedTensor summed = reduce_over_batch_axes("sum", val_bt, {mc_ax});
      ValueId denom = ir_full(*g, g->node(summed.val).shape, static_cast<double>(S));
      summed.val = ir_binary(*g, OpKind::Div, summed.val, denom);
      return summed;
    }

    throw RefuseError("E[...] draw source is not a supported dataset or probability distribution");
  }

  LVal eval_integrate_binder(const EBinder& node, const LEnvPtr& env) {
    if (node.binds.empty()) throw RefuseError("int[...] requires >= 1 domain binding");
    struct Dom {
      std::string name;
      double lo;
      double hi;
    };
    std::vector<Dom> doms;
    for (const auto& b : node.binds) {
      auto* bi = std::get_if<BindIn>(&b->v);
      if (!bi) throw RefuseError("int[...] requires range bindings like int[x: a..b]");
      RangeVal rv = eval_range_expr(bi->domain, env, "int[" + bi->name + "]");
      if (!std::isfinite(rv.lo_f) || !std::isfinite(rv.hi_f)) {
        throw RefuseError("int[" + bi->name + "]: integration bounds must be finite");
      }
      doms.push_back({bi->name, rv.lo_f, rv.hi_f});
    }

    int q_pts = quad_override > 0 ? quad_override
                                  : (doms.size() == 1 ? 64 : (doms.size() == 2 ? 32 : 20));
    std::vector<double> gl_x, gl_w;
    gauss_legendre(q_pts, gl_x, gl_w);

    auto cenv = env->child();
    std::vector<int> q_axes;
    std::vector<BatchedTensor> w_tensors;

    for (const auto& d : doms) {
      int ax = axes.create("quad_" + d.name, q_pts);
      q_axes.push_back(ax);
      std::vector<double> pts(static_cast<size_t>(q_pts));
      std::vector<double> wts(static_cast<size_t>(q_pts));
      double half = 0.5 * (d.hi - d.lo);
      double mid = 0.5 * (d.hi + d.lo);
      for (int i = 0; i < q_pts; ++i) {
        pts[static_cast<size_t>(i)] = half * gl_x[static_cast<size_t>(i)] + mid;
        wts[static_cast<size_t>(i)] = half * gl_w[static_cast<size_t>(i)];
      }
      BatchedTensor pbt;
      pbt.val = g->add_const({q_pts}, std::move(pts));
      pbt.batch_axes = {ax};
      cenv->vars[d.name] = pbt;

      BatchedTensor wbt;
      wbt.val = g->add_const({q_pts}, std::move(wts));
      wbt.batch_axes = {ax};
      w_tensors.push_back(wbt);
    }

    LVal bv = coerce_value(eval(node.body, cenv));
    if (is_poison(bv) || is_uninit(bv)) return PoisonVal{};
    BatchedTensor val = require_tensor(bv, "int[...] integrand");
    for (const auto& wt : w_tensors) {
      val = arith_tensors("*", val, wt);
    }
    return reduce_over_batch_axes("sum", val, q_axes);
  }

  LVal eval_grad_binder(const EBinder& node, const LEnvPtr& env) {
    if (node.binds.size() != 1 || !std::holds_alternative<BindVar>(node.binds[0]->v)) {
      throw RefuseError("'[x] f takes a single variable name");
    }
    std::string var_name = std::get<BindVar>(node.binds[0]->v).name;
    LVal x_raw = coerce_value(lookup_with_published(env, var_name));
    if (is_poison(x_raw) || is_uninit(x_raw)) return PoisonVal{};
    BatchedTensor x0 = require_tensor(x_raw, "'[" + var_name + "]");

    auto run_for_x = [&](const BatchedTensor& x_in, ValueId& z_out,
                         BatchedTensor& y_out) -> LVal {
      IRNode zn;
      zn.op = OpKind::Reshape;
      zn.shape = g->node(x_in.val).shape;
      zn.inputs = {x_in.val};
      z_out = g->add_node(std::move(zn));

      BatchedTensor z_bt = x_in;
      z_bt.val = z_out;
      z_bt.pure_axis_id = -1;
      z_bt.scalar_const.reset();
      z_bt.host_const.reset();

      auto cenv = env->child();
      cenv->vars[var_name] = z_bt;
      DerivScope in_derivative(deriv_depth);
      LVal y_raw = coerce_value(eval(node.body, cenv));
      if (is_poison(y_raw) || is_uninit(y_raw)) return PoisonVal{};
      y_out = require_tensor(y_raw, "'[" + var_name + "] body");
      if (!y_out.item_shape(*g).empty()) {
        throw RefuseError("'[" + var_name + "] requires a scalar-valued body, got " +
                          format_shape(y_out.item_shape(*g)));
      }
      return y_out;
    };

    ValueId z_id = -1;
    BatchedTensor y_bt;
    if (is_poison(run_for_x(x0, z_id, y_bt))) return PoisonVal{};

    std::vector<int> ub = union_batch_axes(x0.batch_axes, y_bt.batch_axes);
    if (x0.item_shape(*g).empty()) {
      ValueId tan_seed = ir_ones(*g, g->node(z_id).shape);
      if (auto jvp_id = build_jvp(*g, z_id, tan_seed, y_bt.val, opts.vjp_sign_scale)) {
        BatchedTensor out;
        out.val = *jvp_id;
        out.batch_axes = y_bt.batch_axes;
        if (out.batch_axes != ub) {
          out = align_batch_axes(*g, out, ub, axes);
        }
        return out;
      }
    }
    if (ub != x0.batch_axes) {
      BatchedTensor x0_ub = align_batch_axes(*g, x0, ub, axes);
      if (is_poison(run_for_x(x0_ub, z_id, y_bt))) return PoisonVal{};
    }
    y_bt = align_batch_axes(*g, y_bt, ub, axes);

    ValueId seed = ir_ones(*g, g->node(y_bt.val).shape);
    auto grads = build_vjp(*g, y_bt.val, seed, {z_id}, opts.vjp_sign_scale);

    BatchedTensor out;
    out.val = grads[0];
    out.batch_axes = ub;
    return out;
  }

  // ------------------------------------------------------------------ Selection & Constraints Lowering

  std::vector<std::shared_ptr<SlotDef>> collect_fn_slots(const std::shared_ptr<FnVal>& fn) {
    std::vector<std::shared_ptr<SlotDef>> out;
    std::visit(
        [&](const auto& f) {
          using T = std::decay_t<decltype(f)>;
          if constexpr (std::is_same_v<T, ModuleInstFn>) {
            for (const auto& s : f.slots) {
              if (std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
            }
            for (const auto& s : collect_fn_slots(f.inner)) {
              if (std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
            }
          } else if constexpr (std::is_same_v<T, ComposeFn>) {
            for (const auto& p : f.parts) {
              for (const auto& s : collect_fn_slots(p)) {
                if (std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
              }
            }
          } else if constexpr (std::is_same_v<T, FanOutFn>) {
            for (const auto& s : collect_fn_slots(f.left)) {
              if (std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
            }
            for (const auto& s : collect_fn_slots(f.right)) {
              if (std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
            }
          } else if constexpr (std::is_same_v<T, ParFn>) {
            for (const auto& br : f.branches) {
              for (const auto& s : collect_fn_slots(br)) {
                if (std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
              }
            }
          } else if constexpr (std::is_same_v<T, MappedFn> || std::is_same_v<T, DerivFn>) {
            for (const auto& s : collect_fn_slots(f.inner)) {
              if (std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
            }
          } else if constexpr (std::is_same_v<T, ChebFnVal>) {
            if (f.slot && std::find(out.begin(), out.end(), f.slot) == out.end()) {
              out.push_back(f.slot);
            }
          }
        },
        fn->v);
    return out;
  }

  struct ParsedStrategyExtras {
    std::unordered_map<std::string, std::pair<std::string, std::vector<int64_t>>> disc;
    std::vector<std::pair<std::string, ExprPtr>> start_exprs;
    std::shared_ptr<FnVal> rule_fn;
  };

  StrategySpec parse_strategy_spec(const std::string& target_name, const LEnvPtr& env,
                                   ParsedStrategyExtras& extras) {
    StrategySpec spec;
    auto it = strategies.find(target_name);
    if (it == strategies.end()) {
      spec.stages.push_back(SolverStageSpec{"auto", 1e-2, 0});
      return spec;
    }
    const SStrategy& st = it->second;

    std::function<void(const ExprPtr&)> parse_stage = [&](const ExprPtr& e) {
      if (auto* bo = std::get_if<EBinOp>(&e->v)) {
        if (bo->op == ">>") {
          parse_stage(bo->left);
          parse_stage(bo->right);
          return;
        }
      }
      if (auto* nm = std::get_if<EName>(&e->v)) {
        if (nm->id == "diloco") {
          if (spec.stages.empty() ||
              (spec.stages.back().method != "adam" && spec.stages.back().method != "sgd")) {
            throw RefuseError(
                "diloco wraps a preceding first-order solver: write via adam(lr, steps) >> diloco(eta, mu, H)");
          }
          SolverStageSpec inner = spec.stages.back();
          spec.stages.pop_back();
          spec.stages.push_back(
              SolverStageSpec{"diloco", inner.lr, inner.steps, inner.method, 0.7, 0.9, 100});
          return;
        }
        static const std::set<std::string> bare_solvers = {
            "lbfgs", "newton", "lsq", "adam", "sgd", "eigen", "grid", "nelder", "gda", "eg",
            "root",
        };
        if (bare_solvers.count(nm->id)) {
          spec.stages.push_back(SolverStageSpec{nm->id == "lsq" ? "newton" : nm->id, 1e-2, 0});
          return;
        }
        throw RefuseError("solver '" + nm->id + "' is not supported in sel2metal");
      }
      if (auto* call = std::get_if<ECall>(&e->v)) {
        auto* fn = std::get_if<EName>(&call->fn->v);
        if (!fn) throw RefuseError("invalid solver specification");
        if (fn->id == "lbfgs" || fn->id == "newton" || fn->id == "lsq" || fn->id == "nelder" ||
            fn->id == "root") {
          int steps = call->args.empty() ? 0 : static_cast<int>(eval_int_const(call->args[0], env));
          spec.stages.push_back(SolverStageSpec{fn->id == "lsq" ? "newton" : fn->id, 1e-2, steps});
          return;
        }
        if (fn->id == "adam" || fn->id == "sgd" || fn->id == "gda" || fn->id == "eg") {
          double lr = call->args.size() >= 1 ? eval_float_const(call->args[0], env) : 1e-2;
          int steps = call->args.size() >= 2 ? static_cast<int>(eval_int_const(call->args[1], env))
                                             : 1000;
          spec.stages.push_back(SolverStageSpec{fn->id, lr, steps});
          return;
        }
        if (fn->id == "grid") {
          if (!call->args.empty()) {
            LVal gv = coerce_value(eval(call->args[0], env));
            BatchedTensor gbt = require_tensor(gv, "grid(...)");
            spec.grid_values = extract_host_tensor(gbt, "grid(...)");
          }
          spec.stages.push_back(SolverStageSpec{"grid", 0.0, 0});
          return;
        }
        if (fn->id == "rule") {
          if (call->args.size() != 1) throw RefuseError("rule(step) takes 1 function argument");
          LVal rv = eval(call->args[0], env);
          auto* rfn = std::get_if<std::shared_ptr<FnVal>>(&rv.v);
          if (!rfn) throw RefuseError("rule(step) requires a SEL step function");
          extras.rule_fn = *rfn;
          spec.stages.push_back(SolverStageSpec{"rule", 0.0, 0});
          return;
        }
        if (fn->id == "diloco") {
          if (call->args.size() > 3) {
            throw RefuseError("diloco takes at most 3 arguments: diloco(eta, mu, H)");
          }
          if (spec.stages.empty() ||
              (spec.stages.back().method != "adam" && spec.stages.back().method != "sgd")) {
            throw RefuseError(
                "diloco wraps a preceding first-order solver: write via adam(lr, steps) >> diloco(eta, mu, H)");
          }
          double eta = 0.7;
          double mu = 0.9;
          int H = 100;
          if (call->args.size() == 1) {
            H = static_cast<int>(eval_int_const(call->args[0], env));
          } else if (call->args.size() == 2) {
            eta = eval_float_const(call->args[0], env);
            mu = eval_float_const(call->args[1], env);
          } else if (call->args.size() == 3) {
            eta = eval_float_const(call->args[0], env);
            mu = eval_float_const(call->args[1], env);
            H = static_cast<int>(eval_int_const(call->args[2], env));
          }
          if (!std::isfinite(eta) || !std::isfinite(mu)) {
            throw RefuseError("diloco(eta, mu, H) requires finite eta and mu");
          }
          if (H < 1) {
            throw RefuseError("diloco inner step interval H must be >= 1");
          }
          SolverStageSpec inner = spec.stages.back();
          spec.stages.pop_back();
          spec.stages.push_back(
              SolverStageSpec{"diloco", inner.lr, inner.steps, inner.method, eta, mu, H});
          return;
        }
        throw RefuseError("solver '" + fn->id + "' is not supported in sel2metal");
      }
      throw RefuseError("unsupported solver expression '" + to_ascii(e) + "'");
    };
    parse_stage(st.solver);

    for (const auto& opt : st.options) {
      if (opt.key == "seeds") {
        LVal v = eval(opt.value, env);
        if (auto* rv = std::get_if<RangeVal>(&v.v)) {
          spec.has_seeds = true;
          spec.seed_lo = static_cast<int>(rv->lo);
          spec.seed_hi = static_cast<int>(rv->hi);
        } else {
          int s = static_cast<int>(eval_int_const(opt.value, env));
          spec.has_seeds = true;
          spec.seed_lo = s;
          spec.seed_hi = s;
        }
      } else if (opt.key == "batch") {
        spec.batch_size = static_cast<int>(eval_int_const(opt.value, env));
      } else if (opt.key == "measure") {
        spec.measure_rows = static_cast<int>(eval_int_const(opt.value, env));
      } else if (opt.key == "warmup") {
        spec.warmup_steps = static_cast<int>(eval_int_const(opt.value, env));
      } else if (opt.key == "wd") {
        spec.weight_decay = eval_float_const(opt.value, env);
        if (spec.weight_decay < 0.0 || !std::isfinite(spec.weight_decay)) {
          throw RefuseError("wd (weight decay) must be a finite non-negative scalar");
        }
      } else if (opt.key == "clip") {
        spec.grad_clip = eval_float_const(opt.value, env);
        if (spec.grad_clip < 0.0 || !std::isfinite(spec.grad_clip)) {
          throw RefuseError("clip (gradient L2 norm clip) must be a finite non-negative scalar");
        }
      } else if (opt.key == "decay") {
        if (auto* nm = std::get_if<EName>(&opt.value->v)) {
          if (nm->id == "cosine") {
            spec.cosine_decay = true;
            continue;
          }
        }
        throw RefuseError("unsupported decay schedule '" + to_ascii(opt.value) + "'");
      } else if (opt.key == "quad") {
        spec.quad_points = static_cast<int>(eval_int_const(opt.value, env));
        if (spec.quad_points < 1) {
          throw RefuseError("strategy option 'quad' must be >= 1");
        }
      } else if (opt.key == "samples") {
        spec.samples = static_cast<int>(eval_int_const(opt.value, env));
        if (spec.samples < 1) {
          throw RefuseError("strategy option 'samples' must be >= 1");
        }
      } else if (opt.key == "iterations") {
        spec.iterations = static_cast<int>(eval_int_const(opt.value, env));
      } else if (opt.key == "steps") {
        spec.rule_steps = static_cast<int>(eval_int_const(opt.value, env));
      } else if (opt.key == "workers") {
        spec.workers = static_cast<int>(eval_int_const(opt.value, env));
        if (spec.workers < 1) {
          throw RefuseError("strategy option 'workers' must be >= 1");
        }
      } else if (opt.key == "disc") {
        std::string var = opt.target.value_or("");
        auto* call = std::get_if<ECall>(&opt.value->v);
        auto* bfn = call ? std::get_if<EName>(&call->fn->v) : nullptr;
        if (!bfn) throw RefuseError("disc option expects basis call such as cheb(24)");
        if (bfn->id != "cheb") {
          throw RefuseError("discretization '" + bfn->id + "' is not supported; use cheb(n)");
        }
        std::vector<int64_t> ns;
        for (const auto& a : call->args) {
          int64_t n = eval_int_const(a, env);
          if (n < 1) throw RefuseError("cheb(...) degree must be >= 1");
          ns.push_back(n);
        }
        if (ns.empty()) throw RefuseError("cheb(...) requires >= 1 degree argument");
        extras.disc[var] = {bfn->id, std::move(ns)};
      } else if (opt.key == "start") {
        extras.start_exprs.push_back({opt.target.value_or(""), opt.value});
      } else {
        throw RefuseError("strategy option '" + opt.key + "' is not supported in sel2metal");
      }
    }
    bool has_first_order = false;
    bool has_rule = false;
    bool has_diloco = false;
    for (const auto& st_spec : spec.stages) {
      if (st_spec.method == "adam" || st_spec.method == "sgd" || st_spec.method == "diloco") {
        has_first_order = true;
      }
      if (st_spec.method == "diloco") has_diloco = true;
      if (st_spec.method == "rule") has_rule = true;
    }
    if (spec.rule_steps > 0 && !has_rule) {
      throw RefuseError("strategy option 'steps' requires 'via rule(...)'");
    }
    if (spec.workers > 0 && !has_diloco) {
      throw RefuseError("strategy option 'workers' requires '>> diloco(...)'");
    }
    if (!has_first_order &&
        (spec.warmup_steps > 0 || spec.cosine_decay || spec.weight_decay > 0.0 ||
         spec.grad_clip > 0.0)) {
      throw RefuseError("options warmup, decay, wd, and clip require a first-order solver (adam or sgd)");
    }
    return spec;
  }

  // Infers integration domain(s) [a_k, b_k] for a d-variable Chebyshev unknown by scanning `int[...]`
  // across the selection body, constraints, `where` definitions, and transitively called closures!
  std::vector<std::pair<double, double>> infer_cheb_domains(const EBinder& binder,
                                                            const std::vector<SDef>& where_defs,
                                                            const LEnvPtr& env,
                                                            size_t d) {
    struct WorkItem {
      ExprPtr tree;
      LEnvPtr scope;
    };
    std::vector<WorkItem> queue;
    LEnvPtr base_env = env;
    if (!where_defs.empty()) {
      base_env = env->child();
      bind_defs(base_env, where_defs);
    }
    queue.push_back({binder.body, base_env});
    for (const auto& c : binder.constraints) queue.push_back({c, base_env});
    for (const auto& wd : where_defs) queue.push_back({wd.body, base_env});

    std::set<std::string> visited_fns;
    for (size_t qi = 0; qi < queue.size() && qi < 128; ++qi) {
      ExprPtr cur_tree = queue[qi].tree;
      LEnvPtr cur_env = queue[qi].scope;

      std::optional<std::vector<std::pair<double, double>>> found;
      walk_expr(cur_tree, [&](const ExprPtr& sub) {
        if (found.has_value()) return;
        if (auto* bd = std::get_if<EBinder>(&sub->v)) {
          if (bd->kind == "int" && bd->binds.size() >= d) {
            std::vector<std::pair<double, double>> doms;
            bool ok = true;
            for (size_t k = 0; k < d; ++k) {
              auto* bi = std::get_if<BindIn>(&bd->binds[k]->v);
              if (!bi) {
                ok = false;
                break;
              }
              try {
                RangeVal rv = eval_range_expr(bi->domain, cur_env, "cheb domain");
                doms.push_back({rv.lo_f, rv.hi_f});
              } catch (...) {
                ok = false;
                break;
              }
            }
            if (ok) found = std::move(doms);
          }
        }
        // Transitively follow called closures / referenced thunks
        auto try_follow = [&](const std::string& fn_name, const std::vector<ExprPtr>& call_args) {
          if (visited_fns.count(fn_name)) return;
          if (!cur_env->has(fn_name)) return;
          visited_fns.insert(fn_name);
          try {
            LVal fv = lookup(cur_env, fn_name);
            if (auto* fp = std::get_if<std::shared_ptr<FnVal>>(&fv.v)) {
              if (auto* cf = std::get_if<ClosureFn>(&(*fp)->v)) {
                auto henv = cf->env->child();
                for (size_t i = 0; i < std::min(cf->params.size(), call_args.size()); ++i) {
                  try {
                    LVal av = eval(call_args[i], cur_env);
                    if (!is_poison(av) && !is_uninit(av)) henv->vars[cf->params[i]] = av;
                  } catch (...) {
                  }
                }
                queue.push_back({cf->body, henv});
              }
            }
          } catch (...) {
          }
        };
        if (auto* call = std::get_if<ECall>(&sub->v)) {
          if (auto* nm = std::get_if<EName>(&call->fn->v)) try_follow(nm->id, call->args);
        } else if (auto* app = std::get_if<EApp>(&sub->v)) {
          if (auto* nm = std::get_if<EName>(&app->fn->v)) try_follow(nm->id, {app->arg});
        } else if (auto* nm = std::get_if<EName>(&sub->v)) {
          try_follow(nm->id, {});
        }
      });

      if (found.has_value()) {
        for (const auto& ab : *found) {
          if (!std::isfinite(ab.first) || !std::isfinite(ab.second) || !(ab.first < ab.second)) {
            throw RefuseError("Chebyshev domain inferred from an integral is empty or not finite");
          }
        }
        return *found;
      }
    }

    return std::vector<std::pair<double, double>>(d, {-1.0, 1.0});
  }

  // Projects a SEL callable `fn` onto Chebyshev-Gauss nodes to produce initial Chebyshev coefficients!
  std::vector<double> compute_cheb_fn_start(const ChebFnVal& cf,
                                            const std::shared_ptr<FnVal>& init_fn) {
    if (cf.out_dim > 0) {
      throw RefuseError("function start for vector-valued Chebyshev unknown '" + cf.name +
                        "' is not supported; pass coefficient array instead");
    }
    const size_t d = cf.domains.size();
    std::vector<std::vector<double>> grids(d);
    for (size_t k = 0; k < d; ++k) {
      int64_t nk = cf.grid_ns[k];
      auto [ak, bk] = cf.domains[k];
      grids[k].resize(static_cast<size_t>(nk));
      for (int64_t j = 0; j < nk; ++j) {
        double x = std::cos(kPi * (static_cast<double>(j) + 0.5) / static_cast<double>(nk));
        grids[k][static_cast<size_t>(j)] = 0.5 * (ak + bk) + 0.5 * (bk - ak) * x;
      }
    }

    const int64_t total = shape_numel(cf.grid_ns);
    std::vector<double> sampled(static_cast<size_t>(total), 0.0);

    IRGraph sample_g;
    IRGraph* prev_g = g;
    uint64_t prev_epoch = current_graph_epoch;
    AxisRegistry prev_axes = axes;
    auto prev_dc = data_input_cache;
    auto prev_sc = slot_param_cache;

    // Evaluate point-by-point (matching sel's _fun_start F71 rule so scalar juxtaposition isn't misread)
    for (int64_t lin = 0; lin < total; ++lin) {
      sample_g = IRGraph{};
      reset_graph_context(&sample_g);
      int64_t rem = lin;
      std::vector<double> pt_coords(d, 0.0);
      for (int k = static_cast<int>(d) - 1; k >= 0; --k) {
        int64_t nk = cf.grid_ns[static_cast<size_t>(k)];
        int64_t idx = rem % nk;
        rem /= nk;
        pt_coords[static_cast<size_t>(k)] = grids[static_cast<size_t>(k)][static_cast<size_t>(idx)];
      }
      std::vector<LVal> fargs;
      for (double cval : pt_coords) fargs.push_back(make_scalar(cval));
      LVal out_v = coerce_value(call_fn(init_fn, fargs));
      BatchedTensor obt = require_tensor(out_v, "start function for '" + cf.name + "'");
      sampled[static_cast<size_t>(lin)] = extract_host_tensor(obt, "start function").at(0);
    }

    g = prev_g;
    g_current_env_graph = prev_g;
    current_graph_epoch = prev_epoch;
    axes = prev_axes;
    data_input_cache = prev_dc;
    slot_param_cache = prev_sc;

    for (size_t ax = 0; ax < d; ++ax) {
      cheb_dct_axis0(sampled, cf.grid_ns, static_cast<int>(ax));
    }
    return sampled;
  }

  // Evaluates a general `st` constraint expression into flattened 1D equality or inequality residuals!
  std::pair<std::string, std::optional<ValueId>> lower_constraint_residual(
      const ExprPtr& c, const LEnvPtr& body_env, const ChebFnVal* primary_cheb) {
    auto* bo = std::get_if<EBinOp>(&c->v);
    if (!bo || (bo->op != "=" && bo->op != "<=" && bo->op != "<" && bo->op != ">=" &&
                bo->op != ">")) {
      throw RefuseError("constraint '" + to_ascii(c) + "' must be a comparison (=, <=, >=)");
    }
    std::string kind = (bo->op == "=") ? "eq" : "ineq";
    bool negate_ineq = (bo->op == ">=" || bo->op == ">");
    ExprPtr diff_expr = make_expr(EBinOp{"-", bo->left, bo->right});

    auto is_known_name = [&](const std::string& nm) {
      return body_env->has(nm) || published_tensors.count(nm) || published_vars.count(nm);
    };

    std::vector<std::string> free_idx;
    for (const auto& nm : expr_index_names(c)) {
      if (!is_known_name(nm)) free_idx.push_back(nm);
    }
    std::vector<std::string> loose_names;
    if (free_idx.empty()) {
      for (const auto& nm : expr_free_names(c)) {
        if (!is_known_name(nm)) loose_names.push_back(nm);
      }
    }

    auto flatten_residual = [&](BatchedTensor bt) -> std::optional<ValueId> {
      ValueId v = bt.val;
      if (kind == "ineq" && negate_ineq) v = ir_unary(*g, OpKind::Neg, v);
      int64_t n = shape_numel(g->node(v).shape);
      return ir_reshape(*g, v, {n});
    };

    auto eval_collocation = [&](const std::vector<std::string>& free_vars) -> std::optional<ValueId> {
      if (!primary_cheb) {
        throw RefuseError("constraint '" + to_ascii(c) + "' has free variable(s) (" + free_vars[0] +
                          ") that index nothing, and the selection has no Chebyshev function unknown");
      }
      if (free_vars.size() > primary_cheb->domains.size()) {
        throw RefuseError("constraint '" + to_ascii(c) + "' has more free variables than '" +
                          primary_cheb->name + "'");
      }
      // A name takes the axis of the argument it is written in: y in
      // u(0, y) = 0 runs over the second axis, not the first. Names never
      // written as an argument take the remaining axes in sorted order.
      const size_t n_axes = primary_cheb->domains.size();
      const size_t kUnset = static_cast<size_t>(-1);
      std::vector<size_t> axis_of(free_vars.size(), kUnset);
      std::vector<bool> axis_taken(n_axes, false);
      walk_expr(diff_expr, [&](const ExprPtr& e) {
        auto* call = std::get_if<ECall>(&e->v);
        if (!call || call->args.size() != n_axes) return;
        bool mentions_u = false;
        walk_expr(call->fn, [&](const ExprPtr& sub) {
          if (auto* fnm = std::get_if<EName>(&sub->v); fnm && fnm->id == primary_cheb->name) {
            mentions_u = true;
          }
        });
        if (!mentions_u) return;
        for (size_t k = 0; k < n_axes; ++k) {
          auto* nm = std::get_if<EName>(&call->args[k]->v);
          if (!nm || axis_taken[k]) continue;
          for (size_t j = 0; j < free_vars.size(); ++j) {
            if (free_vars[j] == nm->id && axis_of[j] == kUnset) {
              axis_of[j] = k;
              axis_taken[k] = true;
            }
          }
        }
      });
      for (size_t j = 0, next = 0; j < free_vars.size(); ++j) {
        if (axis_of[j] != kUnset) continue;
        while (axis_taken[next]) ++next;
        axis_of[j] = next;
        axis_taken[next] = true;
      }

      if (discovery) {
        auto cenv = body_env->child();
        for (size_t k = 0; k < free_vars.size(); ++k) {
          auto [a, b] = primary_cheb->domains[axis_of[k]];
          cenv->vars[free_vars[k]] = make_scalar(0.5 * (a + b));
        }
        LVal dv = coerce_value(eval(diff_expr, cenv));
        if (is_poison(dv) || is_uninit(dv)) return std::nullopt;
        return flatten_residual(require_tensor(dv, "collocation constraint"));
      }

      auto cenv = body_env->child();
      std::vector<int> col_axes;
      for (size_t k = 0; k < free_vars.size(); ++k) {
        const size_t ax_k = axis_of[k];
        int n_pts = static_cast<int>(
            ax_k < primary_cheb->grid_ns.size() ? primary_cheb->grid_ns[ax_k] : 12);
        auto [a, b] = primary_cheb->domains[ax_k];
        std::vector<double> gx, gw;
        gauss_legendre(n_pts, gx, gw);
        std::vector<double> pts(static_cast<size_t>(n_pts));
        for (int i = 0; i < n_pts; ++i) {
          pts[static_cast<size_t>(i)] = 0.5 * (b - a) * gx[static_cast<size_t>(i)] + 0.5 * (a + b);
        }
        int ax = axes.create("col_" + free_vars[k], n_pts);
        col_axes.push_back(ax);
        BatchedTensor pbt;
        pbt.val = g->add_const({n_pts}, std::move(pts));
        pbt.batch_axes = {ax};
        cenv->vars[free_vars[k]] = pbt;
      }

      LVal dv = coerce_value(eval(diff_expr, cenv));
      if (is_poison(dv) || is_uninit(dv)) return std::nullopt;
      BatchedTensor dbt = require_tensor(dv, "collocation constraint");
      dbt = align_batch_axes(*g, dbt, col_axes, axes);
      return flatten_residual(dbt);
    };

    if (!free_idx.empty()) {
      GridEvalResult gr =
          eval_over_index_grid(free_idx, {}, diff_expr, body_env, /*allow_missing_range=*/true);
      if (!gr.missing_index_name.empty()) {
        return {kind, eval_collocation(free_idx)};
      }
      if (gr.poisoned) return {kind, std::nullopt};
      BatchedTensor dbt = require_tensor(gr.body_val, "indexed constraint");
      dbt = align_batch_axes(*g, dbt, gr.created_axes, axes);
      return {kind, flatten_residual(dbt)};
    }

    if (!loose_names.empty()) {
      return {kind, eval_collocation(loose_names)};
    }

    // Scalar or tensor equation/inequality with no free variables
    LVal lv = coerce_value(eval(bo->left, body_env));
    LVal rv = coerce_value(eval(bo->right, body_env));
    if (discovery) {
      if ((is_uninit(lv) && !is_uninit(rv) && !is_poison(rv) &&
           require_tensor(rv, "constraint").item_shape(*g).empty()) ||
          (is_uninit(rv) && !is_uninit(lv) && !is_poison(lv) &&
           require_tensor(lv, "constraint").item_shape(*g).empty())) {
        return {kind, std::nullopt};
      }
    }
    LVal dv = eval_arith("-", lv, rv);
    if (is_poison(dv) || is_uninit(dv)) return {kind, std::nullopt};
    return {kind, flatten_residual(require_tensor(dv, "constraint"))};
  }

  // Compiles per-parameter step IRGraphs for `via rule(step)`
  void compile_rule_step_graphs(CompiledTarget& target, const std::shared_ptr<FnVal>& rule_fn) {
    auto* cf = std::get_if<ClosureFn>(&rule_fn->v);
    if (!cf || cf->params.size() < 2) {
      throw RefuseError("'" + target.name +
                        "': rule(step) requires a SEL function taking (x, g, state...)");
    }
    int nstate = static_cast<int>(cf->params.size()) - 2;
    target.rule_num_states = nstate;
    target.rule_step_graphs.clear();

    IRGraph* saved_g = g;
    uint64_t saved_epoch = current_graph_epoch;
    AxisRegistry saved_axes = axes;
    auto saved_dc = data_input_cache;
    auto saved_sc = slot_param_cache;

    for (const auto& ps : target.val_grad_graph.params) {
      IRGraph sg;
      reset_graph_context(&sg);

      auto add_in = [&](const std::string& nm) -> BatchedTensor {
        IRNode n;
        n.op = OpKind::Input;
        n.name = nm;
        n.shape = ps.shape;
        ValueId id = sg.add_node(std::move(n));
        InputSpec is;
        is.name = nm;
        is.value_id = id;
        is.shape = ps.shape;
        is.default_values.assign(static_cast<size_t>(shape_numel(ps.shape)), 0.0);
        sg.inputs.push_back(std::move(is));
        BatchedTensor bt;
        bt.val = id;
        return bt;
      };

      std::vector<LVal> step_args;
      step_args.push_back(add_in("__rule_x"));
      step_args.push_back(add_in("__rule_g"));
      for (int k = 0; k < nstate; ++k) {
        step_args.push_back(add_in("__rule_s" + std::to_string(k)));
      }

      LVal out_v = call_fn(rule_fn, step_args);
      std::vector<LVal> outs;
      if (auto* tup = std::get_if<TupleVal>(&out_v.v)) outs = tup->items;
      else outs = {out_v};

      if (static_cast<int>(outs.size()) != 1 + nstate) {
        throw RefuseError("'" + target.name + "': rule function must return " +
                          std::to_string(1 + nstate) + " value(s) (x', state'...)");
      }
      for (int k = 0; k < 1 + nstate; ++k) {
        BatchedTensor obt = require_tensor(outs[static_cast<size_t>(k)], "rule output");
        if (sg.node(obt.val).shape != ps.shape) {
          throw RefuseError("'" + target.name +
                            "': rule function output shape does not match parameter '" + ps.name +
                            "' shape " + format_shape(ps.shape));
        }
        sg.outputs.push_back(obt.val);
      }
      IRGraph open;
      judge_subscripts(sg, open);
      if (!open.nodes.empty()) {
        throw RefuseError("'" + target.name + "': " + any_subscript(open) +
                          " inside its rule has a subscript that depends on the state, which "
                          "cannot be checked against its axis");
      }
      prune_dead_nodes(sg, {});
      target.rule_step_graphs.push_back(std::move(sg));
    }

    g = saved_g;
    g_current_env_graph = saved_g;
    current_graph_epoch = saved_epoch;
    axes = saved_axes;
    data_input_cache = saved_dc;
    slot_param_cache = saved_sc;
  }

  // Information captured about a selection's decision variables so `execute_sel_program`
  // can publish solved tensors, `ChebFnVal`s, and trained `ModuleInstFn` weights!
  struct SelectionMeta {
    std::vector<std::shared_ptr<SlotDef>> decision_slots;
    std::unordered_map<std::string, ChebFnVal> cheb_fns; // var_name -> ChebFnVal
    std::vector<std::string> outer_var_names; // top-level named vars/funs (excluding inner saddle)
    bool all_preloaded_from_data = false;
  };

  bool check_is_saddle(const EBinder& outer, const LEnvPtr& env) {
    auto* inner = std::get_if<EBinder>(&outer.body->v);
    if (!inner) return false;
    std::string opp;
    if (outer.kind == "argmin" || outer.kind == "min") opp = "max";
    else if (outer.kind == "argmax" || outer.kind == "max") opp = "min";
    else return false;
    if (inner->kind != opp) return false;
    for (const auto& b : inner->binds) {
      if (std::holds_alternative<BindType>(b->v) || std::holds_alternative<BindRel>(b->v)) {
        return true;
      }
      if (auto* bv = std::get_if<BindVar>(&b->v)) {
        if (env->has(bv->name)) {
          LVal v = lookup(env, bv->name);
          if (auto* fn = std::get_if<std::shared_ptr<FnVal>>(&v.v)) {
            if (!collect_fn_slots(*fn).empty()) return true;
          }
        }
      }
    }
    return false;
  }

  // Lowers a target a second time, into the graph that checks the selections
  // inside it. `lower_again` must evaluate what the target evaluates. Nothing
  // is done for a target with no selection inside, which is nearly all of them.
  void build_inner_checks(CompiledTarget& target, uint64_t first_draw,
                          const std::vector<std::shared_ptr<SlotDef>>& slots,
                          const std::function<void()>& lower_again) {
    if (!inner_selection_seen) return;
    const uint64_t draws_after = mc_draws;
    mc_draws = first_draw;  // the same noise as the target's own
    reset_graph_context(&target.inner_check_graph);
    for (const auto& s : slots) materialize_slot(s);
    inner_sink = &target;
    try {
      lower_again();
    } catch (...) {
      inner_sink = nullptr;
      throw;
    }
    inner_sink = nullptr;
    mc_draws = draws_after;
    clear_subscripts(target.inner_check_graph);  // judged in the target's own graph
    fold_constants(target.inner_check_graph);
    prune_dead_nodes(target.inner_check_graph, {});
    split_rng_states(target.inner_check_graph, {});
  }

  CompiledTarget compile_selection(
      const std::string& name, const SelectionVal& sv, SelectionMeta* out_meta = nullptr,
      const std::optional<std::vector<double>>& warm_start_vec = std::nullopt) {
    CompiledTarget target;
    target.name = name;
    target.kind = TaskKind::Selection;
    target.sel_kind = sv.binder.kind;
    target.maximize = (sv.binder.kind == "argmax" || sv.binder.kind == "max");

    IRGraph strat_g;
    reset_graph_context(&strat_g);
    ParsedStrategyExtras extras;
    target.strategy = parse_strategy_spec(name, sv.env, extras);
    target.strategy.program_seed = opts.seed;
    quad_override = target.strategy.quad_points;
    batch_override = target.strategy.batch_size;
    samples_override = target.strategy.samples;

    bool is_eigen_solver =
        !target.strategy.stages.empty() && target.strategy.stages[0].method == "eigen";
    bool is_saddle = check_is_saddle(sv.binder, sv.env);
    if (is_saddle) target.kind = TaskKind::Saddle;
    if (is_eigen_solver) target.kind = TaskKind::Eigen;

    // Collect decision variable slots from outer binder (and inner binder if Saddle!)
    std::vector<std::shared_ptr<SlotDef>> decision_slots;
    std::unordered_map<std::string, std::shared_ptr<SlotDef>> named_var_slots;
    std::unordered_map<std::string, ChebFnVal> cheb_fns;
    std::vector<std::string> outer_var_names;
    std::vector<ExprPtr> all_constraints = sv.binder.constraints;
    auto sel_env = sv.env->child();

    auto declare_binds = [&](const std::vector<BindPtr>& binds, bool is_outer) {
      std::set<std::string> declared;
      for (const auto& b : binds) {
        // @[w: R, w >= 1]: a relation on an unknown already declared here bounds
        // it; anything else that names it again would be a second unknown
        bool again = false;
        std::visit(
            [&](const auto& bn) {
              if constexpr (requires { bn.name; }) {
                again = !declared.insert(bn.name).second;
                using BT = std::decay_t<decltype(bn)>;
                if (again && !(std::is_same_v<BT, BindRel> && named_var_slots.count(bn.name) &&
                               !cheb_fns.count(bn.name))) {
                  throw RefuseError("'" + bn.name + "' is named twice in the binder of '" + name +
                                    "': only a bound on it, such as " + bn.name +
                                    " >= 1, can follow its declaration, and only if it is a number or a tensor");
                }
                if constexpr (std::is_same_v<BT, BindRel>) {
                  if (again && bn.type) {
                    throw RefuseError("'" + bn.name + "' is given a type twice in the binder of '" +
                                      name + "'");
                  }
                }
              }
            },
            b->v);
        std::visit(
            [&](const auto& bn) {
              using BT = std::decay_t<decltype(bn)>;
              if constexpr (std::is_same_v<BT, BindVar>) {
                if (sv.env->has(bn.name)) {
                  LVal existing = lookup(sv.env, bn.name);
                  if (auto* fn = std::get_if<std::shared_ptr<FnVal>>(&existing.v)) {
                    auto fslots = collect_fn_slots(*fn);
                    if (!fslots.empty()) {
                      for (const auto& s : fslots) {
                        if (std::find(decision_slots.begin(), decision_slots.end(), s) ==
                            decision_slots.end()) {
                          decision_slots.push_back(s);
                        }
                      }
                      return;
                    }
                  }
                }
                auto slot = std::make_shared<SlotDef>();
                slot->name = bn.name;
                slot->init_kind = "zero";
                slot->init_seed = param_seed_counter++;
                decision_slots.push_back(slot);
                named_var_slots[bn.name] = slot;
                if (is_outer) outer_var_names.push_back(bn.name);
                sel_env->vars[bn.name] = SlotRefVal{slot};
              } else if constexpr (std::is_same_v<BT, BindType>) {
                if (auto* tf = std::get_if<TFun>(&bn.type->v)) {
                  size_t d = 1;
                  if (auto* tt = std::get_if<TTuple>(&tf->arg->v)) d = tt->items.size();
                  int out_dim = 0;
                  if (auto* ts = std::get_if<TShape>(&tf->res->v)) {
                    if (ts->shape.size() != 1) {
                      throw RefuseError("'" + bn.name + "': function unknown output must be R or R[k]");
                    }
                    out_dim = static_cast<int>(eval_int_const(ts->shape[0], sv.env));
                  } else if (auto* tb = std::get_if<TBase>(&tf->res->v)) {
                    if (tb->name != "R") {
                      throw RefuseError("'" + bn.name + "': function unknown output must be R or R[k]");
                    }
                    if (tb->shape.has_value()) {
                      if (tb->shape->size() != 1) {
                        throw RefuseError("'" + bn.name + "': function unknown output must be R or R[k]");
                      }
                      out_dim = static_cast<int>(eval_int_const((*tb->shape)[0], sv.env));
                    }
                  } else {
                    throw RefuseError("'" + bn.name + "': function unknown output must be R or R[k]");
                  }

                  std::vector<int64_t> raw_ns;
                  auto dit = extras.disc.find(bn.name);
                  if (dit != extras.disc.end()) {
                    raw_ns = dit->second.second;
                  } else if (d <= 2) {
                    raw_ns = {24};
                  } else {
                    throw RefuseError("'" + bn.name + "' is a function of " + std::to_string(d) +
                                      " variables; specify disc " + bn.name + ": cheb(...)");
                  }

                  Shape grid_ns(d);
                  for (size_t k = 0; k < d; ++k) {
                    grid_ns[k] = (k < raw_ns.size()) ? raw_ns[k] : raw_ns[0];
                  }
                  Shape coeff_shape;
                  if (out_dim > 0) coeff_shape.push_back(out_dim);
                  coeff_shape.insert(coeff_shape.end(), grid_ns.begin(), grid_ns.end());

                  // Domains written in the unknown's own type (u: 0..1 -> R) are
                  // the domain; with none written it is read off the integrals.
                  std::vector<std::pair<double, double>> doms;
                  {
                    std::vector<TypePtr> arg_items;
                    if (auto* tt = std::get_if<TTuple>(&tf->arg->v)) arg_items = tt->items;
                    else arg_items.push_back(tf->arg);
                    size_t given = 0;
                    for (const auto& it : arg_items) {
                      if (std::holds_alternative<TDomain>(it->v)) ++given;
                    }
                    if (given != 0 && given != arg_items.size()) {
                      throw RefuseError("'" + bn.name +
                                        "': give every variable a range or none, e.g. (0..1, 0..1) -> R");
                    }
                    for (const auto& it : arg_items) {
                      auto* td = std::get_if<TDomain>(&it->v);
                      if (!td) break;
                      const auto& rng = std::get<EBinOp>(td->range->v);
                      double lo = eval_float_const(rng.left, sv.env);
                      double hi = eval_float_const(rng.right, sv.env);
                      if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo < hi)) {
                        throw RefuseError("'" + bn.name + "': the domain " + to_ascii(td->range) +
                                          " is empty");
                      }
                      doms.emplace_back(lo, hi);
                    }
                  }
                  if (doms.empty()) doms = infer_cheb_domains(sv.binder, sv.where_defs, sv.env, d);

                  auto slot = std::make_shared<SlotDef>();
                  slot->name = bn.name;
                  slot->shape = coeff_shape;
                  slot->init_kind = target.strategy.has_seeds ? "normal" : "zero";
                  slot->init_seed = param_seed_counter++;
                  slot->cheb_meta = ChebFuncMeta{true, doms, out_dim};

                  ChebFnVal cf;
                  cf.name = bn.name;
                  cf.slot = slot;
                  cf.domains = doms;
                  cf.grid_ns = grid_ns;
                  cf.out_dim = out_dim;

                  decision_slots.push_back(slot);
                  named_var_slots[bn.name] = slot;
                  cheb_fns[bn.name] = cf;
                  if (is_outer) outer_var_names.push_back(bn.name);
                  sel_env->vars[bn.name] = std::make_shared<FnVal>(cf);
                } else {
                  Shape s = eval_shape_type(bn.type, sv.env);
                  auto slot = std::make_shared<SlotDef>();
                  slot->name = bn.name;
                  slot->shape = s;
                  slot->init_kind = target.strategy.has_seeds ? "normal" : "zero";
                  slot->init_seed = param_seed_counter++;
                  decision_slots.push_back(slot);
                  named_var_slots[bn.name] = slot;
                  if (is_outer) outer_var_names.push_back(bn.name);
                  sel_env->vars[bn.name] = SlotRefVal{slot};
                }
              } else if constexpr (std::is_same_v<BT, BindRel>) {
                // `y >= x` beside an unknown x is not a bound by whatever else
                // the program calls x
                for (const auto& used : expr_free_names(bn.expr)) {
                  if (named_var_slots.count(used)) {
                    throw RefuseError("'" + name + "': the bound " + bn.name + " " + bn.op + " " +
                                      to_ascii(bn.expr) + " is not a constant: '" + used +
                                      "' is an unknown here");
                  }
                }
                double cval = eval_float_const(bn.expr, sv.env);
                if (std::isnan(cval)) {
                  throw RefuseError("'" + name + "': the bound " + bn.name + " " + bn.op + " " +
                                    to_ascii(bn.expr) + " is not a number");
                }
                double lo = -std::numeric_limits<double>::infinity();
                double hi = std::numeric_limits<double>::infinity();
                if (bn.op == ">=" || bn.op == ">") {
                  lo = cval;
                  if (cval >= 0.0) target.strategy.grid_positive = true;
                } else if (bn.op == "<=" || bn.op == "<") {
                  hi = cval;
                } else {
                  throw RefuseError("unsupported binder relation '" + bn.op + "'");
                }
                if (again) {
                  SlotDef& slot = *named_var_slots.at(bn.name);
                  slot.lo = std::max(slot.lo, lo);
                  slot.hi = std::min(slot.hi, hi);
                  return;
                }
                auto slot = std::make_shared<SlotDef>();
                slot->name = bn.name;
                if (bn.type) slot->shape = eval_shape_type(bn.type, sv.env);
                slot->fallback = Shape{};
                slot->lo = lo;
                slot->hi = hi;
                slot->init_kind = "zero";
                slot->init_seed = param_seed_counter++;
                decision_slots.push_back(slot);
                named_var_slots[bn.name] = slot;
                if (is_outer) outer_var_names.push_back(bn.name);
                sel_env->vars[bn.name] = SlotRefVal{slot};
              } else {
                throw RefuseError("unsupported binder in selection '" + name + "'");
              }
            },
            b->v);
      }
    };

    IRGraph type_g;
    reset_graph_context(&type_g);
    declare_binds(sv.binder.binds, /*is_outer=*/true);

    ExprPtr objective_expr = sv.binder.body;
    if (is_saddle) {
      target.num_outer_params = decision_slots.size();
      if (decision_slots.empty()) {
        throw RefuseError("'" + name + "': both players of a min-max game need variables to choose");
      }
      const auto& inner_b = std::get<EBinder>(sv.binder.body->v);
      for (const auto& nm : binder_bound_names(inner_b)) {
        if (named_var_slots.count(nm)) {
          throw RefuseError("'" + name + "': both players of the min-max game call their variable '" +
                            nm + "'; rename one");
        }
      }
      // An `st` written inside the inner selection belongs to the inner player.
      const std::set<std::string> outer_names(outer_var_names.begin(), outer_var_names.end());
      for (const auto& c : inner_b.constraints) {
        for (const auto& used : expr_free_names(c)) {
          if (outer_names.count(used)) {
            throw RefuseError("'" + name + "': the inner player's constraint '" + to_ascii(c) +
                              "' depends on '" + used + "', the other player's variable; a min-max "
                              "game takes only bounds that are constants");
          }
        }
        all_constraints.push_back(c);
      }
      declare_binds(inner_b.binds, /*is_outer=*/false);
      objective_expr = inner_b.body;
    }

    // Check `disc` targets exist
    for (const auto& [dname, _] : extras.disc) {
      if (!cheb_fns.count(dname)) {
        throw RefuseError("'" + name + "' has no function unknown '" + dname + "' to discretize");
      }
    }

    // Collect inline `?w` parameters inside objective_expr and where_defs (not entering nested selections!)
    std::set<std::string> seen_params;
    for (const auto& s : decision_slots) seen_params.insert(s->name);
    std::function<void(const ExprPtr&)> scan_eparam = [&](const ExprPtr& sub) {
      if (!sub) return;
      if (auto* bd = std::get_if<EBinder>(&sub->v)) {
        if (is_selection_kind(bd->kind) && bd->kind != "soft") return;
      }
      if (auto* ep = std::get_if<EParam>(&sub->v)) {
        if (!seen_params.count(ep->name)) {
          if (is_saddle) {
            throw RefuseError("'" + name + "': ?" + ep->name + " in a min-max game belongs to "
                              "neither player; name it in the binder of the one who chooses it");
          }
          seen_params.insert(ep->name);
          auto slot = std::make_shared<SlotDef>();
          slot->name = ep->name;
          slot->init_kind = "zero";
          slot->init_seed = param_seed_counter++;
          decision_slots.push_back(slot);
          named_var_slots[ep->name] = slot;
          outer_var_names.push_back(ep->name);
          sel_env->vars[ep->name] = SlotRefVal{slot};
        }
        return;
      }
      std::visit(
          [&](const auto& n) {
            using T = std::decay_t<decltype(n)>;
            if constexpr (std::is_same_v<T, ETup> || std::is_same_v<T, EVec>) {
              for (const auto& it : n.items) scan_eparam(it);
            } else if constexpr (std::is_same_v<T, ENorm> || std::is_same_v<T, ENeg> ||
                                 std::is_same_v<T, ENot> || std::is_same_v<T, EDeriv>) {
              scan_eparam(n.expr);
            } else if constexpr (std::is_same_v<T, EBinOp>) {
              scan_eparam(n.left);
              scan_eparam(n.right);
            } else if constexpr (std::is_same_v<T, EApp>) {
              scan_eparam(n.fn);
              scan_eparam(n.arg);
            } else if constexpr (std::is_same_v<T, ECall> || std::is_same_v<T, EIndex>) {
              if constexpr (std::is_same_v<T, ECall>) scan_eparam(n.fn);
              else scan_eparam(n.base);
              for (const auto& a : n.args) scan_eparam(a);
            } else if constexpr (std::is_same_v<T, ELambda>) {
              scan_eparam(n.body);
            } else if constexpr (std::is_same_v<T, EBinder>) {
              for (const auto& b : n.binds) {
                if (auto* bd = std::get_if<BindDraw>(&b->v)) scan_eparam(bd->dist);
                else if (auto* bi = std::get_if<BindIn>(&b->v)) scan_eparam(bi->domain);
              }
              if (n.temp) scan_eparam(n.temp);
              scan_eparam(n.body);
            }
          },
          sub->v);
    };
    scan_eparam(objective_expr);
    for (const auto& wd : sv.where_defs) scan_eparam(wd.body);
    for (const auto& ce : all_constraints) scan_eparam(ce);

    // Separate simple whole-variable box bounds (`w >= c`, `w <= c`, `c <= w`) from general residuals!
    std::vector<ExprPtr> general_constraints;
    std::set<std::string> where_bound;  // read by the `where`, not by an outer definition
    for (const auto& wd : sv.where_defs) where_bound.insert(wd.name);
    for (const auto& c : all_constraints) {
      auto* bo = std::get_if<EBinOp>(&c->v);
      if (bo && (bo->op == ">=" || bo->op == ">" || bo->op == "<=" || bo->op == "<")) {
        auto mentions_decision = [&](const ExprPtr& e) {
          bool m = false;
          walk_expr(e, [&](const ExprPtr& sub) {
            if (auto* nm = std::get_if<EName>(&sub->v)) {
              if (named_var_slots.count(nm->id) || where_bound.count(nm->id)) m = true;
            } else if (auto* ep = std::get_if<EParam>(&sub->v)) {
              if (named_var_slots.count(ep->name)) m = true;
            }
          });
          return m;
        };

        std::string vname;
        ExprPtr rhs;
        std::string op = bo->op;
        if (auto* ln = std::get_if<EName>(&bo->left->v)) {
          if (named_var_slots.count(ln->id) && !cheb_fns.count(ln->id) &&
              !mentions_decision(bo->right)) {
            vname = ln->id;
            rhs = bo->right;
          }
        }
        if (vname.empty()) {
          if (auto* rn = std::get_if<EName>(&bo->right->v)) {
            if (named_var_slots.count(rn->id) && !cheb_fns.count(rn->id) &&
                !mentions_decision(bo->left)) {
              vname = rn->id;
              rhs = bo->left;
              op = (op == ">=" || op == ">") ? "<=" : ">=";
            }
          }
        }
        if (!vname.empty()) {
          double bval = 0.0;
          bool constant = true;
          try {
            IRGraph cg;
            reset_graph_context(&cg);
            bval = eval_float_const(rhs, sv.env);
          } catch (...) {
            constant = false;
          }
          if (constant && std::isnan(bval)) {
            throw RefuseError("'" + name + "': the bound '" + to_ascii(c) + "' is not a number");
          }
          if (constant) {
            auto& slot = named_var_slots[vname];
            if (op == ">=" || op == ">") slot->lo = std::max(slot->lo, bval);
            else slot->hi = std::min(slot->hi, bval);
            continue;
          }
        }
      }
      if (is_saddle) {
        throw RefuseError("'" + name + "': the constraint '" + to_ascii(c) +
                          "' on a min-max game is not supported; only constant bounds on one "
                          "player's variable are");
      }
      general_constraints.push_back(c);
    }

    // Auto-detect classic single-vector unit-sphere quadratic eigenproblem when no `via` was specified
    if (!is_eigen_solver && !is_saddle && general_constraints.size() == 1 &&
        (target.strategy.stages.empty() || target.strategy.stages[0].method == "auto")) {
      if (auto* bo = std::get_if<EBinOp>(&general_constraints[0]->v)) {
        if (bo->op == "=") {
          if (auto* rn = std::get_if<ENum>(&bo->right->v)) {
            if (rn->text == "1" || rn->text == "1.0") {
              if (auto* lbo = std::get_if<EBinOp>(&bo->left->v)) {
                if (((lbo->op == "^" || lbo->op == "**") &&
                     std::holds_alternative<ENorm>(lbo->left->v)) ||
                    lbo->op == ".") {
                  target.kind = TaskKind::Eigen;
                  target.strategy.stages = {SolverStageSpec{"eigen", 0.0, 0}};
                }
              }
            }
          }
        }
      }
    }

    // Apply explicit `start` options on named variables & Chebyshev functions!
    std::vector<std::pair<std::string, ExprPtr>> deferred_module_starts;
    for (const auto& [st_key, st_expr] : extras.start_exprs) {
      std::string key = st_key;
      if (key.empty()) {
        if (named_var_slots.size() != 1) {
          throw RefuseError("'" + name + "': name the variable for 'start', e.g. start x: x0");
        }
        key = named_var_slots.begin()->first;
      }
      if (!named_var_slots.count(key)) {
        if (key.find('.') != std::string::npos) {
          deferred_module_starts.push_back({key, st_expr});
          continue;
        }
        throw RefuseError("'" + name + "' has no decision variable '" + key + "' for start");
      }
      auto slot = named_var_slots[key];
      IRGraph sg;
      reset_graph_context(&sg);
      LVal sv_init = eval(st_expr, sv.env);
      if (cheb_fns.count(key) && std::holds_alternative<std::shared_ptr<FnVal>>(sv_init.v)) {
        slot->explicit_start =
            compute_cheb_fn_start(cheb_fns.at(key), std::get<std::shared_ptr<FnVal>>(sv_init.v));
      } else {
        BatchedTensor ibt = require_tensor(sv_init, "start " + key);
        Shape is = sg.node(ibt.val).shape;
        auto ivals = extract_host_tensor(ibt, "start " + key);
        if (slot->shape.has_value() && *slot->shape != is) {
          throw RefuseError("start for '" + key + "' has shape " + format_shape(is) +
                            ", expected " + format_shape(*slot->shape));
        }
        slot->shape = is;
        slot->explicit_start = std::move(ivals);
      }
    }

    std::vector<SDef> outer_where_defs = sv.where_defs;
    if (!outer_where_defs.empty()) {
      if (auto* eb = std::get_if<EBinder>(&objective_expr->v)) {
        if ((!is_selection_kind(eb->kind) || eb->kind == "soft") &&
            defs_mention_any(outer_where_defs, binder_bound_names(*eb))) {
          objective_expr = make_where_wrapped_body(objective_expr, outer_where_defs);
          bool constraints_need_where = false;
          std::set<std::string> where_names;
          for (const auto& wd : outer_where_defs) where_names.insert(wd.name);
          for (const auto& ce : general_constraints) {
            for (const auto& cfn : expr_free_names(ce)) {
              if (where_names.count(cfn)) constraints_need_where = true;
            }
          }
          if (!constraints_need_where) {
            outer_where_defs.clear();
          }
        }
      }
    }

    auto make_body_env = [&]() -> LEnvPtr {
      if (outer_where_defs.empty()) return sel_env;
      auto benv = sel_env->child();
      bind_defs(benv, outer_where_defs);
      return benv;
    };

    const ChebFnVal* primary_cheb = cheb_fns.empty() ? nullptr : &cheb_fns.begin()->second;

    bool bare_module_discovery = sv.binder.bare || decision_slots.empty();
    active_decision_set.clear();
    for (const auto& s : decision_slots) active_decision_set.insert(s.get());

    // Shape discovery loop (up to 6 passes)
    for (int pass = 0; pass < 6; ++pass) {
      IRGraph disc_g;
      reset_graph_context(&disc_g);
      discovery = true;
      inferred = false;
      touched_slots.clear();
      uninit_slots.clear();

      auto benv = make_body_env();
      for (const auto& c : general_constraints) {
        (void)lower_constraint_residual(c, benv, primary_cheb);
      }
      LVal dv = coerce_value(eval(objective_expr, benv));
      discovery = false;

      if (bare_module_discovery && pass == 0) {
        for (const auto& ts : touched_slots) {
          if (ts->is_module_slot && !active_decision_set.count(ts.get())) {
            decision_slots.push_back(ts);
            active_decision_set.insert(ts.get());
          }
        }
      }

      if (uninit_slots.empty() && !is_poison(dv)) break;
      if (!inferred) {
        bool any_fallback = false;
        for (auto* s : uninit_slots) {
          if (s->fallback.has_value()) {
            s->shape = *s->fallback;
            any_fallback = true;
          }
        }
        if (!any_fallback) break;
      }
    }

    // Apply any deferred qualified module starts (`attn0.Wq`)
    for (const auto& [mkey, mexpr] : deferred_module_starts) {
      std::shared_ptr<SlotDef> found;
      for (const auto& s : decision_slots) {
        if (s->name == mkey) found = s;
      }
      if (!found) {
        throw RefuseError("'" + name + "' has no module parameter '" + mkey + "'");
      }
      IRGraph sg;
      reset_graph_context(&sg);
      BatchedTensor ibt = require_tensor(eval(mexpr, sv.env), "start " + mkey);
      if (found->shape.has_value() && *found->shape != sg.node(ibt.val).shape) {
        throw RefuseError("start shape mismatch for '" + mkey + "'");
      }
      found->explicit_start = extract_host_tensor(ibt, "start " + mkey);
    }

    for (const auto& s : decision_slots) {
      if (!s->shape.has_value()) {
        throw RefuseError("cannot infer the shape of '" + s->name +
                          "'; give it a type annotation such as @[" + s->name + ": [n]]");
      }
    }
    if (decision_slots.empty()) {
      throw RefuseError("selection '" + name +
                        "' has no decision variables (use ?w, @[w: ...], or a parameterized module)");
    }

    // Auto-populate explicit_start and optional Adam state (m, v, step, horizon, min_lr_ratio)
    // from external .npz data when supplied under `<target>.<slot>` / `p::<slot>`,
    // `<target>.opt_m.<slot>` / `opt_m::<slot>` / `m::<slot>`, and `opt::*`.
    size_t preloaded_from_ext_count = 0;
    auto lookup_ext_tensor = [&](std::initializer_list<std::string> keys) -> const TensorData* {
      for (const auto& k : keys) {
        auto it = ext_data.find(k);
        if (it != ext_data.end()) return &it->second;
      }
      return nullptr;
    };
    auto& mut_ext_data = const_cast<DataMap&>(ext_data);
    auto lookup_ext_tensor_mut = [&](std::initializer_list<std::string> keys) -> TensorData* {
      for (const auto& k : keys) {
        auto it = mut_ext_data.find(k);
        if (it != mut_ext_data.end()) return &it->second;
      }
      return nullptr;
    };
    for (const auto& s : decision_slots) {
      TensorData* found_td =
          lookup_ext_tensor_mut({name + "." + s->name, "p::" + s->name});
      if (found_td == nullptr && s->name.find('.') != std::string::npos) {
        found_td = lookup_ext_tensor_mut({s->name});
      }
      if (found_td != nullptr) {
        if (found_td->shape != *s->shape) {
          throw RefuseError("external start data for '" + s->name + "' has shape " +
                            format_shape(found_td->shape) + ", expected " +
                            format_shape(*s->shape));
        }
        if (!s->explicit_start.has_value()) {
          if (opts.release_input_data && found_td->values.size() >= 65536) {
            s->explicit_start = std::move(found_td->values);
            found_td->values.clear();
            found_td->values.shrink_to_fit();
          } else {
            s->explicit_start = found_td->values;
          }
          ++preloaded_from_ext_count;
        }
      }

      if (TensorData* found_m = lookup_ext_tensor_mut(
              {name + ".opt_m." + s->name, "opt_m::" + s->name, "m::" + s->name})) {
        if (found_m->shape != *s->shape) {
          throw RefuseError("external Adam first-moment data for '" + s->name + "' has shape " +
                            format_shape(found_m->shape) + ", expected " +
                            format_shape(*s->shape));
        }
        if (opts.release_input_data && found_m->values.size() >= 65536) {
          s->init_opt_m = std::move(found_m->values);
          found_m->values.clear();
          found_m->values.shrink_to_fit();
        } else {
          s->init_opt_m = found_m->values;
        }
      }
      if (TensorData* found_v = lookup_ext_tensor_mut(
              {name + ".opt_v." + s->name, "opt_v::" + s->name, "v::" + s->name})) {
        if (found_v->shape != *s->shape) {
          throw RefuseError("external Adam second-moment data for '" + s->name + "' has shape " +
                            format_shape(found_v->shape) + ", expected " +
                            format_shape(*s->shape));
        }
        for (double vv : found_v->values) {
          if (!(vv >= 0.0) || !std::isfinite(vv)) {
            throw RefuseError("external Adam second-moment data for '" + s->name +
                              "' must be finite and non-negative");
          }
        }
        if (opts.release_input_data && found_v->values.size() >= 65536) {
          s->init_opt_v = std::move(found_v->values);
          found_v->values.clear();
          found_v->values.shrink_to_fit();
        } else {
          s->init_opt_v = found_v->values;
        }
      }
    }

    auto lookup_opt_scalar = [&](const std::string& target_key, const std::string& ns_key,
                                 const std::string& label) -> std::optional<double> {
      const TensorData* td = lookup_ext_tensor({name + "." + target_key, ns_key});
      if (td == nullptr) return std::nullopt;
      if (td->values.size() != 1 || !std::isfinite(td->values[0])) {
        throw RefuseError("external optimizer scalar '" + label +
                          "' must be a finite scalar value");
      }
      return td->values[0];
    };
    if (auto step_v = lookup_opt_scalar("opt_step", "opt::step", "opt_step")) {
      if (*step_v < 0.0 || std::abs(*step_v - std::round(*step_v)) > 1e-9) {
        throw RefuseError("external optimizer scalar 'opt_step' must be a non-negative integer");
      }
      target.strategy.opt_step_offset = static_cast<int>(std::llround(*step_v));
    }
    if (auto hor_v =
            lookup_opt_scalar("opt_horizon_steps", "opt::horizon_steps", "opt_horizon_steps")) {
      if (*hor_v < 0.0 || std::abs(*hor_v - std::round(*hor_v)) > 1e-9) {
        throw RefuseError(
            "external optimizer scalar 'opt_horizon_steps' must be a non-negative integer");
      }
      target.strategy.opt_horizon_steps = static_cast<int>(std::llround(*hor_v));
    }
    if (auto min_lr_v =
            lookup_opt_scalar("opt_min_lr_ratio", "opt::min_lr_ratio", "opt_min_lr_ratio")) {
      if (*min_lr_v < 0.0 || *min_lr_v > 1.0) {
        throw RefuseError("external optimizer scalar 'opt_min_lr_ratio' must lie in [0, 1]");
      }
      target.strategy.opt_min_lr_ratio = *min_lr_v;
    }
    if (auto wd_v =
            lookup_opt_scalar("opt_weight_decay", "opt::weight_decay", "opt_weight_decay")) {
      if (*wd_v < 0.0) {
        throw RefuseError("external optimizer scalar 'opt_weight_decay' must be >= 0");
      }
      target.strategy.weight_decay = *wd_v;
    }
    if (auto clip_v = lookup_opt_scalar("opt_grad_clip", "opt::grad_clip", "opt_grad_clip")) {
      if (*clip_v < 0.0) {
        throw RefuseError("external optimizer scalar 'opt_grad_clip' must be >= 0");
      }
      target.strategy.grad_clip = *clip_v;
    }
    bool all_slots_preloaded =
        !decision_slots.empty() && (preloaded_from_ext_count == decision_slots.size());

    // Apply optional warm-start vector (used by iterated selection recurrences `th[k]`)
    if (warm_start_vec.has_value()) {
      size_t total = 0;
      for (const auto& s : decision_slots) total += static_cast<size_t>(shape_numel(*s->shape));
      if (warm_start_vec->size() == total) {
        size_t off = 0;
        for (const auto& s : decision_slots) {
          size_t len = static_cast<size_t>(shape_numel(*s->shape));
          s->explicit_start = std::vector<double>(
              warm_start_vec->begin() + static_cast<ptrdiff_t>(off),
              warm_start_vec->begin() + static_cast<ptrdiff_t>(off + len));
          off += len;
        }
      }
    }

    // Final concrete lowering into target.forward_graph!
    const uint64_t first_draw = mc_draws;
    inner_selection_seen = false;
    reset_graph_context(&target.forward_graph);
    discovery = false;
    for (const auto& s : decision_slots) {
      materialize_slot(s);
    }

    auto benv = make_body_env();
    LVal obj_v = coerce_value(eval(objective_expr, benv));
    BatchedTensor obj_bt = require_tensor(obj_v, "selection objective '" + name + "'");
    if (!obj_bt.batch_axes.empty() || !obj_bt.item_shape(*g).empty()) {
      throw RefuseError("selection objective '" + name + "' must be a scalar, got " +
                        format_shape(g->node(obj_bt.val).shape));
    }

    std::vector<ValueId> eq_parts, ineq_parts;
    for (const auto& c : general_constraints) {
      auto [ckind, rvid] = lower_constraint_residual(c, benv, primary_cheb);
      if (!rvid.has_value()) {
        throw RefuseError("failed to lower constraint '" + to_ascii(c) + "' in '" + name + "'");
      }
      if (ckind == "eq") eq_parts.push_back(*rvid);
      else ineq_parts.push_back(*rvid);
    }

    target.primary_output = obj_bt.val;
    target.forward_graph.outputs = {target.primary_output};

    if (!eq_parts.empty()) {
      target.eq_output = (eq_parts.size() == 1) ? eq_parts[0] : ir_concat(*g, eq_parts, 0);
      target.num_eq = g->node(target.eq_output).shape[0];
      target.forward_graph.outputs.push_back(target.eq_output);
    }
    if (!ineq_parts.empty()) {
      target.ineq_output = (ineq_parts.size() == 1) ? ineq_parts[0] : ir_concat(*g, ineq_parts, 0);
      target.num_ineq = g->node(target.ineq_output).shape[0];
      target.forward_graph.outputs.push_back(target.ineq_output);
    }

    target.non_smooth = non_smooth_seen;
    judge_subscripts(target.forward_graph, target.subscript_graph, opts.data_may_change);
    populate_selection_val_grad(target, opts.vjp_sign_scale);
    split_rng_states(target);

    if (extras.rule_fn) {
      compile_rule_step_graphs(target, extras.rule_fn);
    }
    build_inner_checks(target, first_draw, decision_slots, [&]() {
      auto cenv = make_body_env();
      (void)require_tensor(coerce_value(eval(objective_expr, cenv)), "selection objective");
      for (const auto& c : general_constraints) {
        (void)lower_constraint_residual(c, cenv, primary_cheb);
      }
    });

    if (out_meta) {
      out_meta->decision_slots = decision_slots;
      out_meta->cheb_fns = cheb_fns;
      out_meta->outer_var_names = outer_var_names;
      out_meta->all_preloaded_from_data = all_slots_preloaded;
    }

    active_decision_set.clear();
    quad_override = 0;
    batch_override = 0;
    samples_override = 64;
    return target;
  }

  CompiledTarget compile_eval_target(const std::string& name, const ExprPtr& expr,
                                     const LEnvPtr& env) {
    CompiledTarget target;
    target.name = name;
    target.kind = TaskKind::Evaluate;
    const uint64_t first_draw = mc_draws;
    inner_selection_seen = false;
    reset_graph_context(&target.forward_graph);
    LVal v = coerce_value(eval(expr, env));
    BatchedTensor bt = require_tensor(v, "target '" + name + "'");
    if (!bt.batch_axes.empty()) {
      throw RefuseError("target '" + name + "' has unbound index axes");
    }
    target.primary_output = bt.val;
    target.forward_graph.outputs = {bt.val};
    judge_subscripts(target.forward_graph, target.subscript_graph, opts.data_may_change);
    prune_dead_nodes(target.forward_graph, {&target.primary_output});
    split_rng_states(target);
    build_inner_checks(target, first_draw, {}, [&]() { (void)coerce_value(eval(expr, env)); });
    return target;
  }

  // Publishes a solved TargetResult (or initial zero/start values during static compile) into `env` & `published_*`!
  void publish_selection_solution(const LEnvPtr& env, const std::string& sel_name,
                                  const SelectionVal& sv, const SelectionMeta& meta,
                                  const std::vector<ParamResult>& solved_params,
                                  double solved_obj) {
    std::unordered_map<std::string, TensorData> param_by_name;
    for (size_t i = 0; i < meta.decision_slots.size() && i < solved_params.size(); ++i) {
      meta.decision_slots[i]->solved_values = solved_params[i].values;
      param_by_name[meta.decision_slots[i]->name] =
          TensorData{solved_params[i].shape, solved_params[i].values};
    }

    solved_unknowns[sel_name] = meta.outer_var_names;
    // Publish each outer named variable/Chebyshev function into `published_*` fallback scope!
    std::vector<LVal> outer_vals;
    for (const auto& vname : meta.outer_var_names) {
      auto cit = meta.cheb_fns.find(vname);
      if (cit != meta.cheb_fns.end()) {
        ChebFnVal solved_cf = cit->second;
        solved_cf.fixed_coeffs = param_by_name.at(vname);
        LVal fn_lval = std::make_shared<FnVal>(solved_cf);
        published_vars[vname] = fn_lval;
        published_tensors.erase(vname);
        outer_vals.push_back(fn_lval);
      } else if (param_by_name.count(vname)) {
        published_tensors[vname] = param_by_name.at(vname);
        published_vars.erase(vname);
        // Represent in TupleVal if needed
        TensorData td = param_by_name.at(vname);
        BatchedTensor dummy;
        dummy.host_const = td.values;
        if (td.shape.empty() && td.values.size() == 1) dummy.scalar_const = td.values[0];
        outer_vals.push_back(dummy);
      }
    }

    // Bind `sel_name` itself in `env`!
    env->thunks.erase(sel_name);
    env->vars.erase(sel_name);
    if (sv.binder.kind == "min" || sv.binder.kind == "max") {
      env->thunks[sel_name] = std::make_shared<ThunkEntry>(
          ThunkEntry{[this, solved_obj]() -> LVal { return make_scalar(solved_obj); }});
    } else if (meta.outer_var_names.size() == 1) {
      const std::string& v0 = meta.outer_var_names[0];
      if (meta.cheb_fns.count(v0)) {
        env->vars[sel_name] = published_vars.at(v0);
      } else if (param_by_name.count(v0)) {
        TensorData td = param_by_name.at(v0);
        env->thunks[sel_name] = std::make_shared<ThunkEntry>(
            ThunkEntry{[this, td]() -> LVal { return make_const_tensor(td.shape, td.values); }});
      }
    } else if (meta.outer_var_names.size() > 1) {
      std::vector<std::string> vnames = meta.outer_var_names;
      auto pmap = param_by_name;
      auto cmap = meta.cheb_fns;
      env->thunks[sel_name] =
          std::make_shared<ThunkEntry>(ThunkEntry{[this, vnames, pmap, cmap]() -> LVal {
            TupleVal tv;
            for (const auto& vn : vnames) {
              if (cmap.count(vn)) {
                ChebFnVal cf = cmap.at(vn);
                cf.fixed_coeffs = pmap.at(vn);
                tv.items.push_back(std::make_shared<FnVal>(cf));
              } else {
                const auto& td = pmap.at(vn);
                tv.items.push_back(make_const_tensor(td.shape, td.values));
              }
            }
            return tv;
          }});
    } else {
      // Module-only `@ E[...] ...` selection: bind `sel_name` to solved scalar objective
      env->thunks[sel_name] = std::make_shared<ThunkEntry>(
          ThunkEntry{[this, solved_obj]() -> LVal { return make_scalar(solved_obj); }});
    }

    // Expose selection where-helpers (e.g. `u(x, y)` in soapfilm, `phi(x)` in solitons)
    // into fallback scope when they don't shadow top-level definitions!
    if (!sv.where_defs.empty() && !opts.post_solve_sel.empty()) {
      auto where_env = env->child();
      bind_defs(where_env, sv.where_defs);
      for (const auto& wd : sv.where_defs) {
        if (!env->vars.count(wd.name) && !env->thunks.count(wd.name)) {
          if (where_env->vars.count(wd.name)) {
            published_vars[wd.name] = where_env->vars.at(wd.name);
            published_tensors.erase(wd.name);
          } else if (where_env->thunks.count(wd.name)) {
            std::string wnm = wd.name;
            env->thunks[wnm] = std::make_shared<ThunkEntry>(
                ThunkEntry{[this, where_env, wnm]() -> LVal { return lookup(where_env, wnm); }});
          }
        }
      }
    }

    // Clear cached plain/graph thunks in `env` that might have depended on `sel_name` or modules!
    for (auto& [k, th] : env->thunks) {
      if (k != sel_name) {
        th->graph_cached.reset();
        th->cached_graph = nullptr;
      }
    }
  }

  // Executes an Iterated Selection Recurrence (`th[k] = @+[W] ... th[k-1]`, `th[0] = W0`)!
  TargetResult run_iterated_selection(const IteratedSelectionVal& isv, const RunOptions& ropts,
                                      bool static_only, CompiledProgram* static_prog_out) {
    const std::string& name = isv.name;
    std::vector<SDef> general, bases;
    for (const auto& d : isv.defs) {
      const auto& idx0 = (*d.index)[0];
      bool is_var = std::holds_alternative<BindIn>(idx0);
      if (auto* ep = std::get_if<ExprPtr>(&idx0)) {
        if (std::holds_alternative<EName>((*ep)->v)) is_var = true;
      }
      if (is_var) general.push_back(d);
      else bases.push_back(d);
    }
    if (general.size() != 1) {
      throw RefuseError("'" + name + "': iterated selection needs one general equation");
    }
    const SDef& gdef = general[0];
    std::string k_var;
    int K_iters = 0;
    if (auto* bi = std::get_if<BindIn>(&(*gdef.index)[0])) {
      k_var = bi->name;
      IRGraph rg;
      reset_graph_context(&rg);
      RangeVal rv = eval_range_expr(bi->domain, isv.env, name);
      K_iters = static_cast<int>(rv.hi);
    } else {
      k_var = std::get<EName>(std::get<ExprPtr>((*gdef.index)[0])->v).id;
    }

    IRGraph sg;
    reset_graph_context(&sg);
    ParsedStrategyExtras extras;
    StrategySpec strat = parse_strategy_spec(name, isv.env, extras);
    strat.program_seed = opts.seed;
    if (strat.iterations > 0) K_iters = strat.iterations;
    if (K_iters <= 0) {
      throw RefuseError("'" + name + "': specify number of iterations via '" + name +
                        " via ... iterations K'");
    }

    std::map<int, TensorData> traj;
    for (const auto& bd : bases) {
      auto* ep = std::get_if<ExprPtr>(&(*bd.index)[0]);
      int k = std::stoi(std::get<ENum>((*ep)->v).text);
      IRGraph bg;
      reset_graph_context(&bg);
      BatchedTensor bt =
          require_tensor(eval(make_where_wrapped_body(bd.body, bd.where), isv.env), name + "[0]");
      traj[k] = TensorData{bg.node(bt.val).shape, extract_host_tensor(bt, name + "[0]")};
    }
    if (!traj.count(0)) {
      throw RefuseError("'" + name + "' is missing base case " + name + "[0] = ...");
    }

    const Shape elem_shape = traj[0].shape;
    const size_t elem_sz = traj[0].values.size();

    auto pack_prefix = [&](int upto_inclusive) -> TensorData {
      Shape ps = {static_cast<int64_t>(upto_inclusive + 1)};
      ps.insert(ps.end(), elem_shape.begin(), elem_shape.end());
      std::vector<double> vals;
      vals.reserve(static_cast<size_t>(upto_inclusive + 1) * elem_sz);
      for (int j = 0; j <= upto_inclusive; ++j) {
        const auto& r = traj.at(j).values;
        vals.insert(vals.end(), r.begin(), r.end());
      }
      return TensorData{std::move(ps), std::move(vals)};
    };

    if (static_only) {
      auto step_env = isv.env->child();
      TensorData p0 = pack_prefix(0);
      step_env->thunks[name] = std::make_shared<ThunkEntry>(
          ThunkEntry{[this, p0]() -> LVal { return make_const_tensor(p0.shape, p0.values); }});
      step_env->thunks[k_var] =
          std::make_shared<ThunkEntry>(ThunkEntry{[this]() -> LVal { return make_scalar(1.0); }});
      SelectionVal sv{std::get<EBinder>(gdef.body->v), step_env, name, gdef.where};
      SelectionMeta meta;
      CompiledTarget ct = compile_selection(name, sv, &meta, traj[0].values);
      if (static_prog_out) static_prog_out->targets.push_back(ct);
      for (int k = 1; k <= K_iters; ++k) traj[k] = traj[0];
      TensorData full_td = pack_prefix(K_iters);
      isv.env->thunks[name] = std::make_shared<ThunkEntry>(ThunkEntry{
          [this, full_td]() -> LVal { return make_const_tensor(full_td.shape, full_td.values); }});
      return TargetResult{};
    }

    TargetResult last_res;
    int total_iters = 0;
    int total_evals = 0;
    for (int k = 1; k <= K_iters; ++k) {
      if (!traj.count(k)) {
        auto step_env = isv.env->child();
        TensorData pref = pack_prefix(k - 1);
        step_env->thunks[name] = std::make_shared<ThunkEntry>(ThunkEntry{
            [this, pref]() -> LVal { return make_const_tensor(pref.shape, pref.values); }});
        step_env->thunks[k_var] = std::make_shared<ThunkEntry>(ThunkEntry{
            [this, k]() -> LVal { return make_scalar(static_cast<double>(k)); }});

        SelectionVal sv{std::get<EBinder>(gdef.body->v), step_env, name, gdef.where};
        SelectionMeta meta;
        CompiledTarget ct = compile_selection(name, sv, &meta, traj.at(k - 1).values);
        TargetResult r = run_target(ct, ropts);
        total_iters += r.iterations;
        total_evals += r.eval_calls;
        if (r.params.empty()) {
          throw RefuseError("'" + name + "': iterated selection produced no parameter tensor");
        }
        traj[k] = TensorData{r.params[0].shape, r.params[0].values};
        last_res = std::move(r);
      }
    }

    TensorData full_td = pack_prefix(K_iters);
    isv.env->vars.erase(name);
    isv.env->thunks[name] = std::make_shared<ThunkEntry>(ThunkEntry{
        [this, full_td]() -> LVal { return make_const_tensor(full_td.shape, full_td.values); }});
    for (auto& [tk, th] : isv.env->thunks) {
      if (tk != name) {
        th->graph_cached.reset();
        th->cached_graph = nullptr;
      }
    }

    last_res.name = name;
    last_res.iterations = total_iters;
    last_res.eval_calls = total_evals;
    last_res.value_shape = full_td.shape;
    last_res.value = full_td.values;
    return last_res;
  }
};

struct ProgramPlan {
  std::vector<SDef> all_defs;
  std::vector<std::string> top_order;
  std::vector<std::pair<std::string, ExprPtr>> bare_exprs;
};

ProgramPlan setup_program_env(Lowerer& lw, const LEnvPtr& env, const std::vector<StmtPtr>& stmts) {
  ProgramPlan plan;
  std::set<std::string> seen_names;
  for (const auto& st : stmts) {
    std::visit(
        [&](const auto& node) {
          using T = std::decay_t<decltype(node)>;
          if constexpr (std::is_same_v<T, SStrategy>) {
            lw.strategies[node.target] = node;
          } else if constexpr (std::is_same_v<T, SDef>) {
            plan.all_defs.push_back(node);
            if (!node.params.has_value() && !seen_names.count(node.name)) {
              seen_names.insert(node.name);
              plan.top_order.push_back(node.name);
            }
          } else if constexpr (std::is_same_v<T, SModule>) {
            lw.bind_module(env, node);
          } else if constexpr (std::is_same_v<T, STypeDecl>) {
            auto dit = lw.ext_data.find(node.name);
            if (dit != lw.ext_data.end()) {
              const std::vector<ExprPtr>* dims_ptr = nullptr;
              if (auto* ts = std::get_if<TShape>(&node.type->v)) {
                dims_ptr = &ts->shape;
              } else if (auto* tb = std::get_if<TBase>(&node.type->v)) {
                if (tb->shape.has_value()) dims_ptr = &(*tb->shape);
              }
              if (dims_ptr && dims_ptr->size() == dit->second.shape.size()) {
                for (size_t ax = 0; ax < dims_ptr->size(); ++ax) {
                  if (auto* dn = std::get_if<EName>(&(*dims_ptr)[ax]->v)) {
                    if (!env->has(dn->id)) {
                      double dval = static_cast<double>(dit->second.shape[ax]);
                      env->thunks[dn->id] = std::make_shared<ThunkEntry>(
                          ThunkEntry{[&lw, dval]() -> LVal { return lw.make_scalar(dval); }});
                    }
                  }
                }
              }
            }
          } else if constexpr (std::is_same_v<T, SExprStmt>) {
            plan.bare_exprs.push_back(
                {"_expr" + std::to_string(plan.bare_exprs.size()), node.expr});
          }
        },
        st->v);
  }
  lw.bind_defs(env, plan.all_defs);
  return plan;
}

bool is_non_runnable_meta_val(const LVal& val) {
  return std::holds_alternative<std::shared_ptr<FnVal>>(val.v) ||
         std::holds_alternative<DataSetVal>(val.v) ||
         std::holds_alternative<WindowSetVal>(val.v) ||
         std::holds_alternative<CorpusVal>(val.v) ||
         std::holds_alternative<StringVal>(val.v) ||
         std::holds_alternative<RangeVal>(val.v);
}

}  // namespace

std::vector<DefinitionInfo> program_definitions(const std::string& src) {
  std::vector<DefinitionInfo> out;
  for (const auto& st : parse_program(src)) {
    if (const auto* d = std::get_if<SDef>(&st->v)) {
      DefinitionInfo info;
      info.name = d->name;
      info.is_function = d->params.has_value();
      if (d->params.has_value()) info.params = *d->params;
      // the same free-name rule the lowerer uses for a block of definitions; a
      // definition that names itself (a recurrence) is not its own dependency
      for (const auto& n : Lowerer::defs_free_names({*d})) info.uses.push_back(n);
      out.push_back(std::move(info));
    }
  }
  return out;
}

CompiledProgram lower_program(const std::vector<StmtPtr>& stmts, const DataMap& data,
                              const LowerOptions& opts) {
  Lowerer lw(data, opts);
  auto env = lw.make_root_env();
  ProgramPlan plan = setup_program_env(lw, env, stmts);

  CompiledProgram prog;

  auto compile_and_stub_publish = [&](const std::string& nm, bool include_in_output,
                                      bool explicit_request) {
    IRGraph probe_g;
    lw.reset_graph_context(&probe_g);
    LVal val = lw.lookup(env, nm);

    if (auto* isv = std::get_if<IteratedSelectionVal>(&val.v)) {
      CompiledProgram sub_p;
      lw.run_iterated_selection(*isv, RunOptions{}, /*static_only=*/true, &sub_p);
      if (include_in_output) {
        for (auto& t : sub_p.targets) prog.targets.push_back(std::move(t));
      }
      return;
    }

    if (auto* sv = std::get_if<SelectionVal>(&val.v)) {
      Lowerer::SelectionMeta meta;
      CompiledTarget ct = lw.compile_selection(nm, *sv, &meta);
      std::vector<ParamResult> init_params;
      for (const auto& ps : ct.val_grad_graph.params) {
        init_params.push_back(ParamResult{ps.name, ps.shape, ps.init_values});
      }
      lw.publish_selection_solution(env, nm, *sv, meta, init_params, 0.0);
      if (include_in_output) prog.targets.push_back(std::move(ct));
      return;
    }

    if (is_non_runnable_meta_val(val)) {
      if (explicit_request) {
        throw RefuseError("'" + nm +
                          "' is a function/module or dataset, not a runnable tensor or selection");
      }
      return;
    }

    if (include_in_output) {
      CompiledTarget t;
      t.name = nm;
      t.kind = TaskKind::Evaluate;
      const uint64_t first_draw = lw.mc_draws;
      lw.inner_selection_seen = false;
      lw.reset_graph_context(&t.forward_graph);
      LVal fresh = lw.coerce_value(lw.lookup(env, nm));
      BatchedTensor bt = lw.require_tensor(fresh, nm);
      t.primary_output = bt.val;
      t.forward_graph.outputs = {bt.val};
      judge_subscripts(t.forward_graph, t.subscript_graph, opts.data_may_change);
      prune_dead_nodes(t.forward_graph, {&t.primary_output});
      split_rng_states(t);
      lw.build_inner_checks(t, first_draw, {},
                            [&]() { (void)lw.coerce_value(lw.lookup(env, nm)); });
      prog.targets.push_back(std::move(t));
    }
  };

  if (!opts.target_name.empty()) {
    if (!env->has(opts.target_name)) {
      throw RefuseError("unknown target '" + opts.target_name + "'");
    }
    // Stub-publish earlier selections in declaration order so references to prior selections resolve
    for (const auto& nm : plan.top_order) {
      if (nm == opts.target_name) break;
      IRGraph pg;
      lw.reset_graph_context(&pg);
      try {
        LVal v = lw.lookup(env, nm);
        if (std::holds_alternative<SelectionVal>(v.v) ||
            std::holds_alternative<IteratedSelectionVal>(v.v)) {
          compile_and_stub_publish(nm, /*include_in_output=*/false, false);
        }
      } catch (...) {
      }
    }
    compile_and_stub_publish(opts.target_name, /*include_in_output=*/true, true);
    return prog;
  }

  // Classify top-level definitions sequentially
  bool any_selections = false;
  for (const auto& nm : plan.top_order) {
    IRGraph pg;
    lw.reset_graph_context(&pg);
    try {
      LVal v = lw.lookup(env, nm);
      if (std::holds_alternative<SelectionVal>(v.v) ||
          std::holds_alternative<IteratedSelectionVal>(v.v)) {
        any_selections = true;
        break;
      }
    } catch (...) {
    }
  }

  for (const auto& nm : plan.top_order) {
    IRGraph pg;
    lw.reset_graph_context(&pg);
    LVal v = lw.lookup(env, nm);
    bool is_sel = std::holds_alternative<SelectionVal>(v.v) ||
                  std::holds_alternative<IteratedSelectionVal>(v.v);
    if (is_sel) {
      compile_and_stub_publish(nm, /*include_in_output=*/true, false);
    } else if (!any_selections && !is_non_runnable_meta_val(v)) {
      compile_and_stub_publish(nm, /*include_in_output=*/true, false);
    }
  }

  for (const auto& [enm, ex] : plan.bare_exprs) {
    IRGraph pg;
    lw.reset_graph_context(&pg);
    LVal val = lw.eval(ex, env);
    if (auto* sv = std::get_if<SelectionVal>(&val.v)) {
      prog.targets.push_back(lw.compile_selection(enm, *sv));
    } else {
      prog.targets.push_back(lw.compile_eval_target(enm, ex, env));
    }
  }

  return prog;
}

CompiledProgram compile_sel_source(const std::string& src, const DataMap& data,
                                   const LowerOptions& opts) {
  auto stmts = parse_program(src);
  return lower_program(stmts, data, opts);
}

std::vector<TargetResult> execute_sel_program(const std::string& src, const DataMap& data,
                                              const LowerOptions& lopts,
                                              const RunOptions& ropts) {
  auto stmts = parse_program(src);
  Lowerer lw(data, lopts);
  auto env = lw.make_root_env();
  ProgramPlan plan = setup_program_env(lw, env, stmts);

  auto solve_and_publish_sel = [&](const std::string& nm,
                                   bool allow_preloaded_bypass = false,
                                   bool is_final_target = false) -> TargetResult {
    IRGraph pg;
    lw.reset_graph_context(&pg);
    LVal val = lw.lookup(env, nm);
    if (auto* isv = std::get_if<IteratedSelectionVal>(&val.v)) {
      return lw.run_iterated_selection(*isv, ropts, /*static_only=*/false, nullptr);
    }
    const auto& sv = std::get<SelectionVal>(val.v);
    Lowerer::SelectionMeta meta;
    CompiledTarget ct = lw.compile_selection(nm, sv, &meta);
    if (allow_preloaded_bypass && meta.all_preloaded_from_data) {
      TargetResult pre;
      pre.name = nm;
      pre.kind = ct.kind;
      pre.status = "preloaded";
      for (const auto& ps : ct.val_grad_graph.params) {
        pre.params.push_back(ParamResult{ps.name, ps.shape, ps.init_values});
      }
      lw.publish_selection_solution(env, nm, sv, meta, pre.params, 0.0);
      return pre;
    }
    if (is_final_target) {
      // Free multi-GiB duplicate init buffers in SlotDefs (and, if the caller allows it,
      // its input DataMap) before GPU buffers allocate.
      for (auto& s : meta.decision_slots) {
        s->explicit_start.reset();
        s->init_opt_m.reset();
        s->init_opt_v.reset();
      }
      if (lopts.release_input_data) const_cast<DataMap&>(data).clear();
    }
    TargetResult res = run_target(ct, ropts);
    // Free CompiledTarget initial parameter copies (~21 GiB at 943M) immediately after run_target!
    ct.val_grad_graph.params.clear();
    ct.val_grad_graph.params.shrink_to_fit();
    if (!is_final_target) {
      lw.publish_selection_solution(env, nm, sv, meta, res.params, res.objective);
    }
    return res;
  };

  auto eval_tensor_def = [&](const std::string& nm) -> TargetResult {
    CompiledTarget t;
    t.name = nm;
    t.kind = TaskKind::Evaluate;
    const uint64_t first_draw = lw.mc_draws;
    lw.inner_selection_seen = false;
    lw.reset_graph_context(&t.forward_graph);
    LVal fresh = lw.coerce_value(lw.lookup(env, nm));
    BatchedTensor bt = lw.require_tensor(fresh, nm);
    t.primary_output = bt.val;
    t.forward_graph.outputs = {bt.val};
    judge_subscripts(t.forward_graph, t.subscript_graph);
    prune_dead_nodes(t.forward_graph, {&t.primary_output});
    split_rng_states(t);
    lw.build_inner_checks(t, first_draw, {},
                          [&]() { (void)lw.coerce_value(lw.lookup(env, nm)); });
    return run_target(t, ropts);
  };

  std::vector<TargetResult> results;

  if (!lopts.target_name.empty() || !lopts.target_names.empty()) {
    std::vector<std::string> req_targets = lopts.target_names;
    if (req_targets.empty()) req_targets.push_back(lopts.target_name);
    std::set<std::string> req_set(req_targets.begin(), req_targets.end());
    for (const auto& tnm : req_targets) {
      if (!env->has(tnm)) {
        throw RefuseError("unknown target '" + tnm + "'");
      }
    }

    // Build transitive dependency set of requested targets so only needed upstream selections run!
    std::unordered_map<std::string, std::set<std::string>> def_mentions;
    for (const auto& d : plan.all_defs) {
      auto fn = expr_free_names(d.body);
      def_mentions[d.name].insert(fn.begin(), fn.end());
      for (const auto& wd : d.where) {
        auto wfn = expr_free_names(wd.body);
        def_mentions[d.name].insert(wfn.begin(), wfn.end());
      }
    }
    for (const auto& [st_tgt, st] : lw.strategies) {
      for (const auto& opt : st.options) {
        auto ofn = expr_free_names(opt.value);
        def_mentions[st_tgt].insert(ofn.begin(), ofn.end());
      }
    }

    // Link decision variables (and bare-selection module instances like `net` or `clf`) to
    // the selections that solve/train them, without falsely linking read-only data/recurrences!
    std::unordered_map<std::string, std::vector<std::string>> module_trainers;
    for (const auto& d : plan.all_defs) {
      if (auto* bd = std::get_if<EBinder>(&d.body->v)) {
        if (is_selection_kind(bd->kind) && bd->kind != "soft") {
          for (const auto& b : bd->binds) {
            if (auto* bv = std::get_if<BindVar>(&b->v)) {
              module_trainers[bv->name].push_back(d.name);
            } else if (auto* bt = std::get_if<BindType>(&b->v)) {
              module_trainers[bt->name].push_back(d.name);
            } else if (auto* br = std::get_if<BindRel>(&b->v)) {
              module_trainers[br->name].push_back(d.name);
            }
          }
          if (bd->bare || bd->binds.empty()) {
            for (const auto& m : def_mentions[d.name]) {
              if (!env->has(m)) continue;
              try {
                IRGraph probe_g;
                lw.reset_graph_context(&probe_g);
                LVal mv = lw.lookup(env, m);
                if (auto* fn = std::get_if<std::shared_ptr<FnVal>>(&mv.v)) {
                  if (!lw.collect_fn_slots(*fn).empty()) {
                    module_trainers[m].push_back(d.name);
                  }
                }
              } catch (...) {
              }
            }
          }
        }
      }
    }

    std::set<std::string> needed;
    std::vector<std::string> q = req_targets;
    while (!q.empty()) {
      std::string cur = q.back();
      q.pop_back();
      if (!needed.insert(cur).second) continue;
      for (const auto& dep : def_mentions[cur]) {
        q.push_back(dep);
        auto mt = module_trainers.find(dep);
        if (mt != module_trainers.end()) {
          for (const auto& tr : mt->second) q.push_back(tr);
        }
      }
    }

    std::unordered_map<std::string, TargetResult> solved_map;
    size_t remaining_req = req_set.size();
    for (const auto& nm : plan.top_order) {
      if (!needed.count(nm) && !req_set.count(nm)) continue;
      IRGraph pg;
      lw.reset_graph_context(&pg);
      LVal v = lw.lookup(env, nm);
      bool is_sel = std::holds_alternative<SelectionVal>(v.v) ||
                    std::holds_alternative<IteratedSelectionVal>(v.v);
      if (req_set.count(nm)) {
        if (is_sel) {
          bool is_last = (remaining_req == 1 && lopts.post_solve_sel.empty() && lopts.extra_eval_targets.empty());
          solved_map[nm] = solve_and_publish_sel(nm, /*allow_preloaded_bypass=*/false, is_last);
        } else if (is_non_runnable_meta_val(v)) {
          throw RefuseError("'" + nm +
                            "' is a function/module or dataset, not a runnable tensor or selection");
        } else {
          solved_map[nm] = eval_tensor_def(nm);
        }
        if (--remaining_req == 0) break;
      } else if (is_sel) {
        (void)solve_and_publish_sel(nm, /*allow_preloaded_bypass=*/true, /*is_final_target=*/false);
      }
    }

    for (const auto& tnm : req_targets) {
      results.push_back(std::move(solved_map.at(tnm)));
    }
    if (!lopts.post_solve_sel.empty()) {
      auto extra_stmts = parse_program(lopts.post_solve_sel);
      std::vector<SDef> extra_defs;
      for (const auto& st : extra_stmts) {
        if (auto* sd = std::get_if<SDef>(&st->v)) {
          env->vars.erase(sd->name);
          env->thunks.erase(sd->name);
          extra_defs.push_back(*sd);
        }
      }
      if (!extra_defs.empty()) lw.bind_defs(env, extra_defs);
      for (auto& [k, th] : env->thunks) {
        th->graph_cached.reset();
        th->cached_graph = nullptr;
      }
    }
    for (const auto& enm : lopts.extra_eval_targets) {
      results.push_back(eval_tensor_def(enm));
    }
    return results;
  }

  // Full program execution: solve all selections in declaration order, AND evaluate trailing
  // diagnostic / output definitions (`picture`, `loss`, `acc`, `pred`, `A`, or all tensors if no selections)!
  bool any_selections = false;
  for (const auto& nm : plan.top_order) {
    IRGraph pg;
    lw.reset_graph_context(&pg);
    try {
      LVal v = lw.lookup(env, nm);
      if (std::holds_alternative<SelectionVal>(v.v) ||
          std::holds_alternative<IteratedSelectionVal>(v.v)) {
        any_selections = true;
        break;
      }
    } catch (...) {
    }
  }

  for (const auto& nm : plan.top_order) {
    IRGraph pg;
    lw.reset_graph_context(&pg);
    LVal v = lw.lookup(env, nm);
    if (std::holds_alternative<SelectionVal>(v.v) ||
        std::holds_alternative<IteratedSelectionVal>(v.v)) {
      results.push_back(solve_and_publish_sel(nm));
    } else if (!any_selections && !is_non_runnable_meta_val(v)) {
      results.push_back(eval_tensor_def(nm));
    }
  }

  for (const auto& [enm, ex] : plan.bare_exprs) {
    IRGraph pg;
    lw.reset_graph_context(&pg);
    LVal val = lw.eval(ex, env);
    if (auto* sv = std::get_if<SelectionVal>(&val.v)) {
      CompiledTarget ct = lw.compile_selection(enm, *sv);
      results.push_back(run_target(ct, ropts));
    } else {
      CompiledTarget ct = lw.compile_eval_target(enm, ex, env);
      results.push_back(run_target(ct, ropts));
    }
  }

  if (!lopts.post_solve_sel.empty()) {
    auto extra_stmts = parse_program(lopts.post_solve_sel);
    std::vector<SDef> extra_defs;
    for (const auto& st : extra_stmts) {
      if (auto* sd = std::get_if<SDef>(&st->v)) {
        env->vars.erase(sd->name);
        env->thunks.erase(sd->name);
        extra_defs.push_back(*sd);
      }
    }
    if (!extra_defs.empty()) lw.bind_defs(env, extra_defs);
    for (auto& [k, th] : env->thunks) {
      th->graph_cached.reset();
      th->cached_graph = nullptr;
    }
  }
  for (const auto& enm : lopts.extra_eval_targets) {
    results.push_back(eval_tensor_def(enm));
  }

  return results;
}

}  // namespace sel2metal
