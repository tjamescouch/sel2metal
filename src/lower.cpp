#include "lower.hpp"
#include "autodiff.hpp"
#include "ir_ops.hpp"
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

// ------------------------------------------------------------------ Gauss-Legendre quadrature

void gauss_legendre(int n, std::vector<double>& nodes, std::vector<double>& weights) {
  nodes.assign(static_cast<size_t>(n), 0.0);
  weights.assign(static_cast<size_t>(n), 0.0);
  const double pi = 3.14159265358979323846;
  int m = (n + 1) / 2;
  for (int i = 0; i < m; ++i) {
    double z = std::cos(pi * (static_cast<double>(i) + 0.75) / (static_cast<double>(n) + 0.5));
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
    double fan_in = s.size() >= 2 ? static_cast<double>(s[1]) : (s.size() == 1 ? static_cast<double>(s[0]) : 1.0);
    double fan_out = s.size() >= 1 ? static_cast<double>(s[0]) : 1.0;
    double limit = std::sqrt(6.0 / (fan_in + fan_out));
    std::uniform_real_distribution<double> dist(-limit, limit);
    for (size_t i = 0; i < n; ++i) out[i] = dist(rng);
  } else {
    std::normal_distribution<double> dist(0.0, 0.1);
    for (size_t i = 0; i < n; ++i) out[i] = dist(rng);
  }
  return out;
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
  // Optional compile-time host values when unbatched & constant
  std::optional<std::vector<double>> host_const;
  // Optional pure-axis tag: if this tensor is `coord + offset` of a single batch axis `axis_id`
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

  // Permute existing batch axes into target_batch relative order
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
  std::vector<int> ub = union_batch_axes(a.batch_axes, b.batch_axes);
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
    // Index is `probe + offset`, requires 0 <= probe + offset < axis_len
    // => -offset <= probe < axis_len - offset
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
  ValueId bound_param_id = -1; // inside active IRGraph
};

struct UninitVal {
  std::shared_ptr<SlotDef> slot;
};

struct PoisonVal {};

struct RangeVal {
  int64_t lo = 0;
  int64_t hi = 0;
};

struct DataSetVal {
  std::vector<TensorData> columns;
  int64_t num_rows = 0;
};

struct DiscreteDistVal {
  BatchedTensor probs; // item_shape = [N]
  int64_t lo = 0;
};

struct RecViewVal {
  std::string name;
  std::string time_var;
  int64_t max_lag = 1;
  Shape item_shape;
  // In probe mode: carry_in is -1, returns dummy tensor of `item_shape`
  // In scan body build mode: carry_in has shape [K, D_carry]
  ValueId carry_in = -1;
};

struct SelectionVal {
  EBinder binder;
  std::shared_ptr<struct LEnv> env;
  std::string label;
  std::vector<SDef> where_defs;
};

struct LVal;
struct LEnv;
using LEnvPtr = std::shared_ptr<LEnv>;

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

struct MappedFn {
  std::shared_ptr<FnVal> inner;
};

struct DerivFn {
  std::shared_ptr<FnVal> inner;
};

struct FnVal {
  using Variant = std::variant<BuiltinFn, ClosureFn, ModuleCtorFn, ModuleInstFn, ComposeFn,
                               MappedFn, DerivFn>;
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
  using Variant = std::variant<BatchedTensor, ProbeVal, UninitVal, PoisonVal, RangeVal, DataSetVal,
                               DiscreteDistVal, RecViewVal, SelectionVal, std::shared_ptr<FnVal>,
                               TupleVal, SlotRefVal>;
  Variant v;
  LVal() : v(PoisonVal{}) {}
  template <typename T>
  LVal(T x) : v(std::move(x)) {}
};

struct ThunkEntry {
  std::function<LVal()> compute;
  bool running = false;
  std::optional<LVal> plain_cached = std::nullopt;
  explicit ThunkEntry(std::function<LVal()> fn) : compute(std::move(fn)) {}
};

struct LEnv : public std::enable_shared_from_this<LEnv> {
  std::unordered_map<std::string, LVal> vars;
  std::unordered_map<std::string, std::shared_ptr<ThunkEntry>> thunks;
  LEnvPtr parent;

  LEnvPtr child() {
    auto c = std::make_shared<LEnv>();
    c->parent = shared_from_this();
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

std::set<std::string> expr_index_names(const ExprPtr& e) {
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
    for (const auto& nm : expr_index_names(t)) {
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
            bool digits = !rn->text.empty() &&
                          std::all_of(rn->text.begin(), rn->text.end(), ::isdigit);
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
  int quad_override = 0;
  int batch_override = 0;
  uint64_t param_seed_counter = 1001;

  std::unordered_map<std::string, ValueId> data_input_cache;
  std::unordered_map<SlotDef*, ValueId> slot_param_cache;
  std::vector<std::shared_ptr<SlotDef>> touched_slots;
  std::set<SlotDef*> uninit_slots;

  // Map from target name -> SStrategy
  std::unordered_map<std::string, SStrategy> strategies;

  Lowerer(const DataMap& d, LowerOptions o) : ext_data(d), opts(std::move(o)) {}

  void reset_graph_context(IRGraph* new_g) {
    g = new_g;
    axes.axes.clear();
    data_input_cache.clear();
    slot_param_cache.clear();
    non_smooth_seen = false;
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

  int64_t eval_int_const(const ExprPtr& e, const LEnvPtr& env) {
    LVal v = eval(e, env);
    v = coerce_value(v);
    if (auto* bt = std::get_if<BatchedTensor>(&v.v)) {
      if (bt->scalar_const.has_value()) {
        return static_cast<int64_t>(std::llround(*bt->scalar_const));
      }
      const auto& n = g->node(bt->val);
      if (n.op == OpKind::Const && n.const_data.size() == 1) {
        return static_cast<int64_t>(std::llround(n.const_data[0]));
      }
    }
    throw RefuseError("expected compile-time integer constant in '" + to_ascii(e) + "'");
  }

  double eval_float_const(const ExprPtr& e, const LEnvPtr& env) {
    LVal v = eval(e, env);
    v = coerce_value(v);
    if (auto* bt = std::get_if<BatchedTensor>(&v.v)) {
      if (bt->scalar_const.has_value()) return *bt->scalar_const;
      const auto& n = g->node(bt->val);
      if (n.op == OpKind::Const && n.const_data.size() == 1) return n.const_data[0];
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
          } else if constexpr (std::is_same_v<T, TFun>) {
            throw RefuseError(
                "function-space unknown (R -> R) requires discretization (`disc`) not yet "
                "supported in Stage 1 sel2metal; optimize a coefficient vector @[c: [n]] instead");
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
    ps.init_values = make_param_init(*slot->shape, slot->init_kind, slot->init_seed);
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
    if (outer_graph_for_capture && g != outer_graph_for_capture) {
      ValueId outer_id =
          materialize_slot_in(outer_graph_for_capture, *outer_slot_cache_for_capture, slot);
      return capture_outer_value(outer_id);
    }
    return materialize_slot_in(g, slot_param_cache, slot);
  }

  LVal read_slot(const std::shared_ptr<SlotDef>& slot) {
    if (std::find(touched_slots.begin(), touched_slots.end(), slot) == touched_slots.end()) {
      touched_slots.push_back(slot);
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
    BatchedTensor bt;
    bt.val = materialize_slot(slot);
    return bt;
  }

  BatchedTensor infer_slot(const std::shared_ptr<SlotDef>& slot, const Shape& s) {
    if (!slot->shape.has_value()) {
      slot->shape = s;
      inferred = true;
      uninit_slots.erase(slot.get());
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
    if (outer_graph_for_capture && g != outer_graph_for_capture) {
      ValueId outer_id =
          get_data_input_in(outer_graph_for_capture, *outer_data_cache_for_capture, name, td);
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
      throw RefuseError("nested / bilevel selection ('" +
                        (sv->label.empty() ? to_ascii(make_expr(sv->binder)) : sv->label) +
                        "') inside an outer expression is not supported in Stage 1 sel2metal");
    }
    return v;
  }

  BatchedTensor require_tensor(const LVal& raw, const std::string& ctx) {
    LVal v = coerce_value(raw);
    if (auto* bt = std::get_if<BatchedTensor>(&v.v)) return *bt;
    throw RefuseError("expected tensor value in " + ctx);
  }

  // ------------------------------------------------------------------ Environment & Definitions

  LEnvPtr make_root_env() {
    auto env = std::make_shared<LEnv>();
    const char* builtins[] = {
        "relu",    "tanh",   "exp",    "log",       "sqrt",     "sigmoid", "softplus",
        "abs",     "sin",    "cos",    "sign",      "sg",       "min",     "max",
        "clip",    "mod",    "floor",  "select",    "sum",      "prod",    "mean",
        "var",     "std",    "softmax","logsumexp", "H",        "xent",    "norm",
        "top",     "concat", "reshape","len",       "linspace", "logspace","zeros",
        "ones",    "data",   "map",    "flat",      "fst",      "snd",
    };
    for (const char* b : builtins) {
      env->vars[b] = std::make_shared<FnVal>(BuiltinFn{b});
    }
    // Constants; note: actual ValueIds are created lazily in active IRGraph via thunks
    env->thunks["pi"] = std::make_shared<ThunkEntry>(
        ThunkEntry{[this]() -> LVal { return make_scalar(3.14159265358979323846); }});
    env->thunks["inf"] = std::make_shared<ThunkEntry>(ThunkEntry{
        [this]() -> LVal { return make_scalar(std::numeric_limits<double>::infinity()); }});

    // Bind external data tensors via thunks so they materialize in whichever IRGraph reads them
    for (const auto& [k, td] : ext_data) {
      TensorData copy = td;
      std::string name = k;
      env->thunks[name] = std::make_shared<ThunkEntry>(ThunkEntry{[this, name, copy]() -> LVal {
        BatchedTensor bt;
        bt.val = get_data_input(name, copy);
        if (copy.shape.empty() && copy.values.size() == 1) {
          bt.scalar_const = copy.values[0];
        }
        bt.host_const = copy.values;
        return bt;
      }});
    }

    // Load prelude.sel
    auto prelude_stmts = parse_program(std::string(kPreludeSel));
    std::vector<SDef> pdefs;
    for (const auto& st : prelude_stmts) {
      if (auto* sd = std::get_if<SDef>(&st->v)) pdefs.push_back(*sd);
    }
    bind_defs(env, pdefs);
    return env;
  }

  LVal lookup(const LEnvPtr& env, const std::string& name) {
    LEnv* cur = env.get();
    while (cur) {
      auto vit = cur->vars.find(name);
      if (vit != cur->vars.end()) {
        if (auto* sr = std::get_if<SlotRefVal>(&vit->second.v)) return read_slot(sr->slot);
        return vit->second;
      }
      auto tit = cur->thunks.find(name);
      if (tit != cur->thunks.end()) {
        auto& th = *tit->second;
        if (th.plain_cached.has_value()) {
          return *th.plain_cached;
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
            std::holds_alternative<RangeVal>(computed.v) ||
            std::holds_alternative<SelectionVal>(computed.v)) {
          th.plain_cached = computed;
        }
        return computed;
      }
      cur = cur->parent.get();
    }
    throw RefuseError("unknown name '" + name + "'");
  }

  void bind_defs(const LEnvPtr& env, const std::vector<SDef>& defs) {
    // Group definitions by name in declaration order
    std::vector<std::string> order;
    std::unordered_map<std::string, std::vector<SDef>> groups;
    for (const auto& d : defs) {
      if (!groups.count(d.name)) order.push_back(d.name);
      groups[d.name].push_back(d);
    }

    for (const auto& name : order) {
      auto gdefs = groups[name];
      // Clear any shadowed var/thunk at this exact scope level
      env->vars.erase(name);
      env->thunks[name] =
          std::make_shared<ThunkEntry>(ThunkEntry{[this, gdefs, env]() -> LVal {
            if (gdefs.size() > 1) {
              return eval_recurrence(gdefs, env);
            }
            return eval_single_def(gdefs[0], env);
          }});
    }
  }

  void bind_module(const LEnvPtr& env, const SModule& m) {
    env->thunks.erase(m.name);
    env->vars[m.name] = std::make_shared<FnVal>(ModuleCtorFn{m, env});
  }

  LVal eval_where_block(const ExprPtr& body, const std::vector<SDef>& where, const LEnvPtr& env) {
    if (where.empty()) return eval(body, env);
    if (auto* lam = std::get_if<ELambda>(&body->v)) {
      // `(\x. e) where d` -> closure whose body carries `where`
      auto inner_env = env;
      return std::make_shared<FnVal>(
          ClosureFn{lam->params, std::nullopt,
                    make_where_wrapped_body(lam->body, where), inner_env, ""});
    }
    auto cenv = env->child();
    bind_defs(cenv, where);
    return eval(body, cenv);
  }

  // Since AST doesn't have an ELet node, we attach `where` via a synthetic 0-arg call or
  // handle `where` directly in `SDef`/`SModule`. For nested lambda + where (`\xs. y where y[i] = ...`),
  // we store a side-table mapping Expr* -> vector<SDef>!
  std::unordered_map<const Expr*, std::vector<SDef>> expr_where_map;

  ExprPtr make_where_wrapped_body(const ExprPtr& inner, const std::vector<SDef>& where) {
    if (where.empty()) return inner;
    // Clone top-level Expr so pointer identity is unique in expr_where_map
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
        LVal dom = eval(bi->domain, env);
        auto* rv = std::get_if<RangeVal>(&dom.v);
        if (!rv) {
          throw RefuseError("'" + ctx_name + "': index '" + bi->name + "' domain must be a..b");
        }
        if (rv->lo != 0) {
          throw RefuseError("'" + ctx_name + "': explicit definition range must start at 0");
        }
        fixed[bi->name] = {0, rv->hi + 1}; // inclusive a..b -> [0, hi+1)
      }
    }
  }

  struct GridEvalResult {
    bool poisoned = false;
    LVal poison_rep;
    std::vector<int> created_axes;
    std::vector<std::pair<int64_t, int64_t>> ranges;
    LVal body_val;
  };

  GridEvalResult eval_over_index_grid(
      const std::vector<std::string>& names,
      const std::unordered_map<std::string, std::pair<int64_t, int64_t>>& fixed,
      const ExprPtr& body, const LEnvPtr& env) {
    GridEvalResult res;
    // Step 1: Probe ranges on a scratch throwaway probe pass (still in current discovery/graph)
    std::unordered_map<std::string, std::shared_ptr<ProbeRecord>> probes;
    auto probe_env = env->child();
    for (const auto& nm : names) {
      auto rec = std::make_shared<ProbeRecord>();
      rec->name = nm;
      probes[nm] = rec;
      probe_env->vars[nm] = ProbeVal{rec, 0};
    }

    size_t saved_nodes = g->nodes.size();
    LVal rep = coerce_value(eval(body, probe_env));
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

    // Truncate dead probe SSA nodes (keeping any newly materialized Params/Inputs intact!)
    bool can_rewind = true;
    for (size_t idx = saved_nodes; idx < g->nodes.size(); ++idx) {
      if (g->nodes[idx].op == OpKind::Param || g->nodes[idx].op == OpKind::Input) {
        can_rewind = false;
        break;
      }
    }
    if (can_rewind) g->nodes.resize(saved_nodes);

    // Step 2: Create actual vectorized BatchAxis entries and evaluate body ONCE!
    auto vec_env = env->child();
    for (size_t k = 0; k < names.size(); ++k) {
      auto [lo, hi] = res.ranges[k];
      int64_t len = hi - lo;
      int ax_id = axes.create(names[k], len);
      res.created_axes.push_back(ax_id);

      std::vector<double> coords(static_cast<size_t>(len));
      for (int64_t j = 0; j < len; ++j) coords[static_cast<size_t>(j)] = static_cast<double>(lo + j);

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
    // Align so outer batch axes come first, followed by created_axes in declaration order!
    std::vector<int> outer_axes;
    for (int a : bt.batch_axes) {
      if (std::find(gr.created_axes.begin(), gr.created_axes.end(), a) == gr.created_axes.end()) {
        outer_axes.push_back(a);
      }
    }
    std::vector<int> target_axes = outer_axes;
    target_axes.insert(target_axes.end(), gr.created_axes.begin(), gr.created_axes.end());
    BatchedTensor aligned = align_batch_axes(*g, bt, target_axes, axes);

    // Strip created_axes from batch_axes so they become leading dimensions of item_shape!
    aligned.batch_axes = outer_axes;
    aligned.pure_axis_id = -1;
    aligned.scalar_const.reset();
    aligned.host_const.reset();
    return aligned;
  }

  // ------------------------------------------------------------------ Recurrences -> OpKind::Scan

  LVal eval_recurrence(const std::vector<SDef>& defs, const LEnvPtr& env) {
    const std::string& name = defs[0].name;
    std::vector<SDef> general;
    std::vector<SDef> bases;
    for (const auto& d : defs) {
      if (d.params.has_value()) {
        throw RefuseError("'" + name + "': parameterized recurrence is not supported");
      }
      if (!d.index.has_value() || d.index->size() != 1) {
        throw RefuseError("'" + name + "': recurrence equations take a single time index");
      }
      const auto& idx0 = (*d.index)[0];
      bool is_var = false;
      if (std::holds_alternative<BindIn>(idx0)) {
        is_var = true;
      } else if (auto* ep = std::get_if<ExprPtr>(&idx0)) {
        if (std::holds_alternative<EName>((*ep)->v)) is_var = true;
      }
      if (is_var) general.push_back(d);
      else bases.push_back(d);
    }
    if (general.size() != 1) {
      throw RefuseError("'" + name + "': recurrence needs one general equation " + name +
                        "[t] = ... plus base cases " + name + "[0] = ...");
    }

    const SDef& gdef = general[0];
    std::string t_var;
    std::optional<int64_t> explicit_T;
    if (auto* bi = std::get_if<BindIn>(&(*gdef.index)[0])) {
      t_var = bi->name;
      LVal dom = eval(bi->domain, env);
      auto* rv = std::get_if<RangeVal>(&dom.v);
      if (!rv || rv->lo != 0) {
        throw RefuseError("'" + name + "': recurrence explicit range must be 0..T");
      }
      explicit_T = rv->hi + 1;
    } else {
      t_var = std::get<EName>(std::get<ExprPtr>((*gdef.index)[0])->v).id;
    }

    ExprPtr body = make_where_wrapped_body(gdef.body, gdef.where);

    // Find lookback lag K
    std::vector<int64_t> lags;
    walk_expr(body, [&](const ExprPtr& sub) {
      if (auto* ix = std::get_if<EIndex>(&sub->v)) {
        if (auto* bn = std::get_if<EName>(&ix->base->v)) {
          if (bn->id == name && ix->args.size() == 1) {
            auto lg = lag_of_expr(ix->args[0], t_var);
            lags.push_back(lg.value_or(-1));
          }
        }
      }
    });
    if (lags.empty() || std::any_of(lags.begin(), lags.end(), [](int64_t k) { return k < 1; })) {
      throw RefuseError("'" + name + "': inside its own equation, " + name +
                        " may only be read at earlier steps (" + name + "[" + t_var + " - 1], ...)");
    }
    int64_t K = *std::max_element(lags.begin(), lags.end());
    if (opts.scan_lag_corrupt != 0) {
      // Handled when slicing carry below for T4 planted-bug check
    }

    std::map<int64_t, BatchedTensor> base_map;
    for (const auto& bd : bases) {
      auto* ep = std::get_if<ExprPtr>(&(*bd.index)[0]);
      auto* num = ep ? std::get_if<ENum>(&(*ep)->v) : nullptr;
      if (!num || !std::all_of(num->text.begin(), num->text.end(), ::isdigit)) {
        throw RefuseError("'" + name + "': base cases must be non-negative integer literals like " +
                          name + "[0] = ...");
      }
      int64_t k = std::stoll(num->text);
      if (base_map.count(k)) {
        throw RefuseError("'" + name + "[" + std::to_string(k) + "]' is defined twice");
      }
      LVal bv = coerce_value(eval(make_where_wrapped_body(bd.body, bd.where), env));
      if (is_poison(bv) || is_uninit(bv)) return PoisonVal{};
      BatchedTensor bt = require_tensor(bv, "base case of '" + name + "'");
      if (!bt.batch_axes.empty()) {
        throw RefuseError("'" + name + "': batched recurrence base case is not supported");
      }
      base_map[k] = bt;
    }

    for (int64_t k = 0; k < K; ++k) {
      if (!base_map.count(k)) {
        throw RefuseError("'" + name + "' looks back " + std::to_string(K) +
                          " step(s) and is missing base case " + name + "[" + std::to_string(k) +
                          "]");
      }
    }

    Shape item_shape = base_map[0].item_shape(*g);
    for (int64_t k = 1; k < K; ++k) {
      Shape sk = base_map[k].item_shape(*g);
      item_shape = broadcast_item_shapes(item_shape, sk);
    }
    for (int64_t k = 0; k < K; ++k) {
      base_map[k] = broadcast_item_to(*g, base_map[k], item_shape, axes);
    }
    int64_t D_carry = shape_numel(item_shape);

    // Probe sequence length T
    auto probe_rec = std::make_shared<ProbeRecord>();
    probe_rec->name = t_var;
    auto probe_env = env->child();
    probe_env->vars[t_var] = ProbeVal{probe_rec, 0};
    probe_env->vars[name] = RecViewVal{name, t_var, K, item_shape, -1};
    LVal probe_rep = coerce_value(eval(body, probe_env));
    if (is_poison(probe_rep) || is_uninit(probe_rep)) return PoisonVal{};

    int64_t T = 0;
    if (explicit_T.has_value()) {
      if (probe_rec->hi.has_value() && *explicit_T > *probe_rec->hi) {
        throw RefuseError("'" + name + "' explicit range exceeds indexed sequence length");
      }
      T = *explicit_T;
    } else if (probe_rec->hi.has_value()) {
      T = *probe_rec->hi;
    } else {
      throw RefuseError("cannot infer total length of recurrence '" + name +
                        "'; give an explicit range " + name + "[" + t_var + ": 0..T] = ...");
    }

    if (T <= K) {
      // Only base cases needed!
      std::vector<ValueId> rows;
      for (int64_t k = 0; k < T; ++k) {
        rows.push_back(ir_reshape(*g, base_map[k].val, {1, D_carry}));
      }
      ValueId cat = ir_concat(*g, rows, 0);
      Shape full_s = {T};
      full_s.insert(full_s.end(), item_shape.begin(), item_shape.end());
      BatchedTensor out;
      out.val = ir_reshape(*g, cat, full_s);
      return out;
    }

    const int64_t S = T - K;

    // Build init_window: [K, D_carry] in outer graph
    std::vector<ValueId> init_rows;
    for (int64_t k = 0; k < K; ++k) {
      init_rows.push_back(ir_reshape(*g, base_map[k].val, {1, D_carry}));
    }
    ValueId init_window = ir_concat(*g, init_rows, 0);

    // Build ScanSubgraph: pass scalar tick index `t_seq = [K, ..., T-1]` via `seq_in[0]`
    // and capture referenced outer tensors via `cap_in`. Time-indexed reads `arr[f(t)]`
    // lower to `Gather(cap_arr, f(t), axis=0)`, whose VJP emits `ScatterAdd` summed across
    // steps by `ScanBwd`.
    IRGraph* outer_g = g;
    AxisRegistry saved_axes = axes;
    auto saved_data_cache = data_input_cache;
    auto saved_slot_cache = slot_param_cache;

    auto sub = std::make_shared<ScanSubgraph>();
    sub->graph = std::make_shared<IRGraph>();

    // Switch active graph to sub->graph and intercept outer tensor reads via a bridge map!
    g = sub->graph.get();
    axes.axes.clear();
    data_input_cache.clear();
    slot_param_cache.clear();

    IRNode carry_node;
    carry_node.op = OpKind::Input;
    carry_node.name = "__scan_carry_in";
    carry_node.shape = {K, D_carry};
    sub->carry_in = g->add_node(std::move(carry_node));

    // Single per-tick sequence input: scalar time index `t` in [K .. T-1]
    IRNode t_in_node;
    t_in_node.op = OpKind::Input;
    t_in_node.name = "__scan_t_in";
    t_in_node.shape = {};
    ValueId sub_t_id = g->add_node(std::move(t_in_node));
    sub->seq_in.push_back(sub_t_id);

    std::vector<ValueId> outer_cap_ids;
    std::unordered_map<ValueId, ValueId> outer_to_sub_cap;

    auto step_env = env->child();
    BatchedTensor t_bt;
    t_bt.val = sub_t_id;
    step_env->vars[t_var] = t_bt;
    step_env->vars[name] = RecViewVal{name, t_var, K, item_shape, sub->carry_in};

    auto prev_capture_hook = outer_graph_for_capture;
    auto prev_data_ptr = outer_data_cache_for_capture;
    auto prev_slot_ptr = outer_slot_cache_for_capture;
    auto prev_scan_root = scan_root_env;
    auto prev_capture_fn = capture_outer_value;

    outer_graph_for_capture = outer_g;
    outer_data_cache_for_capture = &saved_data_cache;
    outer_slot_cache_for_capture = &saved_slot_cache;
    scan_root_env = step_env.get();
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

    auto restore_outer = [&]() {
      g = outer_g;
      axes = saved_axes;
      data_input_cache = saved_data_cache;
      slot_param_cache = saved_slot_cache;
      outer_graph_for_capture = prev_capture_hook;
      outer_data_cache_for_capture = prev_data_ptr;
      outer_slot_cache_for_capture = prev_slot_ptr;
      scan_root_env = prev_scan_root;
      capture_outer_value = prev_capture_fn;
    };

    LVal step_res;
    try {
      step_res = coerce_value(eval(body, step_env));
    } catch (...) {
      restore_outer();
      throw;
    }

    if (is_poison(step_res) || is_uninit(step_res)) {
      restore_outer();
      return PoisonVal{};
    }

    BatchedTensor step_bt = require_tensor(step_res, "recurrence body '" + name + "'");
    if (!step_bt.batch_axes.empty()) {
      restore_outer();
      throw RefuseError("recurrence '" + name + "' step body returned leaked batch axes");
    }
    step_bt = broadcast_item_to(*g, step_bt, item_shape, axes);
    sub->step_out = ir_reshape(*g, step_bt.val, {D_carry});
    sub->graph->outputs = {sub->step_out};

    restore_outer();

    // Build `t_seq = [K, K+1, ..., T-1]` of shape `[S]` in outer_g
    std::vector<double> t_vals(static_cast<size_t>(S));
    for (int64_t s = 0; s < S; ++s) t_vals[static_cast<size_t>(s)] = static_cast<double>(K + s);
    ValueId t_seq_id = g->add_const({S}, std::move(t_vals));

    IRNode scan_node;
    scan_node.op = OpKind::Scan;
    scan_node.shape = {S, D_carry};
    scan_node.inputs.push_back(init_window);
    scan_node.inputs.push_back(t_seq_id);
    for (ValueId cap_id : outer_cap_ids) scan_node.inputs.push_back(cap_id);
    scan_node.scan_steps = S;
    scan_node.scan_lag = K;
    scan_node.scan_carry_dim = D_carry;
    scan_node.scan_num_seqs = 1;
    scan_node.scan_num_caps = static_cast<int>(outer_cap_ids.size());
    scan_node.scan_sub = sub;
    ValueId ys_id = g->add_node(std::move(scan_node));

    ValueId full_2d = ir_concat(*g, {init_window, ys_id}, 0);
    Shape full_shape = {T};
    full_shape.insert(full_shape.end(), item_shape.begin(), item_shape.end());
    BatchedTensor out;
    out.val = ir_reshape(*g, full_2d, full_shape);
    return out;
  }

  // Capture hooks when building ScanSubgraph
  IRGraph* outer_graph_for_capture = nullptr;
  std::unordered_map<std::string, ValueId>* outer_data_cache_for_capture = nullptr;
  std::unordered_map<SlotDef*, ValueId>* outer_slot_cache_for_capture = nullptr;
  const LEnv* scan_root_env = nullptr;
  std::function<ValueId(ValueId)> capture_outer_value;

  bool is_inside_scan_env(const LEnv* env_ptr) const {
    const LEnv* cur = env_ptr;
    while (cur) {
      if (cur == scan_root_env) return true;
      cur = cur->parent.get();
    }
    return false;
  }

  // ------------------------------------------------------------------ Tensor Operations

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
    // 1D . 1D -> inner product
    if (sf.size() == 1 && sx.size() == 1) {
      return contract_tensors(f, x);
    }
    // 2D [M, K] applied to 1D [K]
    if (sf.size() == 2 && sx.size() == 1) {
      int64_t M = sf[0], K = sf[1];
      if (f.batch_axes.empty()) {
        if (x.batch_axes.empty()) {
          ValueId x2 = ir_reshape(*g, x.val, {K, 1});
          ValueId y2 = ir_matmul(*g, f.val, x2);
          BatchedTensor out;
          out.val = ir_reshape(*g, y2, {M});
          return out;
        } else {
          int64_t nb = 1;
          Shape out_s;
          for (int a : x.batch_axes) {
            int64_t d = axes.size(a);
            nb *= d;
            out_s.push_back(d);
          }
          out_s.push_back(M);
          ValueId x2 = ir_reshape(*g, x.val, {nb, K});
          ValueId ft = ir_permute(*g, f.val, {1, 0});
          ValueId y2 = ir_matmul(*g, x2, ft);
          BatchedTensor out;
          out.val = ir_reshape(*g, y2, out_s);
          out.batch_axes = x.batch_axes;
          return out;
        }
      } else {
        std::vector<int> ub = union_batch_axes(f.batch_axes, x.batch_axes);
        BatchedTensor fa = align_batch_axes(*g, f, ub, axes);
        BatchedTensor xa = align_batch_axes(*g, x, ub, axes);
        int64_t S = 1;
        Shape out_s;
        for (int a : ub) {
          int64_t d = axes.size(a);
          S *= d;
          out_s.push_back(d);
        }
        out_s.push_back(M);
        ValueId f3 = ir_reshape(*g, fa.val, {S, M, K});
        ValueId x3 = ir_reshape(*g, xa.val, {S, K, 1});
        ValueId y3 = ir_bmm(*g, f3, x3);
        BatchedTensor out;
        out.val = ir_reshape(*g, y3, out_s);
        out.batch_axes = ub;
        return out;
      }
    }
    // 2D [M, K] applied to 2D [K, N]
    if (sf.size() == 2 && sx.size() == 2) {
      int64_t M = sf[0], K = sf[1], N = sx[1];
      if (f.batch_axes.empty() && x.batch_axes.empty()) {
        BatchedTensor out;
        out.val = ir_matmul(*g, f.val, x.val);
        return out;
      }
      std::vector<int> ub = union_batch_axes(f.batch_axes, x.batch_axes);
      BatchedTensor fa = align_batch_axes(*g, f, ub, axes);
      BatchedTensor xa = align_batch_axes(*g, x, ub, axes);
      int64_t S = 1;
      Shape out_s;
      for (int a : ub) {
        int64_t d = axes.size(a);
        S *= d;
        out_s.push_back(d);
      }
      out_s.push_back(M);
      out_s.push_back(N);
      ValueId f3 = ir_reshape(*g, fa.val, {S, M, K});
      ValueId x3 = ir_reshape(*g, xa.val, {S, K, N});
      ValueId y3 = ir_bmm(*g, f3, x3);
      BatchedTensor out;
      out.val = ir_reshape(*g, y3, out_s);
      out.batch_axes = ub;
      return out;
    }

    throw RefuseError("higher-rank tensor contraction " + format_shape(sf) + " @ " +
                      format_shape(sx) + " is not supported");
  }

  BatchedTensor contract_tensors(const BatchedTensor& a, const BatchedTensor& b) {
    Shape sa = a.item_shape(*g);
    Shape sb = b.item_shape(*g);
    if (sa.empty() || sb.empty()) return arith_tensors("*", a, b);
    if (sa != sb) return apply_tensors(a, b);

    int64_t K = shape_numel(sa);
    // Partition batch axes into B_shared, B_a_only, B_b_only -> MatMul or BatchedMatMul!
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
      ValueId b2 = ir_permute(*g, ir_reshape(*g, bb.val, {N, K}), {1, 0}); // [K, N]
      out_id = ir_reshape(*g, ir_matmul(*g, a2, b2), out_s);
    } else {
      ValueId a3 = ir_reshape(*g, aa.val, {S, M, K});
      ValueId b3 = ir_permute(*g, ir_reshape(*g, bb.val, {S, N, K}), {0, 2, 1}); // [S, K, N]
      out_id = ir_reshape(*g, ir_bmm(*g, a3, b3), out_s);
    }

    BatchedTensor out;
    out.val = out_id;
    out.batch_axes = b_shared;
    out.batch_axes.insert(out.batch_axes.end(), b_a.begin(), b_a.end());
    out.batch_axes.insert(out.batch_axes.end(), b_b.begin(), b_b.end());
    return out;
  }

  // Fused contraction over a batch axis `contract_ax`: `sum_{contract_ax} (u * v)`
  // Used by both Einstein `+[j] A[i, j] B[j, k]` and discrete expectation `E[j ~ probs] V[j]`!
  std::optional<BatchedTensor> try_contract_over_axis(const BatchedTensor& u,
                                                      const BatchedTensor& v, int contract_ax) {
    bool u_has = std::find(u.batch_axes.begin(), u.batch_axes.end(), contract_ax) !=
                 u.batch_axes.end();
    bool v_has = std::find(v.batch_axes.begin(), v.batch_axes.end(), contract_ax) !=
                 v.batch_axes.end();
    if (!u_has || !v_has) return std::nullopt;

    Shape iu = u.item_shape(*g);
    Shape iv = v.item_shape(*g);
    if (!iu.empty() && !iv.empty()) return std::nullopt;

    // Ensure `u` is the scalar-item side (`iu.empty()`), swapping if needed
    if (!iu.empty()) return try_contract_over_axis(v, u, contract_ax);

    int64_t K = axes.size(contract_ax);
    std::vector<int> b_shared, b_u, b_v;
    for (int ax : u.batch_axes) {
      if (ax == contract_ax) continue;
      if (std::find(v.batch_axes.begin(), v.batch_axes.end(), ax) != v.batch_axes.end()) {
        b_shared.push_back(ax);
      } else {
        b_u.push_back(ax);
      }
    }
    for (int ax : v.batch_axes) {
      if (ax == contract_ax) continue;
      if (std::find(b_shared.begin(), b_shared.end(), ax) == b_shared.end()) {
        b_v.push_back(ax);
      }
    }

    std::vector<int> ord_u = b_shared;
    ord_u.insert(ord_u.end(), b_u.begin(), b_u.end());
    ord_u.push_back(contract_ax);

    std::vector<int> ord_v = b_shared;
    ord_v.push_back(contract_ax);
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

  BatchedTensor arith_tensors(const std::string& op, const BatchedTensor& a,
                              const BatchedTensor& b) {
    if (op == ".") return contract_tensors(a, b);

    // Preserve pure_axis_offset for `i + c` / `i - c`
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

    // Constant scalar folding
    std::optional<double> sc;
    if (a.scalar_const.has_value() && b.scalar_const.has_value() && a.batch_axes.empty() &&
        b.batch_axes.empty()) {
      double va = *a.scalar_const, vb = *b.scalar_const;
      if (op == "+") sc = va + vb;
      else if (op == "-") sc = va - vb;
      else if (op == "*") sc = va * vb;
      else if (op == "/") sc = va / vb;
      else if (op == "^" || op == "**") sc = std::pow(va, vb);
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
    // Handle Probe arithmetic (e.g. `t - 1`, `i + 1`)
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

  LVal apply_fn_or_tensor(const LVal& raw_f, const LVal& raw_x) {
    // Probe multiplication inside index expressions (e.g. `2 j`)
    if (is_probe(raw_f) || is_probe(raw_x)) {
      return eval_arith("*", raw_f, raw_x);
    }
    if (auto* fn_ptr = std::get_if<std::shared_ptr<FnVal>>(&raw_f.v)) {
      const FnVal& fn = **fn_ptr;
      // Higher-order `map f`, `dx f`, `dy f` vs composition `f g`
      if (auto* x_fn = std::get_if<std::shared_ptr<FnVal>>(&raw_x.v)) {
        if (auto* bf = std::get_if<BuiltinFn>(&fn.v)) {
          if (bf->name == "map") return call_fn(*fn_ptr, {raw_x});
        }
        if (auto* cf = std::get_if<ClosureFn>(&fn.v)) {
          if (cf->name == "dx" || cf->name == "dy" || cf->name == "lap" || cf->name == "lap3" ||
              cf->name == "div" || cf->name == "curl") {
            return call_fn(*fn_ptr, {raw_x});
          }
        }
        // Function composition: `(f g)(z) = f(g(z))` -> `g >> f`
        return std::make_shared<FnVal>(ComposeFn{{*x_fn, *fn_ptr}});
      }
      if (auto* tup = std::get_if<TupleVal>(&raw_x.v)) {
        return call_fn(*fn_ptr, tup->items);
      }
      return call_fn(*fn_ptr, {raw_x});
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

  LVal call_fn(const std::shared_ptr<FnVal>& fn_ptr, const std::vector<LVal>& args) {
    return std::visit(
        [&](const auto& fn) -> LVal {
          using T = std::decay_t<decltype(fn)>;
          if constexpr (std::is_same_v<T, BuiltinFn>) {
            return call_builtin(fn.name, args);
          } else if constexpr (std::is_same_v<T, ClosureFn>) {
            if (args.size() != fn.params.size()) {
              throw RefuseError("function '" + (fn.name.empty() ? "<lambda>" : fn.name) +
                                "' expects " + std::to_string(fn.params.size()) + " arg(s), got " +
                                std::to_string(args.size()));
            }
            auto cenv = fn.env->child();
            for (size_t i = 0; i < args.size(); ++i) {
              cenv->vars[fn.params[i]] = args[i];
            }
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
            auto cenv = fn.stmt.params.empty() ? fn.env->child() : fn.env->child();
            for (size_t i = 0; i < args.size(); ++i) {
              cenv->vars[fn.stmt.params[i]] = coerce_value(args[i]);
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
            return call_fn(fn.inner, args);
          } else if constexpr (std::is_same_v<T, ComposeFn>) {
            if (fn.parts.empty()) throw RefuseError("empty ComposeFn");
            LVal cur = call_fn(fn.parts[0], args);
            for (size_t i = 1; i < fn.parts.size(); ++i) {
              if (auto* tup = std::get_if<TupleVal>(&cur.v)) {
                cur = call_fn(fn.parts[i], tup->items);
              } else {
                cur = call_fn(fn.parts[i], {cur});
              }
            }
            return cur;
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
            // Differentiate fn.inner(z) w.r.t. fresh node z, works for batched xbt too because
            // f is pointwise across xbt.batch_axes: d/dz sum(f(z)) = f'(z)!
            IRNode zn;
            zn.op = OpKind::Reshape;
            zn.shape = g->node(xbt.val).shape;
            zn.inputs = {xbt.val};
            ValueId z_id = g->add_node(std::move(zn));
            BatchedTensor z_bt = xbt;
            z_bt.val = z_id;
            z_bt.scalar_const.reset();
            LVal yv = coerce_value(call_fn(fn.inner, {z_bt}));
            if (is_poison(yv) || is_uninit(yv)) return PoisonVal{};
            BatchedTensor ybt = require_tensor(yv, "f'(x) output");
            ybt = align_batch_axes(*g, ybt, xbt.batch_axes, axes);
            if (!ybt.item_shape(*g).empty()) {
              throw RefuseError("f'(x) requires a scalar-valued function");
            }
            ValueId seed = ir_ones(*g, g->node(ybt.val).shape);
            auto grads = build_vjp(*g, ybt.val, seed, {z_id}, opts.vjp_sign_scale);
            BatchedTensor dbt;
            dbt.val = grads[0];
            dbt.batch_axes = xbt.batch_axes;
            return dbt;
          }
        },
        fn_ptr->v);
  }

  LVal call_builtin(const std::string& name, const std::vector<LVal>& raw_args) {
    if (name == "map") {
      if (raw_args.size() != 1) throw RefuseError("map(f) takes 1 function argument");
      auto* fn = std::get_if<std::shared_ptr<FnVal>>(&raw_args[0].v);
      if (!fn) throw RefuseError("map(f): argument must be a function");
      return std::make_shared<FnVal>(MappedFn{*fn});
    }
    if (name == "fst" || name == "snd") {
      if (raw_args.size() != 1) throw RefuseError(name + " takes 1 tuple argument");
      auto* tup = std::get_if<TupleVal>(&raw_args[0].v);
      if (!tup || tup->items.size() < 2) throw RefuseError(name + " requires a tuple of >= 2 items");
      return name == "fst" ? tup->items[0] : tup->items[1];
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
        if (bt.host_const.has_value()) {
          td.values = *bt.host_const;
        } else {
          throw RefuseError("data(...) requires external input or constant tensors");
        }
        ds.columns.push_back(std::move(td));
      }
      return ds;
    }

    if (name == "mod" && !raw_args.empty() &&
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

    // Shape-preserving elementwise builtins propagate UninitVal during discovery
    static const std::set<std::string> elem_names = {
        "relu", "tanh", "exp", "log", "sqrt", "sigmoid", "softplus", "abs", "sin", "cos", "sign",
        "sg",
    };
    if (args.size() == 1 && elem_names.count(name) && is_uninit(args[0])) {
      if (name == "relu" || name == "abs" || name == "sign") non_smooth_seen = true;
      return args[0];
    }
    for (const auto& a : args) {
      if (is_uninit(a)) return PoisonVal{};
    }

    if (args.size() == 1 && elem_names.count(name)) {
      BatchedTensor x = require_tensor(args[0], name);
      if (name == "relu" || name == "abs" || name == "sign") non_smooth_seen = true;
      if (x.scalar_const.has_value() && x.batch_axes.empty()) {
        double v = *x.scalar_const;
        if (name == "sqrt") return make_scalar(std::sqrt(v));
        if (name == "exp") return make_scalar(std::exp(v));
        if (name == "log") return make_scalar(std::log(v));
        if (name == "sin") return make_scalar(std::sin(v));
        if (name == "cos") return make_scalar(std::cos(v));
        if (name == "tanh") return make_scalar(std::tanh(v));
        if (name == "abs") return make_scalar(std::abs(v));
        if (name == "relu") return make_scalar(std::max(0.0, v));
      }
      OpKind op = OpKind::Relu;
      if (name == "relu") op = OpKind::Relu;
      else if (name == "tanh") op = OpKind::Tanh;
      else if (name == "exp") op = OpKind::Exp;
      else if (name == "log") op = OpKind::Log;
      else if (name == "sqrt") op = OpKind::Sqrt;
      else if (name == "sigmoid") op = OpKind::Sigmoid;
      else if (name == "softplus") op = OpKind::Softplus;
      else if (name == "abs") op = OpKind::Abs;
      else if (name == "sin") op = OpKind::Sin;
      else if (name == "cos") op = OpKind::Cos;
      else if (name == "sign") op = OpKind::Sign;
      else if (name == "sg") op = OpKind::StopGrad;
      BatchedTensor out;
      out.val = ir_unary(*g, op, x.val);
      out.batch_axes = x.batch_axes;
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
      std::vector<int> ub = union_batch_axes(union_batch_axes(c.batch_axes, a.batch_axes),
                                             b.batch_axes);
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

    if (name == "softmax" || name == "logsumexp") {
      if (args.size() != 1) throw RefuseError(name + "(x) takes 1 argument");
      BatchedTensor x = require_tensor(args[0], name);
      Shape is = x.item_shape(*g);
      if (is.empty()) throw RefuseError(name + "(x) requires rank >= 1");
      int last_ax = static_cast<int>(g->node(x.val).shape.size()) - 1;
      BatchedTensor out;
      out.val = (name == "softmax") ? ir_softmax(*g, x.val, last_ax)
                                    : ir_reduce(*g, OpKind::ReduceLse, x.val, last_ax, false);
      out.batch_axes = x.batch_axes;
      return out;
    }

    if (name == "norm") {
      // LayerNorm along last item axis: (x - mu) / sqrt(var + 1e-5)
      if (args.size() != 1) throw RefuseError("norm(x) takes 1 argument");
      BatchedTensor x = require_tensor(args[0], "norm");
      Shape is = x.item_shape(*g);
      if (is.empty()) throw RefuseError("norm(x) requires rank >= 1");
      const Shape& fs = g->node(x.val).shape;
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
      std::vector<int> ub = union_batch_axes(logits.batch_axes, label.batch_axes);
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
      BatchedTensor ba = require_tensor(args[0], name);
      BatchedTensor bb = require_tensor(args[1], name);
      BatchedTensor bn = require_tensor(args[2], name);
      if (!ba.scalar_const || !bb.scalar_const || !bn.scalar_const) {
        throw RefuseError(name + "(a, b, n) requires compile-time scalar bounds");
      }
      double lo = *ba.scalar_const, hi = *bb.scalar_const;
      int64_t n = static_cast<int64_t>(std::llround(*bn.scalar_const));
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
        if (!bt.scalar_const) throw RefuseError(name + " requires constant dimensions");
        s.push_back(static_cast<int64_t>(std::llround(*bt.scalar_const)));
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
      const Shape& fs = g->node(p.val).shape;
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

    throw RefuseError("builtin '" + name + "' is not supported in Stage 1 sel2metal");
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

  LVal eval_inner(const ExprPtr& expr, const LEnvPtr& env) {
    return std::visit(
        [&](const auto& node) -> LVal {
          using T = std::decay_t<decltype(node)>;
          if constexpr (std::is_same_v<T, EName>) {
            if (outer_graph_for_capture && g != outer_graph_for_capture) {
              // Check which LEnv frame owns `node.id`: if it is a `vars` binding outside
              // `scan_root_env`, its ValueId lives in `outer_graph_for_capture`!
              const LEnv* cur = env.get();
              while (cur) {
                auto vit = cur->vars.find(node.id);
                if (vit != cur->vars.end()) {
                  if (!is_inside_scan_env(cur)) {
                    if (auto* bt = std::get_if<BatchedTensor>(&vit->second.v)) {
                      BatchedTensor cap = *bt;
                      cap.val = capture_outer_value(bt->val);
                      return cap;
                    }
                  }
                  break;
                }
                if (cur->thunks.count(node.id)) break;
                cur = cur->parent.get();
              }
            }
            return lookup(env, node.id);
          } else if constexpr (std::is_same_v<T, EParam>) {
            if (!env->has(node.name)) {
              throw RefuseError("?" + node.name +
                                " is a decision variable and must appear inside a selection (@ ...)");
            }
            return lookup(env, node.name);
          } else if constexpr (std::is_same_v<T, ENum>) {
            return make_scalar(std::stod(node.text));
          } else if constexpr (std::is_same_v<T, EStr>) {
            throw RefuseError("string file loaders (\"" + node.value +
                              "\") are not supported in zero-Python sel2metal; pass tensors via "
                              "--data .npz");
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
              if (items[i].item_shape(*g) != common_item) {
                throw RefuseError("vector literal items do not share a common shape");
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
              // Safe Euclidean norm: sqrt(where(s > 0, s, 1)), masked by s > 0
              BatchedTensor sq = arith_tensors("*", x, x);
              BatchedTensor s = require_tensor(call_builtin("sum", {sq}), "||x||");
              const Shape& fs = g->node(s.val).shape;
              ValueId zero = ir_zeros(*g, fs);
              ValueId one = ir_ones(*g, fs);
              ValueId pos = ir_binary(*g, OpKind::CmpLt, zero, s.val);
              ValueId safe_s = ir_where(*g, pos, s.val, one);
              BatchedTensor out;
              out.val = ir_where(*g, pos, ir_unary(*g, OpKind::Sqrt, safe_s), zero);
              out.batch_axes = s.batch_axes;
              return out;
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
            LVal v = coerce_value(eval(node.expr, env));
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
            return apply_fn_or_tensor(eval(node.fn, env), eval(node.arg, env));
          } else if constexpr (std::is_same_v<T, ECall>) {
            LVal f = eval(node.fn, env);
            std::vector<LVal> args;
            for (const auto& a : node.args) args.push_back(eval(a, env));
            auto* fn_ptr = std::get_if<std::shared_ptr<FnVal>>(&f.v);
            if (!fn_ptr) {
              throw RefuseError("'" + to_ascii(node.fn) + "' is not callable");
            }
            return call_fn(*fn_ptr, args);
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

  LVal eval_binop(const EBinOp& node, const LEnvPtr& env) {
    // Fast exact ||x||^2 without sqrt!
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
      if (auto* ca = std::get_if<ComposeFn>(&(*fa)->v)) parts.insert(parts.end(), ca->parts.begin(), ca->parts.end());
      else parts.push_back(*fa);
      if (auto* cb = std::get_if<ComposeFn>(&(*fb)->v)) parts.insert(parts.end(), cb->parts.begin(), cb->parts.end());
      else parts.push_back(*fb);
      return std::make_shared<FnVal>(ComposeFn{std::move(parts)});
    }

    if (node.op == "..") {
      int64_t lo = eval_int_const(node.left, env);
      int64_t hi = eval_int_const(node.right, env);
      return RangeVal{lo, hi};
    }

    LVal left = eval(node.left, env);
    if ((node.op == "**" || node.op == "^") && std::holds_alternative<std::shared_ptr<FnVal>>(left.v)) {
      int64_t n = eval_int_const(node.right, env);
      if (n < 1) throw RefuseError("function power requires n >= 1");
      auto f0 = std::get<std::shared_ptr<FnVal>>(left.v);
      std::vector<std::shared_ptr<FnVal>> parts = {f0};
      for (int64_t k = 1; k < n; ++k) {
        if (node.op == "**") {
          parts.push_back(std::get<std::shared_ptr<FnVal>>(eval(node.left, env).v));
        } else {
          parts.push_back(f0);
        }
      }
      return std::make_shared<FnVal>(ComposeFn{std::move(parts)});
    }

    LVal right = eval(node.right, env);
    return eval_arith(node.op, left, right);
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
        // Probe mode: return dummy zeros of item_shape
        return make_const_tensor(rv->item_shape,
                                 std::vector<double>(static_cast<size_t>(shape_numel(rv->item_shape)),
                                                     0.0));
      }
      int64_t k = *lg;
      int64_t row = rv->max_lag - k;
      if (opts.scan_lag_corrupt != 0 && rv->max_lag >= 2) {
        row = (row + 1) % rv->max_lag;
      } else if (opts.scan_lag_corrupt != 0) {
        // Planted bug T4: zero out carry dependency!
        BatchedTensor z;
        z.val = ir_zeros(*g, rv->item_shape);
        return z;
      }
      ValueId sl = ir_slice(*g, rv->carry_in, 0, row, row + 1);
      BatchedTensor out;
      out.val = ir_reshape(*g, sl, rv->item_shape);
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

    // Apply indices sequentially from left to right!
    // Each scalar index consumes 1 item axis (moving it to batch_axes or dropping it),
    // while `:` or `a..b` keeps 1 item axis (`item_pos` advances by 1).
    int item_pos = 0;
    for (size_t k = 0; k < node.args.size(); ++k) {
      Shape cur_is = cur.item_shape(*g);
      int64_t axis_len = cur_is[static_cast<size_t>(item_pos)];
      int ir_ax = static_cast<int>(cur.batch_axes.size()) + item_pos;

      if (std::holds_alternative<EAll>(node.args[k]->v)) {
        item_pos++;
        continue;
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
          throw RefuseError("slice " + std::to_string(rng->lo) + ".." + std::to_string(rng->hi) +
                            " out of bounds for axis length " + std::to_string(axis_len));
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

      // Case 1: Constant integer scalar index `A[0]`, `u(x)[1]`
      if (ibt.batch_axes.empty() && ibt.item_shape(*g).empty() && ibt.scalar_const.has_value()) {
        int64_t idx = static_cast<int64_t>(std::llround(*ibt.scalar_const));
        if (idx < 0) idx += axis_len;
        if (idx < 0 || idx >= axis_len) {
          throw RefuseError("index " + std::to_string(idx) + " out of bounds for axis length " +
                            std::to_string(axis_len));
        }
        ValueId sl = ir_slice(*g, cur.val, ir_ax, idx, idx + 1);
        Shape ns = g->node(cur.val).shape;
        ns.erase(ns.begin() + ir_ax);
        cur.val = ir_reshape(*g, sl, ns);
        cur.scalar_const.reset();
        cur.host_const.reset();
        continue;
      }

      // Case 2: Zero-copy batch-axis view! `X[i]` where `i` is a pure batch axis (offset == 0),
      // `axis_len == axes.size(a_i)`, `item_pos == 0`, and `cur` does not yet carry `a_i`!
      if (ibt.pure_axis_id >= 0 && ibt.pure_axis_offset == 0 && item_pos == 0 &&
          axes.size(ibt.pure_axis_id) == axis_len &&
          std::find(cur.batch_axes.begin(), cur.batch_axes.end(), ibt.pure_axis_id) ==
              cur.batch_axes.end()) {
        cur.batch_axes.push_back(ibt.pure_axis_id);
        cur.scalar_const.reset();
        cur.host_const.reset();
        continue;
      }

      // Case 3: Unbatched lookup table (`Em[x]` or `A[idx]`) where `cur.batch_axes` is empty!
      if (cur.batch_axes.empty()) {
        ValueId gathered = ir_gather(*g, cur.val, ibt.val, item_pos);
        // `gathered` has shape: cur_is[0..item_pos-1] + ibt.batch_axes + ibt.item_shape + cur_is[item_pos+1..]
        // If `item_pos > 0`, permute `ibt.batch_axes` to the front!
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

      // Case 4: Both `cur` AND `ibt` are batched (e.g., diagonal `A[i, i]` or `pi(s)[a]`)!
      // Use OneHot contraction along `ir_ax`!
      if (!ibt.item_shape(*g).empty()) {
        throw RefuseError("batched multi-dimensional tensor indexing is not supported");
      }
      std::vector<int> ub = union_batch_axes(cur.batch_axes, ibt.batch_axes);
      cur = align_batch_axes(*g, cur, ub, axes);
      ibt = align_batch_axes(*g, ibt, ub, axes);
      ir_ax = static_cast<int>(ub.size()) + item_pos;

      ValueId oh = ir_one_hot(*g, ibt.val, axis_len); // shape: [ub..., axis_len]
      // Reshape `oh` to match `cur.val` with `axis_len` at `ir_ax` and `1` on other item dims
      const Shape& cs = g->node(cur.val).shape;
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
        LVal dom = eval(bi->domain, env);
        auto* rv = std::get_if<RangeVal>(&dom.v);
        if (!rv) throw RefuseError("index '" + bi->name + "' domain must be a..b");
        fixed[bi->name] = {rv->lo, rv->hi + 1};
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

    // Check for Einstein / MatMul contraction fusion: `+[j] (lhs * rhs)` or `+[j] (lhs rhs)`!
    if (node.kind == "sum" && names.size() == 1) {
      const Expr* lhs_e = nullptr;
      const Expr* rhs_e = nullptr;
      ExprPtr lhs_ptr, rhs_ptr;
      if (auto* bo = std::get_if<EBinOp>(&node.body->v)) {
        if (bo->op == "*") {
          lhs_ptr = bo->left;
          rhs_ptr = bo->right;
          lhs_e = lhs_ptr.get();
          rhs_e = rhs_ptr.get();
        }
      } else if (auto* ap = std::get_if<EApp>(&node.body->v)) {
        lhs_ptr = ap->fn;
        rhs_ptr = ap->arg;
        lhs_e = lhs_ptr.get();
        rhs_e = rhs_ptr.get();
      }
      if (lhs_e && rhs_e) {
        // Probe full body first so range of `names[0]` is determined cleanly
        std::unordered_map<std::string, std::shared_ptr<ProbeRecord>> pr;
        auto penv = env->child();
        auto rec = std::make_shared<ProbeRecord>();
        rec->name = names[0];
        penv->vars[names[0]] = ProbeVal{rec, 0};
        size_t saved = g->nodes.size();
        LVal rep = coerce_value(eval(node.body, penv));
        bool ok_probe = !is_poison(rep) && !is_uninit(rep) &&
                        (fixed.count(names[0]) || rec->hi.has_value());
        if (ok_probe) {
          bool can_rewind = true;
          for (size_t idx = saved; idx < g->nodes.size(); ++idx) {
            if (g->nodes[idx].op == OpKind::Param || g->nodes[idx].op == OpKind::Input) {
              can_rewind = false;
              break;
            }
          }
          if (can_rewind) g->nodes.resize(saved);

          auto [lo, hi] = fixed.count(names[0]) ? fixed[names[0]]
                                                : std::make_pair(rec->lo, *rec->hi);
          int64_t len = hi - lo;
          int ax_id = axes.create(names[0], len);
          std::vector<double> coords(static_cast<size_t>(len));
          for (int64_t j = 0; j < len; ++j) coords[static_cast<size_t>(j)] = static_cast<double>(lo + j);
          BatchedTensor cbt;
          cbt.val = g->add_const({len}, std::move(coords));
          cbt.batch_axes = {ax_id};
          cbt.pure_axis_id = ax_id;
          cbt.pure_axis_offset = lo;

          auto venv = env->child();
          venv->vars[names[0]] = cbt;
          LVal lv = eval(lhs_ptr, venv);
          LVal rv = eval(rhs_ptr, venv);
          LVal cl = coerce_value(lv), cr = coerce_value(rv);
          if (std::holds_alternative<BatchedTensor>(cl.v) &&
              std::holds_alternative<BatchedTensor>(cr.v)) {
            const auto& btl = std::get<BatchedTensor>(cl.v);
            const auto& btr = std::get<BatchedTensor>(cr.v);
            if (btl.item_shape(*g).empty() || btr.item_shape(*g).empty()) {
              if (auto contracted = try_contract_over_axis(btl, btr, ax_id)) {
                return *contracted;
              }
            }
          }
          // Fallback: finish standard product/app + reduce using already-evaluated lv, rv
          LVal prod_v = std::holds_alternative<EApp>(node.body->v) ? apply_fn_or_tensor(lv, rv)
                                                                   : eval_arith("*", lv, rv);
          BatchedTensor pbt = require_tensor(prod_v, "sum body");
          return reduce_over_batch_axes(node.kind, pbt, {ax_id});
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
        // Body was invariant along `rax`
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
    // Align so outer batch axes come first and `j_ax` is the LAST batch axis!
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
    probs.batch_axes = outer_axes; // `j_ax` becomes item_shape = [N]!

    return DiscreteDistVal{probs, gr.ranges[0].first};
  }

  LVal eval_expect_binder(const EBinder& node, const LEnvPtr& env) {
    return eval_expect_step(node.binds, 0, node.body, env);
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
      for (int64_t k = 0; k < N; ++k) coords[static_cast<size_t>(k)] = static_cast<double>(dd->lo + k);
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

      // View `dd->probs` (whose item_shape is `[N]`) as having `j_ax` in batch_axes and scalar item_shape!
      BatchedTensor p_batched = dd->probs;
      p_batched.batch_axes.push_back(j_ax);

      if (auto contracted = try_contract_over_axis(p_batched, val_bt, j_ax)) {
        return *contracted;
      }
      BatchedTensor prod = arith_tensors("*", p_batched, val_bt);
      return reduce_over_batch_axes("sum", prod, {j_ax});
    }

    // Case 2: DataSet (`E[(x, y) ~ D] loss`)
    if (auto* ds = std::get_if<DataSetVal>(&dist_v.v)) {
      int64_t N = ds->num_rows;
      bool use_minibatch = (!discovery && batch_override > 0 && batch_override < N);
      int64_t B = use_minibatch ? static_cast<int64_t>(batch_override) : N;
      int row_ax = axes.create("batch_row", B);

      ValueId mb_idx_id = -1;
      if (use_minibatch) {
        std::string mb_name = "__batch_idx_" + std::to_string(g->inputs.size());
        IRNode in_n;
        in_n.op = OpKind::Input;
        in_n.name = mb_name;
        in_n.shape = {B};
        mb_idx_id = g->add_node(std::move(in_n));

        InputSpec is;
        is.name = mb_name;
        is.value_id = mb_idx_id;
        is.shape = {B};
        is.is_minibatch_index = true;
        is.dataset_rows = N;
        is.default_values.resize(static_cast<size_t>(B));
        for (int64_t r = 0; r < B; ++r) is.default_values[static_cast<size_t>(r)] = static_cast<double>(r % N);
        g->inputs.push_back(std::move(is));
      }

      std::vector<LVal> col_vals;
      for (size_t c = 0; c < ds->columns.size(); ++c) {
        std::string cname = "__dataset_col_" + std::to_string(c) + "_" +
                            std::to_string(ds->columns[c].values.size());
        // Reuse or add constant/input tensor for dataset column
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

    throw RefuseError(
        "E[...] draw source is not a supported dataset or soft selection (Monte Carlo continuous "
        "noise N/U is not yet lowered in Stage 1 sel2metal)");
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
      // Evaluate domain bounds (allow floats like 0..3.14159 as well as ints!)
      auto* bo = std::get_if<EBinOp>(&bi->domain->v);
      if (!bo || bo->op != "..") {
        throw RefuseError("int[...] domain for '" + bi->name + "' must be a..b");
      }
      double lo = eval_float_const(bo->left, env);
      double hi = eval_float_const(bo->right, env);
      doms.push_back({bi->name, lo, hi});
    }

    int q_pts = quad_override > 0 ? quad_override : (doms.size() == 1 ? 64 : 32);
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
    LVal x_raw = coerce_value(lookup(env, var_name));
    if (is_poison(x_raw) || is_uninit(x_raw)) return PoisonVal{};
    BatchedTensor x0 = require_tensor(x_raw, "'[" + var_name + "]");

    // Create a fresh SSA node `z` aliased from `x0.val` so VJP computes exact partial wrt `z`!
    IRNode zn;
    zn.op = OpKind::Reshape;
    zn.shape = g->node(x0.val).shape;
    zn.inputs = {x0.val};
    ValueId z_id = g->add_node(std::move(zn));

    BatchedTensor z_bt = x0;
    z_bt.val = z_id;
    z_bt.scalar_const.reset();
    z_bt.host_const.reset();

    auto cenv = env->child();
    cenv->vars[var_name] = z_bt;
    LVal y_raw = coerce_value(eval(node.body, cenv));
    if (is_poison(y_raw) || is_uninit(y_raw)) return PoisonVal{};
    BatchedTensor y_bt = require_tensor(y_raw, "'[" + var_name + "] body");
    if (!y_bt.item_shape(*g).empty()) {
      throw RefuseError("'[" + var_name + "] requires a scalar-valued body, got " +
                        format_shape(y_bt.item_shape(*g)));
    }
    y_bt = align_batch_axes(*g, y_bt, x0.batch_axes, axes);

    ValueId seed = ir_ones(*g, g->node(y_bt.val).shape);
    auto grads = build_vjp(*g, y_bt.val, seed, {z_id}, opts.vjp_sign_scale);

    BatchedTensor out;
    out.val = grads[0];
    out.batch_axes = x0.batch_axes;
    return out;
  }

  // ------------------------------------------------------------------ Selection Lowering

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
          } else if constexpr (std::is_same_v<T, MappedFn> || std::is_same_v<T, DerivFn>) {
            for (const auto& s : collect_fn_slots(f.inner)) {
              if (std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
            }
          }
        },
        fn->v);
    return out;
  }

  StrategySpec parse_strategy_spec(const std::string& target_name, const LEnvPtr& env) {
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
        if (nm->id == "lbfgs" || nm->id == "newton" || nm->id == "adam" || nm->id == "sgd" ||
            nm->id == "eigen") {
          spec.stages.push_back(SolverStageSpec{nm->id, 1e-2, 0});
          return;
        }
        throw RefuseError("solver '" + nm->id + "' is not supported in Stage 1 sel2metal");
      }
      if (auto* call = std::get_if<ECall>(&e->v)) {
        auto* fn = std::get_if<EName>(&call->fn->v);
        if (!fn) throw RefuseError("invalid solver specification");
        if (fn->id == "lbfgs" || fn->id == "newton") {
          int steps = call->args.empty() ? 0 : static_cast<int>(eval_int_const(call->args[0], env));
          spec.stages.push_back(SolverStageSpec{fn->id, 1e-2, steps});
          return;
        }
        if (fn->id == "adam" || fn->id == "sgd") {
          double lr = call->args.size() >= 1 ? eval_float_const(call->args[0], env) : 1e-2;
          int steps = call->args.size() >= 2 ? static_cast<int>(eval_int_const(call->args[1], env))
                                             : 1000;
          spec.stages.push_back(SolverStageSpec{fn->id, lr, steps});
          return;
        }
        throw RefuseError("solver '" + fn->id + "' is not supported in Stage 1 sel2metal");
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
      } else if (opt.key == "quad") {
        spec.quad_points = static_cast<int>(eval_int_const(opt.value, env));
      } else if (opt.key == "samples") {
        spec.samples = static_cast<int>(eval_int_const(opt.value, env));
      } else if (opt.key == "disc") {
        throw RefuseError("function discretization ('disc') is not supported in Stage 1 sel2metal");
      } else {
        throw RefuseError("strategy option '" + opt.key + "' is not supported in Stage 1 sel2metal");
      }
    }
    return spec;
  }

  CompiledTarget compile_selection(const std::string& name, const SelectionVal& sv) {
    CompiledTarget target;
    target.name = name;
    target.kind = TaskKind::Selection;
    target.sel_kind = sv.binder.kind;
    target.maximize = (sv.binder.kind == "argmax" || sv.binder.kind == "max");

    // Parse strategy in a scratch graph so constant expressions like `adam(1e-2, 500)` work
    IRGraph strat_g;
    reset_graph_context(&strat_g);
    target.strategy = parse_strategy_spec(name, sv.env);
    quad_override = target.strategy.quad_points;
    batch_override = target.strategy.batch_size;

    bool is_eigen_solver =
        !target.strategy.stages.empty() && target.strategy.stages[0].method == "eigen";

    // Check `st` constraints:
    // - Box bounds (`x >= c`, `x <= c`) or unit sphere (`||v||^2 = 1` / `v . v = 1` for eigen)!
    std::unordered_map<std::string, double> extra_lo, extra_hi;
    bool has_unit_norm_constraint = false;

    for (const auto& c : sv.binder.constraints) {
      auto* bo = std::get_if<EBinOp>(&c->v);
      if (!bo) throw RefuseError("unsupported constraint '" + to_ascii(c) + "'");
      if (bo->op == "=") {
        // Check unit-sphere constraint `||v||^2 = 1` or `v . v = 1`
        bool unit_ok = false;
        if (auto* rn = std::get_if<ENum>(&bo->right->v)) {
          if (rn->text == "1" || rn->text == "1.0") {
            if (auto* lbo = std::get_if<EBinOp>(&bo->left->v)) {
              if ((lbo->op == "^" || lbo->op == "**") && std::holds_alternative<ENorm>(lbo->left->v)) {
                unit_ok = true;
              } else if (lbo->op == ".") {
                unit_ok = true;
              }
            }
          }
        }
        if (unit_ok) {
          has_unit_norm_constraint = true;
          continue;
        }
        throw RefuseError("general equality constraint 'st " + to_ascii(c) +
                          "' is not supported yet (only unit-sphere ||v||^2 = 1 via eigen or box "
                          "bounds x >= lo, x <= hi)");
      }
      if (bo->op == ">=" || bo->op == "<=") {
        if (auto* ln = std::get_if<EName>(&bo->left->v)) {
          IRGraph cg;
          reset_graph_context(&cg);
          double bound_val = eval_float_const(bo->right, sv.env);
          if (bo->op == ">=") extra_lo[ln->id] = bound_val;
          else extra_hi[ln->id] = bound_val;
          continue;
        }
      }
      throw RefuseError("general inequality constraint 'st " + to_ascii(c) +
                        "' is not supported yet (use box bounds @[w >= lo] or st w >= lo)");
    }

    if (has_unit_norm_constraint || is_eigen_solver) {
      target.kind = TaskKind::Eigen;
      if (target.strategy.stages.empty() || target.strategy.stages[0].method == "auto") {
        target.strategy.stages = {SolverStageSpec{"eigen", 0.0, 0}};
      }
    }

    // Collect decision variable slots from binder binds and `?param` mentions
    std::vector<std::shared_ptr<SlotDef>> decision_slots;
    auto sel_env = sv.env->child();

    auto add_slot = [&](const std::string& sname, std::optional<Shape> shape,
                        std::optional<Shape> fallback, double lo, double hi,
                        const std::string& init_kind) {
      auto slot = std::make_shared<SlotDef>();
      slot->name = sname;
      slot->shape = std::move(shape);
      slot->fallback = std::move(fallback);
      slot->lo = extra_lo.count(sname) ? std::max(lo, extra_lo[sname]) : lo;
      slot->hi = extra_hi.count(sname) ? std::min(hi, extra_hi[sname]) : hi;
      slot->init_kind = init_kind;
      slot->init_seed = param_seed_counter++;
      decision_slots.push_back(slot);
      sel_env->vars[sname] = SlotRefVal{slot};
    };

    IRGraph type_g;
    reset_graph_context(&type_g);

    for (const auto& b : sv.binder.binds) {
      std::visit(
          [&](const auto& bn) {
            using BT = std::decay_t<decltype(bn)>;
            if constexpr (std::is_same_v<BT, BindVar>) {
              if (sv.env->has(bn.name)) {
                LVal existing = lookup(sv.env, bn.name);
                if (auto* fn = std::get_if<std::shared_ptr<FnVal>>(&existing.v)) {
                  auto fslots = collect_fn_slots(*fn);
                  if (!fslots.empty()) {
                    for (const auto& s : fslots) decision_slots.push_back(s);
                    return;
                  }
                }
              }
              add_slot(bn.name, std::nullopt, std::nullopt,
                       -std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::infinity(), "zero");
            } else if constexpr (std::is_same_v<BT, BindType>) {
              Shape s = eval_shape_type(bn.type, sv.env);
              add_slot(bn.name, s, std::nullopt, -std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::infinity(),
                       target.strategy.has_seeds ? "normal" : "zero");
            } else if constexpr (std::is_same_v<BT, BindRel>) {
              double cval = eval_float_const(bn.expr, sv.env);
              double lo = -std::numeric_limits<double>::infinity();
              double hi = std::numeric_limits<double>::infinity();
              if (bn.op == ">=" || bn.op == ">") lo = cval;
              else if (bn.op == "<=" || bn.op == "<") hi = cval;
              else throw RefuseError("unsupported binder relation '" + bn.op + "'");
              std::optional<Shape> s;
              if (bn.type) s = eval_shape_type(bn.type, sv.env);
              add_slot(bn.name, s, Shape{}, lo, hi, "zero");
            } else {
              throw RefuseError("unsupported binder in selection @" + name);
            }
          },
          b->v);
    }

    // Collect inline `?w` parameters inside body
    std::set<std::string> seen_params;
    for (const auto& s : decision_slots) seen_params.insert(s->name);
    auto scan_eparam = [&](const ExprPtr& sub) {
      if (auto* ep = std::get_if<EParam>(&sub->v)) {
        if (!seen_params.count(ep->name)) {
          seen_params.insert(ep->name);
          add_slot(ep->name, std::nullopt, std::nullopt, -std::numeric_limits<double>::infinity(),
                   std::numeric_limits<double>::infinity(), "zero");
        }
      }
    };
    walk_expr(sv.binder.body, scan_eparam);
    for (const auto& wd : sv.where_defs) {
      walk_expr(wd.body, scan_eparam);
    }

    auto make_body_env = [&]() -> LEnvPtr {
      if (sv.where_defs.empty()) return sel_env;
      auto benv = sel_env->child();
      bind_defs(benv, sv.where_defs);
      return benv;
    };

    // Bare `@ body` with no explicit variables: optimize all touched module parameters!
    bool bare_module_discovery = decision_slots.empty();

    // Shape discovery loop (up to 6 passes, matching sel's Evaluator._discover)
    for (int pass = 0; pass < 6; ++pass) {
      IRGraph disc_g;
      reset_graph_context(&disc_g);
      discovery = true;
      inferred = false;
      touched_slots.clear();
      uninit_slots.clear();

      LVal dv = coerce_value(eval(sv.binder.body, make_body_env()));
      discovery = false;

      if (bare_module_discovery && pass == 0) {
        decision_slots = touched_slots;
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

    // Final concrete lowering into target.forward_graph!
    reset_graph_context(&target.forward_graph);
    discovery = false;
    // Materialize decision_slots in deterministic declaration order!
    for (const auto& s : decision_slots) {
      materialize_slot(s);
    }

    LVal obj_v = coerce_value(eval(sv.binder.body, make_body_env()));
    BatchedTensor obj_bt = require_tensor(obj_v, "selection objective '" + name + "'");
    if (!obj_bt.batch_axes.empty() || !obj_bt.item_shape(*g).empty()) {
      throw RefuseError("selection objective '" + name + "' must be a scalar, got " +
                        format_shape(g->node(obj_bt.val).shape));
    }

    target.primary_output = obj_bt.val;
    target.forward_graph.outputs = {target.primary_output};
    target.non_smooth = non_smooth_seen;

    populate_selection_val_grad(target, opts.vjp_sign_scale);

    quad_override = 0;
    batch_override = 0;
    return target;
  }

  CompiledTarget compile_eval_target(const std::string& name, const ExprPtr& expr,
                                     const LEnvPtr& env) {
    CompiledTarget target;
    target.name = name;
    target.kind = TaskKind::Evaluate;
    reset_graph_context(&target.forward_graph);
    LVal v = coerce_value(eval(expr, env));
    BatchedTensor bt = require_tensor(v, "target '" + name + "'");
    if (!bt.batch_axes.empty()) {
      throw RefuseError("target '" + name + "' has unbound index axes");
    }
    target.primary_output = bt.val;
    target.forward_graph.outputs = {bt.val};
    prune_dead_nodes(target.forward_graph, {&target.primary_output});
    return target;
  }
};

}  // namespace

CompiledProgram lower_program(const std::vector<StmtPtr>& stmts, const DataMap& data,
                              const LowerOptions& opts) {
  Lowerer lw(data, opts);
  auto env = lw.make_root_env();

  // First collect all strategy statements and group top-level SDefs (preserving recurrences!)
  std::vector<SDef> all_defs;
  std::vector<std::string> top_order;
  std::set<std::string> seen_names;
  std::vector<std::pair<std::string, ExprPtr>> bare_exprs;

  for (const auto& st : stmts) {
    std::visit(
        [&](const auto& node) {
          using T = std::decay_t<decltype(node)>;
          if constexpr (std::is_same_v<T, SStrategy>) {
            lw.strategies[node.target] = node;
          } else if constexpr (std::is_same_v<T, SDef>) {
            all_defs.push_back(node);
            if (!node.params.has_value() && !seen_names.count(node.name)) {
              seen_names.insert(node.name);
              top_order.push_back(node.name);
            }
          } else if constexpr (std::is_same_v<T, SModule>) {
            lw.bind_module(env, node);
          } else if constexpr (std::is_same_v<T, STypeDecl>) {
            // Type declarations are ambient documentation / shape hints in SEL
          } else if constexpr (std::is_same_v<T, SExprStmt>) {
            bare_exprs.push_back(
                {"_expr" + std::to_string(bare_exprs.size()), node.expr});
          }
        },
        st->v);
  }

  lw.bind_defs(env, all_defs);

  CompiledProgram prog;

  auto try_compile_named = [&](const std::string& nm, bool explicit_request) {
    IRGraph probe_g;
    lw.reset_graph_context(&probe_g);
    LVal val = lw.lookup(env, nm);
    if (auto* sv = std::get_if<SelectionVal>(&val.v)) {
      prog.targets.push_back(lw.compile_selection(nm, *sv));
      return;
    }
    if (std::holds_alternative<std::shared_ptr<FnVal>>(val.v) ||
        std::holds_alternative<DataSetVal>(val.v)) {
      if (explicit_request) {
        throw RefuseError("'" + nm + "' is a function/module or dataset, not a runnable tensor or selection");
      }
      return;
    }
    // Re-evaluate cleanly in its own dedicated target.forward_graph!
    CompiledTarget t;
    t.name = nm;
    t.kind = TaskKind::Evaluate;
    lw.reset_graph_context(&t.forward_graph);
    LVal fresh = lw.coerce_value(lw.lookup(env, nm));
    BatchedTensor bt = lw.require_tensor(fresh, nm);
    t.primary_output = bt.val;
    t.forward_graph.outputs = {bt.val};
    prune_dead_nodes(t.forward_graph, {&t.primary_output});
    prog.targets.push_back(std::move(t));
  };

  if (!opts.target_name.empty()) {
    if (!env->has(opts.target_name)) {
      throw RefuseError("unknown target '" + opts.target_name + "'");
    }
    try_compile_named(opts.target_name, true);
    return prog;
  }

  // When no target is named:
  // If the program defines any selections (`@`), compile all selections (matching `sel run`),
  // PLUS any bare top-level expressions; if the program has NO selections, compile its final
  // non-function tensor definitions (or bare expressions)!
  std::vector<std::string> sel_names;
  std::vector<std::string> tensor_names;
  for (const auto& nm : top_order) {
    IRGraph probe_g;
    lw.reset_graph_context(&probe_g);
    LVal val = lw.lookup(env, nm);
    if (std::holds_alternative<SelectionVal>(val.v)) {
      sel_names.push_back(nm);
    } else if (!std::holds_alternative<std::shared_ptr<FnVal>>(val.v) &&
               !std::holds_alternative<DataSetVal>(val.v)) {
      tensor_names.push_back(nm);
    }
  }

  for (const auto& nm : sel_names) {
    try_compile_named(nm, false);
  }
  if (sel_names.empty()) {
    for (const auto& nm : tensor_names) {
      try_compile_named(nm, false);
    }
  }
  for (const auto& [enm, ex] : bare_exprs) {
    IRGraph probe_g;
    lw.reset_graph_context(&probe_g);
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

}  // namespace sel2metal
