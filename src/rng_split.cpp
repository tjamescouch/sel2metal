// Random-stream states (sel's rng, rngstep) for backends whose numbers are
// narrower than a state.
//
// A state is a whole number up to 2^32 - 1, and a float32 holds 24 bits. Here
// a value that is a state travels as two numbers that add up to it, `hi` (a
// multiple of 65,536) and `lo` (0 to 65,535). Each is exact in float32, in
// double-float and in float64, so every backend computes the same bits.
// Nothing outside this file and the emitters' RngHi, RngLo and RngMod knows of it.
#include "autodiff.hpp"
#include "ir_ops.hpp"
#include "ast.hpp"
#include "rng_split.hpp"

#include <algorithm>
#include <cmath>
#include <set>

namespace sel2metal {

namespace {

constexpr double kHalf = 65536.0;
constexpr double kMaxState = 4294967295.0;
constexpr double kExactF32 = 16777216.0;

struct Val {
  ValueId hi = -1;             // the value itself when lo < 0
  ValueId lo = -1;
  // A recurrence packs its members side by side, states and reals together.
  // `cols` says which columns of the last axis are states; empty: all are.
  std::vector<char> cols = {};
  bool pure = true;            // false: a mixture `cols` cannot describe
  bool split() const { return lo >= 0; }
  bool state() const { return split() && cols.empty() && pure; }
};

bool uses_states(const IRGraph& g) {
  for (const IRNode& n : g.nodes) {
    if (n.op == OpKind::RngStep || (n.op == OpKind::Const && n.name == kRngStateName)) return true;
    if (n.scan_sub && n.scan_sub->graph && uses_states(*n.scan_sub->graph)) return true;
  }
  return false;
}

// Is this written with whole numbers only (constants, indices, their sums,
// differences and products)? rngstep takes such a value as a state.
bool is_whole(const IRGraph& g, ValueId id) {
  const IRNode& n = g.node(id);
  switch (n.op) {
    case OpKind::Const:
      return std::all_of(n.const_data.begin(), n.const_data.end(), [](double v) {
        return v == std::floor(v) && v >= 0.0 && v <= kMaxState;
      });
    case OpKind::Input: return n.name == "__scan_t_in";
    case OpKind::Add: case OpKind::Mul:
      return is_whole(g, n.inputs[0]) && is_whole(g, n.inputs[1]);
    case OpKind::Reshape: case OpKind::Broadcast: case OpKind::Permute: case OpKind::Slice:
      return is_whole(g, n.inputs[0]);
    default: return false;
  }
}

class Splitter {
 public:
  const IRGraph& src;
  IRGraph out;
  std::vector<Val> vals;
  std::vector<ValueId> sums;

  // For a recurrence's step
  ValueId carry_in = -1, dy_in = -1;
  std::vector<char> carry_cols;        // empty: no state in the carry
  std::set<ValueId> split_inputs;      // captured values that are states

  explicit Splitter(const IRGraph& g)
      : src(g), vals(g.nodes.size()), sums(g.nodes.size(), -1) {}

  const Val& at(ValueId id) const { return vals[static_cast<size_t>(id)]; }

  // The value as one number, rounded to the backend's precision
  ValueId whole(ValueId id) {
    const Val& v = at(id);
    if (!v.split()) return v.hi;
    ValueId& s = sums[static_cast<size_t>(id)];
    if (s < 0) s = ir_binary(out, OpKind::Add, v.hi, v.lo);
    return s;
  }

  ValueId lo_or_zero(const Val& v) {
    return v.split() ? v.lo : ir_zeros(out, out.node(v.hi).shape);
  }

  ValueId copy(const IRNode& n, std::vector<ValueId> inputs) {
    IRNode m = n;
    m.inputs = std::move(inputs);
    return out.add_node(std::move(m));
  }

  ValueId input_like(const IRNode& n, Shape shape, const char* suffix) {
    IRNode m = n;
    m.shape = std::move(shape);
    m.name += suffix;
    return out.add_node(std::move(m));
  }

  void run() {
    for (size_t i = 0; i < src.nodes.size(); ++i) vals[i] = visit(static_cast<ValueId>(i));
  }

  static std::vector<char> cols_of(const Val& v, int64_t d) {
    if (!v.split()) return std::vector<char>(static_cast<size_t>(d), 0);
    if (!v.cols.empty()) return v.cols;
    return std::vector<char>(static_cast<size_t>(d), 1);
  }

  // Columns that are all states, or all reals, need no list
  Val settle(Val v) {
    if (v.cols.empty()) return v;
    if (std::all_of(v.cols.begin(), v.cols.end(), [](char c) { return c == 0; })) return Val{v.hi};
    if (std::all_of(v.cols.begin(), v.cols.end(), [](char c) { return c != 0; })) v.cols.clear();
    return v;
  }

  Val visit(ValueId id) {
    const IRNode& n = src.node(id);
    auto same = [&]() {
      std::vector<ValueId> in;
      for (ValueId x : n.inputs) in.push_back(whole(x));
      return Val{copy(n, std::move(in))};
    };
    // the same operation on both halves, for operations that move values
    auto both = [&](const Val& x) {
      std::vector<ValueId> hi = {x.hi}, lo = {x.lo};
      for (size_t k = 1; k < n.inputs.size(); ++k) {
        hi.push_back(whole(n.inputs[k]));
        lo.push_back(hi.back());
      }
      Val r;
      r.hi = copy(n, hi);
      r.lo = copy(n, lo);
      r.pure = x.pure && x.cols.empty();
      return r;
    };

    switch (n.op) {
      case OpKind::Input: {
        if (id == carry_in && !carry_cols.empty()) {
          const int64_t K = n.shape[0], D = n.shape[1];
          ValueId c = input_like(n, {K, 2 * D}, "");
          new_carry_in = c;
          Val r;
          r.hi = ir_slice(out, c, 1, 0, D);
          r.lo = ir_slice(out, c, 1, D, 2 * D);
          r.cols = carry_cols;
          return settle(r);
        }
        if (id == dy_in && !carry_cols.empty()) {
          const int64_t D = n.shape[0];
          new_dy_in = input_like(n, {2 * D}, "");
          return Val{ir_slice(out, new_dy_in, 0, 0, D)};
        }
        Val r{copy(n, {})};
        if (id == carry_in) new_carry_in = r.hi;
        if (id == dy_in) new_dy_in = r.hi;
        if (split_inputs.count(id)) r.lo = input_like(n, n.shape, "_lo");
        return r;
      }
      case OpKind::Const: {
        const bool named = n.name == kRngStateName;
        bool big = false, whole_all = true;
        for (double v : n.const_data) {
          big |= v > kExactF32;
          whole_all &= v == std::floor(v) && v >= 0.0 && v <= kMaxState;
        }
        if (!named && !(big && whole_all)) return same();
        std::vector<double> hi, lo;
        for (double v : n.const_data) {
          hi.push_back(std::floor(v / kHalf) * kHalf);
          lo.push_back(v - hi.back());
        }
        Val r;
        r.hi = out.add_const(n.shape, std::move(hi));
        r.lo = out.add_const(n.shape, std::move(lo));
        return r;
      }
      case OpKind::RngStep: {
        const Val& x = at(n.inputs[0]);
        if (!x.state() && !is_whole(src, n.inputs[0])) {
          throw RefuseError("rngstep takes a state from rng(seed, n), a whole number; got a real");
        }
        const ValueId lo = lo_or_zero(x);
        Val r;
        r.hi = ir_binary(out, OpKind::RngHi, x.hi, lo);
        r.lo = ir_binary(out, OpKind::RngLo, x.hi, lo);
        return r;
      }

      case OpKind::StopGrad:
      case OpKind::Broadcast:
      case OpKind::Permute:
      case OpKind::Gather: {
        const Val& x = at(n.inputs[0]);
        return x.split() ? both(x) : same();
      }
      case OpKind::Reshape: {
        const Val& x = at(n.inputs[0]);
        if (!x.split()) return same();
        Val r = both(x);
        if (!x.cols.empty() && !n.shape.empty() &&
            n.shape.back() == static_cast<int64_t>(x.cols.size())) {
          r.cols = x.cols;
          r.pure = true;
        }
        return r;
      }
      case OpKind::Slice: {
        const Val& x = at(n.inputs[0]);
        if (!x.split()) return same();
        Val r = both(x);
        if (!x.cols.empty()) {
          r.cols = x.cols;
          r.pure = true;
          if (n.axis + 1 == static_cast<int>(n.shape.size())) {
            r.cols = {x.cols.begin() + static_cast<ptrdiff_t>(n.slice_start),
                      x.cols.begin() + static_cast<ptrdiff_t>(n.slice_end)};
          }
        }
        return settle(r);
      }
      case OpKind::Concat: {
        bool any = false;
        for (ValueId x : n.inputs) any |= at(x).split();
        if (!any) return same();
        std::vector<ValueId> hi, lo;
        Val r;
        const bool last = n.axis + 1 == static_cast<int>(n.shape.size());
        for (size_t k = 0; k < n.inputs.size(); ++k) {
          const Val& x = at(n.inputs[k]);
          hi.push_back(x.hi);
          lo.push_back(lo_or_zero(x));
          r.pure &= x.pure;
          const auto c = cols_of(x, src.node(n.inputs[k]).shape.back());
          if (last) r.cols.insert(r.cols.end(), c.begin(), c.end());
          else if (k == 0) r.cols = c;
          else if (r.cols != c) r.pure = false;
        }
        r.hi = copy(n, std::move(hi));
        r.lo = copy(n, std::move(lo));
        if (!r.pure) r.cols.clear();
        return settle(r);
      }
      case OpKind::Where: {
        const Val &a = at(n.inputs[1]), &b = at(n.inputs[2]);
        if (!a.split() && !b.split()) return same();
        const ValueId c = whole(n.inputs[0]);
        Val r;
        r.hi = copy(n, {c, a.hi, b.hi});
        r.lo = copy(n, {c, lo_or_zero(a), lo_or_zero(b)});
        r.pure = (a.state() || is_whole(src, n.inputs[1])) && (b.state() || is_whole(src, n.inputs[2]));
        return r;
      }

      // mod(x, m), exactly. In integers: a shader compiler with fast math turns
      // mod(hi, m) + lo into hi + lo less a multiple of m, which rounds hi + lo.
      case OpKind::Mod: {
        const Val& x = at(n.inputs[0]);
        const double m = uniform(n.inputs[1]);
        if (!x.state() || !(m >= 1.0) || m != std::floor(m) || m > kMaxState) return same();
        const ValueId mv = whole(n.inputs[1]);
        int e = 0;
        if (std::frexp(m, &e) == 0.5) {                    // a power of two
          if (m <= kHalf) return Val{ir_binary(out, OpKind::RngMod, x.lo, mv)};
          return Val{ir_binary(out, OpKind::Add, ir_binary(out, OpKind::RngMod, x.hi, mv), x.lo)};
        }
        // hi = 65536 h: every product below stays under 2^22
        if (m > 2047.0) {
          throw RefuseError("mod(x, m) of an rng state: m is a power of two or at most 2047; "
                            "read a number from the state with rngunit(x)");
        }
        const Shape& s = n.shape;
        const ValueId h = ir_binary(out, OpKind::Div, x.hi, ir_full(out, s, kHalf));
        const ValueId hm = ir_binary(out, OpKind::Mul, ir_binary(out, OpKind::RngMod, h, mv),
                                     ir_full(out, s, std::fmod(kHalf, m)));
        const ValueId lm = ir_binary(out, OpKind::RngMod, x.lo, mv);
        return Val{ir_binary(out, OpKind::RngMod, ir_binary(out, OpKind::Add, hm, lm), mv)};
      }
      // state - mod(state, 2^k): still whole, taken off the low half. x less its
      // own mod(x, 65536) is the high half as it is, so that no sum is rounded.
      case OpKind::Sub: {
        const Val& x = at(n.inputs[0]);
        const IRNode& b = src.node(n.inputs[1]);
        if (!x.state() || b.op != OpKind::Mod || !at(b.inputs[0]).state()) return same();
        const double m = uniform(b.inputs[1]);
        int e = 0;
        if (!(m >= 1.0 && m <= kHalf) || std::frexp(m, &e) != 0.5) return same();
        if (m == kHalf && same_value(b.inputs[0], n.inputs[0])) return Val{x.hi};
        Val r;
        r.hi = x.hi;
        r.lo = ir_binary(out, OpKind::Sub, x.lo, whole(n.inputs[1]));
        return r;
      }

      case OpKind::Scan: return scan(n);
      case OpKind::ScanBwd: return scan_bwd(n);
      default: return same();
    }
  }

  ValueId new_carry_in = -1, new_dy_in = -1;

 private:
  // The same computation, though perhaps written (and lowered) twice
  bool same_value(ValueId a, ValueId b, int depth = 0) const {
    if (a == b) return true;
    if (depth > 24) return false;
    const IRNode &x = src.node(a), &y = src.node(b);
    if (x.op != y.op || x.op == OpKind::Input || x.op == OpKind::Param || x.scan_sub ||
        y.scan_sub || x.shape != y.shape || x.axis != y.axis || x.slice_start != y.slice_start ||
        x.slice_end != y.slice_end || x.num_classes != y.num_classes || x.keepdims != y.keepdims ||
        x.perm != y.perm || x.const_data != y.const_data || x.inputs.size() != y.inputs.size()) {
      return false;
    }
    for (size_t k = 0; k < x.inputs.size(); ++k) {
      if (!same_value(x.inputs[k], y.inputs[k], depth + 1)) return false;
    }
    return true;
  }

  // The one number a constant holds, or NaN
  double uniform(ValueId id) const {
    const IRNode* n = &src.node(id);
    while (n->op == OpKind::Broadcast || n->op == OpKind::Reshape) n = &src.node(n->inputs[0]);
    if (n->op != OpKind::Const || n->const_data.empty()) return std::nan("");
    for (double v : n->const_data) {
      if (v != n->const_data[0]) return std::nan("");
    }
    return n->const_data[0];
  }

  // The step's graph, rewritten. Captured states bring a second input each,
  // after all the others.
  struct Step {
    std::shared_ptr<ScanSubgraph> sub;
    std::vector<char> step_cols;
  };
  Step rewrite_step(const IRNode& n, size_t first_cap, const std::vector<char>& cols) {
    const ScanSubgraph& old = *n.scan_sub;
    Splitter sp(*old.graph);
    sp.carry_in = old.carry_in;
    sp.dy_in = old.dy_in;
    sp.carry_cols = cols;
    for (size_t c = 0; c < old.cap_in.size(); ++c) {
      if (at(n.inputs[first_cap + c]).split()) sp.split_inputs.insert(old.cap_in[c]);
    }
    sp.run();
    Step r;
    r.sub = std::make_shared<ScanSubgraph>();
    ScanSubgraph& s = *r.sub;
    const int64_t D = n.scan_carry_dim, K = n.scan_lag;
    const Val& step = sp.at(old.step_out);
    r.step_cols = cols_of(step, D);
    s.carry_in = sp.new_carry_in;
    for (ValueId v : old.seq_in) s.seq_in.push_back(sp.at(v).hi);
    for (ValueId v : old.cap_in) s.cap_in.push_back(sp.at(v).hi);
    for (ValueId v : old.cap_in) {
      if (sp.at(v).split()) s.cap_in.push_back(sp.at(v).lo);
    }
    s.step_out = cols.empty() ? sp.whole(old.step_out)
                              : ir_concat(sp.out, {step.hi, sp.lo_or_zero(step)}, 0);
    if (old.dy_in >= 0) {
      s.dy_in = sp.new_dy_in;
      s.d_carry_out = sp.whole(old.d_carry_out);
      if (!cols.empty()) {
        s.d_carry_out = ir_concat(sp.out, {s.d_carry_out, ir_zeros(sp.out, {K, D})}, 1);
      }
      for (ValueId v : old.d_seq_out) s.d_seq_out.push_back(sp.whole(v));
      for (ValueId v : old.d_cap_out) s.d_cap_out.push_back(sp.whole(v));
      for (ValueId v : old.cap_in) {
        if (sp.at(v).split()) s.d_cap_out.push_back(ir_zeros(sp.out, old.graph->node(v).shape));
      }
      sp.out.outputs = {s.d_carry_out};
      for (ValueId v : s.d_seq_out) sp.out.outputs.push_back(v);
      for (ValueId v : s.d_cap_out) sp.out.outputs.push_back(v);
    } else {
      sp.out.outputs = {s.step_out};
    }
    s.graph = std::make_shared<IRGraph>(std::move(sp.out));
    return r;
  }

  ValueId doubled(const Val& v, int axis) {
    return ir_concat(out, {v.hi, lo_or_zero(v)}, axis);
  }

  // Captures as the rewritten step takes them
  int add_caps(const IRNode& n, size_t first_cap, std::vector<ValueId>& in) {
    int extra = 0;
    for (size_t k = first_cap; k < n.inputs.size(); ++k) in.push_back(at(n.inputs[k]).hi);
    for (size_t k = first_cap; k < n.inputs.size(); ++k) {
      if (!at(n.inputs[k]).split()) continue;
      in.push_back(at(n.inputs[k]).lo);
      ++extra;
    }
    return extra;
  }

  Val scan(const IRNode& n) {
    const int64_t D = n.scan_carry_dim, S = n.scan_steps;
    const Val init = at(n.inputs[0]);
    const size_t first_cap = 1 + static_cast<size_t>(n.scan_num_seqs);
    const std::vector<char> base = cols_of(init, D);
    const std::vector<char> cols = init.split() ? base : std::vector<char>{};
    Step st = rewrite_step(n, first_cap, cols);
    if (!init.pure || st.step_cols != base) {
      throw RefuseError("a recurrence that starts from rng(seed, n) must stay an rng state, and "
                        "one that steps a state must start from one: x[t] = rngstep(x[t-1]), "
                        "x[0] = rng(seed, n); read numbers from it with rngunit(x[t])");
    }
    IRNode m = n;
    m.inputs = {cols.empty() ? init.hi : doubled(init, 1)};
    for (int k = 0; k < n.scan_num_seqs; ++k) {
      m.inputs.push_back(whole(n.inputs[1 + static_cast<size_t>(k)]));
    }
    m.scan_num_caps += add_caps(n, first_cap, m.inputs);
    m.scan_sub = st.sub;
    if (cols.empty()) return Val{out.add_node(std::move(m))};
    m.scan_carry_dim = 2 * D;
    m.shape = {S, 2 * D};
    const ValueId ys = out.add_node(std::move(m));
    Val r;
    r.hi = ir_slice(out, ys, 1, 0, D);
    r.lo = ir_slice(out, ys, 1, D, 2 * D);
    r.cols = cols;
    return settle(r);
  }

  // The reverse pass reads the same trajectory; a state's cotangent is zero
  Val scan_bwd(const IRNode& n) {
    const int64_t D = n.scan_carry_dim, K = n.scan_lag;
    const Val init = at(n.inputs[0]), ys = at(n.inputs[1]);
    const size_t first_cap = 3 + static_cast<size_t>(n.scan_num_seqs);
    const std::vector<char> cols = init.split() ? cols_of(init, D) : std::vector<char>{};
    Step st = rewrite_step(n, first_cap, cols);
    IRNode m = n;
    const Val dy{whole(n.inputs[2])};
    if (cols.empty()) m.inputs = {init.hi, whole(n.inputs[1]), dy.hi};
    else m.inputs = {doubled(init, 1), doubled(ys, 1), doubled(dy, 1)};
    for (int k = 0; k < n.scan_num_seqs; ++k) {
      m.inputs.push_back(whole(n.inputs[3 + static_cast<size_t>(k)]));
    }
    m.scan_num_caps += add_caps(n, first_cap, m.inputs);
    m.scan_sub = st.sub;
    if (!cols.empty()) m.scan_carry_dim = 2 * D;
    int64_t total = 0;
    for (size_t k = 0; k < m.inputs.size(); ++k) {
      if (k != 1 && k != 2) total += shape_numel(out.node(m.inputs[k]).shape);
    }
    m.shape = {total};
    const ValueId packed = out.add_node(std::move(m));
    const int64_t old_total = n.shape[0], carry = K * D;
    if (cols.empty()) return Val{ir_slice(out, packed, 0, 0, old_total)};
    const ValueId dc = ir_slice(
        out, ir_reshape(out, ir_slice(out, packed, 0, 0, 2 * carry), {K, 2 * D}), 1, 0, D);
    std::vector<ValueId> parts = {ir_reshape(out, dc, {carry})};
    if (old_total > carry) {
      parts.push_back(ir_slice(out, packed, 0, 2 * carry, 2 * carry + old_total - carry));
    }
    return Val{ir_concat(out, parts, 0)};
  }
};

}  // namespace

std::vector<double> rng_states(double seed, double n) {
  if (!(seed == std::floor(seed) && seed >= 1.0 && seed <= kMaxState)) {
    throw RefuseError("rng(seed, n): the seed is a whole number from 1 to 2^32 - 1");
  }
  if (!(n == std::floor(n) && n >= 1.0 && n <= 1048576.0)) {
    throw RefuseError("rng(seed, n): n is from 1 to 2^20");
  }
  // A step is linear over bits, so J steps are a matrix, held by columns
  using Matrix = std::vector<uint32_t>;
  auto times = [](const Matrix& m, uint32_t v) {
    uint32_t r = 0;
    for (size_t b = 0; b < 32; ++b) {
      if ((v >> b) & 1u) r ^= m[b];
    }
    return r;
  };
  auto gcd = [](uint64_t a, uint64_t b) {
    while (b) {
      const uint64_t t = a % b;
      a = b;
      b = t;
    }
    return a;
  };
  const uint64_t cycle = 4294967295ull, count = static_cast<uint64_t>(n);
  uint64_t e = cycle / (count + 1);
  while (gcd(e, cycle) != 1) --e;
  Matrix power(32), jump(32);
  for (uint32_t b = 0; b < 32; ++b) {
    power[b] = rng_step(1u << b);
    jump[b] = 1u << b;
  }
  for (; e; e >>= 1) {
    if (e & 1) {
      for (uint32_t& c : jump) c = times(power, c);
    }
    Matrix sq(32);
    for (size_t b = 0; b < 32; ++b) sq[b] = times(power, power[b]);
    power = std::move(sq);
  }
  std::vector<double> states;
  uint32_t s = static_cast<uint32_t>(seed);
  for (uint64_t k = 0; k < count; ++k) {
    s = times(jump, s);
    states.push_back(static_cast<double>(s));
  }
  return states;
}

void split_rng_states(IRGraph& g, std::vector<ValueId*> tracked) {
  if (!uses_states(g)) return;
  Splitter sp(g);
  sp.run();
  for (ValueId* t : tracked) {
    if (t && *t >= 0) *t = sp.whole(*t);
  }
  sp.out.params = g.params;
  sp.out.inputs = g.inputs;
  for (auto& p : sp.out.params) p.value_id = sp.at(p.value_id).hi;
  for (auto& i : sp.out.inputs) i.value_id = sp.at(i.value_id).hi;
  for (ValueId o : g.outputs) sp.out.outputs.push_back(sp.whole(o));
  g = std::move(sp.out);
  prune_dead_nodes(g, std::move(tracked));
}

void split_rng_states(CompiledTarget& t) {
  split_rng_states(t.forward_graph, {&t.primary_output, &t.eq_output, &t.ineq_output});
  std::vector<ValueId*> refs = {&t.loss_output, &t.raw_obj_output, &t.vg_eq_output,
                                &t.vg_ineq_output};
  for (ValueId& v : t.grad_outputs) refs.push_back(&v);
  split_rng_states(t.val_grad_graph, std::move(refs));
  for (IRGraph& r : t.rule_step_graphs) split_rng_states(r, {});
}

}  // namespace sel2metal
