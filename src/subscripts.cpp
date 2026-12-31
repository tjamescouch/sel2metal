#include "subscripts.hpp"
#include "autodiff.hpp"
#include "exec_cpu.hpp"
#include <algorithm>
#include <cmath>
#include <optional>
#include <sstream>

namespace sel2metal {

namespace {

bool has_subscripts(const IRGraph& g) {
  return std::any_of(g.nodes.begin(), g.nodes.end(), computes_subscript);
}

// Gives each recurrence its own step graph: a step written out twice shares
// one, and a subscript settled for one of them is not settled for the other.
void own_steps(IRGraph& g) {
  for (auto& n : g.nodes) {
    if (n.op != OpKind::Scan || !computes_subscript(n)) continue;
    n.scan_sub = std::make_shared<ScanSubgraph>(*n.scan_sub);
    n.scan_sub->graph = std::make_shared<IRGraph>(*n.scan_sub->graph);
    own_steps(*n.scan_sub->graph);
  }
}

// Values a node can take, the ends of an unknown's range possibly infinite.
// None if it may not be a number. `whole`: only whole numbers.
struct Interval {
  double lo, hi;
  bool whole;
};
using Range = std::optional<Interval>;

Range range_of(const std::vector<double>& v) {
  if (v.empty()) return std::nullopt;
  Interval r{v[0], v[0], true};
  for (double x : v) {
    if (!std::isfinite(x)) return std::nullopt;
    r.lo = std::min(r.lo, x);
    r.hi = std::max(r.hi, x);
    r.whole = r.whole && x == std::floor(x);
  }
  return r;
}

Range op_range(const IRGraph& g, const IRNode& n, const std::vector<Range>& r) {
  auto in = [&](size_t k) -> const Range& { return r[static_cast<size_t>(n.inputs[k])]; };
  auto all_in = [&]() {
    for (size_t k = 0; k < n.inputs.size(); ++k) {
      if (!in(k)) return false;
    }
    return true;
  };
  auto join = [](const Interval& a, const Interval& b) {
    return Interval{std::min(a.lo, b.lo), std::max(a.hi, b.hi), a.whole && b.whole};
  };
  auto corners = [](double a, double b, double c, double d, bool whole) {
    if (std::isnan(a) || std::isnan(b) || std::isnan(c) || std::isnan(d)) return Interval{NAN, NAN, false};
    return Interval{std::min({a, b, c, d}), std::max({a, b, c, d}), whole};
  };
  switch (n.op) {
    case OpKind::Const: return range_of(n.const_data);
    case OpKind::Sign: return Interval{-1, 1, true};
    case OpKind::Step:
    case OpKind::OneHot:
    case OpKind::CmpEq:
    case OpKind::CmpNe:
    case OpKind::CmpLt:
    case OpKind::CmpLe: return Interval{0, 1, true};
    case OpKind::ArgMax: {
      const Shape& s = g.node(n.inputs[0]).shape;
      return Interval{0, static_cast<double>(s[static_cast<size_t>(n.axis)] - 1), true};
    }
    case OpKind::Where:
      if (in(1) && in(2)) return join(*in(1), *in(2));
      return std::nullopt;
    default: break;
  }
  if (n.inputs.empty() || !all_in()) return std::nullopt;
  const Interval a = *in(0);
  switch (n.op) {
    case OpKind::StopGrad:
    case OpKind::Reshape:
    case OpKind::Broadcast:
    case OpKind::Permute:
    case OpKind::Slice:
    case OpKind::ReduceMax:
    case OpKind::ReduceMin:
    case OpKind::Gather: return a;
    case OpKind::Concat: {
      Interval all = a;
      for (size_t k = 1; k < n.inputs.size(); ++k) all = join(all, *in(k));
      return all;
    }
    case OpKind::Neg: return Interval{-a.hi, -a.lo, a.whole};
    case OpKind::Floor: return Interval{std::floor(a.lo), std::floor(a.hi), true};
    case OpKind::Relu: return Interval{std::max(0.0, a.lo), std::max(0.0, a.hi), a.whole};
    case OpKind::Abs:
      return Interval{std::max({0.0, a.lo, -a.hi}), std::max(-a.lo, a.hi), a.whole};
    default: break;
  }
  if (n.inputs.size() != 2) return std::nullopt;
  const Interval b = *in(1);
  const bool whole = a.whole && b.whole;
  switch (n.op) {
    case OpKind::Add: return Interval{a.lo + b.lo, a.hi + b.hi, whole};
    case OpKind::Sub: return Interval{a.lo - b.hi, a.hi - b.lo, whole};
    case OpKind::Mul: return corners(a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi, whole);
    case OpKind::Div:
      if (b.lo <= 0.0) return std::nullopt;
      return corners(a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi, false);
    case OpKind::MaxElem: return Interval{std::max(a.lo, b.lo), std::max(a.hi, b.hi), whole};
    case OpKind::MinElem: return Interval{std::min(a.lo, b.lo), std::min(a.hi, b.hi), whole};
    case OpKind::RngMod:  // in integers
      if (b.lo <= 0.0) return std::nullopt;
      return Interval{0.0, b.hi - 1.0, true};
    case OpKind::Mod: {
      // a - b floor(a / b), as computed: in 0 .. b - 1 only where a / b is not
      // rounded up to the next whole number, which float32 keeps to here. Past
      // it the result can be b, or far outside.
      constexpr double kExact = 0x1p21;
      if (!whole || b.lo <= 0.0 || b.hi > kExact || a.lo < -kExact || a.hi > kExact) {
        return std::nullopt;
      }
      return Interval{0.0, b.hi - 1.0, true};
    }
    default: return std::nullopt;
  }
}

Range node_range(const IRGraph& g, const IRNode& n, const std::vector<Range>& r) {
  const Range out = op_range(g, n, r);
  return out && !std::isnan(out->lo) && !std::isnan(out->hi) ? out : std::nullopt;  // 0 * inf
}

// Clears the subscripts that cannot leave their axis whatever the unknowns are.
void settle_by_range(IRGraph& g, std::vector<Range> r) {
  const size_t N = g.nodes.size();
  std::vector<char> needed(N, 0);
  for (size_t i = N; i-- > 0;) {
    const IRNode& n = g.nodes[i];
    if (computes_subscript(n)) needed[i] = 1;
    if (!needed[i]) continue;
    for (ValueId in : n.inputs) needed[static_cast<size_t>(in)] = 1;
  }
  for (size_t i = 0; i < N; ++i) {
    if (!needed[i]) continue;
    IRNode& n = g.nodes[i];
    if (n.op != OpKind::Input && n.op != OpKind::Param) r[i] = node_range(g, n, r);
    if (r[i]) {
      std::erase_if(n.subscripts, [&](const SubscriptBound& b) {
        return r[i]->whole && r[i]->lo >= -static_cast<double>(b.length) &&
               r[i]->hi <= static_cast<double>(b.length - 1);
      });
    }
    if (n.op == OpKind::Scan && computes_subscript(n)) {
      const ScanSubgraph& sub = *n.scan_sub;
      std::vector<Range> inner(sub.graph->nodes.size());
      size_t at = 1;  // inputs: the carry, the sequences, the captured values
      for (const auto* ids : {&sub.seq_in, &sub.cap_in}) {
        for (ValueId id : *ids) {
          inner[static_cast<size_t>(id)] = r[static_cast<size_t>(n.inputs[at++])];
        }
      }
      settle_by_range(*sub.graph, std::move(inner));
    }
  }
}

// The part of `g` that computes the subscripts still in it.
IRGraph subscript_part(const IRGraph& g) {
  const size_t N = g.nodes.size();
  std::vector<char> live(N, 0);
  std::vector<ValueId> outputs;
  for (const auto& p : g.params) live[static_cast<size_t>(p.value_id)] = 1;
  for (size_t i = N; i-- > 0;) {
    const IRNode& n = g.nodes[i];
    if (computes_subscript(n)) {
      outputs.push_back(static_cast<ValueId>(i));
      live[i] = 1;
    }
    if (!live[i]) continue;
    for (ValueId in : n.inputs) live[static_cast<size_t>(in)] = 1;
  }
  IRGraph part;
  std::vector<ValueId> remap(N, -1);
  for (size_t i = 0; i < N; ++i) {
    if (!live[i]) continue;
    IRNode n = g.nodes[i];
    for (ValueId& in : n.inputs) in = remap[static_cast<size_t>(in)];
    remap[i] = part.add_node(std::move(n));
  }
  for (const auto& p : g.params) {
    ParamSpec s;  // a model's starting values can be gigabytes: only the shape is kept
    s.name = p.name;
    s.shape = p.shape;
    s.value_id = remap[static_cast<size_t>(p.value_id)];
    part.params.push_back(std::move(s));
  }
  for (const auto& in : g.inputs) {
    if (!live[static_cast<size_t>(in.value_id)]) continue;
    part.inputs.push_back(in);
    part.inputs.back().value_id = remap[static_cast<size_t>(in.value_id)];
  }
  for (ValueId o : outputs) part.outputs.push_back(remap[static_cast<size_t>(o)]);
  prune_dead_nodes(part);  // also inside the recurrences, whose steps it copies
  return part;
}

}  // namespace

std::string out_of_axis(const std::string& where, double index, int axis, int64_t length) {
  std::ostringstream os;
  os.precision(17);
  os << where << ": index ";
  if (std::isnan(index)) os << "nan";
  else os << index;
  os << " is out of bounds for axis " << axis << ", which has "
     << length << (length == 1 ? " entry" : " entries");
  return os.str();
}

std::string not_whole(const std::string& where, double index) {
  std::ostringstream os;
  os.precision(17);
  os << where << ": a subscript must be a whole number, and " << index
     << " is real; write floor(...) to round it down";
  return os.str();
}

bool computes_subscript(const IRNode& n) {
  if (!n.subscripts.empty()) return true;
  return n.op == OpKind::Scan && n.scan_sub && n.scan_sub->graph &&
         has_subscripts(*n.scan_sub->graph);
}

void clear_subscripts(IRGraph& g) {
  for (auto& n : g.nodes) {
    n.subscripts.clear();
    if (n.scan_sub && n.scan_sub->graph) clear_subscripts(*n.scan_sub->graph);
  }
}

bool clear_subscripts_that_follow(IRGraph& g, ValueId p, size_t from) {
  bool any = !g.node(p).subscripts.empty();
  g.node(p).subscripts.clear();
  std::vector<char> follows(g.nodes.size(), 0);
  follows[static_cast<size_t>(p)] = 1;
  for (size_t i = from; i < g.nodes.size(); ++i) {
    IRNode& n = g.nodes[i];
    for (ValueId in : n.inputs) follows[i] = follows[i] || follows[static_cast<size_t>(in)];
    if (!follows[i] || !computes_subscript(n)) continue;
    any = true;
    n.subscripts.clear();
    if (n.op == OpKind::Scan) clear_subscripts(*n.scan_sub->graph);
  }
  return any;
}

std::string any_subscript(const IRGraph& g) {
  for (const auto& n : g.nodes) {
    if (!n.subscripts.empty()) return n.subscripts[0].where;
    if (n.op == OpKind::Scan && n.scan_sub && n.scan_sub->graph) {
      const std::string s = any_subscript(*n.scan_sub->graph);
      if (!s.empty()) return s;
    }
  }
  return "";
}

void judge_subscripts(IRGraph& g, IRGraph& open, bool data_may_change) {
  open = IRGraph{};
  if (!has_subscripts(g)) {
    clear_subscripts(g);
    return;
  }
  own_steps(g);
  std::vector<Range> r(g.nodes.size());
  for (const auto& p : g.params) {
    r[static_cast<size_t>(p.value_id)] = Interval{p.lower_bound, p.upper_bound, false};
  }
  for (const auto& in : g.inputs) {
    if (in.is_minibatch_index) {
      r[static_cast<size_t>(in.value_id)] =
          Interval{0.0, static_cast<double>(in.dataset_rows - 1), true};
    } else if (is_known_input(in)) {
      Range& at = r[static_cast<size_t>(in.value_id)];
      at = range_of(in.default_values);
      if (at && data_may_change) at = Interval{-INFINITY, INFINITY, false};
    }
  }
  settle_by_range(g, std::move(r));
  if (has_subscripts(g)) {
    IRGraph part = subscript_part(g);
    settle_known_subscripts(part, data_may_change);
    if (has_subscripts(part)) open = subscript_part(part);
  }
  clear_subscripts(g);
}

}  // namespace sel2metal
