#pragma once
#include "ir.hpp"
#include <stdexcept>
#include <utility>

namespace sel2metal {

inline ValueId ir_broadcast(IRGraph& g, ValueId x, Shape target);
inline ValueId ir_full(IRGraph& g, Shape s, double val);

inline ValueId ir_zeros(IRGraph& g, Shape s) { return ir_full(g, std::move(s), 0.0); }

inline ValueId ir_ones(IRGraph& g, Shape s) { return ir_full(g, std::move(s), 1.0); }

// One number over a whole shape. A small one is stored written out; from
// kLazyFullNumel values up it is the number and a Broadcast of it, so a graph
// with thousands of them over a large array does not hold thousands of copies
// (a 200-step ray march over 21,600 rays held 9 GB of them).
constexpr int64_t kLazyFullNumel = 4096;

inline ValueId ir_full(IRGraph& g, Shape s, double val) {
  int64_t n = shape_numel(s);
  if (n >= kLazyFullNumel) return ir_broadcast(g, g.add_const({}, {val}), std::move(s));
  return g.add_const(s, std::vector<double>(static_cast<size_t>(n), val));
}

inline bool ir_is_all_const(const IRGraph& g, ValueId v, double target) {
  const auto& n = g.node(v);
  if (n.op == OpKind::Broadcast && n.inputs.size() == 1) {   // what ir_full makes of a large one
    const IRNode* x = &g.node(n.inputs[0]);
    if (x->op == OpKind::Reshape && x->inputs.size() == 1) x = &g.node(x->inputs[0]);
    if (x->op == OpKind::Const && x->const_data.size() == 1) return x->const_data[0] == target;
  }
  if (n.op != OpKind::Const || n.const_data.empty()) return false;
  for (double x : n.const_data) {
    if (x != target) return false;
  }
  return true;
}

inline ValueId ir_unary(IRGraph& g, OpKind op, ValueId x) {
  IRNode n;
  n.op = op;
  n.shape = g.node(x).shape;
  n.inputs = {x};
  return g.add_node(std::move(n));
}

inline ValueId ir_binary(IRGraph& g, OpKind op, ValueId a, ValueId b) {
  Shape sa = g.node(a).shape;
  Shape sb = g.node(b).shape;
  if (sa != sb) {
    throw std::runtime_error(std::string("IR shape mismatch in ") + op_kind_name(op) + ": " +
                             format_shape(sa) + " vs " + format_shape(sb));
  }
  if (op == OpKind::Add) {
    if (ir_is_all_const(g, a, 0.0)) return b;
    if (ir_is_all_const(g, b, 0.0)) return a;
  } else if (op == OpKind::Mul) {
    if (ir_is_all_const(g, a, 0.0)) return a;
    if (ir_is_all_const(g, b, 0.0)) return b;
    if (ir_is_all_const(g, a, 1.0)) return b;
    if (ir_is_all_const(g, b, 1.0)) return a;
  }
  IRNode n;
  n.op = op;
  n.shape = std::move(sa);
  n.inputs = {a, b};
  return g.add_node(std::move(n));
}

inline ValueId ir_where(IRGraph& g, ValueId cond, ValueId t_val, ValueId f_val) {
  Shape sc = g.node(cond).shape;
  if (sc != g.node(t_val).shape || sc != g.node(f_val).shape) {
    throw std::runtime_error("IR shape mismatch in Where");
  }
  IRNode n;
  n.op = OpKind::Where;
  n.shape = std::move(sc);
  n.inputs = {cond, t_val, f_val};
  return g.add_node(std::move(n));
}

inline ValueId ir_reshape(IRGraph& g, ValueId x, Shape target) {
  Shape sx = g.node(x).shape;
  if (sx == target) return x;
  if (shape_numel(sx) != shape_numel(target)) {
    throw std::runtime_error("IR Reshape numel mismatch: " + format_shape(sx) + " -> " +
                             format_shape(target));
  }
  IRNode n;
  n.op = OpKind::Reshape;
  n.shape = std::move(target);
  n.inputs = {x};
  return g.add_node(std::move(n));
}

inline ValueId ir_broadcast(IRGraph& g, ValueId x, Shape target) {
  Shape sx = g.node(x).shape;
  if (sx == target) return x;
  if (sx.size() != target.size()) {
    if (sx.size() < target.size()) {
      Shape padded(target.size() - sx.size(), 1);
      padded.insert(padded.end(), sx.begin(), sx.end());
      x = ir_reshape(g, x, std::move(padded));
    } else {
      throw std::runtime_error("IR Broadcast rank mismatch: " + format_shape(sx) + " -> " +
                               format_shape(target));
    }
  }
  Shape sx2 = g.node(x).shape;
  for (size_t i = 0; i < target.size(); ++i) {
    if (sx2[i] != target[i] && sx2[i] != 1) {
      throw std::runtime_error("IR Broadcast incompatible shapes: " + format_shape(sx2) + " -> " +
                               format_shape(target));
    }
  }
  IRNode n;
  n.op = OpKind::Broadcast;
  n.shape = std::move(target);
  n.inputs = {x};
  return g.add_node(std::move(n));
}

inline ValueId ir_permute(IRGraph& g, ValueId x, const std::vector<int>& perm) {
  Shape sx = g.node(x).shape;
  if (perm.size() != sx.size()) {
    throw std::runtime_error("IR Permute rank mismatch");
  }
  bool identity = true;
  Shape out(sx.size());
  for (size_t i = 0; i < perm.size(); ++i) {
    if (perm[i] != static_cast<int>(i)) identity = false;
    out[i] = sx[static_cast<size_t>(perm[i])];
  }
  if (identity) return x;
  IRNode n;
  n.op = OpKind::Permute;
  n.shape = std::move(out);
  n.inputs = {x};
  n.perm = perm;
  return g.add_node(std::move(n));
}

inline ValueId ir_slice(IRGraph& g, ValueId x, int axis, int64_t start, int64_t end) {
  Shape sx = g.node(x).shape;
  if (axis < 0 || static_cast<size_t>(axis) >= sx.size()) {
    throw std::runtime_error("IR Slice axis out of range");
  }
  if (start == 0 && end == sx[static_cast<size_t>(axis)]) return x;
  if (start < 0 || end < start || end > sx[static_cast<size_t>(axis)]) {
    throw std::runtime_error("IR Slice bounds out of range");
  }
  IRNode n;
  n.op = OpKind::Slice;
  n.shape = std::move(sx);
  n.shape[static_cast<size_t>(axis)] = end - start;
  n.inputs = {x};
  n.axis = axis;
  n.slice_start = start;
  n.slice_end = end;
  return g.add_node(std::move(n));
}

inline ValueId ir_concat(IRGraph& g, const std::vector<ValueId>& xs, int axis) {
  if (xs.empty()) throw std::runtime_error("IR Concat requires >= 1 input");
  if (xs.size() == 1) return xs[0];
  Shape out = g.node(xs[0]).shape;
  int64_t total = out[static_cast<size_t>(axis)];
  for (size_t i = 1; i < xs.size(); ++i) {
    Shape si = g.node(xs[i]).shape;
    if (si.size() != out.size()) throw std::runtime_error("IR Concat rank mismatch");
    for (size_t d = 0; d < out.size(); ++d) {
      if (static_cast<int>(d) != axis && si[d] != out[d]) {
        throw std::runtime_error("IR Concat non-axis shape mismatch");
      }
    }
    total += si[static_cast<size_t>(axis)];
  }
  out[static_cast<size_t>(axis)] = total;
  IRNode n;
  n.op = OpKind::Concat;
  n.shape = std::move(out);
  n.inputs = xs;
  n.axis = axis;
  return g.add_node(std::move(n));
}

inline ValueId ir_gather(IRGraph& g, ValueId table, ValueId indices, int axis) {
  Shape st = g.node(table).shape;
  Shape si = g.node(indices).shape;
  if (axis < 0 || static_cast<size_t>(axis) >= st.size()) {
    throw std::runtime_error("IR Gather axis out of range");
  }
  Shape out;
  for (int d = 0; d < axis; ++d) out.push_back(st[static_cast<size_t>(d)]);
  for (int64_t d : si) out.push_back(d);
  for (size_t d = static_cast<size_t>(axis) + 1; d < st.size(); ++d) out.push_back(st[d]);
  IRNode n;
  n.op = OpKind::Gather;
  n.shape = std::move(out);
  n.inputs = {table, indices};
  n.axis = axis;
  return g.add_node(std::move(n));
}

inline ValueId ir_scatter_add(IRGraph& g, ValueId base, ValueId indices, ValueId updates,
                              int axis) {
  IRNode n;
  n.op = OpKind::ScatterAdd;
  n.shape = g.node(base).shape;
  n.inputs = {base, indices, updates};
  n.axis = axis;
  return g.add_node(std::move(n));
}

inline ValueId ir_one_hot(IRGraph& g, ValueId indices, int64_t num_classes) {
  Shape out = g.node(indices).shape;
  out.push_back(num_classes);
  IRNode n;
  n.op = OpKind::OneHot;
  n.shape = std::move(out);
  n.inputs = {indices};
  n.num_classes = num_classes;
  return g.add_node(std::move(n));
}

inline ValueId ir_matmul(IRGraph& g, ValueId a, ValueId b) {
  Shape sa = g.node(a).shape;
  Shape sb = g.node(b).shape;
  if (sa.size() != 2 || sb.size() != 2 || sa[1] != sb[0]) {
    throw std::runtime_error("IR MatMul shape mismatch: " + format_shape(sa) + " @ " +
                             format_shape(sb));
  }
  IRNode n;
  n.op = OpKind::MatMul;
  n.shape = {sa[0], sb[1]};
  n.inputs = {a, b};
  return g.add_node(std::move(n));
}

inline ValueId ir_bmm(IRGraph& g, ValueId a, ValueId b) {
  Shape sa = g.node(a).shape;
  Shape sb = g.node(b).shape;
  if (sa.size() != 3 || sb.size() != 3 || sa[0] != sb[0] || sa[2] != sb[1]) {
    throw std::runtime_error("IR BatchedMatMul shape mismatch: " + format_shape(sa) + " @ " +
                             format_shape(sb));
  }
  IRNode n;
  n.op = OpKind::BatchedMatMul;
  n.shape = {sa[0], sa[1], sb[2]};
  n.inputs = {a, b};
  return g.add_node(std::move(n));
}

inline ValueId ir_reduce(IRGraph& g, OpKind op, ValueId x, int axis, bool keepdims = false) {
  Shape sx = g.node(x).shape;
  if (axis < 0) axis += static_cast<int>(sx.size());
  if (axis < 0 || static_cast<size_t>(axis) >= sx.size()) {
    throw std::runtime_error("IR Reduce axis out of range");
  }
  Shape out;
  for (size_t i = 0; i < sx.size(); ++i) {
    if (static_cast<int>(i) == axis) {
      if (keepdims) out.push_back(1);
    } else {
      out.push_back(sx[i]);
    }
  }
  IRNode n;
  n.op = op;
  n.shape = std::move(out);
  n.inputs = {x};
  n.axis = axis;
  n.keepdims = keepdims;
  return g.add_node(std::move(n));
}

inline ValueId ir_argmax(IRGraph& g, ValueId x, int axis) {
  return ir_reduce(g, OpKind::ArgMax, x, axis, false);
}

inline ValueId ir_softmax(IRGraph& g, ValueId x, int axis) {
  Shape sx = g.node(x).shape;
  if (axis < 0) axis += static_cast<int>(sx.size());
  if (axis < 0 || static_cast<size_t>(axis) >= sx.size()) {
    throw std::runtime_error("IR Softmax axis out of range");
  }
  IRNode n;
  n.op = OpKind::Softmax;
  n.shape = std::move(sx);
  n.inputs = {x};
  n.axis = axis;
  return g.add_node(std::move(n));
}

inline Shape shape_with_unit_axis(const Shape& orig, int axis) {
  Shape s = orig;
  s[static_cast<size_t>(axis)] = 1;
  return s;
}

}  // namespace sel2metal
