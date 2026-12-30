#include "subscripts.hpp"
#include "autodiff.hpp"
#include "ast.hpp"
#include "exec_cpu.hpp"
#include "ir_ops.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace sel2metal {

const char* op_kind_name(OpKind k) {
  switch (k) {
    case OpKind::Input: return "Input";
    case OpKind::Param: return "Param";
    case OpKind::Const: return "Const";
    case OpKind::Neg: return "Neg";
    case OpKind::Exp: return "Exp";
    case OpKind::Log: return "Log";
    case OpKind::Log1p: return "Log1p";
    case OpKind::Expm1: return "Expm1";
    case OpKind::Sqrt: return "Sqrt";
    case OpKind::Sin: return "Sin";
    case OpKind::Cos: return "Cos";
    case OpKind::Tanh: return "Tanh";
    case OpKind::Erf: return "Erf";
    case OpKind::Sigmoid: return "Sigmoid";
    case OpKind::Softplus: return "Softplus";
    case OpKind::Relu: return "Relu";
    case OpKind::Abs: return "Abs";
    case OpKind::Floor: return "Floor";
    case OpKind::Sign: return "Sign";
    case OpKind::Step: return "Step";
    case OpKind::RngStep: return "RngStep";
    case OpKind::RngHi: return "RngHi";
    case OpKind::RngLo: return "RngLo";
    case OpKind::RngMod: return "RngMod";
    case OpKind::StopGrad: return "StopGrad";
    case OpKind::Add: return "Add";
    case OpKind::Sub: return "Sub";
    case OpKind::Mul: return "Mul";
    case OpKind::Div: return "Div";
    case OpKind::Mod: return "Mod";
    case OpKind::Atan2: return "Atan2";
    case OpKind::Pow: return "Pow";
    case OpKind::MaxElem: return "MaxElem";
    case OpKind::MinElem: return "MinElem";
    case OpKind::CmpEq: return "CmpEq";
    case OpKind::CmpNe: return "CmpNe";
    case OpKind::CmpLt: return "CmpLt";
    case OpKind::CmpLe: return "CmpLe";
    case OpKind::Where: return "Where";
    case OpKind::Reshape: return "Reshape";
    case OpKind::Broadcast: return "Broadcast";
    case OpKind::Permute: return "Permute";
    case OpKind::Slice: return "Slice";
    case OpKind::Concat: return "Concat";
    case OpKind::Gather: return "Gather";
    case OpKind::ScatterAdd: return "ScatterAdd";
    case OpKind::OneHot: return "OneHot";
    case OpKind::MatMul: return "MatMul";
    case OpKind::BatchedMatMul: return "BatchedMatMul";
    case OpKind::ReduceSum: return "ReduceSum";
    case OpKind::ReduceMax: return "ReduceMax";
    case OpKind::ReduceMin: return "ReduceMin";
    case OpKind::ReduceProd: return "ReduceProd";
    case OpKind::ReduceLse: return "ReduceLse";
    case OpKind::ArgMax: return "ArgMax";
    case OpKind::Softmax: return "Softmax";
    case OpKind::Scan: return "Scan";
    case OpKind::ScanBwd: return "ScanBwd";
  }
  return "Unknown";
}

namespace {
// The shortest text that reads back as the same number.
std::string exact_number(double v) {
  char text[40];
  for (int digits = 6; digits <= 17; ++digits) {
    std::snprintf(text, sizeof text, "%.*g", digits, v);
    if (std::strtod(text, nullptr) == v) break;
  }
  return text;
}
}  // namespace

std::string format_ir(const IRGraph& g, const std::string& header) {
  std::ostringstream os;
  if (!header.empty()) os << "; " << header << "\n";
  for (const auto& n : g.nodes) {
    os << "  %" << n.id << " : " << format_shape(n.shape) << " = " << op_kind_name(n.op);
    if (!n.name.empty()) os << " \"" << n.name << "\"";
    if (!n.inputs.empty()) {
      os << "(";
      for (size_t i = 0; i < n.inputs.size(); ++i) {
        if (i > 0) os << ", ";
        os << "%" << n.inputs[i];
      }
      os << ")";
    }
    if (n.op == OpKind::Const && n.const_data.size() <= 4) {
      os << " [";
      for (size_t i = 0; i < n.const_data.size(); ++i) {
        if (i > 0) os << ", ";
        os << exact_number(n.const_data[i]);
      }
      os << "]";
    } else if (n.op == OpKind::Const) {
      os << " [" << n.const_data.size() << " values, not shown]";
    }
    if (n.op == OpKind::ReduceSum || n.op == OpKind::ReduceMax || n.op == OpKind::ReduceMin ||
        n.op == OpKind::ReduceProd || n.op == OpKind::ReduceLse || n.op == OpKind::ArgMax ||
        n.op == OpKind::Softmax || n.op == OpKind::Gather || n.op == OpKind::ScatterAdd ||
        n.op == OpKind::Concat) {
      os << " {axis=" << n.axis << (n.keepdims ? ", keepdims=true" : "") << "}";
    } else if (n.op == OpKind::Slice) {
      os << " {axis=" << n.axis << ", " << n.slice_start << ".." << n.slice_end << "}";
    } else if (n.op == OpKind::Permute) {
      os << " {perm=[";
      for (size_t i = 0; i < n.perm.size(); ++i) {
        if (i > 0) os << ",";
        os << n.perm[i];
      }
      os << "]}";
    } else if (n.op == OpKind::Scan || n.op == OpKind::ScanBwd) {
      os << " {steps=" << n.scan_steps << ", lag=" << n.scan_lag << ", dim=" << n.scan_carry_dim
         << "}";
    }
    os << "\n";
  }
  if (!g.outputs.empty()) {
    os << "  outputs: ";
    for (size_t i = 0; i < g.outputs.size(); ++i) {
      if (i > 0) os << ", ";
      os << "%" << g.outputs[i];
    }
    os << "\n";
  }
  return os.str();
}

static ValueId expand_reduced(IRGraph& g, ValueId v, Shape orig_shape, int axis,
                              bool keepdims) {
  ValueId u = keepdims ? v : ir_reshape(g, v, shape_with_unit_axis(orig_shape, axis));
  return ir_broadcast(g, u, orig_shape);
}

std::vector<ValueId> build_vjp(IRGraph& g, ValueId output_id, ValueId seed_cotangent,
                               const std::vector<ValueId>& wrt_ids,
                               double vjp_sign_scale) {
  if (output_id < 0 || static_cast<size_t>(output_id) >= g.nodes.size()) {
    throw std::runtime_error("build_vjp: invalid output_id");
  }
  if (g.node(output_id).shape != g.node(seed_cotangent).shape) {
    throw std::runtime_error("build_vjp: seed_cotangent shape mismatch");
  }

  const int num_primal = output_id + 1;
  std::vector<std::optional<ValueId>> adj(static_cast<size_t>(num_primal));

  ValueId seed = seed_cotangent;
  if (vjp_sign_scale != 1.0) {
    ValueId sc = ir_full(g, g.node(seed).shape, vjp_sign_scale);
    seed = ir_binary(g, OpKind::Mul, seed, sc);
  }
  adj[static_cast<size_t>(output_id)] = seed;

  auto acc = [&](ValueId target, ValueId delta) {
    if (target < 0 || target >= num_primal) return;
    auto& slot = adj[static_cast<size_t>(target)];
    if (!slot.has_value()) {
      slot = delta;
    } else {
      slot = ir_binary(g, OpKind::Add, *slot, delta);
    }
  };

  for (int id = output_id; id >= 0; --id) {
    if (!adj[static_cast<size_t>(id)].has_value()) continue;
    ValueId dy = *adj[static_cast<size_t>(id)];
    IRNode n = g.node(id);

    switch (n.op) {
      case OpKind::Input:
      case OpKind::Param:
      case OpKind::Const:
      case OpKind::StopGrad:
      case OpKind::OneHot:
      case OpKind::CmpEq:
      case OpKind::CmpNe:
      case OpKind::CmpLt:
      case OpKind::CmpLe:
      case OpKind::Floor:
      case OpKind::Sign:
      case OpKind::Step:
      case OpKind::RngStep:
      case OpKind::RngHi:
      case OpKind::RngLo:
      case OpKind::RngMod:
      case OpKind::ArgMax:
        break;

      case OpKind::Neg:
        acc(n.inputs[0], ir_unary(g, OpKind::Neg, dy));
        break;

      case OpKind::Exp:
        acc(n.inputs[0], ir_binary(g, OpKind::Mul, dy, id));
        break;

      case OpKind::Expm1:
        acc(n.inputs[0], ir_binary(g, OpKind::Mul, dy, ir_unary(g, OpKind::Exp, n.inputs[0])));
        break;

      case OpKind::Log:
        acc(n.inputs[0], ir_binary(g, OpKind::Div, dy, n.inputs[0]));
        break;

      case OpKind::Log1p: {
        ValueId one = ir_ones(g, n.shape);
        acc(n.inputs[0], ir_binary(g, OpKind::Div, dy, ir_binary(g, OpKind::Add, one, n.inputs[0])));
        break;
      }

      case OpKind::Sqrt: {
        ValueId zero = ir_zeros(g, n.shape);
        ValueId two = ir_full(g, n.shape, 2.0);
        ValueId pos = ir_binary(g, OpKind::CmpLt, zero, id);
        ValueId safe_y = ir_where(g, pos, id, ir_ones(g, n.shape));
        ValueId raw = ir_binary(g, OpKind::Div, dy, ir_binary(g, OpKind::Mul, two, safe_y));
        acc(n.inputs[0], ir_where(g, pos, raw, zero));
        break;
      }

      case OpKind::Sin:
        acc(n.inputs[0], ir_binary(g, OpKind::Mul, dy, ir_unary(g, OpKind::Cos, n.inputs[0])));
        break;

      case OpKind::Cos:
        acc(n.inputs[0], ir_unary(g, OpKind::Neg,
                                  ir_binary(g, OpKind::Mul, dy,
                                            ir_unary(g, OpKind::Sin, n.inputs[0]))));
        break;

      case OpKind::Tanh: {
        ValueId one = ir_ones(g, n.shape);
        ValueId y2 = ir_binary(g, OpKind::Mul, id, id);
        acc(n.inputs[0], ir_binary(g, OpKind::Mul, dy, ir_binary(g, OpKind::Sub, one, y2)));
        break;
      }

      case OpKind::Erf: {
        ValueId x = n.inputs[0];
        ValueId x2 = ir_binary(g, OpKind::Mul, x, x);
        ValueId c = ir_full(g, n.shape, 1.12837916709551257390); // 2 / sqrt(pi)
        ValueId d = ir_binary(g, OpKind::Mul, c, ir_unary(g, OpKind::Exp, ir_unary(g, OpKind::Neg, x2)));
        acc(x, ir_binary(g, OpKind::Mul, dy, d));
        break;
      }

      case OpKind::Sigmoid: {
        ValueId one = ir_ones(g, n.shape);
        ValueId one_m_y = ir_binary(g, OpKind::Sub, one, id);
        acc(n.inputs[0], ir_binary(g, OpKind::Mul, dy, ir_binary(g, OpKind::Mul, id, one_m_y)));
        break;
      }

      case OpKind::Softplus: {
        ValueId sig = ir_unary(g, OpKind::Sigmoid, n.inputs[0]);
        acc(n.inputs[0], ir_binary(g, OpKind::Mul, dy, sig));
        break;
      }

      case OpKind::Relu: {
        ValueId st = ir_unary(g, OpKind::Step, n.inputs[0]);
        acc(n.inputs[0], ir_binary(g, OpKind::Mul, dy, st));
        break;
      }

      case OpKind::Abs: {
        ValueId sg = ir_unary(g, OpKind::Sign, n.inputs[0]);
        acc(n.inputs[0], ir_binary(g, OpKind::Mul, dy, sg));
        break;
      }

      case OpKind::Add:
        acc(n.inputs[0], dy);
        acc(n.inputs[1], dy);
        break;

      case OpKind::Sub:
        acc(n.inputs[0], dy);
        acc(n.inputs[1], ir_unary(g, OpKind::Neg, dy));
        break;

      case OpKind::Mul:
        acc(n.inputs[0], ir_binary(g, OpKind::Mul, dy, n.inputs[1]));
        acc(n.inputs[1], ir_binary(g, OpKind::Mul, dy, n.inputs[0]));
        break;

      case OpKind::Div: {
        ValueId a = n.inputs[0];
        ValueId b = n.inputs[1];
        acc(a, ir_binary(g, OpKind::Div, dy, b));
        ValueId b2 = ir_binary(g, OpKind::Mul, b, b);
        ValueId num = ir_binary(g, OpKind::Mul, dy, a);
        acc(b, ir_unary(g, OpKind::Neg, ir_binary(g, OpKind::Div, num, b2)));
        break;
      }

      case OpKind::Mod: {
        ValueId a = n.inputs[0];
        ValueId b = n.inputs[1];
        acc(a, dy);
        ValueId q = ir_unary(g, OpKind::Floor, ir_binary(g, OpKind::Div, a, b));
        acc(b, ir_unary(g, OpKind::Neg, ir_binary(g, OpKind::Mul, dy, q)));
        break;
      }

      case OpKind::Atan2: {
        ValueId y = n.inputs[0];
        ValueId x = n.inputs[1];
        ValueId r2 = ir_binary(g, OpKind::Add, ir_binary(g, OpKind::Mul, x, x),
                               ir_binary(g, OpKind::Mul, y, y));
        ValueId zero = ir_zeros(g, n.shape);
        ValueId pos = ir_binary(g, OpKind::CmpLt, zero, r2);
        ValueId safe_r2 = ir_where(g, pos, r2, ir_ones(g, n.shape));
        ValueId dy_in = ir_where(g, pos, ir_binary(g, OpKind::Div, ir_binary(g, OpKind::Mul, dy, x), safe_r2), zero);
        ValueId dx_in = ir_where(
            g, pos,
            ir_unary(g, OpKind::Neg,
                     ir_binary(g, OpKind::Div, ir_binary(g, OpKind::Mul, dy, y), safe_r2)),
            zero);
        acc(y, dy_in);
        acc(x, dx_in);
        break;
      }

      case OpKind::Pow: {
        ValueId a = n.inputs[0];
        ValueId b = n.inputs[1];
        const IRNode& bn = g.node(b);
        bool uniform_const_exp = false;
        double p_val = 0.0;
        if (bn.op == OpKind::Const && !bn.const_data.empty()) {
          p_val = bn.const_data[0];
          uniform_const_exp = true;
          for (double v : bn.const_data) {
            if (v != p_val) {
              uniform_const_exp = false;
              break;
            }
          }
        } else if (bn.op == OpKind::Broadcast) {
          const IRNode& inner = g.node(bn.inputs[0]);
          if (inner.op == OpKind::Const && inner.const_data.size() == 1) {
            p_val = inner.const_data[0];
            uniform_const_exp = true;
          } else if (inner.op == OpKind::Reshape) {
            const IRNode& inner2 = g.node(inner.inputs[0]);
            if (inner2.op == OpKind::Const && inner2.const_data.size() == 1) {
              p_val = inner2.const_data[0];
              uniform_const_exp = true;
            }
          }
        }

        if (uniform_const_exp) {
          if (p_val == 0.0) {
            // da = 0
          } else if (p_val == 1.0) {
            acc(a, dy);
          } else if (p_val == 2.0) {
            ValueId two = ir_full(g, n.shape, 2.0);
            acc(a, ir_binary(g, OpKind::Mul, dy, ir_binary(g, OpKind::Mul, two, a)));
          } else {
            ValueId pc = ir_full(g, n.shape, p_val);
            ValueId pm1 = ir_full(g, n.shape, p_val - 1.0);
            ValueId ap = ir_binary(g, OpKind::Pow, a, pm1);
            acc(a, ir_binary(g, OpKind::Mul, dy, ir_binary(g, OpKind::Mul, pc, ap)));
          }
        } else {
          ValueId one = ir_ones(g, n.shape);
          ValueId bm1 = ir_binary(g, OpKind::Sub, b, one);
          ValueId ap = ir_binary(g, OpKind::Pow, a, bm1);
          acc(a, ir_binary(g, OpKind::Mul, dy, ir_binary(g, OpKind::Mul, b, ap)));

          ValueId zero = ir_zeros(g, n.shape);
          ValueId pos = ir_binary(g, OpKind::CmpLt, zero, a);
          ValueId safe_a = ir_where(g, pos, a, one);
          ValueId lna = ir_unary(g, OpKind::Log, safe_a);
          acc(b, ir_binary(g, OpKind::Mul, dy, ir_binary(g, OpKind::Mul, id, lna)));
        }
        break;
      }

      case OpKind::MaxElem: {
        ValueId a = n.inputs[0];
        ValueId b = n.inputs[1];
        ValueId gt = ir_binary(g, OpKind::CmpLt, b, a);
        ValueId eq = ir_binary(g, OpKind::CmpEq, a, b);
        ValueId half = ir_full(g, n.shape, 0.5);
        ValueId one = ir_ones(g, n.shape);
        ValueId wa = ir_binary(g, OpKind::Add, gt, ir_binary(g, OpKind::Mul, half, eq));
        ValueId wb = ir_binary(g, OpKind::Sub, one, wa);
        acc(a, ir_binary(g, OpKind::Mul, dy, wa));
        acc(b, ir_binary(g, OpKind::Mul, dy, wb));
        break;
      }

      case OpKind::MinElem: {
        ValueId a = n.inputs[0];
        ValueId b = n.inputs[1];
        ValueId lt = ir_binary(g, OpKind::CmpLt, a, b);
        ValueId eq = ir_binary(g, OpKind::CmpEq, a, b);
        ValueId half = ir_full(g, n.shape, 0.5);
        ValueId one = ir_ones(g, n.shape);
        ValueId wa = ir_binary(g, OpKind::Add, lt, ir_binary(g, OpKind::Mul, half, eq));
        ValueId wb = ir_binary(g, OpKind::Sub, one, wa);
        acc(a, ir_binary(g, OpKind::Mul, dy, wa));
        acc(b, ir_binary(g, OpKind::Mul, dy, wb));
        break;
      }

      case OpKind::Where: {
        ValueId zero = ir_zeros(g, n.shape);
        acc(n.inputs[1], ir_where(g, n.inputs[0], dy, zero));
        acc(n.inputs[2], ir_where(g, n.inputs[0], zero, dy));
        break;
      }

      case OpKind::Reshape:
        acc(n.inputs[0], ir_reshape(g, dy, g.node(n.inputs[0]).shape));
        break;

      case OpKind::Broadcast: {
        Shape sx = g.node(n.inputs[0]).shape;
        ValueId cur = dy;
        for (size_t d = 0; d < sx.size(); ++d) {
          if (sx[d] == 1 && n.shape[d] > 1) {
            cur = ir_reduce(g, OpKind::ReduceSum, cur, static_cast<int>(d), /*keepdims=*/true);
          }
        }
        acc(n.inputs[0], cur);
        break;
      }

      case OpKind::Permute: {
        std::vector<int> inv(n.perm.size());
        for (size_t i = 0; i < n.perm.size(); ++i) {
          inv[static_cast<size_t>(n.perm[i])] = static_cast<int>(i);
        }
        acc(n.inputs[0], ir_permute(g, dy, inv));
        break;
      }

      case OpKind::Slice: {
        Shape sx = g.node(n.inputs[0]).shape;
        int64_t total = sx[static_cast<size_t>(n.axis)];
        std::vector<ValueId> parts;
        if (n.slice_start > 0) {
          Shape s_pre = sx;
          s_pre[static_cast<size_t>(n.axis)] = n.slice_start;
          parts.push_back(ir_zeros(g, s_pre));
        }
        parts.push_back(dy);
        if (n.slice_end < total) {
          Shape s_post = sx;
          s_post[static_cast<size_t>(n.axis)] = total - n.slice_end;
          parts.push_back(ir_zeros(g, s_post));
        }
        acc(n.inputs[0], ir_concat(g, parts, n.axis));
        break;
      }

      case OpKind::Concat: {
        int64_t off = 0;
        for (ValueId inp : n.inputs) {
          int64_t len = g.node(inp).shape[static_cast<size_t>(n.axis)];
          acc(inp, ir_slice(g, dy, n.axis, off, off + len));
          off += len;
        }
        break;
      }

      case OpKind::Gather: {
        ValueId table = n.inputs[0];
        ValueId indices = n.inputs[1];
        ValueId zero_tbl = ir_zeros(g, g.node(table).shape);
        acc(table, ir_scatter_add(g, zero_tbl, indices, dy, n.axis));
        break;
      }

      case OpKind::ScatterAdd: {
        acc(n.inputs[0], dy);
        acc(n.inputs[2], ir_gather(g, dy, n.inputs[1], n.axis));
        break;
      }

      case OpKind::MatMul: {
        ValueId a = n.inputs[0];
        ValueId b = n.inputs[1];
        acc(a, ir_matmul(g, dy, ir_permute(g, b, {1, 0})));
        acc(b, ir_matmul(g, ir_permute(g, a, {1, 0}), dy));
        break;
      }

      case OpKind::BatchedMatMul: {
        ValueId a = n.inputs[0];
        ValueId b = n.inputs[1];
        acc(a, ir_bmm(g, dy, ir_permute(g, b, {0, 2, 1})));
        acc(b, ir_bmm(g, ir_permute(g, a, {0, 2, 1}), dy));
        break;
      }

      case OpKind::ReduceSum: {
        Shape sx = g.node(n.inputs[0]).shape;
        acc(n.inputs[0], expand_reduced(g, dy, sx, n.axis, n.keepdims));
        break;
      }

      case OpKind::ReduceMax:
      case OpKind::ReduceMin: {
        ValueId x = n.inputs[0];
        Shape sx = g.node(x).shape;
        ValueId y_exp = expand_reduced(g, id, sx, n.axis, n.keepdims);
        ValueId dy_exp = expand_reduced(g, dy, sx, n.axis, n.keepdims);
        ValueId mask = ir_binary(g, OpKind::CmpEq, x, y_exp);
        ValueId cnt = ir_broadcast(g, ir_reduce(g, OpKind::ReduceSum, mask, n.axis, true), sx);
        ValueId dx = ir_binary(g, OpKind::Div, ir_binary(g, OpKind::Mul, dy_exp, mask), cnt);
        acc(x, dx);
        break;
      }

      case OpKind::ReduceProd: {
        ValueId x = n.inputs[0];
        Shape sx = g.node(x).shape;
        ValueId zero = ir_zeros(g, sx);
        ValueId one = ir_ones(g, sx);
        ValueId zmask = ir_binary(g, OpKind::CmpEq, x, zero);
        ValueId nz_cnt = ir_broadcast(g, ir_reduce(g, OpKind::ReduceSum, zmask, n.axis, true), sx);
        ValueId safe_x = ir_where(g, zmask, one, x);
        ValueId prod_nz =
            ir_broadcast(g, ir_reduce(g, OpKind::ReduceProd, safe_x, n.axis, true), sx);
        ValueId grad_no_z = ir_binary(g, OpKind::Div, prod_nz, safe_x);
        ValueId grad_one_z = ir_where(g, zmask, prod_nz, zero);
        ValueId is_no_z = ir_binary(g, OpKind::CmpEq, nz_cnt, zero);
        ValueId is_one_z = ir_binary(g, OpKind::CmpEq, nz_cnt, one);
        ValueId g_val = ir_where(g, is_no_z, grad_no_z, ir_where(g, is_one_z, grad_one_z, zero));
        ValueId dy_exp = expand_reduced(g, dy, sx, n.axis, n.keepdims);
        acc(x, ir_binary(g, OpKind::Mul, dy_exp, g_val));
        break;
      }

      case OpKind::ReduceLse: {
        ValueId x = n.inputs[0];
        Shape sx = g.node(x).shape;
        ValueId dy_exp = expand_reduced(g, dy, sx, n.axis, n.keepdims);
        ValueId sm = ir_softmax(g, x, n.axis);
        acc(x, ir_binary(g, OpKind::Mul, dy_exp, sm));
        break;
      }

      case OpKind::Softmax: {
        ValueId x = n.inputs[0];
        Shape sx = g.node(x).shape;
        ValueId ydy = ir_binary(g, OpKind::Mul, id, dy);
        ValueId sum_ydy = ir_broadcast(g, ir_reduce(g, OpKind::ReduceSum, ydy, n.axis, true), sx);
        ValueId dx = ir_binary(g, OpKind::Mul, id, ir_binary(g, OpKind::Sub, dy, sum_ydy));
        acc(x, dx);
        break;
      }

      case OpKind::Scan: {
        const auto& fwd_sub = *n.scan_sub;
        auto bwd_sub = std::make_shared<ScanSubgraph>();
        bwd_sub->graph = std::make_shared<IRGraph>(*fwd_sub.graph);
        bwd_sub->carry_in = fwd_sub.carry_in;
        bwd_sub->seq_in = fwd_sub.seq_in;
        bwd_sub->cap_in = fwd_sub.cap_in;
        bwd_sub->step_out = fwd_sub.step_out;

        IRNode dy_node;
        dy_node.op = OpKind::Input;
        dy_node.name = "__scan_dy_in";
        dy_node.shape = {n.scan_carry_dim};
        bwd_sub->dy_in = bwd_sub->graph->add_node(std::move(dy_node));

        std::vector<ValueId> wrt;
        wrt.push_back(bwd_sub->carry_in);
        for (ValueId sid : bwd_sub->seq_in) wrt.push_back(sid);
        for (ValueId cid : bwd_sub->cap_in) wrt.push_back(cid);

        std::vector<ValueId> bwd_grads =
            build_vjp(*bwd_sub->graph, bwd_sub->step_out, bwd_sub->dy_in, wrt, 1.0);
        bwd_sub->d_carry_out = bwd_grads[0];
        size_t idx = 1;
        for (size_t m = 0; m < bwd_sub->seq_in.size(); ++m) {
          bwd_sub->d_seq_out.push_back(bwd_grads[idx++]);
        }
        for (size_t c = 0; c < bwd_sub->cap_in.size(); ++c) {
          bwd_sub->d_cap_out.push_back(bwd_grads[idx++]);
        }
        bwd_sub->graph->outputs = bwd_grads;

        int64_t total_elems = shape_numel(g.node(n.inputs[0]).shape);
        for (int m = 0; m < n.scan_num_seqs; ++m) {
          total_elems += shape_numel(g.node(n.inputs[static_cast<size_t>(1 + m)]).shape);
        }
        for (int c = 0; c < n.scan_num_caps; ++c) {
          total_elems +=
              shape_numel(g.node(n.inputs[static_cast<size_t>(1 + n.scan_num_seqs + c)]).shape);
        }

        IRNode bwd_node;
        bwd_node.op = OpKind::ScanBwd;
        bwd_node.shape = {total_elems};
        bwd_node.inputs.push_back(n.inputs[0]);
        bwd_node.inputs.push_back(id);
        bwd_node.inputs.push_back(dy);
        for (size_t k = 1; k < n.inputs.size(); ++k) {
          bwd_node.inputs.push_back(n.inputs[k]);
        }
        bwd_node.scan_steps = n.scan_steps;
        bwd_node.scan_lag = n.scan_lag;
        bwd_node.scan_carry_dim = n.scan_carry_dim;
        bwd_node.scan_num_seqs = n.scan_num_seqs;
        bwd_node.scan_num_caps = n.scan_num_caps;
        bwd_node.scan_sub = bwd_sub;
        ValueId packed = g.add_node(std::move(bwd_node));

        int64_t offset = 0;
        for (size_t k = 0; k < n.inputs.size(); ++k) {
          Shape sk = g.node(n.inputs[k]).shape;
          int64_t len = shape_numel(sk);
          ValueId sl = ir_slice(g, packed, 0, offset, offset + len);
          acc(n.inputs[k], ir_reshape(g, sl, sk));
          offset += len;
        }
        break;
      }

      case OpKind::ScanBwd:
        throw std::runtime_error("Second-order differentiation through ScanBwd is not supported");
    }
  }

  std::vector<ValueId> results;
  results.reserve(wrt_ids.size());
  for (ValueId w : wrt_ids) {
    if (w >= 0 && w < num_primal && adj[static_cast<size_t>(w)].has_value()) {
      results.push_back(*adj[static_cast<size_t>(w)]);
    } else {
      results.push_back(ir_zeros(g, g.node(w).shape));
    }
  }
  return results;
}

std::optional<ValueId> build_jvp(IRGraph& g, ValueId wrt_id, ValueId tangent_id,
                                 ValueId target_id, double jvp_sign_scale) {
  if (wrt_id < 0 || static_cast<size_t>(wrt_id) >= g.nodes.size() ||
      tangent_id < 0 || static_cast<size_t>(tangent_id) >= g.nodes.size() ||
      target_id < 0 || static_cast<size_t>(target_id) >= g.nodes.size()) {
    throw std::runtime_error("build_jvp: invalid ValueId");
  }
  if (g.node(wrt_id).shape != g.node(tangent_id).shape) {
    throw std::runtime_error("build_jvp: tangent_id shape mismatch");
  }
  if (target_id < wrt_id) {
    return ir_zeros(g, g.node(target_id).shape);
  }

  std::vector<std::optional<ValueId>> tan(static_cast<size_t>(target_id + 1));
  ValueId seed = tangent_id;
  if (jvp_sign_scale != 1.0) {
    ValueId sc = ir_full(g, g.node(seed).shape, jvp_sign_scale);
    seed = ir_binary(g, OpKind::Mul, seed, sc);
  }
  tan[static_cast<size_t>(wrt_id)] = seed;

  auto has_t = [&](ValueId v) -> bool {
    return v >= 0 && v <= target_id && tan[static_cast<size_t>(v)].has_value();
  };
  auto get_t = [&](ValueId v) -> ValueId {
    if (has_t(v)) return *tan[static_cast<size_t>(v)];
    return ir_zeros(g, g.node(v).shape);
  };

  for (int id = wrt_id + 1; id <= target_id; ++id) {
    IRNode n = g.node(id);
    bool any_active = false;
    for (ValueId inp : n.inputs) {
      if (has_t(inp)) {
        any_active = true;
        break;
      }
    }
    if (!any_active) continue;

    switch (n.op) {
      case OpKind::Input:
      case OpKind::Param:
      case OpKind::Const:
      case OpKind::StopGrad:
      case OpKind::OneHot:
      case OpKind::CmpEq:
      case OpKind::CmpNe:
      case OpKind::CmpLt:
      case OpKind::CmpLe:
      case OpKind::Floor:
      case OpKind::Sign:
      case OpKind::Step:
      case OpKind::RngStep:
      case OpKind::RngHi:
      case OpKind::RngLo:
      case OpKind::RngMod:
      case OpKind::ArgMax:
        break;

      case OpKind::Neg:
        tan[static_cast<size_t>(id)] = ir_unary(g, OpKind::Neg, get_t(n.inputs[0]));
        break;

      case OpKind::Exp:
        tan[static_cast<size_t>(id)] = ir_binary(g, OpKind::Mul, id, get_t(n.inputs[0]));
        break;

      case OpKind::Expm1:
        tan[static_cast<size_t>(id)] =
            ir_binary(g, OpKind::Mul, ir_unary(g, OpKind::Exp, n.inputs[0]), get_t(n.inputs[0]));
        break;

      case OpKind::Log:
        tan[static_cast<size_t>(id)] = ir_binary(g, OpKind::Div, get_t(n.inputs[0]), n.inputs[0]);
        break;

      case OpKind::Log1p: {
        ValueId one = ir_ones(g, n.shape);
        tan[static_cast<size_t>(id)] =
            ir_binary(g, OpKind::Div, get_t(n.inputs[0]),
                      ir_binary(g, OpKind::Add, one, n.inputs[0]));
        break;
      }

      case OpKind::Sqrt: {
        ValueId zero = ir_zeros(g, n.shape);
        ValueId two = ir_full(g, n.shape, 2.0);
        ValueId pos = ir_binary(g, OpKind::CmpLt, zero, id);
        ValueId safe_y = ir_where(g, pos, id, ir_ones(g, n.shape));
        ValueId raw =
            ir_binary(g, OpKind::Div, get_t(n.inputs[0]), ir_binary(g, OpKind::Mul, two, safe_y));
        tan[static_cast<size_t>(id)] = ir_where(g, pos, raw, zero);
        break;
      }

      case OpKind::Sin:
        tan[static_cast<size_t>(id)] =
            ir_binary(g, OpKind::Mul, ir_unary(g, OpKind::Cos, n.inputs[0]), get_t(n.inputs[0]));
        break;

      case OpKind::Cos:
        tan[static_cast<size_t>(id)] = ir_unary(
            g, OpKind::Neg,
            ir_binary(g, OpKind::Mul, ir_unary(g, OpKind::Sin, n.inputs[0]), get_t(n.inputs[0])));
        break;

      case OpKind::Tanh: {
        ValueId one = ir_ones(g, n.shape);
        ValueId y2 = ir_binary(g, OpKind::Mul, id, id);
        tan[static_cast<size_t>(id)] =
            ir_binary(g, OpKind::Mul, ir_binary(g, OpKind::Sub, one, y2), get_t(n.inputs[0]));
        break;
      }

      case OpKind::Erf: {
        ValueId x = n.inputs[0];
        ValueId x2 = ir_binary(g, OpKind::Mul, x, x);
        ValueId c = ir_full(g, n.shape, 1.12837916709551257390);
        ValueId d = ir_binary(g, OpKind::Mul, c,
                              ir_unary(g, OpKind::Exp, ir_unary(g, OpKind::Neg, x2)));
        tan[static_cast<size_t>(id)] = ir_binary(g, OpKind::Mul, d, get_t(x));
        break;
      }

      case OpKind::Sigmoid: {
        ValueId one = ir_ones(g, n.shape);
        ValueId one_m_y = ir_binary(g, OpKind::Sub, one, id);
        tan[static_cast<size_t>(id)] =
            ir_binary(g, OpKind::Mul, ir_binary(g, OpKind::Mul, id, one_m_y), get_t(n.inputs[0]));
        break;
      }

      case OpKind::Softplus:
        tan[static_cast<size_t>(id)] = ir_binary(
            g, OpKind::Mul, ir_unary(g, OpKind::Sigmoid, n.inputs[0]), get_t(n.inputs[0]));
        break;

      case OpKind::Relu:
        tan[static_cast<size_t>(id)] =
            ir_binary(g, OpKind::Mul, ir_unary(g, OpKind::Step, n.inputs[0]), get_t(n.inputs[0]));
        break;

      case OpKind::Abs:
        tan[static_cast<size_t>(id)] =
            ir_binary(g, OpKind::Mul, ir_unary(g, OpKind::Sign, n.inputs[0]), get_t(n.inputs[0]));
        break;

      case OpKind::Add: {
        ValueId a = n.inputs[0], b = n.inputs[1];
        if (has_t(a) && has_t(b)) {
          tan[static_cast<size_t>(id)] = ir_binary(g, OpKind::Add, get_t(a), get_t(b));
        } else if (has_t(a)) {
          tan[static_cast<size_t>(id)] = get_t(a);
        } else {
          tan[static_cast<size_t>(id)] = get_t(b);
        }
        break;
      }

      case OpKind::Sub: {
        ValueId a = n.inputs[0], b = n.inputs[1];
        if (has_t(a) && has_t(b)) {
          tan[static_cast<size_t>(id)] = ir_binary(g, OpKind::Sub, get_t(a), get_t(b));
        } else if (has_t(a)) {
          tan[static_cast<size_t>(id)] = get_t(a);
        } else {
          tan[static_cast<size_t>(id)] = ir_unary(g, OpKind::Neg, get_t(b));
        }
        break;
      }

      case OpKind::Mul: {
        ValueId a = n.inputs[0], b = n.inputs[1];
        if (has_t(a) && has_t(b)) {
          tan[static_cast<size_t>(id)] =
              ir_binary(g, OpKind::Add, ir_binary(g, OpKind::Mul, get_t(a), b),
                        ir_binary(g, OpKind::Mul, a, get_t(b)));
        } else if (has_t(a)) {
          tan[static_cast<size_t>(id)] = ir_binary(g, OpKind::Mul, get_t(a), b);
        } else {
          tan[static_cast<size_t>(id)] = ir_binary(g, OpKind::Mul, a, get_t(b));
        }
        break;
      }

      case OpKind::Div: {
        ValueId a = n.inputs[0], b = n.inputs[1];
        if (has_t(a) && !has_t(b)) {
          tan[static_cast<size_t>(id)] = ir_binary(g, OpKind::Div, get_t(a), b);
        } else if (!has_t(a) && has_t(b)) {
          ValueId b2 = ir_binary(g, OpKind::Mul, b, b);
          tan[static_cast<size_t>(id)] =
              ir_unary(g, OpKind::Neg,
                       ir_binary(g, OpKind::Div, ir_binary(g, OpKind::Mul, a, get_t(b)), b2));
        } else {
          ValueId b2 = ir_binary(g, OpKind::Mul, b, b);
          ValueId t1 = ir_binary(g, OpKind::Div, get_t(a), b);
          ValueId t2 = ir_binary(g, OpKind::Div, ir_binary(g, OpKind::Mul, a, get_t(b)), b2);
          tan[static_cast<size_t>(id)] = ir_binary(g, OpKind::Sub, t1, t2);
        }
        break;
      }

      case OpKind::Mod: {
        ValueId a = n.inputs[0], b = n.inputs[1];
        std::optional<ValueId> cur;
        if (has_t(a)) cur = get_t(a);
        if (has_t(b)) {
          ValueId q = ir_unary(g, OpKind::Floor, ir_binary(g, OpKind::Div, a, b));
          ValueId tb = ir_unary(g, OpKind::Neg, ir_binary(g, OpKind::Mul, q, get_t(b)));
          cur = cur.has_value() ? ir_binary(g, OpKind::Add, *cur, tb) : tb;
        }
        tan[static_cast<size_t>(id)] = cur;
        break;
      }

      case OpKind::Atan2: {
        ValueId y = n.inputs[0], x = n.inputs[1];
        ValueId r2 = ir_binary(g, OpKind::Add, ir_binary(g, OpKind::Mul, x, x),
                               ir_binary(g, OpKind::Mul, y, y));
        ValueId zero = ir_zeros(g, n.shape);
        ValueId pos = ir_binary(g, OpKind::CmpLt, zero, r2);
        ValueId safe_r2 = ir_where(g, pos, r2, ir_ones(g, n.shape));
        ValueId num = zero;
        if (has_t(y) && has_t(x)) {
          num = ir_binary(g, OpKind::Sub, ir_binary(g, OpKind::Mul, x, get_t(y)),
                          ir_binary(g, OpKind::Mul, y, get_t(x)));
        } else if (has_t(y)) {
          num = ir_binary(g, OpKind::Mul, x, get_t(y));
        } else {
          num = ir_unary(g, OpKind::Neg, ir_binary(g, OpKind::Mul, y, get_t(x)));
        }
        tan[static_cast<size_t>(id)] =
            ir_where(g, pos, ir_binary(g, OpKind::Div, num, safe_r2), zero);
        break;
      }

      case OpKind::Pow: {
        ValueId a = n.inputs[0], b = n.inputs[1];
        const IRNode& bn = g.node(b);
        bool uniform_const_exp = false;
        double p_val = 0.0;
        if (!has_t(b)) {
          if (bn.op == OpKind::Const && !bn.const_data.empty()) {
            p_val = bn.const_data[0];
            uniform_const_exp = true;
            for (double v : bn.const_data) {
              if (v != p_val) {
                uniform_const_exp = false;
                break;
              }
            }
          } else if (bn.op == OpKind::Broadcast) {
            const IRNode& inner = g.node(bn.inputs[0]);
            if (inner.op == OpKind::Const && inner.const_data.size() == 1) {
              p_val = inner.const_data[0];
              uniform_const_exp = true;
            } else if (inner.op == OpKind::Reshape) {
              const IRNode& inner2 = g.node(inner.inputs[0]);
              if (inner2.op == OpKind::Const && inner2.const_data.size() == 1) {
                p_val = inner2.const_data[0];
                uniform_const_exp = true;
              }
            }
          }
        }
        if (uniform_const_exp) {
          if (p_val == 0.0) {
            // tangent is 0
          } else if (p_val == 1.0) {
            tan[static_cast<size_t>(id)] = get_t(a);
          } else if (p_val == 2.0) {
            ValueId two = ir_full(g, n.shape, 2.0);
            tan[static_cast<size_t>(id)] =
                ir_binary(g, OpKind::Mul, ir_binary(g, OpKind::Mul, two, a), get_t(a));
          } else {
            ValueId pc = ir_full(g, n.shape, p_val);
            ValueId pm1 = ir_full(g, n.shape, p_val - 1.0);
            ValueId ap = ir_binary(g, OpKind::Pow, a, pm1);
            tan[static_cast<size_t>(id)] =
                ir_binary(g, OpKind::Mul, ir_binary(g, OpKind::Mul, pc, ap), get_t(a));
          }
        } else {
          std::optional<ValueId> cur;
          if (has_t(a)) {
            ValueId one = ir_ones(g, n.shape);
            ValueId bm1 = ir_binary(g, OpKind::Sub, b, one);
            ValueId ap = ir_binary(g, OpKind::Pow, a, bm1);
            cur = ir_binary(g, OpKind::Mul, ir_binary(g, OpKind::Mul, b, ap), get_t(a));
          }
          if (has_t(b)) {
            ValueId zero = ir_zeros(g, n.shape);
            ValueId one = ir_ones(g, n.shape);
            ValueId pos = ir_binary(g, OpKind::CmpLt, zero, a);
            ValueId safe_a = ir_where(g, pos, a, one);
            ValueId lna = ir_unary(g, OpKind::Log, safe_a);
            ValueId tb = ir_binary(g, OpKind::Mul, ir_binary(g, OpKind::Mul, id, lna), get_t(b));
            cur = cur.has_value() ? ir_binary(g, OpKind::Add, *cur, tb) : tb;
          }
          tan[static_cast<size_t>(id)] = cur;
        }
        break;
      }

      case OpKind::MaxElem: {
        ValueId a = n.inputs[0], b = n.inputs[1];
        ValueId gt = ir_binary(g, OpKind::CmpLt, b, a);
        ValueId eq = ir_binary(g, OpKind::CmpEq, a, b);
        ValueId half = ir_full(g, n.shape, 0.5);
        ValueId one = ir_ones(g, n.shape);
        ValueId wa = ir_binary(g, OpKind::Add, gt, ir_binary(g, OpKind::Mul, half, eq));
        ValueId wb = ir_binary(g, OpKind::Sub, one, wa);
        tan[static_cast<size_t>(id)] =
            ir_binary(g, OpKind::Add, ir_binary(g, OpKind::Mul, wa, get_t(a)),
                      ir_binary(g, OpKind::Mul, wb, get_t(b)));
        break;
      }

      case OpKind::MinElem: {
        ValueId a = n.inputs[0], b = n.inputs[1];
        ValueId lt = ir_binary(g, OpKind::CmpLt, a, b);
        ValueId eq = ir_binary(g, OpKind::CmpEq, a, b);
        ValueId half = ir_full(g, n.shape, 0.5);
        ValueId one = ir_ones(g, n.shape);
        ValueId wa = ir_binary(g, OpKind::Add, lt, ir_binary(g, OpKind::Mul, half, eq));
        ValueId wb = ir_binary(g, OpKind::Sub, one, wa);
        tan[static_cast<size_t>(id)] =
            ir_binary(g, OpKind::Add, ir_binary(g, OpKind::Mul, wa, get_t(a)),
                      ir_binary(g, OpKind::Mul, wb, get_t(b)));
        break;
      }

      case OpKind::Where: {
        if (has_t(n.inputs[1]) || has_t(n.inputs[2])) {
          tan[static_cast<size_t>(id)] =
              ir_where(g, n.inputs[0], get_t(n.inputs[1]), get_t(n.inputs[2]));
        }
        break;
      }

      case OpKind::Reshape:
        tan[static_cast<size_t>(id)] = ir_reshape(g, get_t(n.inputs[0]), n.shape);
        break;

      case OpKind::Broadcast:
        tan[static_cast<size_t>(id)] = ir_broadcast(g, get_t(n.inputs[0]), n.shape);
        break;

      case OpKind::Permute:
        tan[static_cast<size_t>(id)] = ir_permute(g, get_t(n.inputs[0]), n.perm);
        break;

      case OpKind::Slice:
        tan[static_cast<size_t>(id)] =
            ir_slice(g, get_t(n.inputs[0]), n.axis, n.slice_start, n.slice_end);
        break;

      case OpKind::Concat: {
        std::vector<ValueId> parts;
        parts.reserve(n.inputs.size());
        for (ValueId inp : n.inputs) parts.push_back(get_t(inp));
        tan[static_cast<size_t>(id)] = ir_concat(g, parts, n.axis);
        break;
      }

      case OpKind::Gather:
        if (has_t(n.inputs[0])) {
          tan[static_cast<size_t>(id)] = ir_gather(g, get_t(n.inputs[0]), n.inputs[1], n.axis);
        }
        break;

      case OpKind::ScatterAdd:
        if (has_t(n.inputs[2])) {
          tan[static_cast<size_t>(id)] =
              ir_scatter_add(g, get_t(n.inputs[0]), n.inputs[1], get_t(n.inputs[2]), n.axis);
        } else if (has_t(n.inputs[0])) {
          tan[static_cast<size_t>(id)] = get_t(n.inputs[0]);
        }
        break;

      case OpKind::MatMul: {
        ValueId a = n.inputs[0], b = n.inputs[1];
        if (has_t(a) && has_t(b)) {
          tan[static_cast<size_t>(id)] =
              ir_binary(g, OpKind::Add, ir_matmul(g, get_t(a), b), ir_matmul(g, a, get_t(b)));
        } else if (has_t(a)) {
          tan[static_cast<size_t>(id)] = ir_matmul(g, get_t(a), b);
        } else {
          tan[static_cast<size_t>(id)] = ir_matmul(g, a, get_t(b));
        }
        break;
      }

      case OpKind::BatchedMatMul: {
        ValueId a = n.inputs[0], b = n.inputs[1];
        if (has_t(a) && has_t(b)) {
          tan[static_cast<size_t>(id)] =
              ir_binary(g, OpKind::Add, ir_bmm(g, get_t(a), b), ir_bmm(g, a, get_t(b)));
        } else if (has_t(a)) {
          tan[static_cast<size_t>(id)] = ir_bmm(g, get_t(a), b);
        } else {
          tan[static_cast<size_t>(id)] = ir_bmm(g, a, get_t(b));
        }
        break;
      }

      case OpKind::ReduceSum:
        tan[static_cast<size_t>(id)] =
            ir_reduce(g, OpKind::ReduceSum, get_t(n.inputs[0]), n.axis, n.keepdims);
        break;

      case OpKind::ReduceMax:
      case OpKind::ReduceMin: {
        ValueId x = n.inputs[0];
        Shape sx = g.node(x).shape;
        ValueId y_exp = expand_reduced(g, id, sx, n.axis, n.keepdims);
        ValueId mask = ir_binary(g, OpKind::CmpEq, x, y_exp);
        ValueId cnt = ir_reduce(g, OpKind::ReduceSum, mask, n.axis, n.keepdims);
        ValueId num = ir_reduce(g, OpKind::ReduceSum,
                                ir_binary(g, OpKind::Mul, mask, get_t(x)), n.axis, n.keepdims);
        tan[static_cast<size_t>(id)] = ir_binary(g, OpKind::Div, num, cnt);
        break;
      }

      case OpKind::ReduceLse: {
        ValueId x = n.inputs[0];
        ValueId sm = ir_softmax(g, x, n.axis);
        tan[static_cast<size_t>(id)] = ir_reduce(
            g, OpKind::ReduceSum, ir_binary(g, OpKind::Mul, sm, get_t(x)), n.axis, n.keepdims);
        break;
      }

      case OpKind::Softmax: {
        ValueId x = n.inputs[0];
        Shape sx = g.node(x).shape;
        ValueId dx = get_t(x);
        ValueId ydx = ir_binary(g, OpKind::Mul, id, dx);
        ValueId sum_ydx = ir_broadcast(g, ir_reduce(g, OpKind::ReduceSum, ydx, n.axis, true), sx);
        tan[static_cast<size_t>(id)] =
            ir_binary(g, OpKind::Mul, id, ir_binary(g, OpKind::Sub, dx, sum_ydx));
        break;
      }

      case OpKind::ReduceProd:
      case OpKind::Scan:
      case OpKind::ScanBwd:
        return std::nullopt;
    }
  }

  if (tan[static_cast<size_t>(target_id)].has_value()) {
    return *tan[static_cast<size_t>(target_id)];
  }
  return ir_zeros(g, g.node(target_id).shape);
}

void prune_dead_nodes(IRGraph& g, std::vector<ValueId*> tracked_ids, bool keep_subscripts) {
  const size_t n_nodes = g.nodes.size();
  std::vector<bool> live(n_nodes, false);
  std::vector<ValueId> stack;

  auto mark = [&](ValueId id) {
    if (id >= 0 && static_cast<size_t>(id) < n_nodes && !live[static_cast<size_t>(id)]) {
      live[static_cast<size_t>(id)] = true;
      stack.push_back(id);
    }
  };

  for (const auto& p : g.params) mark(p.value_id);
  for (const auto& inp : g.inputs) mark(inp.value_id);
  for (ValueId oid : g.outputs) mark(oid);
  for (ValueId* tp : tracked_ids) {
    if (tp && *tp >= 0) mark(*tp);
  }

  if (keep_subscripts) {
    for (const auto& n : g.nodes) {
      if (computes_subscript(n)) mark(n.id);
    }
  }

  while (!stack.empty()) {
    ValueId cur = stack.back();
    stack.pop_back();
    for (ValueId in_id : g.node(cur).inputs) {
      mark(in_id);
    }
  }

  std::vector<ValueId> remap(n_nodes, -1);
  std::vector<IRNode> compact;
  compact.reserve(n_nodes);

  for (size_t i = 0; i < n_nodes; ++i) {
    if (!live[i]) continue;
    ValueId new_id = static_cast<ValueId>(compact.size());
    remap[i] = new_id;
    IRNode node = std::move(g.nodes[i]);
    node.id = new_id;
    for (ValueId& in_id : node.inputs) {
      in_id = remap[static_cast<size_t>(in_id)];
    }
    if ((node.op == OpKind::Scan || node.op == OpKind::ScanBwd) && node.scan_sub &&
        node.scan_sub->graph) {
      auto sub_copy = std::make_shared<ScanSubgraph>(*node.scan_sub);
      sub_copy->graph = std::make_shared<IRGraph>(*node.scan_sub->graph);
      std::vector<ValueId*> sub_refs = {&sub_copy->carry_in, &sub_copy->step_out,
                                        &sub_copy->dy_in, &sub_copy->d_carry_out};
      for (ValueId& v : sub_copy->seq_in) sub_refs.push_back(&v);
      for (ValueId& v : sub_copy->cap_in) sub_refs.push_back(&v);
      for (ValueId& v : sub_copy->d_seq_out) sub_refs.push_back(&v);
      for (ValueId& v : sub_copy->d_cap_out) sub_refs.push_back(&v);
      prune_dead_nodes(*sub_copy->graph, std::move(sub_refs), /*keep_subscripts=*/true);
      node.scan_sub = std::move(sub_copy);
    }
    compact.push_back(std::move(node));
  }

  g.nodes = std::move(compact);
  for (auto& p : g.params) p.value_id = remap[static_cast<size_t>(p.value_id)];
  for (auto& inp : g.inputs) inp.value_id = remap[static_cast<size_t>(inp.value_id)];
  for (ValueId& oid : g.outputs) oid = remap[static_cast<size_t>(oid)];
  for (ValueId* tp : tracked_ids) {
    if (tp && *tp >= 0) *tp = remap[static_cast<size_t>(*tp)];
  }
}

void populate_selection_val_grad(CompiledTarget& target, double vjp_sign_scale) {
  std::vector<ValueId*> fwd_refs = {&target.primary_output};
  if (target.eq_output >= 0) fwd_refs.push_back(&target.eq_output);
  if (target.ineq_output >= 0) fwd_refs.push_back(&target.ineq_output);
  prune_dead_nodes(target.forward_graph, std::move(fwd_refs));

  auto moved_params = std::move(target.forward_graph.params);
  target.forward_graph.params.clear();
  target.val_grad_graph = target.forward_graph;
  target.val_grad_graph.params = std::move(moved_params);
  target.forward_graph.params.resize(target.val_grad_graph.params.size());
  for (size_t i = 0; i < target.val_grad_graph.params.size(); ++i) {
    const auto& src_p = target.val_grad_graph.params[i];
    auto& dst_p = target.forward_graph.params[i];
    dst_p.name = src_p.name;
    dst_p.value_id = src_p.value_id;
    dst_p.shape = src_p.shape;
    dst_p.lower_bound = src_p.lower_bound;
    dst_p.upper_bound = src_p.upper_bound;
    dst_p.init_kind = src_p.init_kind;
    dst_p.has_explicit_start = src_p.has_explicit_start;
    dst_p.cheb_meta = src_p.cheb_meta;
  }
  IRGraph& g = target.val_grad_graph;
  target.raw_obj_output = target.primary_output;
  ValueId base_loss =
      target.maximize ? ir_unary(g, OpKind::Neg, target.raw_obj_output) : target.raw_obj_output;

  if (!g.node(base_loss).shape.empty()) {
    throw RefuseError("selection objective '" + target.name + "' has non-scalar shape " +
                      format_shape(g.node(base_loss).shape));
  }

  auto add_al_input = [&](const std::string& in_name, const Shape& sh, double fill_val) -> ValueId {
    IRNode in_n;
    in_n.op = OpKind::Input;
    in_n.name = in_name;
    in_n.shape = sh;
    ValueId vid = g.add_node(std::move(in_n));
    InputSpec is;
    is.name = in_name;
    is.value_id = vid;
    is.shape = sh;
    is.default_values.assign(static_cast<size_t>(shape_numel(sh)), fill_val);
    g.inputs.push_back(std::move(is));
    return vid;
  };

  target.vg_eq_output = target.eq_output;
  target.vg_ineq_output = target.ineq_output;

  if (target.num_eq > 0 || target.num_ineq > 0) {
    // Unified Augmented Lagrangian + Constraint Jacobian VJP graph:
    // L(x) = scale * F(x) + lam . eq + 0.5 * rho * (eq . eq)
    //      + inv_2rho * sum(max(0, mu + rho * ineq)^2 - mu^2)
    ValueId sc_id = add_al_input("__al_scale", {}, 1.0);
    ValueId rho_id = add_al_input("__al_rho", {}, 10.0);
    ValueId inv2rho_id = add_al_input("__al_inv_2rho", {}, 0.05);

    ValueId total_loss = ir_binary(g, OpKind::Mul, sc_id, base_loss);

    if (target.num_eq > 0 && target.vg_eq_output >= 0) {
      ValueId lam_id = add_al_input("__al_lam", {target.num_eq}, 0.0);
      ValueId lam_dot_eq = ir_reduce(
          g, OpKind::ReduceSum, ir_binary(g, OpKind::Mul, lam_id, target.vg_eq_output), 0, false);
      ValueId eq_sq = ir_reduce(
          g, OpKind::ReduceSum,
          ir_binary(g, OpKind::Mul, target.vg_eq_output, target.vg_eq_output), 0, false);
      ValueId half_rho = ir_binary(g, OpKind::Mul, g.add_scalar(0.5), rho_id);
      ValueId pen_eq = ir_binary(g, OpKind::Add, lam_dot_eq,
                                 ir_binary(g, OpKind::Mul, half_rho, eq_sq));
      total_loss = ir_binary(g, OpKind::Add, total_loss, pen_eq);
    }

    if (target.num_ineq > 0 && target.vg_ineq_output >= 0) {
      ValueId mu_id = add_al_input("__al_mu", {target.num_ineq}, 0.0);
      ValueId rho_vec = ir_broadcast(g, rho_id, {target.num_ineq});
      ValueId shifted = ir_binary(g, OpKind::Add, mu_id,
                                  ir_binary(g, OpKind::Mul, rho_vec, target.vg_ineq_output));
      ValueId pos_sh = ir_unary(g, OpKind::Relu, shifted);
      ValueId diff_sq = ir_binary(g, OpKind::Sub, ir_binary(g, OpKind::Mul, pos_sh, pos_sh),
                                  ir_binary(g, OpKind::Mul, mu_id, mu_id));
      ValueId sum_in = ir_reduce(g, OpKind::ReduceSum, diff_sq, 0, false);
      total_loss = ir_binary(g, OpKind::Add, total_loss,
                             ir_binary(g, OpKind::Mul, inv2rho_id, sum_in));
    }
    target.loss_output = total_loss;
  } else {
    target.loss_output = base_loss;
  }

  std::vector<ValueId> wrt;
  wrt.reserve(g.params.size());
  for (const auto& p : g.params) wrt.push_back(p.value_id);

  ValueId seed = g.add_scalar(1.0);
  target.grad_outputs = build_vjp(g, target.loss_output, seed, wrt, vjp_sign_scale);

  g.outputs.clear();
  g.outputs.push_back(target.loss_output);
  g.outputs.push_back(target.raw_obj_output);
  for (ValueId gid : target.grad_outputs) g.outputs.push_back(gid);
  if (target.vg_eq_output >= 0) g.outputs.push_back(target.vg_eq_output);
  if (target.vg_ineq_output >= 0) g.outputs.push_back(target.vg_ineq_output);

  std::vector<ValueId*> refs = {&target.loss_output, &target.raw_obj_output};
  for (ValueId& gid : target.grad_outputs) refs.push_back(&gid);
  if (target.vg_eq_output >= 0) refs.push_back(&target.vg_eq_output);
  if (target.vg_ineq_output >= 0) refs.push_back(&target.vg_ineq_output);
  fold_constants(g);
  prune_dead_nodes(g, std::move(refs));
}

}  // namespace sel2metal
