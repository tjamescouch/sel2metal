#include "exec_cpu.hpp"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace sel2metal {

namespace {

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
    const IRGraph& g, const std::unordered_map<ValueId, const std::vector<double>*>& bindings) {
  std::vector<std::vector<double>> bufs(g.nodes.size());

  for (size_t idx = 0; idx < g.nodes.size(); ++idx) {
    const IRNode& n = g.nodes[idx];
    const size_t nelem = static_cast<size_t>(shape_numel(n.shape));
    auto& out = bufs[idx];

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
        out = *it->second;
        break;
      }

      case OpKind::Const:
        out = n.const_data;
        break;

      case OpKind::Reshape:
      case OpKind::StopGrad:
        out = bufs[static_cast<size_t>(n.inputs[0])];
        break;

      case OpKind::Neg: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = -x[i];
        break;
      }
      case OpKind::Exp: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::exp(x[i]);
        break;
      }
      case OpKind::Log: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::log(x[i]);
        break;
      }
      case OpKind::Log1p: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::log1p(x[i]);
        break;
      }
      case OpKind::Expm1: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::expm1(x[i]);
        break;
      }
      case OpKind::Sqrt: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::sqrt(x[i]);
        break;
      }
      case OpKind::Sin: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::sin(x[i]);
        break;
      }
      case OpKind::Cos: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::cos(x[i]);
        break;
      }
      case OpKind::Tanh: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::tanh(x[i]);
        break;
      }
      case OpKind::Erf: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::erf(x[i]);
        break;
      }
      case OpKind::Sigmoid: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) {
          double v = x[i];
          out[i] = v >= 0.0 ? (1.0 / (1.0 + std::exp(-v)))
                            : (std::exp(v) / (1.0 + std::exp(v)));
        }
        break;
      }
      case OpKind::Softplus: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) {
          double v = x[i];
          out[i] = std::max(v, 0.0) + std::log1p(std::exp(-std::abs(v)));
        }
        break;
      }
      case OpKind::Relu: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = x[i] > 0.0 ? x[i] : 0.0;
        break;
      }
      case OpKind::Abs: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::abs(x[i]);
        break;
      }
      case OpKind::Floor: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::floor(x[i]);
        break;
      }
      case OpKind::Sign: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = (x[i] > 0.0) ? 1.0 : (x[i] < 0.0 ? -1.0 : 0.0);
        break;
      }
      case OpKind::Step: {
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = (x[i] > 0.0) ? 1.0 : 0.0;
        break;
      }

      case OpKind::Add: {
        const auto& a = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[1])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = a[i] + b[i];
        break;
      }
      case OpKind::Sub: {
        const auto& a = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[1])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = a[i] - b[i];
        break;
      }
      case OpKind::Mul: {
        const auto& a = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[1])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = a[i] * b[i];
        break;
      }
      case OpKind::Div: {
        const auto& a = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[1])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = a[i] / b[i];
        break;
      }
      case OpKind::Mod: {
        const auto& a = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[1])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = a[i] - b[i] * std::floor(a[i] / b[i]);
        break;
      }
      case OpKind::Atan2: {
        const auto& a = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[1])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::atan2(a[i], b[i]);
        break;
      }
      case OpKind::Pow: {
        const auto& a = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[1])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::pow(a[i], b[i]);
        break;
      }
      case OpKind::MaxElem: {
        const auto& a = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[1])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::max(a[i], b[i]);
        break;
      }
      case OpKind::MinElem: {
        const auto& a = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[1])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = std::min(a[i], b[i]);
        break;
      }
      case OpKind::CmpEq: {
        const auto& a = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[1])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = (a[i] == b[i]) ? 1.0 : 0.0;
        break;
      }
      case OpKind::CmpNe: {
        const auto& a = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[1])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = (a[i] != b[i]) ? 1.0 : 0.0;
        break;
      }
      case OpKind::CmpLt: {
        const auto& a = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[1])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = (a[i] < b[i]) ? 1.0 : 0.0;
        break;
      }
      case OpKind::CmpLe: {
        const auto& a = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[1])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = (a[i] <= b[i]) ? 1.0 : 0.0;
        break;
      }
      case OpKind::Where: {
        const auto& c = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& a = bufs[static_cast<size_t>(n.inputs[1])];
        const auto& b = bufs[static_cast<size_t>(n.inputs[2])];
        out.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) out[i] = (c[i] != 0.0) ? a[i] : b[i];
        break;
      }

      case OpKind::Broadcast: {
        const Shape& sx = g.node(n.inputs[0]).shape;
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        auto in_strides = compute_strides(sx);
        auto out_strides = compute_strides(n.shape);
        out.resize(nelem);
        size_t rank = n.shape.size();
        for (size_t linear = 0; linear < nelem; ++linear) {
          int64_t rem = static_cast<int64_t>(linear);
          int64_t in_off = 0;
          for (size_t d = 0; d < rank; ++d) {
            int64_t coord = rem / out_strides[d];
            rem %= out_strides[d];
            if (sx[d] > 1) in_off += coord * in_strides[d];
          }
          out[linear] = x[static_cast<size_t>(in_off)];
        }
        break;
      }

      case OpKind::Permute: {
        const Shape& sx = g.node(n.inputs[0]).shape;
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        auto in_strides = compute_strides(sx);
        auto out_strides = compute_strides(n.shape);
        out.resize(nelem);
        size_t rank = n.shape.size();
        for (size_t linear = 0; linear < nelem; ++linear) {
          int64_t rem = static_cast<int64_t>(linear);
          int64_t in_off = 0;
          for (size_t d = 0; d < rank; ++d) {
            int64_t coord = rem / out_strides[d];
            rem %= out_strides[d];
            in_off += coord * in_strides[static_cast<size_t>(n.perm[d])];
          }
          out[linear] = x[static_cast<size_t>(in_off)];
        }
        break;
      }

      case OpKind::Slice: {
        const Shape& sx = g.node(n.inputs[0]).shape;
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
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
          const auto& x = bufs[static_cast<size_t>(inp)];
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
        const auto& table = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& indices = bufs[static_cast<size_t>(n.inputs[1])];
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
        out = bufs[static_cast<size_t>(n.inputs[0])]; // base
        const auto& indices = bufs[static_cast<size_t>(n.inputs[1])];
        const auto& updates = bufs[static_cast<size_t>(n.inputs[2])];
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
        const auto& indices = bufs[static_cast<size_t>(n.inputs[0])];
        int64_t V = n.num_classes;
        out.assign(nelem, 0.0);
        for (size_t k = 0; k < indices.size(); ++k) {
          int64_t ix = static_cast<int64_t>(std::llround(indices[k]));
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
        const auto& A = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& B = bufs[static_cast<size_t>(n.inputs[1])];
        out.assign(nelem, 0.0);
        if (M > 0 && N > 0 && K > 0) {
          cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0, A.data(), K,
                      B.data(), N, 0.0, out.data(), N);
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
        const auto& A = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& B = bufs[static_cast<size_t>(n.inputs[1])];
        out.assign(nelem, 0.0);
        if (S > 0 && M > 0 && N > 0 && K > 0) {
          size_t stride_a = static_cast<size_t>(M) * static_cast<size_t>(K);
          size_t stride_b = static_cast<size_t>(K) * static_cast<size_t>(N);
          size_t stride_c = static_cast<size_t>(M) * static_cast<size_t>(N);
          for (int s = 0; s < S; ++s) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0,
                        A.data() + static_cast<size_t>(s) * stride_a, K,
                        B.data() + static_cast<size_t>(s) * stride_b, N, 0.0,
                        out.data() + static_cast<size_t>(s) * stride_c, N);
          }
        }
        break;
      }

      case OpKind::ReduceSum:
      case OpKind::ReduceMax:
      case OpKind::ReduceMin:
      case OpKind::ReduceProd:
      case OpKind::ReduceLse: {
        const Shape& sx = g.node(n.inputs[0]).shape;
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
        int64_t outer, dim, inner;
        split_axis_dims(sx, n.axis, outer, dim, inner);
        out.resize(nelem);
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
                acc = std::max(acc, x[static_cast<size_t>((o * dim + d) * inner + i)]);
              }
              out[out_ix] = acc;
            } else if (n.op == OpKind::ReduceMin) {
              double acc = std::numeric_limits<double>::infinity();
              for (int64_t d = 0; d < dim; ++d) {
                acc = std::min(acc, x[static_cast<size_t>((o * dim + d) * inner + i)]);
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
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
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
        const auto& x = bufs[static_cast<size_t>(n.inputs[0])];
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

        std::vector<double> carry = bufs[static_cast<size_t>(n.inputs[0])]; // [K * D]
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
          sub_bind[sub.cap_in[static_cast<size_t>(c)]] = &bufs[static_cast<size_t>(outer_cap)];
        }

        for (int64_t s = 0; s < S; ++s) {
          for (int m = 0; m < M; ++m) {
            const auto& full_seq = bufs[static_cast<size_t>(n.inputs[static_cast<size_t>(1 + m)])];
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
        // Inputs: [init_window, ys, d_ys, seq_0..M-1, cap_0..C-1]
        const auto& sub = *n.scan_sub;
        const int64_t S = n.scan_steps;
        const int64_t K = n.scan_lag;
        const int64_t D = n.scan_carry_dim;
        const int M = n.scan_num_seqs;
        const int C = n.scan_num_caps;

        const auto& init_window = bufs[static_cast<size_t>(n.inputs[0])];
        const auto& ys = bufs[static_cast<size_t>(n.inputs[1])];
        const auto& d_ys = bufs[static_cast<size_t>(n.inputs[2])];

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
          d_caps[static_cast<size_t>(c)].assign(bufs[static_cast<size_t>(outer_cap)].size(), 0.0);
        }

        std::unordered_map<ValueId, const std::vector<double>*> sub_bind;
        sub_bind[sub.carry_in] = &carry_s;
        sub_bind[sub.dy_in] = &dy_total;
        for (int m = 0; m < M; ++m) {
          sub_bind[sub.seq_in[static_cast<size_t>(m)]] = &seq_slices[static_cast<size_t>(m)];
        }
        for (int c = 0; c < C; ++c) {
          ValueId outer_cap = n.inputs[static_cast<size_t>(3 + M + c)];
          sub_bind[sub.cap_in[static_cast<size_t>(c)]] = &bufs[static_cast<size_t>(outer_cap)];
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
            const auto& full_seq = bufs[static_cast<size_t>(n.inputs[static_cast<size_t>(3 + m)])];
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

        // Pack [adj_carry, d_seqs..., d_caps...]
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
  }

  std::vector<std::vector<double>> results;
  results.reserve(g.outputs.size());
  for (ValueId oid : g.outputs) {
    results.push_back(bufs[static_cast<size_t>(oid)]);
  }
  return results;
}

}  // namespace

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
