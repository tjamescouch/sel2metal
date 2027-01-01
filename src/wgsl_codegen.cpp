// WGSL compute shaders for WebGPU, float32. The only file that emits them
// (scripts/check_closed.sh). Modelled on cuda_codegen.cpp: one kernel a node,
// chains of elementwise operations fused into their reader, one output
// element a thread.
//
// What WGSL makes different:
//   - A shader may bind 8 storage buffers, so a fused kernel reads at most 7.
//   - There is no infinity literal and no isfinite. A maximum starts from the
//     first element, and "finite" is |a| <= the largest float32.
//   - pow of a negative base is not defined; s_pow gives what powf gives for
//     a whole exponent.
//   - No erf, log1p or expm1: they are written out below, the last two as
//     series near zero.
//   - A dispatch is at most 65535 groups a dimension; past that the second
//     dimension is used and the kernel folds the two into one index.
#include "wgsl_codegen.hpp"

#include <unordered_map>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <functional>
#include <sstream>

#include "ast.hpp"

namespace sel2metal {

namespace {

constexpr uint32_t kGroup = 64;          // threads a workgroup
constexpr uint32_t kMaxGroups = 65535;   // WebGPU's default limit a dimension
constexpr int kFuseNodes = 32;
constexpr int kFuseReads = kWgslMaxBindings - 1;

std::vector<int64_t> strides_of(const Shape& s) {
  std::vector<int64_t> st(s.size(), 1);
  for (int i = static_cast<int>(s.size()) - 2; i >= 0; --i) {
    st[static_cast<size_t>(i)] = st[static_cast<size_t>(i + 1)] * s[static_cast<size_t>(i + 1)];
  }
  return st;
}

void split_axis(const Shape& s, int axis, int64_t& outer, int64_t& dim, int64_t& inner) {
  outer = 1;
  for (int i = 0; i < axis; ++i) outer *= s[static_cast<size_t>(i)];
  dim = s[static_cast<size_t>(axis)];
  inner = 1;
  for (size_t i = static_cast<size_t>(axis) + 1; i < s.size(); ++i) inner *= s[i];
}

void emit_preamble(std::ostringstream& os) {
  os << "// sel2metal: WGSL compute kernels, float32 (webgpu-f32)\n"
        "fn s_finite(a : f32) -> bool { return abs(a) <= 3.4028234e38; }\n"
        "fn s_max(a : f32, b : f32) -> f32 { return select(b, a, a >= b); }\n"
        "fn s_min(a : f32, b : f32) -> f32 { return select(b, a, a <= b); }\n"
        "fn s_mod(a : f32, b : f32) -> f32 { return fma(-b, floor(a / b), a); }\n"
        "fn rng_next(a : f32, b : f32) -> u32 {\n"
        "  var s = u32(a) + bitcast<u32>(i32(b));\n"
        "  s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;\n"
        "  return s;\n"
        "}\n"
        "fn s_rng_hi(a : f32, b : f32) -> f32 { return f32(rng_next(a, b) & 0xFFFF0000u); }\n"
        "fn s_rng_lo(a : f32, b : f32) -> f32 { return f32(rng_next(a, b) & 0xFFFFu); }\n"
        "fn s_rng_mod(a : f32, b : f32) -> f32 {\n"
        "  let m = u32(b);\n"
        "  if (a >= 0.0) { return f32(u32(a) % m); }\n"
        "  let r = u32(-a) % m;\n"
        "  return f32(select(m - r, 0u, r == 0u));\n"
        "}\n"
        "fn s_erf(a : f32) -> f32 {\n"
        "  let sg = select(-1.0, 1.0, a >= 0.0);\n"
        "  let x = abs(a);\n"
        "  if (x >= 4.0) { return sg; }\n"
        "  let t = 1.0 / (1.0 + 0.3275911 * x);\n"
        "  let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;\n"
        "  return sg * (1.0 - poly * exp(-x * x));\n"
        "}\n"
        "fn s_sigmoid(a : f32) -> f32 {\n"
        "  if (a >= 0.0) { return 1.0 / (1.0 + exp(-a)); }\n"
        "  let e = exp(a);\n"
        "  return e / (1.0 + e);\n"
        "}\n"
        // log(1 + a) and exp(a) - 1 lose a small a's digits in float32. Near
        // zero they are their series, which costs no cancellation. (The
        // usual correction, log(u) * a / (u - 1), does not survive a shader
        // compiler: Metal's simplifies a / (u - 1) to 1.)
        "fn s_log1p(a : f32) -> f32 {\n"
        "  if (abs(a) < 0.05) {\n"
        "    return a * (1.0 + a * (-0.5 + a * (0.33333334 + a * (-0.25 + a * (0.2 - a * 0.16666667)))));\n"
        "  }\n"
        "  return log(1.0 + a);\n"
        "}\n"
        "fn s_expm1(a : f32) -> f32 {\n"
        "  if (abs(a) < 0.05) {\n"
        "    return a * (1.0 + a * (0.5 + a * (0.16666667 + a * (0.041666668 + a * 0.008333334))));\n"
        "  }\n"
        "  return exp(a) - 1.0;\n"
        "}\n"
        "fn s_softplus(a : f32) -> f32 { return max(a, 0.0) + s_log1p(exp(-abs(a))); }\n"
        // powf's answers where WGSL's pow has none: a negative base with a
        // whole exponent
        "fn s_pow(a : f32, b : f32) -> f32 {\n"
        "  if (b == 2.0) { return a * a; }\n"
        "  if (b == 1.0) { return a; }\n"
        "  if (b == 0.0) { return 1.0; }\n"
        "  if (a < 0.0 && floor(b) == b) {\n"
        "    let p = pow(-a, b);\n"
        "    if (floor(b * 0.5) * 2.0 != b) { return -p; }\n"
        "    return p;\n"
        "  }\n"
        "  return pow(a, b);\n"
        "}\n\n";
}

// The value of a unary operation, in terms of `x`
std::string unary_expr(OpKind op) {
  switch (op) {
    case OpKind::Neg: return "-x";
    case OpKind::Exp: return "exp(x)";
    case OpKind::Log: return "log(x)";
    case OpKind::Log1p: return "s_log1p(x)";
    case OpKind::Expm1: return "s_expm1(x)";
    case OpKind::Sqrt: return "sqrt(x)";
    case OpKind::Sin: return "sin(x)";
    case OpKind::Cos: return "cos(x)";
    case OpKind::Tanh: return "tanh(x)";
    case OpKind::Erf: return "s_erf(x)";
    case OpKind::Sigmoid: return "s_sigmoid(x)";
    case OpKind::Softplus: return "s_softplus(x)";
    case OpKind::Relu: return "select(0.0, x, x > 0.0)";
    case OpKind::Abs: return "abs(x)";
    case OpKind::Floor: return "floor(x)";
    case OpKind::Sign: return "select(select(0.0, -1.0, x < 0.0), 1.0, x > 0.0)";
    case OpKind::Step: return "select(0.0, 1.0, x > 0.0)";
    default: return "";
  }
}

// The value of a binary operation, in terms of `a` and `b`
std::string binary_expr(OpKind op) {
  switch (op) {
    case OpKind::Add: return "a + b";
    case OpKind::Sub: return "a - b";
    case OpKind::Mul: return "a * b";
    case OpKind::Div: return "a / b";
    case OpKind::Mod: return "s_mod(a, b)";
    case OpKind::Atan2: return "atan2(a, b)";
    case OpKind::RngHi: return "s_rng_hi(a, b)";
    case OpKind::RngLo: return "s_rng_lo(a, b)";
    case OpKind::RngMod: return "s_rng_mod(a, b)";
    case OpKind::Pow: return "s_pow(a, b)";
    case OpKind::MaxElem: return "s_max(a, b)";
    case OpKind::MinElem: return "s_min(a, b)";
    case OpKind::CmpEq: return "select(0.0, 1.0, a == b)";
    case OpKind::CmpNe: return "select(0.0, 1.0, a != b)";
    case OpKind::CmpLt: return "select(0.0, 1.0, a < b)";
    case OpKind::CmpLe: return "select(0.0, 1.0, a <= b)";
    default: return "";
  }
}

bool is_unary(OpKind op) { return !unary_expr(op).empty(); }
bool is_binary(OpKind op) { return !binary_expr(op).empty(); }
bool is_renaming(OpKind op) { return op == OpKind::Reshape || op == OpKind::StopGrad; }
bool is_fusable(OpKind op) {
  return is_unary(op) || is_binary(op) || op == OpKind::Where || op == OpKind::Broadcast ||
         op == OpKind::Permute;
}

ValueId through_renames(const IRGraph& g, ValueId id) {
  while (is_renaming(g.node(id).op)) id = g.node(id).inputs[0];
  return id;
}

// fused[i]: node i has no buffer of its own; its one reader computes it. As
// cuda_codegen's, with one more rule: a kernel, the fused nodes under it
// included, reads no more than kFuseReads buffers. Where a reader would,
// its operands with the most reads are given buffers of their own until it
// does not.
std::vector<char> fused_into_reader(const IRGraph& g) {
  const size_t N = g.nodes.size();
  std::vector<int> readers(N, 0);
  std::vector<char> other_reader(N, 0);
  for (const IRNode& n : g.nodes) {
    if (is_renaming(n.op)) continue;
    for (ValueId in : n.inputs) {
      const size_t b = static_cast<size_t>(through_renames(g, in));
      ++readers[b];
      if (!is_fusable(n.op)) other_reader[b] = 1;
    }
  }
  for (ValueId out : g.outputs) other_reader[static_cast<size_t>(through_renames(g, out))] = 1;

  std::vector<char> fused(N, 0);
  std::vector<int> cost(N, 1);
  // the buffers node i's kernel reads, were it emitted with its fused operands
  std::vector<std::vector<size_t>> reads(N);
  for (size_t i = 0; i < N; ++i) {
    const IRNode& n = g.nodes[i];
    if (!is_fusable(n.op)) continue;
    auto gather = [&]() {
      std::vector<size_t> set;
      int c = 1;
      for (ValueId in : n.inputs) {
        const size_t b = static_cast<size_t>(through_renames(g, in));
        if (fused[b]) {
          set.insert(set.end(), reads[b].begin(), reads[b].end());
          c += cost[b];
        } else {
          set.push_back(b);
        }
      }
      std::sort(set.begin(), set.end());
      set.erase(std::unique(set.begin(), set.end()), set.end());
      cost[i] = c;
      return set;
    };
    reads[i] = gather();
    while (static_cast<int>(reads[i].size()) > kFuseReads) {
      size_t worst = N;
      for (ValueId in : n.inputs) {
        const size_t b = static_cast<size_t>(through_renames(g, in));
        if (fused[b] && (worst == N || reads[b].size() > reads[worst].size())) worst = b;
      }
      if (worst == N) break;  // three operands at most, each one buffer: cannot happen
      fused[worst] = 0;
      reads[i] = gather();
    }
    const bool one_reader = readers[i] == 1 || (n.op == OpKind::Broadcast && readers[i] >= 1);
    fused[i] = one_reader && !other_reader[i] && cost[i] <= kFuseNodes;
  }
  return fused;
}

std::string u(int64_t v) { return std::to_string(v) + "u"; }

class WgslGraphEmitter {
 public:
  std::ostringstream& os;
  CodegenOptions opts;
  int next_graph_idx = 0;
  std::vector<int64_t> util_adds;

  std::string add_prefix() const { return "k_" + opts.kernel_scope + "util_add_"; }

  // k_util_add_<n>, once a length: what the runtime adds with between the
  // steps of a recurrence
  void need_add(int64_t n) {
    n = std::max<int64_t>(1, n);
    if (std::find(util_adds.begin(), util_adds.end(), n) != util_adds.end()) return;
    if ((static_cast<uint64_t>(n) + kGroup - 1) / kGroup > kMaxGroups) {
      throw RefuseError("webgpu-f32: a recurrence carries " + std::to_string(n) +
                        " values a step, more than one dispatch row covers");
    }
    util_adds.push_back(n);
    const std::string k = add_prefix() + std::to_string(n);
    os << "@group(0) @binding(0) var<storage, read> " << k << "_in0 : array<f32>;\n"
       << "@group(0) @binding(1) var<storage, read> " << k << "_in1 : array<f32>;\n"
       << "@group(0) @binding(2) var<storage, read_write> " << k << "_out : array<f32>;\n"
       << "@compute @workgroup_size(" << kGroup << ")\n"
       << "fn " << k << "(@builtin(global_invocation_id) id : vec3<u32>) {\n"
       << "  let gid = id.x;\n  if (gid >= " << n << "u) { return; }\n"
       << "  " << k << "_out[gid] = " << k << "_in0[gid] + " << k << "_in1[gid];\n}\n\n";
  }

  WgslGraphEmitter(std::ostringstream& stream, CodegenOptions o) : os(stream), opts(std::move(o)) {}

  // One kernel: its bindings, its entry point, and its step in the plan.
  // `body` is written against in0.., out and gid; `count` invocations do work.
  void emit_kernel(MetalGraphPlan& plan, const std::string& kname, const std::vector<int>& reads,
                   int out_buf, int64_t count, const std::string& body) {
    if (static_cast<int>(reads.size()) + 1 > kWgslMaxBindings) {
      throw std::runtime_error("WGSL emitter: kernel " + kname + " would bind more than " +
                               std::to_string(kWgslMaxBindings) + " buffers");
    }
    if (std::find(reads.begin(), reads.end(), out_buf) != reads.end()) {
      throw std::runtime_error("WGSL emitter: kernel " + kname + " reads the buffer it writes");
    }
    const uint64_t n = static_cast<uint64_t>(std::max<int64_t>(1, count));
    if (n > 0xFFFFFFFFull) {
      throw RefuseError("webgpu-f32: a tensor of " + std::to_string(n) +
                        " elements is more than a shader's 32-bit index reaches");
    }
    const uint64_t groups = (n + kGroup - 1) / kGroup;
    MetalStep st;
    st.kind = MetalStep::Kind::Kernel;
    st.kernel_name = kname;
    st.buffer_args = reads;
    st.buffer_args.push_back(out_buf);
    st.tg_x = kGroup;
    st.groups_x = static_cast<uint32_t>(std::min<uint64_t>(groups, kMaxGroups));
    st.groups_y = static_cast<uint32_t>((groups + st.groups_x - 1) / st.groups_x);
    if (st.groups_y > kMaxGroups) {
      throw RefuseError("webgpu-f32: a tensor of " + std::to_string(n) +
                        " elements is more than one dispatch can cover");
    }
    for (size_t r = 0; r < reads.size(); ++r) {
      os << "@group(0) @binding(" << r << ") var<storage, read> " << kname << "_in" << r
         << " : array<f32>;\n";
    }
    os << "@group(0) @binding(" << reads.size() << ") var<storage, read_write> " << kname
       << "_out : array<f32>;\n"
       << "@compute @workgroup_size(" << kGroup << ")\n"
       << "fn " << kname << "(@builtin(global_invocation_id) id : vec3<u32>) {\n";
    if (st.groups_y > 1) {
      os << "  let gid = id.x + id.y * " << static_cast<uint64_t>(st.groups_x) * kGroup << "u;\n";
    } else {
      os << "  let gid = id.x;\n";
    }
    os << "  if (gid >= " << n << "u) { return; }\n";
    // the body names its buffers in0.., out: give them this kernel's names
    std::string text = body;
    auto rename = [&](const std::string& from, const std::string& to) {
      for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
        text.replace(at, from.size(), to);
      }
    };
    rename("$out", kname + "_out");
    rename("$in", kname + "_in");
    os << text << "}\n\n";
    plan.steps.push_back(std::move(st));
  }

  MetalGraphPlan emit_graph(const IRGraph& g) {
    MetalGraphPlan plan;
    plan.prefix = opts.kernel_scope + "g" + std::to_string(next_graph_idx++);

    auto alloc_buf = [&](int64_t numel, const std::string& dbg, bool is_const = false,
                         std::vector<double> cvals = {}) -> int {
      MetalBufferSpec bs;
      bs.buf_id = static_cast<int>(plan.buffers.size());
      bs.numel = std::max<int64_t>(1, numel);
      bs.is_const = is_const;
      bs.const_values = std::move(cvals);
      bs.debug_name = dbg;
      plan.buffers.push_back(std::move(bs));
      return plan.buffers.back().buf_id;
    };

    const std::vector<char> fused = opts.fuse_elementwise ? fused_into_reader(g)
                                                          : std::vector<char>(g.nodes.size(), 0);

    struct Fused {
      std::ostringstream body;
      std::vector<int> reads;
      int next = 0;
    };
    // Writes into k.body the statements that compute node `raw` at flat index
    // `at`, and gives the name of the value
    std::function<std::string(Fused&, ValueId, const std::string&, bool)> value_at =
        [&](Fused& k, ValueId raw, const std::string& at, bool top) -> std::string {
      const ValueId id = through_renames(g, raw);
      const IRNode& n = g.node(id);
      const std::string v = "v" + std::to_string(k.next++);
      if (!top && !fused[static_cast<size_t>(id)]) {
        const int buf = plan.node_to_buf.at(id);
        size_t slot = std::find(k.reads.begin(), k.reads.end(), buf) - k.reads.begin();
        if (slot == k.reads.size()) k.reads.push_back(buf);
        k.body << "  let " << v << " = $in" << slot << "[" << at << "];\n";
        return v;
      }
      if (n.op == OpKind::Broadcast || n.op == OpKind::Permute) {
        const Shape& sx = g.node(n.inputs[0]).shape;
        const auto in_st = strides_of(sx);
        const auto out_st = strides_of(n.shape);
        // "ix", not "i": the 32nd value of a kernel would be named i32
        const std::string i = "ix" + std::to_string(k.next++);
        k.body << "  var " << i << " : u32 = 0u;\n  {\n    var rem : u32 = " << at << ";\n";
        for (size_t d = 0; d < n.shape.size(); ++d) {
          const bool permute = n.op == OpKind::Permute;
          if (permute || (d < sx.size() && sx[d] > 1)) {
            const int64_t in_stride = permute ? in_st[static_cast<size_t>(n.perm[d])] : in_st[d];
            k.body << "    " << i << " += (rem / " << u(out_st[d]) << ") * " << u(in_stride)
                   << ";\n";
          }
          k.body << "    rem = rem % " << u(out_st[d]) << ";\n";
        }
        k.body << "  }\n";
        return value_at(k, n.inputs[0], i, false);
      }
      if (n.op == OpKind::Where) {
        const std::string c = value_at(k, n.inputs[0], at, false);
        const std::string t = value_at(k, n.inputs[1], at, false);
        const std::string f = value_at(k, n.inputs[2], at, false);
        k.body << "  let " << v << " = select(" << f << ", " << t << ", " << c << " != 0.0);\n";
        return v;
      }
      if (is_unary(n.op)) {
        const std::string x = value_at(k, n.inputs[0], at, false);
        k.body << "  var " << v << " : f32;\n  { let x = " << x << "; " << v << " = "
               << unary_expr(n.op) << "; }\n";
        return v;
      }
      const std::string a = value_at(k, n.inputs[0], at, false);
      const std::string b = value_at(k, n.inputs[1], at, false);
      k.body << "  var " << v << " : f32;\n  { let a = " << a << "; let b = " << b << "; " << v
             << " = " << binary_expr(n.op) << "; }\n";
      return v;
    };

    for (size_t idx = 0; idx < g.nodes.size(); ++idx) {
      const IRNode& n = g.nodes[idx];
      const int64_t nelem = shape_numel(n.shape);
      const std::string kname = "k_" + plan.prefix + "_n" + std::to_string(n.id);

      if (is_renaming(n.op)) {
        if (fused[static_cast<size_t>(through_renames(g, n.id))]) continue;
        plan.node_to_buf[n.id] = plan.node_to_buf.at(n.inputs[0]);
        continue;
      }
      if (fused[idx]) continue;

      if (n.op == OpKind::Const) {
        std::vector<double> cdata = n.const_data;
        if (opts.planted_const_bias != 0.0) {
          for (double& v : cdata) v += opts.planted_const_bias;
        }
        plan.node_to_buf[n.id] =
            alloc_buf(nelem, "const_%" + std::to_string(n.id), true, std::move(cdata));
        continue;
      }
      if (n.op == OpKind::Input || n.op == OpKind::Param) {
        plan.node_to_buf[n.id] = alloc_buf(nelem, n.name);
        continue;
      }

      const int out_buf =
          alloc_buf(nelem, std::string(op_kind_name(n.op)) + "_%" + std::to_string(n.id));
      plan.node_to_buf[n.id] = out_buf;

      if (is_fusable(n.op)) {
        Fused k;
        const std::string v = value_at(k, n.id, "gid", true);
        k.body << "  $out[gid] = " << v << ";\n";
        emit_kernel(plan, kname, k.reads, out_buf, nelem, k.body.str());
        continue;
      }

      std::ostringstream b;
      switch (n.op) {
        case OpKind::ReduceSum:
        case OpKind::ReduceProd:
        case OpKind::ReduceMax:
        case OpKind::ReduceMin:
        case OpKind::ReduceLse: {
          const int in0 = plan.node_to_buf.at(n.inputs[0]);
          int64_t outer, dim, inner;
          split_axis(g.node(n.inputs[0]).shape, n.axis, outer, dim, inner);
          const std::string at = "$in0[(o * " + u(dim) + " + d) * " + u(inner) + " + i]";
          b << "  let i = gid % " << u(inner) << ";\n  let o = gid / " << u(inner) << ";\n";
          if (n.op == OpKind::ReduceSum || n.op == OpKind::ReduceProd) {
            const bool sum = n.op == OpKind::ReduceSum;
            b << "  var acc : f32 = " << (sum ? "0.0" : "1.0") << ";\n"
              << "  for (var d : u32 = 0u; d < " << u(dim) << "; d++) { acc = acc "
              << (sum ? "+" : "*") << " " << at << "; }\n  $out[gid] = acc;\n";
          } else {
            // a maximum or minimum starts from the first element: WGSL has no infinity to start from
            const std::string comb = n.op == OpKind::ReduceMin ? "s_min" : "s_max";
            b << "  var acc : f32 = $in0[o * " << u(dim * inner) << " + i];\n"
              << "  for (var d : u32 = 1u; d < " << u(dim) << "; d++) { acc = " << comb << "(acc, "
              << at << "); }\n";
            if (n.op == OpKind::ReduceLse) {
              // as the CPU reference: a maximum that is not finite is the answer
              b << "  if (!s_finite(acc)) { $out[gid] = acc; return; }\n"
                << "  var sum : f32 = 0.0;\n"
                << "  for (var d : u32 = 0u; d < " << u(dim) << "; d++) { sum += exp(" << at
                << " - acc); }\n  $out[gid] = acc + log(sum);\n";
            } else {
              b << "  $out[gid] = acc;\n";
            }
          }
          emit_kernel(plan, kname, {in0}, out_buf, nelem, b.str());
          break;
        }

        case OpKind::Softmax: {
          const int in0 = plan.node_to_buf.at(n.inputs[0]);
          int64_t outer, dim, inner;
          split_axis(g.node(n.inputs[0]).shape, n.axis, outer, dim, inner);
          const std::string ix = "(o * " + u(dim) + " + d) * " + u(inner) + " + i";
          // one thread a line along the axis; it writes the whole line
          b << "  let i = gid % " << u(inner) << ";\n  let o = gid / " << u(inner) << ";\n"
            << "  var mx : f32 = $in0[o * " << u(dim * inner) << " + i];\n"
            << "  for (var d : u32 = 1u; d < " << u(dim) << "; d++) { mx = s_max(mx, $in0[" << ix
            << "]); }\n"
            << "  var sum : f32 = 0.0;\n"
            << "  for (var d : u32 = 0u; d < " << u(dim) << "; d++) {\n"
            << "    let e = exp($in0[" << ix << "] - mx);\n"
            << "    $out[" << ix << "] = e;\n    sum += e;\n  }\n"
            << "  let inv = 1.0 / sum;\n"
            << "  for (var d : u32 = 0u; d < " << u(dim) << "; d++) { $out[" << ix << "] = $out["
            << ix << "] * inv; }\n";
          emit_kernel(plan, kname, {in0}, out_buf, outer * inner, b.str());
          break;
        }

        case OpKind::MatMul: {
          const int a_b = plan.node_to_buf.at(n.inputs[0]);
          const int b_b = plan.node_to_buf.at(n.inputs[1]);
          const Shape& sa = g.node(n.inputs[0]).shape;
          const Shape& sb = g.node(n.inputs[1]).shape;
          const int64_t K = sa[1], N = sb[1];
          // A A^T and the like: one buffer, bound once
          const bool same = a_b == b_b;
          const std::string bn = same ? "$in0" : "$in1";
          b << "  let r = gid / " << u(N) << ";\n  let c = gid % " << u(N) << ";\n"
            << "  var acc : f32 = 0.0;\n"
            << "  for (var k : u32 = 0u; k < " << u(K) << "; k++) { acc += $in0[r * " << u(K)
            << " + k] * " << bn << "[k * " << u(N) << " + c]; }\n  $out[gid] = acc;\n";
          emit_kernel(plan, kname, same ? std::vector<int>{a_b} : std::vector<int>{a_b, b_b},
                      out_buf, nelem, b.str());
          break;
        }

        case OpKind::Slice: {
          const int in0 = plan.node_to_buf.at(n.inputs[0]);
          int64_t outer, dim, inner;
          split_axis(g.node(n.inputs[0]).shape, n.axis, outer, dim, inner);
          const int64_t slen = n.slice_end - n.slice_start;
          b << "  let i = gid % " << u(inner) << ";\n  let t = gid / " << u(inner) << ";\n"
            << "  let s = t % " << u(slen) << ";\n  let o = t / " << u(slen) << ";\n"
            << "  $out[gid] = $in0[(o * " << u(dim) << " + " << u(n.slice_start) << " + s) * "
            << u(inner) << " + i];\n";
          emit_kernel(plan, kname, {in0}, out_buf, nelem, b.str());
          break;
        }

        case OpKind::Concat: {
          int64_t outer, total_dim, inner;
          split_axis(n.shape, n.axis, outer, total_dim, inner);
          int64_t offset = 0;
          for (size_t p = 0; p < n.inputs.size(); ++p) {
            const int in_b = plan.node_to_buf.at(n.inputs[p]);
            const int64_t sub_dim = g.node(n.inputs[p]).shape[static_cast<size_t>(n.axis)];
            std::ostringstream part;
            part << "  let i = gid % " << u(inner) << ";\n  let t = gid / " << u(inner) << ";\n"
                 << "  let s = t % " << u(sub_dim) << ";\n  let o = t / " << u(sub_dim) << ";\n"
                 << "  $out[(o * " << u(total_dim) << " + " << u(offset) << " + s) * " << u(inner)
                 << " + i] = $in0[gid];\n";
            emit_kernel(plan, kname + "_p" + std::to_string(p), {in_b}, out_buf,
                        outer * sub_dim * inner, part.str());
            offset += sub_dim;
          }
          break;
        }

        case OpKind::BatchedMatMul: {
          const int a_b = plan.node_to_buf.at(n.inputs[0]);
          const int b_b = plan.node_to_buf.at(n.inputs[1]);
          const Shape& sa = g.node(n.inputs[0]).shape;
          const Shape& sb = g.node(n.inputs[1]).shape;
          const int64_t M = sa[1], K = sa[2], N = sb[2];
          const bool same = a_b == b_b;
          const std::string bn = same ? "$in0" : "$in1";
          b << "  let c = gid % " << u(N) << ";\n  let t = gid / " << u(N) << ";\n"
            << "  let r = t % " << u(M) << ";\n  let s = t / " << u(M) << ";\n"
            << "  var acc : f32 = 0.0;\n"
            << "  for (var k : u32 = 0u; k < " << u(K) << "; k++) { acc += $in0[(s * " << u(M)
            << " + r) * " << u(K) << " + k] * " << bn << "[(s * " << u(K) << " + k) * " << u(N)
            << " + c]; }\n  $out[gid] = acc;\n";
          emit_kernel(plan, kname, same ? std::vector<int>{a_b} : std::vector<int>{a_b, b_b},
                      out_buf, nelem, b.str());
          break;
        }

        // An index is a float holding a whole number. As on the other
        // backends: rounded, a negative one counts from the end, and it is
        // held inside the axis.
        case OpKind::Gather: {
          const int tbl_b = plan.node_to_buf.at(n.inputs[0]);
          const int idx_b = plan.node_to_buf.at(n.inputs[1]);
          int64_t outer, dim, inner;
          split_axis(g.node(n.inputs[0]).shape, n.axis, outer, dim, inner);
          const int64_t idx_n = shape_numel(g.node(n.inputs[1]).shape);
          const bool same = tbl_b == idx_b;
          b << "  let i = gid % " << u(inner) << ";\n  let t = gid / " << u(inner) << ";\n"
            << "  let k = t % " << u(idx_n) << ";\n  let o = t / " << u(idx_n) << ";\n"
            << "  var ix : i32 = i32(round(" << (same ? "$in0" : "$in1") << "[k]));\n"
            << "  if (ix < 0) { ix += " << dim << "; }\n"
            << "  ix = clamp(ix, 0, " << (dim - 1) << ");\n"
            << "  $out[gid] = $in0[(o * " << u(dim) << " + u32(ix)) * " << u(inner) << " + i];\n";
          emit_kernel(plan, kname, same ? std::vector<int>{tbl_b} : std::vector<int>{tbl_b, idx_b},
                      out_buf, nelem, b.str());
          break;
        }

        case OpKind::ScatterAdd: {
          // one thread an output element: it adds every update whose index
          // names its place, so no two threads write one element
          std::vector<int> reads;
          auto slot = [&](ValueId id) {
            const int buf = plan.node_to_buf.at(id);
            size_t at = std::find(reads.begin(), reads.end(), buf) - reads.begin();
            if (at == reads.size()) reads.push_back(buf);
            return "$in" + std::to_string(at);
          };
          const std::string base = slot(n.inputs[0]), idx = slot(n.inputs[1]),
                            upd = slot(n.inputs[2]);
          int64_t outer, dim, inner;
          split_axis(n.shape, n.axis, outer, dim, inner);
          const int64_t idx_n = shape_numel(g.node(n.inputs[1]).shape);
          b << "  let i = gid % " << u(inner) << ";\n  let t = gid / " << u(inner) << ";\n"
            << "  let d = i32(t % " << u(dim) << ");\n  let o = t / " << u(dim) << ";\n"
            << "  var acc : f32 = " << base << "[gid];\n"
            << "  for (var k : u32 = 0u; k < " << u(idx_n) << "; k++) {\n"
            << "    var ix : i32 = i32(round(" << idx << "[k]));\n"
            << "    if (ix < 0) { ix += " << dim << "; }\n"
            << "    ix = clamp(ix, 0, " << (dim - 1) << ");\n"
            << "    if (ix == d) { acc += " << upd << "[(o * " << u(idx_n) << " + k) * " << u(inner)
            << " + i]; }\n  }\n  $out[gid] = acc;\n";
          emit_kernel(plan, kname, reads, out_buf, nelem, b.str());
          break;
        }

        case OpKind::OneHot: {
          const int idx_b = plan.node_to_buf.at(n.inputs[0]);
          const int64_t V = n.num_classes;
          // truncated, not rounded, as on the other backends
          b << "  let k = gid / " << u(V) << ";\n  let c = i32(gid % " << u(V) << ");\n"
            << "  $out[gid] = select(0.0, 1.0, i32($in0[k]) == c);\n";
          emit_kernel(plan, kname, {idx_b}, out_buf, nelem, b.str());
          break;
        }

        case OpKind::ArgMax: {
          const int in0 = plan.node_to_buf.at(n.inputs[0]);
          int64_t outer, dim, inner;
          split_axis(g.node(n.inputs[0]).shape, n.axis, outer, dim, inner);
          // the first of equal maxima
          b << "  let o = gid / " << u(inner) << ";\n  let i = gid % " << u(inner) << ";\n"
            << "  var best : f32 = $in0[o * " << u(dim * inner) << " + i];\n"
            << "  var best_d : u32 = 0u;\n"
            << "  for (var d : u32 = 1u; d < " << u(dim) << "; d++) {\n"
            << "    let v = $in0[(o * " << u(dim) << " + d) * " << u(inner) << " + i];\n"
            << "    if (best < v) { best = v; best_d = d; }\n  }\n"
            << "  $out[gid] = f32(best_d);\n";
          emit_kernel(plan, kname, {in0}, out_buf, nelem, b.str());
          break;
        }

        // A recurrence is not a kernel: the runtime runs the step's own plan
        // once a step, moving the carry between them. What is emitted here
        // is that plan and where its buffers are, exactly as for CUDA.
        case OpKind::Scan: {
          const auto& sub = *n.scan_sub;
          MetalStep st;
          st.kind = MetalStep::Kind::Scan;
          st.scan_steps = n.scan_steps;
          st.scan_lag = n.scan_lag;
          st.scan_carry_dim = n.scan_carry_dim;
          st.init_window_buf = plan.node_to_buf.at(n.inputs[0]);
          st.ys_buf = out_buf;
          st.sub_plan = std::make_shared<MetalGraphPlan>(emit_graph(*sub.graph));
          st.sub_carry_in_buf = st.sub_plan->node_to_buf.at(sub.carry_in);
          st.sub_step_out_buf = st.sub_plan->node_to_buf.at(sub.step_out);
          for (int m = 0; m < n.scan_num_seqs; ++m) {
            st.outer_seq_bufs.push_back(plan.node_to_buf.at(n.inputs[static_cast<size_t>(1 + m)]));
            const ValueId sub_seq = sub.seq_in[static_cast<size_t>(m)];
            st.sub_seq_in_bufs.push_back(st.sub_plan->node_to_buf.at(sub_seq));
            st.seq_elem_sizes.push_back(shape_numel(sub.graph->node(sub_seq).shape));
          }
          for (int c = 0; c < n.scan_num_caps; ++c) {
            st.outer_cap_bufs.push_back(
                plan.node_to_buf.at(n.inputs[static_cast<size_t>(1 + n.scan_num_seqs + c)]));
            const ValueId sub_cap = sub.cap_in[static_cast<size_t>(c)];
            st.sub_cap_in_bufs.push_back(st.sub_plan->node_to_buf.at(sub_cap));
            st.cap_elem_sizes.push_back(shape_numel(sub.graph->node(sub_cap).shape));
          }
          plan.steps.push_back(std::move(st));
          break;
        }

        case OpKind::ScanBwd: {
          const auto& sub = *n.scan_sub;
          MetalStep st;
          st.kind = MetalStep::Kind::ScanBwd;
          st.scan_steps = n.scan_steps;
          st.scan_lag = n.scan_lag;
          st.scan_carry_dim = n.scan_carry_dim;
          st.init_window_buf = plan.node_to_buf.at(n.inputs[0]);
          st.ys_buf = plan.node_to_buf.at(n.inputs[1]);
          st.d_ys_buf = plan.node_to_buf.at(n.inputs[2]);
          st.packed_out_buf = out_buf;
          st.sub_plan = std::make_shared<MetalGraphPlan>(emit_graph(*sub.graph));
          // what the runtime adds on the way back: the carry's adjoint, and
          // each captured tensor's gradient, a step at a time
          need_add(n.scan_carry_dim);
          need_add(n.scan_lag * n.scan_carry_dim);
          for (int c = 0; c < n.scan_num_caps; ++c) {
            need_add(shape_numel(sub.graph->node(sub.cap_in[static_cast<size_t>(c)]).shape));
          }
          st.sub_carry_in_buf = st.sub_plan->node_to_buf.at(sub.carry_in);
          st.sub_dy_in_buf = st.sub_plan->node_to_buf.at(sub.dy_in);
          st.sub_d_carry_out_buf = st.sub_plan->node_to_buf.at(sub.d_carry_out);
          for (int m = 0; m < n.scan_num_seqs; ++m) {
            st.outer_seq_bufs.push_back(plan.node_to_buf.at(n.inputs[static_cast<size_t>(3 + m)]));
            const ValueId sub_seq = sub.seq_in[static_cast<size_t>(m)];
            st.sub_seq_in_bufs.push_back(st.sub_plan->node_to_buf.at(sub_seq));
            st.sub_d_seq_out_bufs.push_back(
                st.sub_plan->node_to_buf.at(sub.d_seq_out[static_cast<size_t>(m)]));
            st.seq_elem_sizes.push_back(shape_numel(sub.graph->node(sub_seq).shape));
          }
          for (int c = 0; c < n.scan_num_caps; ++c) {
            st.outer_cap_bufs.push_back(
                plan.node_to_buf.at(n.inputs[static_cast<size_t>(3 + n.scan_num_seqs + c)]));
            const ValueId sub_cap = sub.cap_in[static_cast<size_t>(c)];
            st.sub_cap_in_bufs.push_back(st.sub_plan->node_to_buf.at(sub_cap));
            st.sub_d_cap_out_bufs.push_back(
                st.sub_plan->node_to_buf.at(sub.d_cap_out[static_cast<size_t>(c)]));
            st.cap_elem_sizes.push_back(shape_numel(sub.graph->node(sub_cap).shape));
          }
          plan.steps.push_back(std::move(st));
          break;
        }

        default:
          throw std::runtime_error(std::string("WGSL emitter: unhandled operation ") +
                                   op_kind_name(n.op));
      }
    }

    for (const auto& p : g.params) plan.param_bufs.push_back(plan.node_to_buf.at(p.value_id));
    for (const auto& inp : g.inputs) plan.input_bufs[inp.name] = plan.node_to_buf.at(inp.value_id);
    for (ValueId oid : g.outputs) plan.output_bufs.push_back(plan.node_to_buf.at(oid));
    return plan;
  }
};

size_t count_of(const std::string& s, const std::string& what) {
  size_t n = 0;
  for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + what.size())) ++n;
  return n;
}

}  // namespace

CompiledWGSL compile_wgsl(const IRGraph& g, const CodegenOptions& opts) {
  if (opts.precision != Precision::F32) {
    throw RefuseError("webgpu emits float32 only (webgpu-f32): WGSL has no float64");
  }
  CompiledWGSL out;
  out.precision = opts.precision;
  std::ostringstream os;
  emit_preamble(os);
  out.preamble_size = static_cast<size_t>(os.tellp());
  WgslGraphEmitter emitter(os, opts);
  out.root_plan = emitter.emit_graph(g);
  out.util_add_lengths = emitter.util_adds;
  out.util_add_prefix = emitter.add_prefix();
  out.wgsl_source = os.str();
  return out;
}

void validate_wgsl_static(const CompiledWGSL& compiled) {
  const std::string& s = compiled.wgsl_source;
  auto fail = [](const std::string& why) {
    throw std::runtime_error("WGSL validation failed: " + why);
  };
  if (s.find("fn s_pow(") == std::string::npos) fail("the scalar helpers are missing");

  int braces = 0, parens = 0, brackets = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    if (i + 1 < s.size() && s[i] == '/' && s[i + 1] == '/') {
      while (i < s.size() && s[i] != '\n') ++i;
      continue;
    }
    if (s[i] == '{') ++braces;
    else if (s[i] == '}') --braces;
    else if (s[i] == '(') ++parens;
    else if (s[i] == ')') --parens;
    else if (s[i] == '[') ++brackets;
    else if (s[i] == ']') --brackets;
    if (braces < 0 || parens < 0 || brackets < 0) fail("unbalanced delimiter");
  }
  if (braces != 0 || parens != 0 || brackets != 0) fail("unclosed delimiter");
  if (s.find('$') != std::string::npos) fail("a buffer placeholder was left in the source");
  for (const char* type : {"i32", "u32", "f32", "f16", "bool"}) {
    for (const char* decl : {"var ", "let "}) {
      if (s.find(std::string(decl) + type + " ") != std::string::npos) {
        fail(std::string("a value is named ") + type + ", a type's name");
      }
    }
  }

  size_t kernels = 0;
  std::function<void(const MetalGraphPlan&)> check_plan = [&](const MetalGraphPlan& plan) {
  for (const MetalStep& st : plan.steps) {
    if (st.kind != MetalStep::Kind::Kernel) {
      // a recurrence: its step is a plan of its own, in the same module
      if (!st.sub_plan) fail("a recurrence step without its plan");
      if (st.scan_steps < 0 || st.scan_lag < 1) fail("a recurrence step's counts");
      check_plan(*st.sub_plan);
      continue;
    }
    ++kernels;
    const std::string& k = st.kernel_name;
    if (count_of(s, "fn " + k + "(@builtin(global_invocation_id)") != 1) {
      fail("not exactly one entry point for " + k);
    }
    const size_t nb = st.buffer_args.size();
    if (nb < 1 || nb > static_cast<size_t>(kWgslMaxBindings)) {
      fail(k + " binds " + std::to_string(nb) + " buffers");
    }
    for (size_t r = 0; r + 1 < nb; ++r) {
      const std::string decl = "@group(0) @binding(" + std::to_string(r) + ") var<storage, read> " +
                               k + "_in" + std::to_string(r) + " :";
      if (count_of(s, decl) != 1) fail("binding " + std::to_string(r) + " of " + k);
      if (st.buffer_args[r] == st.buffer_args[nb - 1]) fail(k + " reads the buffer it writes");
    }
    const std::string out_decl = "@group(0) @binding(" + std::to_string(nb - 1) +
                                 ") var<storage, read_write> " + k + "_out :";
    if (count_of(s, out_decl) != 1) fail("the output binding of " + k);
    for (int bid : st.buffer_args) {
      if (bid < 0 || static_cast<size_t>(bid) >= plan.buffers.size()) {
        fail("out-of-range buffer on " + k);
      }
    }
    if (st.tg_x == 0 || st.tg_x > 256 || st.tg_y != 1 || st.tg_z != 1) {
      fail("workgroup size on " + k);
    }
    if (st.groups_x == 0 || st.groups_y == 0 || st.groups_z != 1 || st.groups_x > kMaxGroups ||
        st.groups_y > kMaxGroups) {
      fail("dispatch size on " + k);
    }
  }
  };
  check_plan(compiled.root_plan);
  for (int64_t n : compiled.util_add_lengths) {
    const std::string k = compiled.util_add_prefix + std::to_string(n);
    if (count_of(s, "fn " + k + "(@builtin(global_invocation_id)") != 1) {
      fail("not exactly one " + k);
    }
  }
  if (count_of(s, "@compute") != kernels + compiled.util_add_lengths.size()) {
    fail("entry points and steps differ in number");
  }
}

std::string emit_wgsl_targets_source(const std::vector<const IRGraph*>& graphs,
                                     const std::vector<std::string>& names,
                                     const CodegenOptions& opts) {
  std::string all;
  for (size_t i = 0; i < graphs.size(); ++i) {
    CodegenOptions cg = opts;
    if (graphs.size() > 1) cg.kernel_scope = "t" + std::to_string(i);
    CompiledWGSL w = compile_wgsl(*graphs[i], cg);
    validate_wgsl_static(w);
    if (i == 0) all += w.wgsl_source.substr(0, w.preamble_size);
    if (graphs.size() > 1) all += "\n// ==== Target: " + names[i] + " ====\n";
    all += w.wgsl_source.substr(w.preamble_size);
  }
  return all;
}

std::string emit_wgsl_plan_json(const std::vector<const IRGraph*>& graphs,
                                const std::vector<std::string>& names,
                                const CodegenOptions& opts) {
  auto quoted = [](const std::string& s) {
    std::string q = "\"";
    for (char c : s) {
      if (c == '"' || c == '\\') q += '\\';
      q += c;
    }
    return q + "\"";
  };
  auto dims = [](const Shape& s) {
    std::string t = "[";
    for (size_t i = 0; i < s.size(); ++i) t += (i ? "," : "") + std::to_string(s[i]);
    return t + "]";
  };
  std::string out = "{\"targets\":[";
  for (size_t i = 0; i < graphs.size(); ++i) {
    const IRGraph& g = *graphs[i];
    if (!g.params.empty()) {
      throw RefuseError("--plan: '" + names[i] + "' has unknowns to solve for; only evaluated targets have a plan");
    }
    CodegenOptions cg = opts;
    if (graphs.size() > 1) cg.kernel_scope = "t" + std::to_string(i);
    const CompiledWGSL w = compile_wgsl(g, cg);
    const MetalGraphPlan& p = w.root_plan;
    std::unordered_map<int, std::string> input_of;
    for (const auto& [name, buf] : p.input_bufs) input_of[buf] = name;

    out += std::string(i ? "," : "") + "\n{\"name\":" + quoted(names[i]) + ",\"buffers\":[";
    for (size_t b = 0; b < p.buffers.size(); ++b) {
      const MetalBufferSpec& spec = p.buffers[b];
      out += std::string(b ? "," : "") + "\n{\"numel\":" + std::to_string(spec.numel);
      auto it = input_of.find(static_cast<int>(b));
      if (it != input_of.end()) out += ",\"input\":" + quoted(it->second);
      if (spec.is_const) {
        out += ",\"values\":[";
        for (size_t k = 0; k < spec.const_values.size(); ++k) {
          const float v = static_cast<float>(spec.const_values[k]);
          if (!std::isfinite(v)) throw RefuseError("--plan: a constant of '" + names[i] + "' is not finite in float32");
          char num[32];
          std::snprintf(num, sizeof num, "%s%.9g", k ? "," : "", static_cast<double>(v));
          out += num;
        }
        out += "]";
      }
      out += "}";
    }
    out += "],\n\"steps\":[";
    for (size_t k = 0; k < p.steps.size(); ++k) {
      const MetalStep& st = p.steps[k];
      if (st.kind != MetalStep::Kind::Kernel) {
        throw RefuseError("--plan: '" + names[i] + "' holds a recurrence; emit its step and loop in the host");
      }
      out += std::string(k ? "," : "") + "\n{\"kernel\":" + quoted(st.kernel_name) + ",\"buffers\":[";
      for (size_t b = 0; b < st.buffer_args.size(); ++b) {
        out += (b ? "," : "") + std::to_string(st.buffer_args[b]);
      }
      out += "],\"groups\":[" + std::to_string(st.groups_x) + "," + std::to_string(st.groups_y) + "," +
             std::to_string(st.groups_z) + "]}";
    }
    out += "],\n\"outputs\":[";
    for (size_t k = 0; k < p.output_bufs.size(); ++k) {
      out += std::string(k ? "," : "") + "{\"buffer\":" + std::to_string(p.output_bufs[k]) + ",\"shape\":" +
             dims(g.node(g.outputs[k]).shape) + "}";
    }
    out += "]}";
  }
  return out + "\n]}\n";
}

}  // namespace sel2metal
