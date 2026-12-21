#pragma once
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace sel2metal {

using ValueId = int;
using Shape = std::vector<int64_t>;

inline int64_t shape_numel(const Shape& s) {
  int64_t n = 1;
  for (int64_t d : s) n *= d;
  return n;
}

inline std::string format_shape(const Shape& s) {
  if (s.empty()) return "()";
  std::ostringstream os;
  os << "[";
  for (size_t i = 0; i < s.size(); ++i) {
    if (i > 0) os << ", ";
    os << s[i];
  }
  os << "]";
  return os.str();
}

enum class OpKind {
  Input,
  Param,
  Const,

  // Unary elementwise
  Neg,
  Exp,
  Log,
  Sqrt,
  Sin,
  Cos,
  Tanh,
  Sigmoid,
  Softplus,
  Relu,
  Abs,
  Sign,
  Step,
  StopGrad,

  // Binary elementwise (identical input shapes)
  Add,
  Sub,
  Mul,
  Div,
  Pow,
  MaxElem,
  MinElem,
  CmpEq,
  CmpNe,
  CmpLt,
  CmpLe,

  // Ternary elementwise (identical input shapes)
  Where,

  // Shape / indexing
  Reshape,
  Broadcast,
  Permute,
  Slice,
  Concat,
  Gather,
  ScatterAdd,
  OneHot,

  // Linear algebra
  MatMul,
  BatchedMatMul,

  // Reductions & normalized transforms (single axis)
  ReduceSum,
  ReduceMax,
  ReduceMin,
  ReduceProd,
  ReduceLse,
  Softmax,

  // Structured recurrence scan & reverse-mode BPTT scan
  Scan,
  ScanBwd,
};

const char* op_kind_name(OpKind k);

struct IRGraph;

struct ScanSubgraph {
  std::shared_ptr<IRGraph> graph;
  // Forward Scan inputs inside `graph`:
  //   carry_in: [K, D_carry]
  //   seq_in[0..M-1]: shape of seq_m[s] (seq_m.shape[1:])
  //   cap_in[0..C-1]: shape of cap_c
  //   step_out: [D_carry]
  ValueId carry_in = -1;
  std::vector<ValueId> seq_in;
  std::vector<ValueId> cap_in;
  ValueId step_out = -1;

  // For ScanBwd:
  //   dy_in: [D_carry] (total cotangent dL/dy_s = d_ys[s] + adj_carry[K-1])
  //   d_carry_out: [K, D_carry]
  //   d_seq_out[0..M-1]: same shape as seq_in[m]
  //   d_cap_out[0..C-1]: same shape as cap_in[c]
  ValueId dy_in = -1;
  ValueId d_carry_out = -1;
  std::vector<ValueId> d_seq_out;
  std::vector<ValueId> d_cap_out;
};

struct IRNode {
  ValueId id = -1;
  OpKind op = OpKind::Const;
  Shape shape;
  std::vector<ValueId> inputs;

  // Attributes
  std::string name;               // Input / Param debug name
  std::vector<double> const_data; // Const values (row-major)
  int axis = 0;                   // Reduce*, Softmax, Slice, Concat, Gather, ScatterAdd
  int64_t slice_start = 0;        // Slice
  int64_t slice_end = 0;          // Slice
  int64_t num_classes = 0;        // OneHot
  bool keepdims = false;          // Reduce*
  std::vector<int> perm;          // Permute

  // Scan / ScanBwd attributes
  int64_t scan_steps = 0;         // S = T - K
  int64_t scan_lag = 1;           // K
  int64_t scan_carry_dim = 0;     // D_carry
  int scan_num_seqs = 0;          // M
  int scan_num_caps = 0;          // C
  std::shared_ptr<ScanSubgraph> scan_sub;
};

struct ParamSpec {
  std::string name;
  ValueId value_id = -1;
  Shape shape;
  std::vector<double> init_values;
  double lower_bound = -std::numeric_limits<double>::infinity();
  double upper_bound = std::numeric_limits<double>::infinity();
  std::string init_kind = "zero"; // "zero", "glorot", "normal"

  bool has_bounds() const {
    return lower_bound > -std::numeric_limits<double>::infinity() ||
           upper_bound < std::numeric_limits<double>::infinity();
  }
};

struct InputSpec {
  std::string name;
  ValueId value_id = -1;
  Shape shape;
  std::vector<double> default_values;
  bool is_minibatch_index = false;
  int64_t dataset_rows = 0;
};

struct IRGraph {
  std::vector<IRNode> nodes;
  std::vector<ParamSpec> params;
  std::vector<InputSpec> inputs;
  std::vector<ValueId> outputs;

  ValueId add_node(IRNode n) {
    ValueId id = static_cast<ValueId>(nodes.size());
    n.id = id;
    nodes.push_back(std::move(n));
    return id;
  }

  const IRNode& node(ValueId id) const { return nodes.at(static_cast<size_t>(id)); }
  IRNode& node(ValueId id) { return nodes.at(static_cast<size_t>(id)); }

  ValueId add_const(Shape s, std::vector<double> vals) {
    IRNode n;
    n.op = OpKind::Const;
    n.shape = std::move(s);
    n.const_data = std::move(vals);
    return add_node(std::move(n));
  }

  ValueId add_scalar(double v) { return add_const({}, {v}); }
};

struct SolverStageSpec {
  std::string method = "auto"; // "auto", "lbfgs", "newton", "adam", "sgd", "eigen"
  double lr = 1e-2;
  int steps = 0;               // 0 = solver default
};

struct StrategySpec {
  std::vector<SolverStageSpec> stages; // supports `lbfgs(100) >> newton`
  int seed_lo = 0;
  int seed_hi = 0;
  bool has_seeds = false;
  int batch_size = 0;          // `batch B`
  int quad_points = 0;         // `quad N`
  int samples = 64;            // `samples N`
};

enum class TaskKind {
  Evaluate,   // Pure tensor expression evaluation (e.g. C, attn, recurrence, gradient)
  Selection,  // @ / @+ / _ / ^ continuous optimization over decision variables
  Eigen,      // Symmetric eigenvalue problem (`@[v: [n]] v . (A v) st ||v||^2 = 1 via eigen`)
};

struct CompiledTarget {
  std::string name;
  TaskKind kind = TaskKind::Evaluate;
  std::string sel_kind = "argmin"; // "argmin", "argmax", "min", "max"
  bool maximize = false;
  bool non_smooth = false;

  IRGraph forward_graph;
  ValueId primary_output = -1;     // objective scalar (for Selection) or evaluated tensor (for Evaluate)

  // Populated by autodiff for Selection targets:
  IRGraph val_grad_graph;
  ValueId loss_output = -1;        // minimization loss (+obj or -obj if maximize)
  ValueId raw_obj_output = -1;     // original objective value
  std::vector<ValueId> grad_outputs; // 1-to-1 with val_grad_graph.params

  // For TaskKind::Eigen:
  Shape eigen_matrix_shape;
  std::vector<double> eigen_matrix; // symmetric [N, N] matrix extracted from quadratic form

  StrategySpec strategy;
};

struct CompiledProgram {
  std::vector<CompiledTarget> targets;
};

std::string format_ir(const IRGraph& g, const std::string& header = "");

}  // namespace sel2metal
