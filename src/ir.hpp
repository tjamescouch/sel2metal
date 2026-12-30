#pragma once
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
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
  Log1p,
  Expm1,
  Sqrt,
  Sin,
  Cos,
  Tanh,
  Erf,
  Sigmoid,
  Softplus,
  Relu,
  Abs,
  Floor,
  Sign,
  Step,
  RngStep,      // the next state of a random stream; split_rng_states removes it
  StopGrad,

  // Binary elementwise (identical input shapes)
  Add,
  Sub,
  Mul,
  Div,
  Mod,
  Atan2,
  Pow,
  MaxElem,
  MinElem,
  CmpEq,
  CmpNe,
  CmpLt,
  CmpLe,
  RngHi,        // the next state of (hi + lo), its high half: a multiple of 65,536
  RngLo,        // and its low half (rng_split.cpp)
  RngMod,       // mod(half, m), m whole, in integers: no compiler can reorder it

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
  ArgMax,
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

// A subscript of the program: the node's values must lie in -length .. length - 1.
struct SubscriptBound {
  std::string where;       // as the program writes it: `v[2 i]`
  int axis = 0;            // of the indexed tensor, counted from 0
  int64_t length = 0;
};

struct IRNode {
  ValueId id = -1;
  OpKind op = OpKind::Const;
  Shape shape;
  std::vector<ValueId> inputs;

  // Attributes
  std::string name;               // Input / Param debug name
  std::vector<double> const_data; // Const values (row-major)
  int axis = 0;                   // Reduce*, ArgMax, Softmax, Slice, Concat, Gather, ScatterAdd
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

  std::vector<SubscriptBound> subscripts;  // until judge_subscripts has settled them
};

struct ChebFuncMeta {
  bool is_cheb = false;
  std::vector<std::pair<double, double>> domains; // [a_k, b_k] per input variable
  int out_dim = 0;                                // 0 for scalar R, k > 0 for vector R[k]
};

struct ParamSpec {
  std::string name;
  ValueId value_id = -1;
  Shape shape;
  std::vector<double> init_values;
  std::vector<double> init_opt_m;
  std::vector<double> init_opt_v;
  double lower_bound = -std::numeric_limits<double>::infinity();
  double upper_bound = std::numeric_limits<double>::infinity();
  std::string init_kind = "zero"; // "zero", "glorot", "normal"
  bool has_explicit_start = false;
  ChebFuncMeta cheb_meta;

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
  // "auto", "lbfgs", "newton", "lsq", "adam", "sgd", "diloco", "eigen", "grid", "nelder", "gda", "eg", "rule"
  std::string method = "auto";
  double lr = 1e-2;
  int steps = 0; // 0 = solver default
  std::string inner_method = "adam"; // for method == "diloco": "adam" or "sgd"
  double diloco_eta = 0.7;
  double diloco_mu = 0.9;
  int diloco_H = 100;
};

struct StrategySpec {
  std::vector<SolverStageSpec> stages; // supports `lbfgs(100) >> newton`
  int seed_lo = 0;
  int seed_hi = 0;
  bool has_seeds = false;
  int program_seed = 0;        // LowerOptions::seed (`--seed`): moves the batches with the start
  int batch_size = 0;          // `batch B`
  int measure_rows = 0;        // `measure M`
  int warmup_steps = 0;        // `warmup W`
  bool cosine_decay = false;   // `decay cosine`
  int opt_step_offset = 0;     // global steps completed before this run (`opt::step` / `<target>.opt_step`)
  int opt_horizon_steps = 0;   // global schedule horizon (`opt::horizon_steps` / `<target>.opt_horizon_steps`)
  double opt_min_lr_ratio = 0.0; // cosine floor ratio (`opt::min_lr_ratio` / `<target>.opt_min_lr_ratio`)
  double weight_decay = 0.0;   // `wd W` or `opt::weight_decay` (decoupled weight decay on 2D+ non-posenc weights)
  double grad_clip = 0.0;      // `clip C` or `opt::grad_clip` (global L2 gradient norm clip)
  int quad_points = 0;         // `quad N`
  int samples = 64;            // `samples N`
  int iterations = 0;          // `iterations K` (for iterated selection recurrences)
  int rule_steps = 0;          // `steps N` (for `via rule(step) steps N`)
  int workers = 0;             // `workers K` (for `via adam(...) >> diloco(eta, mu, H) workers K`)
  std::vector<double> grid_values; // explicit 1D search grid for `via grid(...)`
  bool grid_positive = false;
};

enum class TaskKind {
  Evaluate,   // Pure tensor expression evaluation (e.g. C, attn, recurrence, gradient, picture)
  Selection,  // @ / @+ / _ / ^ continuous optimization (unconstrained, box-bounded, or AL-constrained)
  Eigen,      // Generalized symmetric eigenvalue problem (`A x = lambda B x` on linear null space)
  Saddle,     // Two-player min-max saddle problem (`@[x] ^[y] f(x, y)`)
};

// A selection inside this target (`x^2 + (max[y: R] ...)`). It is solved inside
// the graph by a rule that is exact only where its objective is quadratic and
// has an optimum. The graph below evaluates that objective around the answer
// the rule gave, so that the solver can check both before it claims anything.
struct InnerSelectionCheck {
  std::string label;       // as the program writes it
  std::string delta_name;  // Input: the step away from the inner answer, of `item` shape
  Shape item;
  int value_out = -1;      // graph outputs: the inner objective, minimised, one a batch row,
  int point_out = -1;      // the inner answer, [batch, item],
  int grad_out = -1;       // and d(sum of values)/d(point); -1 where the body has a recurrence
};

struct CompiledTarget {
  std::string name;
  TaskKind kind = TaskKind::Evaluate;
  std::string sel_kind = "argmin"; // "argmin", "argmax", "min", "max"
  bool maximize = false;
  bool non_smooth = false;

  IRGraph forward_graph;
  ValueId primary_output = -1;     // objective scalar (for Selection) or evaluated tensor (for Evaluate)

  // Optional flattened equality (`c_eq(x) = 0`) and inequality (`c_ineq(x) <= 0`) residuals in forward_graph:
  ValueId eq_output = -1;
  ValueId ineq_output = -1;
  int64_t num_eq = 0;
  int64_t num_ineq = 0;

  // Populated by autodiff for Selection / Eigen / Saddle targets:
  IRGraph val_grad_graph;
  ValueId loss_output = -1;        // minimization loss (or Augmented Lagrangian when constrained)
  ValueId raw_obj_output = -1;     // original unscaled objective value
  std::vector<ValueId> grad_outputs; // 1-to-1 with val_grad_graph.params
  ValueId vg_eq_output = -1;       // remapped eq_output inside val_grad_graph (if num_eq > 0)
  ValueId vg_ineq_output = -1;     // remapped ineq_output inside val_grad_graph (if num_ineq > 0)

  // For TaskKind::Saddle: params[0..num_outer_params-1] belong to outer player, rest to inner player
  size_t num_outer_params = 0;

  // Selections inside this one, with the graph that checks them; its params are
  // val_grad_graph's, in the same order. `inner_uncheckable` names one that
  // cannot be reached from outside (it sits inside a recurrence's step).
  IRGraph inner_check_graph;
  std::vector<InnerSelectionCheck> inner_checks;
  std::string inner_uncheckable;

  // The subscripts whose values depend on the unknowns, evaluated at the answer
  // (subscripts.hpp); its params are val_grad_graph's. Empty for nearly all targets.
  IRGraph subscript_graph;

  // For `via rule(step)`: one compiled step IRGraph per decision parameter + number of state tensors
  int rule_num_states = 0;
  std::vector<IRGraph> rule_step_graphs;

  StrategySpec strategy;
};

struct CompiledProgram {
  std::vector<CompiledTarget> targets;
};

std::string format_ir(const IRGraph& g, const std::string& header = "");

}  // namespace sel2metal
