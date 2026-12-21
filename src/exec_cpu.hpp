#pragma once
#include "ir.hpp"
#include <unordered_map>
#include <vector>

namespace sel2metal {

struct ExecutionInputs {
  // Parameter buffers indexed 0 .. g.params.size()-1
  std::vector<std::vector<double>> params;
  // Optional overrides for g.inputs by input name (uses InputSpec::default_values if absent)
  std::unordered_map<std::string, std::vector<double>> inputs;
};

// Executes `g` in IEEE-754 float64 on CPU using Apple Accelerate.framework (cblas_dgemm)
// for matrix and batched-matrix multiplications. Returns buffers corresponding 1-to-1
// with `g.outputs`.
std::vector<std::vector<double>> execute_ir_cpu(const IRGraph& g, const ExecutionInputs& in);

// Evaluates parameter- and input-independent subgraphs once at compile time and replaces
// their frontier outputs with OpKind::Const nodes.
void fold_constants(IRGraph& g);

}  // namespace sel2metal
