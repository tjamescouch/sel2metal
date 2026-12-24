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

// Large element-wise operations are split over threads (on by default). Off,
// every operation runs on the calling thread; the results are the same bits
// either way, which tests/test_main.cpp checks.
void set_cpu_parallel(bool on);

// A node's values are freed once nothing later reads them (on by default).
// Off, every node's values are kept until the graph has run, as they used to
// be; the results are the same bits either way, which the tests check.
void set_cpu_free_early(bool on);

// Evaluates parameter- and input-independent subgraphs once at compile time and replaces
// their frontier outputs with OpKind::Const nodes.
void fold_constants(IRGraph& g);

}  // namespace sel2metal
