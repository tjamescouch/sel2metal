#pragma once
#include "ast.hpp"
#include "ir.hpp"
#include "npz.hpp"
#include "solvers.hpp"
#include <string>
#include <vector>

namespace sel2metal {

struct LowerOptions {
  // Optional single target name to compile/run (empty = compile/run all top-level targets)
  std::string target_name;
  // Base directory of the .sel file for resolving relative text/csv/npz/images/corpus paths
  std::string base_dir;
  int seed = 0;
  // Planted-bug hooks for THESIS.md T4 falsifiability tests (defaults are 1.0 / 0 = exact):
  double vjp_sign_scale = 1.0;
  double softmax_temp_scale = 1.0;
  int scan_lag_corrupt = 0;
};

CompiledProgram lower_program(const std::vector<StmtPtr>& stmts, const DataMap& data = {},
                              const LowerOptions& opts = {});

CompiledProgram compile_sel_source(const std::string& src, const DataMap& data = {},
                                   const LowerOptions& opts = {});

// Compiles and executes a .sel program sequentially, publishing solved selection values,
// Chebyshev functions, trained module weights, and iterated selection recurrences into scope
// for downstream selections and evaluated definitions.
std::vector<TargetResult> execute_sel_program(const std::string& src,
                                              const DataMap& data = {},
                                              const LowerOptions& lopts = {},
                                              const RunOptions& ropts = {});

}  // namespace sel2metal
