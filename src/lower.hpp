#pragma once
#include "ast.hpp"
#include "ir.hpp"
#include "npz.hpp"
#include <string>
#include <vector>

namespace sel2metal {

struct LowerOptions {
  // Optional single target name to compile (empty = compile all top-level evaluated/selection targets)
  std::string target_name;
  // Planted-bug hooks for THESIS.md T4 falsifiability tests (defaults are 1.0 / 0 = exact):
  double vjp_sign_scale = 1.0;
  double softmax_temp_scale = 1.0;
  int scan_lag_corrupt = 0;
};

CompiledProgram lower_program(const std::vector<StmtPtr>& stmts, const DataMap& data = {},
                              const LowerOptions& opts = {});

CompiledProgram compile_sel_source(const std::string& src, const DataMap& data = {},
                                   const LowerOptions& opts = {});

}  // namespace sel2metal
