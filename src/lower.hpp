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
  // Optional list of target names to solve/evaluate in topological order in a single session
  std::vector<std::string> target_names;
  // Base directory of the .sel file for resolving relative text/csv/npz/images/corpus paths
  std::string base_dir;
  // Optional fallback directory (e.g. build/sel_data/<example>) checked if a relative data file
  // is not present in base_dir (keeps imported $SEL_REPO read-only and clean)
  std::string fallback_dir;
  // Optional SEL definitions bound after solving `target_name` in execute_sel_program
  std::string post_solve_sel;
  // Optional tensor definitions evaluated in the live solved session after solving `target_name`
  std::vector<std::string> extra_eval_targets;
  int seed = 0;
  // Let execute_sel_program take the caller's input data: move large start values
  // (>= 65,536 numbers) out of it and clear it before the final target runs, to free
  // memory on multi-GiB runs. Only for a caller that will not use the DataMap again
  // (the CLI). Off by default: a library caller keeps its data intact.
  bool release_input_data = false;
  // The compiled program is handed out and given its named data when it runs
  // (`sel2metal emit`): a subscript may not rely on the values given here.
  bool data_may_change = false;
  // Planted-bug hooks for THESIS.md T4 falsifiability tests (defaults are 1.0 / 0 = exact):
  double vjp_sign_scale = 1.0;
  double softmax_temp_scale = 1.0;
  int scan_lag_corrupt = 0;
};

// The program's top-level definitions, in order: each name, whether it is a
// function (and its parameters), and the free names its body uses (other
// definitions, data names and prelude functions alike; binder- and
// parameter-bound names excluded). For a caller that must decide what a
// definition depends on without running it, such as a page that computes the
// state-independent tables once and steps the rest.
struct DefinitionInfo {
  std::string name;
  bool is_function = false;
  std::vector<std::string> params;
  std::vector<std::string> uses;
};
std::vector<DefinitionInfo> program_definitions(const std::string& src);

CompiledProgram lower_program(const std::vector<StmtPtr>& stmts, const DataMap& data = {},
                              const LowerOptions& opts = {});

CompiledProgram compile_sel_source(const std::string& src, const DataMap& data = {},
                                   const LowerOptions& opts = {});

// Compiles and executes a .sel program sequentially, publishing solved selection values,
// Chebyshev functions, trained module weights, where-helpers, and iterated selection recurrences
// into scope for downstream selections and evaluated definitions.
std::vector<TargetResult> execute_sel_program(const std::string& src,
                                              const DataMap& data = {},
                                              const LowerOptions& lopts = {},
                                              const RunOptions& ropts = {});

}  // namespace sel2metal
