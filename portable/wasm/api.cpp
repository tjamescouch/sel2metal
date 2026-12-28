// The WebAssembly build's entry point for a page or a script: one call that
// takes a sel program as text and gives back what the command line prints,
// as JSON. There is no file, no argv and no document here; web/sel2metal.mjs
// is the JavaScript side.
//
//   sel2metal_run(source, targets, seed, backend) -> JSON, owned by this module
//     backend: "" or "cpu" for the float64 reference, "webgpu-f32" for the
//     page's GPU (the module built with WEBGPU=1 only)
//     {"ok": true, "backend": "cpu-wasm-f64", "results": [
//        {"name", "status", "backend", "solver", "objective", "grad_inf",
//         "iterations", "evals", "shape", "numel", "kind", "params",
//         "witness"} ...]}
//     {"ok": false, "refused": true|false, "message": "..."}
//   sel2metal_value(i), sel2metal_value_len(i): the i-th result's numbers,
//     float64, read straight out of the module's memory. Valid until the
//     next sel2metal_run.
//   sel2metal_data_clear(), sel2metal_data_put(name, values, n, shape, rank):
//     the program's data (what `--data in.npz` gives the command line), held
//     by the module until cleared and read by sel2metal_run and sel2metal_emit.
//   sel2metal_emit(source, targets, seed) -> JSON: what `emit --target wgsl
//     --plan` writes, without a file: {"ok": true, "wgsl": "...", "plan": {...}}
//     or a failure as above. The page runs the kernels on its own device.
//   sel2metal_definitions(source) -> JSON: the top-level definitions, in order,
//     each {"name", "function", "params", "uses"}; nothing is run.
#include <emscripten.h>

#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "lower.hpp"
#include "solvers.hpp"
#include "wgsl_codegen.hpp"

using namespace sel2metal;

namespace {

std::string g_json;
std::vector<TargetResult> g_results;
DataMap g_data;   // sel2metal_data_put: the program's named inputs

std::string quoted(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", c);
          out += buf;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  return out + "\"";
}

// JSON has no nan or inf: they go out as null
std::string number(double v) {
  if (!std::isfinite(v)) return "null";
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.17g", v);
  return buf;
}

std::string failure(bool refused, const std::string& message) {
  return std::string("{\"ok\": false, \"refused\": ") + (refused ? "true" : "false") +
         ", \"message\": " + quoted(message) + "}";
}

// One result, as the JSON the page reads.
std::string result_json(const TargetResult& r) {
  std::ostringstream os;
  os << "{\"name\": " << quoted(r.name) << ", \"status\": " << quoted(r.status)
     << ", \"backend\": " << quoted(r.active_backend) << ", \"solver\": "
     << quoted(r.solver_chain);
  if (r.kind != TaskKind::Evaluate) {
    os << ", \"objective\": " << number(r.objective) << ", \"grad_inf\": "
       << number(r.grad_inf_norm) << ", \"iterations\": " << r.iterations
       << ", \"evals\": " << r.eval_calls;
  }
  os << ", \"shape\": [";
  for (size_t d = 0; d < r.value_shape.size(); ++d) os << (d ? ", " : "") << r.value_shape[d];
  os << "], \"numel\": " << r.value.size() << ", \"kind\": "
     << quoted(r.kind == TaskKind::Evaluate ? "value" : "selection") << ", \"params\": [";
  // every unknown of a selection, by name: `value` holds only the first
  for (size_t p = 0; p < r.params.size(); ++p) {
    os << (p ? ", " : "") << "{\"name\": " << quoted(r.params[p].name) << ", \"shape\": [";
    for (size_t d = 0; d < r.params[p].shape.size(); ++d) {
      os << (d ? ", " : "") << r.params[p].shape[d];
    }
    os << "], \"numel\": " << r.params[p].values.size() << "}";
  }
  os << "]";
  // via eigen: every level from the one solve, least first
  if (!r.spectrum.empty()) {
    os << ", \"spectrum\": [";
    for (size_t k = 0; k < r.spectrum.size(); ++k) os << (k ? ", " : "") << number(r.spectrum[k]);
    os << "]";
  }
  os << ", \"witness\": " << quoted(format_target_result(r)) << "}";
  return os.str();
}

// While a program runs, the page is told what the solver is doing: at most
// ten times a second {"target", "evals", "objective"}, and for every target
// as it finishes {"done": true, "result": {...}}. During that second call
// the finished result is result -1 to sel2metal_value and sel2metal_param,
// so the page can draw it before the rest of the program is done.
EM_JS(void, sel2metal_post_progress, (const char* json), {
  if (Module["onProgress"]) Module["onProgress"](UTF8ToString(json));
});

const TargetResult* g_live = nullptr;
double g_last_post = -1e300;

void watch(const Progress& p) {
  if (p.result) {
    g_live = p.result;
    const std::string j = "{\"done\": true, \"result\": " + result_json(*p.result) + "}";
    sel2metal_post_progress(j.c_str());
    g_live = nullptr;
    return;
  }
  const double now = emscripten_get_now();
  if (now - g_last_post < 100.0) return;
  g_last_post = now;
  const std::string j = "{\"done\": false, \"target\": " + quoted(p.target) + ", \"evals\": " +
                        std::to_string(p.evals) + ", \"objective\": " + number(p.objective) + "}";
  sel2metal_post_progress(j.c_str());
}

const TargetResult* result_at(int i) {
  if (i == -1) return g_live;
  if (i < 0 || static_cast<size_t>(i) >= g_results.size()) return nullptr;
  return &g_results[static_cast<size_t>(i)];
}

// "red, green blue" -> {"red", "green", "blue"}
std::vector<std::string> split_names(const char* s) {
  std::vector<std::string> out;
  std::string cur;
  for (const char* p = s ? s : ""; ; ++p) {
    if (*p == '\0' || *p == ',' || *p == ' ' || *p == '\n' || *p == '\t') {
      if (!cur.empty()) out.push_back(cur);
      cur.clear();
      if (*p == '\0') break;
    } else {
      cur += *p;
    }
  }
  return out;
}

}  // namespace

extern "C" {

const char* sel2metal_run(const char* source, const char* targets, int seed,
                          const char* backend) {
  g_results.clear();
  set_progress_observer(watch);
  try {
    LowerOptions lopts;
    std::vector<std::string> names = split_names(targets);
    if (names.size() == 1) {
      lopts.target_name = names[0];
    } else {
      lopts.target_names = names;
    }
    lopts.seed = seed;
    RunOptions ropts;
    const std::string on = backend ? backend : "";
    if (on.empty() || on == "cpu") {
      ropts.backend = EvalBackend::CpuRef;
    } else if (on == "webgpu-f32") {
      ropts.backend = EvalBackend::WebGpuF32;   // refused by name in a module built without it
    } else {
      throw RefuseError("backend '" + on + "' is not one this module has: cpu, webgpu-f32");
    }
    g_results = execute_sel_program(source ? source : "", g_data, lopts, ropts);
    if (g_results.empty()) {
      g_json = failure(false, "no runnable targets found in the program");
      return g_json.c_str();
    }
    std::ostringstream os;
    os << "{\"ok\": true, \"backend\": " << quoted(g_results[0].active_backend)
       << ", \"results\": [";
    for (size_t i = 0; i < g_results.size(); ++i) os << (i ? ", " : "") << result_json(g_results[i]);
    os << "]}";
    g_json = os.str();
  } catch (const RefuseError& e) {
    g_results.clear();
    g_json = failure(true, e.what());
  } catch (const std::exception& e) {
    g_results.clear();
    g_json = failure(false, e.what());
  }
  return g_json.c_str();
}

const double* sel2metal_value(int i) {
  const TargetResult* r = result_at(i);
  return r ? r->value.data() : nullptr;
}

int sel2metal_value_len(int i) {
  const TargetResult* r = result_at(i);
  return r ? static_cast<int>(r->value.size()) : 0;
}

// The k-th unknown of the i-th result (a selection's), and its length.
const double* sel2metal_param(int i, int k) {
  const TargetResult* r = result_at(i);
  if (!r || k < 0 || static_cast<size_t>(k) >= r->params.size()) return nullptr;
  return r->params[static_cast<size_t>(k)].values.data();
}

int sel2metal_param_len(int i, int k) {
  const TargetResult* r = result_at(i);
  if (!r || k < 0 || static_cast<size_t>(k) >= r->params.size()) return 0;
  return static_cast<int>(r->params[static_cast<size_t>(k)].values.size());
}

void sel2metal_data_clear() { g_data.clear(); }

// One named input: n float64 values, row-major, of the given shape (rank 0 is a
// scalar). A name put again replaces the old one.
int sel2metal_data_put(const char* name, const double* values, int n, const int* shape, int rank) {
  TensorData t;
  size_t want = 1;
  for (int d = 0; d < rank; ++d) {
    t.shape.push_back(shape[d]);
    want *= static_cast<size_t>(shape[d]);
  }
  if (n < 0 || static_cast<size_t>(n) != want) return 0;
  t.values.assign(values, values + n);
  g_data[name ? name : ""] = std::move(t);
  return 1;
}

const char* sel2metal_emit(const char* source, const char* targets, int seed) {
  try {
    LowerOptions lopts;
    std::vector<std::string> names = split_names(targets);
    if (names.size() == 1) {
      lopts.target_name = names[0];
    } else {
      lopts.target_names = names;
    }
    lopts.seed = seed;
    CompiledProgram prog = compile_sel_source(source ? source : "", g_data, lopts);
    if (prog.targets.empty()) {
      g_json = failure(false, "no runnable targets found in the program");
      return g_json.c_str();
    }
    CodegenOptions cg;
    cg.precision = Precision::F32;
    std::vector<const IRGraph*> graphs;
    std::vector<std::string> tnames;
    for (const auto& t : prog.targets) {
      graphs.push_back(t.kind == TaskKind::Evaluate ? &t.forward_graph : &t.val_grad_graph);
      tnames.push_back(t.name);
    }
    const std::string wgsl = emit_wgsl_targets_source(graphs, tnames, cg);
    const std::string plan = emit_wgsl_plan_json(graphs, tnames, cg);
    g_json = "{\"ok\": true, \"wgsl\": " + quoted(wgsl) + ", \"plan\": " + plan + "}";
  } catch (const RefuseError& e) {
    g_json = failure(true, e.what());
  } catch (const std::exception& e) {
    g_json = failure(false, e.what());
  }
  return g_json.c_str();
}

const char* sel2metal_definitions(const char* source) {
  try {
    std::ostringstream os;
    os << "{\"ok\": true, \"definitions\": [";
    bool first = true;
    for (const auto& d : program_definitions(source ? source : "")) {
      os << (first ? "" : ", ") << "{\"name\": " << quoted(d.name)
         << ", \"function\": " << (d.is_function ? "true" : "false") << ", \"params\": [";
      for (size_t i = 0; i < d.params.size(); ++i) os << (i ? ", " : "") << quoted(d.params[i]);
      os << "], \"uses\": [";
      for (size_t i = 0; i < d.uses.size(); ++i) os << (i ? ", " : "") << quoted(d.uses[i]);
      os << "]}";
      first = false;
    }
    os << "]}";
    g_json = os.str();
  } catch (const RefuseError& e) {
    g_json = failure(true, e.what());
  } catch (const std::exception& e) {
    g_json = failure(false, e.what());
  }
  return g_json.c_str();
}

}  // extern "C"
