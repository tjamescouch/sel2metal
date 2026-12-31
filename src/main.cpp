#include "subscripts.hpp"
#include "ast.hpp"
#include "cuda_codegen.hpp"
#include "cuda_runtime.hpp"
#include "data_loader.hpp"
#include "ir.hpp"
#include "lower.hpp"
#include "metal_runtime.hpp"
#include "msl_codegen.hpp"
#include "npz.hpp"
#include "parser.hpp"
#include "printer.hpp"
#include "solvers.hpp"
#include "wgsl_codegen.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

std::string read_text_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("cannot open file '" + path + "'");
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

void write_text_file(const std::string& path, const std::string& text) {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) {
    throw std::runtime_error("cannot write file '" + path + "'");
  }
  ofs << text;
}

std::string infer_fallback_data_dir(const std::string& sel_file, const std::string& explicit_dir) {
  if (!explicit_dir.empty()) return explicit_dir;
  if (const char* env_dd = std::getenv("SEL2METAL_DATA_DIR")) {
    if (*env_dd) return std::string(env_dd);
  }
  fs::path p(sel_file);
  std::string topic = p.parent_path().filename().string();
  std::error_code ec;
  if (!topic.empty()) {
    fs::path cand = fs::path("build") / "sel_data" / topic;
    if (fs::exists(cand, ec) && fs::is_directory(cand, ec)) return cand.string();
  }
  fs::path root_cand = fs::path("build") / "sel_data";
  if (fs::exists(root_cand, ec) && fs::is_directory(root_cand, ec)) return root_cand.string();
  return "";
}

std::string discover_companion_npz(const std::string& sel_file, const std::string& fallback_dir) {
  fs::path p(sel_file);
  fs::path dir = p.parent_path();
  std::string stem = p.stem().string();
  std::error_code ec;

  auto try_dir = [&](const fs::path& d) -> std::string {
    if (d.empty()) return "";
    const std::string candidates[] = {
        stem + ".safetensors",
        "tensors.safetensors",
        "data.safetensors",
        stem + ".npz",
        "tensors.npz",
        "data.npz",
    };
    for (const auto& name : candidates) {
      fs::path cand = d / name;
      if (fs::exists(cand, ec) && fs::is_regular_file(cand, ec)) {
        return cand.string();
      }
    }
    return "";
  };

  if (std::string found = try_dir(dir.empty() ? fs::path(".") : dir); !found.empty()) {
    return found;
  }
  if (!fallback_dir.empty()) {
    if (std::string found = try_dir(fs::path(fallback_dir)); !found.empty()) {
      return found;
    }
  }
  return "";
}

void print_usage(std::ostream& os) {
  os << "sel2metal — native Selection Calculus (.sel) to Metal (.metal) & CUDA (.cu) compiler\n"
     << "Zero Python, zero JAX, zero external runtime dependencies.\n\n"
     << "Usage:\n"
     << (sel2metal::built_to_force_gpu()
             ? "  (built with FORCE_GPU_COMPUTATION: every graph runs on the GPU; --backend cpu is an error)\n"
             : "")
     << "  sel2metal run   <file.sel> [target ...] [--data in.npz] [--data-dir dir] [--via <spec>] [--seed N] [--backend auto|metal-df64|metal-f32|cuda-f64|cuda-df64|cuda-f32|cuda-tc|webgpu-f32|cpu] [--diloco-dir dir --worker i/K] [--out out.npz]\n"
     << "  sel2metal emit  <file.sel> [target] [-o out.metal|out.cu|out.wgsl] [--target metal|cuda|wgsl] [--plan plan.json] [--precision df64|f64|f32|tc] [--via <spec>] [--seed N] [--data in.npz] [--data-dir dir]\n"
     << "  sel2metal ir    <file.sel> [target] [--via <spec>] [--seed N] [--data in.npz] [--data-dir dir]\n"
     << "  sel2metal parse <file.sel> [--unicode]\n"
     << "  sel2metal info\n";
}

sel2metal::EvalBackend parse_backend(const std::string& s) {
  if (s == "auto") return sel2metal::EvalBackend::Auto;
  if (s == "metal-df64" || s == "df64" || s == "metal") return sel2metal::EvalBackend::MetalDF64;
  if (s == "metal-f32" || s == "f32") return sel2metal::EvalBackend::MetalF32;
  if (s == "cuda-f64" || s == "cuda") return sel2metal::EvalBackend::CudaF64;
  if (s == "cuda-df64") return sel2metal::EvalBackend::CudaDF64;
  if (s == "cuda-f32") return sel2metal::EvalBackend::CudaF32;
  if (s == "cuda-tc" || s == "cuda-tensorcore") return sel2metal::EvalBackend::CudaTC;
  if (s == "webgpu-f32" || s == "webgpu") return sel2metal::EvalBackend::WebGpuF32;
  if (s == "cpu" || s == "accelerate") return sel2metal::EvalBackend::CpuRef;
  throw std::runtime_error(
      "unknown --backend '" + s +
      "' (expected auto, metal-df64, metal-f32, cuda-f64, cuda-df64, cuda-f32, cuda-tc, webgpu-f32, or cpu)");
}

sel2metal::Precision parse_precision(const std::string& s) {
  if (s == "df64") return sel2metal::Precision::DF64;
  if (s == "f64") return sel2metal::Precision::F64;
  if (s == "f32") return sel2metal::Precision::F32;
  throw std::runtime_error("unknown --precision '" + s + "' (expected df64, f64, or f32)");
}

}  // namespace

int main(int argc, char** argv) {
  using namespace sel2metal;

  if (argc < 2) {
    print_usage(std::cerr);
    return 1;
  }

  std::string cmd = argv[1];
  if (cmd == "-h" || cmd == "--help" || cmd == "help") {
    print_usage(std::cout);
    return 0;
  }
  if (cmd == "info" || cmd == "--version" || cmd == "version") {
#ifdef SEL2METAL_PORTABLE
    if (cuda_device_name().rfind("none:", 0) == 0) {
      std::cout << "sel2metal 0.2.0 (C++20, portable build: CPU reference only, no Metal/CUDA)\n";
    } else {
      std::cout << "sel2metal 0.2.0 (C++20, portable CUDA Driver/NVRTC + OpenBLAS build)\n";
    }
#else
    std::cout << "sel2metal 0.2.0 (C++20 / Objective-C++ / Metal.framework + Accelerate.framework)\n";
#endif
    std::cout << "Codegen targets: metal (df64, f32), cuda (f64, f32, df64, tc), wgsl (f32)\n";
    std::cout << "Metal GPU available: " << (metal_gpu_available() ? "yes" : "no") << " ("
              << metal_device_name() << ")\n";
    std::cout << "CUDA GPU available:  " << (cuda_gpu_available() ? "yes" : "no") << " ("
              << cuda_device_name() << ")\n";
    std::string sel_repo = discover_sel_repo();
    std::cout << "Discovered sel repo: " << (sel_repo.empty() ? "(not found)" : sel_repo) << "\n";
    return 0;
  }

  try {
    std::string sel_file;
    std::string target_name;
    std::string data_path;
    std::string data_dir;
    std::string out_path;
    std::string backend_str = "auto";
    std::string emit_target = "metal";
    std::string plan_path;
    std::string prec_str;
    std::vector<std::string> via_overrides;
    std::string diloco_dir;
    int diloco_worker_id = -1;
    int diloco_num_workers = 0;
    double diloco_timeout_sec = 600.0;
    int seed_val = 0;
    bool unicode = false;
    bool require_gpu = false;
    if (const char* env_req = std::getenv("SEL2METAL_REQUIRE_GPU")) {
      if (std::string(env_req) == "1") require_gpu = true;
    }

    std::vector<std::string> pos;
    for (int i = 2; i < argc; ++i) {
      std::string a = argv[i];
      if ((a == "--data" || a == "-d") && i + 1 < argc) {
        data_path = argv[++i];
      } else if (a == "--data-dir" && i + 1 < argc) {
        data_dir = argv[++i];
      } else if ((a == "-o" || a == "--out") && i + 1 < argc) {
        out_path = argv[++i];
      } else if (a == "--backend" && i + 1 < argc) {
        backend_str = argv[++i];
      } else if ((a == "--target" || a == "-t") && i + 1 < argc) {
        emit_target = argv[++i];
      } else if (a == "--plan" && i + 1 < argc) {
        plan_path = argv[++i];
      } else if (a == "--precision" && i + 1 < argc) {
        prec_str = argv[++i];
      } else if (a == "--via" && i + 1 < argc) {
        via_overrides.push_back(argv[++i]);
      } else if (a == "--seed" && i + 1 < argc) {
        seed_val = std::stoi(argv[++i]);
      } else if (a == "--diloco-dir" && i + 1 < argc) {
        diloco_dir = argv[++i];
      } else if (a == "--worker" && i + 1 < argc) {
        std::string wspec = argv[++i];
        auto slash = wspec.find('/');
        if (slash == std::string::npos) {
          throw std::runtime_error("expected --worker <id>/<K> (0-based id, e.g. --worker 0/2)");
        }
        diloco_worker_id = std::stoi(wspec.substr(0, slash));
        diloco_num_workers = std::stoi(wspec.substr(slash + 1));
        if (diloco_num_workers < 1 || diloco_worker_id < 0 ||
            diloco_worker_id >= diloco_num_workers) {
          throw std::runtime_error("invalid --worker '" + wspec +
                                   "': require 0 <= id < K and K >= 1");
        }
      } else if (a == "--diloco-timeout" && i + 1 < argc) {
        diloco_timeout_sec = std::stod(argv[++i]);
      } else if (a == "--unicode" || a == "-u") {
        unicode = true;
      } else if (a == "--require-gpu") {
        require_gpu = true;
      } else if (!a.empty() && a[0] == '-') {
        throw std::runtime_error("unknown flag '" + a + "'");
      } else {
        pos.push_back(a);
      }
    }

    if (pos.empty()) {
      throw std::runtime_error("missing <file.sel> path for '" + cmd + "'");
    }
    sel_file = pos[0];
    std::vector<std::string> multi_targets;
    if (pos.size() == 2) {
      target_name = pos[1];
    } else if (pos.size() > 2) {
      if (cmd == "run") {
        multi_targets.assign(pos.begin() + 1, pos.end());
      } else {
        throw std::runtime_error("unexpected extra positional argument '" + pos[2] + "'");
      }
    }

    std::string src = read_text_file(sel_file);
    for (const auto& vspec : via_overrides) {
      std::string line = vspec;
      if (line.find(" via ") == std::string::npos) {
        std::string def_tgt =
            !target_name.empty() ? target_name : (!multi_targets.empty() ? multi_targets[0] : "");
        if (def_tgt.empty()) {
          throw std::runtime_error(
              "--via without '<target> via ...' requires an explicit target argument");
        }
        line = def_tgt + " via " + line;
      }
      src += "\n" + line + "\n";
    }

    if (cmd == "parse") {
      auto stmts = parse_program(src);
      std::cout << (unicode ? to_unicode(stmts) : to_ascii(stmts)) << "\n";
      return 0;
    }

    std::string fallback_dir = infer_fallback_data_dir(sel_file, data_dir);
    if (data_path.empty()) {
      data_path = discover_companion_npz(sel_file, fallback_dir);
    }

    DataMap data;
    if (!data_path.empty()) {
      data = load_data_file(data_path);
    }

    LowerOptions lopts;
    lopts.target_name = target_name;
    lopts.target_names = multi_targets;
    lopts.seed = seed_val;
    lopts.base_dir = fs::path(sel_file).parent_path().string();
    lopts.fallback_dir = fallback_dir;
    lopts.release_input_data = true;  // `data` is not used after the run

    if (cmd == "run") {
      RunOptions ropts;
      ropts.backend = parse_backend(backend_str);
      ropts.require_gpu = require_gpu;
      ropts.diloco_dir = diloco_dir;
      ropts.diloco_worker_id = diloco_worker_id;
      ropts.diloco_num_workers = diloco_num_workers;
      ropts.diloco_timeout_sec = diloco_timeout_sec;
      auto results = execute_sel_program(src, data, lopts, ropts);
      data.clear();
      if (results.empty()) {
        throw std::runtime_error("no runnable targets found in '" + sel_file + "'");
      }
      for (const auto& r : results) {
        std::cout << format_target_result(r);
      }
      if (!out_path.empty()) {
        DataMap out_npz;
        size_t total_param_elems = 0;
        bool all_f32_backend = !results.empty();
        for (const auto& r : results) {
          if (r.active_backend.find("f32") == std::string::npos &&
              r.active_backend.find("cuda-tc") == std::string::npos) {
            all_f32_backend = false;
          }
          for (const auto& p : r.params) total_param_elems += p.values.size();
        }
        for (auto& r : results) {
          if (!r.value.empty()) {
            out_npz[r.name] = TensorData{std::move(r.value_shape), std::move(r.value)};
          }
          if (r.opt_step > 0) {
            out_npz[r.name + ".opt_step"] = TensorData{{}, {static_cast<double>(r.opt_step)}};
          }
          for (auto& p : r.params) {
            if (!p.opt_m.empty() && !p.opt_v.empty()) {
              out_npz[r.name + ".opt_m." + p.name] = TensorData{p.shape, std::move(p.opt_m)};
              out_npz[r.name + ".opt_v." + p.name] = TensorData{p.shape, std::move(p.opt_v)};
            }
            out_npz[r.name + "." + p.name] = TensorData{std::move(p.shape), std::move(p.values)};
          }
          r.params.clear();
          r.params.shrink_to_fit();
        }
        results.clear();
        results.shrink_to_fit();
        write_npz_uncompressed_destructive(out_path, out_npz,
                                           all_f32_backend && total_param_elems >= 16'777'216);
      }
      return 0;
    }

    lopts.data_may_change = cmd == "emit";  // whoever runs the kernels supplies it
    CompiledProgram prog = compile_sel_source(src, data, lopts);
    if (prog.targets.empty()) {
      throw std::runtime_error("no runnable targets found in '" + sel_file + "'");
    }

    if (cmd == "ir") {
      for (const auto& t : prog.targets) {
        std::cout << format_ir(t.forward_graph, "target " + t.name + " (forward)");
        if (t.kind != TaskKind::Evaluate) {
          std::cout << "\n"
                    << format_ir(t.val_grad_graph, "target " + t.name + " (value + VJP grad)");
        }
      }
      return 0;
    }

    if (cmd == "emit") {
      if (emit_target != "metal" && emit_target != "cuda" && emit_target != "wgsl") {
        throw std::runtime_error("unknown --target '" + emit_target +
                                 "' (expected metal, cuda or wgsl)");
      }
      if (!plan_path.empty() && emit_target != "wgsl") {
        throw std::runtime_error("--plan is written with --target wgsl only");
      }
      CodegenOptions cg;
      std::string eff_prec = !prec_str.empty() ? prec_str
                             : emit_target == "cuda" ? "f64"
                             : emit_target == "wgsl" ? "f32" : "df64";
      if (eff_prec == "tc") {
        if (emit_target != "cuda") {
          throw std::runtime_error("--precision tc is written with --target cuda only");
        }
        cg.precision = Precision::F32;
        cg.use_cuda_tensor_cores = true;
      } else {
        cg.precision = parse_precision(eff_prec);
      }
      std::vector<const IRGraph*> graphs;
      std::vector<std::string> names;
      for (const auto& t : prog.targets) {
        if (!t.subscript_graph.nodes.empty()) {
          throw RefuseError("'" + t.name + "': whether " + any_subscript(t.subscript_graph) +
                            " stays inside its axis depends on its unknowns or its data, and an "
                            "emitted program has no check of it; sel2metal run has. A subscript kept in "
                            "range by max and min, v[floor(max(0, min(i, n - 1)))], needs none unless i can be nan");
        }
        graphs.push_back(t.kind == TaskKind::Evaluate ? &t.forward_graph : &t.val_grad_graph);
        names.push_back(t.name);
      }
      const std::string all_src = emit_target == "wgsl"
                                      ? emit_wgsl_targets_source(graphs, names, cg)
                                      : emit_targets_source(graphs, names, emit_target == "cuda", cg);
      if (!plan_path.empty()) write_text_file(plan_path, emit_wgsl_plan_json(graphs, names, cg));
      if (!out_path.empty()) {
        write_text_file(out_path, all_src);
      } else {
        std::cout << all_src;
      }
      return 0;
    }

    throw std::runtime_error("unknown subcommand '" + cmd + "'");
  } catch (const RefuseError& e) {
    std::cerr << "refused: " << e.what() << "\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
