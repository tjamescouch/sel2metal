#include "ast.hpp"
#include "ir.hpp"
#include "lower.hpp"
#include "metal_runtime.hpp"
#include "msl_codegen.hpp"
#include "npz.hpp"
#include "parser.hpp"
#include "printer.hpp"
#include "solvers.hpp"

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

std::string discover_companion_npz(const std::string& sel_file) {
  fs::path p(sel_file);
  fs::path dir = p.parent_path();
  std::string stem = p.stem().string();
  std::error_code ec;
  fs::path stem_npz = dir.empty() ? fs::path(stem + ".npz") : (dir / (stem + ".npz"));
  if (fs::exists(stem_npz, ec) && fs::is_regular_file(stem_npz, ec)) {
    return stem_npz.string();
  }
  fs::path data_npz = dir.empty() ? fs::path("data.npz") : (dir / "data.npz");
  if (fs::exists(data_npz, ec) && fs::is_regular_file(data_npz, ec)) {
    return data_npz.string();
  }
  return "";
}

void print_usage(std::ostream& os) {
  os << "sel2metal — native Selection Calculus (.sel) to Metal Shading Language (.metal) compiler\n"
     << "Zero Python, zero JAX, zero external runtime dependencies.\n\n"
     << "Usage:\n"
     << "  sel2metal run   <file.sel> [target] [--data in.npz] [--backend auto|metal-df64|metal-f32|cpu] [--out out.npz]\n"
     << "  sel2metal emit  <file.sel> [target] [-o out.metal] [--precision df64|f32] [--data in.npz]\n"
     << "  sel2metal ir    <file.sel> [target] [--data in.npz]\n"
     << "  sel2metal parse <file.sel> [--unicode]\n"
     << "  sel2metal info\n";
}

sel2metal::EvalBackend parse_backend(const std::string& s) {
  if (s == "auto") return sel2metal::EvalBackend::Auto;
  if (s == "metal-df64" || s == "df64" || s == "metal") return sel2metal::EvalBackend::MetalDF64;
  if (s == "metal-f32" || s == "f32") return sel2metal::EvalBackend::MetalF32;
  if (s == "cpu" || s == "accelerate") return sel2metal::EvalBackend::CpuRef;
  throw std::runtime_error("unknown --backend '" + s +
                           "' (expected auto, metal-df64, metal-f32, or cpu)");
}

sel2metal::Precision parse_precision(const std::string& s) {
  if (s == "df64") return sel2metal::Precision::DF64;
  if (s == "f32") return sel2metal::Precision::F32;
  throw std::runtime_error("unknown --precision '" + s + "' (expected df64 or f32)");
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
    std::cout << "sel2metal 0.2.0 (C++20 / Objective-C++ / Metal.framework + Accelerate.framework)\n";
    std::cout << "Metal GPU available: " << (metal_gpu_available() ? "yes" : "no") << " ("
              << metal_device_name() << ")\n";
    return 0;
  }

  try {
    std::string sel_file;
    std::string target_name;
    std::string data_path;
    std::string out_path;
    std::string backend_str = "auto";
    std::string prec_str = "df64";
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
      } else if ((a == "-o" || a == "--out") && i + 1 < argc) {
        out_path = argv[++i];
      } else if (a == "--backend" && i + 1 < argc) {
        backend_str = argv[++i];
      } else if (a == "--precision" && i + 1 < argc) {
        prec_str = argv[++i];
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
    if (pos.size() >= 2) target_name = pos[1];
    if (pos.size() > 2) {
      throw std::runtime_error("unexpected extra positional argument '" + pos[2] + "'");
    }

    std::string src = read_text_file(sel_file);

    if (cmd == "parse") {
      auto stmts = parse_program(src);
      std::cout << (unicode ? to_unicode(stmts) : to_ascii(stmts)) << "\n";
      return 0;
    }

    if (data_path.empty()) {
      data_path = discover_companion_npz(sel_file);
    }

    DataMap data;
    if (!data_path.empty()) {
      data = load_data_file(data_path);
    }

    LowerOptions lopts;
    lopts.target_name = target_name;
    lopts.base_dir = fs::path(sel_file).parent_path().string();

    if (cmd == "run") {
      RunOptions ropts;
      ropts.backend = parse_backend(backend_str);
      ropts.require_gpu = require_gpu;
      auto results = execute_sel_program(src, data, lopts, ropts);
      if (results.empty()) {
        throw std::runtime_error("no runnable targets found in '" + sel_file + "'");
      }
      DataMap out_npz;
      for (const auto& r : results) {
        std::cout << format_target_result(r);
        if (!r.value.empty()) {
          out_npz[r.name] = TensorData{r.value_shape, r.value};
        }
        for (const auto& p : r.params) {
          out_npz[r.name + "." + p.name] = TensorData{p.shape, p.values};
        }
      }
      if (!out_path.empty()) {
        write_npz_uncompressed(out_path, out_npz);
      }
      return 0;
    }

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
      CodegenOptions cg;
      cg.precision = parse_precision(prec_str);
      std::ostringstream all_msl;
      for (size_t i = 0; i < prog.targets.size(); ++i) {
        const auto& t = prog.targets[i];
        const IRGraph& g = (t.kind == TaskKind::Evaluate) ? t.forward_graph : t.val_grad_graph;
        CompiledMSL msl = compile_msl(g, cg);
        validate_msl_static(msl);
        if (i > 0) all_msl << "\n// ==== Target: " << t.name << " ====\n";
        all_msl << msl.msl_source;
      }
      if (!out_path.empty()) {
        write_text_file(out_path, all_msl.str());
      } else {
        std::cout << all_msl.str();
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
