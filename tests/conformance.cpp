// sel's conformance and adversarial suites, run by sel2metal.
//
// $SEL_REPO/<suite>/suite.json is written by sel: small programs, each
// with what must be true of it (a value within a tolerance, a verdict, a
// refusal, a syntax error). This runs every case on the CPU reference in
// float64 and holds sel2metal to the same files sel and sel2rtl are held to.
//
// A case either passes every expectation, or is listed in
// tests/<suite>_gaps.txt with what sel2metal does instead:
//
//   <case id> | refuses | <why>     sel2metal raises RefuseError; sel answers
//   <case id> | differs | <why>     a known bug: a wrong value, a wrong verdict,
//                                   or an error that is not a refusal
//   <case id> | solves  | <why>     sel expects not converged (known weakness);
//                                   sel2metal solves it cleanly
//
// Anything else fails the run: a case that fails and is not listed, a listed
// case that now passes (take it off the list), a "refuses" or "solves" case
// that fails some other way. Lengthening the list is a change to review on its own.
//
//   build/conformance                         every conformance case, one line each
//   build/conformance root/                   only conformance cases matching "root/"
//   build/conformance --suite adversarial     every adversarial case, one line each
#include "ast.hpp"
#include "data_loader.hpp"
#include "lower.hpp"
#include "parser.hpp"
#include "solvers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace sel2metal;
namespace fs = std::filesystem;

namespace {

// ---------------------------------------------------------------- JSON, read only
struct Json {
  enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<Json> arr;
  std::vector<std::pair<std::string, Json>> obj;

  const Json* find(const std::string& key) const {
    for (const auto& kv : obj) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
  const Json& at(const std::string& key) const {
    const Json* j = find(key);
    if (!j) throw std::runtime_error("suite.json: no \"" + key + "\"");
    return *j;
  }
};

class JsonReader {
 public:
  explicit JsonReader(const std::string& s) : s_(s) {}
  Json read() {
    Json j = value();
    ws();
    if (i_ != s_.size()) fail("text after the document");
    return j;
  }

 private:
  const std::string& s_;
  size_t i_ = 0;

  [[noreturn]] void fail(const std::string& why) const {
    throw std::runtime_error("suite.json, byte " + std::to_string(i_) + ": " + why);
  }
  void ws() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\t' || s_[i_] == '\r')) ++i_;
  }
  bool eat(const char* word) {
    size_t n = std::char_traits<char>::length(word);
    if (s_.compare(i_, n, word) == 0) {
      i_ += n;
      return true;
    }
    return false;
  }
  static void utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) {
      out += static_cast<char>(cp);
    } else if (cp < 0x800) {
      out += static_cast<char>(0xC0 | (cp >> 6));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += static_cast<char>(0xE0 | (cp >> 12));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (cp >> 18));
      out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    }
  }
  unsigned hex4() {
    if (i_ + 4 > s_.size()) fail("a short \\u escape");
    unsigned v = static_cast<unsigned>(std::stoul(s_.substr(i_, 4), nullptr, 16));
    i_ += 4;
    return v;
  }
  std::string string() {
    if (s_[i_] != '"') fail("expected a string");
    ++i_;
    std::string out;
    while (i_ < s_.size() && s_[i_] != '"') {
      char c = s_[i_++];
      if (c != '\\') {
        out += c;
        continue;
      }
      if (i_ >= s_.size()) fail("a string that ends in a backslash");
      char e = s_[i_++];
      switch (e) {
        case 'n': out += '\n'; break;
        case 't': out += '\t'; break;
        case 'r': out += '\r'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'u': {
          unsigned cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && s_.compare(i_, 2, "\\u") == 0) {
            i_ += 2;
            unsigned lo = hex4();
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          utf8(out, cp);
          break;
        }
        default: out += e;  // \" \\ \/
      }
    }
    if (i_ >= s_.size()) fail("a string that never closes");
    ++i_;
    return out;
  }
  Json value() {
    ws();
    if (i_ >= s_.size()) fail("the document ends early");
    Json j;
    char c = s_[i_];
    if (c == '{') {
      j.kind = Json::Obj;
      ++i_;
      ws();
      if (s_[i_] == '}') {
        ++i_;
        return j;
      }
      while (true) {
        ws();
        std::string key = string();
        ws();
        if (s_[i_] != ':') fail("expected ':'");
        ++i_;
        j.obj.emplace_back(std::move(key), value());
        ws();
        if (s_[i_] == ',') {
          ++i_;
          continue;
        }
        if (s_[i_] == '}') {
          ++i_;
          return j;
        }
        fail("expected ',' or '}'");
      }
    }
    if (c == '[') {
      j.kind = Json::Arr;
      ++i_;
      ws();
      if (s_[i_] == ']') {
        ++i_;
        return j;
      }
      while (true) {
        j.arr.push_back(value());
        ws();
        if (s_[i_] == ',') {
          ++i_;
          continue;
        }
        if (s_[i_] == ']') {
          ++i_;
          return j;
        }
        fail("expected ',' or ']'");
      }
    }
    if (c == '"') {
      j.kind = Json::Str;
      j.str = string();
      return j;
    }
    if (eat("true")) {
      j.kind = Json::Bool;
      j.b = true;
      return j;
    }
    if (eat("false")) {
      j.kind = Json::Bool;
      return j;
    }
    if (eat("null")) return j;
    size_t used = 0;
    try {
      j.num = std::stod(s_.substr(i_, 64), &used);
    } catch (const std::exception&) {
      fail("not a value");
    }
    j.kind = Json::Num;
    i_ += used;
    return j;
  }
};

std::string read_text(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) throw std::runtime_error("cannot open " + p.string());
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

// ---------------------------------------------------------------- the gap list
struct Gap {
  std::string how;  // "refuses", "differs", or "solves"
  std::string why;
};

std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t\r");
  return s.substr(a, b - a + 1);
}

std::map<std::string, Gap> read_gaps(const fs::path& p) {
  std::map<std::string, Gap> gaps;
  std::ifstream ifs(p);
  if (!ifs) throw std::runtime_error("cannot open " + p.string());
  std::string line;
  int n = 0;
  while (std::getline(ifs, line)) {
    ++n;
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    size_t a = line.find('|');
    size_t b = (a == std::string::npos) ? a : line.find('|', a + 1);
    if (b == std::string::npos) {
      throw std::runtime_error(p.string() + ":" + std::to_string(n) + ": expected 'id | how | why'");
    }
    Gap g{trim(line.substr(a + 1, b - a - 1)), trim(line.substr(b + 1))};
    if ((g.how != "refuses" && g.how != "differs" && g.how != "solves") || g.why.empty()) {
      throw std::runtime_error(p.string() + ":" + std::to_string(n) +
                               ": how is 'refuses', 'differs', or 'solves', and a reason is required");
    }
    if (!gaps.emplace(trim(line.substr(0, a)), g).second) {
      throw std::runtime_error(p.string() + ":" + std::to_string(n) + ": listed twice");
    }
  }
  return gaps;
}

// ---------------------------------------------------------------- running a case
struct Outcome {
  bool pass = true;
  bool refused = false;                // the first failure was a RefuseError
  bool solved_known_weakness = false;  // only mismatch: sel expected not converged, sel2metal solved it
  std::string detail;                  // the first failure, in words
};

void fail(Outcome& o, const std::string& detail, bool refused = false, bool solved_weakness = false) {
  if (!solved_weakness) o.solved_known_weakness = false;
  if (!o.pass) return;
  o.pass = false;
  o.refused = refused;
  o.solved_known_weakness = solved_weakness;
  o.detail = detail;
}

// The backend the cases run on: the CPU reference unless --backend names a
// float32 one. On float32 a number is held to kF32Rel of its size, where the
// suite's own tolerance is tighter than float32 can carry.
EvalBackend g_backend = EvalBackend::CpuRef;
constexpr double kF32Rel = 1e-5;

bool on_f32() {
  return g_backend == EvalBackend::MetalF32 || g_backend == EvalBackend::WebGpuF32 ||
         g_backend == EvalBackend::CudaF32 || g_backend == EvalBackend::CudaTC;
}

RunOptions cpu() {
  RunOptions r;
  r.backend = g_backend;
  return r;
}

std::string one_line(std::string s) {
  for (char& c : s) {
    if (c == '\n') c = ' ';
  }
  return s.size() > 150 ? s.substr(0, 150) + "..." : s;
}

Outcome run_case(const Json& c) {
  Outcome o;
  const std::string& src = c.at("source").str;
  const auto& checks = c.at("checks").arr;

  bool wants_syntax_error = false;
  for (const auto& k : checks) {
    if (k.at("kind").str == "syntax_error") wants_syntax_error = true;
  }
  try {
    parse_program(src);
    if (wants_syntax_error) fail(o, "expected a syntax error, and it parses");
  } catch (const SelSyntaxError& e) {
    if (!wants_syntax_error) fail(o, std::string("does not parse: ") + one_line(e.what()));
  }
  if (wants_syntax_error || !o.pass) return o;

  // Refusals first, each on its own: the name must be refused, by RefuseError.
  for (const auto& k : checks) {
    if (k.at("kind").str != "refused") continue;
    const std::string& name = k.at("name").str;
    LowerOptions lo;
    lo.target_name = name;
    try {
      execute_sel_program(src, {}, lo, cpu());
      fail(o, name + " was expected to be refused, and it ran");
    } catch (const RefuseError&) {
    } catch (const SelSyntaxError& e) {
      fail(o, name + ": a syntax error where a refusal was expected: " + one_line(e.what()));
    } catch (const std::exception& e) {
      fail(o, name + ": an error that is not a refusal: " + one_line(e.what()));
    }
  }

  // Everything else in one session, in the order the suite names them.
  std::vector<std::string> names;
  for (const auto& k : checks) {
    const std::string& kind = k.at("kind").str;
    if (kind == "refused" || kind == "syntax_error") continue;
    const std::string& name = k.at("name").str;
    if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
  }
  if (names.empty()) return o;

  std::map<std::string, TargetResult> got;
  LowerOptions lo;
  lo.target_names = names;
  try {
    for (auto& r : execute_sel_program(src, {}, lo, cpu())) got[r.name] = std::move(r);
  } catch (const RefuseError& e) {
    fail(o, std::string("refused: ") + one_line(e.what()), true);
    return o;
  } catch (const std::exception& e) {
    fail(o, std::string("error: ") + one_line(e.what()));
    return o;
  }

  for (const auto& k : checks) {
    const std::string& kind = k.at("kind").str;
    if (kind == "refused" || kind == "syntax_error") continue;
    const std::string& name = k.at("name").str;
    auto it = got.find(name);
    if (it == got.end()) {
      fail(o, name + ": no result with that name");
      continue;
    }
    const TargetResult& r = it->second;
    if (kind == "converged") {
      // sel's verdict is one boolean. Here it is the status word: these are the
      // ones that claim an answer. `not converged`, `infeasible`, `refuted`,
      // `not finite`, and `not a root` claim none.
      static const std::set<std::string> yes = {"stationary", "eigen", "root"};
      bool conv = yes.count(r.status) > 0;
      if (conv != k.at("value").b) {
        fail(o,
             name + ": status is \"" + r.status + "\", sel says converged is " +
                 (k.at("value").b ? "true" : "false"),
             false, conv && !k.at("value").b);
      }
      continue;
    }
    std::vector<double> want;
    for (const auto& v : k.at("value").arr) want.push_back(v.num);
    double atol = k.at("atol").num;
    std::vector<double> have;
    if (kind == "objective") {
      have = {r.objective};
    } else {
      have = r.value;
      std::vector<int64_t> shape;
      for (const auto& d : k.at("shape").arr) shape.push_back(static_cast<int64_t>(d.num));
      std::vector<int64_t> mine(r.value_shape.begin(), r.value_shape.end());
      if (mine != shape && !(mine.empty() && shape.empty())) {
        std::string a, b;
        for (auto d : mine) a += std::to_string(d) + " ";
        for (auto d : shape) b += std::to_string(d) + " ";
        fail(o, name + ": shape [ " + a + "], sel has [ " + b + "]");
        continue;
      }
    }
    if (have.size() != want.size()) {
      fail(o, name + ": " + std::to_string(have.size()) + " numbers, sel has " +
                  std::to_string(want.size()));
      continue;
    }
    double worst = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
      double d = std::abs(have[i] - want[i]);
      const double allow =
          on_f32() ? std::max(atol, kF32Rel * std::max(1.0, std::abs(want[i]))) : atol;
      if (!(d <= allow)) worst = std::isnan(d) ? INFINITY : std::max(worst, d);
    }
    if (worst > 0.0) {
      std::ostringstream ss;
      ss.precision(6);
      ss << name << (kind == "objective" ? " objective" : "") << ": off by " << worst
         << ", allowed " << atol;
      if (on_f32()) ss << " (float32: " << kF32Rel << " of the value)";
      fail(o, ss.str());
    }
  }
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  std::string suite_name = "conformance";
  std::string gaps_path;
  std::string only;
  std::string backend_name = "cpu";
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--suite" && i + 1 < argc) {
      suite_name = argv[++i];
    } else if (arg == "--gaps" && i + 1 < argc) {
      gaps_path = argv[++i];
    } else if (arg == "--backend" && i + 1 < argc) {
      backend_name = argv[++i];
      if (backend_name == "cpu") {
        g_backend = EvalBackend::CpuRef;
      } else if (backend_name == "metal-f32") {
        g_backend = EvalBackend::MetalF32;
      } else if (backend_name == "webgpu-f32") {
        g_backend = EvalBackend::WebGpuF32;
      } else if (backend_name == "cuda-f32") {
        g_backend = EvalBackend::CudaF32;
      } else if (backend_name == "cuda-tc") {
        g_backend = EvalBackend::CudaTC;
      } else if (backend_name == "cuda-f64" || backend_name == "cuda") {
        g_backend = EvalBackend::CudaF64;
      } else if (backend_name == "cuda-df64") {
        g_backend = EvalBackend::CudaDF64;
      } else {
        std::cerr << "conformance: --backend is cpu, metal-f32, webgpu-f32, cuda-f64, "
                     "cuda-df64, cuda-f32 or cuda-tc\n";
        return 2;
      }
    } else {
      only = arg;
    }
  }
  if (gaps_path.empty()) {
    gaps_path = "tests/" + suite_name + "_gaps" + (on_f32() ? "_" + backend_name : "") + ".txt";
  }
  std::string repo = discover_sel_repo();
  fs::path suite_path = fs::path(repo) / suite_name / "suite.json";
  if (repo.empty() || !fs::exists(suite_path)) {
    std::cerr << suite_name << ": no " << suite_name << "/suite.json in the sel checkout ("
              << (repo.empty() ? "none found" : repo) << "); set SEL_REPO\n";
    return 1;
  }
  std::string text = read_text(suite_path);
  Json suite = JsonReader(text).read();
  auto gaps = read_gaps(gaps_path);

  int passed = 0, known = 0, bad = 0, ran = 0;
  std::set<std::string> seen;
  for (const auto& c : suite.at("cases").arr) {
    const std::string& id = c.at("id").str;
    seen.insert(id);
    if (!only.empty() && id.find(only) == std::string::npos) continue;
    ++ran;
    Outcome o;
    try {
      o = run_case(c);
    } catch (const std::exception& e) {
      fail(o, std::string("error: ") + one_line(e.what()));
    }
    auto g = gaps.find(id);
    if (o.pass && g == gaps.end()) {
      ++passed;
      std::cout << "  pass     " << id << "\n";
    } else if (o.pass) {
      ++bad;
      std::cout << "  FIXED    " << id << ": passes now; take it off " << gaps_path << "\n";
    } else if (g == gaps.end()) {
      ++bad;
      std::cout << "  FAIL     " << id << ": " << o.detail << "\n";
    } else if (g->second.how == "refuses" && !o.refused) {
      ++bad;
      std::cout << "  FAIL     " << id << ": listed as refused, but: " << o.detail << "\n";
    } else if (g->second.how == "solves" && !o.solved_known_weakness) {
      ++bad;
      std::cout << "  FAIL     " << id << ": listed as solves, but: " << o.detail << "\n";
    } else {
      ++known;
      const char* tag = g->second.how == "refuses" ? "refuses  "
                        : g->second.how == "solves" ? "solves   "
                                                    : "differs  ";
      std::cout << "  " << tag << id << ": " << o.detail << "\n";
    }
  }
  if (only.empty()) {
    for (const auto& g : gaps) {
      if (!seen.count(g.first)) {
        ++bad;
        std::cout << "  FAIL     " << g.first << ": on " << gaps_path
                  << " and not in the suite\n";
      }
    }
  }
  std::cout << suite_name << (on_f32() ? " on " + backend_name : "") << " (language " << static_cast<int>(suite.at("language").num) << ", "
            << suite_path.string() << "): " << ran << " cases, " << passed << " pass, " << known
            << " known gaps, " << bad << " wrong\n";
  return bad == 0 ? 0 : 1;
}
