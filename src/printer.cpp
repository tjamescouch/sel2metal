#include "printer.hpp"
#include "lexer.hpp"
#include "parser.hpp"

#include <unordered_map>

namespace sel2metal {
namespace {

constexpr int kFollowSt = -1;
constexpr int kFollowComma = -2;

class PrinterImpl {
 public:
  explicit PrinterImpl(bool unicode) : u_(unicode) {}

  std::string ex(const ExprPtr& e, int min_level = 0, int follow = 0, int norm = 0) const {
    if (std::holds_alternative<ELambda>(e->v) || std::holds_alternative<EBinder>(e->v)) {
      if (needs_wrap(e, follow)) return "(" + render(e, 0, 0) + ")";
      return render(e, follow, norm);
    }
    if (level(e) < min_level) return "(" + render(e, 0, 0) + ")";
    return render(e, follow, norm);
  }

  std::string program(const std::vector<StmtPtr>& stmts) const {
    std::string out;
    for (size_t i = 0; i < stmts.size(); ++i) {
      if (i > 0) out.push_back('\n');
      out += stmt(stmts[i]);
    }
    return out;
  }

 private:
  bool u_;

  std::string name(const std::string& s) const {
    if (u_) {
      std::string g = greek_to_utf8(s);
      if (!g.empty()) return g;
      if (s == "inf") return "∞";
    }
    return s;
  }

  std::string op(const std::string& o) const {
    if (!u_) return o;
    static const std::unordered_map<std::string, std::string> kUo = {
        {"<=", "≤"}, {">=", "≥"}, {"!=", "≠"}, {".", "·"}, {"->", "→"}, {"~", "∼"}};
    auto it = kUo.find(o);
    return it != kUo.end() ? it->second : o;
  }

  static int level(const ExprPtr& e) {
    if (auto* bo = std::get_if<EBinOp>(&e->v)) return binary_bp(bo->op);
    if (std::holds_alternative<ENeg>(e->v)) return 60;
    if (std::holds_alternative<ENot>(e->v)) return 34;
    if (std::holds_alternative<EApp>(e->v)) return 70;
    if (std::holds_alternative<ECall>(e->v) || std::holds_alternative<EIndex>(e->v) ||
        std::holds_alternative<EDeriv>(e->v))
      return 90;
    if (std::holds_alternative<ELambda>(e->v) || std::holds_alternative<EBinder>(e->v)) return 5;
    return 100;
  }

  static bool needs_wrap(const ExprPtr& e, int follow) {
    if (std::holds_alternative<ELambda>(e->v)) return follow > 0;
    const auto& b = std::get<EBinder>(e->v);
    if (!b.constraints.empty()) {
      return follow > 0 || follow == kFollowSt || follow == kFollowComma;
    }
    return follow > body_bp(b.kind) || (follow == kFollowSt && is_selection_kind(b.kind));
  }

  std::string items(const std::vector<ExprPtr>& seq) const {
    std::string out;
    for (size_t k = 0; k < seq.size(); ++k) {
      if (k > 0) out += ", ";
      out += ex(seq[k], 0, (k + 1 < seq.size()) ? kFollowComma : 0);
    }
    return out;
  }

  std::string render(const ExprPtr& e, int follow, int norm) const {
    return std::visit(
        [&](const auto& node) -> std::string {
          using T = std::decay_t<decltype(node)>;
          if constexpr (std::is_same_v<T, EName>) return name(node.id);
          else if constexpr (std::is_same_v<T, ENum>) return node.text;
          else if constexpr (std::is_same_v<T, EStr>) {
            std::string s = "\"";
            for (char c : node.value) {
              if (c == '\\' || c == '"') s.push_back('\\');
              s.push_back(c);
            }
            s.push_back('"');
            return s;
          } else if constexpr (std::is_same_v<T, EParam>) return "?" + name(node.name);
          else if constexpr (std::is_same_v<T, ETup>) return "(" + items(node.items) + ")";
          else if constexpr (std::is_same_v<T, EVec>) return "[" + items(node.items) + "]";
          else if constexpr (std::is_same_v<T, ENorm>) {
            std::string bar = u_ ? "‖" : "||";
            std::string s = bar + ex(node.expr, 0, 0, norm + 1) + bar;
            if (node.sub) s += "_" + *node.sub;
            return s;
          } else if constexpr (std::is_same_v<T, EBinOp>) {
            return binop(node, follow, norm);
          } else if constexpr (std::is_same_v<T, ENeg>) {
            return "-" + ex(node.expr, 61, follow, norm);
          } else if constexpr (std::is_same_v<T, ENot>) {
            return "not " + ex(node.expr, 35, follow, norm);
          } else if constexpr (std::is_same_v<T, EApp>) {
            std::string left = ex(node.fn, 70, 70, norm);
            std::string right = ex(node.arg, 71, follow, norm);
            if (norm > 0 && (right.rfind("||", 0) == 0 || right.rfind("‖", 0) == 0)) {
              right = "(" + render(node.arg, 0, 0) + ")";
            }
            return left + " " + right;
          } else if constexpr (std::is_same_v<T, ECall>) {
            return ex(node.fn, 90, 90, norm) + "(" + items(node.args) + ")";
          } else if constexpr (std::is_same_v<T, EIndex>) {
            return ex(node.base, 90, 90, norm) + "[" + items(node.args) + "]";
          } else if constexpr (std::is_same_v<T, EAll>) {
            return ":";
          } else if constexpr (std::is_same_v<T, EDeriv>) {
            return ex(node.expr, 90, 90, norm) + "'";
          } else if constexpr (std::is_same_v<T, ELambda>) {
            std::string s = u_ ? "λ" : "\\";
            for (size_t i = 0; i < node.params.size(); ++i) {
              if (i > 0) s.push_back(' ');
              s += name(node.params[i]);
            }
            s += ". " + ex(node.body, 0, follow, norm);
            return s;
          } else if constexpr (std::is_same_v<T, EBinder>) {
            return binder(node, follow, norm);
          }
        },
        e->v);
  }

  std::string binop(const EBinOp& e, int follow, int norm) const {
    int lv = binary_bp(e.op);
    std::string left, right;
    if (e.op == "^" || e.op == "**") {
      left = ex(e.left, lv + 1, lv, norm);
      right = ex(e.right, lv, follow, norm);
    } else if (e.op == "=" || e.op == "!=" || e.op == "<" || e.op == "<=" || e.op == ">" ||
               e.op == ">=" || e.op == "..") {
      left = ex(e.left, lv + 1, lv, norm);
      right = ex(e.right, lv + 1, follow, norm);
    } else {
      left = ex(e.left, lv, lv, norm);
      right = ex(e.right, lv + 1, follow, norm);
    }
    std::string o = op(e.op);
    if (e.op == "^" || e.op == "..") return left + o + right;
    return left + " " + o + " " + right;
  }

  std::string binder(const EBinder& e, int follow, int norm) const {
    static const std::unordered_map<std::string, std::string> kAscii = {
        {"argmin", "@"}, {"argmax", "@+"}, {"min", "_"},   {"max", "^"}, {"soft", "%"},
        {"sum", "+"},    {"prod", "*"},    {"grad", "'"},  {"E", "E"},   {"int", "int"},
        {"all", "all"},  {"any", "any"},   {"lse", "lse"}};
    static const std::unordered_map<std::string, std::string> kUni = {
        {"argmin", "argmin"}, {"argmax", "argmax"}, {"min", "min"}, {"max", "max"},
        {"soft", "softmin"},  {"sum", "Σ"},         {"prod", "∏"},  {"grad", "∇"},
        {"E", "𝔼"},           {"int", "∫"},         {"all", "∀"},   {"any", "∃"},
        {"lse", "lse"}};
    const auto& tbl = u_ ? kUni : kAscii;
    std::string opener = tbl.at(e.kind);
    std::string head;
    if (e.bare) {
      head = opener + " ";
    } else {
      std::string inside;
      for (size_t k = 0; k < e.binds.size(); ++k) {
        if (k > 0) inside += ", ";
        inside += print_bind(e.binds[k], (k + 1 < e.binds.size()) ? kFollowComma : 0);
      }
      if (e.temp) inside += "; " + ex(e.temp);
      head = opener + "[" + inside + "] ";
    }
    std::string body =
        ex(e.body, body_bp(e.kind) + 1, !e.constraints.empty() ? kFollowSt : follow, norm);
    if (auto* bo = std::get_if<EBinOp>(&e.body->v)) {
      if ((bo->op == "+" || bo->op == "-") &&
          (e.kind == "sum" || e.kind == "prod" || e.kind == "int" || e.kind == "min" ||
           e.kind == "max" || e.kind == "soft" || e.kind == "lse")) {
        body = "(" + body + ")";
      }
    }
    std::string s = head + body;
    if (!e.constraints.empty()) {
      s += " st ";
      for (size_t k = 0; k < e.constraints.size(); ++k) {
        if (k > 0) s += ", ";
        s += ex(e.constraints[k], 0, (k + 1 < e.constraints.size()) ? kFollowComma : follow, norm);
      }
    }
    return s;
  }

  std::string print_bind(const BindPtr& b, int follow = 0) const {
    return std::visit(
        [&](const auto& x) -> std::string {
          using T = std::decay_t<decltype(x)>;
          if constexpr (std::is_same_v<T, BindVar>) return name(x.name);
          else if constexpr (std::is_same_v<T, BindType>)
            return name(x.name) + ": " + print_type(x.type);
          else if constexpr (std::is_same_v<T, BindIn>)
            return name(x.name) + ": " + ex(x.domain, 0, follow);
          else if constexpr (std::is_same_v<T, BindRel>) {
            std::string h = name(x.name) + (x.type ? ": " + print_type(x.type) : "");
            return h + " " + op(x.op) + " " + ex(x.expr, 0, follow);
          } else if constexpr (std::is_same_v<T, BindDraw>) {
            std::string ns;
            for (size_t i = 0; i < x.names.size(); ++i) {
              if (i > 0) ns += ", ";
              ns += name(x.names[i]);
            }
            std::string pat = x.tupled ? ("(" + ns + ")") : ns;
            return pat + " " + op("~") + " " + ex(x.dist, 0, follow);
          }
        },
        b->v);
  }

  std::string print_type(const TypePtr& t) const {
    return std::visit(
        [&](const auto& x) -> std::string {
          using T = std::decay_t<decltype(x)>;
          if constexpr (std::is_same_v<T, TBase>) {
            std::string base = x.name;
            if (u_) {
              if (x.name == "R") base = "ℝ";
              else if (x.name == "Z") base = "ℤ";
              else if (x.name == "B") base = "𝔹";
            }
            return base + (x.shape ? ("[" + items(*x.shape) + "]") : "");
          } else if constexpr (std::is_same_v<T, TShape>) {
            return "[" + items(x.shape) + "]";
          } else if constexpr (std::is_same_v<T, TGeneric>) {
            std::string s = x.name + "[";
            for (size_t i = 0; i < x.args.size(); ++i) {
              if (i > 0) s += ", ";
              s += print_type(x.args[i]);
            }
            return s + "]";
          } else if constexpr (std::is_same_v<T, TTuple>) {
            std::string s = "(";
            for (size_t i = 0; i < x.items.size(); ++i) {
              if (i > 0) s += ", ";
              s += print_type(x.items[i]);
            }
            return s + ")";
          } else if constexpr (std::is_same_v<T, TFun>) {
            return print_type(x.arg) + " " + op("->") + " " + print_type(x.res);
          } else if constexpr (std::is_same_v<T, TDomain>) {
            return ex(x.range);
          }
        },
        t->v);
  }

  std::string lhs(const std::string& nm, const std::optional<std::vector<std::string>>& params,
                  const std::optional<std::vector<IndexItem>>& index) const {
    std::string s = name(nm);
    if (params) {
      s.push_back('(');
      for (size_t i = 0; i < params->size(); ++i) {
        if (i > 0) s += ", ";
        s += name((*params)[i]);
      }
      s.push_back(')');
    }
    if (index) {
      s.push_back('[');
      for (size_t i = 0; i < index->size(); ++i) {
        if (i > 0) s += ", ";
        if (std::holds_alternative<ExprPtr>((*index)[i])) {
          s += ex(std::get<ExprPtr>((*index)[i]));
        } else {
          const auto& bi = std::get<BindIn>((*index)[i]);
          s += name(bi.name) + ": " + ex(bi.domain);
        }
      }
      s.push_back(']');
    }
    return s;
  }

  std::string print_where(const std::vector<SDef>& defs) const {
    if (defs.empty()) return "";
    bool multiline_ok = true;
    for (const auto& d : defs) {
      if (std::holds_alternative<EBinder>(d.body->v) ||
          std::holds_alternative<ELambda>(d.body->v)) {
        multiline_ok = false;
        break;
      }
    }
    std::vector<std::string> parts;
    for (size_t k = 0; k < defs.size(); ++k) {
      parts.push_back(lhs(defs[k].name, defs[k].params, defs[k].index) + " = " +
                      ex(defs[k].body, 0, (k + 1 < defs.size()) ? kFollowComma : 0));
    }
    std::string out = "\n    where ";
    for (size_t k = 0; k < parts.size(); ++k) {
      if (k > 0) out += multiline_ok ? "\n          " : ", ";
      out += parts[k];
    }
    return out;
  }

  std::string stmt(const StmtPtr& s) const {
    return std::visit(
        [&](const auto& x) -> std::string {
          using T = std::decay_t<decltype(x)>;
          if constexpr (std::is_same_v<T, SDef>) {
            return lhs(x.name, x.params, x.index) + " = " + ex(x.body) + print_where(x.where);
          } else if constexpr (std::is_same_v<T, SModule>) {
            std::string decls;
            for (size_t i = 0; i < x.decls.size(); ++i) {
              if (i > 0) decls += ", ";
              decls += name(x.decls[i].name) + "[" + items(x.decls[i].shape) + "]";
            }
            std::optional<std::vector<std::string>> ps = x.params;
            return lhs(x.name, ps, std::nullopt) + " ? " + decls + " = " + ex(x.body) +
                   print_where(x.where);
          } else if constexpr (std::is_same_v<T, STypeDecl>) {
            return name(x.name) + " : " + print_type(x.type);
          } else if constexpr (std::is_same_v<T, SStrategy>) {
            auto print_strat_val = [&](const ExprPtr& v, bool followed_by_word) -> std::string {
              if (auto* bo = std::get_if<EBinOp>(&v->v)) {
                if (bo->op == "..") {
                  return ex(bo->left, 90) + ".." + ex(bo->right, followed_by_word ? 90 : 60);
                }
              }
              return ex(v, followed_by_word ? 90 : 60);
            };
            std::string out = name(x.target) + " via " + ex(x.solver);
            for (size_t i = 0; i < x.options.size(); ++i) {
              const auto& o = x.options[i];
              bool more = (i + 1 < x.options.size());
              out += " " + o.key + " " + (o.target ? (name(*o.target) + ": ") : "") +
                     print_strat_val(o.value, more);
            }
            return out;
          } else if constexpr (std::is_same_v<T, SExprStmt>) {
            return ex(x.expr);
          }
        },
        s->v);
  }
};

}  // namespace

std::string to_ascii(const std::vector<StmtPtr>& stmts) { return PrinterImpl(false).program(stmts); }
std::string to_ascii(const ExprPtr& expr) { return PrinterImpl(false).ex(expr); }
std::string to_unicode(const std::vector<StmtPtr>& stmts) {
  return PrinterImpl(true).program(stmts);
}
std::string to_unicode(const ExprPtr& expr) { return PrinterImpl(true).ex(expr); }

}  // namespace sel2metal
