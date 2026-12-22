#include "parser.hpp"
#include "lexer.hpp"

#include <unordered_map>
#include <unordered_set>

namespace sel2metal {
namespace {

bool index_item_equal(const IndexItem& a, const IndexItem& b) {
  if (a.index() != b.index()) return false;
  if (std::holds_alternative<ExprPtr>(a)) {
    return expr_equal(std::get<ExprPtr>(a), std::get<ExprPtr>(b));
  }
  const auto& ba = std::get<BindIn>(a);
  const auto& bb = std::get<BindIn>(b);
  return ba.name == bb.name && expr_equal(ba.domain, bb.domain);
}

bool sdef_equal(const SDef& a, const SDef& b) {
  if (a.name != b.name || a.params != b.params) return false;
  if (a.index.has_value() != b.index.has_value()) return false;
  if (a.index && !vec_equal(*a.index, *b.index, index_item_equal)) return false;
  return expr_equal(a.body, b.body) && vec_equal(a.where, b.where, sdef_equal);
}

void additive_terms(const ExprPtr& e, std::vector<ExprPtr>& out) {
  if (auto* bo = std::get_if<EBinOp>(&e->v)) {
    if (bo->op == "+" || bo->op == "-") {
      additive_terms(bo->left, out);
      additive_terms(bo->right, out);
      return;
    }
  }
  out.push_back(e);
}

const std::unordered_map<std::string, std::string>& op_binders() {
  static const std::unordered_map<std::string, std::string> kOb = {
      {"@", "argmin"}, {"@+", "argmax"}, {"_", "min"},  {"^", "max"}, {"%", "soft"},
      {"%-", "softmax"}, {"+", "sum"},   {"*", "prod"}, {"'", "grad"}};
  return kOb;
}

bool is_kw_binder(const std::string& s) { return s == "int" || s == "all" || s == "any"; }
bool is_relop(const std::string& s) {
  return s == "=" || s == "!=" || s == "<" || s == "<=" || s == ">" || s == ">=";
}
bool is_nonassoc(const std::string& s) { return is_relop(s) || s == ".."; }
bool is_right_assoc(const std::string& s) { return s == "^" || s == "**"; }
bool is_type_name(const std::string& s) { return s == "R" || s == "Z" || s == "B"; }

constexpr int kNotBp = 34;
constexpr int kQuantBodyBp = 39;
constexpr int kBodyBp = 49;
constexpr int kNegBp = 60;
constexpr int kJuxtBp = 70;
constexpr int kPostfixBp = 90;

class ParserImpl {
 public:
  explicit ParserImpl(const std::string& src) : toks_(tokenize(src)) {
    size_t start = 0;
    while (true) {
      size_t nl = src.find('\n', start);
      if (nl == std::string::npos) {
        src_lines_.push_back(src.substr(start));
        break;
      }
      src_lines_.push_back(src.substr(start, nl - start));
      start = nl + 1;
    }
  }

  std::vector<StmtPtr> program() {
    std::vector<StmtPtr> stmts;
    while (true) {
      while (peek().kind == "NEWLINE") advance();
      if (peek().kind == "EOF") return stmts;
      stmts.push_back(statement());
      const Token& t = peek();
      if (t.kind != "NEWLINE" && t.kind != "EOF") {
        if (t.is_op({"%"})) {
          throw error("'%' is the softmin binder; for a remainder use mod(x, n)");
        }
        throw error("unexpected " + t.describe() + "; expected end of statement");
      }
    }
  }

  ExprPtr single_expr() {
    ExprPtr e = expr(0);
    if (peek().kind != "NEWLINE" && peek().kind != "EOF") {
      throw error("unexpected " + peek().describe() + " after expression");
    }
    return e;
  }

 private:
  std::vector<std::string> src_lines_;
  std::vector<Token> toks_;
  size_t i_ = 0;
  int norm_ = 0;
  bool in_where_ = false;
  bool in_exponent_ = false;
  std::unordered_set<const Expr*> greedy_bodies_;
  std::vector<size_t> red_body_starts_;

  const Token& peek(size_t k = 0) const {
    return toks_[std::min(i_ + k, toks_.size() - 1)];
  }
  const Token& prev() const { return toks_[i_ - 1]; }
  Token advance() {
    Token t = toks_[i_];
    if (t.kind != "EOF") ++i_;
    return t;
  }

  SelSyntaxError error(const std::string& msg, const Token* tok_opt = nullptr) const {
    Token tok = tok_opt ? *tok_opt : peek();
    if ((tok.kind == "EOF" || tok.kind == "NEWLINE") && i_ > 0) {
      const Token& last = toks_[i_ - 1];
      tok = Token{tok.kind, tok.value, last.line, last.end(), 0};
    }
    std::string line_str = (tok.line > 0 && static_cast<size_t>(tok.line) <= src_lines_.size())
                               ? src_lines_[static_cast<size_t>(tok.line - 1)]
                               : "";
    return SelSyntaxError(format_source_error(msg, tok.line, tok.col, line_str), tok.line,
                          tok.col);
  }

  Token expect_op(const char* v, const std::string& what = "") {
    if (!peek().is_op({v})) {
      throw error(std::string("expected '") + v + "'" + (what.empty() ? "" : " " + what) +
                  ", found " + peek().describe());
    }
    return advance();
  }

  std::string expect_name() {
    if (peek().kind != "NAME") {
      throw error("expected a name, found " + peek().describe());
    }
    return advance().value;
  }

  template <typename Fn>
  auto delimited(Fn&& fn) {
    int saved_norm = norm_;
    bool saved_exp = in_exponent_;
    norm_ = 0;
    in_exponent_ = false;
    struct Guard {
      int& n;
      bool& e;
      int sn;
      bool se;
      ~Guard() {
        n = sn;
        e = se;
      }
    } guard{norm_, in_exponent_, saved_norm, saved_exp};
    return fn();
  }

  std::string binder_kind(size_t k = 0) const {
    const Token& t = peek(k);
    const Token& nxt = peek(k + 1);
    bool glued = t.glued_next && nxt.is_op({"["});
    if (t.kind == "OP") {
      if (t.value == "@" || t.value == "@+") return op_binders().at(t.value);
      auto it = op_binders().find(t.value);
      if (glued && it != op_binders().end()) return it->second;
    } else if (t.kind == "KW" && glued && is_kw_binder(t.value)) {
      return t.value;
    } else if (t.kind == "NAME" && glued &&
               (t.value == "E" || t.value == "lse" || t.value == "logsumexp")) {
      return t.value == "E" ? "E" : "lse";
    }
    return "";
  }

  StmtPtr statement() {
    const Token& t = peek();
    if (t.kind == "NAME" && peek(1).is_kw({"via"})) return strategy();
    if (t.kind == "NAME" && t.value != "E" && peek(1).is_op({":"})) {
      std::string name = advance().value;
      advance();
      return make_stmt(STypeDecl{std::move(name), type_()});
    }

    size_t start = i_;
    Lhs lhs;
    if (try_lhs(lhs) && peek().is_op({"=", "?"})) {
      if (peek().is_op({"?"})) {
        if (!lhs.params.has_value() || lhs.index.has_value()) {
          throw error("a module needs a parameter list: name(args) ? W[m, n] = ...");
        }
        advance();
        auto d = decls();
        expect_op("=", "after the module's parameters");
        ExprPtr b = expr(0);
        auto w = where_clause();
        return make_stmt(
            SModule{std::move(lhs.name), std::move(*lhs.params), std::move(d), std::move(b), std::move(w)});
      }
      advance();
      ExprPtr b = expr(0);
      auto w = where_clause();
      return make_stmt(SDef{std::move(lhs.name), std::move(lhs.params), std::move(lhs.index),
                            std::move(b), std::move(w)});
    }
    i_ = start;
    return make_stmt(SExprStmt{expr(0)});
  }

  struct Lhs {
    std::string name;
    std::optional<std::vector<std::string>> params;
    std::optional<std::vector<IndexItem>> index;
  };

  bool try_lhs(Lhs& out) {
    const Token& t = peek();
    if (t.kind != "NAME" || t.value == "E") return false;
    size_t save = i_;
    bool first_glued = t.glued_next;
    out.name = advance().value;
    out.params.reset();
    out.index.reset();
    if (peek().is_op({"("}) && first_glued) {
      std::vector<std::string> nl;
      if (!name_list(")", nl)) {
        i_ = save;
        return false;
      }
      out.params = std::move(nl);
    }
    if (peek().is_op({"["}) && prev().glued_next) {
      advance();
      try {
        out.index = delimited([&] { return index_items(); });
      } catch (const SelSyntaxError&) {
        i_ = save;
        return false;
      }
    }
    return true;
  }

  std::vector<IndexItem> index_items() {
    std::vector<IndexItem> items;
    if (peek().is_op({"]"})) {
      advance();
      return items;
    }
    items.push_back(index_item());
    while (peek().is_op({","})) {
      advance();
      items.push_back(index_item());
    }
    expect_op("]");
    return items;
  }

  IndexItem index_item() {
    if (peek().kind == "NAME" && peek(1).is_op({":"})) {
      std::string nm = advance().value;
      advance();
      return BindIn{std::move(nm), expr(0)};
    }
    return expr(0);
  }

  bool name_list(const char* close, std::vector<std::string>& out) {
    advance();
    out.clear();
    if (peek().is_op({close})) {
      advance();
      return true;
    }
    while (true) {
      if (peek().kind != "NAME") return false;
      out.push_back(advance().value);
      if (peek().is_op({","})) {
        advance();
        continue;
      }
      if (peek().is_op({close})) {
        advance();
        return true;
      }
      return false;
    }
  }

  std::vector<SDecl> decls() {
    std::vector<SDecl> out;
    while (true) {
      std::string name = expect_name();
      if (!peek().is_op({"["})) {
        throw error("parameter '" + name + "' needs a shape, e.g. " + name + "[m, n]");
      }
      out.push_back(SDecl{std::move(name), shape()});
      if (!peek().is_op({","})) return out;
      advance();
    }
  }

  std::vector<SDef> where_clause() {
    if (!peek().is_kw({"where"})) return {};
    advance();
    bool saved = in_where_;
    in_where_ = true;
    struct Guard {
      bool& w;
      bool s;
      ~Guard() { w = s; }
    } guard{in_where_, saved};
    std::vector<SDef> defs;
    defs.push_back(where_def());
    while (true) {
      if (peek().is_op({","})) {
        advance();
      } else if (!starts_definition_line()) {
        break;
      }
      defs.push_back(where_def());
    }
    return defs;
  }

  bool starts_definition_line() {
    const Token& t = peek();
    if (t.kind != "NAME" || i_ == 0 || toks_[i_ - 1].line >= t.line) return false;
    size_t save = i_;
    Lhs lhs;
    bool ok = try_lhs(lhs) && peek().is_op({"="});
    i_ = save;
    return ok;
  }

  SDef where_def() {
    Lhs lhs;
    if (!try_lhs(lhs) || !peek().is_op({"="})) {
      throw error("expected a definition (name = ...) after 'where'");
    }
    advance();
    return SDef{std::move(lhs.name), std::move(lhs.params), std::move(lhs.index), expr(0), {}};
  }

  size_t match_option_target(size_t k) const {
    if (peek(k).kind != "NAME") return 0;
    size_t pos = k + 1;
    while (peek(pos).is_op({"."}) && peek(pos + 1).kind == "NAME") {
      pos += 2;
    }
    return peek(pos).is_op({":"}) ? (pos + 1 - k) : 0;
  }

  StmtPtr strategy() {
    std::string target = advance().value;
    advance();  // via
    ExprPtr solver = strat_value();
    while (peek().is_op({">>"})) {
      advance();
      solver = make_expr(EBinOp{">>", std::move(solver), strat_value()});
    }
    std::vector<SOption> opts;
    std::string key;
    while (true) {
      if (peek().kind == "NAME") {
        key = advance().value;
      } else if (!key.empty() && peek().is_op({","}) && match_option_target(1) > 0) {
        advance();
      } else {
        break;
      }
      std::optional<std::string> tgt;
      if (match_option_target(0) > 0) {
        std::string s = advance().value;
        while (peek().is_op({"."})) {
          advance();
          s += "." + advance().value;
        }
        expect_op(":");
        tgt = std::move(s);
      }
      opts.push_back(SOption{key, std::move(tgt), strat_value()});
    }
    return make_stmt(SStrategy{std::move(target), std::move(solver), std::move(opts)});
  }

  ExprPtr strat_value() {
    ExprPtr v = expr(kPostfixBp - 1);
    if (peek().is_op({".."})) {
      advance();
      v = make_expr(EBinOp{"..", std::move(v), expr(kPostfixBp - 1)});
    }
    return v;
  }

  static bool is_range_expr(const ExprPtr& e) {
    if (!e) return false;
    auto* bo = std::get_if<EBinOp>(&e->v);
    return bo && bo->op == "..";
  }

  TypePtr type_() {
    const Token& t = peek();
    TypePtr base;
    if (t.is_op({"["})) {
      base = make_type(TShape{shape()});
    } else if (t.is_op({"("})) {
      advance();
      std::vector<TypePtr> items;
      items.push_back(type_());
      while (peek().is_op({","})) {
        advance();
        items.push_back(type_());
      }
      expect_op(")", "to close the tuple type");
      base = make_type(TTuple{std::move(items)});
    } else if (t.kind == "NAME" && is_type_name(t.value)) {
      bool glued = t.glued_next;
      std::string nm = advance().value;
      std::optional<std::vector<ExprPtr>> sh;
      if (peek().is_op({"["}) && glued) sh = shape();
      base = make_type(TBase{std::move(nm), std::move(sh)});
    } else if (t.kind == "NAME" && t.glued_next && peek(1).is_op({"["})) {
      std::string nm = advance().value;
      advance();
      std::vector<TypePtr> args;
      args.push_back(type_());
      while (peek().is_op({","})) {
        advance();
        args.push_back(type_());
      }
      expect_op("]", "to close the type arguments");
      base = make_type(TGeneric{std::move(nm), std::move(args)});
    } else {
      // a range in the place of a type is the domain of a function unknown: 0..1 -> R
      ExprPtr dom;
      if (t.kind != "EOF" && !t.is_op({")"}) && !t.is_op({"]"})) dom = expr(0);
      if (!is_range_expr(dom)) {
        throw error("expected a type (R, R[n], [m, n], R -> R, 0..1 -> R), found " + t.describe());
      }
      base = make_type(TDomain{std::move(dom)});
    }
    if (peek().is_op({"->"})) {
      advance();
      return make_type(TFun{std::move(base), type_()});
    }
    return base;
  }

  std::vector<ExprPtr> shape() {
    expect_op("[");
    return delimited([&] { return expr_list("]"); });
  }

  ExprPtr expr(int rbp) {
    ExprPtr left = nud();
    while (true) {
      auto [lbp, action] = led_info();
      if (lbp <= rbp) return left;
      left = led(std::move(left), lbp, action);
    }
  }

  std::vector<ExprPtr> index_list() {
    std::vector<ExprPtr> items;
    if (peek().is_op({"]"})) {
      advance();
      return items;
    }
    items.push_back(index_entry());
    while (peek().is_op({","})) {
      advance();
      items.push_back(index_entry());
    }
    expect_op("]");
    return items;
  }

  ExprPtr index_entry() {
    if (peek().is_op({":"})) {
      advance();
      return make_expr(EAll{});
    }
    return expr(0);
  }

  std::vector<ExprPtr> expr_list(const char* close) {
    std::vector<ExprPtr> items;
    if (peek().is_op({close})) {
      advance();
      return items;
    }
    items.push_back(expr(0));
    while (peek().is_op({","})) {
      advance();
      items.push_back(expr(0));
    }
    expect_op(close);
    return items;
  }

  std::pair<int, std::string> led_info() {
    const Token& t = peek();
    if (t.kind == "NEWLINE" || t.kind == "EOF") return {0, ""};
    if (in_where_ && starts_definition_line()) return {0, ""};
    if (t.kind == "NAME" || t.kind == "NUM" || t.kind == "STR") return {kJuxtBp, "juxt"};
    if (t.kind == "KW") {
      if (t.value == "or") return {30, "binary"};
      if (t.value == "and") return {32, "binary"};
      if (!binder_kind().empty()) return {kJuxtBp, "juxt"};
      return {0, ""};
    }
    const std::string& v = t.value;
    if (v == "-" && t.space_before && t.glued_next) return {kJuxtBp, "negjuxt"};
    if (v == "'" && !t.space_before) return {kPostfixBp, "deriv"};
    if (v == "[") return {kPostfixBp, "index"};
    if (v == "(") return t.space_before ? std::pair<int, std::string>{kJuxtBp, "juxt"}
                                        : std::pair<int, std::string>{kPostfixBp, "call"};
    if (v == "||") return norm_ > 0 ? std::pair<int, std::string>{0, ""}
                                    : std::pair<int, std::string>{kJuxtBp, "juxt"};
    if (!binder_kind().empty()) return {kJuxtBp, "juxt"};
    int bp = binary_bp(v);
    if (bp > 0) return {bp, "binary"};
    if (v == "?" || v == "\\") return {kJuxtBp, "juxt"};
    return {0, ""};
  }

  ExprPtr led(ExprPtr left, int lbp, const std::string& action) {
    if (action == "juxt") return make_expr(EApp{std::move(left), expr(kJuxtBp)});
    Token t = advance();
    if (action == "binary") {
      std::string op = t.value;
      ExprPtr right;
      if (op == "^" || op == "**") {
        bool saved = in_exponent_;
        in_exponent_ = true;
        struct Guard {
          bool& e;
          bool s;
          ~Guard() { e = s; }
        } guard{in_exponent_, saved};
        right = expr(lbp - 1);
      } else {
        right = expr(is_right_assoc(op) ? lbp - 1 : lbp);
      }
      if (is_nonassoc(op)) {
        const Token& nxt = peek();
        if (nxt.kind == "OP" && is_nonassoc(nxt.value) && binary_bp(nxt.value) == lbp) {
          throw error("'" + op + "' and '" + nxt.value + "' cannot be chained; add parentheses",
                      &nxt);
        }
      }
      return make_expr(EBinOp{std::move(op), std::move(left), std::move(right)});
    }
    if (action == "negjuxt") {
      return make_expr(EApp{std::move(left), make_expr(ENeg{expr(kJuxtBp)})});
    }
    if (action == "deriv") return make_expr(EDeriv{std::move(left)});
    if (action == "index") {
      return make_expr(EIndex{std::move(left), delimited([&] { return index_list(); })});
    }
    if (action == "call") {
      return make_expr(ECall{std::move(left), delimited([&] { return expr_list(")"); })});
    }
    throw error("internal parser error");
  }

  ExprPtr nud() {
    std::string bk = binder_kind();
    if (!bk.empty()) return parse_binder(bk);
    Token t = advance();
    if (t.kind == "NUM") return make_expr(ENum{std::move(t.value)});
    if (t.kind == "STR") return make_expr(EStr{std::move(t.value)});
    if (t.kind == "NAME") {
      if (t.value == "E") {
        throw error("'E' is reserved for expectation: write E[x ~ D] f", &t);
      }
      return make_expr(EName{std::move(t.value)});
    }
    if (t.kind == "KW") {
      if (t.value == "not") return make_expr(ENot{expr(kNotBp)});
      throw error("unexpected keyword '" + t.value + "'", &t);
    }
    if (t.kind == "OP") {
      if (t.value == "?") return make_expr(EParam{expect_name()});
      if (t.value == "[") return make_expr(EVec{delimited([&] { return expr_list("]"); })});
      if (t.value == "(") return delimited([&] { return paren(); });
      if (t.value == "||") return norm_expr(t);
      if (t.value == "-") return make_expr(ENeg{expr(in_exponent_ ? kJuxtBp : kNegBp)});
      if (t.value == "\\") return lambda_();
    }
    throw error("expected an expression, found " + t.describe(), &t);
  }

  ExprPtr paren() {
    if (peek().is_op({")"})) {
      advance();
      return make_expr(ETup{{}});
    }
    ExprPtr first = expr(0);
    if (!peek().is_op({","})) {
      expect_op(")");
      return first;
    }
    std::vector<ExprPtr> items;
    items.push_back(std::move(first));
    while (peek().is_op({","})) {
      advance();
      items.push_back(expr(0));
    }
    expect_op(")");
    return make_expr(ETup{std::move(items)});
  }

  ExprPtr norm_expr(const Token& open_tok) {
    norm_ += 1;
    ExprPtr inner = expr(0);
    norm_ -= 1;
    const Token& close = peek();
    if (!close.is_op({"||"})) {
      throw error("norm opened here is not closed (found " + close.describe() + ")", &open_tok);
    }
    Token cl = advance();
    std::optional<std::string> sub;
    if (cl.glued_next && peek().is_op({"_"}) && peek().glued_next && peek(1).kind == "NUM") {
      advance();
      sub = advance().value;
    }
    return make_expr(ENorm{std::move(inner), std::move(sub)});
  }

  ExprPtr lambda_() {
    std::vector<std::string> params;
    while (peek().kind == "NAME") params.push_back(advance().value);
    if (params.empty()) {
      throw error("a lambda needs at least one parameter: \\x. body");
    }
    expect_op(".", "after the lambda's parameters");
    bool saved = in_exponent_;
    in_exponent_ = false;
    struct Guard {
      bool& e;
      bool s;
      ~Guard() { e = s; }
    } guard{in_exponent_, saved};
    return make_expr(ELambda{std::move(params), expr(0)});
  }

  bool span_wrapped(size_t start, size_t end) const {
    if (end <= start || !toks_[start].is_op({"("})) return false;
    int depth = 0;
    for (size_t k = start; k < end; ++k) {
      if (toks_[k].is_op({"(", "["})) depth += 1;
      else if (toks_[k].is_op({")", "]"})) depth -= 1;
      if (depth == 0 && k < end - 1) return false;
    }
    return true;
  }

  bool ends_in_greedy_additive(ExprPtr e) const {
    int seen = 0;
    while (seen < 16 && e) {
      ++seen;
      if (auto* b = std::get_if<EBinder>(&e->v)) {
        if (greedy_bodies_.count(b->body.get()) > 0) return true;
        e = b->body;
        continue;
      }
      if (auto* n = std::get_if<ENeg>(&e->v)) {
        e = n->expr;
      } else if (auto* bo = std::get_if<EBinOp>(&e->v)) {
        if (bo->op == "*" || bo->op == "/" || bo->op == "^" || bo->op == "**") {
          e = std::holds_alternative<ENum>(bo->right->v) ? bo->left : bo->right;
        } else {
          return false;
        }
      } else if (auto* ap = std::get_if<EApp>(&e->v)) {
        e = ap->arg;
      } else {
        return false;
      }
    }
    return false;
  }

  void check_reduction_body(const std::string& kind, const std::vector<BindPtr>& binds_vec,
                            const ExprPtr& body, const Token& opener) {
    bool is_checked = (kind == "sum" || kind == "prod" || kind == "int" || kind == "min" ||
                       kind == "max" || kind == "soft" || kind == "lse" || kind == "grad" ||
                       kind == "E");
    if (!is_checked) return;

    std::vector<ExprPtr> terms;
    additive_terms(body, terms);
    if (kind == "min" || kind == "max" || kind == "soft" || kind == "lse" || kind == "E") {
      if (peek().is_op({")"})) {
        long k = static_cast<long>(i_) - 1;
        int depth = 0;
        while (k >= 0) {
          const Token& t = toks_[static_cast<size_t>(k)];
          if (t.is_op({")", "]"})) depth += 1;
          else if (t.is_op({"(", "["})) {
            if (depth == 0) break;
            depth -= 1;
          }
          --k;
        }
        if (red_body_starts_.empty() ||
            (k >= 0 && static_cast<size_t>(k) >= red_body_starts_.back())) {
          return;
        }
      }
      if (terms.size() >= 2 || (!terms.empty() && ends_in_greedy_additive(terms[0]))) {
        greedy_bodies_.insert(body.get());
      }
      return;
    }

    if (binds_vec.empty()) return;
    std::vector<std::string> idx_names;
    for (const auto& b : binds_vec) {
      if (auto* bv = std::get_if<BindVar>(&b->v)) idx_names.push_back(bv->name);
      else if (auto* bi = std::get_if<BindIn>(&b->v)) idx_names.push_back(bi->name);
      else return;
    }
    std::string sym = (kind == "sum") ? "+" : (kind == "prod" ? "*" : "int");
    if (terms.size() < 2) {
      if ((kind == "sum" || kind == "prod" || kind == "int") && !terms.empty() &&
          ends_in_greedy_additive(terms[0])) {
        throw error("the body of " + sym + "[" + idx_names[0] +
                        "] ends in a reduction that reaches across '+' or '-': parenthesize the "
                        "inner body",
                    &opener);
      }
      return;
    }
    if (kind == "sum" || kind == "prod" || kind == "int") {
      throw error("the body of " + sym + "[" + idx_names[0] +
                      "] reaches across '+' or '-': parenthesize the reduction body",
                  &opener);
    }
  }

  ExprPtr parse_binder(std::string kind) {
    bool negate = (kind == "softmax");
    if (negate) kind = "soft";
    Token opener = advance();
    std::vector<BindPtr> bvec;
    ExprPtr temp = nullptr;
    bool bare = true;
    if (opener.glued_next && peek().is_op({"["})) {
      advance();
      bare = false;
      std::tie(bvec, temp) = delimited([&] { return parse_binds(); });
      expect_op("]", "to close the binder");
    }
    size_t body_start = i_;
    bool saved_exp = in_exponent_;
    in_exponent_ = false;
    bool multiplies = (kind == "sum" || kind == "prod" || kind == "int");
    if (multiplies) red_body_starts_.push_back(body_start);
    ExprPtr body;
    try {
      body = expr(body_bp(kind));
    } catch (...) {
      in_exponent_ = saved_exp;
      if (multiplies) red_body_starts_.pop_back();
      throw;
    }
    in_exponent_ = saved_exp;
    if (multiplies) red_body_starts_.pop_back();

    if (!span_wrapped(body_start, i_)) {
      check_reduction_body(kind, bvec, body, opener);
    }
    if (negate) body = make_expr(ENeg{std::move(body)});
    std::vector<ExprPtr> cons;
    if (is_selection_kind(kind) && peek().is_kw({"st"})) {
      advance();
      cons.push_back(expr(0));
      while (peek().is_op({","})) {
        advance();
        cons.push_back(expr(0));
      }
    }
    return make_expr(
        EBinder{std::move(kind), std::move(bvec), std::move(body), std::move(temp), std::move(cons), bare});
  }

  std::pair<std::vector<BindPtr>, ExprPtr> parse_binds() {
    std::vector<BindPtr> out;
    if (peek().is_op({"]"})) return {out, nullptr};
    out.push_back(parse_bind());
    ExprPtr temp = nullptr;
    while (true) {
      if (peek().is_op({","})) {
        advance();
        out.push_back(parse_bind());
        continue;
      }
      if (peek().is_op({";"})) {
        advance();
        temp = expr(0);
      }
      return {out, temp};
    }
  }

  BindPtr parse_bind() {
    if (peek().is_op({"("})) {
      advance();
      std::vector<std::string> names;
      names.push_back(expect_name());
      while (peek().is_op({","})) {
        advance();
        names.push_back(expect_name());
      }
      expect_op(")");
      expect_op("~", "after a tuple pattern");
      return make_bind(BindDraw{std::move(names), expr(0), true});
    }
    std::string name = expect_name();
    if (peek().is_op({"~"})) {
      advance();
      return make_bind(BindDraw{{std::move(name)}, expr(0), false});
    }
    if (peek().is_op({":"})) {
      advance();
      const Token& nxt = peek();
      if (nxt.is_op({"["}) || (nxt.kind == "NAME" && is_type_name(nxt.value))) {
        TypePtr ty = type_();
        if (peek().kind == "OP" && is_relop(peek().value)) {
          std::string rop = advance().value;
          return make_bind(BindRel{std::move(name), std::move(rop), expr(0), std::move(ty)});
        }
        return make_bind(BindType{std::move(name), std::move(ty)});
      }
      if (nxt.is_op({"("})) {
        size_t save = i_;
        try {
          TypePtr ty = type_();
          if (std::holds_alternative<TFun>(ty->v)) {
            return make_bind(BindType{std::move(name), std::move(ty)});
          }
        } catch (const SelSyntaxError&) {
        }
        i_ = save;
      }
      ExprPtr dom = expr(0);
      if (is_range_expr(dom) && peek().is_op({"->"})) {  // u: 0..1 -> R, a function on 0..1
        advance();
        TypePtr arg = make_type(TDomain{std::move(dom)});
        return make_bind(BindType{std::move(name), make_type(TFun{std::move(arg), type_()})});
      }
      return make_bind(BindIn{std::move(name), std::move(dom)});
    }
    if (peek().kind == "OP" && is_relop(peek().value)) {
      std::string rop = advance().value;
      return make_bind(BindRel{std::move(name), std::move(rop), expr(0), nullptr});
    }
    return make_bind(BindVar{std::move(name)});
  }
};

}  // namespace

int binary_bp(const std::string& op) {
  static const std::unordered_map<std::string, int> kBin = {
      {">>", 10}, {"&", 20},  {"or", 30}, {"and", 32}, {"=", 40},  {"!=", 40},
      {"<", 40},  {"<=", 40}, {">", 40},  {">=", 40},  {"..", 45}, {"+", 50},
      {"-", 50},  {"*", 60},  {"/", 60},  {".", 65},   {"^", 80},  {"**", 80}};
  auto it = kBin.find(op);
  return it != kBin.end() ? it->second : 0;
}

int body_bp(const std::string& kind) {
  return (kind == "all" || kind == "any") ? kQuantBodyBp : kBodyBp;
}

std::vector<StmtPtr> parse_program(const std::string& src) { return ParserImpl(src).program(); }
ExprPtr parse_expr(const std::string& src) { return ParserImpl(src).single_expr(); }

// --------------------------------------------------------- AST value equality

bool type_equal(const TypePtr& a, const TypePtr& b) {
  if (!a || !b) return a == b;
  if (a->v.index() != b->v.index()) return false;
  return std::visit(
      [&](const auto& x) -> bool {
        using T = std::decay_t<decltype(x)>;
        const auto& y = std::get<T>(b->v);
        if constexpr (std::is_same_v<T, TBase>) {
          if (x.name != y.name || x.shape.has_value() != y.shape.has_value()) return false;
          return !x.shape || vec_equal(*x.shape, *y.shape, expr_equal);
        } else if constexpr (std::is_same_v<T, TShape>) {
          return vec_equal(x.shape, y.shape, expr_equal);
        } else if constexpr (std::is_same_v<T, TGeneric>) {
          return x.name == y.name && vec_equal(x.args, y.args, type_equal);
        } else if constexpr (std::is_same_v<T, TTuple>) {
          return vec_equal(x.items, y.items, type_equal);
        } else if constexpr (std::is_same_v<T, TFun>) {
          return type_equal(x.arg, y.arg) && type_equal(x.res, y.res);
        } else if constexpr (std::is_same_v<T, TDomain>) {
          return expr_equal(x.range, y.range);
        }
      },
      a->v);
}

bool bind_equal(const BindPtr& a, const BindPtr& b) {
  if (!a || !b) return a == b;
  if (a->v.index() != b->v.index()) return false;
  return std::visit(
      [&](const auto& x) -> bool {
        using T = std::decay_t<decltype(x)>;
        const auto& y = std::get<T>(b->v);
        if constexpr (std::is_same_v<T, BindVar>) {
          return x.name == y.name;
        } else if constexpr (std::is_same_v<T, BindType>) {
          return x.name == y.name && type_equal(x.type, y.type);
        } else if constexpr (std::is_same_v<T, BindIn>) {
          return x.name == y.name && expr_equal(x.domain, y.domain);
        } else if constexpr (std::is_same_v<T, BindRel>) {
          return x.name == y.name && x.op == y.op && expr_equal(x.expr, y.expr) &&
                 type_equal(x.type, y.type);
        } else if constexpr (std::is_same_v<T, BindDraw>) {
          return x.names == y.names && x.tupled == y.tupled && expr_equal(x.dist, y.dist);
        }
      },
      a->v);
}

bool expr_equal(const ExprPtr& a, const ExprPtr& b) {
  if (!a || !b) return a == b;
  if (a->v.index() != b->v.index()) return false;
  return std::visit(
      [&](const auto& x) -> bool {
        using T = std::decay_t<decltype(x)>;
        const auto& y = std::get<T>(b->v);
        if constexpr (std::is_same_v<T, EName>) return x.id == y.id;
        else if constexpr (std::is_same_v<T, ENum>) return x.text == y.text;
        else if constexpr (std::is_same_v<T, EStr>) return x.value == y.value;
        else if constexpr (std::is_same_v<T, EParam>) return x.name == y.name;
        else if constexpr (std::is_same_v<T, ETup>) return vec_equal(x.items, y.items, expr_equal);
        else if constexpr (std::is_same_v<T, EVec>) return vec_equal(x.items, y.items, expr_equal);
        else if constexpr (std::is_same_v<T, ENorm>)
          return x.sub == y.sub && expr_equal(x.expr, y.expr);
        else if constexpr (std::is_same_v<T, EBinOp>)
          return x.op == y.op && expr_equal(x.left, y.left) && expr_equal(x.right, y.right);
        else if constexpr (std::is_same_v<T, ENeg>) return expr_equal(x.expr, y.expr);
        else if constexpr (std::is_same_v<T, ENot>) return expr_equal(x.expr, y.expr);
        else if constexpr (std::is_same_v<T, EApp>)
          return expr_equal(x.fn, y.fn) && expr_equal(x.arg, y.arg);
        else if constexpr (std::is_same_v<T, ECall>)
          return expr_equal(x.fn, y.fn) && vec_equal(x.args, y.args, expr_equal);
        else if constexpr (std::is_same_v<T, EIndex>)
          return expr_equal(x.base, y.base) && vec_equal(x.args, y.args, expr_equal);
        else if constexpr (std::is_same_v<T, EAll>) return true;
        else if constexpr (std::is_same_v<T, EDeriv>) return expr_equal(x.expr, y.expr);
        else if constexpr (std::is_same_v<T, ELambda>)
          return x.params == y.params && expr_equal(x.body, y.body);
        else if constexpr (std::is_same_v<T, EBinder>)
          return x.kind == y.kind && x.bare == y.bare && vec_equal(x.binds, y.binds, bind_equal) &&
                 expr_equal(x.body, y.body) && expr_equal(x.temp, y.temp) &&
                 vec_equal(x.constraints, y.constraints, expr_equal);
      },
      a->v);
}

bool stmt_equal(const StmtPtr& a, const StmtPtr& b) {
  if (!a || !b) return a == b;
  if (a->v.index() != b->v.index()) return false;
  return std::visit(
      [&](const auto& x) -> bool {
        using T = std::decay_t<decltype(x)>;
        const auto& y = std::get<T>(b->v);
        if constexpr (std::is_same_v<T, SDef>) {
          return sdef_equal(x, y);
        } else if constexpr (std::is_same_v<T, SModule>) {
          if (x.name != y.name || x.params != y.params) return false;
          auto decl_eq = [](const SDecl& da, const SDecl& db) {
            return da.name == db.name && vec_equal(da.shape, db.shape, expr_equal);
          };
          return vec_equal(x.decls, y.decls, decl_eq) && expr_equal(x.body, y.body) &&
                 vec_equal(x.where, y.where, sdef_equal);
        } else if constexpr (std::is_same_v<T, STypeDecl>) {
          return x.name == y.name && type_equal(x.type, y.type);
        } else if constexpr (std::is_same_v<T, SStrategy>) {
          if (x.target != y.target || !expr_equal(x.solver, y.solver)) return false;
          auto opt_eq = [](const SOption& oa, const SOption& ob) {
            return oa.key == ob.key && oa.target == ob.target && expr_equal(oa.value, ob.value);
          };
          return vec_equal(x.options, y.options, opt_eq);
        } else if constexpr (std::is_same_v<T, SExprStmt>) {
          return expr_equal(x.expr, y.expr);
        }
      },
      a->v);
}

bool program_equal(const std::vector<StmtPtr>& a, const std::vector<StmtPtr>& b) {
  return vec_equal(a, b, stmt_equal);
}

}  // namespace sel2metal
