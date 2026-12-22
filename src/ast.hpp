#pragma once
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace sel2metal {

struct Expr;
struct TypeNode;
struct Bind;
struct Stmt;

using ExprPtr = std::shared_ptr<const Expr>;
using TypePtr = std::shared_ptr<const TypeNode>;
using BindPtr = std::shared_ptr<const Bind>;
using StmtPtr = std::shared_ptr<const Stmt>;

bool expr_equal(const ExprPtr& a, const ExprPtr& b);
bool type_equal(const TypePtr& a, const TypePtr& b);
bool bind_equal(const BindPtr& a, const BindPtr& b);
bool stmt_equal(const StmtPtr& a, const StmtPtr& b);

template <typename T, typename Eq>
bool vec_equal(const std::vector<T>& a, const std::vector<T>& b, Eq eq) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!eq(a[i], b[i])) return false;
  }
  return true;
}

// ------------------------------------------------------------------ types

struct TBase {
  std::string name;  // R Z B
  std::optional<std::vector<ExprPtr>> shape;
};
struct TShape {
  std::vector<ExprPtr> shape;
};
struct TGeneric {
  std::string name;
  std::vector<TypePtr> args;
};
struct TTuple {
  std::vector<TypePtr> items;
};
struct TFun {
  TypePtr arg;
  TypePtr res;
};

// a..b in the place of a type: the domain of a function unknown, u: 0..1 -> R
struct TDomain {
  ExprPtr range;  // EBinOp ".."
};

struct TypeNode {
  using Variant = std::variant<TBase, TShape, TGeneric, TTuple, TFun, TDomain>;
  Variant v;
  explicit TypeNode(Variant var) : v(std::move(var)) {}
};

template <typename T>
TypePtr make_type(T node) {
  return std::make_shared<const TypeNode>(TypeNode::Variant(std::move(node)));
}

// ------------------------------------------------------------------ binders

struct BindVar {
  std::string name;
};
struct BindType {
  std::string name;
  TypePtr type;
};
struct BindIn {
  std::string name;
  ExprPtr domain;
};
struct BindRel {
  std::string name;
  std::string op;
  ExprPtr expr;
  TypePtr type;  // nullptr if omitted
};
struct BindDraw {
  std::vector<std::string> names;
  ExprPtr dist;
  bool tupled = false;
};

struct Bind {
  using Variant = std::variant<BindVar, BindType, BindIn, BindRel, BindDraw>;
  Variant v;
  explicit Bind(Variant var) : v(std::move(var)) {}
};

template <typename T>
BindPtr make_bind(T node) {
  return std::make_shared<const Bind>(Bind::Variant(std::move(node)));
}

// ------------------------------------------------------------------ expressions

struct EName {
  std::string id;
};
struct ENum {
  std::string text;
};
struct EStr {
  std::string value;
};
struct EParam {
  std::string name;
};
struct ETup {
  std::vector<ExprPtr> items;
};
struct EVec {
  std::vector<ExprPtr> items;
};
struct ENorm {
  ExprPtr expr;
  std::optional<std::string> sub;
};
struct EBinOp {
  std::string op;
  ExprPtr left;
  ExprPtr right;
};
struct ENeg {
  ExprPtr expr;
};
struct ENot {
  ExprPtr expr;
};
struct EApp {
  ExprPtr fn;
  ExprPtr arg;
};
struct ECall {
  ExprPtr fn;
  std::vector<ExprPtr> args;
};
struct EIndex {
  ExprPtr base;
  std::vector<ExprPtr> args;
};
struct EAll {};
struct EDeriv {
  ExprPtr expr;
};
struct ELambda {
  std::vector<std::string> params;
  ExprPtr body;
};
struct EBinder {
  std::string kind;  // argmin argmax min max soft sum prod grad E int all any lse
  std::vector<BindPtr> binds;
  ExprPtr body;
  ExprPtr temp;  // nullptr if none
  std::vector<ExprPtr> constraints;
  bool bare = false;
};

struct Expr {
  using Variant = std::variant<EName, ENum, EStr, EParam, ETup, EVec, ENorm, EBinOp, ENeg, ENot,
                               EApp, ECall, EIndex, EAll, EDeriv, ELambda, EBinder>;
  Variant v;
  explicit Expr(Variant var) : v(std::move(var)) {}
};

template <typename T>
ExprPtr make_expr(T node) {
  return std::make_shared<const Expr>(Expr::Variant(std::move(node)));
}

inline bool is_selection_kind(const std::string& k) {
  return k == "argmin" || k == "argmax" || k == "min" || k == "max" || k == "soft";
}

// ------------------------------------------------------------------ statements

// Left-hand index item in `name[i, t: 0..T]`: either an expression or a BindIn
using IndexItem = std::variant<ExprPtr, BindIn>;

struct SDef {
  std::string name;
  std::optional<std::vector<std::string>> params;
  std::optional<std::vector<IndexItem>> index;
  ExprPtr body;
  std::vector<SDef> where;
};

struct SDecl {
  std::string name;
  std::vector<ExprPtr> shape;
};

struct SModule {
  std::string name;
  std::vector<std::string> params;
  std::vector<SDecl> decls;
  ExprPtr body;
  std::vector<SDef> where;
};

struct STypeDecl {
  std::string name;
  TypePtr type;
};

struct SOption {
  std::string key;
  std::optional<std::string> target;
  ExprPtr value;
};

struct SStrategy {
  std::string target;
  ExprPtr solver;
  std::vector<SOption> options;
};

struct SExprStmt {
  ExprPtr expr;
};

struct Stmt {
  using Variant = std::variant<SDef, SModule, STypeDecl, SStrategy, SExprStmt>;
  Variant v;
  explicit Stmt(Variant var) : v(std::move(var)) {}
};

template <typename T>
StmtPtr make_stmt(T node) {
  return std::make_shared<const Stmt>(Stmt::Variant(std::move(node)));
}

bool program_equal(const std::vector<StmtPtr>& a, const std::vector<StmtPtr>& b);

class SelSyntaxError : public std::runtime_error {
 public:
  int line;
  int col;
  SelSyntaxError(const std::string& formatted, int ln, int cl)
      : std::runtime_error(formatted), line(ln), col(cl) {}
};

class RefuseError : public std::runtime_error {
 public:
  explicit RefuseError(const std::string& msg) : std::runtime_error(msg) {}
};

}  // namespace sel2metal
