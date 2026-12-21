#pragma once
#include "ast.hpp"
#include <string>
#include <vector>

namespace sel2metal {

int binary_bp(const std::string& op);
int body_bp(const std::string& kind);

std::vector<StmtPtr> parse_program(const std::string& src);
ExprPtr parse_expr(const std::string& src);

}  // namespace sel2metal
