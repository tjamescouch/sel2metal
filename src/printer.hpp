#pragma once
#include "ast.hpp"
#include <string>
#include <vector>

namespace sel2metal {

std::string to_ascii(const std::vector<StmtPtr>& stmts);
std::string to_ascii(const ExprPtr& expr);
std::string to_unicode(const std::vector<StmtPtr>& stmts);
std::string to_unicode(const ExprPtr& expr);

}  // namespace sel2metal
