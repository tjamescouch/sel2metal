#pragma once
#include <initializer_list>
#include <string>
#include <vector>

namespace sel2metal {

struct Token {
  std::string kind;   // NAME NUM STR OP KW NEWLINE EOF
  std::string value;  // normalized ASCII token value
  int line = 1;
  int col = 1;        // 1-based Unicode codepoint column
  int length = 1;     // codepoint length in source
  bool space_before = true;
  bool glued_next = false;

  int end() const { return col + length; }

  bool is_op(std::initializer_list<const char*> vals = {}) const {
    if (kind != "OP") return false;
    if (vals.size() == 0) return true;
    for (const char* v : vals) {
      if (value == v) return true;
    }
    return false;
  }

  bool is_kw(std::initializer_list<const char*> vals = {}) const {
    if (kind != "KW") return false;
    if (vals.size() == 0) return true;
    for (const char* v : vals) {
      if (value == v) return true;
    }
    return false;
  }

  std::string describe() const {
    if (kind == "NEWLINE") return "end of line";
    if (kind == "EOF") return "end of input";
    return "'" + value + "'";
  }
};

std::string format_source_error(const std::string& msg, int line, int col,
                                const std::string& src_line);
std::vector<Token> tokenize(const std::string& src);
std::string greek_to_utf8(const std::string& ascii_name);

}  // namespace sel2metal
