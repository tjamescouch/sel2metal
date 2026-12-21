#include "lexer.hpp"
#include "ast.hpp"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace sel2metal {
namespace {

std::vector<char32_t> utf8_to_u32(const std::string& s) {
  std::vector<char32_t> out;
  out.reserve(s.size());
  size_t i = 0, n = s.size();
  while (i < n) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      out.push_back(c);
      i += 1;
    } else if ((c >> 5) == 0x6 && i + 1 < n) {
      char32_t cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
      out.push_back(cp);
      i += 2;
    } else if ((c >> 4) == 0xE && i + 2 < n) {
      char32_t cp = ((c & 0x0F) << 12) |
                    ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                    (static_cast<unsigned char>(s[i + 2]) & 0x3F);
      out.push_back(cp);
      i += 3;
    } else if ((c >> 3) == 0x1E && i + 3 < n) {
      char32_t cp = ((c & 0x07) << 18) |
                    ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                    ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                    (static_cast<unsigned char>(s[i + 3]) & 0x3F);
      out.push_back(cp);
      i += 4;
    } else {
      out.push_back(c);
      i += 1;
    }
  }
  return out;
}

void append_u32_utf8(std::string& out, char32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

bool is_ascii_alpha(char32_t c) {
  return (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z');
}
bool is_ascii_digit(char32_t c) { return c >= U'0' && c <= U'9'; }
bool is_ident_rest(char32_t c) { return is_ascii_alpha(c) || is_ascii_digit(c) || c == U'_'; }

const std::vector<std::pair<std::string, char32_t>>& greek_table() {
  static const std::vector<std::pair<std::string, char32_t>> kTable = {
      {"alpha", U'α'},   {"beta", U'β'},   {"gamma", U'γ'},   {"delta", U'δ'},
      {"epsilon", U'ε'}, {"zeta", U'ζ'},   {"eta", U'η'},     {"theta", U'θ'},
      {"iota", U'ι'},    {"kappa", U'κ'},  {"mu", U'μ'},      {"nu", U'ν'},
      {"xi", U'ξ'},      {"pi", U'π'},     {"rho", U'ρ'},     {"sigma", U'σ'},
      {"tau", U'τ'},     {"upsilon", U'υ'},{"phi", U'φ'},     {"chi", U'χ'},
      {"psi", U'ψ'},     {"omega", U'ω'},  {"Gamma", U'Γ'},   {"Delta", U'Δ'},
      {"Theta", U'Θ'},   {"Lambda", U'Λ'}, {"Xi", U'Ξ'},      {"Pi", U'Π'},
      {"Phi", U'Φ'},     {"Psi", U'Ψ'},    {"Omega", U'Ω'},
  };
  return kTable;
}

const std::unordered_map<char32_t, std::string>& greek_chars() {
  static const auto kMap = [] {
    std::unordered_map<char32_t, std::string> m;
    for (const auto& [name, cp] : greek_table()) m[cp] = name;
    return m;
  }();
  return kMap;
}

const std::unordered_set<std::string>& keywords() {
  static const std::unordered_set<std::string> kKw = {
      "st", "where", "via", "int", "all", "any", "and", "or", "not"};
  return kKw;
}

const std::unordered_map<std::string, std::string>& word_ops() {
  static const std::unordered_map<std::string, std::string> kWo = {
      {"argmin", "@"}, {"argmax", "@+"}};
  return kWo;
}

const std::unordered_map<std::string, std::string>& bracket_words() {
  static const std::unordered_map<std::string, std::string> kBw = {
      {"min", "_"},     {"max", "^"}, {"softmin", "%"},
      {"softmax", "%-"},{"sum", "+"}, {"prod", "*"}};
  return kBw;
}

const std::unordered_map<char32_t, std::string>& unicode_ops() {
  static const std::unordered_map<char32_t, std::string> kUo = {
      {U'‖', "||"}, {U'λ', "\\"}, {U'≤', "<="}, {U'≥', ">="}, {U'≠', "!="},
      {U'∼', "~"},  {U'→', "->"}, {U'·', "."},  {U'×', "*"},  {U'∇', "'"},
      {U'Σ', "+"},  {U'∑', "+"},  {U'∏', "*"},
  };
  return kUo;
}

const std::unordered_map<char32_t, std::pair<std::string, std::string>>& unicode_words() {
  static const std::unordered_map<char32_t, std::pair<std::string, std::string>> kUw = {
      {U'∀', {"KW", "all"}},   {U'∃', {"KW", "any"}},  {U'∫', {"KW", "int"}},
      {U'𝔼', {"NAME", "E"}},   {U'∞', {"NAME", "inf"}},{U'ℝ', {"NAME", "R"}},
      {U'ℤ', {"NAME", "Z"}},   {U'𝔹', {"NAME", "B"}},
  };
  return kUw;
}

const std::unordered_map<std::string, std::pair<std::string, std::string>>& escapes() {
  static const std::unordered_map<std::string, std::pair<std::string, std::string>> kEsc = {
      {"a", {"KW", "all"}}, {"e", {"KW", "any"}}, {"int", {"KW", "int"}}, {"inf", {"NAME", "inf"}}};
  return kEsc;
}

const std::unordered_set<std::string>& continuation_ops() {
  static const std::unordered_set<std::string> kCo = {
      "+", "-", "*", "/", "^", "**", ".", ">>", "&", "=", "<", "<=", ">", ">=",
      "!=", "..", "->", ",", "(", "[", "~", ":", ";", "\\", "@", "@+", "?"};
  return kCo;
}

const std::unordered_set<std::string>& continuation_kws() {
  static const std::unordered_set<std::string> kCk = {"st", "where", "via", "and", "or", "not"};
  return kCk;
}

bool continues_line(const Token& prev) {
  if (prev.kind == "OP") return continuation_ops().count(prev.value) > 0;
  if (prev.kind == "KW") return continuation_kws().count(prev.value) > 0;
  return false;
}

std::vector<Token> lex_line(const std::string& raw_line, int line_no) {
  const auto cp = utf8_to_u32(raw_line);
  const size_t n = cp.size();
  std::vector<Token> toks;
  size_t i = 0;

  static const char* kMultiOps[] = {"@+", "||", ">>", "**", "..", "<=", ">=", "!=", "->"};
  static const std::string kSingleOps = "@+-*/^_%'.,;:()[]~=<>&?\\";

  while (i < n) {
    char32_t c = cp[i];
    if (c == U' ' || c == U'\t' || c == U'\r') {
      ++i;
      continue;
    }
    if (c == U'-' && i + 1 < n && cp[i + 1] == U'-') {
      break;  // line comment
    }
    int col = static_cast<int>(i) + 1;

    if (c == U'"') {
      size_t j = i + 1;
      std::string buf;
      while (j < n && cp[j] != U'"') {
        if (cp[j] == U'\\' && j + 1 < n) {
          append_u32_utf8(buf, cp[j + 1]);
          j += 2;
        } else {
          append_u32_utf8(buf, cp[j]);
          j += 1;
        }
      }
      if (j >= n) {
        throw SelSyntaxError(format_source_error("string is not closed", line_no, col, raw_line),
                             line_no, col);
      }
      toks.push_back(Token{"STR", std::move(buf), line_no, col, static_cast<int>(j + 1 - i)});
      i = j + 1;
      continue;
    }

    if (is_ascii_digit(c)) {
      size_t j = i;
      while (j < n && is_ascii_digit(cp[j])) ++j;
      if (j + 1 < n && cp[j] == U'.' && is_ascii_digit(cp[j + 1])) {
        j += 1;
        while (j < n && is_ascii_digit(cp[j])) ++j;
      }
      if (j < n && (cp[j] == U'e' || cp[j] == U'E')) {
        size_t k = j + 1;
        if (k < n && (cp[k] == U'+' || cp[k] == U'-')) ++k;
        if (k < n && is_ascii_digit(cp[k])) {
          j = k + 1;
          while (j < n && is_ascii_digit(cp[j])) ++j;
        }
      }
      std::string num;
      for (size_t p = i; p < j; ++p) num.push_back(static_cast<char>(cp[p]));
      toks.push_back(Token{"NUM", std::move(num), line_no, col, static_cast<int>(j - i)});
      i = j;
      continue;
    }

    auto git = greek_chars().find(c);
    if (is_ascii_alpha(c) || git != greek_chars().end()) {
      size_t j = i + 1;
      while (j < n && is_ident_rest(cp[j])) ++j;
      std::string word = (git != greek_chars().end()) ? git->second : std::string(1, static_cast<char>(c));
      for (size_t p = i + 1; p < j; ++p) word.push_back(static_cast<char>(cp[p]));
      int len = static_cast<int>(j - i);
      bool glued_bracket = (j < n && cp[j] == U'[');
      if (keywords().count(word)) {
        toks.push_back(Token{"KW", std::move(word), line_no, col, len});
      } else if (auto wit = word_ops().find(word); wit != word_ops().end()) {
        toks.push_back(Token{"OP", wit->second, line_no, col, len});
      } else if (auto bit = bracket_words().find(word);
                 glued_bracket && bit != bracket_words().end()) {
        toks.push_back(Token{"OP", bit->second, line_no, col, len});
      } else {
        toks.push_back(Token{"NAME", std::move(word), line_no, col, len});
      }
      i = j;
      continue;
    }

    if (c == U'$') {
      size_t j = i + 1;
      while (j < n && is_ascii_alpha(cp[j])) ++j;
      if (j == i + 1) {
        throw SelSyntaxError(
            format_source_error("'$' must be followed by a name, e.g. $theta", line_no, col,
                                raw_line),
            line_no, col);
      }
      std::string esc;
      for (size_t p = i + 1; p < j; ++p) esc.push_back(static_cast<char>(cp[p]));
      auto eit = escapes().find(esc);
      std::string kind = (eit != escapes().end()) ? eit->second.first : "NAME";
      std::string val = (eit != escapes().end()) ? eit->second.second : esc;
      toks.push_back(Token{std::move(kind), std::move(val), line_no, col, static_cast<int>(j - i)});
      i = j;
      continue;
    }

    if (auto uoit = unicode_ops().find(c); uoit != unicode_ops().end()) {
      toks.push_back(Token{"OP", uoit->second, line_no, col, 1});
      ++i;
      continue;
    }
    if (auto uwit = unicode_words().find(c); uwit != unicode_words().end()) {
      toks.push_back(Token{uwit->second.first, uwit->second.second, line_no, col, 1});
      ++i;
      continue;
    }

    bool matched_multi = false;
    for (const char* mop : kMultiOps) {
      size_t mlen = std::char_traits<char>::length(mop);
      if (i + mlen <= n) {
        bool ok = true;
        for (size_t k = 0; k < mlen; ++k) {
          if (cp[i + k] != static_cast<char32_t>(mop[k])) {
            ok = false;
            break;
          }
        }
        if (ok) {
          toks.push_back(Token{"OP", mop, line_no, col, static_cast<int>(mlen)});
          i += mlen;
          matched_multi = true;
          break;
        }
      }
    }
    if (matched_multi) continue;

    if (c < 0x80 && kSingleOps.find(static_cast<char>(c)) != std::string::npos) {
      toks.push_back(Token{"OP", std::string(1, static_cast<char>(c)), line_no, col, 1});
      ++i;
      continue;
    }

    std::string bad;
    append_u32_utf8(bad, c);
    throw SelSyntaxError(
        format_source_error("unexpected character '" + bad + "'", line_no, col, raw_line),
        line_no, col);
  }

  for (size_t k = 0; k < toks.size(); ++k) {
    toks[k].space_before = (k == 0) || (toks[k - 1].end() != toks[k].col);
    toks[k].glued_next = (k + 1 < toks.size()) && (toks[k + 1].col == toks[k].end());
  }
  return toks;
}

}  // namespace

std::string format_source_error(const std::string& msg, int line, int col,
                                const std::string& src_line) {
  std::string caret(static_cast<size_t>(std::max(col - 1, 0)), ' ');
  caret.push_back('^');
  return "line " + std::to_string(line) + ", col " + std::to_string(col) + ": " + msg + "\n    " +
         src_line + "\n    " + caret;
}

std::string greek_to_utf8(const std::string& ascii_name) {
  for (const auto& [name, cp] : greek_table()) {
    if (name == ascii_name) {
      std::string out;
      append_u32_utf8(out, cp);
      return out;
    }
  }
  return "";
}

std::vector<Token> tokenize(const std::string& src) {
  std::vector<std::string> lines;
  size_t start = 0;
  while (true) {
    size_t nl = src.find('\n', start);
    if (nl == std::string::npos) {
      lines.push_back(src.substr(start));
      break;
    }
    lines.push_back(src.substr(start, nl - start));
    start = nl + 1;
  }

  std::vector<Token> out;
  int depth = 0;
  for (size_t idx = 0; idx < lines.size(); ++idx) {
    int line_no = static_cast<int>(idx) + 1;
    const std::string& text = lines[idx];
    auto toks = lex_line(text, line_no);
    if (toks.empty()) continue;
    if (!out.empty()) {
      const Token& prev = out.back();
      bool indented = !text.empty() && (text[0] == ' ' || text[0] == '\t');
      if (!(indented || depth > 0 || continues_line(prev))) {
        out.push_back(Token{"NEWLINE", "\n", prev.line, prev.end(), 0});
      }
    }
    for (auto& t : toks) {
      if (t.is_op({"(", "["})) {
        depth += 1;
      } else if (t.is_op({")", "]"})) {
        depth = std::max(0, depth - 1);
      }
      out.push_back(std::move(t));
    }
  }
  int last_line = static_cast<int>(lines.size());
  int last_col = lines.empty() ? 1 : static_cast<int>(utf8_to_u32(lines.back()).size()) + 1;
  out.push_back(Token{"EOF", "", last_line, last_col, 0});
  return out;
}

}  // namespace sel2metal
