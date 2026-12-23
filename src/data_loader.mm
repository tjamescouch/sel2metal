#include "data_loader.hpp"
#include "ast.hpp"

// Image files are decoded by Apple's ImageIO. A portable build (make
// PORTABLE=1, the default on Linux) compiles this file as plain C++ and has
// everything here but that: text, CSV and paths are standard C++.
#if defined(__APPLE__) && !defined(SEL2METAL_PORTABLE)
#define SEL2METAL_IMAGEIO 1
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#endif

#include <pwd.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace sel2metal {

namespace fs = std::filesystem;

std::string discover_sel_repo() {
  std::vector<fs::path> cands;
  if (const char* env_repo = std::getenv("SEL_REPO")) {
    if (*env_repo) cands.emplace_back(env_repo);
  }
  cands.emplace_back("../selection-calculus/sel");
  cands.emplace_back("../sel");
  if (const char* home = std::getenv("HOME")) {
    if (*home) {
      cands.push_back(fs::path(home) / "dev" / "selection-calculus" / "sel");
      cands.push_back(fs::path(home) / "dev" / "sel");
    }
  }
  if (struct passwd* pw = getpwuid(getuid())) {
    if (pw->pw_dir && *pw->pw_dir) {
      cands.push_back(fs::path(pw->pw_dir) / "dev" / "selection-calculus" / "sel");
    }
  }
  std::error_code ec;
  for (const auto& c : cands) {
    if (fs::exists(c / "examples" / "files", ec)) {
      return fs::weakly_canonical(c, ec).string();
    }
  }
  return "";
}

std::string resolve_data_path(const std::string& base_dir, const std::string& rel_or_abs,
                              const std::string& fallback_dir) {
  if (rel_or_abs.empty()) return rel_or_abs;
  fs::path p(rel_or_abs);
  if (p.is_absolute()) return p.string();
  std::error_code ec;
  if (!base_dir.empty()) {
    fs::path c1 = fs::path(base_dir) / p;
    if (fs::exists(c1, ec)) return c1.string();
  }
  if (!fallback_dir.empty()) {
    fs::path c2 = fs::path(fallback_dir) / p;
    if (fs::exists(c2, ec)) return c2.string();
    fs::path c2p = fs::path(fallback_dir).parent_path() / p;
    if (fs::exists(c2p, ec)) return c2p.string();
  }
  if (const char* env_dd = std::getenv("SEL2METAL_DATA_DIR")) {
    if (*env_dd) {
      fs::path c3 = fs::path(env_dd) / p;
      if (fs::exists(c3, ec)) return c3.string();
    }
  }
  if (!base_dir.empty()) return (fs::path(base_dir) / p).string();
  if (!fallback_dir.empty()) return (fs::path(fallback_dir) / p).string();
  return p.string();
}

namespace {

std::string read_utf8_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    throw RefuseError("no such file: " + path);
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

// Decode UTF-8 string into individual UTF-8 codepoint strings (matching Python `list(str)`)
std::vector<std::string> split_utf8_chars(const std::string& s) {
  std::vector<std::string> out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    size_t len = 1;
    if ((c & 0x80u) == 0) len = 1;
    else if ((c & 0xE0u) == 0xC0u) len = 2;
    else if ((c & 0xF0u) == 0xE0u) len = 3;
    else if ((c & 0xF8u) == 0xF0u) len = 4;
    if (i + len > s.size()) len = 1;
    out.push_back(s.substr(i, len));
    i += len;
  }
  return out;
}

// Word tokenizer matching sel.data._words: `re.findall(r"\w+|[^\w\s]", text)`
std::vector<std::string> split_words(const std::string& s) {
  auto is_word_byte = [](unsigned char c) {
    return std::isalnum(c) || c == '_' || c >= 0x80u;
  };
  std::vector<std::string> out;
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (std::isspace(c)) {
      ++i;
      continue;
    }
    if (is_word_byte(c)) {
      size_t start = i;
      while (i < s.size() && is_word_byte(static_cast<unsigned char>(s[i]))) ++i;
      out.push_back(s.substr(start, i - start));
    } else {
      out.push_back(s.substr(i, 1));
      ++i;
    }
  }
  return out;
}

CorpusData build_corpus_from_tokens(const std::vector<std::string>& toks,
                                    const std::string& level) {
  CorpusData c;
  c.level = level;
  if (level == "char") {
    bool all_single_byte = true;
    for (const auto& t : toks) {
      if (t.size() != 1) {
        all_single_byte = false;
        break;
      }
    }
    if (all_single_byte) {
      bool present[256] = {false};
      for (const auto& t : toks) present[static_cast<unsigned char>(t[0])] = true;
      int lut[256];
      for (int b = 0; b < 256; ++b) {
        if (present[b]) {
          lut[b] = static_cast<int>(c.vocab.size());
          c.vocab.push_back(std::string(1, static_cast<char>(b)));
        } else {
          lut[b] = -1;
        }
      }
      c.ids.resize(toks.size());
      for (size_t i = 0; i < toks.size(); ++i) {
        c.ids[i] = static_cast<int32_t>(lut[static_cast<unsigned char>(toks[i][0])]);
      }
      return c;
    }
  }

  std::set<std::string> uniq(toks.begin(), toks.end());
  c.vocab.assign(uniq.begin(), uniq.end());
  std::unordered_map<std::string, int32_t> idx;
  idx.reserve(c.vocab.size() * 2 + 1);
  for (size_t i = 0; i < c.vocab.size(); ++i) {
    idx[c.vocab[i]] = static_cast<int32_t>(i);
  }
  c.ids.resize(toks.size());
  for (size_t i = 0; i < toks.size(); ++i) {
    c.ids[i] = idx[toks[i]];
  }
  return c;
}

std::vector<std::string> split_csv_line(const std::string& line) {
  std::vector<std::string> cols;
  std::string cur;
  bool in_quotes = false;
  for (size_t i = 0; i < line.size(); ++i) {
    char ch = line[i];
    if (ch == '"') {
      if (in_quotes && i + 1 < line.size() && line[i + 1] == '"') {
        cur.push_back('"');
        ++i;
      } else {
        in_quotes = !in_quotes;
      }
    } else if (ch == ',' && !in_quotes) {
      cols.push_back(cur);
      cur.clear();
    } else if (ch != '\r') {
      cur.push_back(ch);
    }
  }
  cols.push_back(cur);
  for (auto& s : cols) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    s = s.substr(a, b - a);
  }
  return cols;
}

bool try_parse_double(const std::string& s, double& out) {
  if (s.empty()) return false;
  char* endp = nullptr;
  out = std::strtod(s.c_str(), &endp);
  return endp != s.c_str() && *endp == '\0';
}

bool has_image_ext(const fs::path& p) {
  std::string ext = p.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  static const std::set<std::string> exts = {
      ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp",
  };
  return exts.count(ext) > 0;
}

}  // namespace

CorpusData load_text_corpus(const std::string& path, const std::string& level) {
  if (level != "char" && level != "word") {
    throw RefuseError("text(path, level): level must be \"char\" or \"word\"");
  }
  std::string raw = read_utf8_file(path);
  auto toks = (level == "char") ? split_utf8_chars(raw) : split_words(raw);
  return build_corpus_from_tokens(toks, level);
}

CorpusData load_named_corpus(const std::string& name, const std::string& base_dir,
                             const std::string& level, const std::string& fallback_dir) {
  std::vector<fs::path> candidates;
  if (!base_dir.empty()) {
    candidates.push_back(fs::path(base_dir) / (name + ".txt"));
    candidates.push_back(fs::path(base_dir).parent_path() / (name + ".txt"));
  }
  if (!fallback_dir.empty()) {
    candidates.push_back(fs::path(fallback_dir) / (name + ".txt"));
    candidates.push_back(fs::path(fallback_dir).parent_path() / (name + ".txt"));
  }
  if (const char* env_dd = std::getenv("SEL2METAL_DATA_DIR")) {
    if (*env_dd) candidates.push_back(fs::path(env_dd) / (name + ".txt"));
  }
  if (const char* env_cache = std::getenv("SEL_CACHE")) {
    if (*env_cache) candidates.push_back(fs::path(env_cache) / (name + ".txt"));
  }
  if (const char* home = std::getenv("HOME")) {
    if (*home) candidates.push_back(fs::path(home) / ".cache" / "sel" / (name + ".txt"));
  }
  if (struct passwd* pw = getpwuid(getuid())) {
    if (pw->pw_dir && *pw->pw_dir) {
      candidates.push_back(fs::path(pw->pw_dir) / ".cache" / "sel" / (name + ".txt"));
    }
  }

  for (const auto& cand : candidates) {
    std::error_code ec;
    if (fs::exists(cand, ec) && fs::is_regular_file(cand, ec)) {
      return load_text_corpus(cand.string(), level);
    }
  }

  throw RefuseError("corpus(\"" + name + "\"): file '" + name +
                    ".txt' not found in example folder or ~/.cache/sel/");
}

TensorData load_csv_table(const std::string& path) {
  std::string raw = read_utf8_file(path);
  std::istringstream iss(raw);
  std::string line;
  std::vector<std::vector<std::string>> rows;
  while (std::getline(iss, line)) {
    bool blank = std::all_of(line.begin(), line.end(),
                             [](unsigned char c) { return std::isspace(c); });
    if (blank) continue;
    rows.push_back(split_csv_line(line));
  }
  if (rows.size() < 2) {
    throw RefuseError("csv(\"" + path + "\"): expected header and >= 1 data row");
  }
  const size_t C = rows[0].size();
  rows.erase(rows.begin());
  const size_t N = rows.size();
  for (const auto& r : rows) {
    if (r.size() != C) {
      throw RefuseError("csv(\"" + path + "\"): inconsistent column counts across rows");
    }
  }

  TensorData td;
  td.shape = {static_cast<int64_t>(N), static_cast<int64_t>(C)};
  td.values.assign(N * C, 0.0);

  for (size_t c = 0; c < C; ++c) {
    bool all_num = true;
    std::vector<double> col_num(N, 0.0);
    for (size_t r = 0; r < N; ++r) {
      if (!try_parse_double(rows[r][c], col_num[r])) {
        all_num = false;
        break;
      }
    }
    if (all_num) {
      for (size_t r = 0; r < N; ++r) td.values[r * C + c] = col_num[r];
    } else {
      std::set<std::string> cats;
      for (size_t r = 0; r < N; ++r) cats.insert(rows[r][c]);
      std::unordered_map<std::string, double> cmap;
      size_t idx = 0;
      for (const auto& k : cats) cmap[k] = static_cast<double>(idx++);
      for (size_t r = 0; r < N; ++r) td.values[r * C + c] = cmap[rows[r][c]];
    }
  }
  return td;
}

std::pair<TensorData, TensorData> load_images_dataset(const std::string& dir_path,
                                                      int target_w,
                                                      int target_h,
                                                      const std::string& mode) {
  std::error_code ec;
  fs::path root(dir_path);
  if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) {
    throw RefuseError("images(\"" + dir_path + "\"): not a directory");
  }

  std::vector<fs::path> subdirs;
  for (const auto& entry : fs::directory_iterator(root, ec)) {
    if (entry.is_directory(ec)) subdirs.push_back(entry.path());
  }
  std::sort(subdirs.begin(), subdirs.end());

  std::vector<std::pair<int, fs::path>> files;
  if (!subdirs.empty()) {
    for (size_t cls = 0; cls < subdirs.size(); ++cls) {
      std::vector<fs::path> cls_files;
      for (const auto& entry : fs::directory_iterator(subdirs[cls], ec)) {
        if (entry.is_regular_file(ec) && has_image_ext(entry.path())) {
          cls_files.push_back(entry.path());
        }
      }
      std::sort(cls_files.begin(), cls_files.end());
      for (const auto& f : cls_files) files.push_back({static_cast<int>(cls), f});
    }
  } else {
    std::vector<fs::path> root_files;
    for (const auto& entry : fs::directory_iterator(root, ec)) {
      if (entry.is_regular_file(ec) && has_image_ext(entry.path())) {
        root_files.push_back(entry.path());
      }
    }
    std::sort(root_files.begin(), root_files.end());
    for (const auto& f : root_files) files.push_back({0, f});
  }

  if (files.empty()) {
    throw RefuseError("images(\"" + dir_path + "\"): no images found");
  }

#ifndef SEL2METAL_IMAGEIO
  (void)target_w;
  (void)target_h;
  (void)mode;
  throw RefuseError("images(\"" + dir_path + "\"): this build decodes no image files "
                    "(it was made with PORTABLE=1, without Apple's ImageIO)");
#else
  @autoreleasepool {
    std::vector<CGImageRef> cg_imgs;
    cg_imgs.reserve(files.size());
    bool all_monochrome = true;

    auto release_all = [&]() {
      for (CGImageRef im : cg_imgs) {
        if (im) CGImageRelease(im);
      }
      cg_imgs.clear();
    };

    try {
      for (const auto& [label, fpath] : files) {
        (void)label;
        NSString* ns_path = [NSString stringWithUTF8String:fpath.string().c_str()];
        NSURL* url = [NSURL fileURLWithPath:ns_path];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) {
          throw RefuseError("images: failed to open '" + fpath.string() + "'");
        }
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) {
          throw RefuseError("images: failed to decode '" + fpath.string() + "'");
        }
        cg_imgs.push_back(img);
        CGColorSpaceRef cs = CGImageGetColorSpace(img);
        if (!cs || CGColorSpaceGetModel(cs) != kCGColorSpaceModelMonochrome) {
          all_monochrome = false;
        }
      }

      std::string eff_mode = mode;
      if (eff_mode.empty()) {
        eff_mode = all_monochrome ? "gray" : "rgb";
      }
      if (eff_mode != "gray" && eff_mode != "rgb") {
        throw RefuseError("images(path, size, mode): mode must be \"gray\" or \"rgb\"");
      }

      int W = target_w > 0 ? target_w : static_cast<int>(CGImageGetWidth(cg_imgs[0]));
      int H = target_h > 0 ? target_h : static_cast<int>(CGImageGetHeight(cg_imgs[0]));
      const size_t N = cg_imgs.size();

      TensorData x_td;
      TensorData y_td;
      y_td.shape = {static_cast<int64_t>(N)};
      y_td.values.resize(N);

      if (eff_mode == "gray") {
        x_td.shape = {static_cast<int64_t>(N), static_cast<int64_t>(H), static_cast<int64_t>(W)};
        x_td.values.resize(N * static_cast<size_t>(H) * static_cast<size_t>(W), 0.0);
        CGColorSpaceRef gray_cs = CGColorSpaceCreateDeviceGray();
        std::vector<uint8_t> buf(static_cast<size_t>(H) * static_cast<size_t>(W), 0);

        for (size_t i = 0; i < N; ++i) {
          std::fill(buf.begin(), buf.end(), 0);
          CGContextRef ctx = CGBitmapContextCreate(buf.data(), static_cast<size_t>(W),
                                                   static_cast<size_t>(H), 8,
                                                   static_cast<size_t>(W), gray_cs,
                                                   kCGImageAlphaNone);
          if (!ctx) {
            CGColorSpaceRelease(gray_cs);
            throw RefuseError("images: CGBitmapContextCreate (gray) failed");
          }
          CGContextSetInterpolationQuality(ctx, kCGInterpolationMedium);
          CGContextDrawImage(ctx, CGRectMake(0, 0, W, H), cg_imgs[i]);
          CGContextRelease(ctx);

          size_t base = i * static_cast<size_t>(H) * static_cast<size_t>(W);
          for (size_t p = 0; p < buf.size(); ++p) {
            x_td.values[base + p] = static_cast<double>(buf[p]) / 255.0;
          }
          y_td.values[i] = static_cast<double>(files[i].first);
        }
        CGColorSpaceRelease(gray_cs);
      } else {
        x_td.shape = {static_cast<int64_t>(N), static_cast<int64_t>(H), static_cast<int64_t>(W), 3};
        x_td.values.resize(N * static_cast<size_t>(H) * static_cast<size_t>(W) * 3, 0.0);
        CGColorSpaceRef rgb_cs = CGColorSpaceCreateDeviceRGB();
        std::vector<uint8_t> buf(static_cast<size_t>(H) * static_cast<size_t>(W) * 4, 0);
        uint32_t bitmap_info = static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) |
                               static_cast<uint32_t>(kCGBitmapByteOrder32Big);

        for (size_t i = 0; i < N; ++i) {
          std::fill(buf.begin(), buf.end(), 0);
          CGContextRef ctx = CGBitmapContextCreate(
              buf.data(), static_cast<size_t>(W), static_cast<size_t>(H), 8,
              static_cast<size_t>(W) * 4, rgb_cs, bitmap_info);
          if (!ctx) {
            CGColorSpaceRelease(rgb_cs);
            throw RefuseError("images: CGBitmapContextCreate (rgb) failed");
          }
          CGContextSetInterpolationQuality(ctx, kCGInterpolationMedium);
          CGContextDrawImage(ctx, CGRectMake(0, 0, W, H), cg_imgs[i]);
          CGContextRelease(ctx);

          size_t base = i * static_cast<size_t>(H) * static_cast<size_t>(W) * 3;
          size_t npix = static_cast<size_t>(H) * static_cast<size_t>(W);
          for (size_t p = 0; p < npix; ++p) {
            x_td.values[base + p * 3 + 0] = static_cast<double>(buf[p * 4 + 0]) / 255.0;
            x_td.values[base + p * 3 + 1] = static_cast<double>(buf[p * 4 + 1]) / 255.0;
            x_td.values[base + p * 3 + 2] = static_cast<double>(buf[p * 4 + 2]) / 255.0;
          }
          y_td.values[i] = static_cast<double>(files[i].first);
        }
        CGColorSpaceRelease(rgb_cs);
      }

      release_all();
      return {std::move(x_td), std::move(y_td)};
    } catch (...) {
      release_all();
      throw;
    }
  }
#endif
}

}  // namespace sel2metal
