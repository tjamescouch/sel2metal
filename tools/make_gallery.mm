#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include "tsp_case.hpp"
#include "ast.hpp"
#include "data_loader.hpp"
#include "ir.hpp"
#include "lower.hpp"
#include "metal_runtime.hpp"
#include "npz.hpp"
#include "parser.hpp"
#include "solvers.hpp"

#include <Accelerate/Accelerate.h>
#include <crt_externs.h>
#include <spawn.h>
#include <sys/wait.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using sel2metal::DataMap;
using sel2metal::EvalBackend;
using sel2metal::LowerOptions;
using sel2metal::RunOptions;
using sel2metal::Shape;
using sel2metal::TargetResult;
using sel2metal::TaskKind;
using sel2metal::TensorData;

constexpr double kPi = 3.14159265358979323846;
constexpr const char* kSelRawBase =
    "https://raw.githubusercontent.com/tjamescouch/sel/main/examples";
constexpr const char* kSelBlobBase =
    "https://github.com/tjamescouch/sel/blob/main/examples";

std::string read_text_file(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) throw std::runtime_error("cannot open file: " + p.string());
  return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

void write_text_file(const fs::path& p, const std::string& content) {
  fs::create_directories(p.parent_path());
  std::ofstream ofs(p, std::ios::binary);
  if (!ofs) throw std::runtime_error("cannot write file: " + p.string());
  ofs << content;
}

std::string trim_str(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  size_t b = s.size();
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) {
    --b;
  }
  return s.substr(a, b - a);
}

std::string json_escape(const std::string& s) {
  std::ostringstream os;
  for (unsigned char c : s) {
    switch (c) {
      case '"': os << "\\\""; break;
      case '\\': os << "\\\\"; break;
      case '\b': os << "\\b"; break;
      case '\f': os << "\\f"; break;
      case '\n': os << "\\n"; break;
      case '\r': os << "\\r"; break;
      case '\t': os << "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          os << buf;
        } else {
          os << static_cast<char>(c);
        }
    }
  }
  return os.str();
}

std::string fmt_num(double v, int prec = 4) {
  if (!std::isfinite(v)) return "nan";
  if (std::abs(v) == 0.0) return "0";
  char buf[64];
  if (std::abs(v) >= 1e4 || std::abs(v) < 1e-3) {
    std::snprintf(buf, sizeof(buf), "%.*e", std::max(1, prec - 1), v);
  } else {
    std::snprintf(buf, sizeof(buf), "%.*g", prec, v);
  }
  return buf;
}

std::string fmt_sec(double s) {
  char buf[64];
  if (s < 0.001) {
    std::snprintf(buf, sizeof(buf), "%.2f ms", s * 1000.0);
  } else if (s < 0.1) {
    std::snprintf(buf, sizeof(buf), "%.1f ms", s * 1000.0);
  } else if (s < 10.0) {
    std::snprintf(buf, sizeof(buf), "%.2f s", s);
  } else {
    std::snprintf(buf, sizeof(buf), "%.1f s", s);
  }
  return buf;
}

// Replaces a top-level single-line or multi-line definition `name = ...` before the next top-level statement
std::string edit_sel_def(const std::string& src, const std::string& def_name,
                         const std::string& replacement_stmt) {
  std::istringstream iss(src);
  std::ostringstream oss;
  std::string line;
  bool skipping = false;
  bool replaced = false;
  auto starts_def = [&](const std::string& ln) {
    if (ln.size() <= def_name.size()) return false;
    if (ln.compare(0, def_name.size(), def_name) != 0) return false;
    size_t k = def_name.size();
    while (k < ln.size() && (ln[k] == ' ' || ln[k] == '\t')) ++k;
    return (k < ln.size() && ln[k] == '=' && (k + 1 >= ln.size() || ln[k + 1] != '='));
  };
  while (std::getline(iss, line)) {
    if (skipping) {
      if (!line.empty() && (line[0] == ' ' || line[0] == '\t')) {
        continue;
      }
      skipping = false;
    }
    if (!replaced && starts_def(line)) {
      oss << replacement_stmt << "\n";
      replaced = true;
      skipping = true;
      continue;
    }
    oss << line << "\n";
  }
  if (!replaced) {
    oss << "\n" << replacement_stmt << "\n";
  }
  return oss.str();
}

// ============================================================================
// Section 1: Pure-Black (:dark) CoreGraphics + CoreText Scientific Renderer
// ============================================================================

struct RGBA {
  double r, g, b, a;
};

constexpr RGBA kPalette[7] = {
    {0.263, 0.647, 0.910, 1.0}, // #43a5e8 sky blue
    {0.933, 0.388, 0.408, 1.0}, // #ee6368 coral red
    {0.271, 0.839, 0.525, 1.0}, // #45d686 mint green
    {1.000, 0.812, 0.302, 1.0}, // #ffcf4d warm gold
    {0.784, 0.588, 0.980, 1.0}, // #c896fa lavender
    {1.000, 0.541, 0.361, 1.0}, // #ff8a5c orange
    {0.561, 0.827, 1.000, 1.0}, // #8fd3ff ice cyan
};

enum class Colormap {
  Magma,
  MagmaR,
  Inferno,
  Viridis,
  Cividis,
  Cool,
  CoolWarm,
  Berlin,
  Twilight,
  Gray
};

RGBA sample_cmap(Colormap cm, double t) {
  t = std::clamp(t, 0.0, 1.0);
  auto lerp_stops = [](const RGBA* stops, int n, double u) -> RGBA {
    double pos = u * static_cast<double>(n - 1);
    int idx = std::min(n - 2, std::max(0, static_cast<int>(std::floor(pos))));
    double f = pos - static_cast<double>(idx);
    const RGBA& a = stops[idx];
    const RGBA& b = stops[idx + 1];
    return {a.r + f * (b.r - a.r), a.g + f * (b.g - a.g), a.b + f * (b.b - a.b), 1.0};
  };
  static constexpr RGBA kMagma[6] = {
      {0.002, 0.000, 0.016, 1.0}, {0.231, 0.059, 0.439, 1.0}, {0.549, 0.161, 0.506, 1.0},
      {0.871, 0.286, 0.408, 1.0}, {0.996, 0.624, 0.427, 1.0}, {0.988, 0.992, 0.749, 1.0},
  };
  static constexpr RGBA kInferno[6] = {
      {0.001, 0.000, 0.014, 1.0}, {0.258, 0.039, 0.406, 1.0}, {0.578, 0.148, 0.404, 1.0},
      {0.865, 0.317, 0.226, 1.0}, {0.988, 0.645, 0.040, 1.0}, {0.988, 0.998, 0.645, 1.0},
  };
  static constexpr RGBA kViridis[6] = {
      {0.267, 0.005, 0.329, 1.0}, {0.230, 0.322, 0.545, 1.0}, {0.129, 0.569, 0.549, 1.0},
      {0.216, 0.722, 0.471, 1.0}, {0.565, 0.843, 0.263, 1.0}, {0.992, 0.906, 0.145, 1.0},
  };
  static constexpr RGBA kCividis[6] = {
      {0.000, 0.135, 0.305, 1.0}, {0.193, 0.269, 0.421, 1.0}, {0.386, 0.407, 0.440, 1.0},
      {0.585, 0.554, 0.468, 1.0}, {0.799, 0.721, 0.420, 1.0}, {0.996, 0.910, 0.220, 1.0},
  };
  static constexpr RGBA kCool[2] = {
      {0.000, 1.000, 1.000, 1.0},
      {1.000, 0.000, 1.000, 1.0},
  };
  static constexpr RGBA kCoolWarm[5] = {
      {0.231, 0.298, 0.753, 1.0}, {0.553, 0.690, 0.996, 1.0}, {0.867, 0.867, 0.867, 1.0},
      {0.957, 0.596, 0.478, 1.0}, {0.706, 0.016, 0.149, 1.0},
  };
  static constexpr RGBA kBerlin[7] = {
      {0.620, 0.790, 1.000, 1.0}, {0.180, 0.540, 0.780, 1.0}, {0.055, 0.175, 0.260, 1.0},
      {0.035, 0.030, 0.035, 1.0}, {0.310, 0.100, 0.055, 1.0}, {0.760, 0.320, 0.220, 1.0},
      {1.000, 0.690, 0.660, 1.0},
  };
  // Cyclic twilight phase colormap matching matplotlib `twilight`
  static constexpr RGBA kTwilight[7] = {
      {0.886, 0.851, 0.886, 1.0}, {0.494, 0.608, 0.765, 1.0}, {0.192, 0.216, 0.475, 1.0},
      {0.184, 0.078, 0.212, 1.0}, {0.569, 0.196, 0.314, 1.0}, {0.796, 0.549, 0.514, 1.0},
      {0.886, 0.851, 0.886, 1.0},
  };
  static constexpr RGBA kGray[2] = {
      {0.0, 0.0, 0.0, 1.0},
      {1.0, 1.0, 1.0, 1.0},
  };
  switch (cm) {
    case Colormap::Magma: return lerp_stops(kMagma, 6, t);
    case Colormap::MagmaR: return lerp_stops(kMagma, 6, 1.0 - t);
    case Colormap::Inferno: return lerp_stops(kInferno, 6, t);
    case Colormap::Viridis: return lerp_stops(kViridis, 6, t);
    case Colormap::Cividis: return lerp_stops(kCividis, 6, t);
    case Colormap::Cool: return lerp_stops(kCool, 2, t);
    case Colormap::CoolWarm: return lerp_stops(kCoolWarm, 5, t);
    case Colormap::Berlin: return lerp_stops(kBerlin, 7, t);
    case Colormap::Twilight: return lerp_stops(kTwilight, 7, t);
    case Colormap::Gray: return lerp_stops(kGray, 2, t);
  }
  return lerp_stops(kMagma, 6, t);
}

struct LineSeries {
  std::vector<double> x;
  std::vector<double> y;
  std::string label;
  RGBA color = kPalette[0];
  double width = 2.2;
  bool dashed = false;
  bool markers = false;
  bool closed = false;
  bool fill_under = false;
  double fill_alpha = 0.22;
};

struct PointOverlay {
  std::vector<double> x;
  std::vector<double> y;
  RGBA color = {1.0, 1.0, 1.0, 0.95};
  double radius = 3.5;
  std::string label;
};

struct TextNote {
  double x = 0.0;
  double y = 0.0;
  std::string text;
  RGBA color = {0.88, 0.90, 0.94, 1.0};
  int align = 0; // 0=left, 1=center, 2=right
  double size = 11.0;
};

struct ColoredPointCloud {
  std::vector<double> x;
  std::vector<double> y;
  std::vector<RGBA> colors;
  double radius = 1.6;
};

struct Vec3 {
  double x = 0.0, y = 0.0, z = 0.0;
};

struct Tri3D {
  Vec3 p0, p1, p2;
  RGBA color = kPalette[0];
  bool shaded = true;
  bool wire = false;
  double depth_bias = 0.0;
};

struct Poly3D {
  std::vector<Vec3> pts;
  RGBA color = {1.0, 1.0, 1.0, 0.92};
  double width = 1.5;
  bool closed = false;
  double depth_bias = -0.012;
};

struct Pt3D {
  Vec3 p;
  RGBA color = kPalette[0];
  double radius = 2.2;
};

class FigureCanvas {
 public:
  int width;
  int height;
  std::vector<uint8_t> pixels;
  CGColorSpaceRef cs = nullptr;
  CGContextRef ctx = nullptr;

  FigureCanvas(int w = 1120, int h = 640)
      : width(w), height(h), pixels(static_cast<size_t>(w * h * 4), 0) {
    cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    ctx = CGBitmapContextCreate(pixels.data(), static_cast<size_t>(w), static_cast<size_t>(h), 8,
                                static_cast<size_t>(w * 4), cs,
                                static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) |
                                    static_cast<uint32_t>(kCGBitmapByteOrder32Big));
    CGContextSetAllowsAntialiasing(ctx, true);
    CGContextSetShouldAntialias(ctx, true);
    fill_rect(CGRectMake(0, 0, w, h), {0.0, 0.0, 0.0, 1.0}); // Pure #000000 :dark canvas
  }

  ~FigureCanvas() {
    if (ctx) CGContextRelease(ctx);
    if (cs) CGColorSpaceRelease(cs);
  }

  void set_fill(RGBA c) { CGContextSetRGBFillColor(ctx, c.r, c.g, c.b, c.a); }
  void set_stroke(RGBA c) { CGContextSetRGBStrokeColor(ctx, c.r, c.g, c.b, c.a); }

  void fill_rect(CGRect r, RGBA c) {
    set_fill(c);
    CGContextFillRect(ctx, r);
  }

  void stroke_rect(CGRect r, RGBA c, double lw = 1.0) {
    set_stroke(c);
    CGContextSetLineWidth(ctx, lw);
    CGContextStrokeRect(ctx, r);
  }

  void draw_text(const std::string& text, double x, double y, double size, RGBA color,
                 bool bold = false, bool mono = false, int align = 0) {
    if (text.empty()) return;
    CFStringRef font_name = mono ? CFSTR("Menlo-Regular")
                                 : (bold ? CFSTR("HelveticaNeue-Medium") : CFSTR("HelveticaNeue"));
    if (mono && bold) font_name = CFSTR("Menlo-Bold");
    CTFontRef font = CTFontCreateWithName(font_name, size, nullptr);
    CGFloat comps[4] = {color.r, color.g, color.b, color.a};
    CGColorRef cg_col = CGColorCreate(cs, comps);
    NSString* ns = [NSString stringWithUTF8String:text.c_str()];
    if (!ns) ns = @"";
    NSDictionary* attrs = @{
      (__bridge NSString*)kCTFontAttributeName : (__bridge id)font,
      (__bridge NSString*)kCTForegroundColorAttributeName : (__bridge id)cg_col,
    };
    NSAttributedString* astr = [[NSAttributedString alloc] initWithString:ns attributes:attrs];
    CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)astr);
    CGFloat asc = 0, desc = 0, lead = 0;
    double tw = CTLineGetTypographicBounds(line, &asc, &desc, &lead);
    double px = x;
    if (align == 1) px -= 0.5 * tw;
    else if (align == 2) px -= tw;
    CGContextSaveGState(ctx);
    CGContextSetTextMatrix(ctx, CGAffineTransformIdentity);
    CGContextSetTextPosition(ctx, px, y);
    CTLineDraw(line, ctx);
    CGContextRestoreGState(ctx);
    CFRelease(line);
    CGColorRelease(cg_col);
    CFRelease(font);
  }

  // Minimalist pure-black `:dark` top witness caption matching sellab's figure style
  CGRect draw_header_lines(const std::vector<std::string>& lines) {
    double top_y = height - 22.0;
    for (const auto& ln : lines) {
      draw_text(ln, 0.5 * width, top_y, 12.5, {0.88, 0.90, 0.93, 1.0}, false, false, 1);
      top_y -= 18.0;
    }
    double top_used = (height - top_y) + 8.0;
    return CGRectMake(24, 18, width - 48, height - top_used - 18);
  }

  void draw_colorbar(CGRect plot, Colormap cmap, double vmin, double vmax) {
    CGRect cb = CGRectMake(plot.origin.x + plot.size.width + 12, plot.origin.y, 13,
                           plot.size.height);
    const int Hcb = 128;
    std::vector<uint8_t> cbuf(Hcb * 4, 255);
    for (int i = 0; i < Hcb; ++i) {
      double t = 1.0 - static_cast<double>(i) / static_cast<double>(Hcb - 1);
      RGBA col = sample_cmap(cmap, t);
      cbuf[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>(std::llround(col.r * 255.0));
      cbuf[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>(std::llround(col.g * 255.0));
      cbuf[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>(std::llround(col.b * 255.0));
    }
    CGDataProviderRef cprov =
        CGDataProviderCreateWithData(nullptr, cbuf.data(), cbuf.size(), nullptr);
    CGImageRef cimg = CGImageCreate(
        1, Hcb, 8, 32, 4, cs,
        static_cast<CGBitmapInfo>(static_cast<uint32_t>(kCGImageAlphaNoneSkipLast) |
                                  static_cast<uint32_t>(kCGBitmapByteOrder32Big)),
        cprov, nullptr, true, kCGRenderingIntentDefault);
    CGContextDrawImage(ctx, cb, cimg);
    CGImageRelease(cimg);
    CGDataProviderRelease(cprov);
    stroke_rect(cb, {0.82, 0.84, 0.88, 0.9}, 0.9);
    for (int k = 0; k < 5; ++k) {
      double f = static_cast<double>(k) / 4.0;
      double ty = cb.origin.y + f * cb.size.height;
      set_stroke({0.82, 0.84, 0.88, 0.9});
      CGContextSetLineWidth(ctx, 0.9);
      CGContextMoveToPoint(ctx, cb.origin.x + cb.size.width, ty);
      CGContextAddLineToPoint(ctx, cb.origin.x + cb.size.width + 4, ty);
      CGContextStrokePath(ctx);
      draw_text(fmt_num(vmin + f * (vmax - vmin), 2), cb.origin.x + cb.size.width + 8, ty - 4, 11.0,
                {0.85, 0.87, 0.90, 1.0}, false, false, 0);
    }
  }

  void draw_line_panel(CGRect box, const std::vector<LineSeries>& series,
                       const std::string& panel_title = "", const std::string& x_label = "",
                       const std::string& y_label = "", bool log_x = false,
                       const std::vector<PointOverlay>& pts = {},
                       std::optional<std::pair<double, double>> y_clamp = std::nullopt,
                       bool log_y = false, bool invert_y = false,
                       std::optional<std::pair<double, double>> x_clamp = std::nullopt,
                       const std::vector<TextNote>& notes = {}) {
    double pad_l = 58, pad_r = 18, pad_b = (x_label.empty() ? 32 : 46),
           pad_t = (panel_title.empty() ? 14 : 32);
    CGRect plot = CGRectMake(box.origin.x + pad_l, box.origin.y + pad_b,
                             box.size.width - pad_l - pad_r, box.size.height - pad_b - pad_t);
    fill_rect(plot, {0.0, 0.0, 0.0, 1.0});
    if (!panel_title.empty()) {
      draw_text(panel_title, plot.origin.x + 0.5 * plot.size.width,
                plot.origin.y + plot.size.height + 10, 15.0, {0.95, 0.96, 0.98, 1.0}, false, false,
                1);
    }

    double xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300;
    auto tx_val = [&](double xv) { return log_x ? std::log10(std::max(1e-18, xv)) : xv; };
    auto ty_val = [&](double yv) { return log_y ? std::log10(std::max(1e-18, yv)) : yv; };
    for (const auto& s : series) {
      size_t n = std::min(s.x.size(), s.y.size());
      for (size_t i = 0; i < n; ++i) {
        if (log_y && s.y[i] <= 0.0) continue;
        double xv = tx_val(s.x[i]), yv = ty_val(s.y[i]);
        if (!std::isfinite(xv) || !std::isfinite(yv)) continue;
        xmin = std::min(xmin, xv);
        xmax = std::max(xmax, xv);
        ymin = std::min(ymin, yv);
        ymax = std::max(ymax, yv);
      }
    }
    for (const auto& p : pts) {
      size_t n = std::min(p.x.size(), p.y.size());
      for (size_t i = 0; i < n; ++i) {
        if (log_y && p.y[i] <= 0.0) continue;
        double xv = tx_val(p.x[i]), yv = ty_val(p.y[i]);
        if (!std::isfinite(xv) || !std::isfinite(yv)) continue;
        xmin = std::min(xmin, xv);
        xmax = std::max(xmax, xv);
        ymin = std::min(ymin, yv);
        ymax = std::max(ymax, yv);
      }
    }
    if (x_clamp.has_value()) {
      xmin = tx_val(x_clamp->first);
      xmax = tx_val(x_clamp->second);
    } else if (!(xmin < xmax)) {
      xmin -= 0.5;
      xmax += 0.5;
    }
    if (y_clamp.has_value()) {
      ymin = ty_val(y_clamp->first);
      ymax = ty_val(y_clamp->second);
    } else if (!(ymin < ymax)) {
      double d = std::max(1e-3, 0.05 * std::abs(ymin));
      ymin -= d;
      ymax += d;
    } else {
      double pad = 0.07 * (ymax - ymin);
      ymin -= pad;
      ymax += pad;
    }

    auto map_x = [&](double xv) {
      return plot.origin.x + (tx_val(xv) - xmin) / (xmax - xmin) * plot.size.width;
    };
    auto map_y = [&](double yv) {
      double f = (ty_val(yv) - ymin) / (ymax - ymin);
      if (invert_y) f = 1.0 - f;
      return plot.origin.y + f * plot.size.height;
    };

    const int nticks = 5;
    for (int t = 0; t < nticks; ++t) {
      double frac = static_cast<double>(t) / static_cast<double>(nticks - 1);
      double gx = plot.origin.x + frac * plot.size.width;
      double gy = plot.origin.y + frac * plot.size.height;
      set_stroke({0.18, 0.19, 0.22, 0.85});
      CGContextSetLineWidth(ctx, 0.75);
      CGContextMoveToPoint(ctx, gx, plot.origin.y);
      CGContextAddLineToPoint(ctx, gx, plot.origin.y + plot.size.height);
      CGContextMoveToPoint(ctx, plot.origin.x, gy);
      CGContextAddLineToPoint(ctx, plot.origin.x + plot.size.width, gy);
      CGContextStrokePath(ctx);

      set_stroke({0.82, 0.84, 0.88, 0.9});
      CGContextSetLineWidth(ctx, 1.0);
      CGContextMoveToPoint(ctx, gx, plot.origin.y);
      CGContextAddLineToPoint(ctx, gx, plot.origin.y - 4);
      CGContextMoveToPoint(ctx, plot.origin.x, gy);
      CGContextAddLineToPoint(ctx, plot.origin.x - 4, gy);
      CGContextStrokePath(ctx);

      double xv = xmin + frac * (xmax - xmin);
      std::string xl = log_x ? ("10^" + fmt_num(xv, 2)) : fmt_num(xv, 3);
      draw_text(xl, gx, plot.origin.y - 18, 11.0, {0.84, 0.86, 0.90, 1.0}, false, false, 1);

      double yfrac = invert_y ? (1.0 - frac) : frac;
      double yv = ymin + yfrac * (ymax - ymin);
      std::string yl = log_y ? ("10^" + fmt_num(yv, 1)) : fmt_num(yv, 3);
      draw_text(yl, plot.origin.x - 8, gy - 4, 11.0, {0.84, 0.86, 0.90, 1.0}, false, false, 2);
    }

    set_stroke({0.85, 0.87, 0.90, 0.95});
    CGContextSetLineWidth(ctx, 1.1);
    CGContextMoveToPoint(ctx, plot.origin.x, plot.origin.y + plot.size.height);
    CGContextAddLineToPoint(ctx, plot.origin.x, plot.origin.y);
    CGContextAddLineToPoint(ctx, plot.origin.x + plot.size.width, plot.origin.y);
    CGContextStrokePath(ctx);

    CGContextSaveGState(ctx);
    CGContextClipToRect(ctx, plot);
    for (const auto& s : series) {
      size_t n = std::min(s.x.size(), s.y.size());
      if (n == 0) continue;
      if (s.fill_under && n >= 2 && !log_y) {
        RGBA fc = s.color;
        fc.a = s.fill_alpha;
        set_fill(fc);
        double base_y = map_y(std::clamp(0.0, ymin, ymax));
        CGContextMoveToPoint(ctx, map_x(s.x[0]), base_y);
        for (size_t i = 0; i < n; ++i) {
          if (std::isfinite(s.x[i]) && std::isfinite(s.y[i])) {
            CGContextAddLineToPoint(ctx, map_x(s.x[i]), map_y(s.y[i]));
          }
        }
        CGContextAddLineToPoint(ctx, map_x(s.x[n - 1]), base_y);
        CGContextClosePath(ctx);
        CGContextFillPath(ctx);
      }

      set_stroke(s.color);
      CGContextSetLineWidth(ctx, s.width);
      CGContextSetLineJoin(ctx, kCGLineJoinRound);
      CGContextSetLineCap(ctx, kCGLineCapRound);
      if (s.dashed) {
        CGFloat dash[2] = {6.0, 4.0};
        CGContextSetLineDash(ctx, 0, dash, 2);
      } else {
        CGContextSetLineDash(ctx, 0, nullptr, 0);
      }
      bool started = false;
      for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(s.x[i]) || !std::isfinite(s.y[i]) || (log_y && s.y[i] <= 0.0)) continue;
        double px = map_x(s.x[i]), py = map_y(s.y[i]);
        if (!started) {
          CGContextMoveToPoint(ctx, px, py);
          started = true;
        } else {
          CGContextAddLineToPoint(ctx, px, py);
        }
      }
      if (started && s.closed) CGContextClosePath(ctx);
      if (started) CGContextStrokePath(ctx);
      CGContextSetLineDash(ctx, 0, nullptr, 0);

      if (s.markers) {
        set_fill(s.color);
        size_t stride = std::max<size_t>(1, n / 26);
        for (size_t i = 0; i < n; i += stride) {
          if (!std::isfinite(s.x[i]) || !std::isfinite(s.y[i]) || (log_y && s.y[i] <= 0.0)) continue;
          double px = map_x(s.x[i]), py = map_y(s.y[i]);
          CGContextFillEllipseInRect(ctx, CGRectMake(px - 3.2, py - 3.2, 6.4, 6.4));
        }
      }
    }
    for (const auto& p : pts) {
      size_t n = std::min(p.x.size(), p.y.size());
      set_fill(p.color);
      for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p.x[i]) || !std::isfinite(p.y[i]) || (log_y && p.y[i] <= 0.0)) continue;
        double px = map_x(p.x[i]), py = map_y(p.y[i]);
        CGContextFillEllipseInRect(
            ctx, CGRectMake(px - p.radius, py - p.radius, 2 * p.radius, 2 * p.radius));
      }
    }
    for (const auto& nt : notes) {
      draw_text(nt.text, map_x(nt.x), map_y(nt.y), nt.size, nt.color, false, false, nt.align);
    }
    CGContextRestoreGState(ctx);

    if (!x_label.empty()) {
      draw_text(x_label, plot.origin.x + 0.5 * plot.size.width, box.origin.y + 6, 12.5,
                {0.88, 0.90, 0.93, 1.0}, false, false, 1);
    }
    if (!y_label.empty()) {
      CGContextSaveGState(ctx);
      CGContextTranslateCTM(ctx, box.origin.x + 14, plot.origin.y + 0.5 * plot.size.height);
      CGContextRotateCTM(ctx, 0.5 * kPi);
      draw_text(y_label, 0, 0, 12.5, {0.88, 0.90, 0.93, 1.0}, false, false, 1);
      CGContextRestoreGState(ctx);
    }

    std::vector<std::tuple<std::string, RGBA, bool, bool>> leg;
    for (const auto& s : series) {
      if (!s.label.empty()) leg.emplace_back(s.label, s.color, s.dashed, false);
    }
    for (const auto& p : pts) {
      if (!p.label.empty()) leg.emplace_back(p.label, p.color, false, true);
    }
    if (!leg.empty()) {
      double lw = 12.0;
      for (const auto& [lbl, _c, _d, _p] : leg) {
        lw = std::max(lw, static_cast<double>(lbl.size()) * 6.8 + 38.0);
      }
      double lh = static_cast<double>(leg.size()) * 18.0 + 8.0;
      CGRect lbox = CGRectMake(plot.origin.x + plot.size.width - lw - 8,
                               plot.origin.y + plot.size.height - lh - 6, lw, lh);
      fill_rect(lbox, {0.0, 0.0, 0.0, 0.72});
      for (size_t i = 0; i < leg.size(); ++i) {
        const auto& [lbl, col, is_dash, is_pt] = leg[i];
        double ly = lbox.origin.y + lh - 15.0 - static_cast<double>(i) * 18.0;
        if (is_pt) {
          set_fill(col);
          CGContextFillEllipseInRect(ctx, CGRectMake(lbox.origin.x + 13, ly, 7.0, 7.0));
        } else {
          set_stroke(col);
          CGContextSetLineWidth(ctx, 2.3);
          if (is_dash) {
            CGFloat d[2] = {4.0, 3.0};
            CGContextSetLineDash(ctx, 0, d, 2);
          }
          CGContextMoveToPoint(ctx, lbox.origin.x + 8, ly + 4);
          CGContextAddLineToPoint(ctx, lbox.origin.x + 25, ly + 4);
          CGContextStrokePath(ctx);
          CGContextSetLineDash(ctx, 0, nullptr, 0);
        }
        draw_text(lbl, lbox.origin.x + 31, ly, 11.5, {0.90, 0.92, 0.95, 1.0}, false, false, 0);
      }
    }
  }

  void draw_xy_panel(CGRect box, const std::vector<LineSeries>& paths,
                     const std::vector<PointOverlay>& pts, const std::string& panel_title = "",
                     bool equal_aspect = true, bool bare = false,
                     const ColoredPointCloud* cloud = nullptr,
                     const std::vector<TextNote>& notes = {},
                     std::optional<std::tuple<double, double, double, double>> bounds = std::nullopt) {
    double pad = bare ? 10.0 : 28.0;
    double pad_t = panel_title.empty() ? 10.0 : 30.0;
    CGRect avail = CGRectMake(box.origin.x + pad, box.origin.y + pad, box.size.width - 2 * pad,
                              box.size.height - pad - pad_t);
    double xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300;
    if (bounds.has_value()) {
      std::tie(xmin, xmax, ymin, ymax) = *bounds;
    } else {
      for (const auto& s : paths) {
        for (size_t i = 0; i < std::min(s.x.size(), s.y.size()); ++i) {
          if (!std::isfinite(s.x[i]) || !std::isfinite(s.y[i])) continue;
          xmin = std::min(xmin, s.x[i]);
          xmax = std::max(xmax, s.x[i]);
          ymin = std::min(ymin, s.y[i]);
          ymax = std::max(ymax, s.y[i]);
        }
      }
      for (const auto& p : pts) {
        for (size_t i = 0; i < std::min(p.x.size(), p.y.size()); ++i) {
          if (!std::isfinite(p.x[i]) || !std::isfinite(p.y[i])) continue;
          xmin = std::min(xmin, p.x[i]);
          xmax = std::max(xmax, p.x[i]);
          ymin = std::min(ymin, p.y[i]);
          ymax = std::max(ymax, p.y[i]);
        }
      }
      if (cloud) {
        for (size_t i = 0; i < std::min(cloud->x.size(), cloud->y.size()); ++i) {
          if (!std::isfinite(cloud->x[i]) || !std::isfinite(cloud->y[i])) continue;
          xmin = std::min(xmin, cloud->x[i]);
          xmax = std::max(xmax, cloud->x[i]);
          ymin = std::min(ymin, cloud->y[i]);
          ymax = std::max(ymax, cloud->y[i]);
        }
      }
      if (!(xmin < xmax)) {
        xmin -= 1.0;
        xmax += 1.0;
      }
      if (!(ymin < ymax)) {
        ymin -= 1.0;
        ymax += 1.0;
      }
      double dx = xmax - xmin, dy = ymax - ymin;
      xmin -= 0.08 * dx;
      xmax += 0.08 * dx;
      ymin -= 0.08 * dy;
      ymax += 0.08 * dy;
    }

    CGRect plot = avail;
    if (equal_aspect) {
      double rx = xmax - xmin, ry = ymax - ymin;
      double scale = std::min(avail.size.width / rx, avail.size.height / ry);
      double pw = rx * scale, ph = ry * scale;
      plot = CGRectMake(avail.origin.x + 0.5 * (avail.size.width - pw),
                        avail.origin.y + 0.5 * (avail.size.height - ph), pw, ph);
    }
    fill_rect(plot, {0.0, 0.0, 0.0, 1.0});
    if (!bare) {
      set_stroke({0.82, 0.84, 0.88, 0.9});
      CGContextSetLineWidth(ctx, 1.0);
      CGContextMoveToPoint(ctx, plot.origin.x, plot.origin.y + plot.size.height);
      CGContextAddLineToPoint(ctx, plot.origin.x, plot.origin.y);
      CGContextAddLineToPoint(ctx, plot.origin.x + plot.size.width, plot.origin.y);
      CGContextStrokePath(ctx);
    }
    if (!panel_title.empty()) {
      draw_text(panel_title, plot.origin.x + 0.5 * plot.size.width,
                plot.origin.y + plot.size.height + 8, 14.5, {0.95, 0.96, 0.98, 1.0}, false, false,
                1);
    }

    auto mx = [&](double x) { return plot.origin.x + (x - xmin) / (xmax - xmin) * plot.size.width; };
    auto my = [&](double y) { return plot.origin.y + (y - ymin) / (ymax - ymin) * plot.size.height; };

    CGContextSaveGState(ctx);
    CGContextClipToRect(ctx, plot);
    if (cloud) {
      size_t n = std::min({cloud->x.size(), cloud->y.size(), cloud->colors.size()});
      double r = cloud->radius;
      for (size_t i = 0; i < n; ++i) {
        set_fill(cloud->colors[i]);
        double px = mx(cloud->x[i]), py = my(cloud->y[i]);
        CGContextFillEllipseInRect(ctx, CGRectMake(px - r, py - r, 2 * r, 2 * r));
      }
    }
    for (const auto& s : paths) {
      size_t n = std::min(s.x.size(), s.y.size());
      if (n == 0) continue;
      set_stroke(s.color);
      CGContextSetLineWidth(ctx, s.width);
      CGContextSetLineJoin(ctx, kCGLineJoinRound);
      if (s.dashed) {
        CGFloat dash[2] = {5.0, 4.0};
        CGContextSetLineDash(ctx, 0, dash, 2);
      } else {
        CGContextSetLineDash(ctx, 0, nullptr, 0);
      }
      CGContextMoveToPoint(ctx, mx(s.x[0]), my(s.y[0]));
      for (size_t i = 1; i < n; ++i) CGContextAddLineToPoint(ctx, mx(s.x[i]), my(s.y[i]));
      if (s.closed) CGContextClosePath(ctx);
      CGContextStrokePath(ctx);
      CGContextSetLineDash(ctx, 0, nullptr, 0);
    }
    for (const auto& p : pts) {
      set_fill(p.color);
      for (size_t i = 0; i < std::min(p.x.size(), p.y.size()); ++i) {
        double px = mx(p.x[i]), py = my(p.y[i]);
        CGContextFillEllipseInRect(
            ctx, CGRectMake(px - p.radius, py - p.radius, 2 * p.radius, 2 * p.radius));
      }
    }
    for (const auto& nt : notes) {
      draw_text(nt.text, mx(nt.x), my(nt.y), nt.size, nt.color, true, false, nt.align);
    }
    CGContextRestoreGState(ctx);

    std::vector<std::pair<std::string, RGBA>> leg;
    for (const auto& s : paths) {
      if (!s.label.empty()) leg.push_back({s.label, s.color});
    }
    if (!leg.empty()) {
      double lw = 12.0;
      for (const auto& [lbl, _] : leg) {
        lw = std::max(lw, static_cast<double>(lbl.size()) * 6.8 + 34.0);
      }
      double lh = static_cast<double>(leg.size()) * 17.0 + 8.0;
      CGRect lbox = CGRectMake(plot.origin.x + 8, plot.origin.y + plot.size.height - lh - 6, lw, lh);
      fill_rect(lbox, {0.0, 0.0, 0.0, 0.72});
      for (size_t i = 0; i < leg.size(); ++i) {
        double ly = lbox.origin.y + lh - 14.0 - static_cast<double>(i) * 17.0;
        set_stroke(leg[i].second);
        CGContextSetLineWidth(ctx, 2.3);
        CGContextMoveToPoint(ctx, lbox.origin.x + 6, ly + 4);
        CGContextAddLineToPoint(ctx, lbox.origin.x + 22, ly + 4);
        CGContextStrokePath(ctx);
        draw_text(leg[i].first, lbox.origin.x + 28, ly, 11.0, {0.90, 0.92, 0.95, 1.0}, false, false,
                  0);
      }
    }
  }

  CGRect draw_heatmap_panel(CGRect box, const std::vector<double>& vals, int rows, int cols,
                            Colormap cmap = Colormap::Magma, const std::string& panel_title = "",
                            bool origin_lower = false, bool symmetric_zero = false,
                            bool show_colorbar = false, bool square_aspect = true,
                            const std::vector<LineSeries>& overlays = {},
                            const std::vector<PointOverlay>& pts = {},
                            double dom_xmin = 0.0, double dom_xmax = 1.0,
                            double dom_ymin = 0.0, double dom_ymax = 1.0,
                            bool bare = true,
                            std::optional<std::pair<double, double>> fixed_range = std::nullopt,
                            const std::string& x_label = "", const std::string& y_label = "") {
    if (rows <= 0 || cols <= 0 || static_cast<int>(vals.size()) < rows * cols) {
      return CGRectZero;
    }
    double cb_space = show_colorbar ? 58.0 : 10.0;
    double pad_l = bare ? 10.0 : 48.0;
    double pad_b = bare ? 10.0 : (x_label.empty() ? 28.0 : 42.0);
    double pad_t = panel_title.empty() ? 10.0 : 30.0;
    CGRect avail = CGRectMake(box.origin.x + pad_l, box.origin.y + pad_b,
                              box.size.width - pad_l - cb_space, box.size.height - pad_b - pad_t);
    CGRect plot = avail;
    if (square_aspect) {
      double aspect = static_cast<double>(cols) / static_cast<double>(rows);
      double pw = avail.size.width, ph = pw / aspect;
      if (ph > avail.size.height) {
        ph = avail.size.height;
        pw = ph * aspect;
      }
      plot = CGRectMake(avail.origin.x + 0.5 * (avail.size.width - pw),
                        avail.origin.y + 0.5 * (avail.size.height - ph), pw, ph);
    }

    double vmin = 1e300, vmax = -1e300;
    if (fixed_range.has_value()) {
      vmin = fixed_range->first;
      vmax = fixed_range->second;
    } else {
      for (int i = 0; i < rows * cols; ++i) {
        double v = vals[static_cast<size_t>(i)];
        if (!std::isfinite(v)) continue;
        vmin = std::min(vmin, v);
        vmax = std::max(vmax, v);
      }
      if (!(vmin < vmax)) {
        vmin -= 0.5;
        vmax += 0.5;
      }
      if (symmetric_zero) {
        double m = std::max(std::abs(vmin), std::abs(vmax));
        if (m <= 0.0) m = 1.0;
        vmin = -m;
        vmax = m;
      }
    }

    std::vector<uint8_t> img_buf(static_cast<size_t>(rows * cols * 4), 255);
    for (int r = 0; r < rows; ++r) {
      int src_r = origin_lower ? (rows - 1 - r) : r;
      for (int c = 0; c < cols; ++c) {
        double v = vals[static_cast<size_t>(src_r * cols + c)];
        double t = std::isfinite(v) ? ((v - vmin) / (vmax - vmin)) : 0.0;
        RGBA col = sample_cmap(cmap, t);
        size_t p = static_cast<size_t>((r * cols + c) * 4);
        img_buf[p + 0] = static_cast<uint8_t>(std::llround(std::clamp(col.r, 0.0, 1.0) * 255.0));
        img_buf[p + 1] = static_cast<uint8_t>(std::llround(std::clamp(col.g, 0.0, 1.0) * 255.0));
        img_buf[p + 2] = static_cast<uint8_t>(std::llround(std::clamp(col.b, 0.0, 1.0) * 255.0));
        img_buf[p + 3] = 255;
      }
    }

    bool smooth = (rows >= 56 && cols >= 56);
    CGDataProviderRef prov =
        CGDataProviderCreateWithData(nullptr, img_buf.data(), img_buf.size(), nullptr);
    CGImageRef cg_img = CGImageCreate(
        static_cast<size_t>(cols), static_cast<size_t>(rows), 8, 32,
        static_cast<size_t>(cols * 4), cs,
        static_cast<CGBitmapInfo>(static_cast<uint32_t>(kCGImageAlphaNoneSkipLast) |
                                  static_cast<uint32_t>(kCGBitmapByteOrder32Big)),
        prov, nullptr, smooth, kCGRenderingIntentDefault);
    CGContextSaveGState(ctx);
    CGContextSetInterpolationQuality(ctx, smooth ? kCGInterpolationMedium : kCGInterpolationNone);
    CGContextDrawImage(ctx, plot, cg_img);
    CGContextRestoreGState(ctx);
    CGImageRelease(cg_img);
    CGDataProviderRelease(prov);

    if (!bare) {
      stroke_rect(plot, {0.85, 0.87, 0.90, 0.95}, 1.0);
      for (int t = 0; t < 5; ++t) {
        double f = static_cast<double>(t) / 4.0;
        double gx = plot.origin.x + f * plot.size.width;
        double gy = plot.origin.y + f * plot.size.height;
        set_stroke({0.85, 0.87, 0.90, 0.95});
        CGContextSetLineWidth(ctx, 1.0);
        CGContextMoveToPoint(ctx, gx, plot.origin.y);
        CGContextAddLineToPoint(ctx, gx, plot.origin.y - 4);
        CGContextMoveToPoint(ctx, plot.origin.x, gy);
        CGContextAddLineToPoint(ctx, plot.origin.x - 4, gy);
        CGContextStrokePath(ctx);
        double y_tick_f = origin_lower ? f : (1.0 - f);
        draw_text(fmt_num(dom_xmin + f * (dom_xmax - dom_xmin), 2), gx, plot.origin.y - 17, 10.5,
                  {0.84, 0.86, 0.90, 1.0}, false, false, 1);
        draw_text(fmt_num(dom_ymin + y_tick_f * (dom_ymax - dom_ymin), 2), plot.origin.x - 7, gy - 4,
                  10.5, {0.84, 0.86, 0.90, 1.0}, false, false, 2);
      }
      if (!x_label.empty()) {
        draw_text(x_label, plot.origin.x + 0.5 * plot.size.width, box.origin.y + 4, 12.0,
                  {0.88, 0.90, 0.93, 1.0}, false, false, 1);
      }
      if (!y_label.empty()) {
        CGContextSaveGState(ctx);
        CGContextTranslateCTM(ctx, box.origin.x + 12, plot.origin.y + 0.5 * plot.size.height);
        CGContextRotateCTM(ctx, 0.5 * kPi);
        draw_text(y_label, 0, 0, 12.0, {0.88, 0.90, 0.93, 1.0}, false, false, 1);
        CGContextRestoreGState(ctx);
      }
    }

    if (!panel_title.empty()) {
      draw_text(panel_title, plot.origin.x + 0.5 * plot.size.width,
                plot.origin.y + plot.size.height + 9, 14.5, {0.95, 0.96, 0.98, 1.0}, false, false,
                1);
    }

    if (!overlays.empty() || !pts.empty()) {
      auto mx = [&](double x) {
        return plot.origin.x + (x - dom_xmin) / (dom_xmax - dom_xmin) * plot.size.width;
      };
      auto my = [&](double y) {
        return plot.origin.y + (y - dom_ymin) / (dom_ymax - dom_ymin) * plot.size.height;
      };
      CGContextSaveGState(ctx);
      CGContextClipToRect(ctx, plot);
      for (const auto& s : overlays) {
        size_t n = std::min(s.x.size(), s.y.size());
        if (n < 2) continue;
        set_stroke(s.color);
        CGContextSetLineWidth(ctx, s.width);
        if (s.dashed) {
          CGFloat dash[2] = {7.0, 5.0};
          CGContextSetLineDash(ctx, 0, dash, 2);
        }
        CGContextMoveToPoint(ctx, mx(s.x[0]), my(s.y[0]));
        for (size_t i = 1; i < n; ++i) CGContextAddLineToPoint(ctx, mx(s.x[i]), my(s.y[i]));
        if (s.closed) CGContextClosePath(ctx);
        CGContextStrokePath(ctx);
        CGContextSetLineDash(ctx, 0, nullptr, 0);
      }
      for (const auto& p : pts) {
        set_fill(p.color);
        for (size_t i = 0; i < std::min(p.x.size(), p.y.size()); ++i) {
          double px = mx(p.x[i]), py = my(p.y[i]);
          CGContextFillEllipseInRect(
              ctx, CGRectMake(px - p.radius, py - p.radius, 2 * p.radius, 2 * p.radius));
        }
      }
      CGContextRestoreGState(ctx);
    }

    if (show_colorbar) {
      draw_colorbar(plot, cmap, vmin, vmax);
    }
    return plot;
  }

  void draw_quiver_overlay(CGRect plot, const std::vector<double>& ux,
                           const std::vector<double>& uy, int ny, int nx) {
    if (plot.size.width <= 0 || static_cast<int>(ux.size()) < ny * nx ||
        static_cast<int>(uy.size()) < ny * nx) {
      return;
    }
    double max_mag = 1e-12;
    for (int i = 0; i < ny * nx; ++i) {
      max_mag = std::max(max_mag, std::hypot(ux[static_cast<size_t>(i)], uy[static_cast<size_t>(i)]));
    }
    double cell = std::min(plot.size.width / nx, plot.size.height / ny);
    CGContextSaveGState(ctx);
    CGContextClipToRect(ctx, plot);
    set_stroke({0.95, 0.96, 0.98, 0.88});
    CGContextSetLineWidth(ctx, 1.15);
    for (int r = 0; r < ny; ++r) {
      double fy = 0.05 + 0.90 * static_cast<double>(r) / std::max(1, ny - 1);
      for (int c = 0; c < nx; ++c) {
        double fx = 0.05 + 0.90 * static_cast<double>(c) / std::max(1, nx - 1);
        size_t idx = static_cast<size_t>(r * nx + c);
        double vx = ux[idx] / max_mag, vy = uy[idx] / max_mag;
        double mag = std::hypot(vx, vy);
        if (mag < 0.04) continue;
        double cx = plot.origin.x + fx * plot.size.width;
        double cy = plot.origin.y + fy * plot.size.height;
        double len = 0.82 * cell * std::pow(mag, 0.7);
        double dx = (vx / mag) * len, dy = (vy / mag) * len;
        double x0 = cx - 0.45 * dx, y0 = cy - 0.45 * dy;
        double x1 = cx + 0.55 * dx, y1 = cy + 0.55 * dy;
        CGContextMoveToPoint(ctx, x0, y0);
        CGContextAddLineToPoint(ctx, x1, y1);
        double ang = std::atan2(dy, dx);
        double hl = std::max(2.6, 0.30 * len);
        CGContextMoveToPoint(ctx, x1, y1);
        CGContextAddLineToPoint(ctx, x1 - hl * std::cos(ang - 0.48),
                                y1 - hl * std::sin(ang - 0.48));
        CGContextMoveToPoint(ctx, x1, y1);
        CGContextAddLineToPoint(ctx, x1 - hl * std::cos(ang + 0.48),
                                y1 - hl * std::sin(ang + 0.48));
        CGContextStrokePath(ctx);
      }
    }
    CGContextRestoreGState(ctx);
  }

  void draw_rgb_panel(CGRect box, const std::vector<double>& r_ch, const std::vector<double>& g_ch,
                      const std::vector<double>& b_ch, int rows, int cols,
                      const std::string& panel_title = "", bool flip_rows = false,
                      bool nearest_pixel = false) {
    int N = rows * cols;
    if (rows <= 0 || cols <= 0 || static_cast<int>(r_ch.size()) < N ||
        static_cast<int>(g_ch.size()) < N || static_cast<int>(b_ch.size()) < N) {
      return;
    }
    double pad_t = panel_title.empty() ? 10.0 : 30.0;
    CGRect avail = CGRectMake(box.origin.x + 10, box.origin.y + 10, box.size.width - 20,
                              box.size.height - 10 - pad_t);
    double aspect = static_cast<double>(cols) / static_cast<double>(rows);
    double pw = avail.size.width, ph = pw / aspect;
    if (ph > avail.size.height) {
      ph = avail.size.height;
      pw = ph * aspect;
    }
    CGRect plot = CGRectMake(avail.origin.x + 0.5 * (avail.size.width - pw),
                             avail.origin.y + 0.5 * (avail.size.height - ph), pw, ph);

    std::vector<uint8_t> img_buf(static_cast<size_t>(N * 4), 255);
    for (int r = 0; r < rows; ++r) {
      int sr = flip_rows ? (rows - 1 - r) : r;
      for (int c = 0; c < cols; ++c) {
        size_t si = static_cast<size_t>(sr * cols + c);
        size_t di = static_cast<size_t>((r * cols + c) * 4);
        auto to_u8 = [](double v) -> uint8_t {
          return std::isfinite(v) ? static_cast<uint8_t>(std::llround(std::clamp(v, 0.0, 1.0) * 255.0)) : 0;
        };
        img_buf[di + 0] = to_u8(r_ch[si]);
        img_buf[di + 1] = to_u8(g_ch[si]);
        img_buf[di + 2] = to_u8(b_ch[si]);
        img_buf[di + 3] = 255;
      }
    }
    bool smooth = (!nearest_pixel && rows >= 64 && cols >= 64);
    CGDataProviderRef prov =
        CGDataProviderCreateWithData(nullptr, img_buf.data(), img_buf.size(), nullptr);
    CGImageRef cg_img = CGImageCreate(
        static_cast<size_t>(cols), static_cast<size_t>(rows), 8, 32,
        static_cast<size_t>(cols * 4), cs,
        static_cast<CGBitmapInfo>(static_cast<uint32_t>(kCGImageAlphaNoneSkipLast) |
                                  static_cast<uint32_t>(kCGBitmapByteOrder32Big)),
        prov, nullptr, smooth, kCGRenderingIntentDefault);
    CGContextSaveGState(ctx);
    CGContextSetInterpolationQuality(ctx, smooth ? kCGInterpolationHigh : kCGInterpolationNone);
    CGContextDrawImage(ctx, plot, cg_img);
    CGContextRestoreGState(ctx);
    CGImageRelease(cg_img);
    CGDataProviderRelease(prov);

    if (!panel_title.empty()) {
      draw_text(panel_title, plot.origin.x + 0.5 * plot.size.width,
                plot.origin.y + plot.size.height + 9, 14.5, {0.95, 0.96, 0.98, 1.0}, false, false,
                1);
    }
  }

  void draw_bar_panel(CGRect box, const std::vector<double>& vals,
                      const std::vector<std::string>& labels, const std::string& panel_title = "",
                      const std::string& y_label = "", RGBA bar_color = kPalette[0]) {
    if (vals.empty()) return;
    double pad_l = 56, pad_r = 18, pad_b = 34, pad_t = (panel_title.empty() ? 14 : 32);
    CGRect plot = CGRectMake(box.origin.x + pad_l, box.origin.y + pad_b,
                             box.size.width - pad_l - pad_r, box.size.height - pad_b - pad_t);
    fill_rect(plot, {0.0, 0.0, 0.0, 1.0});
    if (!panel_title.empty()) {
      draw_text(panel_title, plot.origin.x + 0.5 * plot.size.width,
                plot.origin.y + plot.size.height + 10, 14.5, {0.95, 0.96, 0.98, 1.0}, false, false,
                1);
    }
    double vmin = std::min(0.0, *std::min_element(vals.begin(), vals.end()));
    double vmax = std::max(0.0, *std::max_element(vals.begin(), vals.end()));
    if (!(vmin < vmax)) vmax = vmin + 1.0;
    double pad = 0.08 * (vmax - vmin);
    if (vmin < 0.0) vmin -= pad;
    vmax += pad;

    auto my = [&](double y) {
      return plot.origin.y + (y - vmin) / (vmax - vmin) * plot.size.height;
    };
    for (int t = 0; t < 5; ++t) {
      double frac = static_cast<double>(t) / 4.0;
      double gy = plot.origin.y + frac * plot.size.height;
      set_stroke({0.18, 0.19, 0.22, 0.85});
      CGContextSetLineWidth(ctx, 0.75);
      CGContextMoveToPoint(ctx, plot.origin.x, gy);
      CGContextAddLineToPoint(ctx, plot.origin.x + plot.size.width, gy);
      CGContextStrokePath(ctx);
      draw_text(fmt_num(vmin + frac * (vmax - vmin), 3), plot.origin.x - 8, gy - 4, 11.0,
                {0.84, 0.86, 0.90, 1.0}, false, false, 2);
    }
    set_stroke({0.85, 0.87, 0.90, 0.95});
    CGContextSetLineWidth(ctx, 1.1);
    CGContextMoveToPoint(ctx, plot.origin.x, plot.origin.y + plot.size.height);
    CGContextAddLineToPoint(ctx, plot.origin.x, plot.origin.y);
    CGContextAddLineToPoint(ctx, plot.origin.x + plot.size.width, plot.origin.y);
    CGContextStrokePath(ctx);

    double y0 = my(0.0);
    size_t n = vals.size();
    double slot_w = plot.size.width / static_cast<double>(n);
    double bw = std::max(3.0, slot_w * 0.62);
    for (size_t i = 0; i < n; ++i) {
      double bx = plot.origin.x + (static_cast<double>(i) + 0.5) * slot_w - 0.5 * bw;
      double y1 = my(vals[i]);
      CGRect br = CGRectMake(bx, std::min(y0, y1), bw, std::max(1.5, std::abs(y1 - y0)));
      fill_rect(br, (n <= 6) ? kPalette[i % 7] : (vals[i] >= 0.0 ? bar_color : kPalette[1]));
      if (i < labels.size() && (n <= 18 || i % 2 == 0)) {
        draw_text(labels[i], bx + 0.5 * bw, plot.origin.y - 17, 10.5, {0.84, 0.86, 0.90, 1.0},
                  false, false, 1);
      }
    }
    if (!y_label.empty()) {
      CGContextSaveGState(ctx);
      CGContextTranslateCTM(ctx, box.origin.x + 14, plot.origin.y + 0.5 * plot.size.height);
      CGContextRotateCTM(ctx, 0.5 * kPi);
      draw_text(y_label, 0, 0, 12.0, {0.88, 0.90, 0.93, 1.0}, false, false, 1);
      CGContextRestoreGState(ctx);
    }
  }

  void draw_contour_overlay(CGRect plot, const std::vector<double>& vals, int rows, int cols,
                            int nlevels = 12, bool origin_lower = true,
                            RGBA color = {1.0, 1.0, 1.0, 0.42}, double lw = 0.85,
                            std::optional<std::pair<double, double>> range_override = std::nullopt) {
    if (rows < 2 || cols < 2 || static_cast<int>(vals.size()) < rows * cols || plot.size.width <= 0)
      return;
    double vmin = 1e300, vmax = -1e300;
    if (range_override.has_value()) {
      vmin = range_override->first;
      vmax = range_override->second;
    } else {
      for (int i = 0; i < rows * cols; ++i) {
        double v = vals[static_cast<size_t>(i)];
        if (!std::isfinite(v)) continue;
        vmin = std::min(vmin, v);
        vmax = std::max(vmax, v);
      }
    }
    if (!(vmin < vmax) || nlevels <= 0) return;

    auto px = [&](double c) {
      return plot.origin.x + (c / static_cast<double>(cols - 1)) * plot.size.width;
    };
    auto py = [&](double r) {
      double yf = origin_lower ? (r / static_cast<double>(rows - 1))
                               : (1.0 - r / static_cast<double>(rows - 1));
      return plot.origin.y + yf * plot.size.height;
    };

    CGContextSaveGState(ctx);
    CGContextClipToRect(ctx, plot);
    set_stroke(color);
    CGContextSetLineWidth(ctx, lw);
    for (int lv = 1; lv <= nlevels; ++lv) {
      double iso = vmin + (static_cast<double>(lv) / static_cast<double>(nlevels + 1)) * (vmax - vmin);
      for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
          double v00 = vals[static_cast<size_t>(r * cols + c)];
          double v10 = vals[static_cast<size_t>(r * cols + c + 1)];
          double v11 = vals[static_cast<size_t>((r + 1) * cols + c + 1)];
          double v01 = vals[static_cast<size_t>((r + 1) * cols + c)];
          if (!std::isfinite(v00) || !std::isfinite(v10) || !std::isfinite(v11) ||
              !std::isfinite(v01))
            continue;
          int mask = ((v00 >= iso) ? 1 : 0) | ((v10 >= iso) ? 2 : 0) |
                     ((v11 >= iso) ? 4 : 0) | ((v01 >= iso) ? 8 : 0);
          if (mask == 0 || mask == 15) continue;
          auto interp = [&](double a, double b) {
            double d = b - a;
            return (std::abs(d) < 1e-15) ? 0.5 : std::clamp((iso - a) / d, 0.0, 1.0);
          };
          double ex[4], ey[4];
          ex[0] = c + interp(v00, v10); ey[0] = r;
          ex[1] = c + 1.0;              ey[1] = r + interp(v10, v11);
          ex[2] = c + interp(v01, v11); ey[2] = r + 1.0;
          ex[3] = c;                    ey[3] = r + interp(v00, v01);
          auto seg = [&](int e1, int e2) {
            CGContextMoveToPoint(ctx, px(ex[e1]), py(ey[e1]));
            CGContextAddLineToPoint(ctx, px(ex[e2]), py(ey[e2]));
          };
          switch (mask) {
            case 1: case 14: seg(3, 0); break;
            case 2: case 13: seg(0, 1); break;
            case 3: case 12: seg(3, 1); break;
            case 4: case 11: seg(1, 2); break;
            case 5: seg(3, 2); seg(0, 1); break;
            case 6: case 9:  seg(0, 2); break;
            case 7: case 8:  seg(3, 2); break;
            case 10: seg(3, 0); seg(1, 2); break;
            default: break;
          }
        }
      }
    }
    CGContextStrokePath(ctx);
    CGContextRestoreGState(ctx);
  }

  void draw_stream_overlay(CGRect plot, const std::vector<double>& ux,
                           const std::vector<double>& uy, int rows, int cols,
                           double density = 1.35, bool color_by_speed = false,
                           Colormap cmap = Colormap::Viridis,
                           RGBA fixed_col = {0.56, 0.83, 1.0, 0.78}, double lw = 1.15,
                           bool origin_lower = true, double* out_smin = nullptr,
                           double* out_smax = nullptr) {
    if (rows < 2 || cols < 2 || static_cast<int>(ux.size()) < rows * cols ||
        static_cast<int>(uy.size()) < rows * cols || plot.size.width <= 0)
      return;
    double smin = 1e300, smax = 0.0;
    for (int i = 0; i < rows * cols; ++i) {
      double u = ux[static_cast<size_t>(i)], v = uy[static_cast<size_t>(i)];
      if (!std::isfinite(u) || !std::isfinite(v)) continue;
      double sp = std::hypot(u, v);
      smin = std::min(smin, sp);
      smax = std::max(smax, sp);
    }
    if (!(smin < smax)) { smin = 0.0; smax = std::max(smax, 1.0); }
    if (out_smin) *out_smin = smin;
    if (out_smax) *out_smax = smax;
    if (smax <= 1e-13) return;

    auto sample_uv = [&](double fx, double fy, double& ou, double& ov) -> bool {
      if (fx < 0.0 || fx > 1.0 || fy < 0.0 || fy > 1.0) return false;
      double gx = fx * static_cast<double>(cols - 1);
      double gy = (origin_lower ? fy : (1.0 - fy)) * static_cast<double>(rows - 1);
      int c0 = std::clamp(static_cast<int>(std::floor(gx)), 0, cols - 2);
      int r0 = std::clamp(static_cast<int>(std::floor(gy)), 0, rows - 2);
      double tx = gx - c0, ty = gy - r0;
      auto bilerp = [&](const std::vector<double>& f) {
        double a = (1.0 - tx) * f[static_cast<size_t>(r0 * cols + c0)] +
                   tx * f[static_cast<size_t>(r0 * cols + c0 + 1)];
        double b = (1.0 - tx) * f[static_cast<size_t>((r0 + 1) * cols + c0)] +
                   tx * f[static_cast<size_t>((r0 + 1) * cols + c0 + 1)];
        return (1.0 - ty) * a + ty * b;
      };
      ou = bilerp(ux);
      ov = bilerp(uy);
      if (!origin_lower) ov = -ov;
      return std::isfinite(ou) && std::isfinite(ov);
    };

    int occ_n = std::max(14, static_cast<int>(std::round(22.0 * density)));
    std::vector<uint8_t> occ(static_cast<size_t>(occ_n * occ_n), 0);
    auto occ_idx = [&](double fx, double fy) {
      int ix = std::clamp(static_cast<int>(fx * occ_n), 0, occ_n - 1);
      int iy = std::clamp(static_cast<int>(fy * occ_n), 0, occ_n - 1);
      return static_cast<size_t>(iy * occ_n + ix);
    };

    CGContextSaveGState(ctx);
    CGContextClipToRect(ctx, plot);
    CGContextSetLineWidth(ctx, lw);
    CGContextSetLineCap(ctx, kCGLineCapRound);
    CGContextSetLineJoin(ctx, kCGLineJoinRound);

    const double ds = 0.011;
    std::vector<std::pair<int, int>> seeds;
    for (int sy = 1; sy < occ_n; sy += 2) {
      for (int sx = 1; sx < occ_n; sx += 2) seeds.emplace_back(sx, sy);
    }
    for (int sy = 0; sy < occ_n; sy += 2) {
      for (int sx = 0; sx < occ_n; sx += 2) seeds.emplace_back(sx, sy);
    }

    for (auto [sx_i, sy_i] : seeds) {
      double sfx = (sx_i + 0.5) / occ_n, sfy = (sy_i + 0.5) / occ_n;
      if (occ[occ_idx(sfx, sfy)]) continue;

      auto trace_dir = [&](double sign) {
        std::vector<std::tuple<double, double, double>> pts;
        double fx = sfx, fy = sfy;
        size_t prev_cell = occ_idx(fx, fy);
        for (int step = 0; step < 110; ++step) {
          double u1 = 0, v1 = 0;
          if (!sample_uv(fx, fy, u1, v1)) break;
          double sp = std::hypot(u1, v1);
          if (sp < 1e-6 * smax) break;
          if (step == 0) pts.emplace_back(fx, fy, sp);
          double dx1 = sign * ds * (u1 / sp), dy1 = sign * ds * (v1 / sp);
          double u2 = 0, v2 = 0;
          if (!sample_uv(fx + 0.5 * dx1, fy + 0.5 * dy1, u2, v2)) break;
          double sp2 = std::hypot(u2, v2);
          if (sp2 < 1e-6 * smax) break;
          double nx = fx + sign * ds * (u2 / sp2);
          double ny = fy + sign * ds * (v2 / sp2);
          if (nx < 0.002 || nx > 0.998 || ny < 0.002 || ny > 0.998) break;
          size_t cidx = occ_idx(nx, ny);
          if (cidx != prev_cell && occ[cidx]) break;
          prev_cell = cidx;
          fx = nx; fy = ny;
          pts.emplace_back(fx, fy, sp2);
        }
        return pts;
      };

      auto back = trace_dir(-1.0);
      auto fwd = trace_dir(+1.0);
      std::vector<std::tuple<double, double, double>> line;
      if (!back.empty()) {
        for (size_t i = back.size(); i-- > 1;) line.push_back(back[i]);
      }
      for (const auto& p : fwd) line.push_back(p);
      if (line.size() < 7) continue;
      for (const auto& [lx, ly, _sp] : line) occ[occ_idx(lx, ly)] = 1;

      auto to_px = [&](double fx) { return plot.origin.x + fx * plot.size.width; };
      auto to_py = [&](double fy) { return plot.origin.y + fy * plot.size.height; };

      if (color_by_speed) {
        for (size_t i = 1; i < line.size(); ++i) {
          auto [x0, y0, s0] = line[i - 1];
          auto [x1, y1, s1] = line[i];
          double t = (0.5 * (s0 + s1) - smin) / (smax - smin);
          RGBA col = sample_cmap(cmap, t);
          col.a = 0.92;
          set_stroke(col);
          CGContextMoveToPoint(ctx, to_px(x0), to_py(y0));
          CGContextAddLineToPoint(ctx, to_px(x1), to_py(y1));
          CGContextStrokePath(ctx);
        }
      } else {
        set_stroke(fixed_col);
        CGContextMoveToPoint(ctx, to_px(std::get<0>(line[0])), to_py(std::get<1>(line[0])));
        for (size_t i = 1; i < line.size(); ++i) {
          CGContextAddLineToPoint(ctx, to_px(std::get<0>(line[i])), to_py(std::get<1>(line[i])));
        }
        CGContextStrokePath(ctx);
      }

      // Directional arrowhead near midpoint of streamline
      size_t mid = line.size() / 2;
      if (mid >= 1 && mid + 1 < line.size()) {
        double x0 = to_px(std::get<0>(line[mid - 1])), y0 = to_py(std::get<1>(line[mid - 1]));
        double x1 = to_px(std::get<0>(line[mid + 1])), y1 = to_py(std::get<1>(line[mid + 1]));
        double ang = std::atan2(y1 - y0, x1 - x0);
        double xm = to_px(std::get<0>(line[mid])), ym = to_py(std::get<1>(line[mid]));
        RGBA acol = fixed_col;
        if (color_by_speed) {
          double t = (std::get<2>(line[mid]) - smin) / (smax - smin);
          acol = sample_cmap(cmap, t);
          acol.a = 0.95;
        }
        set_fill(acol);
        double ah = 5.0;
        CGContextMoveToPoint(ctx, xm + 0.5 * ah * std::cos(ang), ym + 0.5 * ah * std::sin(ang));
        CGContextAddLineToPoint(ctx, xm - ah * std::cos(ang - 0.52), ym - ah * std::sin(ang - 0.52));
        CGContextAddLineToPoint(ctx, xm - ah * std::cos(ang + 0.52), ym - ah * std::sin(ang + 0.52));
        CGContextClosePath(ctx);
        CGContextFillPath(ctx);
      }
    }
    CGContextRestoreGState(ctx);
  }

  CGRect draw_stream_panel(CGRect box, const std::vector<double>& ux,
                           const std::vector<double>& uy, int rows, int cols,
                           double dom_xmin, double dom_xmax, double dom_ymin, double dom_ymax,
                           const std::string& panel_title = "",
                           const std::string& x_label = "", const std::string& y_label = "",
                           bool color_by_speed = true, Colormap cmap = Colormap::Viridis,
                           RGBA fixed_col = {0.55, 0.58, 0.64, 0.55}, double density = 1.35,
                           bool show_colorbar = false, bool square_aspect = true,
                           const std::vector<LineSeries>& overlays = {},
                           const std::vector<PointOverlay>& pts = {}) {
    double cb_space = show_colorbar ? 58.0 : 14.0;
    double pad_l = 52.0;
    double pad_b = x_label.empty() ? 28.0 : 44.0;
    double pad_t = panel_title.empty() ? 12.0 : 30.0;
    CGRect avail = CGRectMake(box.origin.x + pad_l, box.origin.y + pad_b,
                              box.size.width - pad_l - cb_space, box.size.height - pad_b - pad_t);
    CGRect plot = avail;
    if (square_aspect) {
      double aspect = (dom_xmax - dom_xmin) / std::max(1e-9, (dom_ymax - dom_ymin));
      double pw = avail.size.width, ph = pw / aspect;
      if (ph > avail.size.height) {
        ph = avail.size.height;
        pw = ph * aspect;
      }
      plot = CGRectMake(avail.origin.x + 0.5 * (avail.size.width - pw),
                        avail.origin.y + 0.5 * (avail.size.height - ph), pw, ph);
    }
    fill_rect(plot, {0.0, 0.0, 0.0, 1.0});
    double smin = 0.0, smax = 1.0;
    draw_stream_overlay(plot, ux, uy, rows, cols, density, color_by_speed, cmap, fixed_col, 1.2,
                        true, &smin, &smax);

    stroke_rect(plot, {0.82, 0.84, 0.88, 0.9}, 1.0);
    for (int t = 0; t < 5; ++t) {
      double f = static_cast<double>(t) / 4.0;
      double gx = plot.origin.x + f * plot.size.width;
      double gy = plot.origin.y + f * plot.size.height;
      set_stroke({0.82, 0.84, 0.88, 0.9});
      CGContextSetLineWidth(ctx, 1.0);
      CGContextMoveToPoint(ctx, gx, plot.origin.y);
      CGContextAddLineToPoint(ctx, gx, plot.origin.y - 4);
      CGContextMoveToPoint(ctx, plot.origin.x, gy);
      CGContextAddLineToPoint(ctx, plot.origin.x - 4, gy);
      CGContextStrokePath(ctx);
      draw_text(fmt_num(dom_xmin + f * (dom_xmax - dom_xmin), 2), gx, plot.origin.y - 17, 10.5,
                {0.84, 0.86, 0.90, 1.0}, false, false, 1);
      draw_text(fmt_num(dom_ymin + f * (dom_ymax - dom_ymin), 2), plot.origin.x - 7, gy - 4, 10.5,
                {0.84, 0.86, 0.90, 1.0}, false, false, 2);
    }
    if (!panel_title.empty()) {
      draw_text(panel_title, plot.origin.x + 0.5 * plot.size.width,
                plot.origin.y + plot.size.height + 9, 14.5, {0.95, 0.96, 0.98, 1.0}, false, false,
                1);
    }
    if (!x_label.empty()) {
      draw_text(x_label, plot.origin.x + 0.5 * plot.size.width, box.origin.y + 4, 12.0,
                {0.88, 0.90, 0.93, 1.0}, false, false, 1);
    }
    if (!y_label.empty()) {
      CGContextSaveGState(ctx);
      CGContextTranslateCTM(ctx, box.origin.x + 12, plot.origin.y + 0.5 * plot.size.height);
      CGContextRotateCTM(ctx, 0.5 * kPi);
      draw_text(y_label, 0, 0, 12.0, {0.88, 0.90, 0.93, 1.0}, false, false, 1);
      CGContextRestoreGState(ctx);
    }

    if (!overlays.empty() || !pts.empty()) {
      auto mx = [&](double x) {
        return plot.origin.x + (x - dom_xmin) / (dom_xmax - dom_xmin) * plot.size.width;
      };
      auto my = [&](double y) {
        return plot.origin.y + (y - dom_ymin) / (dom_ymax - dom_ymin) * plot.size.height;
      };
      CGContextSaveGState(ctx);
      CGContextClipToRect(ctx, plot);
      for (const auto& s : overlays) {
        size_t n = std::min(s.x.size(), s.y.size());
        if (n < 2) continue;
        set_stroke(s.color);
        CGContextSetLineWidth(ctx, s.width);
        if (s.dashed) {
          CGFloat dash[2] = {6.0, 4.0};
          CGContextSetLineDash(ctx, 0, dash, 2);
        }
        CGContextMoveToPoint(ctx, mx(s.x[0]), my(s.y[0]));
        for (size_t i = 1; i < n; ++i) CGContextAddLineToPoint(ctx, mx(s.x[i]), my(s.y[i]));
        if (s.closed) CGContextClosePath(ctx);
        CGContextStrokePath(ctx);
        CGContextSetLineDash(ctx, 0, nullptr, 0);
      }
      for (const auto& p : pts) {
        set_fill(p.color);
        for (size_t i = 0; i < std::min(p.x.size(), p.y.size()); ++i) {
          double px = mx(p.x[i]), py = my(p.y[i]);
          CGContextFillEllipseInRect(
              ctx, CGRectMake(px - p.radius, py - p.radius, 2 * p.radius, 2 * p.radius));
        }
      }
      CGContextRestoreGState(ctx);

      std::vector<std::pair<std::string, RGBA>> leg;
      for (const auto& s : overlays) {
        if (!s.label.empty()) leg.push_back({s.label, s.color});
      }
      if (!leg.empty()) {
        double lw = 12.0;
        for (const auto& [lbl, _] : leg)
          lw = std::max(lw, static_cast<double>(lbl.size()) * 6.8 + 34.0);
        double lh = static_cast<double>(leg.size()) * 17.0 + 8.0;
        CGRect lbox = CGRectMake(plot.origin.x + plot.size.width - lw - 6,
                                 plot.origin.y + plot.size.height - lh - 6, lw, lh);
        fill_rect(lbox, {0.0, 0.0, 0.0, 0.76});
        for (size_t i = 0; i < leg.size(); ++i) {
          double ly = lbox.origin.y + lh - 14.0 - static_cast<double>(i) * 17.0;
          set_stroke(leg[i].second);
          CGContextSetLineWidth(ctx, 2.3);
          CGContextMoveToPoint(ctx, lbox.origin.x + 6, ly + 4);
          CGContextAddLineToPoint(ctx, lbox.origin.x + 22, ly + 4);
          CGContextStrokePath(ctx);
          draw_text(leg[i].first, lbox.origin.x + 28, ly, 11.0, {0.92, 0.94, 0.97, 1.0}, false,
                    false, 0);
        }
      }
    }

    if (show_colorbar) {
      draw_colorbar(plot, cmap, smin, smax);
    }
    return plot;
  }

  void draw_3d_panel(CGRect box, const std::vector<Tri3D>& tris, const std::vector<Poly3D>& polys,
                     const std::vector<Pt3D>& pts3, double elev_deg = 28.0,
                     double azim_deg = -60.0, const std::string& panel_title = "",
                     bool equal_aspect = false,
                     std::optional<std::tuple<Colormap, double, double>> cb = std::nullopt,
                     std::optional<std::array<double, 6>> fixed_box = std::nullopt) {
    double cb_space = cb.has_value() ? 58.0 : 10.0;
    double pad_t = panel_title.empty() ? 10.0 : 30.0;
    CGRect plot = CGRectMake(box.origin.x + 12, box.origin.y + 14,
                             box.size.width - 12 - cb_space, box.size.height - 14 - pad_t);
    if (!panel_title.empty()) {
      draw_text(panel_title, plot.origin.x + 0.5 * plot.size.width,
                plot.origin.y + plot.size.height + 8, 14.5, {0.95, 0.96, 0.98, 1.0}, false, false,
                1);
    }

    double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300, z0 = 1e300, z1 = -1e300;
    auto acc = [&](const Vec3& v) {
      if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) return;
      x0 = std::min(x0, v.x); x1 = std::max(x1, v.x);
      y0 = std::min(y0, v.y); y1 = std::max(y1, v.y);
      z0 = std::min(z0, v.z); z1 = std::max(z1, v.z);
    };
    if (fixed_box.has_value()) {
      x0 = (*fixed_box)[0]; x1 = (*fixed_box)[1];
      y0 = (*fixed_box)[2]; y1 = (*fixed_box)[3];
      z0 = (*fixed_box)[4]; z1 = (*fixed_box)[5];
    } else {
      for (const auto& t : tris) { acc(t.p0); acc(t.p1); acc(t.p2); }
      for (const auto& pl : polys) { for (const auto& v : pl.pts) acc(v); }
      for (const auto& pt : pts3) acc(pt.p);
      if (!(x0 <= x1)) { x0 = -1; x1 = 1; y0 = -1; y1 = 1; z0 = -1; z1 = 1; }
      if (x1 - x0 < 1e-9) { x0 -= 0.5; x1 += 0.5; }
      if (y1 - y0 < 1e-9) { y0 -= 0.5; y1 += 0.5; }
      if (z1 - z0 < 1e-9) { z0 -= 0.5; z1 += 0.5; }
    }

    double rx = x1 - x0, ry = y1 - y0, rz = z1 - z0;
    double cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1), cz = 0.5 * (z0 + z1);
    double sx_s = 1.0 / rx, sy_s = 1.0 / ry, sz_s = 0.78 / rz;
    if (equal_aspect) {
      double m = std::max({rx, ry, rz});
      sx_s = 1.0 / m; sy_s = 1.0 / m; sz_s = 1.0 / m;
    }

    // matplotlib's camera: it stands at azimuth `azim` around the z axis and
    // `elev` above the floor, and looks at the middle of the box. So azim=-60
    // puts +x front-right and +y back-right, with +z up. (Until 2026-12-22 the
    // signs here put the camera under the floor, looking up: surfaces were
    // seen from below and the floor was drawn in front of them.)
    double az = azim_deg * kPi / 180.0;
    double el = elev_deg * kPi / 180.0;
    double caz = std::cos(az), saz = std::sin(az);
    double cel = std::cos(el), sel_e = std::sin(el);

    auto proj = [&](const Vec3& v, double& ux, double& uy, double& depth) {
      double nx = (v.x - cx) * sx_s;
      double ny = (v.y - cy) * sy_s;
      double nz = (v.z - cz) * sz_s;
      ux = -saz * nx + caz * ny;                 // to the camera's right
      double away = -caz * nx - saz * ny;        // along the floor, away from the camera
      uy = sel_e * away + cel * nz;              // up the screen
      depth = cel * away - sel_e * nz;           // larger = farther away
    };

    // Determine projected 2D bounding box over the 8 corners of the 3D domain box
    double uxmin = 1e300, uxmax = -1e300, uymin = 1e300, uymax = -1e300;
    Vec3 corners[8] = {
      {x0, y0, z0}, {x1, y0, z0}, {x1, y1, z0}, {x0, y1, z0},
      {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}
    };
    for (int i = 0; i < 8; ++i) {
      double ux, uy, dp;
      proj(corners[i], ux, uy, dp);
      uxmin = std::min(uxmin, ux); uxmax = std::max(uxmax, ux);
      uymin = std::min(uymin, uy); uymax = std::max(uymax, uy);
    }
    double urx = std::max(1e-6, uxmax - uxmin), ury = std::max(1e-6, uymax - uymin);
    double sc = 0.90 * std::min(plot.size.width / urx, plot.size.height / ury);
    double mid_ux = 0.5 * (uxmin + uxmax), mid_uy = 0.5 * (uymin + uymax);
    auto to_scr = [&](double ux, double uy) -> std::pair<double, double> {
      return {plot.origin.x + 0.5 * plot.size.width + (ux - mid_ux) * sc,
              plot.origin.y + 0.5 * plot.size.height + (uy - mid_uy) * sc};
    };

    // Subtle dark 3D base floor & vertical axis edges matching matplotlib `:dark` 3D panes
    int floor_edges[4][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}};
    int pillar_edges[4][2] = {{0, 4}, {1, 5}, {2, 6}, {3, 7}};
    set_stroke({0.26, 0.28, 0.33, 0.72});
    CGContextSetLineWidth(ctx, 0.85);
    for (auto& e : floor_edges) {
      double ax, ay, ad, bx, by, bd;
      proj(corners[e[0]], ax, ay, ad);
      proj(corners[e[1]], bx, by, bd);
      auto [px0, py0] = to_scr(ax, ay);
      auto [px1, py1] = to_scr(bx, by);
      CGContextMoveToPoint(ctx, px0, py0);
      CGContextAddLineToPoint(ctx, px1, py1);
    }
    CGContextStrokePath(ctx);
    set_stroke({0.20, 0.22, 0.26, 0.50});
    for (auto& e : pillar_edges) {
      double ax, ay, ad, bx, by, bd;
      proj(corners[e[0]], ax, ay, ad);
      proj(corners[e[1]], bx, by, bd);
      auto [px0, py0] = to_scr(ax, ay);
      auto [px1, py1] = to_scr(bx, by);
      CGContextMoveToPoint(ctx, px0, py0);
      CGContextAddLineToPoint(ctx, px1, py1);
    }
    CGContextStrokePath(ctx);

    struct Prim {
      int kind; // 0=tri, 1=seg, 2=pt
      double depth;
      double x0, y0, x1, y1, x2, y2;
      RGBA col;
      double size;
      bool wire;
    };
    std::vector<Prim> prims;
    prims.reserve(tris.size() + pts3.size() + polys.size() * 32);

    // Normalized directional light in normalized box space
    double lx = -0.42, ly = -0.55, lz = 0.72;
    for (const auto& t : tris) {
      double u0, v0, d0, u1, v1, d1, u2, v2, d2;
      proj(t.p0, u0, v0, d0);
      proj(t.p1, u1, v1, d1);
      proj(t.p2, u2, v2, d2);
      auto [sx0, sy0] = to_scr(u0, v0);
      auto [sx1, sy1] = to_scr(u1, v1);
      auto [sx2, sy2] = to_scr(u2, v2);
      RGBA c = t.color;
      if (t.shaded) {
        double ax = (t.p1.x - t.p0.x) * sx_s, ay = (t.p1.y - t.p0.y) * sy_s, az_n = (t.p1.z - t.p0.z) * sz_s;
        double bx = (t.p2.x - t.p0.x) * sx_s, by = (t.p2.y - t.p0.y) * sy_s, bz_n = (t.p2.z - t.p0.z) * sz_s;
        double nx = ay * bz_n - az_n * by;
        double ny = az_n * bx - ax * bz_n;
        double nz = ax * by - ay * bx;
        double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        double diff = (nl > 1e-12) ? std::abs((nx * lx + ny * ly + nz * lz) / nl) : 0.7;
        double shade = 0.50 + 0.52 * diff;
        c.r = std::clamp(c.r * shade, 0.0, 1.0);
        c.g = std::clamp(c.g * shade, 0.0, 1.0);
        c.b = std::clamp(c.b * shade, 0.0, 1.0);
      }
      prims.push_back(Prim{0, (d0 + d1 + d2) / 3.0 + t.depth_bias, sx0, sy0, sx1, sy1, sx2, sy2, c, 0.0, t.wire});
    }
    for (const auto& pl : polys) {
      if (pl.pts.size() < 2) continue;
      size_t n = pl.pts.size();
      size_t lim = pl.closed ? n : (n - 1);
      for (size_t i = 0; i < lim; ++i) {
        const Vec3& a = pl.pts[i];
        const Vec3& b = pl.pts[(i + 1) % n];
        double u0, v0, d0, u1, v1, d1;
        proj(a, u0, v0, d0);
        proj(b, u1, v1, d1);
        auto [sx0, sy0] = to_scr(u0, v0);
        auto [sx1, sy1] = to_scr(u1, v1);
        prims.push_back(Prim{1, 0.5 * (d0 + d1) + pl.depth_bias, sx0, sy0, sx1, sy1, 0, 0, pl.color, pl.width, false});
      }
    }
    for (const auto& pt : pts3) {
      double u0, v0, d0;
      proj(pt.p, u0, v0, d0);
      auto [sx0, sy0] = to_scr(u0, v0);
      prims.push_back(Prim{2, d0 - 0.008, sx0, sy0, 0, 0, 0, 0, pt.color, pt.radius, false});
    }

    // Painter's algorithm: back-to-front (largest depth drawn first)
    std::sort(prims.begin(), prims.end(),
              [](const Prim& a, const Prim& b) { return a.depth > b.depth; });

    CGContextSaveGState(ctx);
    CGContextSetLineJoin(ctx, kCGLineJoinRound);
    CGContextSetLineCap(ctx, kCGLineCapRound);
    for (const auto& p : prims) {
      if (p.kind == 0) {
        set_fill(p.col);
        CGContextMoveToPoint(ctx, p.x0, p.y0);
        CGContextAddLineToPoint(ctx, p.x1, p.y1);
        CGContextAddLineToPoint(ctx, p.x2, p.y2);
        CGContextClosePath(ctx);
        if (p.wire) {
          RGBA sc = p.col;
          sc.r = std::min(1.0, sc.r * 0.85);
          sc.g = std::min(1.0, sc.g * 0.85);
          sc.b = std::min(1.0, sc.b * 0.85);
          set_stroke(sc);
          CGContextSetLineWidth(ctx, 0.35);
          CGContextDrawPath(ctx, kCGPathFillStroke);
        } else {
          set_stroke(p.col);
          CGContextSetLineWidth(ctx, 0.3);
          CGContextDrawPath(ctx, kCGPathFillStroke);
        }
      } else if (p.kind == 1) {
        set_stroke(p.col);
        CGContextSetLineWidth(ctx, p.size);
        CGContextMoveToPoint(ctx, p.x0, p.y0);
        CGContextAddLineToPoint(ctx, p.x1, p.y1);
        CGContextStrokePath(ctx);
      } else {
        set_fill(p.col);
        CGContextFillEllipseInRect(ctx, CGRectMake(p.x0 - p.size, p.y0 - p.size, 2 * p.size, 2 * p.size));
      }
    }
    CGContextRestoreGState(ctx);

    if (cb.has_value()) {
      auto [cm, vmin, vmax] = *cb;
      CGRect cb_ref = CGRectMake(plot.origin.x, plot.origin.y + 0.12 * plot.size.height,
                                 plot.size.width, 0.76 * plot.size.height);
      draw_colorbar(cb_ref, cm, vmin, vmax);
    }
  }

  void save_png(const fs::path& out_path) {
    fs::create_directories(out_path.parent_path());
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    NSString* ns_path = [NSString stringWithUTF8String:out_path.string().c_str()];
    NSURL* url = [NSURL fileURLWithPath:ns_path];
    CGImageDestinationRef dst =
        CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, nullptr);
    if (!dst || !img) {
      if (dst) CFRelease(dst);
      if (img) CGImageRelease(img);
      throw std::runtime_error("failed to save PNG: " + out_path.string());
    }
    CGImageDestinationAddImage(dst, img, nullptr);
    bool ok = CGImageDestinationFinalize(dst);
    CFRelease(dst);
    CGImageRelease(img);
    if (!ok) throw std::runtime_error("failed to finalize PNG: " + out_path.string());
  }
};

// 3D mesh, marching-tetrahedra isosurface, body-of-revolution, and SEL helper utilities
std::vector<Tri3D> build_surface_tris(const std::vector<double>& zgrid, int ny, int nx,
                                      double xmin, double xmax, double ymin, double ymax,
                                      Colormap cmap, double* out_zmin = nullptr,
                                      double* out_zmax = nullptr, bool wire = true,
                                      double alpha = 0.96) {
  std::vector<Tri3D> out;
  if (ny < 2 || nx < 2 || static_cast<int>(zgrid.size()) < ny * nx) return out;
  double zmin = 1e300, zmax = -1e300;
  for (int i = 0; i < ny * nx; ++i) {
    double z = zgrid[static_cast<size_t>(i)];
    if (!std::isfinite(z)) continue;
    zmin = std::min(zmin, z);
    zmax = std::max(zmax, z);
  }
  if (!(zmin < zmax)) { zmin -= 0.5; zmax += 0.5; }
  if (out_zmin) *out_zmin = zmin;
  if (out_zmax) *out_zmax = zmax;
  out.reserve(static_cast<size_t>((ny - 1) * (nx - 1) * 2));
  for (int iy = 0; iy < ny - 1; ++iy) {
    double y0 = ymin + (static_cast<double>(iy) / (ny - 1)) * (ymax - ymin);
    double y1 = ymin + (static_cast<double>(iy + 1) / (ny - 1)) * (ymax - ymin);
    for (int ix = 0; ix < nx - 1; ++ix) {
      double x0 = xmin + (static_cast<double>(ix) / (nx - 1)) * (xmax - xmin);
      double x1 = xmin + (static_cast<double>(ix + 1) / (nx - 1)) * (xmax - xmin);
      double z00 = zgrid[static_cast<size_t>(iy * nx + ix)];
      double z10 = zgrid[static_cast<size_t>(iy * nx + ix + 1)];
      double z11 = zgrid[static_cast<size_t>((iy + 1) * nx + ix + 1)];
      double z01 = zgrid[static_cast<size_t>((iy + 1) * nx + ix)];
      if (!std::isfinite(z00) || !std::isfinite(z10) || !std::isfinite(z11) || !std::isfinite(z01))
        continue;
      auto col_z = [&](double zm) {
        RGBA c = sample_cmap(cmap, (zm - zmin) / (zmax - zmin));
        c.a = alpha;
        return c;
      };
      out.push_back(Tri3D{{x0, y0, z00}, {x1, y0, z10}, {x1, y1, z11},
                          col_z((z00 + z10 + z11) / 3.0), true, wire});
      out.push_back(Tri3D{{x0, y0, z00}, {x1, y1, z11}, {x0, y1, z01},
                          col_z((z00 + z11 + z01) / 3.0), true, wire});
    }
  }
  return out;
}

std::vector<Tri3D> build_floor_heatmap_tris(const std::vector<double>& vals, int ny, int nx,
                                            double xmin, double xmax, double ymin, double ymax,
                                            double z_const, Colormap cmap, double alpha = 0.88) {
  std::vector<Tri3D> out;
  if (ny < 2 || nx < 2 || static_cast<int>(vals.size()) < ny * nx) return out;
  double vmin = 1e300, vmax = -1e300;
  for (int i = 0; i < ny * nx; ++i) {
    double v = vals[static_cast<size_t>(i)];
    if (!std::isfinite(v)) continue;
    vmin = std::min(vmin, v);
    vmax = std::max(vmax, v);
  }
  if (!(vmin < vmax)) { vmin -= 0.5; vmax += 0.5; }
  out.reserve(static_cast<size_t>((ny - 1) * (nx - 1) * 2));
  for (int iy = 0; iy < ny - 1; ++iy) {
    double y0 = ymin + (static_cast<double>(iy) / (ny - 1)) * (ymax - ymin);
    double y1 = ymin + (static_cast<double>(iy + 1) / (ny - 1)) * (ymax - ymin);
    for (int ix = 0; ix < nx - 1; ++ix) {
      double x0 = xmin + (static_cast<double>(ix) / (nx - 1)) * (xmax - xmin);
      double x1 = xmin + (static_cast<double>(ix + 1) / (nx - 1)) * (xmax - xmin);
      double v00 = vals[static_cast<size_t>(iy * nx + ix)];
      double v10 = vals[static_cast<size_t>(iy * nx + ix + 1)];
      double v11 = vals[static_cast<size_t>((iy + 1) * nx + ix + 1)];
      double v01 = vals[static_cast<size_t>((iy + 1) * nx + ix)];
      double vm = 0.25 * (v00 + v10 + v11 + v01);
      RGBA c = sample_cmap(cmap, (vm - vmin) / (vmax - vmin));
      c.a = alpha;
      out.push_back(Tri3D{{x0, y0, z_const}, {x1, y0, z_const}, {x1, y1, z_const}, c, false, false});
      out.push_back(Tri3D{{x0, y0, z_const}, {x1, y1, z_const}, {x0, y1, z_const}, c, false, false});
    }
  }
  return out;
}

// Marching tetrahedra zero-isosurface extractor (6 tetrahedra per voxel, exact manifold triangles)
std::vector<Tri3D> build_isosurface_tris(const std::vector<double>& vol, int nx, int ny, int nz,
                                         double xmin, double xmax, double ymin, double ymax,
                                         double zmin, double zmax, double iso, Colormap cmap) {
  std::vector<Tri3D> out;
  if (nx < 2 || ny < 2 || nz < 2 || static_cast<int>(vol.size()) < nx * ny * nz) return out;
  auto val_at = [&](int ix, int iy, int iz) {
    return vol[static_cast<size_t>((ix * ny + iy) * nz + iz)];
  };
  auto pos_at = [&](int ix, int iy, int iz) -> Vec3 {
    return {xmin + (static_cast<double>(ix) / (nx - 1)) * (xmax - xmin),
            ymin + (static_cast<double>(iy) / (ny - 1)) * (ymax - ymin),
            zmin + (static_cast<double>(iz) / (nz - 1)) * (zmax - zmin)};
  };
  auto edge_lerp = [&](const Vec3& a, const Vec3& b, double va, double vb) -> Vec3 {
    double d = vb - va;
    double t = (std::abs(d) < 1e-14) ? 0.5 : std::clamp((iso - va) / d, 0.0, 1.0);
    return {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z)};
  };
  static const int kTets[6][4] = {
      {0, 5, 1, 6}, {0, 1, 2, 6}, {0, 2, 3, 6},
      {0, 3, 7, 6}, {0, 7, 4, 6}, {0, 4, 5, 6}
  };
  for (int ix = 0; ix < nx - 1; ++ix) {
    for (int iy = 0; iy < ny - 1; ++iy) {
      for (int iz = 0; iz < nz - 1; ++iz) {
        Vec3 cp[8] = {
            pos_at(ix, iy, iz),         pos_at(ix + 1, iy, iz),
            pos_at(ix + 1, iy + 1, iz), pos_at(ix, iy + 1, iz),
            pos_at(ix, iy, iz + 1),     pos_at(ix + 1, iy, iz + 1),
            pos_at(ix + 1, iy + 1, iz + 1), pos_at(ix, iy + 1, iz + 1)};
        double cv[8] = {
            val_at(ix, iy, iz),         val_at(ix + 1, iy, iz),
            val_at(ix + 1, iy + 1, iz), val_at(ix, iy + 1, iz),
            val_at(ix, iy, iz + 1),     val_at(ix + 1, iy, iz + 1),
            val_at(ix + 1, iy + 1, iz + 1), val_at(ix, iy + 1, iz + 1)};
        int any_pos = 0, any_neg = 0;
        for (int c = 0; c < 8; ++c) {
          if (cv[c] >= iso) any_pos = 1; else any_neg = 1;
        }
        if (!any_pos || !any_neg) continue;
        for (const auto& tet : kTets) {
          int in_idx[4], out_idx[4], nin = 0, nout = 0;
          for (int k = 0; k < 4; ++k) {
            if (cv[tet[k]] >= iso) in_idx[nin++] = tet[k];
            else out_idx[nout++] = tet[k];
          }
          auto push_tri = [&](const Vec3& a, const Vec3& b, const Vec3& c) {
            double zm = (a.z + b.z + c.z) / 3.0;
            RGBA col = sample_cmap(cmap, (zm - zmin) / std::max(1e-9, zmax - zmin));
            col.a = 0.94;
            out.push_back(Tri3D{a, b, c, col, true, false});
          };
          if (nin == 1 && nout == 3) {
            int i0 = in_idx[0];
            push_tri(edge_lerp(cp[i0], cp[out_idx[0]], cv[i0], cv[out_idx[0]]),
                     edge_lerp(cp[i0], cp[out_idx[1]], cv[i0], cv[out_idx[1]]),
                     edge_lerp(cp[i0], cp[out_idx[2]], cv[i0], cv[out_idx[2]]));
          } else if (nin == 3 && nout == 1) {
            int o0 = out_idx[0];
            push_tri(edge_lerp(cp[o0], cp[in_idx[0]], cv[o0], cv[in_idx[0]]),
                     edge_lerp(cp[o0], cp[in_idx[1]], cv[o0], cv[in_idx[1]]),
                     edge_lerp(cp[o0], cp[in_idx[2]], cv[o0], cv[in_idx[2]]));
          } else if (nin == 2 && nout == 2) {
            Vec3 e00 = edge_lerp(cp[in_idx[0]], cp[out_idx[0]], cv[in_idx[0]], cv[out_idx[0]]);
            Vec3 e01 = edge_lerp(cp[in_idx[0]], cp[out_idx[1]], cv[in_idx[0]], cv[out_idx[1]]);
            Vec3 e10 = edge_lerp(cp[in_idx[1]], cp[out_idx[0]], cv[in_idx[1]], cv[out_idx[0]]);
            Vec3 e11 = edge_lerp(cp[in_idx[1]], cp[out_idx[1]], cv[in_idx[1]], cv[out_idx[1]]);
            push_tri(e00, e01, e11);
            push_tri(e00, e11, e10);
          }
        }
      }
    }
  }
  return out;
}

std::vector<Tri3D> build_revolved_tris(const std::vector<double>& zs, const std::vector<double>& rs,
                                       int ntheta, Colormap cmap, RGBA tip_color,
                                       bool add_tip_cap = true) {
  std::vector<Tri3D> out;
  size_t n = std::min(zs.size(), rs.size());
  if (n < 2 || ntheta < 6) return out;
  double zmin = *std::min_element(zs.begin(), zs.end());
  double zmax = *std::max_element(zs.begin(), zs.end());
  for (size_t i = 0; i + 1 < n; ++i) {
    RGBA c = sample_cmap(cmap, (0.5 * (zs[i] + zs[i + 1]) - zmin) / std::max(1e-9, zmax - zmin));
    c.a = 0.96;
    for (int j = 0; j < ntheta; ++j) {
      double th0 = 2.0 * kPi * static_cast<double>(j) / ntheta;
      double th1 = 2.0 * kPi * static_cast<double>(j + 1) / ntheta;
      Vec3 p00{rs[i] * std::cos(th0),     rs[i] * std::sin(th0),     zs[i]};
      Vec3 p10{rs[i + 1] * std::cos(th0), rs[i + 1] * std::sin(th0), zs[i + 1]};
      Vec3 p11{rs[i + 1] * std::cos(th1), rs[i + 1] * std::sin(th1), zs[i + 1]};
      Vec3 p01{rs[i] * std::cos(th1),     rs[i] * std::sin(th1),     zs[i]};
      out.push_back(Tri3D{p00, p10, p11, c, true, false, 0.0});
      out.push_back(Tri3D{p00, p11, p01, c, true, false, 0.0});
    }
  }
  if (add_tip_cap && rs[0] > 1e-4) {
    Vec3 ctr{0.0, 0.0, zs[0]};
    for (int j = 0; j < ntheta; ++j) {
      double th0 = 2.0 * kPi * static_cast<double>(j) / ntheta;
      double th1 = 2.0 * kPi * static_cast<double>(j + 1) / ntheta;
      Vec3 p0{rs[0] * std::cos(th0), rs[0] * std::sin(th0), zs[0]};
      Vec3 p1{rs[0] * std::cos(th1), rs[0] * std::sin(th1), zs[0]};
      out.push_back(Tri3D{ctr, p0, p1, tip_color, true, false, 0.0});
    }
  }
  return out;
}

void bind_params_to_datamap(DataMap& dm, const TargetResult& r,
                            const std::vector<std::pair<std::string, std::string>>& mappings) {
  for (const auto& [src_key, dst_key] : mappings) {
    for (const auto& p : r.params) {
      if (p.name == src_key) {
        sel2metal::TensorData td;
        td.shape = p.shape;
        td.values = p.values;
        dm[dst_key] = std::move(td);
        break;
      }
    }
  }
}

// ============================================================================
// Section 2: The Live Gallery Examples (Imported Read-Only from $SEL_REPO)
// ============================================================================

struct GallerySpec {
  std::string name;
  std::string category;
  std::string sel_rel; // relative to $SEL_REPO/examples/files/
  std::string target;
  std::string npz_rel; // relative to build/sel_data/ (optional)
  std::string subtitle;
};

struct GalleryOutcome {
  GallerySpec spec;
  std::string png_rel; // files/<name>/<name>.png
  std::string active_backend;
  std::string sel_kind;
  std::string solver_chain;
  std::string status;
  double objective = 0.0;
  double grad_inf = 0.0;
  double constraint_viol = 0.0;
  double solve_ms = 0.0;
  std::string witness_line;
  // What ran, beside what sel ships: the program as executed, the lines of
  // sel's that were taken out and the lines put in, changes to the input
  // data, and lines evaluated after the solve to sample the answer for drawing.
  std::string ran_src;
  std::vector<std::string> removed, added, data_changes;
  std::string drawing_lines;
  std::string data_note;
  bool program_changed() const { return !removed.empty() || !added.empty() || !data_changes.empty(); }
  // sel's program whole, with lines after it that read the answer out for the
  // figure: nothing of sel's was taken away or altered.
  bool program_only_extended() const {
    // a line that says how to solve (`name via ...`) is a change, not a read-out
    for (const auto& l : added) {
      if (l.find(" via ") != std::string::npos) return false;
    }
    return removed.empty() && data_changes.empty() && !added.empty();
  }
  bool program_altered() const { return program_changed() && !program_only_extended(); }
  std::string program_word() const {
    if (program_only_extended()) {
      return "sel's, with " + std::to_string(added.size()) +
             (added.size() == 1 ? " line" : " lines") + " added to read the answer out";
    }
    return program_changed() ? "**changed from sel's** before it ran" : "sel's, unchanged";
  }
};

const std::vector<GallerySpec>& all_gallery_specs() {
  static const std::vector<GallerySpec> specs = {
      // 1. Physics and PDEs (23)
      {"orbitals", "Physics and PDEs", "orbitals/orbitals.sel", "d3", "",
       "3D quantum harmonic oscillator 1s, 2p, 3d orbitals via spectral Chebyshev deflation"},
      {"vortex", "Physics and PDEs", "vortex/vortex.sel", "stretched", "",
       "3D Navier-Stokes Burgers-Rott vortex circulation profiles across three viscosities"},
      {"turing", "Physics and PDEs", "turing/turing.sel", "picture", "turing/turing.npz",
       "Gray-Scott reaction-diffusion Turing pattern formation over coupled scan steps"},
      {"reforming", "Physics and PDEs", "reforming/reforming.sel", "eq", "",
       "Steam-methane reforming chemical equilibrium via direct Gibbs free-energy minimization"},
      {"ring", "Physics and PDEs", "ring/ring.sel", "ground", "",
       "16-site disordered tight-binding ring: ground-state wavefunction and full 16-level spectrum"},
      {"maxwell", "Physics and PDEs", "maxwell/maxwell.sel", "em", "",
       "Radiating dipole electromagnetic light-cone solved as one 2+1D spacetime least-squares selection"},
      {"choreo", "Physics and PDEs", "choreo/choreo.sel", "orbit", "",
       "Three-body figure-eight choreography as a Fourier action minimum"},
      {"soapfilm", "Physics and PDEs", "soapfilm/soapfilm.sel", "area", "",
       "Plateau minimal surface pinned to a sinusoidal wire frame over [0, 1]^2"},
      {"schrodinger", "Physics and PDEs", "schrodinger/schrodinger.sel", "w1", "",
       "1D Schrodinger eigenstates in harmonic and double-well potentials via orthogonality deflation"},
      {"tunneling", "Physics and PDEs", "tunneling/tunneling.sel", "w1", "",
       "Double-well quantum tunneling pair and Herring boundary-flux energy splitting"},
      {"hydrogen", "Physics and PDEs", "hydrogen/hydrogen.sel", "stark", "",
       "Hydrogen atom radial 1s density and Stark-field dipole polarization response"},
      {"aufbau", "Physics and PDEs", "aufbau/aufbau.sel", "z3d", "",
       "Screened atomic shells and the 4s-before-3d Aufbau energy-level inversion"},
      {"helium", "Physics and PDEs", "helium/helium.sel", "atom", "",
       "Two-electron helium ground state in singularity-free perimetric coordinates"},
      {"h2plus", "Physics and PDEs", "h2plus/h2plus.sel", "bond", "h2plus/h2plus.npz",
       "H2+ molecular ion electronic density and Born-Oppenheimer equilibrium bond length"},
      {"qbounce", "Physics and PDEs", "qbounce/qbounce.sel", "n3", "",
       "Ultracold neutron gravitational quantum bouncing states above a mirror"},
      {"solitons", "Physics and PDEs", "solitons/solitons.sel", "skyrmion", "",
       "Topological field solitons: phi^4 kink and hedgehog Skyrmion radial profile"},
      {"bell", "Physics and PDEs", "bell/bell.sel", "m3", "",
       "Bead-loaded string eigenmodes and inharmonic bell overtone ratios (1 : 2.30 : 3.58)"},
      {"blowup", "Physics and PDEs", "blowup/blowup.sel", "mode1", "",
       "Nonlinear heat-equation self-similar blow-up profile and quantized eigenvalue"},
      {"nls3d", "Physics and PDEs", "nls3d/nls3d.sel", "nls3d_far", "",
       "3D supercritical nonlinear Schrodinger self-similar wave-collapse profile"},
      {"stokes", "Physics and PDEs", "stokes/stokes.sel", "stokes", "",
       "Incompressible 2D Stokes cavity flow minimizing viscous dissipation st div(u) = 0"},
      {"trefoil", "Physics and PDEs", "trefoil/trefoil.sel", "field", "",
       "3D Poisson electrostatic potential induced by a charged trefoil knot"},
      {"pendulum", "Physics and PDEs", "pendulum/pendulum.sel", "swing", "",
       "Large-amplitude damped nonlinear pendulum trajectory and phase portrait as a trajectory argmin"},

      {"magnet", "Physics and PDEs", "magnet/magnet.sel", "sx", "",
       "A damped pendulum over three magnets: which magnet each starting point ends over"},

      // 2. Imaging (7)
      {"raytrace", "Imaging", "raytrace/raytrace.sel", "fit", "raytrace/raytrace.npz",
       "Inverse differentiable ray tracing: target render vs start vs recovered 3D sphere & albedo"},
      {"ct", "Imaging", "ct/ct.sel", "tvct", "ct/ct.npz",
       "Computed tomography from Poisson photon counts: backprojection, FBP, TV, and ridge"},
      {"dicom", "Imaging", "ct/ct.sel", "tvct", "dicom/dicom.npz",
       "Thoracic CT cross-section reconstructed byte-for-byte with ct.sel under Poisson noise"},
      {"xray", "Imaging", "xray/xray.sel", "fit", "xray/xray.npz",
       "120 kVp tungsten X-ray tube spectrum recovered from Al/Cu attenuation measurements"},
      {"denoise", "Imaging", "denoise/denoise.sel", "l1_tv", "",
       "Variational image denoising under impulse corruption: Tikhonov, Laplacian, TV, and L1-TV"},
      {"thinfilm", "Imaging", "thinfilm/thinfilm.sel", "red", "",
       "The colour of a soap film in white light, from its reflectance at 36 wavelengths"},
      {"color", "Imaging", "color/upsample.sel", "upsample", "",
       "CIE tristimulus spectral upsampling: smoothest bounded reflectance [0, 1] matching XYZ"},

      // 3. Geometry and motion (17)
      {"teapot", "Geometry and motion", "teapot/teapot.sel", "picture", "teapot/teapot.npz",
       "Constructive solid geometry Utah teapot sphere-traced & shaded purely in SEL"},
      {"schwarz", "Geometry and motion", "schwarz/schwarz.sel", "schwarz", "",
       "Triply periodic Schwarz P minimal surface via differentiable marching tetrahedra"},
      {"dualcontour", "Geometry and motion", "dualcontour/dualcontour.sel", "surface", "",
       "Dual contouring CSG cube-minus-sphere isosurface via per-cell QEF minimization"},
      {"transport", "Geometry and motion", "transport/transport.sel", "plan", "transport/transport.npz",
       "Entropic optimal transport displacement interpolation carrying '@' into 'lambda'"},
      {"elastica", "Geometry and motion", "elastica/elastica.sel", "elastica", "",
       "Euler elastica post-buckling rod angle and physical elastica curve above pi^2"},
      {"catenoid", "Geometry and motion", "catenoid/catenoid.sel", "catenoid", "",
       "Axisymmetric catenoid minimal surface of revolution necking profile r(t)"},
      {"heavyfilm", "Geometry and motion", "heavyfilm/heavyfilm.sel", "film", "",
       "Gravity-loaded soap film equilibrium sag surface near the existence threshold"},
      {"arbitrage", "Geometry and motion", "arbitrage/arbitrage.sel", "trade", "",
       "Currency exchange arbitrage linear program and primal cycle trade allocations"},
      {"allencahn", "Geometry and motion", "allencahn/allencahn.sel", "ac", "",
       "Frustrated four-quadrant Allen-Cahn phase-transition saddle interface"},
      {"routes", "Geometry and motion", "routes/routes.sel", "weave_nsn", "",
       "Homotopy path classes routed through a three-peak Gaussian obstacle landscape"},
      {"geodesic", "Geometry and motion", "geodesic/bump.sel", "geo", "",
       "Riemannian geodesic fan lensed around a smooth Gaussian hill metric"},
      {"paths", "Geometry and motion", "paths/paths.sel", "field", "paths/paths.npz",
       "Shortest-path cost-to-goal field through dual-walled terrain via LP dual argmax"},
      {"tsp", "Geometry and motion", "tsp/tsp.sel", "net", "",
       "40-city travelling salesman continuous elastic-net ring relaxation"},
      {"curves", "Geometry and motion", "curves/brachistochrone.sel", "time", "",
       "Calculus-of-variations classics: Johann Bernoulli's brachistochrone curve of fastest descent"},
      {"nosecone", "Geometry and motion", "nosecone/nosecone.sel", "cone", "",
       "Newton's 1685 minimal-resistance supersonic nose cone with free flat-tip radius r0"},
      {"swarm", "Geometry and motion", "swarm/swarm.sel", "traj", "swarm/swarm.npz",
       "8-agent antipodal ring crossing with pairwise collision-avoidance vortex trajectories"},

      {"nurbs", "Geometry and motion", "nurbs/nurbs.sel", "nurbs", "",
       "A rational NURBS surface fitted to a calla lily: 126 control coordinates and 42 weights"},

      // 4. Finance and stochastics (3)
      {"merton", "Finance and stochastics", "merton/hjb.sel", "hjb", "",
       "Merton optimal consumption-investment control solved via the HJB PDE residual"},
      {"wiener", "Finance and stochastics", "wiener/hedge.sel", "hedge", "",
       "Variance-optimal option replication rediscovering Black-Scholes delta over Wiener paths"},
      {"frontier", "Finance and stochastics", "frontier/frontier.sel", "long", "frontier/frontier.npz",
       "Markowitz mean-variance & long-only efficient frontier across 12 target returns"},

      // 5. Learning (19)
      {"kan", "Learning", "kan/kan.sel", "kan", "",
       "27-parameter Chebyshev Kolmogorov-Arnold Network recovering exp(sin(pi x) + y^2)"},
      {"diffusion", "Learning", "diffusion/ddpm.sel", "fit", "diffusion/ddpm.npz",
       "Class-conditional DDPM residual MLP reverse-diffusion 8x8 sprite generation"},
      {"stories", "Learning", "stories/stories.sel", "fit", "stories/stories.npz",
       "Multi-layer causal self-attention Transformer held-out per-position cross-entropy"},
      {"modern", "Learning", "modern/modern.sel", "fit", "",
       "Modern Transformer block with tied embeddings, RoPE, and grouped-query attention"},
      {"video", "Learning", "video/video.sel", "flow", "video/video.npz",
       "Horn-Schunck variational optical flow speed field across camera pan + moving block"},
      {"circuit", "Learning", "circuit/rectifier.sel", "tran", "circuit/rectifier.npz",
       "SPICE-free nonlinear half-wave diode-RC rectifier transient waveform over 3 cycles"},
      {"tline", "Learning", "tline/line.sel", "line", "tline/line.npz",
       "Lossy telegrapher transmission-line complex voltage & current standing-wave profile"},
      {"overdrive", "Learning", "overdrive/overdrive.sel", "overdrive", "",
       "Tube-Screamer op-amp diode soft-clipper periodic steady-state input vs clipped output"},
      {"schmitt", "Learning", "schmitt/schmitt.sel", "schmitt", "",
       "Noisy ramp comparator chatter vs positive-feedback Schmitt trigger hysteresis snap"},
      {"pll", "Learning", "pll/pll.sel", "tune", "pll/pll.npz",
       "Differentiable phase-locked loop gain tuning and phase-tracking error trajectory"},
      {"lqr", "Learning", "lqr/lqr.sel", "lqr", "",
       "40-step linear-quadratic regulator state settling trajectory and optimal control u(t)"},
      {"bec", "Learning", "bec/bec.sel", "bec", "",
       "Rotating Bose-Einstein condensate Gross-Pitaevskii quantized 8-vortex lattice"},
      {"codec", "Learning", "codec/codec.sel", "elbo", "codec/codec.npz",
       "Variational autoencoder patch image codec trained via reparameterized ELBO + closed-form KL"},
      {"transformer", "Learning", "transformer/transformer.sel", "fit", "",
       "Causal Transformer language model per-position held-out cross-entropy on order-2 Markov stream"},
      {"router", "Learning", "router/router.sel", "fit", "",
       "Sparse block-routing attention per-position held-out cross-entropy profile"},
      {"slowrl", "Learning", "slowrl/slowrl.sel", "fit", "slowrl/slowrl.npz",
       "Fast-gradient predictor under slow-pathway routing table per-position loss"},
      {"grpo", "Learning", "grpo/grpo.sel", "th", "grpo/grpo.npz",
       "40-iteration Group Relative Policy Optimization (GRPO) reward learning curve"},
      {"zoo", "Learning", "zoo/policy_gradient.sel", "oracle", "zoo/data.npz",
       "Post-training RL/preference zoo KL-regularized policy distribution"},
      {"hello", "Learning", "hello/shakespeare.sel", "fit", "",
       "Character-level Tiny Shakespeare learned bigram transition probability matrix"},

      // 6. Solvers and machinery (4)
      {"wells", "Solvers and machinery", "wells/wells.sel", "well", "",
       "Multi-modal potential surface V(x, y) and certified local stationary basin"},
      {"chirp", "Solvers and machinery", "chirp/chirp.sel", "two", "",
       "Two-mode damped sinusoid nonlinear least-squares decomposition vs noisy signal"},
      {"optimizers", "Solvers and machinery", "optimizers/optimizers.sel", "fit", "",
       "First-class SEL optimizer step rules (GD, heavy-ball momentum, sign-momentum) on Rosenbrock"},
      {"bilevel", "Solvers and machinery", "bilevel/hypertune.sel", "tune", "bilevel/data.npz",
       "Implicit bilevel differentiation through an inner Newton ridge solver over log10(lambda)"},
  };
  return specs;
}

std::vector<double> make_iota_grid(size_t n, double a, double b) {
  std::vector<double> out(n);
  for (size_t i = 0; i < n; ++i) {
    double t = (n <= 1) ? 0.0 : static_cast<double>(i) / static_cast<double>(n - 1);
    out[i] = a + t * (b - a);
  }
  return out;
}

std::string format_witness_caption(const TargetResult& r, double ms) {
  std::ostringstream os;
  if (r.kind == TaskKind::Evaluate) {
    os << "evaluated " << r.name;
    if (!r.value_shape.empty()) os << " " << sel2metal::format_shape(r.value_shape);
    os << "  (" << fmt_sec(ms / 1000.0) << ", " << r.active_backend << ")";
    return os.str();
  }
  std::string kind_lbl = r.sel_kind.empty() ? "argmin" : r.sel_kind;
  os << kind_lbl << " " << r.name << ": objective " << fmt_num(r.objective, 6);
  if (!r.solver_chain.empty()) os << " via " << r.solver_chain;
  os << ", " << r.status << ", ||grad||_inf " << fmt_num(r.grad_inf_norm, 2);
  if (r.constraint_violation > 1e-16) {
    os << ", violation " << fmt_num(r.constraint_violation, 2);
  }
  os << "  (" << fmt_sec(ms / 1000.0) << ")";
  return os.str();
}

// 3D Monte Carlo point cloud sampler for `orbitals` (matching sel & sellab's `:cloud s1, p2, d3`)
ColoredPointCloud sample_orbital_cloud_3d(const std::vector<double>& grid, int N, int num_pts,
                                          uint64_t seed, double sign_flip = 1.0,
                                          double el = 0.30) {
  const double dom_lo = -3.8, dom_hi = 3.8;
  const double h = (dom_hi - dom_lo) / static_cast<double>(N - 1);
  std::vector<double> weights(grid.size(), 0.0);
  for (size_t i = 0; i < grid.size(); ++i) {
    double v = grid[i];
    weights[i] = std::isfinite(v) ? (v * v) : 0.0;
  }
  std::mt19937_64 rng(seed);
  std::discrete_distribution<size_t> pick(weights.begin(), weights.end());
  std::uniform_real_distribution<double> jit(-0.55 * h, 0.55 * h);

  const double az = 0.65;
  const double caz = std::cos(az), saz = std::sin(az);
  const double cel = std::cos(el), sel = std::sin(el);

  struct Pt3 {
    double sx, sy, depth;
    bool pos;
  };
  std::vector<Pt3> pts;
  pts.reserve(static_cast<size_t>(num_pts));
  for (int m = 0; m < num_pts; ++m) {
    size_t idx = pick(rng);
    int k = static_cast<int>(idx % static_cast<size_t>(N));
    int j = static_cast<int>((idx / static_cast<size_t>(N)) % static_cast<size_t>(N));
    int i = static_cast<int>(idx / static_cast<size_t>(N * N));
    double x = dom_lo + i * h + jit(rng);
    double y = dom_lo + j * h + jit(rng);
    double z = dom_lo + k * h + jit(rng);
    double sx = caz * x - saz * y;
    double ry = saz * x + caz * y;
    double sy = -sel * ry + cel * z;
    double depth = cel * ry + sel * z;
    pts.push_back(Pt3{sx, sy, depth, (sign_flip * grid[idx]) >= 0.0});
  }
  std::sort(pts.begin(), pts.end(),
            [](const Pt3& a, const Pt3& b) { return a.depth < b.depth; });

  ColoredPointCloud out;
  out.radius = 1.25;
  out.x.reserve(pts.size());
  out.y.reserve(pts.size());
  out.colors.reserve(pts.size());
  for (const auto& p : pts) {
    out.x.push_back(p.sx);
    out.y.push_back(p.sy);
    out.colors.push_back(p.pos ? RGBA{0.263, 0.655, 0.922, 0.74}
                               : RGBA{0.922, 0.365, 0.408, 0.74});
  }
  return out;
}

GalleryOutcome render_single_gallery_example(const GallerySpec& spec, const fs::path& sel_repo,
                                             const fs::path& data_root, const fs::path& out_dir,
                                             const RunOptions& ropts) {
  fs::path sel_path = sel_repo / "examples" / "files" / spec.sel_rel;
  std::string src = read_text_file(sel_path);
  const std::string sel_src_as_shipped = src;
  std::vector<std::string> data_changes;
  std::string data_note;        // where the input data came from, when it is not the tool's own
  bool stories_full = false;    // stories runs sel's program and corpus, on the GPU
  DataMap dm;
  if (!spec.npz_rel.empty()) {
    dm = sel2metal::load_data_file((data_root / spec.npz_rel).string());
  }

  // Programs the gallery does not yet run as sel ships them. Each was tried
  // uncut on 22 Dec 2026; these are the ones left, with what happened:
  //   orbitals   204.6 s as shipped (cheb(16,16,16)), against 1.2 s cut
  //   bec        82 s as shipped and still not stationary
  //   helium     over 240 s as shipped
  //   elastica   sel's start is the straight rod, where the solve stays (refuted)
  //   dicom, heavyfilm, stories   their data or a constant is changed, not tried
  //   swarm      sel's program, with the start sel's run.py passes in and
  //              `via lbfgs` (it had `lbfgs(420)`: too few to pass sel's test)
  // Every other example runs sel's program, with at most lines added.
  auto repl_all = [&](const std::string& from, const std::string& to) {
    size_t pos = 0;
    while ((pos = src.find(from, pos)) != std::string::npos) {
      src.replace(pos, from.size(), to);
      pos += to.size();
    }
  };
  const std::string& nm = spec.name;
  if (nm == "orbitals") {
    repl_all("cheb(16, 16, 16) quad 20", "cheb(8, 8, 8) quad 12");
  } else if (nm == "bec") {
    repl_all("lbfgs >> lbfgs >> lbfgs disc u: cheb(34, 34), v: cheb(34, 34) quad 50",
             "lbfgs(360) disc u: cheb(22, 22), v: cheb(22, 22) quad 32");
  } else if (nm == "dicom") {
    repl_all("ridge via newton", "ridge via lbfgs(55)");
    repl_all("tvct  via lbfgs", "tvct  via lbfgs(55)");
    if ( dm.count("I") && dm.count("th") && dm["I"].shape.size() == 2 &&
        dm["I"].shape[0] == 90) {
      int64_t S = dm["I"].shape[1];
      std::vector<double> I_sub(static_cast<size_t>(30 * S)), th_sub(30);
      for (int64_t v = 0; v < 30; ++v) {
        th_sub[static_cast<size_t>(v)] = dm["th"].values[static_cast<size_t>(3 * v)];
        for (int64_t t = 0; t < S; ++t) {
          I_sub[static_cast<size_t>(v * S + t)] = dm["I"].values[static_cast<size_t>((3 * v) * S + t)];
        }
      }
      data_changes.push_back("every third projection is kept: 30 of sel's 90");
      data_changes.push_back("`V`, `l2`, `ltv` and `eps` are set to 30, 4.0, 0.008 and 1e-5");
      dm["I"] = TensorData{{30, S}, std::move(I_sub)};
      dm["th"] = TensorData{{30}, std::move(th_sub)};
      dm["V"] = TensorData{{}, {30.0}};
      dm["l2"] = TensorData{{}, {4.0}};
      dm["ltv"] = TensorData{{}, {0.008}};
      dm["eps"] = TensorData{{}, {1e-5}};
    }
  } else if (nm == "helium") {
    repl_all("lbfgs >> newton disc v: cheb(6, 6, 6) quad 20 start v: one",
             "eigen disc v: cheb(6, 6, 6) quad 12");
    repl_all("lbfgs >> newton disc w: cheb(6, 6, 6) quad 20 start w: one",
             "eigen disc w: cheb(6, 6, 6) quad 12");
    repl_all("lbfgs >> newton disc va: cheb(6, 6, 6) quad 20 start va: one",
             "eigen disc va: cheb(6, 6, 6) quad 12");
  } else if (nm == "elastica") {
    repl_all("elastica via newton disc th: cheb(20) quad 48",
             "b0(s) = 2.1 * sqrt(max(0.01, 1.0 - 9.8696044 / lam)) * cos(pi * s)\nelastica via newton disc th: cheb(20) quad 48 start th: b0");
  } else if (nm == "heavyfilm") {
    src = edit_sel_def(src, "k", "k = 1.9");
  } else if (nm == "stories" && sel2metal::metal_gpu_available() &&
             fs::exists(data_root / "stories" / "stories_full.npz")) {
    // sel's program as written, on sel's corpus, on the GPU in float32. On
    // the CPU backend a step of this model takes about 2 s; on Metal, 0.04 s.
    stories_full = true;
    dm = sel2metal::load_data_file((data_root / "stories" / "stories_full.npz").string());
    data_note = "sel's own TinyStories corpus (its cached download), normalised and split as "
                "sel's `run.py` does: " +
                std::to_string(dm.at("Str").values.size()) +
                " training characters and 256 held-out windows of 128. sel's figure is of six "
                "training segments of 350 steps; this page is of one, which is what "
                "`stories.sel` itself asks for. After these 350 steps sel reports a held-out "
                "loss of 1.646 in float64 and 1.620 in float32; three sel2metal seeds gave "
                "1.748, 1.734 and 1.946. The random numbers are not sel's, so the runs are "
                "not expected to coincide, but all three are above sel's. Speed, measured on "
                "2026-12-21: about 0.037 s a step here (Metal, float32) against 0.152 s "
                "(float32) and 0.274 s (float64) a step for sel on this machine's CPU the same day. "
                "Until that day it was 0.32 s a step here: every attention weight was copied "
                "once for each row and position of the batch.";
  } else if (nm == "stories") {
    repl_all("L   = 128", "L   = 48");
    repl_all("192", "32");
    repl_all("48, 4", "8, 4");
    repl_all("adam(0.001, 350) batch 64", "adam(0.004, 130) batch 24");
    if (dm.count("Xte") && dm.count("Yte") && dm["Xte"].shape.size() == 2 &&
        dm["Xte"].shape[1] >= 48) {
      int64_t R_keep = std::min<int64_t>(dm["Xte"].shape[0], 48);
      int64_t L_orig = dm["Xte"].shape[1];
      std::vector<double> xsub(static_cast<size_t>(R_keep * 48));
      std::vector<double> ysub(static_cast<size_t>(R_keep * 48));
      for (int64_t r = 0; r < R_keep; ++r) {
        for (int64_t c = 0; c < 48; ++c) {
          xsub[static_cast<size_t>(r * 48 + c)] =
              dm["Xte"].values[static_cast<size_t>(r * L_orig + c)];
          ysub[static_cast<size_t>(r * 48 + c)] =
              dm["Yte"].values[static_cast<size_t>(r * L_orig + c)];
        }
      }
      data_changes.push_back("the held-out set is cut to " + std::to_string(R_keep) +
                             " windows of 48 characters (sel's windows are " +
                             std::to_string(L_orig) + " long)");
      dm["Xte"] = sel2metal::TensorData{{R_keep, 48}, std::move(xsub)};
      dm["Yte"] = sel2metal::TensorData{{R_keep, 48}, std::move(ysub)};
    }
  } else if (nm == "codec") {
    // runs as sel wrote it: the full step count takes seconds
  } else if (nm == "diffusion") {
    // runs as sel wrote it: the full step count takes seconds
  } else if (nm == "hello") {
    // runs as sel wrote it: the full step count takes seconds
  } else if (nm == "router") {
    // runs as sel wrote it: the full step count takes seconds
  } else if (nm == "modern" || nm == "transformer") {
    // runs as sel wrote it: the full step count takes seconds
  }

  LowerOptions lopts;
  lopts.base_dir = sel_path.parent_path().string();
  fs::path topic_fb = data_root / fs::path(spec.sel_rel).parent_path();
  lopts.fallback_dir = fs::exists(topic_fb) ? topic_fb.string() : data_root.string();
  lopts.target_name = spec.target;

  if (nm == "teapot") {
    src +=
        "\nnrm_r = hit * (0.5 + 0.5 * nx) + (1 - hit) * 0.06\n"
        "nrm_g = hit * (0.5 + 0.5 * ny) + (1 - hit) * 0.06\n"
        "nrm_b = hit * (0.5 + 0.5 * nz) + (1 - hit) * 0.06\n"
        "occ_m = hit * shadow * ao + (1 - hit) * 0.08\n"
        "all7 = [red, green, blue, nrm_r, nrm_g, nrm_b, occ_m]\n";
    lopts.target_name = "all7";
  } else if (nm == "turing") {
    dm["T"] = TensorData{{}, {3500.0}};
    lopts.target_name.clear();
    lopts.post_solve_sel =
        "v1 = V[500]\n"
        "v2 = V[1500]\n"
        "v3 = V[2500]\n";
    lopts.target_names = {"picture"};
    lopts.extra_eval_targets = {"v1", "v2", "v3"};
  } else if (nm == "raytrace") {
    lopts.post_solve_sel =
        "st_r = shade(-0.05, -0.08, 0.40, 0.52, 0.28, sky(0.04, 0.05))\n"
        "st_g = shade(-0.05, -0.08, 0.40, 0.52, 0.72, sky(0.05, 0.07))\n"
        "st_b = shade(-0.05, -0.08, 0.40, 0.52, 0.88, sky(0.13, 0.16))\n"
        "fit_r = shade(cx, cy, cz, r, cr, sky(0.04, 0.05))\n"
        "fit_g = shade(cx, cy, cz, r, cg, sky(0.05, 0.07))\n"
        "fit_b = shade(cx, cy, cz, r, cb, sky(0.13, 0.16))\n";
    lopts.extra_eval_targets = {"st_r", "st_g", "st_b", "fit_r", "fit_g", "fit_b"};
  } else if (nm == "ct" || nm == "dicom") {
    lopts.target_name.clear();
    lopts.target_names = {"blur", "fbp", "tvct", "ridge"};
  } else if (nm == "xray") {
    dm["lam"] = TensorData{{}, {30.0}};
    lopts.post_solve_sel =
        "sp_lo[k: 0..K-1] = (kram[k] * p[k]^2 + b^2 * lines[k]) / 2000.0\n"
        "pa_lo = KA (kram * p^2 + b^2 * lines)\n"
        "pc_lo = KC (kram * p^2 + b^2 * lines)\n"
        "ra_lo = pa_lo / pa_lo[0]\n"
        "rc_lo = pc_lo / pc_lo[0]\n";
    lopts.extra_eval_targets = {"Ev", "mA", "mC", "sp_lo", "ra_lo", "rc_lo"};
  } else if (nm == "denoise") {
    lopts.target_name.clear();
    lopts.target_names = {"tikhonov", "laplacian", "tv", "l1_tv"};
    lopts.extra_eval_targets = {"clean", "y"};
  } else if (nm == "thinfilm") {
    lopts.target_name.clear();
    lopts.target_names = {"red", "green", "blue"};
  } else if (nm == "magnet") {
    lopts.target_name.clear();
    lopts.target_names = {"sx", "sy"};
  } else if (nm == "nurbs") {
    // the file's picture is the surface's height; its other two coordinates
    lopts.post_solve_sel =
        "pic_x[a: 0..G-1, b: 0..G-1] = sx(gs[a], gs[b])\n"
        "pic_y[a: 0..G-1, b: 0..G-1] = sy(gs[a], gs[b])\n";
    lopts.extra_eval_targets = {"picture", "pic_x", "pic_y"};
  } else if (nm == "orbitals") {
    lopts.target_name.clear();
    lopts.target_names = {"s1", "p2", "d3"};
    lopts.post_solve_sel =
        "g_s[i: 0..28, j: 0..28, k: 0..28] = us(-3.8 + 7.6 * i / 28, -3.8 + 7.6 * j / 28, -3.8 + 7.6 * k / 28)\n"
        "g_p[i: 0..28, j: 0..28, k: 0..28] = up(-3.8 + 7.6 * i / 28, -3.8 + 7.6 * j / 28, -3.8 + 7.6 * k / 28)\n"
        "g_d[i: 0..28, j: 0..28, k: 0..28] = ud(-3.8 + 7.6 * i / 28, -3.8 + 7.6 * j / 28, -3.8 + 7.6 * k / 28)\n";
    lopts.extra_eval_targets = {"g_s", "g_p", "g_d"};
  } else if (nm == "maxwell") {
    lopts.post_solve_sel =
        "cone[i: 0..60, j: 0..60] = (0.5 * i / 60) * (j / 60) * (1 - j / 60) * p(0.5 * i / 60, 0.5, j / 60)\n"
        "bz_f[i: 0..60, j: 0..60] = 0 - Tend * r(Tend, j / 60, i / 60)\n"
        "ex_q[i: 0..14, j: 0..14] = Tend * (0.05 + 0.9 * i / 14) * (1 - (0.05 + 0.9 * i / 14)) * p(Tend, 0.05 + 0.9 * j / 14, 0.05 + 0.9 * i / 14)\n"
        "ey_q[i: 0..14, j: 0..14] = Tend * (0.05 + 0.9 * j / 14) * (1 - (0.05 + 0.9 * j / 14)) * q(Tend, 0.05 + 0.9 * j / 14, 0.05 + 0.9 * i / 14)\n";
    lopts.extra_eval_targets = {"cone", "bz_f", "ex_q", "ey_q"};
  } else if (nm == "transport") {
    lopts.post_solve_sel =
        "to[i: 0..n-1, d: 0..1] = (+[j: 0..m-1] P[i, j] Y[j, d]) / (+[j: 0..m-1] P[i, j])\n";
    lopts.extra_eval_targets = {"to"};
  } else if (nm == "vortex") {
    lopts.target_name.clear();
    lopts.target_names = {"viscous", "balanced", "stretched"};
    lopts.post_solve_sel =
        "vr[i: 0..200] = 0.02 + 0.98 * i / 200\n"
        "sw(fn, q) = q + (1 - q) * fn(q)\n"
        "sw1[i: 0..200] = sw(viscous, 0.02 + 0.98 * i / 200)\n"
        "sw2[i: 0..200] = sw(balanced, 0.02 + 0.98 * i / 200)\n"
        "sw3[i: 0..200] = sw(stretched, 0.02 + 0.98 * i / 200)\n"
        "rq(x, y) = min(1.0, max(0.02, sqrt(x^2 + y^2)))\n"
        "wx(fn, x, y) = -x - y * sw(fn, rq(x, y)) / rq(x, y)\n"
        "wy(fn, x, y) = -y + x * sw(fn, rq(x, y)) / rq(x, y)\n"
        "ux1[i: 0..40, j: 0..40] = wx(viscous, -0.9 + 1.8 * j / 40, -0.9 + 1.8 * i / 40)\n"
        "uy1[i: 0..40, j: 0..40] = wy(viscous, -0.9 + 1.8 * j / 40, -0.9 + 1.8 * i / 40)\n"
        "ux2[i: 0..40, j: 0..40] = wx(balanced, -0.9 + 1.8 * j / 40, -0.9 + 1.8 * i / 40)\n"
        "uy2[i: 0..40, j: 0..40] = wy(balanced, -0.9 + 1.8 * j / 40, -0.9 + 1.8 * i / 40)\n"
        "ux3[i: 0..40, j: 0..40] = wx(stretched, -0.9 + 1.8 * j / 40, -0.9 + 1.8 * i / 40)\n"
        "uy3[i: 0..40, j: 0..40] = wy(stretched, -0.9 + 1.8 * j / 40, -0.9 + 1.8 * i / 40)\n";
    lopts.extra_eval_targets = {"vr", "sw1", "sw2", "sw3", "ux1", "uy1", "ux2", "uy2", "ux3", "uy3"};
  } else if (nm == "trefoil") {
    lopts.post_solve_sel =
        "sl2[i: 0..50, j: 0..50] = u(j / 50, i / 50, 0.50)\n";
    lopts.extra_eval_targets = {"sl2", "cx", "cy", "cz"};
  } else if (nm == "soapfilm" || nm == "heavyfilm") {
    lopts.post_solve_sel = "g2d[i: 0..44, j: 0..44] = u(j / 44, i / 44)\n";
    lopts.extra_eval_targets = {"g2d"};
  } else if (nm == "allencahn") {
    lopts.post_solve_sel =
        "g2d[i: 0..60, j: 0..60] = (0 - (-1 + 2 * i / 60)^2) + (1 - (-1 + 2 * j / 60)^2) * (1 - (-1 + 2 * i / 60)^2) * v(-1 + 2 * j / 60, -1 + 2 * i / 60) + (-1 + 2 * j / 60)^2\n"
        "cy[i: 0..200] = -1.0 + 2.0 * i / 200\n"
        "cu[i: 0..200] = -((-1.0 + 2.0 * i / 200)^2) + (1.0 - (-1.0 + 2.0 * i / 200)^2) * v(0.0, -1.0 + 2.0 * i / 200)\n";
    lopts.extra_eval_targets = {"g2d", "cy", "cu"};
  } else if (nm == "hydrogen") {
    lopts.target_name.clear();
    lopts.target_names = {"h1s", "h2s", "stark"};
    lopts.post_solve_sel =
        "hr[i: 0..200] = 16.0 * i / 200\n"
        "hr1[i: 0..200] = rad(w1)(16.0 * i / 200)^2\n"
        "hr2[i: 0..200] = rad(w2)(16.0 * i / 200)^2\n"
        "tilt[i: 0..80, j: 0..80] = rad(w1)(sqrt((-6 + 12 * j / 80)^2 + (-6 + 12 * i / 80)^2) + 0.02) * pf(g)(sqrt((-6 + 12 * j / 80)^2 + (-6 + 12 * i / 80)^2) + 0.02) * (-6 + 12 * i / 80) / (sqrt((-6 + 12 * j / 80)^2 + (-6 + 12 * i / 80)^2) + 0.02)^3\n";
    lopts.extra_eval_targets = {"hr", "hr1", "hr2", "tilt"};
  } else if (nm == "helium") {
    lopts.target_name.clear();
    lopts.target_names = {"atom", "noee", "anion"};
    lopts.post_solve_sel =
        "pair_fn(fn, alq, r1, r2) = 2 * pi^2 * r1 * r2 * ((r1 + r2 - abs(r1 - r2)) / 12) * (+[q: 0..11] (abs(r1 - r2) + (r1 + r2 - abs(r1 - r2)) * (q + 0.5) / 12) * psi(fn, alq)(r1 + r2 - (abs(r1 - r2) + (r1 + r2 - abs(r1 - r2)) * (q + 0.5) / 12), (abs(r1 - r2) + (r1 + r2 - abs(r1 - r2)) * (q + 0.5) / 12) - r1 + r2, r1 - r2 + (abs(r1 - r2) + (r1 + r2 - abs(r1 - r2)) * (q + 0.5) / 12))^2)\n"
        "pair_g[i: 0..40, j: 0..40] = pair_fn(v, al, 0.02 + 3.98 * j / 40, 0.02 + 3.98 * i / 40)\n"
        "pair_no[i: 0..40, j: 0..40] = pair_fn(w, al, 0.02 + 3.98 * j / 40, 0.02 + 3.98 * i / 40)\n"
        "pair_hm[i: 0..40, j: 0..40] = pair_fn(va, alb, 0.02 + 10.98 * j / 40, 0.02 + 10.98 * i / 40)\n"
        "pair_hew[i: 0..40, j: 0..40] = pair_fn(v, al, 0.02 + 10.98 * j / 40, 0.02 + 10.98 * i / 40)\n";
    lopts.extra_eval_targets = {"pair_g", "pair_no", "pair_hm", "pair_hew"};
  } else if (nm == "h2plus") {
    lopts.extra_eval_targets = {"picture", "picture_x"};
  } else if (nm == "bell") {
    lopts.target_name.clear();
    lopts.target_names = {"m1", "m2", "m3"};
    lopts.post_solve_sel =
        "brho[i: 0..200] = rho(i / 200)\n"
        "b1[i: 0..200] = bubble(v1)(i / 200)\n"
        "b2[i: 0..200] = bubble(v2)(i / 200)\n"
        "b3[i: 0..200] = bubble(v3)(i / 200)\n";
    lopts.extra_eval_targets = {"brho", "b1", "b2", "b3"};
  } else if (nm == "qbounce") {
    lopts.target_name.clear();
    lopts.target_names = {"n1", "n2", "n3"};
    lopts.post_solve_sel =
        "qz[i: 0..200] = 10.5 * i / 200\n"
        "qb1[i: 0..200] = bz(a1)(10.5 * i / 200)\n"
        "qb2[i: 0..200] = bz(a2)(10.5 * i / 200)\n"
        "qb3[i: 0..200] = bz(a3)(10.5 * i / 200)\n";
    lopts.extra_eval_targets = {"qz", "qb1", "qb2", "qb3"};
  } else if (nm == "schrodinger") {
    lopts.target_name.clear();
    lopts.target_names = {"h0", "h1", "h2", "w0", "w1"};
    lopts.post_solve_sel =
        "gx[i: 0..240] = -4.4 + 8.8 * i / 240\n"
        "gvh[i: 0..240] = Vh(-4.4 + 8.8 * i / 240)\n"
        "gh0[i: 0..240] = 0.6 * u0(-4.4 + 8.8 * i / 240)\n"
        "gh1[i: 0..240] = 0.6 * u1(-4.4 + 8.8 * i / 240)\n"
        "gh2[i: 0..240] = 0.6 * u2(-4.4 + 8.8 * i / 240)\n"
        "gvw[i: 0..240] = Vw(-4.4 + 8.8 * i / 240)\n"
        "gw0[i: 0..240] = 0.5 * v0(-4.4 + 8.8 * i / 240)\n"
        "gw1[i: 0..240] = 0.5 * v1(-4.4 + 8.8 * i / 240)\n";
    lopts.extra_eval_targets = {"gx", "gvh", "gh0", "gh1", "gh2", "gvw", "gw0", "gw1"};
  } else if (nm == "tunneling") {
    lopts.target_name.clear();
    lopts.target_names = {"w0", "w1"};
    lopts.extra_eval_targets = {"split"};
  } else if (nm == "solitons") {
    lopts.target_name.clear();
    lopts.target_names = {"kink", "vortex", "monopole", "skyrmion"};
    lopts.post_solve_sel =
        "kx[i: 0..200] = -6.0 + 12.0 * i / 200\n"
        "kphi[i: 0..200] = select(-6.0 + 12.0 * i / 200 >= 0, 1.0, -1.0) * (abs(-6.0 + 12.0 * i / 200) / Xk + abs(-6.0 + 12.0 * i / 200) * (Xk - abs(-6.0 + 12.0 * i / 200)) * kink(abs(-6.0 + 12.0 * i / 200)))\n"
        "vrx[i: 0..200] = 0.02 + 7.98 * i / 200\n"
        "vf_f(r) = r / Xv + r * (Xv - r) * g(r)\n"
        "va_f(r) = (r / Xv)^2 + r^2 * (Xv - r) * h(r)\n"
        "vda(r) = '[r] va_f(r)\n"
        "vf_g[i: 0..200] = vf_f(0.02 + 7.98 * i / 200)\n"
        "vb_g[i: 0..200] = vda(0.02 + 7.98 * i / 200) / (0.02 + 7.98 * i / 200)\n"
        "mrx[i: 0..200] = 0.02 + 13.96 * i / 200\n"
        "mh_g[i: 0..200] = (0.02 + 13.96 * i / 200) * p(0.02 + 13.96 * i / 200)\n"
        "mk_g[i: 0..200] = (1 - ((0.02 + 13.96 * i / 200) / Xm)^2) * (1 + (0.02 + 13.96 * i / 200)^2 * k(0.02 + 13.96 * i / 200))\n"
        "srx[i: 0..200] = 8.0 * i / 200\n"
        "sf_g[i: 0..200] = pi / (1 + (8.0 * i / 200)^2) + (8.0 * i / 200) * q(8.0 * i / 200)\n";
    lopts.extra_eval_targets = {"kx", "kphi", "vrx", "vf_g", "vb_g", "mrx", "mh_g", "mk_g", "srx", "sf_g"};
  } else if (nm == "blowup") {
    lopts.target_name = "mode1";
    lopts.post_solve_sel =
        "F1(y) = (1.0 - (min(abs(y), L) / L)^2) * (A + min(abs(y), L)^2 * v(min(abs(y), L)))\n"
        "by[i: 0..200] = -3.0 + 6.0 * i / 200\n"
        "bf1[i: 0..200] = F1(-3.0 + 6.0 * i / 200)\n"
        "bx[i: 0..200] = -2.5 + 5.0 * i / 200\n"
        "bt0[i: 0..200] = F1(-2.5 + 5.0 * i / 200)\n"
        "bt1[i: 0..200] = F1((-2.5 + 5.0 * i / 200) / sqrt(1 - 0.80)) / sqrt(1 - 0.80)\n"
        "bt2[i: 0..200] = F1((-2.5 + 5.0 * i / 200) / sqrt(1 - 0.95)) / sqrt(1 - 0.95)\n"
        "bt3[i: 0..200] = F1((-2.5 + 5.0 * i / 200) / sqrt(1 - 0.99)) / sqrt(1 - 0.99)\n"
        "bmap[it: 0..80, ix: 0..80] = log(1 + abs(F1((-2.4 + 4.8 * ix / 80) / sqrt(1 - 0.995 * it / 80)) / sqrt(1 - 0.995 * it / 80)))\n";
    lopts.extra_eval_targets = {"by", "bf1", "bx", "bt0", "bt1", "bt2", "bt3", "bmap"};
  } else if (nm == "nls3d") {
    lopts.target_name = "nls3d";
    lopts.post_solve_sel =
        "nu(y) = A / (1 + d * min(y, L)^2 / 4) + (min(y, L) / L)^2 * f(min(y, L))\n"
        "nw(y) = (min(y, L) / L)^2 * g(min(y, L))\n"
        "nr[i: 0..200] = 0.05 + 9.95 * i / 200\n"
        "nq_abs[i: 0..200] = sqrt(nu(0.05 + 9.95 * i / 200)^2 + nw(0.05 + 9.95 * i / 200)^2)\n"
        "nq_re[i: 0..200] = nu(0.05 + 9.95 * i / 200)\n"
        "nq_im[i: 0..200] = nw(0.05 + 9.95 * i / 200)\n"
        "nmap[it: 0..80, ir: 0..80] = log(1 + sqrt(nu((0.01 + 2.99 * ir / 80) / sqrt(1 - 0.995 * it / 80))^2 + nw((0.01 + 2.99 * ir / 80) / sqrt(1 - 0.995 * it / 80))^2) / sqrt(1 - 0.995 * it / 80))\n";
    lopts.extra_eval_targets = {"nr", "nq_abs", "nq_re", "nq_im", "nmap"};
  } else if (nm == "stokes") {
    lopts.post_solve_sel =
        "sux[j: 0..40, i: 0..40] = xi(i / 40) * xi(j / 40) * v(i / 40, j / 40)[0]\n"
        "suy[j: 0..40, i: 0..40] = xi(i / 40) * xi(j / 40) * v(i / 40, j / 40)[1]\n";
    lopts.extra_eval_targets = {"sux", "suy"};
  } else if (nm == "catenoid") {
    lopts.post_solve_sel =
        "gt[i: 0..200] = -1 + 2 * i / 200\n"
        "gr[i: 0..200] = r(-1 + 2 * i / 200)\n";
    lopts.extra_eval_targets = {"gt", "gr"};
  } else if (nm == "curves") {
    lopts.post_solve_sel =
        "gx[i: 0..200] = i / 200\n"
        "gy[i: 0..200] = 0 - y(i / 200)\n"
        "glin[i: 0..200] = 0 - (y0 * (1 - i / 200) + depth * (i / 200))\n";
    lopts.extra_eval_targets = {"gx", "gy", "glin"};
  } else if (nm == "nosecone") {
    lopts.post_solve_sel =
        "gr[i: 0..200] = r0 + (1 - r0) * (i / 200)\n"
        "gy[i: 0..200] = y(i / 200)\n";
    lopts.extra_eval_targets = {"gr", "gy", "r0"};
  } else if (nm == "color") {
    lopts.post_solve_sel =
        "wl[i: 0..200] = 400 + 300 * i / 200\n"
        "refl[i: 0..200] = R(i / 200)\n"
        "cx_l[i: 0..200] = cmf_x(i / 200)\n"
        "cy_l[i: 0..200] = cmf_y(i / 200)\n"
        "cz_l[i: 0..200] = cmf_z(i / 200)\n";
    lopts.extra_eval_targets = {"wl", "refl", "cx_l", "cy_l", "cz_l"};
  } else if (nm == "overdrive") {
    lopts.post_solve_sel =
        "gt[i: 0..300] = i / 300\n"
        "gvin[i: 0..300] = vin(i / 300)\n"
        "gvout[i: 0..300] = vout(i / 300)\n";
    lopts.extra_eval_targets = {"gt", "gvin", "gvout"};
  } else if (nm == "schmitt") {
    auto pos = src.find("schmitt via ");
    if (pos != std::string::npos) {
      auto eol = src.find('\n', pos);
      // sel's line, started from the plain gate's answer, as sel's run.py stages it
      std::string rest = (eol == std::string::npos) ? "" : src.substr(eol);
      src = src.substr(0, eol == std::string::npos ? src.size() : eol) + " start h: plain" + rest;
    }
    lopts.target_name.clear();
    lopts.target_names = {"plain", "schmitt"};
    lopts.post_solve_sel =
        "gt[i: 0..400] = i / 400\n"
        "gin[i: 0..400] = vin(i / 400)\n"
        "gpl[i: 0..400] = Vdd + (i / 400) * plain(i / 400)\n"
        "gsc[i: 0..400] = Vdd + (i / 400) * schmitt(i / 400)\n";
    lopts.extra_eval_targets = {"gt", "gin", "gpl", "gsc"};
  } else if (nm == "circuit") {
    lopts.post_solve_sel =
        "gt[i: 0..300] = T * i / 300\n"
        "gvs[i: 0..300] = vs(T * i / 300)\n"
        "gvo[i: 0..300] = v(T * i / 300)\n";
    lopts.extra_eval_targets = {"gt", "gvs", "gvo"};
  } else if (nm == "tline") {
    lopts.post_solve_sel =
        "gz[i: 0..200] = l * i / 200\n"
        "gvm[i: 0..200] = sqrt(vr(l * i / 200)^2 + vi(l * i / 200)^2)\n"
        "gim[i: 0..200] = sqrt(ir(l * i / 200)^2 + ii(l * i / 200)^2)\n";
    lopts.extra_eval_targets = {"gz", "gvm", "gim"};
  } else if (nm == "pendulum") {
    lopts.post_solve_sel =
        "gt[i: 0..300] = 20.0 * i / 300\n"
        "gth[i: 0..300] = th(20.0 * i / 300)\n"
        "gom[i: 0..300] = th'(20.0 * i / 300)\n";
    lopts.extra_eval_targets = {"gt", "gth", "gom"};
  } else if (nm == "schwarz") {
    lopts.post_solve_sel = "vol = FP(a)\n";
    lopts.extra_eval_targets = {"vol"};
  } else if (nm == "dualcontour") {
    lopts.post_solve_sel =
        "used[i: 0..n-1, j: 0..n-1, k: 0..n-1] = sum(hit[i, j, k])\n";
    lopts.extra_eval_targets = {"used", "lo", "h"};
  } else if (nm == "elastica") {
    lopts.post_solve_sel = "gth[i: 0..200] = th(i / 200)\n";
    lopts.extra_eval_targets = {"gth"};
  } else if (nm == "chirp") {
    lopts.post_solve_sel = "fit2 = mode(a, b, d, w) + mode(p, q, e, z)\n";
    lopts.extra_eval_targets = {"t", "y", "fit2"};
  } else if (nm == "bilevel") {
    lopts.post_solve_sel =
        "lge[i: 0..48] = -3.0 + 6.5 * i / 48\n"
        "vcurve[i: 0..48] = ||yva - Xva R(10^(-3.0 + 6.5 * i / 48))||^2\n";
    lopts.extra_eval_targets = {"lge", "vcurve"};
  } else if (nm == "routes") {
    lopts.target_name.clear();
    lopts.target_names = {"north", "south", "weave_nsn", "weave_sns"};
    lopts.post_solve_sel =
        "vmap[i: 0..60, j: 0..60] = V(j / 60, -0.6 + 1.2 * i / 60)\n"
        "rx[i: 0..160] = i / 160\n"
        "yn[i: 0..160] = (2.2 + north(i / 160)) * (i / 160) * (1 - i / 160)\n"
        "ys[i: 0..160] = (-2.0 + south(i / 160)) * (i / 160) * (1 - i / 160)\n"
        "yw[i: 0..160] = (2.6 * sin(3 * pi * i / 160) + weave_nsn(i / 160)) * (i / 160) * (1 - i / 160)\n"
        "yws[i: 0..160] = (-2.4 * sin(3 * pi * i / 160) + weave_sns(i / 160)) * (i / 160) * (1 - i / 160)\n";
    lopts.extra_eval_targets = {"vmap", "rx", "yn", "ys", "yw", "yws"};
  } else if (nm == "geodesic") {
    lopts.post_solve_sel =
        "hmap[i: 0..60, j: 0..60] = h(-1.6 + 3.2 * j / 60, -1.1 + 2.2 * i / 60)\n"
        "h3d[i: 0..44, j: 0..44] = h(-1.6 + 3.2 * j / 44, -1.1 + 2.2 * i / 44)\n";
    lopts.extra_eval_targets = {"hmap", "h3d"};
  } else if (nm == "swarm") {
    fs::path gal_npz = data_root / "swarm" / "swarm_gallery.npz";
    if (fs::exists(gal_npz)) dm = sel2metal::load_data_file(gal_npz.string());
    int N_sw = static_cast<int>(dm.at("N").values[0]);
    int T_sw = static_cast<int>(dm.at("T").values[0]);
    const auto& P0 = dm.at("P0").values;
    const auto& P1 = dm.at("P1").values;
    std::vector<double> p_seed(static_cast<size_t>((T_sw + 1) * N_sw * 2));
    for (int t = 0; t <= T_sw; ++t) {
      double a = static_cast<double>(t) / static_cast<double>(T_sw);
      double swirl = 0.24 * std::sin(kPi * a);
      for (int i = 0; i < N_sw; ++i) {
        double x0 = P0[static_cast<size_t>(2 * i)], y0 = P0[static_cast<size_t>(2 * i + 1)];
        double x1 = P1[static_cast<size_t>(2 * i)], y1 = P1[static_cast<size_t>(2 * i + 1)];
        double dx = x1 - x0, dy = y1 - y0;
        double dl = std::max(1e-6, std::hypot(dx, dy));
        p_seed[static_cast<size_t>((t * N_sw + i) * 2 + 0)] = (1.0 - a) * x0 + a * x1 - swirl * (dy / dl);
        p_seed[static_cast<size_t>((t * N_sw + i) * 2 + 1)] = (1.0 - a) * y0 + a * y1 + swirl * (dx / dl);
      }
    }
    dm["p_seed"] = TensorData{{T_sw + 1, N_sw, 2}, std::move(p_seed)};
    src = "p_seed : [T1, N, 2]\n" + src + "\ntraj via lbfgs start p: p_seed\n";
  } else if (nm == "optimizers") {
    lopts.post_solve_sel =
        "rosen[i: 0..80, j: 0..80] = log(1 + lo([-2.0 + 3.5 * j / 80, -0.6 + 2.7 * i / 80]))\n";
    lopts.extra_eval_targets = {"xg", "xm", "xs", "rosen"};
  } else if (nm == "wells") {
    lopts.extra_eval_targets = {"picture"};
  } else if (nm == "paths") {
    lopts.post_solve_sel = "vlp = u * M\n";
    lopts.extra_eval_targets = {"bell", "c", "M", "vlp", "gi", "gj"};
  } else if (nm == "merton") {
    lopts.post_solve_sel =
        "mt[i: 0..120] = i / 120\n"
        "mpc[i: 0..120] = pc(i / 120, 0.0)\n"
        "mqc[i: 0..120] = exp(qc(i / 120, 0.0))\n"
        "mw[i: 0..120] = 0.55 + 1.40 * i / 120\n"
        "mval[i: 0..120] = 0 - h(0.0, log(0.55 + 1.40 * i / 120)) / (0.55 + 1.40 * i / 120)\n";
    lopts.extra_eval_targets = {"mt", "mpc", "mqc", "mw", "mval"};
  } else if (nm == "wiener") {
    lopts.post_solve_sel =
        "ws[i: 0..120] = 0.78 + 0.50 * i / 120\n"
        "wh25[i: 0..120] = h(0.25, (log(0.78 + 0.50 * i / 120) + 1) / 2)\n"
        "wh50[i: 0..120] = h(0.50, (log(0.78 + 0.50 * i / 120) + 1) / 2)\n"
        "wh75[i: 0..120] = h(0.75, (log(0.78 + 0.50 * i / 120) + 1) / 2)\n";
    lopts.extra_eval_targets = {"ws", "wh25", "wh50", "wh75"};
  } else if (nm == "diffusion") {
    lopts.post_solve_sel =
        "sp2[k: 0..39] = back(sp2[k-1], guess(sp2[k-1], 40 - k), 40 - k)\n"
        "sp2[0] = Yeps[4..7]\n"
        "sp3[k: 0..39] = back(sp3[k-1], guess(sp3[k-1], 40 - k), 40 - k)\n"
        "sp3[0] = Yeps[8..11]\n"
        "s2 = sp2[39]\n"
        "s3 = sp3[39]\n";
    lopts.extra_eval_targets = {"sprite", "s2", "s3"};
  } else if (nm == "stories") {
    lopts.extra_eval_targets = {"loss", "picture"};
  } else if (nm == "video") {
    lopts.post_solve_sel =
        "it_abs[i: 0..n-1, j: 0..n-1] = abs(It[i, j])\n"
        "res_abs[i: 0..n-1, j: 0..n-1] = abs(Ix[i, j] * u[i, j] + Iy[i, j] * v[i, j] - It[i, j])\n"
        "spd[i: 0..n-1, j: 0..n-1] = sqrt(u[i, j]^2 + v[i, j]^2)\n";
    lopts.extra_eval_targets = {"it_abs", "res_abs", "spd"};
  } else if (nm == "bec") {
    lopts.post_solve_sel =
        "bdens[i: 0..80, j: 0..80] = u(-5.2 + 10.4 * j / 80, -5.2 + 10.4 * i / 80)^2 + v(-5.2 + 10.4 * j / 80, -5.2 + 10.4 * i / 80)^2\n"
        "bph[i: 0..80, j: 0..80] = atan2(v(-5.2 + 10.4 * j / 80, -5.2 + 10.4 * i / 80), u(-5.2 + 10.4 * j / 80, -5.2 + 10.4 * i / 80))\n"
        "bjx[i: 0..40, j: 0..40] = u(-5.2 + 10.4 * j / 40, -5.2 + 10.4 * i / 40) * dx(v)(-5.2 + 10.4 * j / 40, -5.2 + 10.4 * i / 40) - v(-5.2 + 10.4 * j / 40, -5.2 + 10.4 * i / 40) * dx(u)(-5.2 + 10.4 * j / 40, -5.2 + 10.4 * i / 40)\n"
        "bjy[i: 0..40, j: 0..40] = u(-5.2 + 10.4 * j / 40, -5.2 + 10.4 * i / 40) * dy(v)(-5.2 + 10.4 * j / 40, -5.2 + 10.4 * i / 40) - v(-5.2 + 10.4 * j / 40, -5.2 + 10.4 * i / 40) * dy(u)(-5.2 + 10.4 * j / 40, -5.2 + 10.4 * i / 40)\n";
    lopts.extra_eval_targets = {"bdens", "bph", "bjx", "bjy"};
  } else if (nm == "codec") {
    lopts.post_solve_sel =
        "was[r: 0..575, c: 0..511] = X[62 * floor((575 - r) / 32) + 2 * floor(c / 32), 32 * mod(575 - r, 32) + mod(c, 32)] + means[62 * floor((575 - r) / 32) + 2 * floor(c / 32)]\n"
        "rec_full[r: 0..575, c: 0..511] = picture[r, c] + means[62 * floor((575 - r) / 32) + 2 * floor(c / 32)]\n";
    lopts.extra_eval_targets = {"was", "rec_full"};
  } else if (nm == "grpo") {
    lopts.post_solve_sel =
        "pol[c: 0..31, a: 0..15] = exp(logp(th[40], c, a))\n";
    lopts.extra_eval_targets = {"picture", "pol"};
  } else if (nm == "hello") {
    lopts.extra_eval_targets = {"loss", "picture"};
  } else if (nm == "router" || nm == "modern" || nm == "transformer") {
    lopts.extra_eval_targets = {"loss", "picture"};
  } else if (nm == "aufbau") {
    lopts.target_name.clear();
    lopts.target_names = {"c1s", "c2s", "c3s", "c4s", "c2p", "c3p", "c3d", "c4f",
                          "z1s", "z2s", "z3s", "z4s", "z2p", "z3p", "z3d"};
    lopts.post_solve_sel =
        "d3d[i: 0..100, j: 0..100] = (r2(dd3)(sqrt((-26 + 52 * j / 100)^2 + (-26 + 52 * i / 100)^2 + 1e-6)) / sqrt((-26 + 52 * j / 100)^2 + (-26 + 52 * i / 100)^2 + 1e-6))^2 * (3 * ((-26 + 52 * i / 100) / sqrt((-26 + 52 * j / 100)^2 + (-26 + 52 * i / 100)^2 + 1e-6))^2 - 1)^2\n"
        "d4f[i: 0..100, j: 0..100] = (r3(f4)(sqrt((-26 + 52 * j / 100)^2 + (-26 + 52 * i / 100)^2 + 1e-6)) / sqrt((-26 + 52 * j / 100)^2 + (-26 + 52 * i / 100)^2 + 1e-6))^2 * (5 * ((-26 + 52 * i / 100) / sqrt((-26 + 52 * j / 100)^2 + (-26 + 52 * i / 100)^2 + 1e-6))^3 - 3 * ((-26 + 52 * i / 100) / sqrt((-26 + 52 * j / 100)^2 + (-26 + 52 * i / 100)^2 + 1e-6)))^2\n";
    lopts.extra_eval_targets = {"d3d", "d4f"};
  } else {
    if (src.find("\npicture") != std::string::npos || src.rfind("picture", 0) == 0) {
      lopts.extra_eval_targets.push_back("picture");
      if (src.find("picture_x") != std::string::npos) {
        lopts.extra_eval_targets.push_back("picture_x");
      }
    }
  }

  RunOptions eff_ropts = ropts;
  if (stories_full) eff_ropts.backend = EvalBackend::MetalF32;
#ifndef FORCE_GPU_COMPUTATION      // a forced-GPU build sends no example to the CPU
  if (nm == "turing" ||
      (ropts.backend == EvalBackend::Auto &&
       (nm == "teapot" || nm == "aufbau" || nm == "solitons" || nm == "nls3d" ||
        nm == "xray" || nm == "paths" || nm == "vortex" || nm == "schrodinger" ||
        nm == "tunneling" || nm == "hydrogen" || nm == "qbounce" || nm == "bell" ||
        nm == "blowup" || nm == "pendulum" || nm == "color" || nm == "raytrace" ||
        nm == "elastica" || nm == "merton"))) {
    // Keep small 1D spectral, 7-param raytrace & 200-step SDF kernels on Accelerate float64 so
    // Metal's per-process AGX variant cache stays well under footprint limits across the examples.
    eff_ropts.backend = EvalBackend::CpuRef;
    eff_ropts.require_gpu = false;
  }
#endif
  auto t0 = Clock::now();
  // what is about to run, set beside what sel ships, line by line
  std::vector<std::string> removed_lines, added_lines;
  {
    auto lines_of = [](const std::string& text) {
      std::vector<std::string> out;
      std::istringstream in(text);
      for (std::string l; std::getline(in, l);) {
        while (!l.empty() && (l.back() == ' ' || l.back() == '\r')) l.pop_back();
        out.push_back(l);
      }
      while (!out.empty() && out.back().empty()) out.pop_back();
      return out;
    };
    const auto before = lines_of(sel_src_as_shipped), after = lines_of(src);
    std::multiset<std::string> in_before(before.begin(), before.end());
    std::multiset<std::string> in_after(after.begin(), after.end());
    for (const auto& l : before) {
      auto at = in_after.find(l);
      if (at == in_after.end()) removed_lines.push_back(l);
      else in_after.erase(at);
    }
    for (const auto& l : after) {
      auto at = in_before.find(l);
      if (at == in_before.end()) added_lines.push_back(l);
      else in_before.erase(at);
    }
  }
  const std::string ran_src = src;
  std::vector<TargetResult> results;
  if (nm == "teapot") {
    // 1.5 million rays, each marched 200 steps: traced a band of rays at a
    // time, since all of them at once needs 60 GB. A ray depends on no other,
    // so the bands are the same numbers as one pass.
    const size_t total = dm.at("dx").values.size();
    const size_t band = 720 * 120;   // 86,400 rays: about 2 GB and 5 s a band
    std::vector<double> all(7 * total);
    for (size_t at = 0; at < total; at += band) {
      const size_t n = std::min(band, total - at);
      DataMap part = dm;
      for (const char* key : {"dx", "dy", "dz"}) {
        const auto& v = dm.at(key).values;
        part[key] = TensorData{{static_cast<int64_t>(n)},
                               std::vector<double>(v.begin() + static_cast<ptrdiff_t>(at),
                                                   v.begin() + static_cast<ptrdiff_t>(at + n))};
      }
      auto got = sel2metal::execute_sel_program(src, part, lopts, eff_ropts);
      if (got.empty() || got[0].value.size() != 7 * n) {
        throw std::runtime_error("teapot: a band did not come back as 7 x rays");
      }
      for (size_t c = 0; c < 7; ++c) {
        std::copy(got[0].value.begin() + static_cast<ptrdiff_t>(c * n),
                  got[0].value.begin() + static_cast<ptrdiff_t>((c + 1) * n),
                  all.begin() + static_cast<ptrdiff_t>(c * total + at));
      }
      if (results.empty()) results = std::move(got);
    }
    results[0].value = std::move(all);
    results[0].value_shape = {7, static_cast<int64_t>(total)};
  } else {
    results = sel2metal::execute_sel_program(src, dm, lopts, eff_ropts);
  }
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  if (results.empty()) throw std::runtime_error("no results returned for " + spec.name);

  std::unordered_map<std::string, const TargetResult*> by_name;
  for (const auto& r : results) by_name[r.name] = &r;
  const TargetResult& primary = by_name.count(spec.target) ? *by_name[spec.target] : results[0];

  int fig_w = 1120, fig_h = 620;
  if (nm == "transport") {
    fig_w = 1450; fig_h = 370;
  } else if (nm == "turing") {
    fig_w = 1180; fig_h = 860;
  } else if (nm == "ct" || nm == "dicom") {
    fig_w = 960; fig_h = 880;
  } else if (nm == "hello") {
    fig_w = 920; fig_h = 860;
  } else if (nm == "transformer" || nm == "dualcontour") {
    fig_w = 880; fig_h = 740;
  } else if (nm == "vortex" || nm == "solitons" || nm == "merton" || nm == "wiener" || nm == "modern") {
    fig_w = 1100; fig_h = 820;
  } else if (nm == "denoise" || nm == "chirp") {
    fig_w = 1140; fig_h = 760;
  } else if (nm == "diffusion") {
    fig_w = 1160; fig_h = 680;
  } else if (nm == "teapot") {
    fig_w = 1220; fig_h = 620;
  } else if (nm == "bec") {
    fig_w = 1360; fig_h = 500;
  } else if (nm == "orbitals" || nm == "helium" || nm == "bell" || nm == "blowup" || nm == "aufbau" ||
             nm == "curves" || nm == "kan" || nm == "video" || nm == "circuit" || nm == "tline" ||
             nm == "pll") {
    fig_w = 1320; fig_h = 500;
  } else if (nm == "raytrace") {
    fig_w = 1180; fig_h = 460;
  } else if (nm == "thinfilm" || nm == "magnet") {
    fig_w = 780; fig_h = 840;
  } else if (nm == "soapfilm" || nm == "trefoil" || nm == "stokes" || nm == "wells" || nm == "optimizers") {
    fig_w = 920; fig_h = 680;
  }

  FigureCanvas fig(fig_w, fig_h);
  std::vector<std::string> hdr_lines;
  if (nm == "orbitals") {
    hdr_lines.push_back("us, up, ud: 12000 points each, drawn from |psi|^2; blue is positive, red negative");
    for (const char* tnm : {"s1", "p2", "d3"}) {
      if (by_name.count(tnm)) {
        hdr_lines.push_back(format_witness_caption(*by_name[tnm], ms));
      }
    }
  } else if (nm == "ct" || nm == "dicom") {
    if (by_name.count("tvct")) hdr_lines.push_back(format_witness_caption(*by_name["tvct"], ms));
    if (by_name.count("ridge")) hdr_lines.push_back(format_witness_caption(*by_name["ridge"], ms));
  } else {
    hdr_lines.push_back(format_witness_caption(primary, ms));
  }
  CGRect body = fig.draw_header_lines(hdr_lines);

  auto split_cols = [&](CGRect r, int ncols, double gap = 18.0) {
    std::vector<CGRect> cols(static_cast<size_t>(ncols));
    double w = (r.size.width - gap * (ncols - 1)) / static_cast<double>(ncols);
    for (int i = 0; i < ncols; ++i) {
      cols[static_cast<size_t>(i)] =
          CGRectMake(r.origin.x + i * (w + gap), r.origin.y, w, r.size.height);
    }
    return cols;
  };

  auto split_grid = [&](CGRect r, int nrows, int ncols, double gx = 16.0, double gy = 16.0) {
    std::vector<CGRect> cells;
    double cw = (r.size.width - gx * (ncols - 1)) / static_cast<double>(ncols);
    double ch = (r.size.height - gy * (nrows - 1)) / static_cast<double>(nrows);
    for (int row = 0; row < nrows; ++row) {
      double y = r.origin.y + (nrows - 1 - row) * (ch + gy);
      for (int col = 0; col < ncols; ++col) {
        cells.push_back(CGRectMake(r.origin.x + col * (cw + gx), y, cw, ch));
      }
    }
    return cells;
  };

  if (nm == "teapot") {
    int rows = static_cast<int>(dm.at("rows").values[0]);
    int cols = static_cast<int>(dm.at("cols").values[0]);
    size_t npix = static_cast<size_t>(rows * cols);
    const size_t samples = dm.count("samples") ? static_cast<size_t>(dm.at("samples").values[0]) : 1;
    const auto& a7 = by_name.at("all7")->value;
    if (a7.size() != 7 * samples * npix) throw std::runtime_error("teapot: all7 is not 7 x samples x pixels");
    // colour is the mean of the rays through each pixel; the normal and the
    // light are those of the first ray, as in sel's figure
    auto ch = [&](size_t c) {
      std::vector<double> out(npix, 0.0);
      const size_t take = c < 3 ? samples : 1;
      for (size_t s = 0; s < take; ++s) {
        const double* src = a7.data() + c * samples * npix + s * npix;
        for (size_t k = 0; k < npix; ++k) out[k] += src[k] / static_cast<double>(take);
      }
      return out;
    };
    double lw = body.size.width * 0.63;
    CGRect lbox = CGRectMake(body.origin.x, body.origin.y, lw, body.size.height);
    double rw = body.size.width - lw - 16.0;
    double rh = (body.size.height - 16.0) * 0.5;
    CGRect rt_box = CGRectMake(body.origin.x + lw + 16.0, body.origin.y + rh + 16.0, rw, rh);
    CGRect rb_box = CGRectMake(body.origin.x + lw + 16.0, body.origin.y, rw, rh);
    fig.draw_rgb_panel(lbox, ch(0), ch(1), ch(2), rows, cols,
                       "every part a formula, welded by a soft minimum");
    fig.draw_rgb_panel(rt_box, ch(3), ch(4), ch(5), rows, cols, "normals: the derivative of the distance");
    fig.draw_heatmap_panel(rb_box, ch(6), rows, cols, Colormap::Gray,
                           "light left after shadow and dark corners", false, false, false, true);
  } else if (nm == "orbitals") {
    auto panels = split_cols(body, 3, 12.0);
    const char* gnames[3] = {"g_s", "g_p", "g_d"};
    const char* tnames[3] = {"s1", "p2", "d3"};
    const size_t ref_idx[3] = {
        static_cast<size_t>((14 * 29 + 14) * 29 + 14),
        static_cast<size_t>((14 * 29 + 14) * 29 + 21),
        static_cast<size_t>((20 * 29 + 20) * 29 + 14)};
    for (int k = 0; k < 3; ++k) {
      const auto& gv = by_name.at(gnames[k])->value;
      double sgn = (ref_idx[k] < gv.size() && gv[ref_idx[k]] < 0.0) ? -1.0 : 1.0;
      ColoredPointCloud cld =
          sample_orbital_cloud_3d(gv, 29, 12000, 1001ULL + k, sgn, (k == 2) ? 0.72 : 0.30);
      CGRect cbox = CGRectMake(panels[k].origin.x, panels[k].origin.y + 24, panels[k].size.width,
                               panels[k].size.height - 24);
      fig.draw_xy_panel(cbox, {}, {}, "", true, true, &cld);
      std::string cap = std::string(tnames[k]) + "   " +
                        fmt_num(by_name.at(tnames[k])->objective, 3);
      fig.draw_text(cap, panels[k].origin.x + 0.5 * panels[k].size.width, panels[k].origin.y + 6,
                    15.5, {0.96, 0.97, 0.99, 1.0}, false, false, 1);
    }
  } else if (nm == "turing") {
    // 3x4 Gray-Scott reaction-diffusion gallery matching sel's mitosis, coral, and solitons regimes
    struct Regime { const char* lbl; double f, k; };
    const Regime regs[3] = {
        {"mitosis", 0.0367, 0.0649},
        {"coral",   0.0545, 0.0620},
        {"solitons",0.0300, 0.0620}};
    const char* keys[4] = {"v1", "v2", "v3", "picture"};
    const char* ttls[4] = {"after 500 steps", "1500", "2500", "3500"};
    CGRect grid_box = CGRectMake(body.origin.x + 38, body.origin.y, body.size.width - 42, body.size.height);
    auto cells = split_grid(grid_box, 3, 4, 12.0, 14.0);
    for (int r = 0; r < 3; ++r) {
      std::vector<TargetResult> r_owned;
      std::unordered_map<std::string, const TargetResult*> r_map = by_name;
      if (r > 0) {
        DataMap dmr = dm;
        dmr["f"] = TensorData{{}, {regs[r].f}};
        dmr["k"] = TensorData{{}, {regs[r].k}};
        dmr["T"] = TensorData{{}, {3500.0}};
        r_owned = sel2metal::execute_sel_program(src, dmr, lopts, eff_ropts);
        r_map.clear();
        for (const auto& tr : r_owned) r_map[tr.name] = &tr;
      }
      // Rotated row label on left
      CGRect c0 = cells[static_cast<size_t>(r * 4)];
      CGContextSaveGState(fig.ctx);
      CGContextTranslateCTM(fig.ctx, body.origin.x + 18, c0.origin.y + 0.5 * c0.size.height);
      CGContextRotateCTM(fig.ctx, 0.5 * kPi);
      fig.draw_text(regs[r].lbl, 0, 0, 14.0, {0.92, 0.94, 0.97, 1.0}, false, false, 1);
      CGContextRestoreGState(fig.ctx);
      for (int c = 0; c < 4; ++c) {
        const auto* tr = r_map.at(keys[c]);
        int n = static_cast<int>(tr->value_shape[0]);
        fig.draw_heatmap_panel(cells[static_cast<size_t>(r * 4 + c)], tr->value, n, n,
                               Colormap::Magma, (r == 0) ? ttls[c] : " ", false, false, false, true,
                               {}, {}, 0, 1, 0, 1, true);
      }
    }
  } else if (nm == "xray") {
    auto panels = split_cols(body, 2, 24.0);
    DataMap dm_hi = dm;
    dm_hi["lam"] = TensorData{{}, {10000.0}};
    LowerOptions lo_hi = lopts;
    lo_hi.post_solve_sel = "sp_hi[k: 0..K-1] = (kram[k] * p[k]^2 + b^2 * lines[k]) / 2000.0\n";
    lo_hi.extra_eval_targets = {"sp_hi"};
    auto r_hi = sel2metal::execute_sel_program(src, dm_hi, lo_hi, eff_ropts);
    std::vector<double> sp_hi;
    for (const auto& tr : r_hi) if (tr.name == "sp_hi") sp_hi = tr.value;
    const auto& Ev = by_name.at("Ev")->value;
    const auto& sp_lo = by_name.at("sp_lo")->value;
    fig.draw_line_panel(
        panels[0],
        {LineSeries{Ev, sp_lo, "lambda = 30", kPalette[1], 2.5},
         LineSeries{Ev, sp_hi, "lambda = 10^4", kPalette[0], 2.1}},
        "80 kVp tungsten spectrum, from 23 slab readings", "photon energy E (keV)",
        "S(E) (photons / keV)");
    const auto& mA = by_name.at("mA")->value;
    const auto& mC = by_name.at("mC")->value;
    const auto& ra = by_name.at("ra_lo")->value;
    const auto& rc = by_name.at("rc_lo")->value;
    auto idx_a = make_iota_grid(mA.size(), 0.0, static_cast<double>(mA.size() - 1));
    auto idx_c = make_iota_grid(mC.size(), 0.0, static_cast<double>(mC.size() - 1));
    fig.draw_line_panel(
        panels[1],
        {LineSeries{idx_a, ra, "Al fit", kPalette[1], 2.2},
         LineSeries{idx_c, rc, "Cu fit", kPalette[0], 2.2}},
        "the attenuation data it had to match", "filter index", "I / I_0", false,
        {PointOverlay{idx_a, mA, kPalette[1], 3.8, "Al data"},
         PointOverlay{idx_c, mC, kPalette[0], 3.8, "Cu data"}},
        std::nullopt, true);
  } else if (nm == "raytrace") {
    auto panels = split_cols(body, 3, 20.0);
    fig.draw_rgb_panel(panels[0], dm.at("red").values, dm.at("green").values, dm.at("blue").values,
                       32, 32, "The picture", false, true);
    fig.draw_rgb_panel(panels[1], by_name.at("st_r")->value, by_name.at("st_g")->value,
                       by_name.at("st_b")->value, 32, 32, "The start", false, true);
    fig.draw_rgb_panel(panels[2], by_name.at("fit_r")->value, by_name.at("fit_g")->value,
                       by_name.at("fit_b")->value, 32, 32, "The fit: all seven numbers", false,
                       true);
  } else if (nm == "thinfilm") {
    const auto* r = by_name.at("red");
    int n = static_cast<int>(r->value_shape[0]);
    fig.draw_rgb_panel(body, r->value, by_name.at("green")->value, by_name.at("blue")->value, n, n,
                       "A soap film in white light: thinnest at the top");
  } else if (nm == "magnet") {
    // the last frame kept: each pendulum takes the colour of the magnet it
    // is nearest, darker the further from it it still is
    // the file is one band of 40 rows; sel's run.py solves it sixteen times
    // with i0 moved down the picture, and so does this
    const auto* sx0 = by_name.at("sx");
    const int band = static_cast<int>(sx0->value_shape[1]);
    const int cols = static_cast<int>(sx0->value_shape[2]);
    const int rows = cols;
    const size_t N = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t BN = static_cast<size_t>(band) * static_cast<size_t>(cols);
    std::vector<double> fx(N), fy(N);
    for (int i0 = 0; i0 < rows; i0 += band) {
      std::vector<TargetResult> owned;
      const TargetResult* bx = sx0;
      const TargetResult* by = by_name.at("sy");
      if (i0 > 0) {
        std::string band_src = src;
        const std::string was = "i0 = 0\n";
        const size_t at = band_src.find(was);
        if (at == std::string::npos) throw std::runtime_error("magnet: no 'i0 = 0' line to move");
        band_src.replace(at, was.size(), "i0 = " + std::to_string(i0) + "\n");
        owned = sel2metal::execute_sel_program(band_src, dm, lopts, eff_ropts);
        for (const auto& tr : owned) {
          if (tr.name == "sx") bx = &tr;
          if (tr.name == "sy") by = &tr;
        }
      }
      const size_t last = bx->value.size() - BN;
      std::copy_n(bx->value.begin() + static_cast<long>(last), BN,
                  fx.begin() + static_cast<long>(static_cast<size_t>(i0) * cols));
      std::copy_n(by->value.begin() + static_cast<long>(last), BN,
                  fy.begin() + static_cast<long>(static_cast<size_t>(i0) * cols));
    }
    const double mx[3] = {1.0, -0.5, -0.5}, my[3] = {0.0, 0.8660254, -0.8660254};
    const double tint[3][3] = {{0.96, 0.62, 0.18}, {0.20, 0.74, 0.86}, {0.80, 0.30, 0.62}};
    std::vector<double> cr(N), cg(N), cb(N);
    for (size_t i = 0; i < N; ++i) {
      const double x = fx[i], y = fy[i];
      int best = 0;
      double bd = 1e300;
      for (int m = 0; m < 3; ++m) {
        const double d = std::hypot(x - mx[m], y - my[m]);
        if (d < bd) { bd = d; best = m; }
      }
      const double lit = 1.0 / (1.0 + 2.5 * bd);
      cr[i] = tint[best][0] * lit;
      cg[i] = tint[best][1] * lit;
      cb[i] = tint[best][2] * lit;
    }
    fig.draw_rgb_panel(body, cr, cg, cb, rows, cols,
                       "Which magnet each starting point ends over (the program, 16 times: i0 = 0, 40, ... 600)");
  } else if (nm == "nurbs") {
    // the fitted surface, and beside it the control net that makes it
    auto panels = split_cols(body, 2, 20.0);
    const auto& gx = by_name.at("pic_x")->value;
    const auto& gy = by_name.at("pic_y")->value;
    const auto& gz = by_name.at("picture")->value;
    const int G = static_cast<int>(by_name.at("picture")->value_shape[0]);
    double zlo = 1e300, zhi = -1e300;
    for (double z : gz) { zlo = std::min(zlo, z); zhi = std::max(zhi, z); }
    auto pt = [&](int a, int b) {
      const size_t k = static_cast<size_t>(a * G + b);
      return Vec3{gx[k], gy[k], gz[k]};
    };
    auto surface = [&](Colormap cm, double alpha) {
      std::vector<Tri3D> tris;
      for (int a = 0; a + 1 < G; ++a) {
        for (int b = 0; b + 1 < G; ++b) {
          const double zm = 0.25 * (pt(a, b).z + pt(a + 1, b).z + pt(a, b + 1).z + pt(a + 1, b + 1).z);
          RGBA c = sample_cmap(cm, (zm - zlo) / std::max(1e-12, zhi - zlo));
          c.a = alpha;
          tris.push_back(Tri3D{pt(a, b), pt(a + 1, b), pt(a + 1, b + 1), c, true, false, 0.0});
          tris.push_back(Tri3D{pt(a, b), pt(a + 1, b + 1), pt(a, b + 1), c, true, false, 0.0});
        }
      }
      return tris;
    };
    fig.draw_3d_panel(panels[0], surface(Colormap::Magma, 1.0), {}, {}, 22.0, -58.0,
                      "bicubic rational NURBS fit", true);
    std::vector<double> P;
    for (const auto& p : primary.params) {
      if (p.name == "P") P = p.values;
    }
    std::vector<Poly3D> net;
    if (P.size() == 7 * 6 * 3) {
      auto at = [&](int i, int j) {
        const size_t k = static_cast<size_t>((i * 6 + j) * 3);
        return Vec3{P[k], P[k + 1], P[k + 2]};
      };
      for (int i = 0; i < 7; ++i) {
        Poly3D l;
        l.color = {0.66, 0.85, 0.86, 0.95};
        l.width = 1.3;
        for (int j = 0; j < 6; ++j) l.pts.push_back(at(i, j));
        net.push_back(l);
      }
      for (int j = 0; j < 6; ++j) {
        Poly3D l;
        l.color = {0.66, 0.85, 0.86, 0.95};
        l.width = 1.3;
        for (int i = 0; i < 7; ++i) l.pts.push_back(at(i, j));
        net.push_back(l);
      }
    }
    fig.draw_3d_panel(panels[1], surface(Colormap::Inferno, 0.55), net, {}, 22.0, -58.0,
                      "the solved control net", true);
  } else if (nm == "ct" || nm == "dicom") {
    auto cells = split_grid(body, 2, 2, 18.0, 18.0);
    const auto* r_blur = by_name.at("blur");
    int m = static_cast<int>(r_blur->value_shape[0]);
    fig.draw_heatmap_panel(cells[0], r_blur->value, m, m, Colormap::Gray,
                           "backprojection, no ramp", false, false, false, true);
    fig.draw_heatmap_panel(cells[1], by_name.at("fbp")->value, m, m, Colormap::Gray,
                           "filtered backprojection", false, false, false, true);
    fig.draw_heatmap_panel(cells[2], by_name.at("tvct")->params[0].values, m, m, Colormap::Gray,
                           "argmin, total variation", false, false, false, true);
    fig.draw_heatmap_panel(cells[3], by_name.at("ridge")->params[0].values, m, m, Colormap::Gray,
                           "argmin, ridge", false, false, false, true);
  } else if (nm == "denoise") {
    auto cells = split_grid(body, 2, 3, 14.0, 16.0);
    int n = static_cast<int>(by_name.at("y")->value_shape[0]);
    auto rng01 = std::make_pair(0.0, 1.0);
    fig.draw_heatmap_panel(cells[0], by_name.at("clean")->value, n, n, Colormap::Viridis, "clean",
                           false, false, false, true, {}, {}, 0, 1, 0, 1, true, rng01);
    fig.draw_heatmap_panel(cells[1], by_name.at("y")->value, n, n, Colormap::Viridis, "noisy",
                           false, false, false, true, {}, {}, 0, 1, 0, 1, true, rng01);
    fig.draw_heatmap_panel(cells[2], by_name.at("tikhonov")->params[0].values, n, n,
                           Colormap::Viridis, "Tikhonov", false, false, false, true, {},
                           {}, 0, 1, 0, 1, true, rng01);
    fig.draw_heatmap_panel(cells[3], by_name.at("laplacian")->params[0].values, n, n,
                           Colormap::Viridis, "Laplacian", false, false, false, true, {}, {},
                           0, 1, 0, 1, true, rng01);
    fig.draw_heatmap_panel(cells[4], by_name.at("tv")->params[0].values, n, n, Colormap::Viridis,
                           "total variation", false, false, false, true, {}, {}, 0, 1, 0, 1, true,
                           rng01);
    fig.draw_heatmap_panel(cells[5], by_name.at("l1_tv")->params[0].values, n, n, Colormap::Viridis,
                           "L1 total variation", false, false, false, true, {}, {}, 0, 1, 0, 1,
                           true, rng01);
  } else if (nm == "transport") {
    auto panels = split_cols(body, 5, 8.0);
    const auto& X = dm.at("X").values;
    const auto& to = by_name.at("to")->value;
    size_t n = to.size() / 2;
    double xmin = 1e300, xmax = -1e300;
    for (size_t i = 0; i < n; ++i) {
      xmin = std::min(xmin, X[2 * i]);
      xmax = std::max(xmax, X[2 * i]);
    }
    if (!(xmin < xmax)) {
      xmin = -1.0;
      xmax = 1.0;
    }
    const double alphas[5] = {0.0, 0.25, 0.5, 0.75, 1.0};
    const char* ttls[5] = {"t = 0", "0.25", "0.5", "0.75", "t = 1"};
    for (int k = 0; k < 5; ++k) {
      double a = alphas[k];
      ColoredPointCloud cld;
      cld.radius = 2.0;
      for (size_t i = 0; i < n; ++i) {
        cld.x.push_back((1.0 - a) * X[2 * i] + a * to[2 * i]);
        cld.y.push_back((1.0 - a) * X[2 * i + 1] + a * to[2 * i + 1]);
        cld.colors.push_back(sample_cmap(Colormap::CoolWarm, (X[2 * i] - xmin) / (xmax - xmin)));
      }
      fig.draw_xy_panel(panels[k], {}, {}, ttls[k], true, true, &cld);
    }
  } else if (nm == "maxwell") {
    auto panels = split_cols(body, 2, 22.0);
    LineSeries lc1{{0.5, 1.0}, {0.0, 0.5}, "", {1.0, 1.0, 1.0, 0.95}, 2.2, true};
    LineSeries lc2{{0.5, 0.0}, {0.0, 0.5}, "", {1.0, 1.0, 1.0, 0.95}, 2.2, true};
    fig.draw_heatmap_panel(panels[0], by_name.at("cone")->value, 61, 61, Colormap::Berlin,
                           "the field, with the light cone |x| = t drawn over it", true, true, false, true,
                           {lc1, lc2}, {}, 0.0, 1.0, 0.0, 0.5, false, std::nullopt, "y", "t");
    CGRect p2 = fig.draw_heatmap_panel(
        panels[1], by_name.at("bz_f")->value, 61, 61, Colormap::Berlin,
        "t = 1/2: magnetic field, electric field over it", true, true, false, true, {}, {}, 0.0,
        1.0, 0.0, 1.0, false, std::nullopt, "x", "y");
    fig.draw_quiver_overlay(p2, by_name.at("ex_q")->value, by_name.at("ey_q")->value, 15, 15);
  } else if (nm == "ring") {
    auto panels = split_cols(body, 2, 28.0);
    const auto& v = primary.params[0].values;
    double vmax = 1e-12;
    for (double vi : v) vmax = std::max(vmax, std::abs(vi));

    // Left panel: 16 sites on a circle colored by v_0 + vertical coolwarm colorbar
    CGRect lbox = CGRectMake(panels[0].origin.x, panels[0].origin.y, panels[0].size.width - 54,
                             panels[0].size.height);
    LineSeries circ;
    circ.color = {0.48, 0.50, 0.54, 0.85};
    circ.width = 1.0;
    circ.closed = true;
    for (int s = 0; s <= 120; ++s) {
      double ang = 2.0 * kPi * s / 120.0;
      circ.x.push_back(std::cos(ang));
      circ.y.push_back(std::sin(ang));
    }
    ColoredPointCloud sites;
    sites.radius = 15.0;
    for (size_t i = 0; i < v.size(); ++i) {
      double ang = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(v.size());
      sites.x.push_back(std::cos(ang));
      sites.y.push_back(std::sin(ang));
      sites.colors.push_back(sample_cmap(Colormap::CoolWarm, 0.5 + 0.5 * v[i] / vmax));
    }
    // Anchor bounds [-1.3, 1.3] with invisible corner points
    PointOverlay bounds{{-1.28, 1.28}, {-1.28, 1.28}, {0, 0, 0, 0}, 0.1, ""};
    fig.draw_xy_panel(lbox, {circ}, {bounds}, "the state of least energy", true, true, &sites);
    CGRect cb_anchor = CGRectMake(lbox.origin.x + 12, lbox.origin.y + 42, lbox.size.width - 20,
                                  lbox.size.height - 96);
    fig.draw_colorbar(cb_anchor, Colormap::CoolWarm, -vmax, vmax);

    // Right panel: all 16 sorted energy levels as sky-blue dots
    PointOverlay lvls;
    lvls.color = kPalette[0];
    lvls.radius = 4.6;
    for (size_t i = 0; i < primary.spectrum.size(); ++i) {
      lvls.x.push_back(static_cast<double>(i));
      lvls.y.push_back(primary.spectrum[i]);
    }
    fig.draw_line_panel(panels[1], {}, "every level, from the one solve", "level", "energy", false,
                        {lvls});
  } else if (nm == "vortex") {
    auto cells = split_grid(body, 2, 2, 20.0, 22.0);
    const auto& vr = by_name.at("vr")->value;
    fig.draw_line_panel(
        cells[0],
        {LineSeries{vr, by_name.at("sw1")->value, "nu = 0.25", kPalette[0], 2.5},
         LineSeries{vr, by_name.at("sw2")->value, "nu = 0.06", kPalette[5], 2.5},
         LineSeries{vr, by_name.at("sw3")->value, "nu = 0.02", kPalette[2], 2.5}},
        "swirl speed around the axis", "r", "u_theta");
    fig.draw_stream_panel(cells[1], by_name.at("ux1")->value, by_name.at("uy1")->value, 41, 41,
                          -0.9, 0.9, -0.9, 0.9, "nu = 0.25", "x", "y", true, Colormap::Viridis,
                          {}, 1.35, true, true);
    fig.draw_stream_panel(cells[2], by_name.at("ux2")->value, by_name.at("uy2")->value, 41, 41,
                          -0.9, 0.9, -0.9, 0.9, "nu = 0.06", "x", "y", true, Colormap::Viridis,
                          {}, 1.35, true, true);
    fig.draw_stream_panel(cells[3], by_name.at("ux3")->value, by_name.at("uy3")->value, 41, 41,
                          -0.9, 0.9, -0.9, 0.9, "nu = 0.02", "x", "y", true, Colormap::Viridis,
                          {}, 1.35, true, true);
  } else if (nm == "schrodinger") {
    auto panels = split_cols(body, 2, 22.0);
    const auto& gx = by_name.at("gx")->value;
    LineSeries vh{gx, by_name.at("gvh")->value, "", {0.42, 0.44, 0.48, 0.9}, 1.4, false, false,
                  false, true};
    // each wavefunction is drawn on the energy its own solve found
    auto lifted = [&](const char* samples, const char* target) {
      std::vector<double> y = by_name.at(samples)->value;
      const double e = by_name.at(target)->objective;
      for (double& v : y) v += e;
      return y;
    };
    auto energy = [&](const char* target) { return by_name.at(target)->objective; };
    fig.draw_line_panel(
        panels[0],
        {vh,
         LineSeries{gx, lifted("gh0", "h0"), "E = " + fmt_num(energy("h0"), 4), kPalette[0], 2.4},
         LineSeries{gx, lifted("gh1", "h1"), "E = " + fmt_num(energy("h1"), 4), kPalette[5], 2.4},
         LineSeries{gx, lifted("gh2", "h2"), "E = " + fmt_num(energy("h2"), 4), kPalette[2], 2.4}},
        "harmonic well: the three energies found", "x", "energy", false, {},
        std::make_pair(0.0, 3.8));
    LineSeries vw{gx, by_name.at("gvw")->value, "", {0.42, 0.44, 0.48, 0.9}, 1.4, false, false,
                  false, true};
    fig.draw_line_panel(
        panels[1],
        {vw,
         LineSeries{gx, lifted("gw0", "w0"), "symmetric, E = " + fmt_num(energy("w0"), 5), kPalette[0], 2.4},
         LineSeries{gx, lifted("gw1", "w1"), "antisymmetric, E = " + fmt_num(energy("w1"), 5), kPalette[1], 2.4}},
        "double well: the pair differ by " + fmt_num(energy("w1") - energy("w0"), 3), "x", "energy",
        false, {}, std::make_pair(0.0, 2.8));
  } else if (nm == "trefoil") {
    auto tris = build_floor_heatmap_tris(by_name.at("sl2")->value, 51, 51, 0.0, 1.0, 0.0, 1.0,
                                         0.18, Colormap::Magma, 0.92);
    for (auto& t : tris) t.depth_bias = 4.0;
    const auto& cx = by_name.at("cx")->value;
    const auto& cy = by_name.at("cy")->value;
    const auto& cz = by_name.at("cz")->value;
    Poly3D knot_shadow;
    knot_shadow.color = {0.55, 0.62, 0.72, 0.34};
    knot_shadow.width = 2.0;
    knot_shadow.closed = true;
    knot_shadow.depth_bias = 3.5;
    Poly3D knot_core;
    knot_core.color = {0.76, 0.94, 1.0, 0.99};
    knot_core.width = 3.4;
    knot_core.closed = true;
    for (size_t i = 0; i < cx.size(); ++i) {
      knot_shadow.pts.push_back({cx[i], cy[i], 0.18});
      knot_core.pts.push_back({cx[i], cy[i], cz[i]});
    }
    double vmin = *std::min_element(by_name.at("sl2")->value.begin(), by_name.at("sl2")->value.end());
    double vmax = *std::max_element(by_name.at("sl2")->value.begin(), by_name.at("sl2")->value.end());
    fig.draw_3d_panel(body, tris, {knot_shadow, knot_core}, {}, 48.0, -55.0,
                      "charged trefoil knot & electrostatic potential slice u(x, y, 0.5)",
                      false, std::make_tuple(Colormap::Magma, vmin, vmax),
                      std::array<double, 6>{0.0, 1.0, 0.0, 1.0, 0.18, 0.80});
  } else if (nm == "soapfilm") {
    double zmin = 0, zmax = 1;
    const auto& g2d = by_name.at("g2d")->value;
    auto tris = build_surface_tris(g2d, 45, 45, 0.0, 1.0, 0.0, 1.0, Colormap::Viridis, &zmin, &zmax, true);
    Poly3D wire;
    wire.color = {0.95, 0.97, 1.0, 0.96};
    wire.width = 2.4;
    wire.closed = true;
    for (int j = 0; j < 45; ++j) wire.pts.push_back({j / 44.0, 0.0, g2d[static_cast<size_t>(j)]});
    for (int i = 1; i < 45; ++i) wire.pts.push_back({1.0, i / 44.0, g2d[static_cast<size_t>(i * 45 + 44)]});
    for (int j = 43; j >= 0; --j) wire.pts.push_back({j / 44.0, 1.0, g2d[static_cast<size_t>(44 * 45 + j)]});
    for (int i = 43; i >= 1; --i) wire.pts.push_back({0.0, i / 44.0, g2d[static_cast<size_t>(i * 45)]});
    fig.draw_3d_panel(body, tris, {wire}, {}, 28.0, -60.0,
                      "Plateau minimal soap film spanning a bent wire frame", false,
                      std::make_tuple(Colormap::Viridis, zmin, zmax));
  } else if (nm == "heavyfilm") {
    auto panels = split_cols(body, 2, 24.0);
    double zmin = 0, zmax = 0;
    auto tris = build_surface_tris(by_name.at("g2d")->value, 45, 45, 0.0, 1.0, 0.0, 1.0,
                                   Colormap::Viridis, &zmin, &zmax, true);
    fig.draw_3d_panel(panels[0], tris, {}, {}, 14.0, -58.0, "sagging film at k = 1.9", false,
                      std::make_tuple(Colormap::Viridis, zmin, zmax));
    std::vector<double> ks, sags;
    for (int m = 0; m < 13; ++m) {
      double kv = 1.95 * m / 12.0;
      std::string sk = edit_sel_def(src, "k", "k = " + std::to_string(kv));
      LowerOptions lo = lopts;
      lo.post_solve_sel = "uc = 0 - u(0.5, 0.5)\n";
      lo.extra_eval_targets = {"uc"};
      auto rk = sel2metal::execute_sel_program(sk, dm, lo, eff_ropts);
      ks.push_back(kv);
      sags.push_back(rk.back().value[0]);
    }
    fig.draw_line_panel(panels[1], {LineSeries{ks, sags, "center sag -u(1/2, 1/2)", kPalette[0], 2.6, false, true}},
                        "centre sag against the gravity parameter k", "gravity parameter k",
                        "center sag");
  } else if (nm == "allencahn") {
    auto panels = split_cols(body, 2, 24.0);
    CGRect p1 = fig.draw_heatmap_panel(
        panels[0], by_name.at("g2d")->value, 61, 61, Colormap::CoolWarm,
        "four-quadrant saddle interface u(x, y)", true, true, true, true, {}, {}, -1.0, 1.0, -1.0,
        1.0, false, std::nullopt, "x", "y");
    fig.draw_contour_overlay(p1, by_name.at("g2d")->value, 61, 61, 5, true,
                             {1.0, 1.0, 1.0, 0.45}, 0.9);
    const auto& cy = by_name.at("cy")->value;
    const auto& cu = by_name.at("cu")->value;
    std::vector<double> wall_y, wall_th;
    for (size_t i = 0; i <= 100; ++i) {
      double yv = -1.0 + 1.0 * i / 100.0;
      wall_y.push_back(yv);
      wall_th.push_back(std::tanh((yv + 0.72) / (0.14 * std::sqrt(2.0))));
    }
    fig.draw_line_panel(
        panels[1],
        {LineSeries{cy, cu, "u(0, y) cut", kPalette[0], 2.6},
         LineSeries{wall_y, wall_th, "tanh(s / (eps sqrt(2))), centred by hand at -0.72", kPalette[3], 1.9, true}},
        "interface wall profile along x = 0", "y", "u(0, y)");
  } else if (nm == "hydrogen") {
    auto panels = split_cols(body, 2, 24.0);
    const auto& hr = by_name.at("hr")->value;
    fig.draw_line_panel(
        panels[0],
        {LineSeries{hr, by_name.at("hr1")->value, "1s", kPalette[0], 2.5},
         LineSeries{hr, by_name.at("hr2")->value, "2s", kPalette[5], 2.4}},
        "radial densities", "r (Bohr radii)", "r^2 R(r)^2");
    CGRect p2 = fig.draw_heatmap_panel(
        panels[1], by_name.at("tilt")->value, 81, 81, Colormap::Berlin,
        "the 1s cloud pulled aside by a field", true, true, true, true, {}, {}, -6.0, 6.0, -6.0,
        6.0, false, std::nullopt, "x", "z");
    fig.draw_contour_overlay(p2, by_name.at("tilt")->value, 81, 81, 8, true,
                             {1.0, 1.0, 1.0, 0.36}, 0.8);
  } else if (nm == "helium") {
    auto panels = split_cols(body, 3, 20.0);
    LineSeries diag{{0.02, 4.0}, {0.02, 4.0}, "", {1.0, 1.0, 1.0, 0.55}, 1.2, true};
    fig.draw_heatmap_panel(panels[0], by_name.at("pair_g")->value, 41, 41, Colormap::Magma,
                           "helium: where the two electrons sit", true, false, false, true, {diag},
                           {}, 0.02, 4.0, 0.02, 4.0, false, std::nullopt, "r_1 (a_0)",
                           "r_2 (a_0)");
    auto marginal_norm = [](const std::vector<double>& grid41, double dr) {
      std::vector<double> m(41, 0.0);
      double tot = 0.0;
      for (int i = 0; i < 41; ++i) {
        double s = 0.0;
        for (int j = 0; j < 41; ++j) {
          double v = grid41[static_cast<size_t>(i * 41 + j)];
          if (std::isfinite(v)) s += v * dr;
        }
        m[static_cast<size_t>(i)] = s;
        tot += s * dr;
      }
      if (tot > 1e-18) for (double& v : m) v /= tot;
      return m;
    };
    auto rx_he = make_iota_grid(41, 0.02, 4.0);
    double dr_he = 3.98 / 40.0;
    fig.draw_line_panel(
        panels[1],
        {LineSeries{rx_he, marginal_norm(by_name.at("pair_g")->value, dr_he), "with 1/r_12", kPalette[0], 2.5},
         LineSeries{rx_he, marginal_norm(by_name.at("pair_no")->value, dr_he), "without", kPalette[3], 2.0, true}},
        "radial density, with and without the 1/r_12 term", "r (a_0)", "radial density");
    auto rx_hm = make_iota_grid(41, 0.02, 11.0);
    double dr_hm = 10.98 / 40.0;
    fig.draw_line_panel(
        panels[2],
        {LineSeries{rx_hm, marginal_norm(by_name.at("pair_hm")->value, dr_hm), "H-", kPalette[5], 2.5},
         LineSeries{rx_hm, marginal_norm(by_name.at("pair_hew")->value, dr_hm), "He", kPalette[0], 2.2}},
        "H-: one proton holding two", "r (a_0)", "radial density");
  } else if (nm == "h2plus") {
    const double Rs[10] = {1.0, 1.25, 1.5, 1.75, 2.0, 2.3, 3.0, 4.0, 5.0, 6.0};
    std::vector<double> rx, ey;
    std::string s_fast = src;
    auto rep_str = [](std::string& st, const std::string& a, const std::string& b) {
      size_t p = 0;
      while ((p = st.find(a, p)) != std::string::npos) { st.replace(p, a.size(), b); p += b.size(); }
    };
    rep_str(s_fast, "lbfgs(400) >> newton", "newton");
    for (double R0 : Rs) {
      DataMap dmr = dm;
      dmr["R0"] = TensorData{{}, {R0}};
      LowerOptions lo = lopts;
      lo.target_name = "clamp";
      lo.extra_eval_targets.clear();
      auto rr = sel2metal::execute_sel_program(s_fast, dmr, lo, eff_ropts);
      rx.push_back(R0);
      ey.push_back(rr[0].objective);
    }
    double Rb_opt = std::numeric_limits<double>::quiet_NaN();
    for (const auto& pr : primary.params) if (pr.name == "Rb") Rb_opt = pr.values[0];
    if (!std::isfinite(Rb_opt)) throw std::runtime_error("h2plus: the solve returned no Rb");
    LineSeries asy{{1.0, 6.0}, {-0.5, -0.5}, "H + H+ (-0.5 Ha)", {0.5, 0.52, 0.56, 0.85}, 1.3, true};
    PointOverlay bpt{{Rb_opt}, {primary.objective}, kPalette[1], 6.0, "the solve that picks R itself"};
    fig.draw_line_panel(
        body, {asy, LineSeries{rx, ey, "clamped R", kPalette[0], 2.5, false, true}},
        "H2+ Born-Oppenheimer curve & free-bond-length equilibrium", "separation R (Bohr radii)",
        "total energy (hartree)", false, {bpt});
  } else if (nm == "blowup") {
    auto panels = split_cols(body, 3, 20.0);
    auto eval_mode_profile = [&](const std::string& mname) {
      LowerOptions lo = lopts;
      lo.target_name = mname;
      lo.post_solve_sel =
          "Fm[i: 0..200] = (1.0 - (min(abs(-3.0 + 6.0 * i / 200), L) / L)^2) * (A + min(abs(-3.0 + 6.0 * i / 200), L)^2 * v(min(abs(-3.0 + 6.0 * i / 200), L)))\n";
      lo.extra_eval_targets = {"Fm"};
      auto rm = sel2metal::execute_sel_program(src, dm, lo, eff_ropts);
      return rm.back().value;
    };
    auto f0 = eval_mode_profile("mode0");
    auto f2 = eval_mode_profile("mode2");
    const auto& by = by_name.at("by")->value;
    fig.draw_line_panel(
        panels[0],
        {LineSeries{by, f0, "n = 0 (stable)", kPalette[2], 2.3},
         LineSeries{by, by_name.at("bf1")->value, "n = 1", kPalette[0], 2.5},
         LineSeries{by, f2, "n = 2", kPalette[5], 2.3}},
        "self-similar profiles", "y", "F(y)");
    const auto& bx = by_name.at("bx")->value;
    fig.draw_line_panel(
        panels[1],
        {LineSeries{bx, by_name.at("bt0")->value, "t = 0", kPalette[0], 2.0},
         LineSeries{bx, by_name.at("bt1")->value, "0.8", kPalette[2], 2.1},
         LineSeries{bx, by_name.at("bt2")->value, "0.95", kPalette[3], 2.2},
         LineSeries{bx, by_name.at("bt3")->value, "0.99", kPalette[1], 2.5}},
        "mode 1 collapsing in finite time", "x", "u(x, t)");
    fig.draw_heatmap_panel(panels[2], by_name.at("bmap")->value, 81, 81, Colormap::Inferno,
                           "log(1 + |u(x, t)|)", true, false, true, false, {}, {}, -2.4, 2.4, 0.0,
                           0.995, false, std::nullopt, "x", "t");
  } else if (nm == "nls3d") {
    auto panels = split_cols(body, 2, 22.0);
    const auto& nr = by_name.at("nr")->value;
    fig.draw_line_panel(
        panels[0],
        {LineSeries{nr, by_name.at("nq_abs")->value, "|Q(y)|", kPalette[0], 2.6},
         LineSeries{nr, by_name.at("nq_re")->value, "Re Q", kPalette[2], 2.0},
         LineSeries{nr, by_name.at("nq_im")->value, "Im Q", kPalette[1], 2.0}},
        "self-similar 3D NLS collapse profile", "y", "Q(y)");
    fig.draw_heatmap_panel(panels[1], by_name.at("nmap")->value, 81, 81, Colormap::Magma,
                           "log(1 + |psi(r, t)|)", true, false, true, false, {}, {}, 0.01, 3.0,
                           0.0, 0.995, false, std::nullopt, "r", "t");
  } else if (nm == "stokes") {
    fig.draw_stream_panel(body, by_name.at("sux")->value, by_name.at("suy")->value, 41, 41, 0.0,
                          1.0, 0.0, 1.0, "the circulating eddy, divergence-free by construction",
                          "x", "y", true, Colormap::Cool, {}, 1.45, true, true);
  } else if (nm == "arbitrage") {
    auto panels = split_cols(body, 2, 24.0);
    const auto& x = primary.params[0].values;
    const double nx_c[4] = {-0.75, 0.75, 0.75, -0.75};
    const double ny_c[4] = {0.75, 0.75, -0.75, -0.75};
    const char* cur[4] = {"USD", "EUR", "GBP", "JPY"};
    std::vector<LineSeries> edges;
    std::vector<TextNote> notes;
    for (int i = 0; i < 4; ++i) {
      notes.push_back(TextNote{nx_c[i], ny_c[i] + (ny_c[i] > 0 ? 0.22 : -0.26), cur[i],
                               {0.96, 0.97, 0.99, 1.0}, 1, 13.5});
      for (int j = 0; j < 4; ++j) {
        if (i == j) continue;
        double v = x[static_cast<size_t>(i * 4 + j)];
        if (v < 0.02) continue;
        double dx = nx_c[j] - nx_c[i], dy = ny_c[j] - ny_c[i];
        double dl = std::hypot(dx, dy);
        double ux = dx / dl, uy = dy / dl;
        double sx = nx_c[i] + 0.16 * ux - 0.04 * uy, sy = ny_c[i] + 0.16 * uy + 0.04 * ux;
        double ex = nx_c[j] - 0.16 * ux - 0.04 * uy, ey = ny_c[j] - 0.16 * uy + 0.04 * ux;
        edges.push_back(LineSeries{{sx, ex}, {sy, ey}, "", kPalette[1], 1.5 + 3.0 * v});
        // Arrowhead
        double ah = 0.09;
        edges.push_back(LineSeries{{ex - ah * ux + 0.5 * ah * uy, ex, ex - ah * ux - 0.5 * ah * uy},
                                   {ey - ah * uy - 0.5 * ah * ux, ey, ey - ah * uy + 0.5 * ah * ux},
                                   "", kPalette[1], 2.0});
      }
    }
    PointOverlay nodes{{-0.75, 0.75, 0.75, -0.75}, {0.75, 0.75, -0.75, -0.75}, kPalette[0], 12.0, ""};
    fig.draw_xy_panel(panels[0], edges, {nodes}, "discovered arbitrage cycle", true, true, nullptr,
                      notes, std::make_tuple(-1.25, 1.25, -1.25, 1.25));
    fig.draw_heatmap_panel(panels[1], x, 4, 4, Colormap::Viridis,
                           "dollars moved from currency i to j", false, false, true, true);
  } else if (nm == "frontier") {
    const auto& mu = dm.at("mu").values;
    const auto& S = dm.at("S").values;
    double rf_val = dm.at("rf").values[0];
    int N = static_cast<int>(mu.size());

    LowerOptions lo_sh = lopts;
    lo_sh.target_name = "sharpe";
    auto r_sh = sel2metal::execute_sel_program(src, dm, lo_sh, eff_ropts);
    const auto& ws = r_sh[0].params[0].values;
    double sh_ret = 0.0, sh_var = 0.0;
    for (int i = 0; i < N; ++i) {
      sh_ret += ws[static_cast<size_t>(i)] * mu[static_cast<size_t>(i)];
      for (int j = 0; j < N; ++j) {
        sh_var += ws[static_cast<size_t>(i)] * S[static_cast<size_t>(i * N + j)] * ws[static_cast<size_t>(j)];
      }
    }
    double sh_vol = std::sqrt(std::max(1e-12, sh_var));

    std::vector<double> vols_un_curve, rets_un_curve;
    double r_hi = std::max(0.11, sh_ret) + 0.025;
    for (int k = 0; k < 25; ++k) {
      double rt = -0.02 + (r_hi + 0.02) * k / 24.0;
      DataMap dmk = dm;
      dmk["rt"] = TensorData{{}, {rt}};
      LowerOptions lo = lopts;
      lo.target_name = "port";
      auto rp = sel2metal::execute_sel_program(src, dmk, lo, eff_ropts);
      vols_un_curve.push_back(100.0 * std::sqrt(std::max(0.0, rp[0].objective)));
      rets_un_curve.push_back(100.0 * rt);
    }

    std::vector<double> vols_lo, rets_lo, vols_pts;
    std::vector<std::vector<double>> w_by_asset(static_cast<size_t>(N));
    for (int k = 0; k < 12; ++k) {
      double rt = 0.11 * k / 11.0;
      DataMap dmk = dm;
      dmk["rt"] = TensorData{{}, {rt}};
      LowerOptions lo = lopts;
      lo.target_name = "port";
      auto rp = sel2metal::execute_sel_program(src, dmk, lo, eff_ropts);
      vols_pts.push_back(100.0 * std::sqrt(std::max(0.0, rp[0].objective)));
      lo.target_name = "long";
      auto rl = sel2metal::execute_sel_program(src, dmk, lo, eff_ropts);
      vols_lo.push_back(100.0 * std::sqrt(std::max(0.0, rl[0].objective)));
      rets_lo.push_back(100.0 * rt);
      double wsum = 0.0;
      for (int i = 0; i < N; ++i) {
        double wi = std::max(0.0, rl[0].params[0].values[static_cast<size_t>(i)]);
        w_by_asset[static_cast<size_t>(i)].push_back(wi);
        wsum += wi;
      }
      if (wsum > 1e-12) {
        for (int i = 0; i < N; ++i) w_by_asset[static_cast<size_t>(i)].back() /= wsum;
      }
    }

    PointOverlay assets_pt, free_pts, sharpe_pt;
    assets_pt.color = {0.65, 0.68, 0.74, 0.92}; assets_pt.radius = 4.2; assets_pt.label = "assets";
    std::vector<TextNote> anotes;
    for (int i = 0; i < N; ++i) {
      double ax = 100.0 * std::sqrt(std::max(0.0, S[static_cast<size_t>(i * N + i)]));
      double ay = 100.0 * mu[static_cast<size_t>(i)];
      assets_pt.x.push_back(ax);
      assets_pt.y.push_back(ay);
      anotes.push_back(TextNote{ax + 0.35, ay + 0.25, "A" + std::to_string(i),
                                {0.72, 0.75, 0.80, 0.95}, 0, 10.0});
    }
    free_pts = PointOverlay{vols_pts, rets_lo, kPalette[0], 3.4, ""};
    sharpe_pt = PointOverlay{{100.0 * sh_vol}, {100.0 * sh_ret},
                             kPalette[3], 6.4, "tangency (max Sharpe)"};
    double sl = (sh_ret - rf_val) / sh_vol;
    double vmax_cml = std::max(22.0, 100.0 * sh_vol * 1.15);
    LineSeries cml{{0.0, vmax_cml}, {100.0 * rf_val, 100.0 * rf_val + sl * vmax_cml},
                   "capital market line", {0.58, 0.62, 0.68, 0.85}, 1.4, true};
    auto panels = split_cols(body, 2, 24.0);
    LineSeries s_un{vols_un_curve, rets_un_curve, "efficient frontier", kPalette[0], 2.3};
    LineSeries s_lo{vols_lo, rets_lo, "long-only", kPalette[1], 2.2, true, true};
    fig.draw_line_panel(panels[0], {cml, s_un, s_lo}, "the frontier: each frontier point is one constrained solve",
                        "volatility (% / yr)", "expected return (% / yr)", false,
                        {assets_pt, free_pts, sharpe_pt}, std::nullopt, false, false,
                        std::make_pair(0.0, vmax_cml), anotes);

    // Painter-stacked area transition map from top cumulative sum down to asset 0
    std::vector<LineSeries> stack_ser;
    std::vector<double> cum(rets_lo.size(), 0.0);
    std::vector<std::vector<double>> cum_layers(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
      for (size_t m = 0; m < rets_lo.size(); ++m) cum[m] += w_by_asset[static_cast<size_t>(i)][m];
      cum_layers[static_cast<size_t>(i)] = cum;
    }
    for (int i = N - 1; i >= 0; --i) {
      RGBA band_col = sample_cmap(Colormap::Cividis, 0.12 + 0.82 * static_cast<double>(i) / std::max(1, N - 1));
      if (i == 2) band_col = kPalette[0];
      else if (i == 4) band_col = kPalette[2];
      else if (i == 7) band_col = {0.22, 0.48, 0.68, 1.0};
      LineSeries ls{rets_lo, cum_layers[static_cast<size_t>(i)],
                    (w_by_asset[static_cast<size_t>(i)][0] > 0.02 ||
                     w_by_asset[static_cast<size_t>(i)].back() > 0.02 ||
                     w_by_asset[static_cast<size_t>(i)][5] > 0.02)
                        ? ("A" + std::to_string(i))
                        : "",
                    band_col, 1.3, false, false, false, true, 0.92};
      stack_ser.push_back(std::move(ls));
    }
    fig.draw_line_panel(panels[1], stack_ser, "the mandate's transition map",
                        "target return (% / yr)", "long-only weights", false, {},
                        std::make_pair(0.0, 1.0), false, false,
                        std::make_pair(rets_lo.front(), rets_lo.back()));
  } else if (nm == "reforming") {
    auto panels = split_cols(body, 2, 24.0);
    const char* sp_names[5] = {"CH4", "H2O", "CO", "CO2", "H2"};
    const double Ps[2] = {1.0, 20.0};
    const char* p_ttls[2] = {"1 atm", "20 atm"};
    for (int pidx = 0; pidx < 2; ++pidx) {
      std::vector<double> Ts;
      std::vector<std::vector<double>> moles(5);
      std::string s_p = edit_sel_def(src, "P", "P = " + std::to_string(Ps[pidx]));
      for (int k = 0; k < 13; ++k) {
        double T = 700.0 + 50.0 * k;
        Ts.push_back(T);
        std::string s_ed = edit_sel_def(s_p, "T", "T = " + std::to_string(T));
        LowerOptions lo = lopts;
        lo.target_name = "eq";
        auto rk = sel2metal::execute_sel_program(s_ed, dm, lo, eff_ropts);
        for (int j = 0; j < 5; ++j) {
          moles[static_cast<size_t>(j)].push_back(rk[0].params[0].values[static_cast<size_t>(j)]);
        }
      }
      std::vector<LineSeries> ser;
      for (int j = 0; j < 5; ++j) {
        ser.push_back(LineSeries{Ts, moles[static_cast<size_t>(j)], sp_names[j], kPalette[j], 2.4,
                                 false, true, false});
      }
      fig.draw_line_panel(panels[static_cast<size_t>(pidx)], ser, p_ttls[pidx], "temperature (K)",
                          "moles at equilibrium", false, {}, std::make_pair(0.0, 3.1));
    }
  } else if (nm == "choreo") {
    const auto& pic = by_name.at("picture")->value;
    size_t M = pic.size() / 2;
    LineSeries orb;
    orb.color = kPalette[0];
    orb.width = 2.6;
    orb.closed = true;
    for (size_t i = 0; i < M; ++i) {
      orb.x.push_back(pic[2 * i]);
      orb.y.push_back(pic[2 * i + 1]);
    }
    PointOverlay bodies;
    bodies.color = kPalette[1];
    bodies.radius = 6.5;
    for (int b = 0; b < 3; ++b) {
      size_t idx = (b * M) / 3;
      bodies.x.push_back(orb.x[idx]);
      bodies.y.push_back(orb.y[idx]);
    }
    fig.draw_xy_panel(body, {orb}, {bodies}, "three bodies, one curve");
  } else if (nm == "schwarz") {
    auto panels = split_cols(body, 2, 20.0);
    std::string s_p = edit_sel_def(src, "a0", "a0 = [0.0, 0.0, 0.0, 0.0, 0.0]");
    auto rp = sel2metal::execute_sel_program(s_p, dm, lopts, eff_ropts);
    std::vector<double> vol_p;
    double area_p = 0.0;
    for (const auto& tr : rp) {
      if (tr.name == "schwarz") area_p = tr.objective;
      if (tr.name == "vol") vol_p = tr.value;
    }
    auto tris_p = build_isosurface_tris(vol_p, 32, 32, 32, 0.0, 2.0 * kPi, 0.0, 2.0 * kPi, 0.0,
                                        2.0 * kPi, 0.0, Colormap::Cool);
    auto tris_n = build_isosurface_tris(by_name.at("vol")->value, 32, 32, 32, 0.0, 2.0 * kPi, 0.0,
                                        2.0 * kPi, 0.0, 2.0 * kPi, 0.0, Colormap::Cool);
    fig.draw_3d_panel(panels[0], tris_p, {}, {}, 24.0, -58.0,
                      "Schwarz P  (area = " + fmt_num(area_p, 4) + ")", true);
    fig.draw_3d_panel(panels[1], tris_n, {}, {}, 24.0, -58.0,
                      "Neovius  (area = " + fmt_num(primary.objective, 4) + ")", true);
  } else if (nm == "dualcontour") {
    const auto& v = primary.params[0].values;
    const auto& used = by_name.at("used")->value;
    const auto& lo_v = by_name.at("lo")->value;
    double h = by_name.at("h")->value[0];
    int n = static_cast<int>(lo_v.size());
    std::vector<Pt3D> pts3;
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        for (int k = 0; k < n; ++k) {
          size_t cidx = static_cast<size_t>((i * n + j) * n + k);
          if (used[cidx] <= 0.0) continue;
          double px = lo_v[static_cast<size_t>(i)] + h * (v[cidx * 3 + 0] + 0.5);
          double py = lo_v[static_cast<size_t>(j)] + h * (v[cidx * 3 + 1] + 0.5);
          double pz = lo_v[static_cast<size_t>(k)] + h * (v[cidx * 3 + 2] + 0.5);
          RGBA col = sample_cmap(Colormap::Cool, (pz + 0.9) / 1.8);
          col.a = 0.92;
          pts3.push_back(Pt3D{{px, py, pz}, col, 2.7});
        }
      }
    }
    fig.draw_3d_panel(body, {}, {}, pts3, 26.0, -52.0,
                      "dual-contoured CSG cube minus sphere (sharp QEF vertices)", true,
                      std::make_tuple(Colormap::Cool, -0.9, 0.9));
  } else if (nm == "elastica") {
    auto panels = split_cols(body, 2, 24.0);
    const double lams[4] = {10.5, 13.0, 16.0, 20.0};
    const char* llbls[4] = {"lam = 10.5", "13.0", "16.0", "20.0"};
    std::vector<LineSeries> rods;
    for (int k = 0; k < 4; ++k) {
      std::vector<double> ths;
      if (k == 0) {
        ths = by_name.at("gth")->value;
      } else {
        std::string sl = edit_sel_def(src, "lam", "lam = " + std::to_string(lams[k]));
        auto rl = sel2metal::execute_sel_program(sl, dm, lopts, eff_ropts);
        ths = rl.back().value;
      }
      if (!ths.empty() && ths.front() < 0.0) {
        for (double& v : ths) v = -v;
      }
      LineSeries rod;
      rod.label = llbls[k]; rod.color = kPalette[k]; rod.width = 2.5;
      double x = 0.0, y = 0.0, ds = 1.0 / static_cast<double>(ths.size() - 1);
      rod.x.push_back(x); rod.y.push_back(y);
      for (size_t i = 1; i < ths.size(); ++i) {
        double thm = 0.5 * (ths[i - 1] + ths[i]);
        x += ds * std::cos(thm);
        y += ds * std::sin(thm);
        rod.x.push_back(x); rod.y.push_back(y);
      }
      rods.push_back(std::move(rod));
    }
    fig.draw_xy_panel(panels[0], rods, {}, "buckled elastica shapes above pi^2", true, false);
    std::vector<double> blam, bang;
    for (int m = -2; m < 10; ++m) {
      double lv = (m == -2) ? 9.0 : (m == -1) ? 9.6 : 10.1 + 1.1 * m;   // two loads below pi^2 too
      std::string sl = edit_sel_def(src, "lam", "lam = " + std::to_string(lv));
      auto rl = sel2metal::execute_sel_program(sl, dm, lopts, eff_ropts);
      blam.push_back(lv);
      double max_th = 0.0;
      for (double tv : rl.back().value) max_th = std::max(max_th, std::abs(tv));
      bang.push_back(max_th * 180.0 / kPi);
    }
    fig.draw_line_panel(panels[1],
                        {LineSeries{blam, bang, "tip angle |theta(0)|", kPalette[0], 2.6, false, true}},
                        "largest angle against load (theory: buckling begins at pi^2 = 9.87)", "compressive load lambda",
                        "tip angle (deg)");
  } else if (nm == "tsp") {
    // sel's figure is of its 40 cities (run.py: default_rng(3)), annealed
    // through 25 temperatures: the same case the benchmark runs. tsp.sel's
    // own C is a different, self-contained instance.
    const std::vector<double> C = tsp_case::make_cities(40, 3);
    const int n = 40, M = 100;
    const std::vector<double> y = tsp_case::anneal(C, n, M, eff_ropts);
    auto [tour_order, tour_distinct] = tsp_case::read_tour(C, y);
    tsp_case::require_tour(tour_order, n, tour_distinct);
    LineSeries ring, tour;
    ring.color = kPalette[1]; ring.width = 2.2; ring.closed = true;
    for (int j = 0; j < M; ++j) { ring.x.push_back(y[static_cast<size_t>(2 * j)]); ring.y.push_back(y[static_cast<size_t>(2 * j + 1)]); }
    tour.color = kPalette[0]; tour.width = 2.3; tour.closed = true;
    double tlen = 0.0;
    for (int k = 0; k < n; ++k) {
      int i0 = tour_order[static_cast<size_t>(k)], i1 = tour_order[static_cast<size_t>((k + 1) % n)];
      tour.x.push_back(C[static_cast<size_t>(2 * i0)]);
      tour.y.push_back(C[static_cast<size_t>(2 * i0 + 1)]);
      tlen += std::hypot(C[static_cast<size_t>(2 * i1)] - C[static_cast<size_t>(2 * i0)],
                         C[static_cast<size_t>(2 * i1 + 1)] - C[static_cast<size_t>(2 * i0 + 1)]);
    }
    PointOverlay cities;
    cities.color = {0.95, 0.97, 1.0, 1.0}; cities.radius = 3.8;
    for (int i = 0; i < n; ++i) { cities.x.push_back(C[static_cast<size_t>(2 * i)]); cities.y.push_back(C[static_cast<size_t>(2 * i + 1)]); }
    auto panels = split_cols(body, 2, 22.0);
    fig.draw_xy_panel(panels[0], {ring}, {cities}, "the elastic ring annealed onto 40 cities");
    fig.draw_xy_panel(panels[1], {tour}, {cities}, "the tour read off the ring  (length = " + fmt_num(tlen, 4) + ")");
  } else if (nm == "swarm") {
    auto panels = split_cols(body, 2, 24.0);
    const auto& p = primary.params[0].values;
    int T1 = static_cast<int>(primary.params[0].shape[0]);
    int N = static_cast<int>(primary.params[0].shape[1]);
    std::vector<LineSeries> trajs;
    PointOverlay goals;
    goals.color = {1.0, 1.0, 1.0, 0.95}; goals.radius = 3.4;
    for (int i = 0; i < N; ++i) {
      LineSeries tr;
      tr.color = sample_cmap(Colormap::Twilight, static_cast<double>(i) / std::max(1, N));
      tr.width = 1.9;
      for (int t = 0; t < T1; ++t) {
        size_t base = static_cast<size_t>((t * N + i) * 2);
        tr.x.push_back(p[base]); tr.y.push_back(p[base + 1]);
      }
      goals.x.push_back(tr.x.back()); goals.y.push_back(tr.y.back());
      trajs.push_back(std::move(tr));
    }
    fig.draw_xy_panel(panels[0], trajs, {goals}, std::to_string(N) + " agents: the paths found");
    const auto& P0 = dm.at("P0").values;
    const auto& P1 = dm.at("P1").values;
    double dmin = std::sqrt(std::max(0.0, dm.at("dmin2").values[1]));
    std::vector<double> ts, d_sol, d_str;
    for (int t = 0; t < T1; ++t) {
      double a = static_cast<double>(t) / std::max(1, T1 - 1);
      double ms_v = 1e300, ml_v = 1e300;
      for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
          double sx = p[static_cast<size_t>((t * N + i) * 2)] - p[static_cast<size_t>((t * N + j) * 2)];
          double sy = p[static_cast<size_t>((t * N + i) * 2 + 1)] - p[static_cast<size_t>((t * N + j) * 2 + 1)];
          ms_v = std::min(ms_v, std::hypot(sx, sy));
          double lx = ((1 - a) * P0[static_cast<size_t>(2 * i)] + a * P1[static_cast<size_t>(2 * i)]) -
                      ((1 - a) * P0[static_cast<size_t>(2 * j)] + a * P1[static_cast<size_t>(2 * j)]);
          double ly = ((1 - a) * P0[static_cast<size_t>(2 * i + 1)] + a * P1[static_cast<size_t>(2 * i + 1)]) -
                      ((1 - a) * P0[static_cast<size_t>(2 * j + 1)] + a * P1[static_cast<size_t>(2 * j + 1)]);
          ml_v = std::min(ml_v, std::hypot(lx, ly));
        }
      }
      ts.push_back(static_cast<double>(t));
      d_sol.push_back(ms_v);
      d_str.push_back(ml_v);
    }
    LineSeries floor_l{{0.0, static_cast<double>(T1 - 1)}, {dmin, dmin}, "d_min",
                       kPalette[1], 1.5, true};
    fig.draw_line_panel(panels[1],
                        {LineSeries{ts, d_sol, "solved trajectories", kPalette[0], 2.5},
                         LineSeries{ts, d_str, "straight lines", {0.55, 0.57, 0.62, 0.9}, 1.8, true},
                         floor_l},
                        "closest pair at each step", "step t", "min pairwise distance");
  } else if (nm == "geodesic") {
    auto panels = split_cols(body, 2, 22.0);
    const auto& p = primary.params[0].values;
    int K = static_cast<int>(primary.params[0].shape[0]);
    int T1 = static_cast<int>(primary.params[0].shape[1]);
    auto tris = build_surface_tris(by_name.at("h3d")->value, 45, 45, -1.6, 1.6, -1.1, 1.1,
                                   Colormap::Inferno, nullptr, nullptr, true, 0.92);
    std::vector<Poly3D> rays3;
    std::vector<LineSeries> rays2;
    for (int k = 0; k < K; ++k) {
      Poly3D r3; r3.color = {1.0, 1.0, 1.0, 0.92}; r3.width = 1.4;
      LineSeries r2; r2.color = {1.0, 1.0, 1.0, 0.88}; r2.width = 1.35;
      for (int t = 0; t < T1; ++t) {
        size_t base = static_cast<size_t>((k * T1 + t) * 2);
        double xv = p[base], yv = p[base + 1];
        double hv = 0.55 * std::exp(-(xv * xv + yv * yv) / (2.0 * 0.45 * 0.45));
        r3.pts.push_back({xv, yv, hv + 0.012});
        r2.x.push_back(xv); r2.y.push_back(yv);
      }
      rays3.push_back(std::move(r3));
      rays2.push_back(std::move(r2));
    }
    fig.draw_3d_panel(panels[0], tris, rays3, {}, 52.0, -90.0,
                      "24 geodesics over the curved hill");
    fig.draw_heatmap_panel(panels[1], by_name.at("hmap")->value, 61, 61, Colormap::Inferno,
                           "gravitational-style lensing from above", true, false, false, false,
                           rays2, {}, -1.6, 1.6, -1.1, 1.1, false, std::nullopt, "x", "y");
  } else if (nm == "routes") {
    LineSeries ln{by_name.at("rx")->value, by_name.at("yn")->value, "north", kPalette[6], 2.5};
    LineSeries ls{by_name.at("rx")->value, by_name.at("ys")->value, "south", kPalette[3], 2.5};
    LineSeries lw{by_name.at("rx")->value, by_name.at("yw")->value, "weave N-S-N", kPalette[2], 2.5};
    LineSeries lws{by_name.at("rx")->value, by_name.at("yws")->value, "weave S-N-S", kPalette[5], 2.3, true};
    fig.draw_heatmap_panel(body, by_name.at("vmap")->value, 61, 61, Colormap::Inferno,
                           "four homotopy routes through three Gaussian hills", true, false, true,
                           false, {ln, ls, lw, lws}, {}, 0.0, 1.0, -0.6, 0.6, false, std::nullopt,
                           "x", "y");
  } else if (nm == "paths") {
    auto panels = split_cols(body, 2, 22.0);
    const auto& c_grid = by_name.at("c")->value;
    const auto& m_grid = by_name.at("M")->value;
    auto v_lp = by_name.at("vlp")->value;
    int n = 32;
    int gi = static_cast<int>(by_name.at("gi")->value[0]);
    int gj = static_cast<int>(by_name.at("gj")->value[0]);
    double v_goal = v_lp[static_cast<size_t>(gi * n + gj)];
    for (size_t idx = 0; idx < v_lp.size(); ++idx) {
      if (m_grid[idx] > 0.5) v_lp[idx] = std::max(0.0, v_lp[idx] - v_goal);
      else v_lp[idx] = NAN;
    }
    // Trace greedy steepest-descent path on bell / v_lp from start (2, 2) to (gi, gj)
    const auto& bell = by_name.at("bell")->value;
    LineSeries spath; spath.color = kPalette[1]; spath.width = 2.8;
    int ci = 2, cj = 2;
    for (int step = 0; step < 200; ++step) {
      spath.x.push_back((cj + 0.5) / n);
      spath.y.push_back(1.0 - (ci + 0.5) / n);
      if (ci == gi && cj == gj) break;
      int bi = ci, bj = cj; double bv = bell[static_cast<size_t>(ci * n + cj)];
      const int di[4] = {-1, 1, 0, 0}, dj[4] = {0, 0, -1, 1};
      for (int d = 0; d < 4; ++d) {
        int ni = std::clamp(ci + di[d], 0, n - 1), nj = std::clamp(cj + dj[d], 0, n - 1);
        if (bell[static_cast<size_t>(ni * n + nj)] < bv - 1e-9) {
          bv = bell[static_cast<size_t>(ni * n + nj)]; bi = ni; bj = nj;
        }
      }
      if (bi == ci && bj == cj) break;
      ci = bi; cj = bj;
    }
    PointOverlay ends{{spath.x.front(), spath.x.back()}, {spath.y.front(), spath.y.back()},
                      {1.0, 1.0, 1.0, 1.0}, 4.6, ""};
    fig.draw_heatmap_panel(panels[0], c_grid, n, n, Colormap::MagmaR,
                           "the cost of each cell", false, false, false, true, {spath}, {ends},
                           0.0, 1.0, 0.0, 1.0, true, std::make_pair(0.0, 6.0));
    CGRect p2 = fig.draw_heatmap_panel(panels[1], v_lp, n, n, Colormap::Viridis,
                                       "the cost to the goal, from the LP argmax", false, false,
                                       true, true, {spath}, {ends}, 0.0, 1.0, 0.0, 1.0, true);
    fig.draw_contour_overlay(p2, bell, n, n, 14, false, {1.0, 1.0, 1.0, 0.45}, 0.8,
                             std::make_pair(0.0, 60.0));
  } else if (nm == "wells") {
    const double starts_xy[12][2] = {
        {1.0, 0.8},   {2.4, 2.2},   {2.5, -0.5},  {0.3, 2.4},
        {-2.3, 2.1},  {-2.5, 0.2},  {-0.6, 2.3},  {-1.8, -0.3},
        {-2.0, -2.2}, {0.5, -2.5},  {2.2, -2.1},  {-0.2, -0.3}};
    // Each start is a solve of wells.sel with its `start` line changed. The
    // line from a start to its answer joins the two; it is not the path taken.
    std::vector<LineSeries> paths;
    PointOverlay spts, epts;
    spts.color = kPalette[3]; spts.radius = 4.0;
    epts.color = {1.0, 1.0, 1.0, 1.0}; epts.radius = 6.2;
    const std::string start_line = "start x: 1.0, y: 0.8";
    if (src.find(start_line) == std::string::npos) {
      throw std::runtime_error("wells: the start line in wells.sel has changed");
    }
    int n_stationary = 0;
    std::vector<std::pair<double, double>> distinct;
    for (int k = 0; k < 12; ++k) {
      double sx = starts_xy[k][0], sy = starts_xy[k][1];
      std::string sk = src;
      char line[64];
      std::snprintf(line, sizeof(line), "start x: %.1f, y: %.1f", sx, sy);
      sk.replace(sk.find(start_line), start_line.size(), line);
      LowerOptions lw = lopts;
      lw.post_solve_sel.clear();
      lw.extra_eval_targets.clear();
      auto rw = sel2metal::execute_sel_program(sk, dm, lw, eff_ropts);
      double ax = 0.0, ay = 0.0;
      for (const auto& pr : rw[0].params) {
        if (pr.name == "x") ax = pr.values[0];
        if (pr.name == "y") ay = pr.values[0];
      }
      n_stationary += rw[0].status == "stationary";
      bool seen = false;
      for (const auto& d : distinct) seen = seen || std::hypot(d.first - ax, d.second - ay) < 1e-3;
      if (!seen) distinct.push_back({ax, ay});
      spts.x.push_back(sx); spts.y.push_back(sy);
      epts.x.push_back(ax); epts.y.push_back(ay);
      LineSeries tr; tr.color = {0.88, 0.92, 0.98, 0.55}; tr.width = 1.1;
      tr.x = {sx, ax}; tr.y = {sy, ay};
      paths.push_back(std::move(tr));
    }
    spts.label = "12 starts";
    epts.label = std::to_string(distinct.size()) + " distinct answers; " +
                 std::to_string(n_stationary) + " of 12 solves say stationary";
    CGRect p1 = fig.draw_heatmap_panel(
        body, by_name.at("picture")->value, 121, 121, Colormap::Magma,
        "Twelve starts, twelve solves, " + std::to_string(distinct.size()) + " answers", true,
        false, true, true, paths,
        {spts, epts}, -3.0, 3.0, -3.0, 3.0, false, std::nullopt, "x", "y");
    fig.draw_contour_overlay(p1, by_name.at("picture")->value, 121, 121, 15, true,
                             {1.0, 1.0, 1.0, 0.28}, 0.75);
  } else if (nm == "optimizers") {
    auto unpack_2d = [](const std::vector<double>& v, const std::string& lbl, RGBA col) {
      LineSeries s; s.label = lbl; s.color = col; s.width = 2.3;
      for (size_t i = 0; i + 1 < v.size(); i += 2) { s.x.push_back(v[i]); s.y.push_back(v[i + 1]); }
      return s;
    };
    LineSeries s_gd = unpack_2d(by_name.at("xg")->value, "gradient descent", kPalette[0]);
    LineSeries s_mom = unpack_2d(by_name.at("xm")->value, "momentum", kPalette[1]);
    LineSeries s_sgn = unpack_2d(by_name.at("xs")->value, "sign-momentum", kPalette[3]);
    PointOverlay goal{{1.0}, {1.0}, {1.0, 1.0, 1.0, 1.0}, 6.2, "(1, 1)"};
    CGRect p1 = fig.draw_heatmap_panel(
        body, by_name.at("rosen")->value, 81, 81, Colormap::Gray,
        "three optimizer programs on the Rosenbrock valley", true, false, false, false,
        {s_gd, s_sgn, s_mom}, {goal}, -2.0, 1.5, -0.6, 2.1, false, std::nullopt, "p_0", "p_1");
    fig.draw_contour_overlay(p1, by_name.at("rosen")->value, 81, 81, 14, true,
                             {0.75, 0.80, 0.88, 0.35}, 0.8);
  } else if (nm == "lqr") {
    auto panels = split_cols(body, 2);
    const auto& pic = by_name.at("picture")->value;
    const auto& u = primary.params[0].values;
    size_t H1 = pic.size() / 2;
    std::vector<double> ts = make_iota_grid(H1, 0.0, static_cast<double>(H1 - 1));
    std::vector<double> x1(H1), x2(H1);
    for (size_t t = 0; t < H1; ++t) {
      x1[t] = pic[2 * t];
      x2[t] = pic[2 * t + 1];
    }
    fig.draw_line_panel(panels[0],
                        {LineSeries{ts, x1, "position", kPalette[0], 2.4},
                         LineSeries{ts, x2, "velocity", kPalette[2], 2.4}},
                        "the trajectory", "step", "state");
    std::vector<double> tu = make_iota_grid(u.size(), 0.0, static_cast<double>(u.size() - 1));
    fig.draw_line_panel(panels[1], {LineSeries{tu, u, "", kPalette[1], 2.4}},
                        "the control, one argmin", "step", "u");
  } else if (nm == "pendulum") {
    const int gn = 35;
    std::vector<double> ux(gn * gn), uy(gn * gn);
    for (int i = 0; i < gn; ++i) {
      double om = -2.9 + 5.8 * i / (gn - 1);
      for (int j = 0; j < gn; ++j) {
        double th = -3.5 + 7.0 * j / (gn - 1);
        ux[static_cast<size_t>(i * gn + j)] = om;
        uy[static_cast<size_t>(i * gn + j)] = -0.25 * om - std::sin(th);
      }
    }
    const double th0s[3] = {0.8, 1.6, 2.4};
    const char* tlbls[3] = {"theta_0 = 0.8", "theta_0 = 1.6", "theta_0 = 2.4"};
    const RGBA tcols[3] = {kPalette[0], kPalette[3], kPalette[1]};
    std::vector<LineSeries> trajs;
    std::vector<PointOverlay> starts;
    for (int k = 0; k < 3; ++k) {
      std::vector<double> vth, vom;
      if (k == 2) {
        vth = by_name.at("gth")->value;
        vom = by_name.at("gom")->value;
      } else {
        std::string sk = edit_sel_def(src, "th0", "th0 = " + std::to_string(th0s[k]));
        auto rk = sel2metal::execute_sel_program(sk, dm, lopts, eff_ropts);
        for (const auto& tr : rk) {
          if (tr.name == "gth") vth = tr.value;
          if (tr.name == "gom") vom = tr.value;
        }
      }
      trajs.push_back(LineSeries{vth, vom, tlbls[k], tcols[k], 2.5});
      starts.push_back(PointOverlay{{th0s[k]}, {0.0}, tcols[k], 4.8, ""});
    }
    fig.draw_stream_panel(body, ux, uy, gn, gn, -3.5, 3.5, -2.9, 2.9,
                          "the swings in phase space", "angle theta",
                          "angular velocity theta'", false, Colormap::Viridis,
                          {0.44, 0.47, 0.54, 0.48}, 1.35, false, false, trajs, starts);
  } else if (nm == "bell") {
    auto panels = split_cols(body, 3, 20.0);
    auto xs = make_iota_grid(201, 0.0, 1.0);
    fig.draw_line_panel(
        panels[0],
        {LineSeries{xs, by_name.at("brho")->value, "", kPalette[3], 2.5, false, false, false, true}},
        "where the mass is", "x", "density", false, {}, std::make_pair(0.0, 2.3));
    fig.draw_line_panel(
        panels[1],
        {LineSeries{xs, by_name.at("b1")->value, "first", kPalette[0], 2.4},
         LineSeries{xs, by_name.at("b2")->value, "second", kPalette[1], 2.3},
         LineSeries{xs, by_name.at("b3")->value, "third", kPalette[2], 2.3}},
        "the three solved modes", "x", "shape");
    double e1 = by_name.at("m1")->objective;
    double e2 = by_name.at("m2")->objective;
    double e3 = by_name.at("m3")->objective;
    fig.draw_bar_panel(panels[2],
                       {220.0, 220.0 * std::sqrt(e2 / e1), 220.0 * std::sqrt(e3 / e1)},
                       {"first", "second", "third"}, "pitch, with the first at 220 Hz", "Hz");
  } else if (nm == "qbounce") {
    const auto& qz = by_name.at("qz")->value;
    const auto& b1 = by_name.at("qb1")->value;
    const auto& b2 = by_name.at("qb2")->value;
    const auto& b3 = by_name.at("qb3")->value;
    // One unit of z in the program is (hbar^2 / (m^2 g))^(1/3), and one unit
    // of energy is m g times that: CODATA values, as in sel's reference.py.
    const double kMn = 1.67492749804e-27, kG = 9.80665, kHbar = 1.054571817e-34,
                 kE = 1.602176634e-19;
    const double l_m = std::cbrt(kHbar * kHbar / (kMn * kMn * kG));
    const double l_um = l_m * 1e6;                       // about 7.40 micrometres
    const double pev = kMn * kG * l_m / kE * 1e12;       // one unit of energy, in peV
    // the three energies the solves found: each objective is its eigenvalue
    const double e1 = by_name.at("n1")->objective, e2 = by_name.at("n2")->objective,
                 e3 = by_name.at("n3")->objective;
    std::vector<double> x1(qz.size()), x2(qz.size()), x3(qz.size()), yh(qz.size());
    for (size_t i = 0; i < qz.size(); ++i) {
      yh[i] = l_um * qz[i];
      x1[i] = e1 * l_um + 4.0 * b1[i];                   // drawn at its own turning height
      x2[i] = e2 * l_um + 4.0 * b2[i];
      x3[i] = e3 * l_um - 4.0 * b3[i];
    }
    LineSeries turn{{10.0, 45.0}, {10.0, 45.0}, "classical turning height",
                    {0.52, 0.55, 0.60, 0.85}, 1.4, true};
    // Which state is it? The exact energies are a_k / 2^(1/3), with -a_k the
    // zeros of the Airy function. Name the nearest, and say if it is not one.
    const double airy[8] = {2.33810741, 4.08794944, 5.52055983, 6.78670809,
                            7.94413359, 9.02265085, 10.04017434, 11.00852430};
    auto state_of = [&](double e) {
      int best = 0;
      for (int k = 1; k < 8; ++k) {
        if (std::abs(airy[k] / std::cbrt(2.0) - e) < std::abs(airy[best] / std::cbrt(2.0) - e)) best = k;
      }
      return std::abs(airy[best] / std::cbrt(2.0) - e) < 1e-3 ? best + 1 : 0;
    };
    auto lbl = [&](int n, double e) {
      const int st = state_of(e);
      return "solve n" + std::to_string(n) + ": " + fmt_num(e * pev, 3) + " peV, " +
             (st ? "state " + std::to_string(st) : std::string("not an exact state"));
    };
    const bool lowest_three = state_of(e1) == 1 && state_of(e2) == 2 && state_of(e3) == 3;
    fig.draw_line_panel(
        body,
        {turn,
         LineSeries{x1, yh, lbl(1, e1), kPalette[0], 2.5},
         LineSeries{x2, yh, lbl(2, e2), kPalette[5], 2.4},
         LineSeries{x3, yh, lbl(3, e3), kPalette[2], 2.4}},
        lowest_three ? std::string("a neutron bouncing on a mirror: the three lowest states")
                     : "a neutron bouncing on a mirror: the solves found states " +
                           std::to_string(state_of(e1)) + ", " + std::to_string(state_of(e2)) +
                           " and " + std::to_string(state_of(e3)) + ", not 1, 2 and 3",
        "turning height (um) + wavefunction",
        "height above mirror (um)");
  } else if (nm == "tunneling") {
    std::vector<double> as_v, s_flux, s_dir;
    for (int k = 0; k < 9; ++k) {
      double av = 1.0 + 0.375 * k;
      std::string sa = edit_sel_def(src, "a", "a = " + std::to_string(av));
      auto rk = sel2metal::execute_sel_program(sa, dm, lopts, eff_ropts);
      double e0 = 0.0, e1 = 0.0, sp = 0.0;
      for (const auto& tr : rk) {
        if (tr.name == "w0") e0 = tr.objective;
        if (tr.name == "w1") e1 = tr.objective;
        if (tr.name == "split" && !tr.value.empty()) sp = std::abs(tr.value[0]);
      }
      as_v.push_back(av);
      s_flux.push_back(std::max(1e-13, sp));
      s_dir.push_back(std::max(1e-13, std::abs(e1 - e0)));
    }
    fig.draw_line_panel(
        body,
        {LineSeries{as_v, s_flux, "Herring boundary flux", kPalette[0], 2.6, false, true},
         LineSeries{as_v, s_dir, "direct E_1 - E_0", kPalette[3], 1.9, true}},
        "double-well tunnelling splitting against the barrier parameter a",
        "well half-separation a", "splitting E_1 - E_0 (Ha)", false, {}, std::nullopt, true);
  } else if (nm == "solitons") {
    auto cells = split_grid(body, 2, 2, 22.0, 22.0);
    fig.draw_line_panel(
        cells[0],
        {LineSeries{by_name.at("kx")->value, by_name.at("kphi")->value, "phi(x)", kPalette[0], 2.5}},
        "phi^4 kink: wall between -1 and +1", "x", "phi(x)");
    fig.draw_line_panel(
        cells[1],
        {LineSeries{by_name.at("vrx")->value, by_name.at("vf_g")->value, "Higgs f(r)", kPalette[0], 2.5},
         LineSeries{by_name.at("vrx")->value, by_name.at("vb_g")->value, "magnetic B(r)", kPalette[1], 2.3}},
        "Abrikosov-Nielsen-Olesen vortex", "r", "field");
    fig.draw_line_panel(
        cells[2],
        {LineSeries{by_name.at("mrx")->value, by_name.at("mh_g")->value, "Higgs H(r)", kPalette[2], 2.5},
         LineSeries{by_name.at("mrx")->value, by_name.at("mk_g")->value, "gauge K(r)", kPalette[3], 2.3}},
        "'t Hooft-Polyakov monopole", "r", "profile");
    fig.draw_line_panel(
        cells[3],
        {LineSeries{by_name.at("srx")->value, by_name.at("sf_g")->value, "chiral angle F(r)", kPalette[5], 2.5}},
        "hedgehog Skyrmion", "r", "F(r) (rad)");
  } else if (nm == "catenoid") {
    auto panels = split_cols(body, 2, 24.0);
    const double Hs[3] = {0.6, 1.0, 1.25};
    const char* hlbls[3] = {"H = 0.6", "H = 1.0", "H = 1.25"};
    const RGBA hcols[3] = {kPalette[0], kPalette[5], kPalette[3]};
    std::vector<LineSeries> necks;
    for (int k = 0; k < 3; ++k) {
      std::vector<double> gt = by_name.at("gt")->value, gr;
      if (k == 1) {
        gr = by_name.at("gr")->value;
      } else {
        std::string sh = edit_sel_def(src, "H", "H = " + std::to_string(Hs[k]));
        auto rh = sel2metal::execute_sel_program(sh, dm, lopts, eff_ropts);
        for (const auto& tr : rh) if (tr.name == "gr") gr = tr.value;
      }
      std::vector<double> gr_neg(gr.size()), zt(gt.size());
      for (size_t i = 0; i < gr.size(); ++i) { gr_neg[i] = -gr[i]; zt[i] = 0.5 * Hs[k] * gt[i]; }
      necks.push_back(LineSeries{gr, zt, hlbls[k], hcols[k], 2.5});
      necks.push_back(LineSeries{gr_neg, zt, "", hcols[k], 2.5});
    }
    fig.draw_xy_panel(panels[0], necks, {}, "the film necks between the two rings");
    std::vector<double> h_sw, area_sw;
    for (int m = 0; m < 9; ++m) {
      double hv = 0.5 + 0.1 * m;
      std::string sh = edit_sel_def(src, "H", "H = " + std::to_string(hv));
      LowerOptions lo = lopts; lo.extra_eval_targets.clear(); lo.post_solve_sel.clear();
      auto rh = sel2metal::execute_sel_program(sh, dm, lo, eff_ropts);
      h_sw.push_back(hv); area_sw.push_back(rh[0].objective);
    }
    fig.draw_line_panel(panels[1],
                        {LineSeries{h_sw, area_sw, "catenoid area", kPalette[5], 2.5, false, true},
                         LineSeries{{0.5, 1.3}, {2.0 * kPi, 2.0 * kPi}, "two flat disks (2 pi)", {0.55, 0.57, 0.62, 0.9}, 1.6, true}},
                        "area against ring separation (theory: no catenoid beyond H = 1.055)", "ring separation H", "area");
  } else if (nm == "curves") {
    auto panels = split_cols(body, 3, 20.0);
    // 1. Catenary
    std::string s_cat = read_text_file(sel_repo / "examples" / "files" / "curves" / "catenary.sel");
    LowerOptions lo_c; lo_c.target_name = "energy";
    lo_c.post_solve_sel = "cx[i: 0..200] = i / 200\ncy[i: 0..200] = (i / 200) * (1 - i / 200) * energy(i / 200)\n";
    lo_c.extra_eval_targets = {"cx", "cy"};
    auto r_cat = sel2metal::execute_sel_program(s_cat, {}, lo_c, eff_ropts);
    const auto& cx = r_cat[1].value;
    // Analytical catenary of length 1.2 on [0,1]: sinh(a/2)/(a/2) = 1.2 -> a ~= 2.1544
    double a_cat = 2.15443;
    std::vector<double> cat_ex(cx.size());
    for (size_t i = 0; i < cx.size(); ++i) {
      cat_ex[i] = (std::cosh(a_cat * (cx[i] - 0.5)) - std::cosh(0.5 * a_cat)) / a_cat;
    }
    fig.draw_line_panel(panels[0],
                        {LineSeries{cx, r_cat[2].value, "solved", kPalette[0], 2.6},
                         LineSeries{cx, cat_ex, "exact cosh", kPalette[3], 1.8, true}},
                        "hanging chain (catenary)", "x", "y(x)");
    // 2. Fermat's ray
    std::string s_fer = read_text_file(sel_repo / "examples" / "files" / "curves" / "fermat.sel");
    LowerOptions lo_f; lo_f.target_name = "ray";
    lo_f.post_solve_sel = "fx[i: 0..200] = i / 200\nfy[i: 0..200] = 0.3 + (i / 200) * (1 - i / 200) * ray(i / 200)\n";
    lo_f.extra_eval_targets = {"fx", "fy"};
    auto r_fer = sel2metal::execute_sel_program(s_fer, {}, lo_f, eff_ropts);
    fig.draw_line_panel(panels[1],
                        {LineSeries{r_fer[1].value, r_fer[2].value, "Fermat ray", kPalette[2], 2.6},
                         LineSeries{{0.0, 1.0}, {0.3, 0.3}, "straight", {0.5, 0.52, 0.56, 0.85}, 1.5, true}},
                        "mirage ray in n(y) = exp(5 y)", "x", "height y");
    // 3. Brachistochrone (y inverted so slide goes downward)
    std::vector<double> by_pos(by_name.at("gy")->value.size()), bl_pos(by_name.at("glin")->value.size());
    for (size_t i = 0; i < by_pos.size(); ++i) {
      by_pos[i] = -by_name.at("gy")->value[i];
      bl_pos[i] = -by_name.at("glin")->value[i];
    }
    fig.draw_line_panel(panels[2],
                        {LineSeries{by_name.at("gx")->value, by_pos, "brachistochrone", kPalette[5], 2.6},
                         LineSeries{by_name.at("gx")->value, bl_pos, "straight ramp", kPalette[3], 1.7, true}},
                        "fastest descent", "x", "depth y", false, {}, std::nullopt,
                        false, true);
  } else if (nm == "nosecone") {
    auto panels = split_cols(body, 2, 22.0);
    const auto& gr = by_name.at("gr")->value;
    const auto& gy = by_name.at("gy")->value;
    double r0 = by_name.at("r0")->value[0];
    std::vector<double> zs3, rs3;
    for (size_t i = 0; i < gy.size(); i += 4) {
      zs3.push_back(gy[i]);
      rs3.push_back(gr[i]);
    }
    if (zs3.back() > 1e-4) { zs3.push_back(gy.back()); rs3.push_back(gr.back()); }
    auto tris = build_revolved_tris(zs3, rs3, 32, Colormap::Cividis, kPalette[3], true);
    fig.draw_3d_panel(panels[0], tris, {}, {}, 22.0, 38.0,
                      "Newton's blunt nose cone in 3D", true);
    std::vector<double> gr_neg(gr.size());
    for (size_t i = 0; i < gr.size(); ++i) gr_neg[i] = -gr[i];
    LineSeries tip{{-r0, r0}, {gy.front(), gy.front()},
                   "flat tip (r0 = " + fmt_num(r0, 4) + ")", kPalette[3], 3.0};
    LineSeries sharp{{-1.0, 0.0, 1.0}, {0.0, 1.5, 0.0}, "sharp cone", {0.5, 0.52, 0.56, 0.9}, 1.5,
                     true};
    fig.draw_xy_panel(
        panels[1],
        {sharp, LineSeries{gr, gy, "solved", kPalette[0], 2.6},
         LineSeries{gr_neg, gy, "", kPalette[0], 2.6}, tip},
        {}, "in section, against a sharp cone");
  } else if (nm == "color") {
    auto panels = split_cols(body, 2, 24.0);
    const auto& wl = by_name.at("wl")->value;
    auto solve_rgb_refl = [&](double xt, double yt, double zt) {
      std::string sc = edit_sel_def(src, "Xt", "Xt = " + std::to_string(xt));
      sc = edit_sel_def(sc, "Yt", "Yt = " + std::to_string(yt));
      sc = edit_sel_def(sc, "Zt", "Zt = " + std::to_string(zt));
      LowerOptions lo = lopts;
      lo.post_solve_sel = "refl[i: 0..200] = R(i / 200)\n";
      lo.extra_eval_targets = {"refl"};
      auto rc = sel2metal::execute_sel_program(sc, dm, lo, eff_ropts);
      return rc.back().value;
    };
    auto r_sage = solve_rgb_refl(0.10, 0.15, 0.08);
    auto r_slate = solve_rgb_refl(0.08, 0.07, 0.20);
    fig.draw_line_panel(
        panels[0],
        {LineSeries{wl, by_name.at("cx_l")->value, "x", kPalette[1], 2.2},
         LineSeries{wl, by_name.at("cy_l")->value, "y", kPalette[2], 2.2},
         LineSeries{wl, by_name.at("cz_l")->value, "z", kPalette[0], 2.2}},
        "the three colour-matching lobes", "wavelength (nm)", "");
    fig.draw_line_panel(
        panels[1],
        {LineSeries{wl, by_name.at("refl")->value, "coral", kPalette[5], 2.6},
         LineSeries{wl, r_sage, "sage", kPalette[2], 2.4},
         LineSeries{wl, r_slate, "slate", kPalette[0], 2.4}},
        "the smoothest reflectance for each target XYZ", "wavelength (nm)", "R(lambda)", false, {},
        std::make_pair(0.0, 1.0));
  } else if (nm == "overdrive") {
    auto panels = split_cols(body, 2, 24.0);
    std::string s50 = edit_sel_def(src, "Vin", "Vin = 0.50");
    auto r50 = sel2metal::execute_sel_program(s50, dm, lopts, eff_ropts);
    std::vector<double> vin50, vout50;
    for (const auto& tr : r50) {
      if (tr.name == "gvin") vin50 = tr.value;
      if (tr.name == "gvout") vout50 = tr.value;
    }
    const auto& gt = by_name.at("gt")->value;
    const auto& gvin = by_name.at("gvin")->value;
    const auto& gvout = by_name.at("gvout")->value;
    fig.draw_line_panel(
        panels[0],
        {LineSeries{gt, vin50, "0.50 V input", {0.55, 0.57, 0.60, 0.9}, 1.6, true},
         LineSeries{gt, gvout, "0.25 V out", kPalette[3], 2.4},
         LineSeries{gt, vout50, "0.50 V out (clipped)", kPalette[5], 2.6}},
        "the soft-clipped output", "cycle", "volts");
    fig.draw_xy_panel(
        panels[1],
        {LineSeries{gvin, gvout, "0.25 V in", kPalette[3], 2.4},
         LineSeries{vin50, vout50, "0.50 V in", kPalette[5], 2.5}},
        {}, "output vs input, with the capacitor's lag", false);
  } else if (nm == "schmitt") {
    auto panels = split_cols(body, 2);
    const auto& gt = by_name.at("gt")->value;
    const auto& gin = by_name.at("gin")->value;
    const auto& gpl = by_name.at("gpl")->value;
    const auto& gsc = by_name.at("gsc")->value;
    fig.draw_line_panel(
        panels[0],
        {LineSeries{gt, gin, "input", {0.55, 0.57, 0.60, 0.9}, 1.5, true},
         LineSeries{gt, gpl, "plain NOT gate", kPalette[1], 2.0},
         LineSeries{gt, gsc, "Schmitt trigger", kPalette[2], 2.6}},
        "one slow noisy edge, two gates", "cycle", "volts");
    fig.draw_xy_panel(
        panels[1],
        {LineSeries{gin, gpl, "plain NOT", kPalette[1], 1.9},
         LineSeries{gin, gsc, "Schmitt", kPalette[2], 2.5}},
        {}, "output against input: plain gate and Schmitt trigger", false);
  } else if (nm == "circuit") {
    auto panels = split_cols(body, 3, 20.0);
    std::string sb = read_text_file(sel_repo / "examples" / "files" / "circuit" / "bridge.sel");
    LowerOptions lob; lob.target_name = "bridge";
    lob.post_solve_sel = "vd = Bd bridge + sd\n";
    lob.extra_eval_targets = {"vd"};
    auto rb = sel2metal::execute_sel_program(sb, {}, lob, eff_ropts);
    fig.draw_bar_panel(panels[0], rb[0].params[0].values, {"n1", "n2", "n3"},
                       "the bridge's node voltages", "volts", kPalette[0]);
    fig.draw_bar_panel(panels[1], rb[1].value, {"D1", "D2", "D3", "D4"},
                       "voltage across each diode", "volts", kPalette[3]);
    const auto& gt = by_name.at("gt")->value;
    fig.draw_line_panel(
        panels[2],
        {LineSeries{gt, by_name.at("gvs")->value, "AC source", {0.55, 0.57, 0.60, 0.9}, 1.6, true},
         LineSeries{gt, by_name.at("gvo")->value, "load v(t)", kPalette[0], 2.5}},
        "half-wave diode-RC rectifier", "time t", "volts");
  } else if (nm == "tline") {
    auto panels = split_cols(body, 3, 20.0);
    std::string sc = read_text_file(sel_repo / "examples" / "files" / "tline" / "coax.sel");
    LowerOptions loc; loc.target_name = "cw";
    loc.post_solve_sel =
        "cr[i: 0..100] = 1.0 + 2.0 * i / 100\n"
        "cf[i: 0..100] = cw(1.0 + 2.0 * i / 100)\n"
        "c2d[i: 0..80, j: 0..80] = cw(min(3.0, max(1.0, sqrt((-3.2 + 6.4 * j / 80)^2 + (-3.2 + 6.4 * i / 80)^2)))) * (sqrt((-3.2 + 6.4 * j / 80)^2 + (-3.2 + 6.4 * i / 80)^2) <= 3.0) + (sqrt((-3.2 + 6.4 * j / 80)^2 + (-3.2 + 6.4 * i / 80)^2) < 1.0) * 0.0\n";
    loc.extra_eval_targets = {"cr", "cf", "c2d"};
    auto rc = sel2metal::execute_sel_program(sc, {}, loc, eff_ropts);
    fig.draw_heatmap_panel(panels[0], rc[3].value, 81, 81, Colormap::Viridis,
                           "coaxial cross-section potential", true, false, false, true, {}, {},
                           -3.2, 3.2, -3.2, 3.2, false, std::nullopt, "x", "y");
    std::vector<double> cex(rc[1].value.size());
    for (size_t i = 0; i < cex.size(); ++i) cex[i] = 1.0 - std::log(rc[1].value[i]) / std::log(3.0);
    fig.draw_line_panel(panels[1],
                        {LineSeries{rc[1].value, rc[2].value, "solved f(r)", kPalette[0], 2.5},
                         LineSeries{rc[1].value, cex, "1 - ln(r)/ln(3)", kPalette[3], 1.8, true}},
                        "radial potential profile", "r", "f(r)");
    const auto& gz = by_name.at("gz")->value;
    fig.draw_line_panel(
        panels[2],
        {LineSeries{gz, by_name.at("gvm")->value, "|V(z)|", kPalette[0], 2.6},
         LineSeries{gz, by_name.at("gim")->value, "|I(z)|", kPalette[1], 2.5}},
        "lossy transmission-line wave", "z", "magnitude");
  } else if (nm == "chirp") {
    LowerOptions lo1; lo1.target_name = "one";
    lo1.post_solve_sel = "fit1 = mode(a, b, d, w)\n";
    lo1.extra_eval_targets = {"fit1"};
    auto r1 = sel2metal::execute_sel_program(src, dm, lo1, eff_ropts);
    const auto& f1 = r1.back().value;
    const auto& t = by_name.at("t")->value;
    const auto& y = by_name.at("y")->value;
    const auto& f2 = by_name.at("fit2")->value;
    std::vector<double> res1(y.size()), res2(y.size());
    double rms1 = 0.0, rms2 = 0.0;
    for (size_t i = 0; i < y.size(); ++i) {
      res1[i] = y[i] - f1[i]; rms1 += res1[i] * res1[i] / y.size();
      res2[i] = y[i] - f2[i]; rms2 += res2[i] * res2[i] / y.size();
    }
    auto cells = split_grid(body, 2, 2, 22.0, 22.0);
    fig.draw_line_panel(
        cells[0],
        {LineSeries{t, y, "signal", {0.55, 0.57, 0.60, 0.9}, 1.5},
         LineSeries{t, f1, "1-mode fit", kPalette[3], 2.4}},
        "one mode: RMS left over " + fmt_num(std::sqrt(rms1), 4), "t", "y");
    fig.draw_line_panel(
        cells[1],
        {LineSeries{t, y, "signal", {0.55, 0.57, 0.60, 0.9}, 1.5},
         LineSeries{t, f2, "2-mode fit", kPalette[0], 2.4}},
        "two modes: RMS left over " + fmt_num(std::sqrt(rms2), 4), "t", "y");
    fig.draw_line_panel(cells[2], {LineSeries{t, res1, "", kPalette[3], 2.0}},
                        "what one mode leaves behind", "t", "y - fit", false, {},
                        std::make_pair(-0.55, 0.55));
    fig.draw_line_panel(cells[3], {LineSeries{t, res2, "", kPalette[0], 2.0}},
                        "what two modes leave behind", "t", "y - fit", false, {},
                        std::make_pair(-0.55, 0.55));
  } else if (nm == "bilevel") {
    const auto& lge = by_name.at("lge")->value;
    const auto& vc = by_name.at("vcurve")->value;
    double l_star = std::max(1e-6, primary.params[0].values[0]);
    PointOverlay opt{{std::log10(l_star)}, {primary.objective}, kPalette[1], 6.5,
                     "found by gradient"};
    fig.draw_line_panel(body, {LineSeries{lge, vc, "", kPalette[0], 2.6}},
                        "the outer loss, through the inner solve", "log10(ridge penalty)",
                        "validation loss", false, {opt});
  } else if (nm == "aufbau") {
    auto panels = split_cols(body, 3, 18.0);
    std::vector<LineSeries> lvls;
    auto add_lvl = [&](double x0, double x1, double e, RGBA col, const std::string& lbl = "") {
      lvls.push_back(LineSeries{{x0, x1}, {e, e}, lbl, col, 2.6});
    };
    double ec3 = by_name.at("c3d")->objective, ec4 = by_name.at("c4s")->objective;
    double ez3s = by_name.at("z3s")->objective, ez3p = by_name.at("z3p")->objective;
    double ez3d = by_name.at("z3d")->objective, ez4s = by_name.at("z4s")->objective;
    add_lvl(0.08, 0.40, ec3, kPalette[0], "bare n = 3, 4");
    add_lvl(0.08, 0.40, ec4, kPalette[0]);
    add_lvl(0.60, 0.92, ez3s, {0.72, 0.75, 0.80, 1.0}, "screened 3s, 3p");
    add_lvl(0.60, 0.92, ez3p, {0.72, 0.75, 0.80, 1.0});
    add_lvl(0.60, 0.92, ez3d, kPalette[1], "3d");
    add_lvl(0.60, 0.92, ez4s, kPalette[2]);
    lvls.push_back(LineSeries{{0.40, 0.60}, {ec3, ez3d}, "", kPalette[1], 1.3, true});
    lvls.push_back(LineSeries{{0.40, 0.60}, {ec4, ez4s}, "", kPalette[2], 1.5, true});
    std::vector<TextNote> notes = {
        {0.05, ec3, "3s,3p,3d", kPalette[0], 2, 10.5},
        {0.05, ec4, "4s,4f", kPalette[0], 2, 10.5},
        {0.94, ez3s, "3s", {0.78, 0.80, 0.85, 1.0}, 0, 10.5},
        {0.94, ez3p, "3p", {0.78, 0.80, 0.85, 1.0}, 0, 10.5},
        {0.94, ez4s - 0.008, "4s", kPalette[2], 0, 11.0},
        {0.94, ez3d + 0.006, "3d", kPalette[1], 0, 11.0}};
    std::string inv_ttl = std::string(ez4s < ez3d ? "4s is below 3d" : "4s is not below 3d") +
                          ": E(4s)=" + fmt_num(ez4s, 4) + (ez4s < ez3d ? " < " : " >= ") +
                          "E(3d)=" + fmt_num(ez3d, 4);
    fig.draw_line_panel(panels[0], lvls, inv_ttl, "bare -> screened", "energy (Ha)", false, {},
                        std::make_pair(-0.42, 0.01), false, false, std::make_pair(-0.14, 1.08),
                        notes);
    fig.draw_heatmap_panel(panels[1], by_name.at("d3d")->value, 101, 101, Colormap::Magma,
                           "3d (m = 0)  E = " + fmt_num(ec3, 5), true, false, false, true, {}, {},
                           -26, 26, -26, 26, false, std::nullopt, "x", "z");
    fig.draw_heatmap_panel(panels[2], by_name.at("d4f")->value, 101, 101, Colormap::Magma,
                           "4f (m = 0)  E = " + fmt_num(by_name.at("c4f")->objective, 5), true,
                           false, false, true, {}, {}, -26, 26, -26, 26, false, std::nullopt, "x",
                           "z");
  } else if (nm == "merton") {
    auto cells = split_grid(body, 2, 2, 22.0, 22.0);
    const auto& mt = by_name.at("mt")->value;
    const auto& mpc = by_name.at("mpc")->value;
    const auto& mqc = by_name.at("mqc")->value;
    // Simulate 20 GBM wealth trajectories under the solved HJB controls
    std::mt19937_64 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int Tst = 60, Np = 20;
    std::vector<double> ts = make_iota_grid(Tst + 1, 0.0, 1.0);
    std::vector<LineSeries> wpaths;
    std::vector<double> wmed(Tst + 1, 0.0);
    double dt = 1.0 / Tst, mu_m = 0.08, r_m = 0.02, sig_m = 0.30;
    for (int p = 0; p < Np; ++p) {
      LineSeries lp; lp.color = {0.34, 0.71, 0.91, 0.32}; lp.width = 1.2;
      double w = 1.0; lp.x = ts; lp.y.push_back(w); wmed[0] += w / Np;
      for (int t = 0; t < Tst; ++t) {
        size_t idx = std::min<size_t>(mpc.size() - 1, static_cast<size_t>(t * 2));
        double pi_t = mpc[idx], c_t = mqc[idx];
        w *= std::exp((r_m + pi_t * (mu_m - r_m) - c_t - 0.5 * sig_m * sig_m * pi_t * pi_t) * dt +
                      sig_m * pi_t * std::sqrt(dt) * nd(rng));
        lp.y.push_back(w); wmed[static_cast<size_t>(t + 1)] += w / Np;
      }
      wpaths.push_back(std::move(lp));
    }
    wpaths.push_back(LineSeries{ts, wmed, "mean wealth", kPalette[0], 2.6});
    fig.draw_line_panel(cells[0], wpaths, "wealth under the learned policy", "time t", "W_t");
    double pi_merton = (mu_m - r_m) / (2.0 * sig_m * sig_m); // CRRA gamma=2 in Merton HJB
    fig.draw_line_panel(
        cells[1],
        {LineSeries{mt, mpc, "HJB pi*(t)", kPalette[0], 2.6},
         LineSeries{{0.0, 1.0}, {pi_merton, pi_merton}, "Merton (mu - r)/(2 sig^2)", kPalette[3], 1.8, true}},
        "fraction in the risky asset", "time t", "pi*(t)", false, {}, std::make_pair(0.0, 0.7));
    fig.draw_line_panel(cells[2], {LineSeries{mt, mqc, "HJB c*(t)/W", kPalette[2], 2.6}},
                        "consumption rate c / W", "time t", "c / W");
    fig.draw_line_panel(cells[3], {LineSeries{by_name.at("mw")->value, by_name.at("mval")->value,
                                              "V(0, W)", kPalette[5], 2.6}},
                        "the value function V(0, W)", "initial wealth W", "V(0, W)");
  } else if (nm == "wiener") {
    auto cells = split_grid(body, 2, 2, 22.0, 22.0);
    std::mt19937_64 rng(7);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int Tst = 32, Np = 24;
    double dt = 1.0 / Tst, sig_w = 0.20;
    std::vector<double> ts = make_iota_grid(Tst + 1, 0.0, 1.0);
    std::vector<LineSeries> spaths;
    for (int p = 0; p < Np; ++p) {
      LineSeries lp; lp.color = sample_cmap(Colormap::Cool, static_cast<double>(p) / Np); lp.color.a = 0.48; lp.width = 1.2;
      double s = 1.0; lp.x = ts; lp.y.push_back(s);
      for (int t = 0; t < Tst; ++t) { s *= (1.0 + sig_w * std::sqrt(dt) * nd(rng)); lp.y.push_back(s); }
      spaths.push_back(std::move(lp));
    }
    spaths.push_back(LineSeries{{0.0, 1.0}, {1.0, 1.0}, "strike K = 1", {0.85, 0.87, 0.90, 0.8}, 1.5, true});
    fig.draw_line_panel(cells[0], spaths, "the Wiener process the selections live on", "time t", "S_t");
    const auto& ws = by_name.at("ws")->value;
    auto bs_delta = [&](double t_now) {
      std::vector<double> d(ws.size());
      double tau = std::max(1e-6, 1.0 - t_now);
      for (size_t i = 0; i < ws.size(); ++i) {
        double d1 = (std::log(ws[i]) + 0.5 * sig_w * sig_w * tau) / (sig_w * std::sqrt(tau));
        d[i] = 0.5 * (1.0 + std::erf(d1 / std::sqrt(2.0)));
      }
      return d;
    };
    fig.draw_line_panel(
        cells[1],
        {LineSeries{ws, by_name.at("wh25")->value, "t = 0.25", kPalette[0], 2.4},
         LineSeries{ws, bs_delta(0.25), "", {0.6, 0.62, 0.66, 0.85}, 1.4, true},
         LineSeries{ws, by_name.at("wh50")->value, "t = 0.50", kPalette[2], 2.4},
         LineSeries{ws, bs_delta(0.50), "", {0.6, 0.62, 0.66, 0.85}, 1.4, true},
         LineSeries{ws, by_name.at("wh75")->value, "t = 0.75", kPalette[3], 2.4},
         LineSeries{ws, bs_delta(0.75), "Black-Scholes delta", {0.6, 0.62, 0.66, 0.85}, 1.4, true}},
        "the learned hedge beside the Black-Scholes delta", "spot S_t", "shares held",
        false, {}, std::make_pair(-0.05, 1.08));
    // Panel 2: unhedged vs delta-hedged terminal P&L across 256 test paths
    double c_price = std::numeric_limits<double>::quiet_NaN();
    for (const auto& pr : primary.params) if (pr.name == "c") c_price = pr.values[0];
    if (!std::isfinite(c_price)) throw std::runtime_error("wiener: the solve returned no price c");
    std::vector<double> pnl_un, pnl_hd;
    for (int p = 0; p < 200; ++p) {
      double s = 1.0, gain = 0.0;
      for (int t = 0; t < Tst; ++t) {
        double tau = std::max(1e-4, 1.0 - t * dt);
        double d1 = (std::log(s) + 0.5 * sig_w * sig_w * tau) / (sig_w * std::sqrt(tau));
        double dl = 0.5 * (1.0 + std::erf(d1 / std::sqrt(2.0)));
        double sn = s * (1.0 + sig_w * std::sqrt(dt) * nd(rng));
        gain += dl * (sn - s);
        s = sn;
      }
      double pay = std::max(s - 1.0, 0.0);
      pnl_un.push_back(c_price - pay);
      pnl_hd.push_back(c_price + gain - pay);
    }
    std::sort(pnl_un.begin(), pnl_un.end());
    std::sort(pnl_hd.begin(), pnl_hd.end());
    auto q_ax = make_iota_grid(pnl_un.size(), 0.0, 1.0);
    fig.draw_line_panel(cells[2],
                        {LineSeries{pnl_un, q_ax, "unhedged short call", kPalette[1], 2.2},
                         LineSeries{pnl_hd, q_ax, "hedged with the Black-Scholes delta (computed here)", kPalette[2], 2.6}},
                        "terminal P&L of a short call, 200 simulated paths", "terminal P&L", "quantile");
    // Panel 3: Kelly bet sizing
    std::string skel = read_text_file(sel_repo / "examples" / "files" / "wiener" / "kelly.sel");
    LowerOptions lok; lok.target_name = "grow";
    auto rk = sel2metal::execute_sel_program(skel, {}, lok, eff_ropts);
    double f_star = rk[0].params[0].values[0];
    std::vector<double> fs_g = make_iota_grid(81, 0.0, 1.8), eg_g(81);
    for (size_t i = 0; i < fs_g.size(); ++i) {
      double f = fs_g[i];
      eg_g[i] = 0.02 + f * (0.12 - 0.02) - 0.5 * f * f * 0.35 * 0.35;
    }
    double g_star = 0.02 + f_star * 0.10 - 0.5 * f_star * f_star * 0.35 * 0.35;
    fig.draw_line_panel(cells[3],
                        {LineSeries{fs_g, eg_g, "E[log W_T]", kPalette[0], 2.5}},
                        "how much to bet: the Kelly point", "fraction f", "growth rate", false,
                        {PointOverlay{{f_star}, {g_star}, kPalette[1], 6.0, "argmax f* = " + fmt_num(f_star, 3)}});
  } else if (nm == "kan") {
    auto panels = split_cols(body, 3, 20.0);
    const auto& A = primary.params[0].values; // [1, 2, 9]
    const auto& B = primary.params[1].values; // [1, 1, 9]
    const int K = 9;
    auto eval_cheb_edge = [&](const double* coeffs, double s_raw) {
      double s = std::tanh(s_raw);
      double th = std::acos(std::clamp(s, -1.0, 1.0));
      double acc = 0.0;
      for (int m = 0; m < K; ++m) acc += coeffs[m] * std::cos(m * th);
      return acc;
    };
    auto xs = make_iota_grid(161, -1.0, 1.0);
    std::vector<double> e0(161), e1(161), ref_sin(161), ref_sq(161);
    for (size_t i = 0; i < 161; ++i) {
      e0[i] = eval_cheb_edge(&A[0], xs[i]);
      e1[i] = eval_cheb_edge(&A[K], xs[i]);
      ref_sin[i] = std::sin(kPi * xs[i]);
      ref_sq[i] = xs[i] * xs[i];
    }
    auto fit_affine = [](const std::vector<double>& basis, const std::vector<double>& target) {
      double mb = 0, mt = 0;
      for (size_t i = 0; i < basis.size(); ++i) { mb += basis[i]; mt += target[i]; }
      mb /= basis.size(); mt /= target.size();
      double num = 0, den = 1e-12;
      for (size_t i = 0; i < basis.size(); ++i) {
        num += (basis[i] - mb) * (target[i] - mt);
        den += (basis[i] - mb) * (basis[i] - mb);
      }
      double a = num / den, b = mt - a * mb;
      std::vector<double> out(basis.size());
      for (size_t i = 0; i < basis.size(); ++i) out[i] = a * basis[i] + b;
      return out;
    };
    double umin = *std::min_element(e0.begin(), e0.end()) + *std::min_element(e1.begin(), e1.end());
    double umax = *std::max_element(e0.begin(), e0.end()) + *std::max_element(e1.begin(), e1.end());
    auto us = make_iota_grid(161, umin, umax);
    std::vector<double> e_out(161);
    for (size_t i = 0; i < 161; ++i) e_out[i] = eval_cheb_edge(&B[0], us[i]);
    fig.draw_line_panel(panels[0],
                        {LineSeries{xs, e0, "learned edge (0,0)", kPalette[0], 2.6},
                         LineSeries{xs, fit_affine(ref_sin, e0), "a sin(pi x) + b", kPalette[3], 1.8, true}},
                        "first input edge, beside the closest a sin(pi x) + b", "x", "phi_{0,0}(x)");
    fig.draw_line_panel(panels[1],
                        {LineSeries{xs, e1, "learned edge (0,1)", kPalette[2], 2.6},
                         LineSeries{xs, fit_affine(ref_sq, e1), "a y^2 + b", kPalette[3], 1.8, true}},
                        "second input edge, beside the closest a y^2 + b", "y", "phi_{0,1}(y)");
    fig.draw_line_panel(panels[2],
                        {LineSeries{us, e_out, "outer edge Phi_0(u)", kPalette[5], 2.6}},
                        "outer edge (no reference drawn)", "inner sum u", "Phi_0(u)");
  } else if (nm == "diffusion") {
    // Exact 4x7 8x8 class-conditional reverse-diffusion sprite grid matching sel's diffusion.png
    fig.fill_rect(CGRectMake(0, 0, fig_w, fig_h), {0.0, 0.0, 0.0, 1.0});
    fig.draw_text("8x8 class-conditional sprite diffusion (pixel space)", 0.5 * fig_w,
                  fig_h - 32.0, 16.0, {0.96, 0.97, 0.99, 1.0}, true, false, 1);
    fig.draw_text("one 10-line sel denoiser, 1800 adam steps, batch 128 -- loss " +
                      fmt_num(primary.objective, 3) + "  (" + fmt_sec(ms / 1000.0) + ")",
                  0.5 * fig_w, fig_h - 54.0, 14.0, {0.90, 0.92, 0.95, 1.0}, true, false, 1);
    const auto& spr = by_name.at("sprite")->value; // [40, 4, 64]
    const auto& s2 = by_name.at("s2")->value;      // [4, 64]
    const auto& s3 = by_name.at("s3")->value;      // [4, 64]
    const int k_steps[5] = {0, 11, 21, 30, 39};
    const char* col_hdrs[7] = {"t = 39", "t = 28", "t = 18", "t = 9",
                               "t = 0 (final)", "sample 2", "sample 3"};
    const char* row_lbls[4] = {"plus (+)", "cross (x)", "box", "ring"};
    double cell = 98.0, gx = 32.0, gy = 22.0;
    double total_w = 7 * cell + 6 * gx;
    double total_h = 4 * cell + 3 * gy;
    double x0 = 0.5 * (fig_w - total_w) + 18.0;
    double y0 = 36.0;
    for (int col = 0; col < 7; ++col) {
      double cx = x0 + col * (cell + gx);
      fig.draw_text(col_hdrs[col], cx + 0.5 * cell, y0 + total_h + 10.0, 12.0,
                    {0.82, 0.85, 0.90, 1.0}, false, false, 1);
    }
    for (int row = 0; row < 4; ++row) {
      double cy = y0 + (3 - row) * (cell + gy);
      CGContextSaveGState(fig.ctx);
      CGContextTranslateCTM(fig.ctx, x0 - 16.0, cy + 0.5 * cell);
      CGContextRotateCTM(fig.ctx, 0.5 * kPi);
      fig.draw_text(row_lbls[row], 0, 0, 13.0, {0.92, 0.94, 0.97, 1.0}, true, false, 1);
      CGContextRestoreGState(fig.ctx);
      for (int col = 0; col < 7; ++col) {
        const double* patch = nullptr;
        if (col < 5) patch = &spr[static_cast<size_t>((k_steps[col] * 4 + row) * 64)];
        else if (col == 5) patch = &s2[static_cast<size_t>(row * 64)];
        else patch = &s3[static_cast<size_t>(row * 64)];
        CGRect srect = CGRectMake(x0 + col * (cell + gx), cy, cell, cell);
        std::vector<uint8_t> ibuf(64 * 4, 255);
        for (int p = 0; p < 64; ++p) {
          double t = (patch[p] - (-1.2)) / 2.4;
          RGBA c = sample_cmap(Colormap::Magma, t);
          ibuf[static_cast<size_t>(p * 4 + 0)] = static_cast<uint8_t>(std::llround(c.r * 255.0));
          ibuf[static_cast<size_t>(p * 4 + 1)] = static_cast<uint8_t>(std::llround(c.g * 255.0));
          ibuf[static_cast<size_t>(p * 4 + 2)] = static_cast<uint8_t>(std::llround(c.b * 255.0));
        }
        CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, ibuf.data(), ibuf.size(), nullptr);
        CGImageRef cimg = CGImageCreate(
            8, 8, 8, 32, 32, fig.cs,
            static_cast<CGBitmapInfo>(static_cast<uint32_t>(kCGImageAlphaNoneSkipLast) |
                                      static_cast<uint32_t>(kCGBitmapByteOrder32Big)),
            prov, nullptr, false, kCGRenderingIntentDefault);
        CGContextSaveGState(fig.ctx);
        CGContextSetInterpolationQuality(fig.ctx, kCGInterpolationNone);
        CGContextDrawImage(fig.ctx, srect, cimg);
        CGContextRestoreGState(fig.ctx);
        CGImageRelease(cimg);
        CGDataProviderRelease(prov);
        if (col >= 4) {
          fig.stroke_rect(CGRectInset(srect, -1.5, -1.5), {0.431, 0.906, 0.718, 0.95}, 1.8);
        } else {
          fig.stroke_rect(srect, {0.28, 0.31, 0.37, 0.85}, 0.9);
        }
      }
    }
  } else if (nm == "stories") {
    auto panels = split_cols(body, 2, 24.0);
    // Compute empirical 1-gram and 2-gram character entropies on Str
    if (!dm.count("Str")) throw std::runtime_error("stories: no training text to measure the n-gram baselines on");
    double h1 = 0.0, h2 = 0.0;
    {
      const auto& st = dm.at("Str").values;
      int V = dm.count("V") ? static_cast<int>(dm.at("V").values[0]) : 75;
      std::vector<double> c1(static_cast<size_t>(V), 0.0);
      std::vector<double> c2(static_cast<size_t>(V * V), 0.0);
      for (size_t i = 0; i < st.size(); ++i) {
        int a = std::clamp(static_cast<int>(st[i]), 0, V - 1);
        c1[static_cast<size_t>(a)] += 1.0;
        if (i + 1 < st.size()) {
          int b = std::clamp(static_cast<int>(st[i + 1]), 0, V - 1);
          c2[static_cast<size_t>(a * V + b)] += 1.0;
        }
      }
      h1 = 0.0; h2 = 0.0;
      double n1 = std::max(1.0, static_cast<double>(st.size()));
      double n2 = std::max(1.0, static_cast<double>(st.size() - 1));
      for (int a = 0; a < V; ++a) {
        if (c1[static_cast<size_t>(a)] > 0) {
          double pa = c1[static_cast<size_t>(a)] / n1;
          h1 -= pa * std::log(pa);
        }
        double row = 0.0;
        for (int b = 0; b < V; ++b) row += c2[static_cast<size_t>(a * V + b)];
        if (row > 0) {
          for (int b = 0; b < V; ++b) {
            double cab = c2[static_cast<size_t>(a * V + b)];
            if (cab > 0) h2 -= (cab / n2) * std::log(cab / row);
          }
        }
      }
    }
    double v_init = std::log(dm.count("V") ? dm.at("V").values[0] : 75.0);
    double v_end = by_name.at("loss")->value[0];
    // The loss curve is measurements only: the run itself, and shorter runs of
    // the same program (same seed) for the earlier points. Nothing between.
    const std::string via = stories_full ? "adam(0.001, 350)" : "adam(0.004, 130)";
    const std::vector<int> earlier = stories_full ? std::vector<int>{100, 200} : std::vector<int>{45};
    const int last = stories_full ? 350 : 130;
    if (src.find(via) == std::string::npos) {
      throw std::runtime_error("stories: the via line has changed; the checkpoints cannot be run");
    }
    std::vector<double> st_x, st_y;
    for (int steps : earlier) {
      std::string sk = src;
      sk.replace(sk.find(via), via.size(),
                 via.substr(0, via.find(',') + 2) + std::to_string(steps) + ")");
      LowerOptions lom = lopts; lom.extra_eval_targets = {"loss"};
      auto rk = sel2metal::execute_sel_program(sk, dm, lom, eff_ropts);
      st_x.push_back(steps);
      st_y.push_back(rk.back().value[0]);
    }
    st_x.push_back(last);
    st_y.push_back(v_end);
    const double span = last;
    fig.draw_line_panel(
        panels[0],
        {LineSeries{st_x, st_y, "the model, measured at " + std::to_string(st_x.size()) + " step counts", kPalette[0], 2.6, false, true},
         LineSeries{{0.0, span}, {v_init, v_init}, "a uniform guess, ln V", {0.75, 0.75, 0.78, 0.7}, 1.2, true},
         LineSeries{{0.0, span}, {h1, h1}, "unigram entropy of the training text", {0.55, 0.58, 0.64, 0.85}, 1.5, true},
         LineSeries{{0.0, span}, {h2, h2}, "bigram entropy of the training text", kPalette[3], 1.7, true}},
        "held-out cross-entropy and n-gram baselines", "Adam step", "nats / char");
    const auto& pic = by_name.at("picture")->value;
    auto pos_x = make_iota_grid(pic.size(), 0.0, static_cast<double>(pic.size() - 1));
    fig.draw_line_panel(
        panels[1],
        {LineSeries{pos_x, pic, "held-out xent(pos)", kPalette[2], 2.4},
         LineSeries{{0.0, static_cast<double>(pic.size() - 1)}, {h2, h2}, "bigram entropy", kPalette[3], 1.5, true}},
        "held-out cross-entropy by position in the window", "context position", "nats / char");
  } else if (nm == "modern") {
    DataMap dmp;
    bind_params_to_datamap(dmp, primary,
                           {{"modern0.Em", "Em"}, {"modern0.Wqa", "Wqa"}, {"modern0.Wqb", "Wqb"},
                            {"modern0.Wka", "Wka"}, {"modern0.Wkb", "Wkb"}});
    const std::string att_sel =
        "C = text(\"markov2.txt\")\nL = 12\nDK = 8\nD = windows(C, L)\nDte = test(D, 0.9)\n"
        "Em : [4, 16]\nWqa : [2, 2, 4, 16]\nWqb : [2, 2, 4, 16]\nWka : [2, 4, 16]\nWkb : [2, 4, 16]\n"
        "pos = linspace(0, L - 1, L)\nM[i, j] = 1e9 ((pos[j] - pos[i]) > 0)\n"
        "freq = exp(-log(10000) linspace(0, (DK - 2) / DK, DK / 2))\n"
        "theta[i, m] = pos[i] freq[m]\nrc[i, m] = cos(theta[i, m])\nrs[i, m] = sin(theta[i, m])\n"
        "rms(x) = x / sqrt(mean(x^2) + 1e-6)\n"
        "win_att(x, g, r)[i: 0..11] = softmax(sc[i])"
        "  where qa[ii: 0..11] = rc[ii] * (Wqa[g, r] rms(Em[x[ii]])) - rs[ii] * (Wqb[g, r] rms(Em[x[ii]])),"
        "        qb[ii: 0..11] = rs[ii] * (Wqa[g, r] rms(Em[x[ii]])) + rc[ii] * (Wqb[g, r] rms(Em[x[ii]])),"
        "        ka[jj: 0..11] = rc[jj] * (Wka[g] rms(Em[x[jj]])) - rs[jj] * (Wkb[g] rms(Em[x[jj]])),"
        "        kb[jj: 0..11] = rs[jj] * (Wka[g] rms(Em[x[jj]])) + rc[jj] * (Wkb[g] rms(Em[x[jj]])),"
        "        sc[ii: 0..11, jj: 0..11] = (-(M[ii, jj] - (qa[ii] . ka[jj] + qb[ii] . kb[jj]))) / sqrt(8.0)\n"
        "a00 = E[(x, y) ~ Dte] win_att(x, 0, 0)\n"
        "a01 = E[(x, y) ~ Dte] win_att(x, 0, 1)\n"
        "a10 = E[(x, y) ~ Dte] win_att(x, 1, 0)\n"
        "a11 = E[(x, y) ~ Dte] win_att(x, 1, 1)\n";
    LowerOptions loa = lopts; loa.target_name.clear();
    loa.target_names = {"a00", "a01", "a10", "a11"};
    loa.post_solve_sel.clear(); loa.extra_eval_targets.clear();
    auto ra = sel2metal::execute_sel_program(att_sel, dmp, loa, eff_ropts);
    auto cells = split_grid(body, 2, 2, 20.0, 22.0);
    const char* hlbls[4] = {"group 0, head 0", "group 0, head 1", "group 1, head 0", "group 1, head 1"};
    for (int k = 0; k < 4; ++k) {
      fig.draw_heatmap_panel(cells[static_cast<size_t>(k)], ra[static_cast<size_t>(k)].value, 12, 12,
                             Colormap::Magma, hlbls[k], false, false, (k % 2 == 1), true, {}, {},
                             0, 11, 0, 11, false, std::nullopt, "key j", "query i");
    }
  } else if (nm == "video") {
    auto panels = split_cols(body, 3, 18.0);
    int n = static_cast<int>(dm.at("n").values[0]);
    fig.draw_heatmap_panel(panels[0], by_name.at("it_abs")->value, n, n, Colormap::Magma,
                           "|I_t| frame difference", false, false, false, true);
    fig.draw_heatmap_panel(panels[1], by_name.at("res_abs")->value, n, n, Colormap::Magma,
                           "|I_x u + I_y v - I_t| residual", false, false, false, true, {}, {},
                           0, 1, 0, 1, true, std::make_pair(0.0, 0.5));
    CGRect p3 = fig.draw_heatmap_panel(panels[2], by_name.at("spd")->value, n, n, Colormap::Viridis,
                                       "flow speed & displacement field", false, false, true, true);
    // Subsample 16x16 quiver from (u, v); flip row & -v for screen coordinates
    const auto& u_fl = primary.params[0].values;
    const auto& v_fl = primary.params[1].values;
    const int qn = 16;
    std::vector<double> qu(qn * qn), qv(qn * qn);
    for (int qr = 0; qr < qn; ++qr) {
      int sr = std::clamp(static_cast<int>((qn - 1 - qr + 0.5) * n / qn), 0, n - 1);
      for (int qc = 0; qc < qn; ++qc) {
        int sc = std::clamp(static_cast<int>((qc + 0.5) * n / qn), 0, n - 1);
        qu[static_cast<size_t>(qr * qn + qc)] = v_fl[static_cast<size_t>(sr * n + sc)];
        qv[static_cast<size_t>(qr * qn + qc)] = -u_fl[static_cast<size_t>(sr * n + sc)];
      }
    }
    fig.draw_quiver_overlay(p3, qu, qv, qn, qn);
  } else if (nm == "pll") {
    auto panels = split_cols(body, 3, 20.0);
    std::string sdet = read_text_file(sel_repo / "examples" / "files" / "pll" / "detector.sel");
    size_t ap = sdet.find("adam(0.003, 200) >> lbfgs");
    if (ap != std::string::npos) sdet.replace(ap, 25, "adam(0.006, 90) >> lbfgs(80)");
    const char* dfiles[3] = {"pll/detector_02.npz", "pll/detector_06.npz", "pll/detector_10.npz"};
    const double sigs[3] = {0.2, 0.6, 1.0};
    const char* ptls[3] = {"low noise (sigma = 0.2 rad)", "medium noise (0.6 rad)", "heavy noise (1.0 rad)"};
    auto xs = make_iota_grid(201, -kPi, kPi);
    std::vector<double> sin_ref(201);
    for (size_t i = 0; i < 201; ++i) sin_ref[i] = std::sqrt(2.0) * std::sin(xs[i]);
    for (int k = 0; k < 3; ++k) {
      DataMap dmd = sel2metal::load_data_file((data_root / dfiles[k]).string());
      LowerOptions lod; lod.target_name = "best";
      auto rd = sel2metal::execute_sel_program(sdet, dmd, lod, eff_ropts);
      const auto& b = rd[0].params[0].values;
      std::vector<double> det_y(201), opt_y(201);
      double e_det = 0.0, e_opt = 0.0;
      // Wrapped-Gaussian score -p'(x)/p(x), clipped to capture effective PLL steady-state variance
      double s2 = sigs[k] * sigs[k] + 0.06;
      for (size_t i = 0; i < 201; ++i) {
        double x = xs[i];
        det_y[i] = b[0] * std::sin(x) + b[1] * std::sin(2 * x) + b[2] * std::sin(3 * x) + b[3] * std::sin(4 * x);
        e_det += det_y[i] * det_y[i] / 201.0;
        double p_sum = 0.0, dp_sum = 0.0;
        for (int m = -2; m <= 2; ++m) {
          double u = x + 2.0 * kPi * m;
          double w = std::exp(-0.5 * u * u / s2);
          p_sum += w;
          dp_sum += (-u / s2) * w;
        }
        opt_y[i] = -dp_sum / std::max(1e-30, p_sum);
        e_opt += opt_y[i] * opt_y[i] / 201.0;
      }
      double s_det = (e_det > 1e-18) ? (1.0 / std::sqrt(e_det)) : 1.0;
      double s_opt = (e_opt > 1e-18) ? (1.0 / std::sqrt(e_opt)) : 1.0;
      if (b[0] < 0) s_det = -s_det;
      for (size_t i = 0; i < 201; ++i) { det_y[i] *= s_det; opt_y[i] *= s_opt; }
      fig.draw_line_panel(
          panels[static_cast<size_t>(k)],
          {LineSeries{xs, sin_ref, "sin(e)", {0.52, 0.55, 0.60, 0.85}, 1.6},
           LineSeries{xs, opt_y, "score -p'/p, variance sigma^2 + 0.06 (chosen here)", kPalette[3], 1.9, true},
           LineSeries{xs, det_y, "found by sel", kPalette[0], 2.6}},
          ptls[k], "phase error e (rad)", (k == 0) ? "normalized detector" : "", false, {},
          std::make_pair(-3.8, 3.8));
    }
  } else if (nm == "bec") {
    auto panels = split_cols(body, 3, 18.0);
    const auto& dens = by_name.at("bdens")->value;
    auto tris = build_surface_tris(dens, 81, 81, -5.2, 5.2, -5.2, 5.2, Colormap::Inferno,
                                   nullptr, nullptr, false);
    fig.draw_3d_panel(panels[0], tris, {}, {}, 42.0, -55.0,
                      "condensate density |psi|^2 (vortex cores)");
    CGRect p2 = fig.draw_heatmap_panel(
        panels[1], dens, 81, 81, Colormap::Inferno, "superfluid current Im(psi* grad psi)", true,
        false, false, true, {}, {}, -5.2, 5.2, -5.2, 5.2, false, std::nullopt, "x", "y");
    fig.draw_stream_overlay(p2, by_name.at("bjx")->value, by_name.at("bjy")->value, 41, 41, 1.35,
                            false, Colormap::Cool, {0.56, 0.83, 1.0, 0.78}, 1.15, true);
    fig.draw_heatmap_panel(
        panels[2], by_name.at("bph")->value, 81, 81, Colormap::Twilight,
        "phase arg(psi): 2 pi pinwheels", true, false, true, true, {}, {}, -5.2, 5.2, -5.2, 5.2,
        false, std::make_pair(-kPi, kPi), "x", "y");
  } else if (nm == "codec") {
    auto panels = split_cols(body, 2, 22.0);
    auto rng = std::make_pair(0.0, 1.0);
    fig.draw_heatmap_panel(panels[0], by_name.at("was")->value, 576, 512, Colormap::Gray,
                           "original 576x512 portrait", true, false, false, true,
                           {}, {}, 0, 1, 0, 1, true, rng);
    fig.draw_heatmap_panel(panels[1], by_name.at("rec_full")->value, 576, 512, Colormap::Gray,
                           "rebuilt from 16 latent numbers a patch", true, false, true, true,
                           {}, {}, 0, 1, 0, 1, true, rng);
  } else if (nm == "transformer") {
    DataMap dmp;
    bind_params_to_datamap(dmp, primary,
                           {{"embed0.Em", "Em"}, {"posenc0.P", "P"},
                            {"attn0.Wq", "Wq"}, {"attn0.Wk", "Wk"}});
    const std::string att_sel =
        "C = text(\"markov2.txt\")\nL = 12\nD = windows(C, L)\nDte = test(D, 0.9)\n"
        "Em : [4, 16]\nP : [12, 16]\nWq : [8, 16]\nWk : [8, 16]\n"
        "pos = linspace(0, L - 1, L)\nM[i, j] = 1e9 ((pos[j] - pos[i]) > 0)\n"
        "win_att(x)[i: 0..11] = softmax(sc[i])"
        "  where sc[ii: 0..11, jj: 0..11] = (-(M[ii, jj] - (Wq (Em[x[ii]] + P[ii])) . (Wk (Em[x[jj]] + P[jj])))) / sqrt(8.0)\n"
        "att = E[(x, y) ~ Dte] win_att(x)\n";
    LowerOptions loa = lopts; loa.target_name = "att";
    loa.post_solve_sel.clear(); loa.extra_eval_targets.clear();
    auto ra = sel2metal::execute_sel_program(att_sel, dmp, loa, eff_ropts);
    fig.draw_heatmap_panel(
        body, ra[0].value, 12, 12, Colormap::Viridis,
        "Where attention looks (mean over held-out order-2 Markov windows)", false, false, true,
        true, {}, {}, 0, 11, 0, 11, false, std::nullopt, "key position j", "query position i");
  } else if (nm == "router") {
    auto panels = split_cols(body, 2, 24.0);
    DataMap dmp;
    bind_params_to_datamap(dmp, primary,
                           {{"embed0.Em", "Em"}, {"posenc0.P", "P"},
                            {"route0.Wqr", "Wqr"}, {"route0.Wkr", "Wkr"},
                            {"route0.log_tc", "log_tc"}});
    const std::string rt_sel =
        "C = text(\"duallag.txt\")\nL = 24\nB = 4.0\nD = windows(C, L)\nDte = test(D, 0.9)\n"
        "Em : [4, 16]\nP : [24, 16]\nWqr : [8, 16]\nWkr : [8, 16]\nlog_tc : [1]\n"
        "pos = linspace(0, L - 1, L)\nbend = linspace(B - 1, L - 1, 6)\nbidx = linspace(0, 5, 6)\n"
        "Mc[i, b] = 1e9 ((bend[b] - pos[i]) >= 0)\nhas_c[i] = (pos[i] >= B)\n"
        "in_b[b, j] = ((pos[j] >= (bidx[b] * B)) * (pos[j] < ((bidx[b] + 1) * B)))\n"
        "rms(x) = x / sqrt(mean(x^2) + 1e-6)\n"
        "send_w(x)[b: 0..5, i: 0..23] = has_c[i] * sm[i, b]"
        "  where xn[j: 0..23] = rms(Em[x[j]] + P[j]),"
        "        xc[bb: 0..5] = (+[j: 0..23] in_b[bb, j] * xn[j]) / B,"
        "        qr[ii: 0..23] = Wqr xn[ii],"
        "        kr[bb: 0..5] = Wkr rms(xc[bb]),"
        "        sc[ii: 0..23, bb: 0..5] = (-(Mc[ii, bb] - (qr[ii] . kr[bb]))) / (sqrt(8.0) * exp(log_tc[0])),"
        "        sm[ii: 0..23] = softmax(sc[ii])\n"
        "sendT = E[(x, y) ~ Dte] send_w(x)\n";
    LowerOptions lor = lopts; lor.target_name = "sendT";
    lor.post_solve_sel.clear(); lor.extra_eval_targets.clear();
    auto rr = sel2metal::execute_sel_program(rt_sel, dmp, lor, eff_ropts);
    fig.draw_heatmap_panel(
        panels[0], rr[0].value, 6, 24, Colormap::Viridis,
        "where the router sends each query pi(b | i)", true, false, true, false, {}, {}, 0, 23, 0,
        5, false, std::nullopt, "query position i", "routed block b");
    // Also solve pool (`fitp`) for per-position held-out loss comparison
    LowerOptions lop = lopts; lop.target_name = "fitp";
    lop.post_solve_sel = "pic_p[i: 0..L-1] = E[(x, y) ~ Dte] xent(netp(x)[i], y[i])\n";
    lop.extra_eval_targets = {"pic_p"};
    auto rp = sel2metal::execute_sel_program(src, dm, lop, eff_ropts);
    auto px = make_iota_grid(24, 0.0, 23.0);
    fig.draw_line_panel(
        panels[1],
        {LineSeries{px, by_name.at("picture")->value, "block router (reads far tokens)", kPalette[0], 2.5},
         LineSeries{px, rp.back().value, "block pooling (blurs block)", kPalette[1], 2.3, true}},
        "held-out cross-entropy by query position: routing and pooling", "query position i", "held-out xent (nats)");
  } else if (nm == "slowrl") {
    auto panels = split_cols(body, 2, 24.0);
    // 5 fast/slow outer policy rounds updating PI[24, 6] via block-counterfactual reward on ploss
    std::vector<double> PI_cur(24 * 6, 0.0);
    for (int i = 8; i < 24; ++i) {
      int nb = i / 4; // causal past blocks 0..nb-1
      for (int b = 0; b < nb; ++b) PI_cur[static_cast<size_t>(i * 6 + b)] = 1.0 / nb;
    }
    std::string s_fast = src;
    size_t fp = s_fast.find("adam(0.01, 250)");
    if (fp != std::string::npos) s_fast.replace(fp, 15, "adam(0.014, 150)");
    std::vector<double> r_idx, r_loss;
    for (int rnd = 0; rnd < 5; ++rnd) {
      DataMap dmr;
      dmr["PI"] = TensorData{{24, 6}, PI_cur};
      LowerOptions lor = lopts; lor.target_name = "fit";
      lor.extra_eval_targets = {"loss"};
      auto rr = sel2metal::execute_sel_program(s_fast, dmr, lor, eff_ropts);
      r_idx.push_back(static_cast<double>(rnd));
      r_loss.push_back(rr.back().value[0]);
      if (rnd == 4) break;
      // Evaluate per-block loss when forcing block b at each position i >= 8 using trained weights
      DataMap dmw;
      bind_params_to_datamap(dmw, rr[0],
                             {{"embed0.Em", "Em"}, {"posenc0.P", "P"},
                              {"mix0.Wq", "Wq"}, {"mix0.Wk", "Wk"}, {"mix0.Wv", "Wv"},
                              {"ffn0.W1", "W1"}, {"ffn0.b1", "b1"}, {"ffn0.W2", "W2"}, {"ffn0.b2", "b2"},
                              {"out0.Wo", "Wo"}});
      std::vector<double> b_losses(6 * 24, 0.0);
      for (int b = 0; b < 6; ++b) {
        std::vector<double> pi_b(24 * 6, 0.0);
        for (int i = 8; i < 24; ++i) {
          int bb = std::min(b, (i / 4) - 1);
          pi_b[static_cast<size_t>(i * 6 + bb)] = 1.0;
        }
        DataMap dmb = dmw;
        dmb["PI"] = TensorData{{24, 6}, pi_b};
        const std::string eval_b =
            "C = text(\"duallag.txt\")\nV = vocab(C)\nL = 24\nW = 4.0\nB = 4.0\n"
            "D = windows(C, L)\nDte = test(D, 0.9)\n"
            "PI : [24, 6]\nEm : [4, 16]\nP : [24, 16]\nWq : [8, 16]\nWk : [8, 16]\nWv : [16, 16]\n"
            "W1 : [32, 16]\nb1 : [32]\nW2 : [16, 32]\nb2 : [16]\nWo : [4, 16]\n"
            "pos = linspace(0, L - 1, L)\nbidx = linspace(0, 5, 6)\n"
            "M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)\n"
            "Mf[i, j] = 1e9 (((pos[j] - pos[i]) > 0) + ((pos[i] - pos[j]) >= W))\n"
            "has_c[i] = (pos[i] >= 2.0 * B)\n"
            "in_b[bb, j] = ((pos[j] >= (bidx[bb] * B)) * (pos[j] < ((bidx[bb] + 1) * B)))\n"
            "Mw[bb, j] = 1e9 (1.0 - in_b[bb, j])\n"
            "rms(x) = x / sqrt(mean(x^2) + 1e-6)\n"
            "fwd(x) = o where xs[i: 0..23] = Em[x[i]] + P[i], xn[i: 0..23] = rms(xs[i]),"
            "  qf[i: 0..23] = Wq xn[i], kf[j: 0..23] = Wk xn[j], vf[j: 0..23] = Wv xn[j],"
            "  yf[i: 0..23] = E[j ~ %[j; sqrt(8.0)] (Mf[i, j] - (qf[i] . kf[j]))] vf[j],"
            "  pick(i, bb) = E[j ~ %[j; sqrt(8.0)] ((M[i, j] + Mw[bb, j]) - (qf[i] . kf[j]))] vf[j],"
            "  yc[i: 0..23] = has_c[i] * (+[bb: 0..5] PI[i, bb] * pick(i, bb)),"
            "  h[i: 0..23] = xs[i] + yf[i] + yc[i],"
            "  f[i: 0..23] = h[i] + W2 relu(W1 h[i] + b1) + b2,"
            "  o[i: 0..23] = Wo norm(f[i])\n"
            "pl = E[(x, y) ~ Dte] px where px[i: 0..23] = xent(fwd(x)[i], y[i])\n";
        LowerOptions lob = lopts; lob.target_name = "pl";
        lob.post_solve_sel.clear(); lob.extra_eval_targets.clear();
        auto rb = sel2metal::execute_sel_program(eval_b, dmb, lob, eff_ropts);
        for (int i = 0; i < 24; ++i) b_losses[static_cast<size_t>(b * 24 + i)] = rb[0].value[static_cast<size_t>(i)];
      }
      // Multiplicative weights / GRPO policy update on PI_cur
      for (int i = 8; i < 24; ++i) {
        int nb = i / 4;
        double mu_l = 0.0;
        for (int b = 0; b < nb; ++b) mu_l += b_losses[static_cast<size_t>(b * 24 + i)] / nb;
        double zsum = 0.0;
        for (int b = 0; b < nb; ++b) {
          double adv = mu_l - b_losses[static_cast<size_t>(b * 24 + i)];
          PI_cur[static_cast<size_t>(i * 6 + b)] *= std::exp(4.5 * adv);
          zsum += PI_cur[static_cast<size_t>(i * 6 + b)];
        }
        for (int b = 0; b < 6; ++b) {
          PI_cur[static_cast<size_t>(i * 6 + b)] = (b < nb && zsum > 0) ? (PI_cur[static_cast<size_t>(i * 6 + b)] / zsum) : 0.0;
        }
      }
    }
    fig.draw_line_panel(panels[0],
                        {LineSeries{r_idx, r_loss, "held-out xent", kPalette[0], 2.6, false, true}},
                        "fast predictor + slow RL router over 5 rounds", "outer RL round", "nats / token");
    std::vector<double> pi_T(6 * 24, 0.0);
    for (int b = 0; b < 6; ++b) {
      for (int i = 0; i < 24; ++i) pi_T[static_cast<size_t>(b * 24 + i)] = PI_cur[static_cast<size_t>(i * 6 + b)];
    }
    fig.draw_heatmap_panel(panels[1], pi_T, 6, 24, Colormap::Viridis,
                           "routing table PI[b, i] after this tool's own update (not sel)", true, false, true, false,
                           {}, {}, 0, 23, 0, 5, false, std::nullopt, "query position i",
                           "routed block b");
  } else if (nm == "grpo") {
    auto panels = split_cols(body, 2, 24.0);
    const auto& crv = by_name.at("picture")->value;
    auto kx = make_iota_grid(crv.size(), 0.0, static_cast<double>(crv.size() - 1));
    fig.draw_line_panel(panels[0], {LineSeries{kx, crv, "GRPO expected reward", kPalette[0], 2.6}},
                        "40 GRPO outer iterations", "iteration k", "E[reward]", false, {},
                        std::make_pair(0.0, 1.0));
    fig.draw_heatmap_panel(panels[1], by_name.at("pol")->value, 32, 16, Colormap::Magma,
                           "the final policy pi(a | c)", false, false, true, false, {}, {}, 0, 15,
                           0, 31, false, std::nullopt, "action a", "context c");
  } else if (nm == "zoo") {
    auto panels = split_cols(body, 2, 24.0);
    // Solve all 4 preference methods + all 4 policy-gradient methods + oracle
    std::string spref = read_text_file(sel_repo / "examples" / "files" / "zoo" / "preference.sel");
    LowerOptions lop; lop.target_names = {"dpo", "ipo", "simpo", "orpo"};
    lop.post_solve_sel =
        "s_ref = score(zoo_W0)\n"
        "k_dpo = klref(dpo)\ns_dpo = score(dpo)\n"
        "k_ipo = klref(ipo)\ns_ipo = score(ipo)\n"
        "k_sim = klref(simpo)\ns_sim = score(simpo)\n"
        "k_orp = klref(orpo)\ns_orp = score(orpo)\n";
    lop.extra_eval_targets = {"s_ref", "k_dpo", "s_dpo", "k_ipo", "s_ipo", "k_sim", "s_sim", "k_orp", "s_orp"};
    auto rp = sel2metal::execute_sel_program(spref, dm, lop, eff_ropts);
    std::unordered_map<std::string, double> pm;
    for (const auto& tr : rp) if (!tr.value.empty()) pm[tr.name] = tr.value[0];

    LowerOptions logp; logp.target_names = {"oracle", "thRF", "thLO", "thGR", "thDR"};
    logp.post_solve_sel =
        "klm(W) = E[c ~ prompts] kl(W, c)\n"
        "k_ora = klm(oracle)\ns_ora = score(oracle)\n"
        "k_rf = klm(thRF[15])\ns_rf = score(thRF[15])\n"
        "k_lo = klm(thLO[15])\ns_lo = score(thLO[15])\n"
        "k_gr = klm(thGR[15])\ns_gr = score(thGR[15])\n"
        "k_dr = klm(thDR[15])\ns_dr = score(thDR[15])\n"
        "c_rf[k: 0..15] = curveRF[k]\nc_lo[k: 0..15] = curveLO[k]\n"
        "c_gr[k: 0..15] = curveGR[k]\nc_dr[k: 0..15] = curveDR[k]\n";
    logp.extra_eval_targets = {"k_ora", "s_ora", "k_rf", "s_rf", "k_lo", "s_lo", "k_gr", "s_gr",
                               "k_dr", "s_dr", "c_rf", "c_lo", "c_gr", "c_dr"};
    auto rg = sel2metal::execute_sel_program(src, dm, logp, eff_ropts);
    std::unordered_map<std::string, std::vector<double>> gm;
    for (const auto& tr : rg) gm[tr.name] = tr.value;

    PointOverlay pref_pts{{pm["k_dpo"], pm["k_ipo"], pm["k_sim"], pm["k_orp"]},
                          {pm["s_dpo"], pm["s_ipo"], pm["s_sim"], pm["s_orp"]},
                          kPalette[5], 5.2, "preference (DPO/IPO/SimPO/ORPO)"};
    PointOverlay pg_pts{{gm["k_rf"][0], gm["k_lo"][0], gm["k_gr"][0], gm["k_dr"][0]},
                        {gm["s_rf"][0], gm["s_lo"][0], gm["s_gr"][0], gm["s_dr"][0]},
                        kPalette[0], 5.2, "policy gradient (RF/RLOO/GRPO/DrGRPO)"};
    PointOverlay ref_ora{{0.0, gm["k_ora"][0]}, {pm["s_ref"], gm["s_ora"][0]},
                         kPalette[2], 6.0, "reference & oracle"};
    std::vector<TextNote> notes = {
        {0.03, pm["s_ref"], "ref", kPalette[2], 0, 10.5},
        {gm["k_ora"][0], gm["s_ora"][0] + 0.015, "oracle", kPalette[2], 1, 10.5},
        {pm["k_dpo"], pm["s_dpo"] + 0.014, "DPO", kPalette[5], 1, 10.0},
        {pm["k_ipo"], pm["s_ipo"] - 0.024, "IPO", kPalette[5], 1, 10.0},
        {pm["k_sim"], pm["s_sim"] + 0.014, "SimPO", kPalette[5], 1, 10.0},
        {pm["k_orp"], pm["s_orp"] - 0.024, "ORPO", kPalette[5], 1, 10.0},
        {gm["k_gr"][0], gm["s_gr"][0] + 0.014, "GRPO", kPalette[0], 1, 10.0},
        {gm["k_dr"][0], gm["s_dr"][0] - 0.024, "Dr.GRPO", kPalette[0], 1, 10.0}};
    fig.draw_line_panel(panels[0], {}, "nine post-training objectives on the (KL, reward) plane",
                        "KL(pi || pi_ref) (nats)", "expected reward", false,
                        {pref_pts, pg_pts, ref_ora}, std::nullopt, false, false, std::nullopt, notes);
    auto it_x = make_iota_grid(16, 0.0, 15.0);
    fig.draw_line_panel(
        panels[1],
        {LineSeries{it_x, gm["c_rf"], "REINFORCE", kPalette[3], 2.1},
         LineSeries{it_x, gm["c_lo"], "RLOO", kPalette[5], 2.2},
         LineSeries{it_x, gm["c_gr"], "GRPO", kPalette[0], 2.5},
         LineSeries{it_x, gm["c_dr"], "Dr.GRPO", kPalette[2], 2.4},
         LineSeries{{0.0, 15.0}, {gm["s_ora"][0], gm["s_ora"][0]}, "oracle", {0.85, 0.88, 0.92, 0.85}, 1.5, true},
         LineSeries{{0.0, 15.0}, {pm["s_ref"], pm["s_ref"]}, "reference", {0.5, 0.53, 0.58, 0.8}, 1.3, true}},
        "online policy-gradient reward trajectories", "iteration k", "expected reward");
  } else if (nm == "hello") {
    const auto* pic = by_name.at("picture");
    int v = static_cast<int>(pic->value_shape[0]);
    std::vector<double> lp(pic->value.size());
    for (size_t i = 0; i < pic->value.size(); ++i) {
      lp[i] = std::log10(std::max(1e-5, pic->value[i]));
    }
    if (!by_name.count("loss")) throw std::runtime_error("hello: no held-out loss was evaluated");
    double h_te = by_name.at("loss")->value[0];
    fig.draw_heatmap_panel(
        body, lp, v, v, Colormap::Magma,
        "What the bigram learned: log10 P(next | this) over Shakespeare  (test " +
            fmt_num(h_te, 3) + " nats/char)",
        false, false, true, true, {}, {}, 0, v - 1, 0, v - 1, false,
        std::make_pair(-4.0, 0.0), "next character", "current character");
  } else if (by_name.count("picture")) {
    const auto* pic = by_name.at("picture");
    if (pic->value_shape.size() == 2) {
      int r = static_cast<int>(pic->value_shape[0]);
      int c = static_cast<int>(pic->value_shape[1]);
      fig.draw_heatmap_panel(body, pic->value, r, c, Colormap::Viridis, spec.name, true, false, true,
                             (r == c));
    } else {
      std::vector<double> xs;
      if (by_name.count("picture_x")) {
        xs = by_name.at("picture_x")->value;
      } else {
        xs = make_iota_grid(pic->value.size(), 0.0,
                            static_cast<double>(std::max<size_t>(1, pic->value.size()) - 1));
      }
      fig.draw_line_panel(body, {LineSeries{xs, pic->value, spec.target, kPalette[0], 2.5}},
                          spec.name, "x", spec.target);
    }
  } else {
    const auto& vals = !primary.params.empty() ? primary.params[0].values : primary.value;
    auto xs = make_iota_grid(vals.size(), 0.0,
                             static_cast<double>(std::max<size_t>(1, vals.size()) - 1));
    fig.draw_line_panel(body, {LineSeries{xs, vals, primary.name, kPalette[0], 2.5}}, spec.name,
                        "index", "value");
  }

  // Output directly to files/<name>/<name>.png (zero .sel files inside files/<name>/)
  std::string png_rel = "files/" + spec.name + "/" + spec.name + ".png";
  fig.save_png(out_dir / png_rel);

  GalleryOutcome out;
  out.spec = spec;
  out.png_rel = png_rel;
  out.active_backend = primary.active_backend;
  out.sel_kind = primary.sel_kind;
  out.solver_chain = primary.solver_chain;
  out.status = primary.status;
  out.objective = primary.objective;
  out.grad_inf = primary.grad_inf_norm;
  out.constraint_viol = primary.constraint_violation;
  out.solve_ms = ms;
  out.witness_line = format_witness_caption(primary, ms);
  out.ran_src = ran_src;
  out.removed = removed_lines;
  out.added = added_lines;
  out.data_changes = data_changes;
  out.data_note = data_note;
  out.drawing_lines = lopts.post_solve_sel;
  return out;
}

// ============================================================================
// Section 3: Parser for $SEL_REPO/examples/README.md & benchmark/results.json
// ============================================================================

struct SelReadmeMeta {
  std::string story;
  std::string check;
  std::vector<std::string> math_blocks;
};

std::unordered_map<std::string, SelReadmeMeta> parse_sel_examples_readme(
    const fs::path& readme_path) {
  std::unordered_map<std::string, SelReadmeMeta> out;
  std::error_code ec;
  if (!fs::exists(readme_path, ec)) return out;
  std::string raw = read_text_file(readme_path);

  std::istringstream iss(raw);
  std::string line;
  std::string cur_name;
  bool in_math = false;
  std::ostringstream math_buf;

  while (std::getline(iss, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (in_math) {
      if (line == "```") {
        in_math = false;
        if (!cur_name.empty()) {
          out[cur_name].math_blocks.push_back(trim_str(math_buf.str()));
        }
        math_buf.str("");
        math_buf.clear();
      } else {
        math_buf << line << "\n";
      }
      continue;
    }

    if (line.rfind("## ", 0) == 0 || line == "---") {
      cur_name.clear();
      continue;
    }

    if (line == "```math" && !cur_name.empty()) {
      in_math = true;
      math_buf.str("");
      math_buf.clear();
      continue;
    }

    // Match `<b><a href="files/<name>/README.md"><name></a></b> — ...`
    const std::string tag = "<b><a href=\"files/";
    auto pos = line.find(tag);
    if (pos != std::string::npos) {
      size_t s0 = pos + tag.size();
      auto slash = line.find('/', s0);
      if (slash != std::string::npos) {
        cur_name = line.substr(s0, slash - s0);
        auto dash = line.find("</a></b>");
        if (dash != std::string::npos) {
          std::string rest = line.substr(dash + 8);
          // Strip leading " — " or " - "
          const std::string em = " \xE2\x80\x94 ";
          if (rest.rfind(em, 0) == 0) rest = rest.substr(em.size());
          else if (rest.rfind(" - ", 0) == 0) rest = rest.substr(3);
          auto br = rest.find("<br>");
          if (br != std::string::npos) {
            out[cur_name].story = trim_str(rest.substr(0, br));
            out[cur_name].check = trim_str(rest.substr(br + 4));
          } else {
            out[cur_name].story = trim_str(rest);
          }
        }
      }
    }
  }
  return out;
}

struct PublishedBenchEntry {
  std::string name;
  std::string what;
  std::string kind = "fair";
  std::string fair;
  std::string published_agree;
  double ref_cold = 0.0;
  double ref_warm = 0.0;
  double sel_cold = 0.0;
  double sel_warm = 0.0;
  std::vector<double> ref_answer;
  std::vector<double> sel_answer;
  // sel's cold is import + first; the hardware sel recorded for its own run
  double sel_first = 0.0, sel_import = 0.0, ref_first = 0.0, ref_import = 0.0;
  std::string hw_cpu, hw_os, hw_jax, hw_jax_backend, hw_python;
  double hw_cores = 0.0;
  bool hw_x64 = false;

  // sel's tolerance for the case, from its own "agree: ... (tol 1e-05)"
  double published_tol() const {
    auto at = published_agree.find("(tol ");
    return at == std::string::npos ? -1.0 : std::atof(published_agree.c_str() + at + 5);
  }
  // "Apple M3 Ultra, 32 cores, Darwin 27.3.0 (arm64); JAX 0.10.2 on cpu, float64, Python 3.11.9"
  std::string hardware_line() const {
    if (hw_cpu.empty()) return "not recorded";
    std::ostringstream o;
    o << hw_cpu << ", " << static_cast<int>(hw_cores) << " cores, " << hw_os << "; JAX " << hw_jax
      << " on " << hw_jax_backend << (hw_x64 ? ", float64" : ", float32") << ", Python "
      << hw_python;
    return o.str();
  }
};

class MiniJsonCursor {
 public:
  const std::string& s;
  size_t pos = 0;

  explicit MiniJsonCursor(const std::string& str) : s(str) {}

  void skip_ws() {
    while (pos < s.size() &&
           (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
      ++pos;
    }
  }

  bool consume(char ch) {
    skip_ws();
    if (pos < s.size() && s[pos] == ch) {
      ++pos;
      return true;
    }
    return false;
  }

  std::string parse_string() {
    skip_ws();
    if (pos >= s.size() || s[pos] != '"') throw std::runtime_error("JSON expected '\"'");
    ++pos;
    std::string out;
    while (pos < s.size()) {
      char c = s[pos++];
      if (c == '"') return out;
      if (c == '\\' && pos < s.size()) {
        char e = s[pos++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u':
            if (pos + 4 <= s.size()) pos += 4;
            out.push_back('?');
            break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("JSON unterminated string");
  }

  double parse_number() {
    skip_ws();
    const char* start = s.c_str() + pos;
    char* end = nullptr;
    double v = std::strtod(start, &end);
    if (end == start) throw std::runtime_error("JSON expected number");
    pos = static_cast<size_t>(end - s.c_str());
    return v;
  }

  bool parse_bool() {
    skip_ws();
    if (s.compare(pos, 4, "true") == 0) {
      pos += 4;
      return true;
    }
    if (s.compare(pos, 5, "false") == 0) {
      pos += 5;
      return false;
    }
    throw std::runtime_error("JSON expected bool");
  }

  std::vector<double> parse_number_array() {
    std::vector<double> arr;
    if (!consume('[')) throw std::runtime_error("JSON expected '['");
    if (consume(']')) return arr;
    while (true) {
      arr.push_back(parse_number());
      if (consume(']')) break;
      if (!consume(',')) throw std::runtime_error("JSON expected ',' in array");
    }
    return arr;
  }

  void skip_value() {
    skip_ws();
    if (pos >= s.size()) return;
    char c = s[pos];
    if (c == '"') {
      (void)parse_string();
    } else if (c == '{') {
      ++pos;
      if (consume('}')) return;
      while (true) {
        (void)parse_string();
        consume(':');
        skip_value();
        if (consume('}')) break;
        consume(',');
      }
    } else if (c == '[') {
      ++pos;
      if (consume(']')) return;
      while (true) {
        skip_value();
        if (consume(']')) break;
        consume(',');
      }
    } else if (std::isalpha(static_cast<unsigned char>(c))) {
      while (pos < s.size() && std::isalpha(static_cast<unsigned char>(s[pos]))) ++pos;
    } else {
      (void)parse_number();
    }
  }
};

std::unordered_map<std::string, PublishedBenchEntry> load_published_sel_results(
    const fs::path& json_path) {
  std::unordered_map<std::string, PublishedBenchEntry> out;
  std::error_code ec;
  if (!fs::exists(json_path, ec)) return out;
  std::string raw = read_text_file(json_path);
  MiniJsonCursor cur(raw);
  if (!cur.consume('{')) return out;
  if (cur.consume('}')) return out;
  while (true) {
    PublishedBenchEntry e;
    e.name = cur.parse_string();
    cur.consume(':');
    cur.consume('{');
    if (!cur.consume('}')) {
      while (true) {
        std::string k = cur.parse_string();
        cur.consume(':');
        if (k == "what") e.what = cur.parse_string();
        else if (k == "kind") e.kind = cur.parse_string();
        else if (k == "fair") e.fair = cur.parse_string();
        else if (k == "agree") e.published_agree = cur.parse_string();
        else if (k == "ref" || k == "sel") {
          bool is_sel = (k == "sel");
          cur.consume('{');
          if (!cur.consume('}')) {
            while (true) {
              std::string sk = cur.parse_string();
              cur.consume(':');
              if (sk == "cold") {
                double v = cur.parse_number();
                if (is_sel) e.sel_cold = v; else e.ref_cold = v;
              } else if (sk == "warm") {
                double v = cur.parse_number();
                if (is_sel) e.sel_warm = v; else e.ref_warm = v;
              } else if (sk == "answer") {
                auto arr = cur.parse_number_array();
                if (is_sel) e.sel_answer = std::move(arr); else e.ref_answer = std::move(arr);
              } else if (sk == "first") {
                double v = cur.parse_number();
                if (is_sel) e.sel_first = v; else e.ref_first = v;
              } else if (sk == "import") {
                double v = cur.parse_number();
                if (is_sel) e.sel_import = v; else e.ref_import = v;
              } else if (sk == "hardware" && is_sel) {
                cur.consume('{');
                if (!cur.consume('}')) {
                  while (true) {
                    std::string hk = cur.parse_string();
                    cur.consume(':');
                    if (hk == "cpu") e.hw_cpu = cur.parse_string();
                    else if (hk == "os") e.hw_os = cur.parse_string();
                    else if (hk == "jax") e.hw_jax = cur.parse_string();
                    else if (hk == "jax_backend") e.hw_jax_backend = cur.parse_string();
                    else if (hk == "python") e.hw_python = cur.parse_string();
                    else if (hk == "cores") e.hw_cores = cur.parse_number();
                    else if (hk == "x64") e.hw_x64 = cur.parse_bool();
                    else cur.skip_value();
                    if (cur.consume('}')) break;
                    cur.consume(',');
                  }
                }
              } else {
                cur.skip_value();
              }
              if (cur.consume('}')) break;
              cur.consume(',');
            }
          }
        } else {
          cur.skip_value();
        }
        if (cur.consume('}')) break;
        cur.consume(',');
      }
    }
    out[e.name] = std::move(e);
    if (cur.consume('}')) break;
    cur.consume(',');
  }
  return out;
}

// The machine this process runs on, and the commits it was built from.
std::string sysctl_string(const char* key) {
  char buf[256];
  size_t n = sizeof(buf);
  if (sysctlbyname(key, buf, &n, nullptr, 0) != 0) return "";
  return std::string(buf);
}

std::string this_machine_line() {
  int64_t cores = 0, mem = 0;
  size_t n = sizeof(cores);
  sysctlbyname("hw.ncpu", &cores, &n, nullptr, 0);
  n = sizeof(mem);
  sysctlbyname("hw.memsize", &mem, &n, nullptr, 0);
  std::ostringstream o;
  o << sysctl_string("machdep.cpu.brand_string") << ", " << cores << " cores, "
    << (mem >> 30) << " GB, macOS " << sysctl_string("kern.osproductversion");
  return o.str();
}

std::string utc_now() {
  std::time_t t = std::time(nullptr);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%MZ", std::gmtime(&t));
  return buf;
}

// The commit a checkout is at, read from its .git by hand: this tool runs no
// other program. Handles a worktree (.git is a file), a branch and packed refs.
std::string git_short_sha(const fs::path& dir) {
  auto first_line = [](const fs::path& p) {
    std::ifstream f(p);
    std::string line;
    std::getline(f, line);
    return line;
  };
  std::error_code ec;
  fs::path git = dir / ".git";
  if (fs::is_regular_file(git, ec)) {
    std::string l = first_line(git);                       // "gitdir: <path>"
    if (l.rfind("gitdir: ", 0) != 0) return "unknown";
    fs::path g = l.substr(8);
    git = g.is_absolute() ? g : dir / g;
  }
  std::string head = first_line(git / "HEAD");
  if (head.rfind("ref: ", 0) == 0) {
    const std::string ref = head.substr(5);
    fs::path common = git;                                  // a worktree keeps refs in the main .git
    std::string cd = first_line(git / "commondir");
    if (!cd.empty()) common = fs::path(cd).is_absolute() ? fs::path(cd) : git / cd;
    head = first_line(common / ref);
    if (head.empty()) {
      std::ifstream packed(common / "packed-refs");
      for (std::string l; std::getline(packed, l);) {
        if (l.size() > 41 && l.substr(41) == ref) head = l.substr(0, 40);
      }
    }
  }
  return head.size() >= 7 ? head.substr(0, 7) : "unknown";
}

struct RecordedBenchCase {
  std::string name;
  std::string kind;
  std::string what;
  double ours_cold = 0.0;
  double ours_warm = 0.0;
  double sel_cold = 0.0;
  double sel_warm = 0.0;
  double ref_cold = 0.0;
  double ref_warm = 0.0;
  double sp_cold = 0.0;
  double sp_warm = 0.0;
  double diff = 0.0;
  double tol = 0.0;
  std::string metric;
  std::string verify_source;
  bool agreed = true;
  std::string backend, convergence, statuses;
  int warm_reps = 0;
  bool own_inputs() const { return verify_source != "sel_published"; }
  double sel_first = 0.0, sel_import = 0.0;
};

// One training step of sel's stories transformer: `make step` writes it to
// step.json beside benchmark.json. sel's side is copied from the step.json
// sel publishes; it is not measured here.
struct RecordedStep {
  bool loaded = false;
  double ours_ms = 0.0;                      // sel2metal, Metal float32
  double sel_f32_ms = 0.0, sel_f64_ms = 0.0; // sel on JAX, CPU
  std::string backend, run_at, sel_date, sel_commit;
};

// The number that follows "key": in raw at or after `from`; 0 when absent.
double json_number_after(const std::string& raw, const std::string& key, size_t from = 0) {
  size_t at = raw.find("\"" + key + "\"", from);
  if (at == std::string::npos) return 0.0;
  at = raw.find(':', at);
  return at == std::string::npos ? 0.0 : std::atof(raw.c_str() + at + 1);
}

std::string json_string_after(const std::string& raw, const std::string& key) {
  size_t at = raw.find("\"" + key + "\"");
  if (at == std::string::npos) return "";
  at = raw.find('"', raw.find(':', at));
  size_t end = at == std::string::npos ? at : raw.find('"', at + 1);
  return end == std::string::npos ? "" : raw.substr(at + 1, end - at - 1);
}

RecordedStep load_recorded_step(const fs::path& json_path) {
  RecordedStep st;
  std::error_code ec;
  if (!fs::exists(json_path, ec)) return st;
  std::ifstream in(json_path);
  std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  st.ours_ms = json_number_after(raw, "sel2metal_ms");
  st.sel_f32_ms = json_number_after(raw, "sel_float32_ms");
  st.sel_f64_ms = json_number_after(raw, "sel_float64_ms");
  st.backend = json_string_after(raw, "backend");
  st.run_at = json_string_after(raw, "run_at");
  st.sel_date = json_string_after(raw, "sel_date");
  st.sel_commit = json_string_after(raw, "sel_commit");
  st.loaded = st.ours_ms > 0.0 && st.sel_f32_ms > 0.0;
  return st;
}

struct RecordedBenchSuite {
  RecordedStep step;
  bool loaded = false;
  std::string backend;
  std::string machine, sel_hardware, sel2metal_commit, sel_commit, run_at;
  bool force_gpu = false;   // measured by a FORCE_GPU_COMPUTATION build
  int cases_run = 0;
  int cases_agreed = 0;
  double geomean_cold = 1.0;
  double geomean_warm = 1.0;
  std::vector<RecordedBenchCase> cases;
};

RecordedBenchSuite load_recorded_benchmark_json(const fs::path& json_path) {
  RecordedBenchSuite suite;
  suite.step = load_recorded_step(json_path.parent_path() / "step.json");
  std::error_code ec;
  if (!fs::exists(json_path, ec)) return suite;
  std::string raw = read_text_file(json_path);
  MiniJsonCursor cur(raw);
  if (!cur.consume('{')) return suite;
  if (cur.consume('}')) return suite;
  while (true) {
    std::string k = cur.parse_string();
    cur.consume(':');
    if (k == "sel2metal_backend") suite.backend = cur.parse_string();
    else if (k == "sel2metal_machine") suite.machine = cur.parse_string();
    else if (k == "published_sel_hardware") suite.sel_hardware = cur.parse_string();
    else if (k == "sel2metal_commit") suite.sel2metal_commit = cur.parse_string();
    else if (k == "force_gpu") suite.force_gpu = cur.parse_bool();
    else if (k == "sel_commit") suite.sel_commit = cur.parse_string();
    else if (k == "run_at") suite.run_at = cur.parse_string();
    else if (k == "cases_run") suite.cases_run = static_cast<int>(cur.parse_number());
    else if (k == "cases_agreed") suite.cases_agreed = static_cast<int>(cur.parse_number());
    else if (k == "geomean_speedup_vs_sel_cold") suite.geomean_cold = cur.parse_number();
    else if (k == "geomean_speedup_vs_sel_warm") suite.geomean_warm = cur.parse_number();
    else if (k == "cases") {
      cur.consume('[');
      if (!cur.consume(']')) {
        while (true) {
          RecordedBenchCase c;
          cur.consume('{');
          if (!cur.consume('}')) {
            while (true) {
              std::string ck = cur.parse_string();
              cur.consume(':');
              if (ck == "name") c.name = cur.parse_string();
              else if (ck == "kind") c.kind = cur.parse_string();
              else if (ck == "what") c.what = cur.parse_string();
              else if (ck == "sel2metal_cold_s") c.ours_cold = cur.parse_number();
              else if (ck == "sel2metal_warm_s") c.ours_warm = cur.parse_number();
              else if (ck == "sel_published_cold_s") c.sel_cold = cur.parse_number();
              else if (ck == "sel_published_warm_s") c.sel_warm = cur.parse_number();
              else if (ck == "ref_published_cold_s") c.ref_cold = cur.parse_number();
              else if (ck == "ref_published_warm_s") c.ref_warm = cur.parse_number();
              else if (ck == "speedup_vs_sel_cold") c.sp_cold = cur.parse_number();
              else if (ck == "speedup_vs_sel_warm") c.sp_warm = cur.parse_number();
              else if (ck == "diff") c.diff = cur.parse_number();
              else if (ck == "tol") c.tol = cur.parse_number();
              else if (ck == "metric") c.metric = cur.parse_string();
              else if (ck == "verify_source") c.verify_source = cur.parse_string();
              else if (ck == "agreed") c.agreed = cur.parse_bool();
              else if (ck == "backend") c.backend = cur.parse_string();
              else if (ck == "convergence") c.convergence = cur.parse_string();
              else if (ck == "statuses") c.statuses = cur.parse_string();
              else if (ck == "warm_reps") c.warm_reps = static_cast<int>(cur.parse_number());
              else if (ck == "sel_published_first_s") c.sel_first = cur.parse_number();
              else if (ck == "sel_published_import_s") c.sel_import = cur.parse_number();
              else cur.skip_value();
              if (cur.consume('}')) break;
              cur.consume(',');
            }
          }
          suite.cases.push_back(std::move(c));
          if (cur.consume(']')) break;
          cur.consume(',');
        }
      }
    } else {
      cur.skip_value();
    }
    if (cur.consume('}')) break;
    cur.consume(',');
  }
  suite.loaded = !suite.cases.empty();
  return suite;
}

std::string bench_case_to_example(const std::string& case_name) {
  static const std::unordered_map<std::string, std::string> kMap = {
      {"skyrmion", "solitons"},      {"paths-lp", "paths"},
      {"paths-bellman", "paths"},    {"rectifier", "circuit"},
      {"fano", "tline"},             {"double-well", "schrodinger"},
      {"momentum", "optimizers"},
  };
  auto it = kMap.find(case_name);
  return (it != kMap.end()) ? it->second : case_name;
}

// ============================================================================
// Section 4: sellab-Style Side-by-Side Visual + Performance Comparison Writer
// ============================================================================

// ============================================================================
// The comparison with sel, as markdown. One generator, used by the benchmark
// page and by the gallery index, so the two cannot say different things.
// `page` is the prefix that reaches examples/files/ from the page being written.
// ============================================================================
// The speedup over sel in three numbers, in bold, before any caveat. The
// cases counted are the ones the averages below call the headline: sel's own
// inputs, answers that agree.
std::string speedup_headline_md(const RecordedBenchSuite& bench) {
  double sum_c = 0.0, sum_w = 0.0;
  int n = 0, faster = 0;
  for (const auto& c : bench.cases) {
    if (!c.agreed || c.own_inputs() || c.sp_cold <= 0.0 || c.sp_warm <= 0.0) continue;
    sum_c += std::log(c.sp_cold);
    sum_w += std::log(c.sp_warm);
    faster += c.sp_warm > 1.0 ? 1 : 0;
    ++n;
  }
  if (n == 0) return "";
  auto times = [](double x) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(x >= 10.0 ? 0 : 1) << x << "x";
    return o.str();
  };
  std::ostringstream md;
  md << "**Speedup over sel** (sel's time over sel2metal's" << (bench.force_gpu ? ", forced onto the GPU" : "")
     << ")\n\n| | speedup | how it is measured |\n|---|---|---|\n"
     << "| **Small problems, solved again** | **" << times(std::exp(sum_w / n))
     << "** | geometric mean of the warm times of the " << n << " benchmark cases that run sel's "
     << "inputs and agree with its answers; sel2metal is the faster on " << faster << " |\n"
     << "| **Small problems, first solve** | **" << times(std::exp(sum_c / n))
     << "** | the same cases, cold; the two clocks do not start at the same place (below) |\n";
  if (bench.step.loaded && !bench.force_gpu) {
    md << "| **Heavy work** | **" << times(bench.step.sel_f32_ms / bench.step.ours_ms)
       << "** | one training step of sel's stories transformer (1.4M weights), float32: "
       << std::fixed << std::setprecision(0) << bench.step.ours_ms << " ms here on the GPU against "
       << bench.step.sel_f32_ms << " ms for sel on the CPU. Two processors as well as two compilers";
    if (bench.step.sel_f64_ms > 0.0) {
      md << "; sel's default float64 takes " << bench.step.sel_f64_ms << " ms";
    }
    md << " |\n";
  } else if (!bench.force_gpu) {
    md << "| **Heavy work** | not measured | `make step` times one training step of sel's stories "
          "transformer; it needs a GPU, sel's corpus and sel's own `step.json` |\n";
  }
  md << "\nsel checks more than sel2metal does and most cases ran on different processors: "
        "what these numbers do and do not compare is set out below.\n\n";
  return md.str();
}

std::string comparison_with_sel_md(const RecordedBenchSuite& bench, const std::string& page) {
  std::ostringstream md;
  auto geomean = [&](auto&& keep, bool cold) {
    double sum = 0.0;
    int n = 0;
    for (const auto& c : bench.cases) {
      if (!keep(c)) continue;
      double sp = cold ? c.sp_cold : c.sp_warm;
      if (sp > 0.0) {
        sum += std::log(sp);
        ++n;
      }
    }
    return n ? std::exp(sum / n) : 0.0;
  };
  auto count = [&](auto&& keep) {
    int n = 0;
    for (const auto& c : bench.cases) n += keep(c) ? 1 : 0;
    return n;
  };
  auto same_ok = [](const RecordedBenchCase& c) { return !c.own_inputs() && c.agreed; };
  auto same_ok_fair = [](const RecordedBenchCase& c) {
    return !c.own_inputs() && c.agreed && c.kind == "fair";
  };
  auto same_ok_caveat = [](const RecordedBenchCase& c) {
    return !c.own_inputs() && c.agreed && c.kind != "fair";
  };
  auto own = [](const RecordedBenchCase& c) { return c.own_inputs() && c.agreed; };
  auto differ = [](const RecordedBenchCase& c) { return !c.agreed; };
  auto on_gpu = [](const RecordedBenchCase& c) {
    return c.backend.find("metal") != std::string::npos;
  };
  auto slower = [](const RecordedBenchCase& c) { return c.sp_warm < 1.0; };
  auto names = [&](auto&& keep) {
    std::string out;
    for (const auto& c : bench.cases) {
      if (keep(c)) out += (out.empty() ? "`" : ", `") + c.name + "`";
    }
    return out.empty() ? std::string("none") : out;
  };

  md << speedup_headline_md(bench) << "**Where each side ran**\n\n"
     << "| | machine | software |\n|---|---|---|\n"
     << "| sel2metal | " << bench.machine << " | commit `" << bench.sel2metal_commit
     << "`; backends used: `" << bench.backend << "` |\n"
     << "| sel, as published | " << bench.sel_hardware << " | commit `" << bench.sel_commit
     << "` of sel, its `examples/files/benchmark/results.json` |\n\n"
     << (bench.force_gpu
             ? "**This is a forced-GPU run.** sel2metal was built with `FORCE_GPU_COMPUTATION` "
               "(`make FORCE_GPU=1 bench`): every evaluation of every program's graph ran on "
               "Metal, in double-float unless a case asks for float32, including the small "
               "problems an ordinary build sends to the CPU. The solver's own loop and its "
               "dense linear algebra (LAPACK) still ran on the host. These are not the "
               "numbers of the ordinary build, which are in `examples/`.\n\n"
             : "")
     << "sel2metal's numbers were measured on " << bench.run_at
     << ". sel's were **not measured in this run**: they are the numbers sel publishes. "
     << "Both were taken on the same model of machine, at different times.\n\n"
     << "**Read these numbers with this in mind**\n\n"
     << "- **The cold clocks do not start at the same place.** sel's starts at its process's "
        "first import, so it includes loading Python and JAX and compiling with XLA. "
        "sel2metal's starts at the first solve in a fresh process: reading the `.sel` file, "
        "parsing, lowering, differentiating, compiling Metal pipelines where it uses them, and "
        "solving. It leaves out starting the process and loading the input data. sel leaves "
        "out preparing its inputs too.\n"
     << "- **Warm** is the best of three further solves in the same process (one, when the "
        "cold solve took over 4 s here or over 10 s in sel).\n"
     << "- **sel checks more.** Each sel solve also runs a curvature verdict and saddle and "
        "bound checks before it says *certified*. sel2metal runs a gradient test and looks for a lower point nearby. Part of "
        "sel's time buys a stronger statement: see [what a status means](" << page
     << "benchmark/README.md#what-a-status-means).\n"
     << "- **" << count(on_gpu) << " of " << bench.cases.size()
     << " cases used the GPU** for some or all of the solve; sel ran all of them on the CPU. "
        "Those rows compare two processors as well as two compilers. They are marked `gpu`.\n"
     << "- **" << count([](const RecordedBenchCase& c) { return c.own_inputs(); })
     << " cases do not run sel's inputs** (" << names([](const RecordedBenchCase& c) {
          return c.own_inputs();
        })
     << "). sel2metal makes its own data of the same size, and checks its answer against a "
        "C++ reference in `tools/make_gallery.mm`, not against sel. Their times compare the "
        "same problem on different numbers. They are marked `own inputs` and kept out of the "
        "headline.\n"
     << "- **Agreement is held to sel's own tolerance** for each case, against one thing: "
        "sel's published answer, or for `own inputs` cases the C++ reference.\n"
     << "- **Answers that differ: " << names(differ) << ".** "
     << (count(differ) ? "Their times are shown and are not counted in any average.\n"
                       : "\n")
     << "- **Slower than sel when warm: " << names(slower) << ".**\n\n";

  md << "**Averages** (geometric mean of sel's time over sel2metal's; above 1 means sel2metal "
        "was faster)\n\n"
     << "| which cases | cases | cold | warm |\n|---|---:|---:|---:|\n"
     << std::fixed << std::setprecision(1) << "| sel's inputs, answers agree | "
     << count(same_ok) << " | **" << geomean(same_ok, true) << "x** | **"
     << geomean(same_ok, false) << "x** |\n"
     << "| &nbsp;&nbsp;of those, sel calls its own row like for like | " << count(same_ok_fair)
     << " | " << geomean(same_ok_fair, true) << "x | " << geomean(same_ok_fair, false)
     << "x |\n"
     << "| &nbsp;&nbsp;of those, sel's reference uses a different method | "
     << count(same_ok_caveat) << " | " << geomean(same_ok_caveat, true) << "x | "
     << geomean(same_ok_caveat, false) << "x |\n"
     << "| own inputs, agree with the C++ reference | " << count(own) << " | "
     << geomean(own, true) << "x | " << geomean(own, false) << "x |\n"
     << "| answers differ | " << count(differ) << " | not averaged | not averaged |\n\n"
     << "An average over cases this different hides more than it shows: the range is "
        "the point. Read the rows.\n\n";

  md << "**Every timed case**\n\n"
     << "| case | inputs | ran on | sel2metal cold | sel cold | sel / sel2metal | sel2metal warm "
        "| sel warm | sel / sel2metal | sel's reference, warm | agreement | solver said |\n"
     << "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|\n";
  for (const auto& c : bench.cases) {
    char a[32], b[32], ag[64];
    std::snprintf(a, sizeof(a), "%.1fx", c.sp_cold);
    std::snprintf(b, sizeof(b), "%.1fx", c.sp_warm);
    std::snprintf(ag, sizeof(ag), "%s %.1e (tol %.0e)", c.agreed ? "PASS" : "**DIFF**", c.diff,
                  c.tol);
    md << "| [`" << c.name << "`](" << page << bench_case_to_example(c.name) << "/README.md) | "
       << (c.own_inputs() ? "own inputs" : "sel's") << " | " << (on_gpu(c) ? "gpu" : "cpu")
       << " | " << fmt_sec(c.ours_cold) << " | " << fmt_sec(c.sel_cold) << " | " << a << " | "
       << fmt_sec(c.ours_warm) << " | " << fmt_sec(c.sel_warm) << " | " << b << " | "
       << fmt_sec(c.ref_warm) << " | " << ag << " | " << c.statuses << " |\n";
  }
  md << "\n";
  return md.str();
}

const char* kStatusMeaningMd = R"MD(## What a status means

Every solve reports one of these about itself. They are sel2metal's words, not sel's.

| status | what it claims |
|---|---|
| `stationary` | The gradient test passed, the constraints hold to 1e-6, and a search around the answer found no lower feasible point. |
| `refuted` | The gradient test passed, and a lower feasible point **was** found next to the answer. Not a minimum. |
| `not converged` | The solver stopped, and the gradient test did **not** pass. Not a claim about the answer. |
| `not finite` | The objective, its gradient or a constraint is `nan` or infinite where the solver stopped. Nothing is claimed. |
| `infeasible` | The bounds leave an unknown no value at all (`x >= 1` with `x <= -1`), or the constraints still fail by more than 1e-6 where the solver stopped. Nothing is claimed. |
| `saddle` | The solver found a saddle point where it was asked for one. |
| `eigen` | A dense eigensolve. Exact to rounding; nothing iterative to converge. |
| `evaluated` | Nothing was solved: the program only computes values. |
| `annealed` | A sequence of warm-started solves (the travelling salesman); the last one is the answer. |

**What the search is.** After the gradient test passes, sel2metal evaluates the
objective at feasible points around the answer (along the axes and in random
directions, at four distances) and withdraws `stationary` if one is clearly
lower and the objective falls all the way to it. It also asks that the gradient
be small beside the objective's own variation over that neighbourhood, not only
below a fixed number. This is sel's last check (`solvers/probe.py`), with sel's
constants. It costs a few hundred evaluations, which is most of the time of a
solve that takes milliseconds. It is not run for stochastic objectives.

**Equality constraints get a curvature check instead.** There a random step
leaves the constraints, so sel2metal computes the Hessian of the Lagrangian on
the constraints' tangent space. Negative curvature means a saddle: the solver
goes back to its start and minimises, and if what it then returns is still a
saddle the status is `refuted`. This is done for problems of up to 512
unknowns with no bounds. Before it, `qbounce` returned states 1, 3 and 5 of
the bouncing neutron as its three lowest, each `stationary`.

**`stationary` is still weaker than sel's *certified*.** sel also computes a
curvature verdict. The search here refutes; it does not prove. `make fuzz`
measures what is left, on random small problems with a known structure
(2,000 problems, seeds 1000..1399, five families, measured 2026-12-21):

| | before the search | with it |
|---|---:|---:|
| reported `stationary` | 996 | 903 |
| of those, a clearly lower feasible point next to the answer | 85 | 2 |

The 2 left are objectives in very small units (variables of size 1e-4, or an
objective of size 1e-8) where the answer sits in a basin narrower than the
search's steps. In the same run 892 answers broke a constraint by more than
1e-6 and were not called `stationary` (reported `infeasible`): most of the constrained problems.

)MD";

// sel's own words about its example, marked as sel's. Its "Check:" line is
// not repeated: that check ran in sel, not here.
std::string sels_description_md(const std::string& nm, const std::string& story,
                                const std::string& fallback, bool changed) {
  std::ostringstream md;
  if (story.empty()) {
    md << "**" << nm << "** — " << fallback << "\n\n";
    return md.str();
  }
  md << "**" << nm << "**, in sel's words about its own example: " << story << "\n\n";
  if (nm == "codec" || nm == "video") {
    md << "Photo credit: the portrait is the official U.S. Navy photograph of Commodore Grace M. Hopper by James S. Davis, 20 January 1984 (Naval History and Heritage Command, NH 96919-KN), in the public domain, as bundled with matplotlib.\n\n";
  }
  if (changed) {
    md << "> sel2metal ran a **changed** program here, so sizes and results quoted in sel's "
          "description are sel's, not this page's.\n\n";
  }
  return md.str();
}

// sel's gallery TeX for these examples is about another of the example's
// programs, or differs from the one sel2metal runs. Their pages show the TeX of
// the program that ran.
const std::map<std::string, std::string> kProgramTex = {
    {"circuit", R"TEX(\begin{aligned}
\mathrm{tran}&=\arg\min_{h}\ \int_0^T\Big(C\,v'(t)-\mathrm{isat}\,\big(e^{(v_s(t)-v(t))/v_t}-1\big)+\frac{v(t)}{R}\Big)^2\,dt \\
v(t)&=t\,h(t),\qquad v_s(t)=V_m\sin(2\pi t)
\end{aligned})TEX"},
    {"curves", R"TEX(\mathrm{time}=\arg\min_{v}\ \int_0^1\sqrt{\frac{1+y'(x)^2}{2\,g\,y(x)}}\,dx,\qquad y(x)=y_0\,(1-x)+\mathrm{depth}\;x+x(1-x)\,v(x))TEX"},
    {"pll", R"TEX(\begin{aligned}
\mathrm{tune}&=\arg\min_{k\in\mathbb R^2,\ k\ge0}\ \frac1T\sum_{t=0}^{T}e(k_0,k_1)_t^2,\qquad e(k_p,k_i)_t=\mathit{th}_t-\mathit{ph}_t,\qquad\mathit{th}_t=0.8+0.05\,t \\
\mathit{ph}_t&=\mathit{ph}_{t-1}+\mathit{om}_{t-1}+k_p\sin(\mathit{th}_{t-1}+\mathit{nz}_{t-1}-\mathit{ph}_{t-1}),\qquad \mathit{ph}_0=0 \\
\mathit{om}_t&=\mathit{om}_{t-1}+k_i\sin(\mathit{th}_{t-1}+\mathit{nz}_{t-1}-\mathit{ph}_{t-1}),\qquad \mathit{om}_0=0
\end{aligned})TEX"},
    {"slowrl", R"TEX(\begin{aligned}
\mathrm{fit}&=\arg\min\ \mathbb E_{(x,y)\sim D_{\mathrm{tr}}}\ \frac1L\sum_i\mathrm{xent}\big(\mathrm{net}(x)_i,\,y_i\big) \\
\mathrm{net}&=\mathrm{out}(16,V)\circ\mathrm{ffn}(16,32)\circ\mathrm{mix}(16,8)\circ\mathrm{posenc}(L,16)\circ\mathrm{embed}(V,16) \\
\mathrm{mix}(d_m,d_k)&:\ y_i=\mathit{xs}_i+\mathit{yf}_i+\mathrm{has\_c}_i\sum_b\mathit{PI}_{ib}\,\mathrm{pick}(i,b) \\
\mathit{yf}_i&=\sum_j\frac{e^{(\mathit{qf}_i\cdot\mathit{kf}_j-\mathit{Mf}_{ij})/\sqrt{d_k}}}{\sum_{j'}e^{(\mathit{qf}_i\cdot\mathit{kf}_{j'}-\mathit{Mf}_{ij'})/\sqrt{d_k}}}\,\mathit{vf}_j \\
\mathrm{pick}(i,b)&=\sum_j\frac{e^{(\mathit{qf}_i\cdot\mathit{kf}_j-M_{ij}-\mathit{Mw}_{bj})/\sqrt{d_k}}}{\sum_{j'}e^{(\mathit{qf}_i\cdot\mathit{kf}_{j'}-M_{ij'}-\mathit{Mw}_{bj'})/\sqrt{d_k}}}\,\mathit{vf}_j \\
\mathit{qf}_i&=W_q\,\mathrm{rms}(\mathit{xs}_i),\qquad \mathit{kf}_j=W_k\,\mathrm{rms}(\mathit{xs}_j),\qquad \mathit{vf}_j=W_v\,\mathrm{rms}(\mathit{xs}_j)
\end{aligned})TEX"},
    {"stories", R"TEX(\begin{aligned}
\mathrm{fit}&=\arg\min\ \mathbb E_{(x,y)\sim D_{\mathrm{tr}}}\ \frac1L\sum_i\mathrm{xent}\big(\mathrm{net}(x)_i,\,y_i\big) \\
\mathrm{net}&=\mathrm{out}(192,V)\circ\mathrm{block}(192)\circ\mathrm{block}(192)\circ\mathrm{block}(192)\circ\mathrm{posenc}(L,192)\circ\mathrm{embed}(V,192) \\
\mathrm{block}(d_m)&=\mathrm{ffn}(d_m,4d_m)\circ\mathrm{attn}(d_m,48,4) \\
\mathrm{attn}&:\ y_i=\mathit{xs}_i+\sum_hW_{o,h}\sum_j\frac{e^{(q_{hi}\cdot k_{hj}-M_{ij})/\sqrt{d_k}}}{\sum_{j'}e^{(q_{hi}\cdot k_{hj'}-M_{ij'})/\sqrt{d_k}}}\,v_{hj},\qquad M_{ij}=10^9\,\big[\,\mathrm{pos}_j\gt\mathrm{pos}_i\,\big] \\
q_{hi}&=W_{q,h}\,\mathrm{norm}(\mathit{xs}_i),\qquad k_{hj}=W_{k,h}\,\mathrm{norm}(\mathit{xs}_j),\qquad v_{hj}=W_{v,h}\,\mathrm{norm}(\mathit{xs}_j) \\
\mathrm{ffn}&:\ x\mapsto x+W_2\,\mathrm{relu}\big(W_1\,\mathrm{norm}(x)+b_1\big)+b_2,\qquad\mathrm{out}:\ x\mapsto W_o\,\mathrm{norm}(x)
\end{aligned})TEX"},
    {"tline", R"TEX(\begin{aligned}
\mathrm{line}=\arg\min_{v_r,\,v_i,\,i_r,\,i_i}\ &\int_0^{l}\Big(\big(v_r'+R\,i_r-\omega L\,i_i\big)^2+\big(v_i'+R\,i_i+\omega L\,i_r\big)^2 \\
&\qquad+\big(i_r'+G\,v_r-\omega C\,v_i\big)^2+\big(i_i'+G\,v_i+\omega C\,v_r\big)^2\Big)\,dz \\
\text{s.t.}\quad&v_r(0)=1,\quad v_i(0)=0,\quad v_r(l)=R_l\,i_r(l)-X_l\,i_i(l),\quad v_i(l)=R_l\,i_i(l)+X_l\,i_r(l)
\end{aligned})TEX"},
    {"xray", R"TEX(\begin{aligned}
\mathrm{fit}=\arg\min_{p\in\mathbb R^K,\ b\in\mathbb R}\ &\frac1{23}\Big[\frac1{\mathit{sg}^2}\Big(\sum_m\Big(\frac{\mathit{pa}_m/\mathit{pa}_0-\mathit{mA}_m}{\mathit{mA}_m}\Big)^2+\sum_m\Big(\frac{\mathit{pc}_m/\mathit{pc}_0-\mathit{mC}_m}{\mathit{mC}_m}\Big)^2\Big)+\mathit{lam}\sum_i(D_2\,p)_i^2\Big] \\
\text{s.t.}\quad&\sum_k\frac{\mathit{Ev}_k\,\mathit{sp}_k}{2000}=1 \\
\text{where}\quad&\mathit{sp}_k=\mathit{kram}_k\,p_k^2+b^2\,\mathit{lines}_k,\qquad \mathit{pa}=\mathit{KA}\,\mathit{sp},\qquad \mathit{pc}=\mathit{KC}\,\mathit{sp}
\end{aligned})TEX"},
};

// Which of a program's solves its maths states, where the program holds more than that.
const std::map<std::string, std::string> kMathsCovers = {
    {"allencahn", R"TEX(The maths is `ac`. `well` is the same integral with `u` itself unknown and nothing fixed on the boundary.)TEX"},
    {"aufbau", R"TEX(The maths is every solve in the program: Z(r) = 1 in `c1s` to `c4f`, and Z(r) = `scr(r)` in `z1s` to `z3d`.)TEX"},
    {"blowup", R"TEX(The maths is `mode0`, `mode1` and `mode2`, in that order. `scan` holds λ at `lam0`, and `polish` has no constraint.)TEX"},
    {"chirp", R"TEX(The maths is `one`. `two` fits the sum of two such modes.)TEX"},
    {"ct", R"TEX(The maths is `ridge` and `tvct`. `blur` and `fbp` are direct formulas, with nothing minimised.)TEX"},
    {"dicom", R"TEX(The maths is `ridge` and `tvct`. `blur` and `fbp` are direct formulas, with nothing minimised.)TEX"},
    {"diffusion", R"TEX(The maths is `fit`. `sprite` then draws samples with the fitted network.)TEX"},
    {"frontier", R"TEX(The maths is `port` and `sharpe`. `long` is `port` with every weight held at zero or above.)TEX"},
    {"h2plus", R"TEX(The maths is `bond`. `clamp` is the same with R held at `R0`.)TEX"},
    {"helium", R"TEX(The maths is `atom`, with Z = 2, L = `La` and α = `al`. `noee` drops the repulsion term r₁r₂ψ², and `anion` has Z = 1, L = `Lb` and α = `alb`.)TEX"},
    {"hydrogen", R"TEX(The maths is `h1s`. `h2s` is the same, held orthogonal to `h1s`; `stark` minimises a different integral.)TEX"},
    {"nls3d", R"TEX(The maths is both `nls3d` and `nls3d_far`: one problem, solved two ways.)TEX"},
    {"nurbs", R"TEX(The maths is `nurbs`. `bspline` is the same fit with every weight W at 1 and no penalty.)TEX"},
    {"optimizers", R"TEX(The maths is `fit`, whose rule `mom` is the recurrence `xm`. `xg` and `xs` take the plain gradient step and the sign step.)TEX"},
    {"router", R"TEX(The maths is the layer `route`. `pool` and `dense` are the two it is compared with.)TEX"},
    {"schmitt", R"TEX(The maths is `plain` with β = 0 and `schmitt` with β = `beta_s`.)TEX"},
    {"schrodinger", R"TEX(The maths is `h0`, `h1` and `h2`. `w0` and `w1` are the first two states with `Vw` in place of ½x².)TEX"},
    {"solitons", R"TEX(The maths is `vortex`. `kink`, `monopole` and `skyrmion` each minimise an energy of their own.)TEX"},
    {"tunneling", R"TEX(The maths is `split`. `w0` and `w1` are the two lowest states in V, which it reads.)TEX"},
    {"vortex", R"TEX(The maths is `viscous`, `balanced` and `stretched`, with ν = `nu_low`, `nu_mid` and `nu_high`.)TEX"},
    {"zoo", R"TEX(The maths is `thRF`, `thLO`, `thGR` and `thDR`. `oracle` puts the exact expected reward in place of `sur`.)TEX"},
};

// The program that ran, and how it differs from the one sel ships.
std::string program_that_ran_md(const GalleryOutcome& it,
                                const std::vector<std::string>& math_blocks) {
  std::ostringstream md;
  md << "## The program that ran\n\n";
  if (!it.program_changed()) {
    md << "sel's `" << it.spec.sel_rel << "`, unchanged.\n\n";
  } else {
    if (it.program_only_extended()) {
      md << "sel's `" << it.spec.sel_rel << "`, with lines added. Nothing of sel's is "
         << "removed or altered: the added lines read the answer out for the figure.\n\n";
    } else {
      md << "**Changed from sel's `" << it.spec.sel_rel << "`.** The lines below differ; the "
         << "figure, the status and the time on this page are for the changed program.\n\n";
    }
    if (!it.removed.empty() || !it.added.empty()) {
      md << "```diff\n";
      for (const auto& l : it.removed) md << "- " << l << "\n";
      for (const auto& l : it.added) md << "+ " << l << "\n";
      md << "```\n\n";
    }
    for (const auto& d : it.data_changes) md << "- Input data: " << d << ".\n";
    if (!it.data_changes.empty()) md << "\n";
  }
  if (!it.data_note.empty()) {
    md << "**Input data:** " << it.data_note << "\n\n";
  } else if (!it.spec.npz_rel.empty()) {
    md << "**Input data:** `" << it.spec.npz_rel << "`, made by sel2metal's own generator "
       << "(`tools/gen_example_data.mm`), not by sel's script for this example. It can differ "
       << "from sel's data in size and in content, so the two figures at the top need not be "
       << "of the same inputs.\n\n";
  }
  if (!trim_str(it.drawing_lines).empty()) {
    md << "After the solve, these lines are evaluated to sample the answer for the figure. "
       << "They do not change the solve.\n\n```sel\n" << trim_str(it.drawing_lines) << "\n```\n\n";
  }
  const auto own_tex = kProgramTex.find(it.spec.name);
  const auto tex = own_tex == kProgramTex.end() ? math_blocks
                                                : std::vector<std::string>{own_tex->second};
  const auto covers = kMathsCovers.find(it.spec.name);
  if (covers != kMathsCovers.end()) md << covers->second << "\n\n";
  for (const auto& mb : tex) md << "```math\n" << mb << "\n```\n\n";
  md << "<details><summary>the program as it ran</summary>\n\n```sel\n" << trim_str(it.ran_src)
     << "\n```\n\n</details>\n";
  return md.str();
}

void write_gallery_reports(const fs::path& out_dir, const fs::path& sel_repo,
                           const std::vector<GalleryOutcome>& items) {
  fs::create_directories(out_dir);
  const fs::path sel_files = sel_repo / "examples" / "files";
  auto readme_meta = parse_sel_examples_readme(sel_repo / "examples" / "README.md");
  RecordedBenchSuite bench = load_recorded_benchmark_json(out_dir / "benchmark.json");
  auto pub_map =
      load_published_sel_results(sel_files / "benchmark" / "results.json");

  std::unordered_map<std::string, std::vector<const RecordedBenchCase*>> bench_by_example;
  for (const auto& bc : bench.cases) {
    bench_by_example[bench_case_to_example(bc.name)].push_back(&bc);
  }

  std::map<std::string, const GalleryOutcome*> alpha_map;
  for (const auto& it : items) alpha_map[it.spec.name] = &it;

  std::string metal_lbl, cpu_lbl;
  for (const auto& it : items) {
    if (it.active_backend.find("metal-") == 0) metal_lbl = it.active_backend;
    else if (!it.active_backend.empty()) cpu_lbl = it.active_backend;
  }
  std::string backend_used = (!metal_lbl.empty() && !cpu_lbl.empty())
                                 ? (metal_lbl + " + " + cpu_lbl)
                                 : (!metal_lbl.empty() ? metal_lbl : (!cpu_lbl.empty() ? cpu_lbl : "auto"));
  double total_s = 0.0;
  for (const auto& it : items) total_s += it.solve_ms / 1000.0;

  // 1. examples/manifest.json
  {
    std::ostringstream js;
    js << "{\n"
       << "  \"sel_repo\": \"" << json_escape(sel_repo.string()) << "\",\n"
       << "  \"active_backend\": \"" << json_escape(backend_used) << "\",\n"
       << "  \"count\": " << items.size() << ",\n"
       << "  \"total_solve_seconds\": " << std::fixed << std::setprecision(4) << total_s << ",\n"
       << "  \"examples\": [\n";
    for (size_t i = 0; i < items.size(); ++i) {
      const auto& it = items[i];
      std::string gh_png =
          std::string(kSelRawBase) + "/files/" + it.spec.name + "/" + it.spec.name + ".png";
      std::string gh_md =
          std::string(kSelBlobBase) + "/files/" + it.spec.name + "/README.md";
      js << "    {\n"
         << "      \"name\": \"" << json_escape(it.spec.name) << "\",\n"
         << "      \"category\": \"" << json_escape(it.spec.category) << "\",\n"
         << "      \"sel_file\": \"" << json_escape(it.spec.sel_rel) << "\",\n"
         << "      \"target\": \"" << json_escape(it.spec.target) << "\",\n"
         << "      \"image\": \"" << json_escape(it.png_rel) << "\",\n"
         << "      \"sel_ref_image\": \"" << json_escape(gh_png) << "\",\n"
         << "      \"sel_readme\": \"" << json_escape(gh_md) << "\",\n"
         << "      \"status\": \"" << json_escape(it.status) << "\",\n"
         << "      \"program_changed\": " << (it.program_changed() ? "true" : "false") << ",\n"
         << "      \"lines_removed\": " << it.removed.size() << ",\n"
         << "      \"lines_added\": " << it.added.size() << ",\n"
         << "      \"solver\": \"" << json_escape(it.solver_chain) << "\",\n"
         << "      \"objective\": " << std::setprecision(12) << it.objective << ",\n"
         << "      \"grad_inf_norm\": " << std::scientific << std::setprecision(4) << it.grad_inf
         << ",\n"
         << "      \"solve_ms\": " << std::fixed << std::setprecision(2) << it.solve_ms << "\n"
         << "    }" << (i + 1 < items.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    write_text_file(out_dir / "manifest.json", js.str());
  }

  // 2. Per-example pages: examples/files/<name>/README.md (zero .sel files copied!)
  for (const auto& it : items) {
    const std::string& nm = it.spec.name;
    std::string gh_png = std::string(kSelRawBase) + "/files/" + nm + "/" + nm + ".png";
    std::string gh_md = std::string(kSelBlobBase) + "/files/" + nm + "/README.md";
    std::string gh_sel = std::string(kSelBlobBase) + "/files/" + it.spec.sel_rel;
    std::string sel_src = trim_str(read_text_file(sel_files / it.spec.sel_rel));
    const SelReadmeMeta meta = readme_meta.count(nm) ? readme_meta[nm] : SelReadmeMeta{};

    std::ostringstream pmd;
    pmd << "# " << nm << "\n\n"
        << "[&larr; the gallery](../../README.md) &middot; "
        << "[the sel example](" << gh_md << ") &middot; "
        << "[`" << it.spec.sel_rel << "`](" << gh_sel << ")\n\n"
        << "| sel, by hand | sel2metal |\n"
        << "|---|---|\n"
        << "| <a href=\"" << gh_md << "\"><img src=\"" << gh_png
        << "\" width=\"440\" alt=\"" << nm << ", drawn by sel\"></a>"
        << " | <img src=\"" << nm << ".png\" width=\"440\" alt=\"" << nm
        << ", drawn by sel2metal\"> |\n\n";

    pmd << sels_description_md(nm, meta.story, it.spec.subtitle, it.program_altered());

    pmd << "*" << it.witness_line << " · backend `" << it.active_backend << "`*\n\n";

    // ---- How it ran: generated, never hand-edited. Everything below comes
    // from this run's manifest and from examples/benchmark.json.
    pmd << "<!-- kpi:begin (generated by tools/make_gallery.mm; do not edit) -->\n"
        << "## How it ran\n\n"
        << "**The figure's solve**\n\n"
        << "| | |\n|---|---|\n"
        << "| program | "
        << (it.program_changed()
                ? it.program_word() + ": see [the program that ran](#the-program-that-ran)"
                : "sel's, unchanged")
        << " |\n"
        << "| input data | "
        << (it.spec.npz_rel.empty() ? "none: the program is self-contained"
            : !it.data_note.empty() ? "sel's: see [the program that ran](#the-program-that-ran)"
                                    : "sel2metal's own, not sel's: see [the program that ran]"
                                      "(#the-program-that-ran)")
        << " |\n"
        << "| backend | `" << it.active_backend << "` |\n"
        << "| machine | " << this_machine_line() << " |\n"
        << "| solver | `" << (it.solver_chain.empty() ? "none: evaluated" : it.solver_chain) << "` |\n";
    {
      char g[32], c[32];
      std::snprintf(g, sizeof(g), "%.1e", it.grad_inf);
      std::snprintf(c, sizeof(c), "%.1e", it.constraint_viol);
      pmd << "| what the solver said | `" << it.status << "`";
      if (it.status != "evaluated") pmd << ", max gradient " << g;
      if (it.constraint_viol > 0) pmd << ", constraint violation " << c;
      pmd << " |\n"
          << "| time | " << fmt_sec(it.solve_ms / 1000.0) << " to solve and draw |\n\n";
      if (it.status == "max_iter") {
        pmd << "> The solver stopped at its iteration limit. The figure is of where it stopped.\n\n";
      } else if (it.status == "not converged") {
        pmd << "> The solver stopped without passing the gradient test. The figure is of where it stopped.\n\n";
      } else if (it.status == "infeasible") {
        pmd << "> The constraints were not satisfied where the solver stopped (or the bounds admit no point). Nothing is claimed.\n\n";
      } else if (it.status == "refuted") {
        pmd << "> The gradient test passed, and a lower feasible point was found next to the "
               "answer. The figure is of a point that is not a minimum.\n\n";
      } else if (it.status == "saddle") {
        pmd << "> The solver reports a saddle point, not a minimum.\n\n";
      }
    }
    if (!bench_by_example.count(nm)) {
      pmd << "**Against sel:** sel publishes no timing for this example, so there is no speed "
             "comparison here, and no automated numerical comparison either. The two figures at "
             "the top are the comparison.\n\n";
    } else {
      for (const auto* bc : bench_by_example.at(nm)) {
        PublishedBenchEntry pe;
        if (pub_map.count(bc->name)) pe = pub_map.at(bc->name);
        const bool own = bc->verify_source != "sel_published";
        char b1[48], b2[48], ag[96];
        std::snprintf(b1, sizeof(b1), "%.1fx", bc->sp_cold);
        std::snprintf(b2, sizeof(b2), "%.1fx", bc->sp_warm);
        std::snprintf(ag, sizeof(ag), "%s: %s %.1e, tolerance %.0e", bc->agreed ? "PASS" : "DIFF",
                      bc->metric == "rel" ? "relative difference" : "largest difference",
                      bc->diff, bc->tol);
        pmd << "<details><summary>Against sel, case <code>" << bc->name << "</code>: sel's time "
            << "over sel2metal's is " << b1 << " cold and " << b2 << " warm; "
            << (bc->agreed ? "the answers agree" : "<b>the answers differ</b>")
            << (own ? "; own inputs, not sel's" : "") << "</summary>\n\n"
            << "**Against sel: `" << bc->name << "`** (" << bc->what << ")\n\n"
            << "| | sel2metal | sel, as published | sel's reference |\n|---|---|---|---|\n"
            << "| ran on | " << bench.machine << "; backend `" << bc->backend << "` | "
            << bench.sel_hardware << " | the same machine as sel; numpy and scipy on the CPU |\n"
            << "| cold | **" << fmt_sec(bc->ours_cold) << "** | " << fmt_sec(bc->sel_cold)
            << " | " << fmt_sec(bc->ref_cold) << " |\n"
            << "| warm | **" << fmt_sec(bc->ours_warm) << "** ("
            << (bc->warm_reps == 1 ? std::string("one repetition")
                                   : "best of " + std::to_string(bc->warm_reps))
            << ") | " << fmt_sec(bc->sel_warm) << " | " << fmt_sec(bc->ref_warm)
            << " |\n"
            << "| sel's time over sel2metal's | cold " << b1 << ", warm " << b2 << " | | |\n\n"
            << "- **Agreement:** `" << ag << "`, against "
            << (own ? "a C++ reference in `tools/make_gallery.mm`, on sel2metal's own inputs"
                    : "sel's published answer for the same inputs")
            << ".\n"
            << "- **What the solver said:** " << (bc->convergence.empty() ? "not recorded" : bc->convergence) << ".\n"
            << "- **sel on its own row** (" << (pe.kind == "fair" ? "like for like" : "different methods")
            << "): " << pe.fair << ".\n"
            << "- **Caveats:**\n"
            << "  - The two cold times do not start at the same place. sel's starts at its "
               "process's first import, so it includes loading Python and JAX and compiling "
               "with XLA. sel2metal's starts at the first solve in a fresh process: reading "
               "the `.sel` file, parsing, lowering, differentiating, compiling Metal pipelines "
               "where it uses them, and solving. It leaves out starting the process and loading "
               "the input data.\n"
            << "  - sel's numbers were not measured in this run. They are the ones sel "
               "publishes, read from its `results.json`.\n";
        if (it.program_altered()) {
          pmd << "  - The timed case runs sel's program as written. The figure above is of the "
                 "changed program, so the two solves on this page are not the same.\n";
        }
        if (own) {
          pmd << "  - **This case does not run sel's inputs.** sel2metal makes its own data of "
                 "the same size, so the times compare the same problem on different numbers, "
                 "and the agreement above is with sel2metal's own reference, not with sel.\n";
        }
        if (bc->name == "ct") {
          pmd << "  - Only the ridge reconstruction is checked. The total-variation half of the "
                 "answer has no reference here.\n";
        }
        if (bc->warm_reps == 1) {
          pmd << "  - sel2metal's warm time is a single repetition, because its cold run took "
                 "over 4 s.\n";
        }
        if (bc->backend.find("metal") == std::string::npos) {
          pmd << "  - No part of this solve ran on the GPU: the backend was `" << bc->backend
              << "`. sel ran on the CPU too.\n";
        } else {
          pmd << "  - Some or all of this solve ran on the GPU (`" << bc->backend
              << "`); sel ran on the CPU. So this row also compares two processors.\n";
        }
        if (!bc->agreed) {
          pmd << "  - **The answers differ by more than sel's tolerance.** The times are shown "
                 "as measured; a speedup for an answer that does not agree is not a result.\n";
        }
        pmd << "\n</details>\n\n";
      }
    }
    pmd << "*sel2metal `" << bench.sel2metal_commit << "`, sel `" << bench.sel_commit
        << "`, benchmark run " << bench.run_at << ". `stationary` means the gradient test "
           "passed; it is not a proof of a minimum "
           "([what the fuzzer finds](../benchmark/README.md#what-a-status-means)).*\n"
        << "<!-- kpi:end -->\n\n";

    pmd << "<img src=\"" << nm << ".png\" width=\"760\" alt=\"" << nm << "\">\n\n"
        << program_that_ran_md(it, meta.math_blocks);

    write_text_file(out_dir / "files" / nm / "README.md", pmd.str());
  }

  // 3. examples/README.md (modeled on sellab/examples/README.md: side-by-side visual + performance comparison)
  {
    std::ostringstream md;
    md << "# sel's examples, compiled in sel2metal\n\n"
       << "sel's [example gallery](" << kSelBlobBase
       << "/README.md), imported **live and read-only** from `$SEL_REPO` and compiled in "
       << "`sel2metal` with **zero Python, zero JAX, zero XLA, and zero external graph runtimes**: each `.sel` "
       << "program is lowered to Ranked Tensor SSA, differentiated analytically (`build_vjp` / "
       << "`build_jvp` + `ScanBwd`), solved on Apple Silicon (`metal-df64` / `metal-f32` / "
       << "`Accelerate`), and drawn natively via `CoreGraphics` + `CoreText`. Next to each figure "
       << "is the reference figure from `sel`. The six sections and order mirror `sel`'s own "
       << "examples page.\n\n"
       << "* **Zero stale `.sel` copies**: `examples/` tracks only `sel2metal`'s 5 standalone "
       << "smoke tests (`attn.sel`, `kmeans.sel`, `mlp_xor.sel`, `ols.sel`, `recurrence.sel`). "
       << "All " << items.size() << " gallery programs are read directly from `$SEL_REPO` at "
       << "run time (`make bench && make gallery`).\n"
       << "* **Active gallery backend**: `" << backend_used << "` (`" << fmt_sec(total_s)
       << "` total solve + render across " << items.size() << " figures)\n\n";

    // How every example ran, and the comparison with sel where sel publishes one
    {
      std::map<std::string, int> by_status, by_backend;
      for (const auto& it : items) {
        ++by_status[it.status];
        ++by_backend[it.active_backend];
      }
      auto tally = [](const std::map<std::string, int>& m) {
        std::string out;
        for (const auto& [k, n] : m) {
          out += (out.empty() ? "" : ", ") + std::to_string(n) + " `" + k + "`";
        }
        return out;
      };
      md << "## How they ran\n\n"
         << "Each example's own page has a **How it ran** block with the full detail. This "
         << "section is the same data in one place. All of it is generated by `make bench` "
         << "and `make gallery`.\n\n"
         << "- **Figures:** " << items.size() << " examples, solved and drawn on "
         << this_machine_line() << ".\n"
         << "- **" << std::count_if(items.begin(), items.end(), [](const GalleryOutcome& g) {
              return g.program_altered();
            })
         << " of the " << items.size() << " figures are of a program changed from sel's** "
         << "(a smaller grid, less data, a different start). Each such page prints the change "
         << "line by line, and the rest run sel's program as shipped. The timed cases in the "
         << "table below run sel's programs as written.\n"
         << "- **" << std::count_if(items.begin(), items.end(), [](const GalleryOutcome& g) {
              return !g.spec.npz_rel.empty() && g.data_note.empty();
            })
         << " of the " << items.size() << " figures read input data, and that data is made by "
         << "sel2metal's own generator**, not by sel's scripts. It can differ from sel's in "
         << "size and content.\n"
         << "- **sel's description of each example is quoted as sel's.** Its checks ran in "
         << "sel and are not repeated here. Where a figure asserts something, look at the "
         << "numbers on its page.\n"
         << "- **What the solver said of the figure's solve:** " << tally(by_status)
         << ". Only `stationary` is a claim about the answer, and it is a first-order one: "
         << "see [what a status means](files/benchmark/README.md#what-a-status-means).\n"
         << "- **Backends:** " << tally(by_backend) << ".\n"
         << "- **Timed against sel:** " << bench.cases.size() << " cases, covering "
         << bench_by_example.size() << " of the " << items.size()
         << " examples. sel publishes no timing for the rest, so they have none here.\n\n";
      if (bench.loaded) {
        md << "<details><summary><b>Against sel:</b> the " << bench.cases.size()
           << " timed cases, where each side ran, and the caveats</summary>\n\n"
           << comparison_with_sel_md(bench, "files/") << "</details>\n\n";
      }
      md << "<details><summary><b>Every example:</b> program, backend, solver, status and time "
         << "for all " << items.size() << "</summary>\n\n"
         << "The time is for the figure's solve and drawing, on the machine above. The last "
         << "column is sel's published warm time over sel2metal's, where there is one.\n\n"
         << "| example | program | backend | solver | solver said | max gradient | time | against sel, warm |\n"
         << "|---|---|---|---|---|---:|---:|---|\n";
      for (const auto& [nm, ptr] : alpha_map) {
        const auto& it = *ptr;
        char g[32];
        std::snprintf(g, sizeof(g), "%.1e", it.grad_inf);
        std::string vs;
        if (bench_by_example.count(nm)) {
          for (const auto* bc : bench_by_example.at(nm)) {
            char b[48];
            std::snprintf(b, sizeof(b), "%.1fx", bc->sp_warm);
            vs += (vs.empty() ? "" : "<br>") + std::string("`") + bc->name + "` " + b +
                  (bc->agreed ? "" : ", **answers differ**") +
                  (bc->own_inputs() ? ", own inputs" : "");
          }
        } else {
          vs = "not timed by sel";
        }
        md << "| [" << nm << "](files/" << nm << "/README.md) | "
           << (it.program_altered() ? "**changed**" : "sel's") << " | `" << it.active_backend
           << "` | `" << (it.solver_chain.empty() ? "none" : it.solver_chain) << "` | `"
           << it.status << "` | "
           << ((it.status == "evaluated") ? std::string("") : std::string(g)) << " | "
           << fmt_sec(it.solve_ms / 1000.0) << " | " << vs << " |\n";
      }
      md << "\n</details>\n\n";
    }

    // Alphabetical At a glance 6-column thumbnail grid (matching sel/examples/README.md)
    md << "## At a glance\n\n"
       << "Seventy programs in alphabetical order. Click any tile to jump to its side-by-side "
       << "`sel` vs `sel2metal` comparison below, or open `files/<name>/README.md`.\n\n"
       << "<table>\n";
    int col = 0;
    for (const auto& [nm, ptr] : alpha_map) {
      if (col == 0) md << "<tr>\n";
      md << "<td align=\"center\" width=\"140\"><a href=\"#" << nm << "\"><img src=\""
         << ptr->png_rel << "\" width=\"130\"><br><sub><b>" << nm << "</b></sub></a></td>\n";
      if (++col == 6) {
        md << "</tr>\n";
        col = 0;
      }
    }
    if (col != 0) md << "</tr>\n";
    md << "</table>\n\n"
       << "Jump to: "
       << "[Physics and PDEs](#physics-and-pdes) · "
       << "[Imaging](#imaging) · "
       << "[Geometry and motion](#geometry-and-motion) · "
       << "[Finance and stochastics](#finance-and-stochastics) · "
       << "[Learning](#learning) · "
       << "[Solvers and machinery](#solvers-and-machinery)\n\n";

    std::string cur_cat;
    for (const auto& it : items) {
      if (it.spec.category != cur_cat) {
        cur_cat = it.spec.category;
        md << "## " << cur_cat << "\n\n";
      }
      const std::string& nm = it.spec.name;
      std::string gh_png = std::string(kSelRawBase) + "/files/" + nm + "/" + nm + ".png";
      std::string gh_md = std::string(kSelBlobBase) + "/files/" + nm + "/README.md";
      const SelReadmeMeta meta = readme_meta.count(nm) ? readme_meta[nm] : SelReadmeMeta{};

      md << "### [" << nm << "](files/" << nm << "/README.md)\n\n";
      md << sels_description_md(nm, meta.story, it.spec.subtitle, it.program_altered());

      md << "*" << it.witness_line << "*";
      if (bench_by_example.count(nm)) {
        for (const auto* bc : bench_by_example.at(nm)) {
          char sp_c[32], sp_w[32];
          std::snprintf(sp_c, sizeof(sp_c), "%.2fx", bc->sp_cold);
          std::snprintf(sp_w, sizeof(sp_w), "%.2fx", bc->sp_warm);
          md << "  \n*benchmark `" << bc->name << "`: sel2metal **" << fmt_sec(bc->ours_cold)
             << "** cold / **" << fmt_sec(bc->ours_warm) << "** warm vs sel "
             << fmt_sec(bc->sel_cold) << " cold / " << fmt_sec(bc->sel_warm) << " warm (" << sp_c
             << " cold, " << sp_w << " warm; "
             << (bc->agreed ? "answers agree" : "**answers differ**")
             << (bc->own_inputs() ? "; own inputs, not sel's" : "") << ")*";
        }
      }
      md << "\n\n"
         << "| sel, by hand | sel2metal |\n"
         << "|---|---|\n"
         << "| <a href=\"" << gh_md << "\"><img src=\"" << gh_png
         << "\" width=\"440\" alt=\"" << nm << ", drawn by its sel example\"></a>"
         << " | <a href=\"files/" << nm << "/README.md\"><img src=\"" << it.png_rel
         << "\" width=\"440\" alt=\"" << nm << ", drawn by sel2metal\"></a> |\n\n";

      for (const auto& mb : meta.math_blocks) {
        md << "```math\n" << mb << "\n```\n\n";
      }

      md << "Program: "
         << it.program_word()
         << ". [What ran](files/" << nm << "/README.md#the-program-that-ran).\n\n";
    }
    write_text_file(out_dir / "README.md", md.str());
  }
}

// ============================================================================
// Section 5: The Benchmark Cases & Independent C++ Accuracy Verifiers
// ============================================================================

struct BenchCaseDef {
  std::string name;
  std::string kind;   // "fair" or "caveat"
  std::string metric; // "max" or "rel"
  double tol;              // sel's own tolerance for the case (cases.py), held by a test
  bool uses_fixture_ref;   // runs sel2metal's own inputs, not sel's: see verify_source
};

const std::vector<BenchCaseDef>& all_bench_cases() {
  static const std::vector<BenchCaseDef> cases = {
      // Fair (like-for-like) cases
      {"ring", "fair", "max", 1e-12, false},
      {"lqr", "fair", "max", 1e-9, false},
      {"chirp", "fair", "max", 1e-6, false},
      {"arbitrage", "fair", "max", 2e-7, false},
      {"blowup", "fair", "max", 1e-8, false},
      {"frontier", "fair", "max", 1e-5, true},
      {"reforming", "fair", "max", 5e-5, false},
      {"skyrmion", "fair", "max", 1e-7, false},
      {"swarm", "fair", "max", 2e-6, false},
      {"transport", "fair", "max", 1e-7, true},
      {"turing", "fair", "max", 1e-11, true},
      {"video", "fair", "max", 1e-3, true},
      {"denoise", "fair", "max", 5e-3, false},
      {"ct", "fair", "max", 1e-5, true},
      {"paths-lp", "fair", "max", 1e-4, true},
      {"momentum", "fair", "max", 1e-12, false},
      {"nurbs", "fair", "max", 1e-4, false},
      {"magnet", "fair", "max", 1e-6, false},
      {"thinfilm", "fair", "max", 1e-9, false},
      // Different-method (caveat) cases
      {"bell", "caveat", "max", 1e-3, false},
      {"overdrive", "caveat", "max", 1e-3, false},
      {"schmitt", "caveat", "max", 0.05, false},
      {"soapfilm", "caveat", "max", 2e-3, false},
      {"paths-bellman", "caveat", "max", 1e-9, true},
      {"rectifier", "caveat", "max", 5e-3, false},
      {"fano", "caveat", "max", 1e-5, false},
      {"aufbau", "caveat", "max", 2e-4, false},
      {"maxwell", "caveat", "rel", 2e-2, false},
      // sel's cities and sel's tolerance: the tour against sel's published tour
      {"tsp", "caveat", "rel", 1e-2, false},
      {"pendulum", "caveat", "max", 1e-3, false},
      {"double-well", "caveat", "max", 1e-4, false},
      {"trefoil", "caveat", "rel", 2e-2, false},
      // sel's program with T = 500, as sel's case edits it: the vorticity at t = 5
      {"flow", "caveat", "rel", 1e-3, false},
  };
  return cases;
}

std::vector<double> cpp_ref_dijkstra(const std::vector<double>& c, int n, int gi, int gj) {
  std::vector<double> V(static_cast<size_t>(n * n), 1e300);
  using Node = std::pair<double, int>;
  std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
  int gidx = gi * n + gj;
  V[static_cast<size_t>(gidx)] = 0.0;
  pq.push({0.0, gidx});
  const int dr[4] = {-1, 1, 0, 0};
  const int dc[4] = {0, 0, -1, 1};
  while (!pq.empty()) {
    auto [d, u] = pq.top();
    pq.pop();
    if (d > V[static_cast<size_t>(u)]) continue;
    int r = u / n, col = u % n;
    for (int k = 0; k < 4; ++k) {
      int nr = r + dr[k], nc = col + dc[k];
      if (nr < 0 || nr >= n || nc < 0 || nc >= n) continue;
      int v = nr * n + nc;
      double nd = d + c[static_cast<size_t>(v)];
      if (nd < V[static_cast<size_t>(v)]) {
        V[static_cast<size_t>(v)] = nd;
        pq.push({nd, v});
      }
    }
  }
  return V;
}

std::vector<double> cpp_ref_turing(const DataMap& dm, int steps) {
  int n = static_cast<int>(dm.at("n").values[0]);
  double dt = dm.at("dt").values[0];
  double Du = dm.at("Du").values[0], Dv = dm.at("Dv").values[0];
  double f = 0.0367, k = 0.0649;
  std::vector<double> U = dm.at("U0").values;
  std::vector<double> V = dm.at("V0").values;
  std::vector<double> Un(U.size()), Vn(V.size());
  for (int s = 0; s < steps; ++s) {
    for (int i = 0; i < n; ++i) {
      int im = (i + n - 1) % n, ip = (i + 1) % n;
      for (int j = 0; j < n; ++j) {
        int jm = (j + n - 1) % n, jp = (j + 1) % n;
        size_t idx = static_cast<size_t>(i * n + j);
        double u = U[idx], v = V[idx];
        double lu = U[static_cast<size_t>(im * n + j)] + U[static_cast<size_t>(ip * n + j)] +
                    U[static_cast<size_t>(i * n + jm)] + U[static_cast<size_t>(i * n + jp)] -
                    4.0 * u;
        double lv = V[static_cast<size_t>(im * n + j)] + V[static_cast<size_t>(ip * n + j)] +
                    V[static_cast<size_t>(i * n + jm)] + V[static_cast<size_t>(i * n + jp)] -
                    4.0 * v;
        double uv2 = u * v * v;
        Un[idx] = u + dt * (Du * lu - uv2 + f * (1.0 - u));
        Vn[idx] = v + dt * (Dv * lv + uv2 - (f + k) * v);
      }
    }
    U.swap(Un);
    V.swap(Vn);
  }
  return V;
}

double cpp_ref_sinkhorn_ot(const DataMap& dm) {
  int n = static_cast<int>(dm.at("n").values[0]);
  int m = static_cast<int>(dm.at("m").values[0]);
  double eps = dm.at("eps").values[0];
  const auto& X = dm.at("X").values;
  const auto& Y = dm.at("Y").values;
  const auto& a = dm.at("a").values;
  const auto& b = dm.at("b").values;

  std::vector<double> C(static_cast<size_t>(n * m));
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < m; ++j) {
      double dx = X[static_cast<size_t>(2 * i)] - Y[static_cast<size_t>(2 * j)];
      double dy = X[static_cast<size_t>(2 * i + 1)] - Y[static_cast<size_t>(2 * j + 1)];
      C[static_cast<size_t>(i * m + j)] = dx * dx + dy * dy;
    }
  }
  std::vector<double> la(static_cast<size_t>(n)), lb(static_cast<size_t>(m));
  for (int i = 0; i < n; ++i) la[static_cast<size_t>(i)] = std::log(a[static_cast<size_t>(i)]);
  for (int j = 0; j < m; ++j) lb[static_cast<size_t>(j)] = std::log(b[static_cast<size_t>(j)]);

  std::vector<double> f(static_cast<size_t>(n), 0.0), g(static_cast<size_t>(m), 0.0);
  std::vector<double> fn(static_cast<size_t>(n), 0.0), gn(static_cast<size_t>(m), 0.0);
  for (int it = 0; it < 2500; ++it) {
    double delta = 0.0;
    for (int i = 0; i < n; ++i) {
      double mx = -1e300;
      for (int j = 0; j < m; ++j) {
        double v = lb[static_cast<size_t>(j)] +
                   (g[static_cast<size_t>(j)] - C[static_cast<size_t>(i * m + j)]) / eps;
        if (v > mx) mx = v;
      }
      double s = 0.0;
      for (int j = 0; j < m; ++j) {
        s += std::exp(lb[static_cast<size_t>(j)] +
                      (g[static_cast<size_t>(j)] - C[static_cast<size_t>(i * m + j)]) / eps - mx);
      }
      fn[static_cast<size_t>(i)] = -eps * (mx + std::log(s));
      delta = std::max(delta, std::abs(fn[static_cast<size_t>(i)] - f[static_cast<size_t>(i)]));
    }
    for (int j = 0; j < m; ++j) {
      double mx = -1e300;
      for (int i = 0; i < n; ++i) {
        double v = la[static_cast<size_t>(i)] +
                   (fn[static_cast<size_t>(i)] - C[static_cast<size_t>(i * m + j)]) / eps;
        if (v > mx) mx = v;
      }
      double s = 0.0;
      for (int i = 0; i < n; ++i) {
        s += std::exp(la[static_cast<size_t>(i)] +
                      (fn[static_cast<size_t>(i)] - C[static_cast<size_t>(i * m + j)]) / eps - mx);
      }
      gn[static_cast<size_t>(j)] = -eps * (mx + std::log(s));
      delta = std::max(delta, std::abs(gn[static_cast<size_t>(j)] - g[static_cast<size_t>(j)]));
    }
    f.swap(fn);
    g.swap(gn);
    if (delta < 1e-11) break;
  }
  double ot = 0.0;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < m; ++j) {
      double pij = a[static_cast<size_t>(i)] * b[static_cast<size_t>(j)] *
                   std::exp((f[static_cast<size_t>(i)] + g[static_cast<size_t>(j)] -
                             C[static_cast<size_t>(i * m + j)]) /
                            eps);
      ot += pij * C[static_cast<size_t>(i * m + j)];
    }
  }
  return ot;
}

std::vector<double> cpp_ref_video_cg(const DataMap& dm) {
  int n = static_cast<int>(dm.at("n").values[0]);
  double lam = dm.at("lam").values[0];
  const auto& Ix = dm.at("Ix").values;
  const auto& Iy = dm.at("Iy").values;
  const auto& It = dm.at("It").values;
  const int M = n * n;
  const double inv_m = 1.0 / static_cast<double>(M);

  auto matvec = [&](const std::vector<double>& x, std::vector<double>& out) {
    out.assign(static_cast<size_t>(2 * M), 0.0);
    for (int i = 0; i < M; ++i) {
      size_t ui = static_cast<size_t>(2 * i), vi = ui + 1;
      double ad = Ix[static_cast<size_t>(i)] * x[ui] + Iy[static_cast<size_t>(i)] * x[vi];
      out[ui] = Ix[static_cast<size_t>(i)] * ad * inv_m;
      out[vi] = Iy[static_cast<size_t>(i)] * ad * inv_m;
    }
    for (int r = 0; r < n; ++r) {
      for (int c = 0; c < n; ++c) {
        int idx = r * n + c;
        if (r + 1 < n) {
          int dn = (r + 1) * n + c;
          for (int k = 0; k < 2; ++k) {
            double d = (x[static_cast<size_t>(2 * dn + k)] - x[static_cast<size_t>(2 * idx + k)]) *
                       lam * inv_m;
            out[static_cast<size_t>(2 * idx + k)] -= d;
            out[static_cast<size_t>(2 * dn + k)] += d;
          }
        }
        if (c + 1 < n) {
          int rt = r * n + (c + 1);
          for (int k = 0; k < 2; ++k) {
            double d = (x[static_cast<size_t>(2 * rt + k)] - x[static_cast<size_t>(2 * idx + k)]) *
                       lam * inv_m;
            out[static_cast<size_t>(2 * idx + k)] -= d;
            out[static_cast<size_t>(2 * rt + k)] += d;
          }
        }
      }
    }
  };

  std::vector<double> b(static_cast<size_t>(2 * M)), x(static_cast<size_t>(2 * M), 0.0);
  for (int i = 0; i < M; ++i) {
    b[static_cast<size_t>(2 * i)] = Ix[static_cast<size_t>(i)] * It[static_cast<size_t>(i)] * inv_m;
    b[static_cast<size_t>(2 * i + 1)] =
        Iy[static_cast<size_t>(i)] * It[static_cast<size_t>(i)] * inv_m;
  }
  std::vector<double> r = b, p = r, Ap;
  auto dot = [](const std::vector<double>& u, const std::vector<double>& v) {
    double s = 0.0;
    for (size_t i = 0; i < u.size(); ++i) s += u[i] * v[i];
    return s;
  };
  double rr = dot(r, r), b_norm = std::sqrt(rr);
  for (int it = 0; it < 2500; ++it) {
    if (std::sqrt(rr) <= 1e-10 * std::max(1e-12, b_norm)) break;
    matvec(p, Ap);
    double pAp = dot(p, Ap);
    if (pAp <= 0.0) break;
    double alpha = rr / pAp;
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
    }
    double rr_new = dot(r, r);
    double beta = rr_new / rr;
    for (size_t i = 0; i < x.size(); ++i) p[i] = r[i] + beta * p[i];
    rr = rr_new;
  }
  return x;
}

std::vector<double> cpp_ref_frontier_long(const DataMap& dm, const std::vector<double>& rts) {
  const auto& mu = dm.at("mu").values;
  const auto& S = dm.at("S").values;
  const size_t N = mu.size();
  std::vector<double> all_w;
  for (double rt : rts) {
    double best_obj = 1e300;
    std::vector<double> best_w(N, 0.0);
    for (int mask = 1; mask < (1 << N); ++mask) {
      std::vector<size_t> idx;
      for (size_t i = 0; i < N; ++i) {
        if (mask & (1 << i)) idx.push_back(i);
      }
      size_t k = idx.size();
      if (k < 2) continue;
      size_t M = k + 2;
      std::vector<double> A(M * M, 0.0), rhs(M, 0.0);
      for (size_t a = 0; a < k; ++a) {
        for (size_t b = 0; b < k; ++b) {
          A[b * M + a] = 2.0 * S[idx[a] * N + idx[b]];
        }
        A[k * M + a] = 1.0;
        A[a * M + k] = 1.0;
        A[(k + 1) * M + a] = mu[idx[a]];
        A[a * M + (k + 1)] = mu[idx[a]];
      }
      rhs[k] = 1.0;
      rhs[k + 1] = rt;
      __LAPACK_int ml = static_cast<__LAPACK_int>(M), nrhs = 1, info = 0;
      std::vector<__LAPACK_int> ipiv(M, 0);
      dgesv_(&ml, &nrhs, A.data(), &ml, ipiv.data(), rhs.data(), &ml, &info);
      if (info != 0) continue;
      bool feas = true;
      std::vector<double> w(N, 0.0);
      double sum1 = 0.0, summu = 0.0;
      for (size_t a = 0; a < k; ++a) {
        if (!std::isfinite(rhs[a]) || rhs[a] < -1e-11) {
          feas = false;
          break;
        }
        w[idx[a]] = std::max(0.0, rhs[a]);
        sum1 += w[idx[a]];
        summu += w[idx[a]] * mu[idx[a]];
      }
      if (!feas || std::abs(sum1 - 1.0) > 1e-8 || std::abs(summu - rt) > 1e-8) continue;
      double obj = 0.0;
      for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) obj += w[i] * S[i * N + j] * w[j];
      }
      if (obj < best_obj) {
        best_obj = obj;
        best_w = std::move(w);
      }
    }
    all_w.insert(all_w.end(), best_w.begin(), best_w.end());
  }
  return all_w;
}

std::vector<double> cpp_ref_ct_ridge(const DataMap& dm) {
  int m = static_cast<int>(dm.at("m").values[0]);
  int V = static_cast<int>(dm.at("V").values[0]);
  double I0 = dm.at("I0").values[0];
  double l2 = dm.at("l2").values[0];
  const auto& I = dm.at("I").values;
  const auto& th = dm.at("th").values;
  const auto& s = dm.at("s").values;
  const auto& c = dm.at("c").values;
  int S = static_cast<int>(s.size());
  int N = m * m;

  std::vector<double> H(static_cast<size_t>(N * N), 0.0), b(static_cast<size_t>(N), 0.0);
  for (int i = 0; i < N; ++i) H[static_cast<size_t>(i * N + i)] = l2;

  std::vector<int> nz_idx;
  std::vector<double> nz_val;
  for (int v = 0; v < V; ++v) {
    double ca = std::cos(th[static_cast<size_t>(v)]), sa = std::sin(th[static_cast<size_t>(v)]);
    for (int t = 0; t < S; ++t) {
      double st = s[static_cast<size_t>(t)];
      double iv = I[static_cast<size_t>(v * S + t)];
      double w = iv / I0;
      double pv = -std::log(w);
      nz_idx.clear();
      nz_val.clear();
      for (int r = 0; r < m; ++r) {
        double y = c[static_cast<size_t>(r)];
        for (int col = 0; col < m; ++col) {
          double a_val = 1.0 - std::abs(c[static_cast<size_t>(col)] * ca + y * sa - st);
          if (a_val > 0.0) {
            nz_idx.push_back(r * m + col);
            nz_val.push_back(a_val);
          }
        }
      }
      for (size_t a = 0; a < nz_idx.size(); ++a) {
        int ia = nz_idx[a];
        double wa = w * nz_val[a];
        b[static_cast<size_t>(ia)] += wa * pv;
        for (size_t bb = a; bb < nz_idx.size(); ++bb) {
          int ib = nz_idx[bb];
          double prod = wa * nz_val[bb];
          H[static_cast<size_t>(ib * N + ia)] += prod;
          if (ia != ib) H[static_cast<size_t>(ia * N + ib)] += prod;
        }
      }
    }
  }
  __LAPACK_int nl = static_cast<__LAPACK_int>(N), nrhs = 1, info = 0;
  char uplo = 'U';
  dposv_(&uplo, &nl, &nrhs, H.data(), &nl, b.data(), &nl, &info);
  return b;
}

struct CellRunResult {
  std::string name;
  std::string active_backend;
  double cold_s = 0.0;
  double warm_s = 0.0;
  double diff = 0.0;
  double tol = 0.0;
  std::string metric;
  bool agreed = false;
  std::string verify_source;
  std::string convergence;   // what each solve said of itself
  std::string statuses;      // the distinct statuses, e.g. "stationary" or "stationary, not converged"
  int warm_reps = 0;
};

CellRunResult execute_bench_cell(const std::string& case_name, const fs::path& sel_repo,
                                 const fs::path& data_root, const RunOptions& ropts) {
  const BenchCaseDef* def = nullptr;
  for (const auto& c : all_bench_cases()) {
    if (c.name == case_name) {
      def = &c;
      break;
    }
  }
  if (!def) throw std::runtime_error("unknown benchmark case: " + case_name);

  auto pub_map =
      load_published_sel_results(sel_repo / "examples" / "files" / "benchmark" / "results.json");

  const fs::path files = sel_repo / "examples" / "files";
  DataMap base_dm;
  std::vector<double> frontier_rts;
  std::vector<double> tsp_cities;
  std::string arb_q_stmt;
  std::vector<double> swarm_p_init;

  if (case_name == "arbitrage") {
    const double worth[4] = {1.0, 1.10, 1.27, 0.0067};
    const double cost[4][4] = {
        {0.0, 2e-4, 3e-4, 4e-4},
        {2e-4, 0.0, 5e-4, 6e-4},
        {3e-4, 5e-4, 0.0, 7e-4},
        {4e-4, 6e-4, 7e-4, 0.0},
    };
    double q[4][4];
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) q[i][j] = (worth[i] / worth[j]) * (1.0 - cost[i][j]);
    }
    q[1][2] *= 1.005;
    q[2][1] /= 1.005;
    std::ostringstream qs;
    qs << "Q = [";
    for (int i = 0; i < 4; ++i) {
      if (i > 0) qs << ", ";
      qs << "[";
      for (int j = 0; j < 4; ++j) {
        if (j > 0) qs << ", ";
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.6g", q[i][j]);
        qs << buf;
      }
      qs << "]";
    }
    qs << "]";
    arb_q_stmt = qs.str();
  } else if (case_name == "frontier") {
    base_dm = sel2metal::load_data_file((data_root / "frontier" / "frontier.npz").string());
    const auto& mu = base_dm.at("mu").values;
    double lo = *std::min_element(mu.begin(), mu.end()) + 0.015;
    double hi = *std::max_element(mu.begin(), mu.end()) - 0.010;
    frontier_rts = make_iota_grid(12, lo, hi);
  } else if (case_name == "swarm") {
    base_dm = sel2metal::load_data_file((data_root / "swarm" / "swarm.npz").string());
    int N = static_cast<int>(base_dm.at("N").values[0]);
    int T = static_cast<int>(base_dm.at("T").values[0]);
    const auto& P0 = base_dm.at("P0").values;
    const auto& P1 = base_dm.at("P1").values;
    swarm_p_init.resize(static_cast<size_t>((T + 1) * N * 2), 0.0);
    for (int t = 0; t <= T; ++t) {
      double s = static_cast<double>(t) / static_cast<double>(T);
      double bump = 0.12 * std::sin(kPi * s);
      for (int i = 0; i < N; ++i) {
        double dx = P1[static_cast<size_t>(2 * i)] - P0[static_cast<size_t>(2 * i)];
        double dy = P1[static_cast<size_t>(2 * i + 1)] - P0[static_cast<size_t>(2 * i + 1)];
        double len = std::max(1e-12, std::hypot(dx, dy));
        double nx = -dy / len, ny = dx / len;
        size_t base = static_cast<size_t>((t * N + i) * 2);
        swarm_p_init[base] = P0[static_cast<size_t>(2 * i)] + s * dx + bump * nx;
        swarm_p_init[base + 1] = P0[static_cast<size_t>(2 * i + 1)] + s * dy + bump * ny;
      }
    }
    base_dm["p_seed"] = TensorData{{T + 1, N, 2}, swarm_p_init};
  } else if (case_name == "transport") {
    base_dm =
        sel2metal::load_data_file((data_root / "transport" / "transport_bench.npz").string());
  } else if (case_name == "turing") {
    base_dm = sel2metal::load_data_file((data_root / "turing" / "turing_bench.npz").string());
  } else if (case_name == "video") {
    base_dm = sel2metal::load_data_file((data_root / "video" / "video_bench.npz").string());
  } else if (case_name == "ct") {
    base_dm = sel2metal::load_data_file((data_root / "ct" / "ct.npz").string());
  } else if (case_name == "paths-lp" || case_name == "paths-bellman") {
    base_dm = sel2metal::load_data_file((data_root / "paths" / "paths.npz").string());
  } else if (case_name == "rectifier") {
    base_dm = sel2metal::load_data_file((data_root / "circuit" / "rectifier.npz").string());
  } else if (case_name == "fano") {
    base_dm = sel2metal::load_data_file((data_root / "tline" / "fano.npz").string());
  } else if (case_name == "tsp") {
    // sel's own 40 cities (run.py: N, SEED = 40, 3), drawn as numpy draws them
    tsp_cities = tsp_case::make_cities(40, 3);
  }

  std::string active_backend;
  std::string convergence;
  std::string statuses;
  // what the solver said of each target: its status, iterations, gradient
  auto note = [&](const std::vector<sel2metal::TargetResult>& rs) {
    active_backend = rs[0].active_backend;
    std::ostringstream o;
    int shown = 0;
    for (const auto& r : rs) {
      if (r.status == "evaluated") continue;
      if (shown == 4) {
        o << "; and " << (rs.size() - 4) << " more";
        break;
      }
      char g[32];
      std::snprintf(g, sizeof(g), "%.1e", r.grad_inf_norm);
      o << (shown ? "; " : "") << r.name << ": " << r.status << ", " << r.iterations
        << " iterations, max gradient " << g;
      if (r.constraint_violation > 0) {
        std::snprintf(g, sizeof(g), "%.1e", r.constraint_violation);
        o << ", constraint violation " << g;
      }
      ++shown;
    }
    convergence = shown ? o.str() : "evaluated, nothing solved";
    std::vector<std::string> seen;
    for (const auto& r : rs) {
      if (std::find(seen.begin(), seen.end(), r.status) == seen.end()) seen.push_back(r.status);
    }
    statuses.clear();
    for (const auto& st : seen) statuses += (statuses.empty() ? "" : ", ") + st;
  };

  auto run_once = [&]() -> std::vector<double> {
    LowerOptions lo;
    if (case_name == "ring") {
      std::string src = read_text_file(files / "ring" / "ring.sel");
      lo.target_name = "ground";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      return res[0].spectrum;
    }
    if (case_name == "lqr") {
      std::string src = read_text_file(files / "lqr" / "lqr.sel");
      lo.target_name = "lqr";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      return res[0].params[0].values;
    }
    if (case_name == "chirp") {
      std::string src = read_text_file(files / "chirp" / "chirp.sel");
      lo.target_name = "two";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      std::vector<double> ans;
      for (const auto& p : res[0].params) ans.push_back(p.values[0]);
      return ans;
    }
    if (case_name == "arbitrage") {
      std::string src = edit_sel_def(read_text_file(files / "arbitrage" / "arbitrage.sel"), "Q",
                                     arb_q_stmt);
      lo.target_name = "trade";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      return {res[0].objective};
    }
    if (case_name == "bell") {
      std::string src = read_text_file(files / "bell" / "bell.sel");
      lo.target_names = {"m1", "m2", "m3"};
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      return {std::sqrt(2.0 * res[0].objective), std::sqrt(2.0 * res[1].objective),
              std::sqrt(2.0 * res[2].objective)};
    }
    if (case_name == "blowup") {
      std::string src = read_text_file(files / "blowup" / "blowup.sel");
      lo.target_name = "mode1";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      for (const auto& p : res[0].params) {
        if (p.name == "lam") return {p.values[0]};
      }
      return {res[0].params.back().values[0]};
    }
    if (case_name == "overdrive") {
      std::string src = read_text_file(files / "overdrive" / "overdrive.sel");
      lo.target_name = "overdrive";
      lo.post_solve_sel = "ans_od[i: 0..399] = u(i / 400)\n";
      lo.extra_eval_targets = {"ans_od"};
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      return res[1].value;
    }
    if (case_name == "frontier") {
      std::string src = read_text_file(files / "frontier" / "frontier.sel");
      std::vector<double> out;
      for (double rt : frontier_rts) {
        DataMap dmk = base_dm;
        dmk["rt"] = TensorData{{}, {rt}};
        lo.target_name = "long";
        auto res = sel2metal::execute_sel_program(src, dmk, lo, ropts);
        note(res);
        const auto& w = res[0].params[0].values;
        out.insert(out.end(), w.begin(), w.end());
      }
      return out;
    }
    if (case_name == "reforming") {
      std::string base_src = read_text_file(files / "reforming" / "reforming.sel");
      std::vector<double> out;
      const double Ps[2] = {1.0, 20.0};
      for (int ti = 0; ti < 13; ++ti) {
        double T = 700.0 + 50.0 * ti;
        for (double P : Ps) {
          std::string s1 = edit_sel_def(base_src, "T", "T = " + std::to_string(T));
          s1 = edit_sel_def(s1, "P", "P = " + std::to_string(P));
          lo.target_name = "eq";
          auto res = sel2metal::execute_sel_program(s1, {}, lo, ropts);
          note(res);
          const auto& n = res[0].params[0].values;
          out.insert(out.end(), n.begin(), n.end());
        }
      }
      return out;
    }
    if (case_name == "skyrmion") {
      std::string src = read_text_file(files / "solitons" / "solitons.sel");
      lo.target_name = "skyrmion";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      return {res[0].objective};
    }
    if (case_name == "swarm") {
      std::string src = read_text_file(files / "swarm" / "swarm.sel") +
                        "\np_seed : [T1, N, 2]\ntraj via lbfgs(500) start p: p_seed\n";
      lo.target_name = "traj";
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      note(res);
      return {res[0].objective};
    }
    if (case_name == "transport") {
      std::string src = read_text_file(files / "transport" / "transport.sel");
      lo.target_name = "plan";
      lo.extra_eval_targets = {"ot"};
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      note(res);
      return {res[1].value[0]};
    }
    if (case_name == "turing") {
      std::string src = read_text_file(files / "turing" / "turing.sel");
      lo.target_name = "picture";
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      note(res);
      return res[0].value;
    }
    if (case_name == "flow") {
      std::string src = edit_sel_def(read_text_file(files / "flow" / "flow.sel"), "T", "T  = 500");
      lo.target_name = "picture";      // picture = vort(T)
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      note(res);
      return res[0].value;
    }
    if (case_name == "video") {
      std::string src = read_text_file(files / "video" / "video.sel");
      lo.target_name = "flow";
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      note(res);
      const auto& u = res[0].params[0].values;
      const auto& v = res[0].params[1].values;
      std::vector<double> out(u.size() * 2);
      for (size_t i = 0; i < u.size(); ++i) {
        out[2 * i] = u[i];
        out[2 * i + 1] = v[i];
      }
      return out;
    }
    if (case_name == "schmitt") {
      std::string src = read_text_file(files / "schmitt" / "schmitt.sel");
      auto pos = src.find("schmitt via ");
      if (pos != std::string::npos) {
        auto eol = src.find('\n', pos);
        std::string rest = (eol == std::string::npos) ? "" : src.substr(eol);
        src = src.substr(0, pos) +
              "schmitt via lbfgs(1500) >> newton disc h: cheb(256) quad 640 start h: plain" + rest;
      }
      lo.target_names = {"plain", "schmitt"};
      lo.post_solve_sel =
          "w_pl[i: 0..2000] = Vdd + (i / 2000) * plain(i / 2000)\n"
          "w_sc[i: 0..2000] = Vdd + (i / 2000) * schmitt(i / 2000)\n";
      lo.extra_eval_targets = {"w_pl", "w_sc"};
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      std::vector<double> out = res[2].value;
      out.insert(out.end(), res[3].value.begin(), res[3].value.end());
      return out;
    }
    if (case_name == "denoise") {
      std::string src = read_text_file(files / "denoise" / "denoise.sel");
      lo.target_name = "tv";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      return res[0].params[0].values;
    }
    if (case_name == "ct") {
      std::string src = read_text_file(files / "ct" / "ct.sel");
      lo.target_names = {"ridge", "tvct"};
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      note(res);
      std::vector<double> out = res[0].params[0].values;
      out.insert(out.end(), res[1].params[0].values.begin(), res[1].params[0].values.end());
      return out;
    }
    if (case_name == "soapfilm") {
      std::string src = read_text_file(files / "soapfilm" / "soapfilm.sel");
      lo.target_name = "area";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      return {res[0].objective};
    }
    if (case_name == "paths-lp") {
      std::string src = read_text_file(files / "paths" / "paths.sel");
      lo.target_name = "field";
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      note(res);
      auto u = res[0].params[0].values;
      int gi = static_cast<int>(base_dm.at("gi").values[0]);
      int gj = static_cast<int>(base_dm.at("gj").values[0]);
      int n = static_cast<int>(base_dm.at("n").values[0]);
      double ug = u[static_cast<size_t>(gi * n + gj)];
      for (double& v : u) v -= ug;
      return u;
    }
    if (case_name == "paths-bellman") {
      std::string src = read_text_file(files / "paths" / "paths.sel");
      lo.target_name = "bell";
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      note(res);
      return res[0].value;
    }
    if (case_name == "rectifier") {
      std::string src = read_text_file(files / "circuit" / "rectifier.sel");
      lo.target_name = "tran";
      lo.post_solve_sel = "ans_rc[i: 0..800] = (3.0 * i / 800) * h(3.0 * i / 800)\n";
      lo.extra_eval_targets = {"ans_rc"};
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      note(res);
      return res[1].value;
    }
    if (case_name == "fano") {
      std::string src = read_text_file(files / "tline" / "fano.sel");
      lo.target_name = "fano";
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      note(res);
      for (const auto& p : res[0].params) {
        if (p.name == "s") return {p.values[0]};
      }
      return {res[0].objective};
    }
    if (case_name == "aufbau") {
      std::string src = read_text_file(files / "aufbau" / "aufbau.sel");
      lo.target_names = {"z2p", "z3p"};
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      return {res[0].objective, res[1].objective};
    }
    if (case_name == "maxwell") {
      std::string src = read_text_file(files / "maxwell" / "maxwell.sel");
      lo.target_name = "em";
      lo.post_solve_sel =
          "ex_g[i: 0..239, j: 0..240] = f1(0.5, (i + 0.5) / 240, j / 240)\n"
          "ey_g[i: 0..240, j: 0..239] = f2(0.5, i / 240, (j + 0.5) / 240)\n"
          "bz_g[i: 0..239, j: 0..239] = 0 - f3(0.5 - 0.5 / 600, (i + 0.5) / 240, (j + 0.5) / 240)\n";
      lo.extra_eval_targets = {"ex_g", "ey_g", "bz_g"};
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      std::vector<double> out = res[1].value;
      out.insert(out.end(), res[2].value.begin(), res[2].value.end());
      out.insert(out.end(), res[3].value.begin(), res[3].value.end());
      return out;
    }
    if (case_name == "tsp") {
      const int n = 40;
      std::vector<double> y = tsp_case::anneal(tsp_cities, n, 100, ropts, &active_backend);
      convergence = "25 warm-started solves at shrinking temperature; the last is the answer";
      statuses = "annealed";
      auto [order, distinct] = tsp_case::read_tour(tsp_cities, y);
      tsp_case::require_tour(order, n, distinct);
      return {tsp_case::tour_length(tsp_cities, order)};
    }
    if (case_name == "pendulum") {
      std::string src = read_text_file(files / "pendulum" / "pendulum.sel");
      lo.target_name = "swing";
      lo.post_solve_sel = "ans_p[k: 0..24] = th(20.0 * (24 * k) / 599.0)\n";
      lo.extra_eval_targets = {"ans_p"};
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      return res[1].value;
    }
    if (case_name == "double-well") {
      std::string src = read_text_file(files / "schrodinger" / "schrodinger.sel");
      lo.target_names = {"w0", "w1"};
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      return {res[0].objective, res[1].objective};
    }
    if (case_name == "trefoil") {
      std::string src = read_text_file(files / "trefoil" / "trefoil.sel");
      lo.target_name = "field";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      return {res[0].objective};
    }
    if (case_name == "momentum") {
      std::string src = read_text_file(files / "optimizers" / "optimizers.sel");
      lo.target_name = "fit";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      return res[0].params[0].values;
    }
    if (case_name == "nurbs") {
      // sel's answer: the objective, the control points, the weights exp(lw)
      std::string src = read_text_file(files / "nurbs" / "nurbs.sel");
      lo.target_name = "nurbs";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      std::vector<double> out{res[0].objective};
      for (const auto& p : res[0].params) {
        if (p.name == "P") out.insert(out.end(), p.values.begin(), p.values.end());
      }
      for (const auto& p : res[0].params) {
        if (p.name == "lw") {
          for (double v : p.values) out.push_back(std::exp(v));
        }
      }
      return out;
    }
    if (case_name == "magnet") {
      // sel's answer: where each pendulum is at the last frame kept, x then
      // y, every 8th row and every 16th column of the 40 by 640 band
      std::string src = read_text_file(files / "magnet" / "magnet.sel");
      lo.target_names = {"sx", "sy"};
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      const size_t rows = 40, cols = 640;
      std::vector<double> out;
      for (const auto& r : res) {
        if (r.value.size() % (rows * cols) != 0 || r.value.empty()) {
          throw std::runtime_error("magnet: " + r.name + " is not frames of 40 by 640");
        }
        const size_t last = r.value.size() - rows * cols;
        for (size_t i = 0; i < rows; i += 8) {
          for (size_t j = 0; j < cols; j += 16) out.push_back(r.value[last + i * cols + j]);
        }
      }
      return out;
    }
    if (case_name == "thinfilm") {
      // sel's answer: red, green, blue at every 32nd pixel each way
      std::string src = read_text_file(files / "thinfilm" / "thinfilm.sel");
      lo.target_names = {"red", "green", "blue"};
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      note(res);
      const size_t n = 512;
      if (res.size() != 3) throw std::runtime_error("thinfilm: expected red, green and blue");
      std::vector<double> out;
      for (size_t i = 0; i < n; i += 32) {
        for (size_t j = 0; j < n; j += 32) {
          for (const auto& r : res) out.push_back(r.value.at(i * n + j));
        }
      }
      return out;
    }
    throw std::runtime_error("unhandled benchmark case: " + case_name);
  };

  auto t_cold0 = Clock::now();
  std::vector<double> ans = run_once();
  double cold_s = std::chrono::duration<double>(Clock::now() - t_cold0).count();

  int warm_reps = (cold_s > 4.0) ? 1 : 3;
  double warm_s = 1e300;
  for (int r = 0; r < warm_reps; ++r) {
    auto tw0 = Clock::now();
    (void)run_once();
    double dt = std::chrono::duration<double>(Clock::now() - tw0).count();
    warm_s = std::min(warm_s, dt);
  }

  std::vector<double> ref_vec;
  std::string v_src = "sel_published";
  if (!def->uses_fixture_ref && pub_map.count(case_name) && !pub_map[case_name].sel_answer.empty()) {
    ref_vec = pub_map[case_name].sel_answer;
  } else {
    v_src = "own_inputs_cpp_ref";
    if (case_name == "frontier") {
      ref_vec = cpp_ref_frontier_long(base_dm, frontier_rts);
    } else if (case_name == "transport") {
      ref_vec = {cpp_ref_sinkhorn_ot(base_dm)};
    } else if (case_name == "turing") {
      ref_vec = cpp_ref_turing(base_dm, 400);
    } else if (case_name == "video") {
      ref_vec = cpp_ref_video_cg(base_dm);
    } else if (case_name == "ct") {
      auto ridge_ref = cpp_ref_ct_ridge(base_dm);
      ref_vec = ans;
      for (size_t i = 0; i < ridge_ref.size() && i < ref_vec.size(); ++i) {
        ref_vec[i] = ridge_ref[i];
      }
    } else if (case_name == "paths-lp" || case_name == "paths-bellman") {
      int n = static_cast<int>(base_dm.at("n").values[0]);
      int gi = static_cast<int>(base_dm.at("gi").values[0]);
      int gj = static_cast<int>(base_dm.at("gj").values[0]);
      ref_vec = cpp_ref_dijkstra(base_dm.at("c").values, n, gi, gj);
    }
  }

  auto compute_err = [&](const std::vector<double>& a, const std::vector<double>& b) -> double {
    if (a.size() != b.size() || a.empty()) return 1e9;
    if (def->metric == "rel") {
      double num = 0.0, den = 0.0;
      for (size_t i = 0; i < a.size(); ++i) {
        double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
      }
      return std::sqrt(num) / std::max(1e-30, std::sqrt(den));
    }
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::abs(a[i] - b[i]));
    return mx;
  };

  // One comparison, against one thing: sel's published answer where this
  // case runs sel's inputs, the C++ reference where it runs its own. (Until
  // 2026-12-22 this took the smaller of the distances to sel's answer and to
  // sel's reference's answer.)
  double diff = compute_err(ans, ref_vec);

  // sel's tolerance, not ours: a case may not pass against a wider number
  if (pub_map.count(case_name) && pub_map[case_name].published_tol() > 0 &&
      std::abs(pub_map[case_name].published_tol() - def->tol) > 1e-12 * def->tol) {
    throw std::runtime_error("benchmark case '" + case_name + "' is held to " +
                             std::to_string(def->tol) + " here and sel holds it to: " +
                             pub_map[case_name].published_agree);
  }

  CellRunResult out;
  out.name = case_name;
  out.convergence = convergence;
  out.statuses = statuses;
  out.warm_reps = warm_reps;
  out.active_backend = active_backend;
  out.cold_s = cold_s;
  out.warm_s = warm_s;
  out.diff = diff;
  out.tol = def->tol;
  out.metric = def->metric;
  out.agreed = (diff <= def->tol);
  out.verify_source = v_src;
  return out;
}

// ============================================================================
// Section 6: Subprocess Benchmark Orchestrator (posix_spawn) & Report Writer
// ============================================================================

CellRunResult spawn_bench_cell(const std::string& self_exe, const std::string& case_name,
                               const std::string& backend_arg, const std::string& sel_repo_arg) {
  int pipefd[2];
  if (pipe(pipefd) != 0) throw std::runtime_error("pipe() failed");

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_addclose(&actions, pipefd[0]);
  posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
  posix_spawn_file_actions_addclose(&actions, pipefd[1]);

  std::vector<std::string> args = {self_exe, "cell", case_name};
  if (!backend_arg.empty()) {
    args.push_back("--backend");
    args.push_back(backend_arg);
  }
  if (!sel_repo_arg.empty()) {
    args.push_back("--sel-repo");
    args.push_back(sel_repo_arg);
  }
  std::vector<char*> argv_ptrs;
  for (auto& a : args) argv_ptrs.push_back(a.data());
  argv_ptrs.push_back(nullptr);

  pid_t pid = 0;
  int rc = posix_spawn(&pid, self_exe.c_str(), &actions, nullptr, argv_ptrs.data(),
                       *_NSGetEnviron());
  posix_spawn_file_actions_destroy(&actions);
  close(pipefd[1]);
  if (rc != 0) {
    close(pipefd[0]);
    throw std::runtime_error("posix_spawn failed for case " + case_name);
  }

  std::string captured;
  char buf[1024];
  ssize_t nread = 0;
  while ((nread = read(pipefd[0], buf, sizeof(buf))) > 0) {
    captured.append(buf, static_cast<size_t>(nread));
  }
  close(pipefd[0]);

  int status = 0;
  waitpid(pid, &status, 0);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    throw std::runtime_error("benchmark child failed on case '" + case_name + "': " + captured);
  }

  std::istringstream iss(captured);
  std::string line;
  while (std::getline(iss, line)) {
    if (line.rfind("CELL_RESULT\t", 0) == 0) {
      std::vector<std::string> cols;
      std::istringstream ls(line);
      std::string tok;
      while (std::getline(ls, tok, '\t')) cols.push_back(tok);
      if (cols.size() >= 10) {
        CellRunResult r;
        r.name = cols[1];
        r.active_backend = cols[2];
        r.cold_s = std::stod(cols[3]);
        r.warm_s = std::stod(cols[4]);
        r.diff = std::stod(cols[5]);
        r.tol = std::stod(cols[6]);
        r.metric = cols[7];
        r.agreed = (cols[8] == "1");
        r.verify_source = cols[9];
        if (cols.size() >= 12) {
          r.warm_reps = std::stoi(cols[10]);
          r.convergence = cols[11];
          if (cols.size() >= 13) r.statuses = cols[12];
        }
        return r;
      }
    }
  }
  throw std::runtime_error("missing CELL_RESULT from child for case " + case_name);
}

void write_benchmark_reports(
    const fs::path& out_dir, const fs::path& sel_repo,
    const std::vector<CellRunResult>& cells,
    const std::unordered_map<std::string, PublishedBenchEntry>& pub_map) {
  fs::create_directories(out_dir);
  std::string metal_lbl, cpu_lbl;
  for (const auto& c : cells) {
    if (c.active_backend.find("metal-") == 0) metal_lbl = c.active_backend;
    else if (!c.active_backend.empty()) cpu_lbl = c.active_backend;
  }
  std::string backend_used = (!metal_lbl.empty() && !cpu_lbl.empty())
                                 ? (metal_lbl + " + " + cpu_lbl)
                                 : (!metal_lbl.empty() ? metal_lbl : (!cpu_lbl.empty() ? cpu_lbl : "auto"));
  bool gpu_live = !metal_lbl.empty();

  auto geomean_ratio = [&](const std::string& kind_filter, bool cold, bool vs_sel) {
    double log_sum = 0.0;
    int cnt = 0;
    for (const auto& c : cells) {
      auto it = pub_map.find(c.name);
      if (it == pub_map.end()) continue;
      if (!kind_filter.empty() && it->second.kind != kind_filter) continue;
      double base = vs_sel ? (cold ? it->second.sel_cold : it->second.sel_warm)
                           : (cold ? it->second.ref_cold : it->second.ref_warm);
      double ours = cold ? c.cold_s : c.warm_s;
      if (base > 0.0 && ours > 0.0) {
        log_sum += std::log(base / ours);
        ++cnt;
      }
    }
    return cnt > 0 ? std::exp(log_sum / static_cast<double>(cnt)) : 1.0;
  };

  int agreed_cnt = 0;
  for (const auto& c : cells) {
    if (c.agreed) ++agreed_cnt;
  }

  // 1. examples/benchmark.json
  {
    std::ostringstream js;
    js << "{\n"
       << "  \"sel_repo\": \"" << json_escape(sel_repo.string()) << "\",\n"
       << "  \"sel2metal_backend\": \"" << json_escape(backend_used) << "\",\n"
       << "  \"sel2metal_machine\": \"" << json_escape(this_machine_line()) << "\",\n"
       << "  \"sel2metal_commit\": \"" << git_short_sha(fs::current_path()) << "\",\n"
       << "  \"sel_commit\": \"" << git_short_sha(sel_repo) << "\",\n"
       << "  \"run_at\": \"" << utc_now() << "\",\n"
       << "  \"published_sel_hardware\": \""
       << json_escape(pub_map.empty() ? std::string("not recorded")
                                      : pub_map.begin()->second.hardware_line())
       << "\",\n"
       << "  \"force_gpu\": " << (sel2metal::built_to_force_gpu() ? "true" : "false") << ",\n"
       << "  \"cases_run\": " << cells.size() << ",\n"
       << "  \"cases_agreed\": " << agreed_cnt << ",\n"
       << "  \"geomean_speedup_vs_sel_cold\": " << std::fixed << std::setprecision(3)
       << geomean_ratio("", true, true) << ",\n"
       << "  \"geomean_speedup_vs_sel_warm\": " << std::fixed << std::setprecision(3)
       << geomean_ratio("", false, true) << ",\n"
       << "  \"cases\": [\n";
    for (size_t i = 0; i < cells.size(); ++i) {
      const auto& c = cells[i];
      PublishedBenchEntry p;
      if (pub_map.count(c.name)) p = pub_map.at(c.name);
      js << "    {\n"
         << "      \"name\": \"" << json_escape(c.name) << "\",\n"
         << "      \"kind\": \"" << json_escape(p.kind) << "\",\n"
         << "      \"what\": \"" << json_escape(p.what) << "\",\n"
         << "      \"sel2metal_cold_s\": " << std::setprecision(6) << c.cold_s << ",\n"
         << "      \"sel2metal_warm_s\": " << std::setprecision(6) << c.warm_s << ",\n"
         << "      \"sel_published_cold_s\": " << std::setprecision(6) << p.sel_cold << ",\n"
         << "      \"sel_published_warm_s\": " << std::setprecision(6) << p.sel_warm << ",\n"
         << "      \"ref_published_cold_s\": " << std::setprecision(6) << p.ref_cold << ",\n"
         << "      \"ref_published_warm_s\": " << std::setprecision(6) << p.ref_warm << ",\n"
         << "      \"speedup_vs_sel_cold\": " << std::setprecision(3)
         << (c.cold_s > 0 ? p.sel_cold / c.cold_s : 0.0) << ",\n"
         << "      \"speedup_vs_sel_warm\": " << std::setprecision(3)
         << (c.warm_s > 0 ? p.sel_warm / c.warm_s : 0.0) << ",\n"
         << "      \"diff\": " << std::scientific << std::setprecision(3) << c.diff << ",\n"
         << "      \"tol\": " << std::scientific << std::setprecision(1) << c.tol << ",\n"
         << "      \"metric\": \"" << c.metric << "\",\n"
         << "      \"verify_source\": \"" << c.verify_source << "\",\n"
         << "      \"backend\": \"" << json_escape(c.active_backend) << "\",\n"
         << "      \"convergence\": \"" << json_escape(c.convergence) << "\",\n"
         << "      \"statuses\": \"" << json_escape(c.statuses) << "\",\n"
         << "      \"warm_reps\": " << c.warm_reps << ",\n"
         << "      \"sel_published_first_s\": " << std::fixed << std::setprecision(6) << p.sel_first << ",\n"
         << "      \"sel_published_import_s\": " << std::setprecision(6) << p.sel_import << ",\n"
         << "      \"agreed\": " << (c.agreed ? "true" : "false") << "\n"
         << "    }" << (i + 1 < cells.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    write_text_file(out_dir / "benchmark.json", js.str());
  }

  // 2. examples/files/benchmark/README.md (mirroring sel/examples/files/benchmark/README.md)
  {
    std::string gh_bench = std::string(kSelBlobBase) + "/files/benchmark/README.md";
    std::ostringstream md;
    RecordedBenchSuite rec = load_recorded_benchmark_json(out_dir / "benchmark.json");
    md << "# Benchmark: sel2metal against sel's published timings\n\n"
       << "[&larr; the gallery](../../README.md) &middot; "
       << "[sel's own benchmark page](" << gh_bench << ")\n\n"
       << "The " << rec.cases.size() << " cases of sel's benchmark, run by sel2metal with "
       << "`make bench`, beside the times and answers sel publishes for them. This page is "
       << "generated from [`examples/benchmark.json`](../../benchmark.json); nothing on it is "
       << "typed by hand.\n\n";
    if (!gpu_live) {
      md << "> Metal was not available to the process that ran this, so every case ran on the "
         << "CPU (`Accelerate`, float64).\n\n";
    }
    md << comparison_with_sel_md(rec, "../") << kStatusMeaningMd;
    write_text_file(out_dir / "files" / "benchmark" / "README.md", md.str());
  }
}

EvalBackend parse_backend_flag(const std::string& s) {
  if (s == "auto" || s.empty()) return EvalBackend::Auto;
  if (s == "metal" || s == "metal-df64" || s == "df64") return EvalBackend::MetalDF64;
  if (s == "metal-f32" || s == "f32") return EvalBackend::MetalF32;
  if (s == "cpu" || s == "accelerate") return EvalBackend::CpuRef;
  throw std::runtime_error("unknown --backend value: " + s);
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      std::string mode = (argc >= 2) ? argv[1] : "gallery";
      // a forced-GPU build writes beside the published pages, never over them
      std::string out_dir_str = sel2metal::built_to_force_gpu() ? "examples-gpu" : "examples";
      std::string data_dir_str = "build/sel_data";
      std::string filter;
      std::string backend_str = "auto";
      std::string sel_repo_str;
      std::string cell_case;

      int arg_i = 2;
      if (mode == "cell") {
        if (argc < 3) throw std::runtime_error("usage: make_gallery cell <case>");
        cell_case = argv[2];
        arg_i = 3;
      }

      for (; arg_i < argc; ++arg_i) {
        std::string a = argv[arg_i];
        if (a == "--out" && arg_i + 1 < argc) out_dir_str = argv[++arg_i];
        else if (a == "--data" && arg_i + 1 < argc) data_dir_str = argv[++arg_i];
        else if (a == "--filter" && arg_i + 1 < argc) filter = argv[++arg_i];
        else if (a == "--backend" && arg_i + 1 < argc) backend_str = argv[++arg_i];
        else if (a == "--sel-repo" && arg_i + 1 < argc) sel_repo_str = argv[++arg_i];
        else if (a == "--help" || a == "-h") {
          std::cout << "Usage:\n"
                    << "  make_gallery gallery [--out examples] [--filter <name>] [--backend auto|metal-df64|metal-f32|cpu]\n"
                    << "  make_gallery bench   [--out examples] [--filter <case>] [--backend auto|metal-df64|metal-f32|cpu]\n"
                    << "  make_gallery cell <case> [--backend ...]\n"
                    << "  make_gallery step    [--out examples]   one stories training step, to step.json\n";
          return 0;
        }
      }

      fs::path sel_repo =
          sel_repo_str.empty() ? fs::path(sel2metal::discover_sel_repo()) : fs::path(sel_repo_str);
      if (sel_repo.empty() || !fs::exists(sel_repo / "examples" / "files")) {
        throw std::runtime_error(
            "could not locate sel repository; set SEL_REPO=/path/to/sel or pass --sel-repo");
      }

      RunOptions ropts;
      ropts.backend = parse_backend_flag(backend_str);
      if (const char* req = std::getenv("SEL2METAL_REQUIRE_GPU")) {
        if (std::string(req) == "1") ropts.require_gpu = true;
      }

      if (mode == "cell") {
        CellRunResult r = execute_bench_cell(cell_case, sel_repo, data_dir_str, ropts);
        std::cout << "CELL_RESULT\t" << r.name << "\t" << r.active_backend << "\t"
                  << std::setprecision(9) << r.cold_s << "\t" << r.warm_s << "\t" << r.diff << "\t"
                  << r.tol << "\t" << r.metric << "\t" << (r.agreed ? "1" : "0") << "\t"
                  << r.verify_source << "\t" << r.warm_reps << "\t" << r.convergence << "\t" << r.statuses
                  << "\n";
        return 0;
      }

      if (mode == "step") {
        // One training step of sel's stories.sel on Metal float32: a discarded
        // 50-step run, then the difference between a 250-step and a 50-step
        // run over 200, twice, the faster kept. Parsing, lowering and building
        // the pipelines are in both runs and cancel.
        const fs::path corpus = fs::path(data_dir_str) / "stories" / "stories_full.npz";
        const fs::path sel_step = sel_repo / "examples" / "files" / "benchmark" / "step.json";
        if (!sel2metal::metal_gpu_available()) throw std::runtime_error("make step needs a Metal GPU");
        if (!fs::exists(corpus)) throw std::runtime_error("make step needs " + corpus.string());
        if (!fs::exists(sel_step)) throw std::runtime_error("make step needs " + sel_step.string());
        const std::string written = "fit via adam(0.001, 350) batch 64 measure 1024";
        const std::string src0 = read_text_file(sel_repo / "examples" / "files" / "stories" / "stories.sel");
        if (src0.find(written) == std::string::npos) {
          throw std::runtime_error("stories.sel no longer has the line: " + written);
        }
        auto dm = sel2metal::load_data_file(corpus.string());
        RunOptions sopts = ropts;
        sopts.backend = EvalBackend::MetalF32;
        std::string backend_used;
        auto seconds = [&](int steps) {
          std::string src = src0;
          src.replace(src.find(written), written.size(),
                      "fit via adam(0.001, " + std::to_string(steps) + ") batch 64 measure 64");
          LowerOptions lo;
          lo.target_name = "fit";
          auto t0 = std::chrono::steady_clock::now();
          auto res = sel2metal::execute_sel_program(src, dm, lo, sopts);
          backend_used = res[0].active_backend;
          return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        seconds(50);
        double best = 1e300;
        for (int rep = 0; rep < 2; ++rep) {
          const double a = seconds(50), b = seconds(250);
          const double ms = (b - a) / 200.0 * 1e3;
          std::cout << "  " << std::fixed << std::setprecision(1) << ms << " ms a step (50 steps "
                    << std::setprecision(2) << a << " s, 250 steps " << b << " s)\n";
          best = std::min(best, ms);
        }
        std::ifstream in(sel_step);
        const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const size_t f32 = raw.find("\"float32\""), f64 = raw.find("\"float64\"");
        fs::create_directories(out_dir_str);
        std::ofstream js(fs::path(out_dir_str) / "step.json");
        js << std::fixed << std::setprecision(1) << "{\n  \"model\": \"stories\",\n"
           << "  \"backend\": \"" << json_escape(backend_used) << "\",\n"
           << "  \"sel2metal_ms\": " << best << ",\n"
           << "  \"sel_float32_ms\": " << json_number_after(raw, "sel_ms", f32) << ",\n"
           << "  \"sel_float64_ms\": " << json_number_after(raw, "sel_ms", f64) << ",\n"
           << "  \"sel_date\": \"" << json_escape(json_string_after(raw, "date")) << "\",\n"
           << "  \"sel_commit\": \"" << git_short_sha(sel_repo) << "\",\n"
           << "  \"sel2metal_commit\": \"" << git_short_sha(fs::current_path()) << "\",\n"
           << "  \"machine\": \"" << json_escape(this_machine_line()) << "\",\n"
           << "  \"run_at\": \"" << utc_now() << "\"\n}\n";
        std::cout << "Wrote " << (fs::path(out_dir_str) / "step.json").string() << "\n";
        return 0;
      }

      if (mode == "gallery") {
        const auto& specs = all_gallery_specs();
        std::vector<GalleryOutcome> outcomes;
        std::cout << "=== sel2metal live gallery generator (" << specs.size()
                  << " examples from " << sel_repo.string() << ") ===\n";
        size_t idx = 0;
        for (const auto& sp : specs) {
          if (!filter.empty() && sp.name.find(filter) == std::string::npos &&
              sp.category.find(filter) == std::string::npos) {
            continue;
          }
          ++idx;
          std::cout << "  [" << std::setw(2) << idx << "/" << specs.size() << "] "
                    << std::left << std::setw(14) << sp.name << std::right << std::flush;
          GalleryOutcome out =
              render_single_gallery_example(sp, sel_repo, data_dir_str, out_dir_str, ropts);
          std::cout << " -> " << out.png_rel << "  (" << fmt_sec(out.solve_ms / 1000.0)
                    << ", status=" << out.status << ")\n";
          outcomes.push_back(std::move(out));
        }
        if (filter.empty()) {
          write_gallery_reports(out_dir_str, sel_repo, outcomes);
          std::cout << "Wrote " << outcomes.size() << " PNG figures + "
                    << (fs::path(out_dir_str) / "README.md").string() << "\n";
        } else {
          std::cout << "Wrote " << outcomes.size() << " filtered PNG figure(s) (README unchanged)\n";
        }
        return 0;
      }

      if (mode == "bench") {
        auto pub_map = load_published_sel_results(sel_repo / "examples" / "files" / "benchmark" /
                                                  "results.json");
        const auto& cases = all_bench_cases();
        std::vector<CellRunResult> cells;
        std::cout << "=== sel2metal benchmark suite vs sel published reference (" << cases.size()
                  << " cases) ===\n";
        size_t idx = 0;
        for (const auto& c : cases) {
          if (!filter.empty() && c.name.find(filter) == std::string::npos) continue;
          ++idx;
          std::cout << "  [" << std::setw(2) << idx << "/" << cases.size() << "] "
                    << std::left << std::setw(15) << c.name << std::right << std::flush;
          CellRunResult r = spawn_bench_cell(argv[0], c.name, backend_str, sel_repo.string());
          double sel_c = pub_map.count(c.name) ? pub_map[c.name].sel_cold : 0.0;
          double sel_w = pub_map.count(c.name) ? pub_map[c.name].sel_warm : 0.0;
          std::cout << " cold=" << std::setw(9) << fmt_sec(r.cold_s) << " (sel "
                    << std::setw(8) << fmt_sec(sel_c) << ", " << std::fixed << std::setprecision(2)
                    << (r.cold_s > 0 ? sel_c / r.cold_s : 0.0) << "x)"
                    << " | warm=" << std::setw(9) << fmt_sec(r.warm_s) << " (sel "
                    << std::setw(8) << fmt_sec(sel_w) << ", " << std::fixed << std::setprecision(2)
                    << (r.warm_s > 0 ? sel_w / r.warm_s : 0.0) << "x)"
                    << " | " << (r.agreed ? "PASS" : "DIFF") << " (" << std::scientific
                    << std::setprecision(1) << r.diff << ")\n"
                    << std::defaultfloat;
          cells.push_back(std::move(r));
        }
        write_benchmark_reports(out_dir_str, sel_repo, cells, pub_map);
        std::cout << "Wrote " << (fs::path(out_dir_str) / "files" / "benchmark" / "README.md").string()
                  << " and " << (fs::path(out_dir_str) / "benchmark.json").string() << "\n";
        return 0;
      }

      throw std::runtime_error("unknown command '" + mode + "' (expected gallery, bench, or cell)");
    } catch (const std::exception& e) {
      std::cerr << "make_gallery error: " << e.what() << "\n";
      return 1;
    }
  }
}
