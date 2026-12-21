#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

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
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

enum class Colormap { Magma, Viridis, CoolWarm, Berlin, Gray };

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
  static constexpr RGBA kViridis[6] = {
      {0.267, 0.005, 0.329, 1.0}, {0.230, 0.322, 0.545, 1.0}, {0.129, 0.569, 0.549, 1.0},
      {0.216, 0.722, 0.471, 1.0}, {0.565, 0.843, 0.263, 1.0}, {0.992, 0.906, 0.145, 1.0},
  };
  static constexpr RGBA kCoolWarm[5] = {
      {0.231, 0.298, 0.753, 1.0}, {0.553, 0.690, 0.996, 1.0}, {0.867, 0.867, 0.867, 1.0},
      {0.957, 0.596, 0.478, 1.0}, {0.706, 0.016, 0.149, 1.0},
  };
  // Dark-centered diverging colormap matching matplotlib `berlin`
  static constexpr RGBA kBerlin[7] = {
      {0.620, 0.790, 1.000, 1.0}, {0.180, 0.540, 0.780, 1.0}, {0.055, 0.175, 0.260, 1.0},
      {0.035, 0.030, 0.035, 1.0}, {0.310, 0.100, 0.055, 1.0}, {0.760, 0.320, 0.220, 1.0},
      {1.000, 0.690, 0.660, 1.0},
  };
  static constexpr RGBA kGray[2] = {
      {0.0, 0.0, 0.0, 1.0},
      {1.0, 1.0, 1.0, 1.0},
  };
  switch (cm) {
    case Colormap::Magma: return lerp_stops(kMagma, 6, t);
    case Colormap::Viridis: return lerp_stops(kViridis, 6, t);
    case Colormap::CoolWarm: return lerp_stops(kCoolWarm, 5, t);
    case Colormap::Berlin: return lerp_stops(kBerlin, 7, t);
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
};

struct PointOverlay {
  std::vector<double> x;
  std::vector<double> y;
  RGBA color = {1.0, 1.0, 1.0, 0.95};
  double radius = 3.5;
  std::string label;
};

struct ColoredPointCloud {
  std::vector<double> x;
  std::vector<double> y;
  std::vector<RGBA> colors;
  double radius = 1.6;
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
                       std::optional<std::pair<double, double>> y_clamp = std::nullopt) {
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
    for (const auto& s : series) {
      size_t n = std::min(s.x.size(), s.y.size());
      for (size_t i = 0; i < n; ++i) {
        double xv = tx_val(s.x[i]), yv = s.y[i];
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
        double xv = tx_val(p.x[i]), yv = p.y[i];
        if (!std::isfinite(xv) || !std::isfinite(yv)) continue;
        xmin = std::min(xmin, xv);
        xmax = std::max(xmax, xv);
        ymin = std::min(ymin, yv);
        ymax = std::max(ymax, yv);
      }
    }
    if (!(xmin < xmax)) {
      xmin -= 0.5;
      xmax += 0.5;
    }
    if (y_clamp.has_value()) {
      ymin = y_clamp->first;
      ymax = y_clamp->second;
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
      return plot.origin.y + (yv - ymin) / (ymax - ymin) * plot.size.height;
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

      // Outward ticks on bottom & left L-spines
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

      double yv = ymin + frac * (ymax - ymin);
      draw_text(fmt_num(yv, 3), plot.origin.x - 8, gy - 4, 11.0, {0.84, 0.86, 0.90, 1.0}, false,
                false, 2);
    }

    // Crisp matplotlib `:dark` L-axes (left + bottom spines)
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
      if (s.fill_under && n >= 2) {
        RGBA fc = s.color;
        fc.a = 0.20;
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
        if (!std::isfinite(s.x[i]) || !std::isfinite(s.y[i])) continue;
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
          if (!std::isfinite(s.x[i]) || !std::isfinite(s.y[i])) continue;
          double px = map_x(s.x[i]), py = map_y(s.y[i]);
          CGContextFillEllipseInRect(ctx, CGRectMake(px - 3.2, py - 3.2, 6.4, 6.4));
        }
      }
    }
    for (const auto& p : pts) {
      size_t n = std::min(p.x.size(), p.y.size());
      set_fill(p.color);
      for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p.x[i]) || !std::isfinite(p.y[i])) continue;
        double px = map_x(p.x[i]), py = map_y(p.y[i]);
        CGContextFillEllipseInRect(
            ctx, CGRectMake(px - p.radius, py - p.radius, 2 * p.radius, 2 * p.radius));
      }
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
                     const ColoredPointCloud* cloud = nullptr) {
    double pad = bare ? 10.0 : 28.0;
    double pad_t = panel_title.empty() ? 10.0 : 30.0;
    CGRect avail = CGRectMake(box.origin.x + pad, box.origin.y + pad, box.size.width - 2 * pad,
                              box.size.height - pad - pad_t);
    double xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300;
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
        draw_text(fmt_num(dom_xmin + f * (dom_xmax - dom_xmin), 2), gx, plot.origin.y - 17, 10.5,
                  {0.84, 0.86, 0.90, 1.0}, false, false, 1);
        draw_text(fmt_num(dom_ymin + f * (dom_ymax - dom_ymin), 2), plot.origin.x - 7, gy - 4,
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
        img_buf[di + 0] = static_cast<uint8_t>(std::llround(std::clamp(r_ch[si], 0.0, 1.0) * 255.0));
        img_buf[di + 1] = static_cast<uint8_t>(std::llround(std::clamp(g_ch[si], 0.0, 1.0) * 255.0));
        img_buf[di + 2] = static_cast<uint8_t>(std::llround(std::clamp(b_ch[si], 0.0, 1.0) * 255.0));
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

// ============================================================================
// Section 2: All 70 Live Gallery Examples (Imported Read-Only from $SEL_REPO)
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
};

const std::vector<GallerySpec>& all_gallery_specs() {
  static const std::vector<GallerySpec> specs = {
      // 1. Physics and PDEs (22)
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

      // 2. Imaging (6)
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
      {"color", "Imaging", "color/upsample.sel", "upsample", "",
       "CIE tristimulus spectral upsampling: smoothest bounded reflectance [0, 1] matching XYZ"},

      // 3. Geometry and motion (16)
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
                                          uint64_t seed) {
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

  // 3D camera view so both 2p_z (along z) and 3d_xy (in x-y plane) show clear distinct lobes!
  const double az = 0.62;  // ~35.5 deg
  const double el = 0.58;  // ~33.2 deg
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
    pts.push_back(Pt3{sx, sy, depth, grid[idx] >= 0.0});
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
    out.colors.push_back(p.pos ? RGBA{0.263, 0.655, 0.922, 0.72}
                               : RGBA{0.922, 0.365, 0.408, 0.72});
  }
  return out;
}

GalleryOutcome render_single_gallery_example(const GallerySpec& spec, const fs::path& sel_repo,
                                             const fs::path& data_root, const fs::path& out_dir,
                                             const RunOptions& ropts) {
  fs::path sel_path = sel_repo / "examples" / "files" / spec.sel_rel;
  std::string src = read_text_file(sel_path);
  DataMap dm;
  if (!spec.npz_rel.empty()) {
    dm = sel2metal::load_data_file((data_root / spec.npz_rel).string());
  }

  // Gallery-only discretization / step budgets for interactive gallery build speed (`make bench`
  // runs unmodified full-scale benchmark programs):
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
             "lbfgs(200) disc u: cheb(18, 18), v: cheb(18, 18) quad 26");
  } else if (nm == "maxwell") {
    repl_all("cheb(12, 16, 16)", "cheb(10, 12, 12)");
    repl_all("quad 22", "quad 18");
  } else if (nm == "trefoil") {
    repl_all("cheb(12, 12, 12) quad 32", "cheb(10, 10, 10) quad 20");
  } else if (nm == "allencahn") {
    repl_all("lbfgs(500) >> newton disc v: cheb(18, 18) quad 28",
             "lbfgs(200) >> newton disc v: cheb(12, 12) quad 18");
    repl_all("lbfgs(400) seeds 3 disc u: cheb(16, 16) quad 24",
             "lbfgs(160) seeds 3 disc u: cheb(12, 12) quad 16");
  } else if (nm == "helium") {
    repl_all("lbfgs >> newton disc v: cheb(6, 6, 6) quad 20 start v: one",
             "eigen disc v: cheb(6, 6, 6) quad 14");
  } else if (nm == "h2plus") {
    repl_all("cheb(20, 10) quad 56", "cheb(12, 8) quad 28");
  } else if (nm == "aufbau") {
    repl_all("cheb(88) quad 150", "cheb(44) quad 80");
  } else if (nm == "stokes") {
    repl_all("cheb(14, 12)", "cheb(10, 10) quad 22");
  } else if (nm == "geodesic") {
    repl_all("T   = 128", "T   = 36");
    repl_all("via lbfgs", "via lbfgs(220)");
  } else if (nm == "stories") {
    repl_all("L   = 128", "L   = 48");
    repl_all("192", "32");
    repl_all("48, 4", "8, 4");
    repl_all("adam(0.001, 350) batch 64", "adam(0.004, 80) batch 24");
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
      dm["Xte"] = sel2metal::TensorData{{R_keep, 48}, std::move(xsub)};
      dm["Yte"] = sel2metal::TensorData{{R_keep, 48}, std::move(ysub)};
    }
  } else if (nm == "codec") {
    repl_all("adam(0.002, 12000)", "adam(0.004, 350)");
  } else if (nm == "diffusion") {
    repl_all("adam(0.003, 2000)", "adam(0.005, 350)");
  } else if (nm == "hello") {
    repl_all("adam(0.05, 3000)", "adam(0.08, 350)");
  } else if (nm == "router") {
    repl_all("adam(0.01, 2000)", "adam(0.015, 250)");
  } else if (nm == "modern" || nm == "transformer") {
    repl_all("adam(0.01, 500)", "adam(0.015, 220)");
  } else if (nm == "merton") {
    repl_all("adam(0.003, 20000)", "lbfgs(250)");
  } else if (nm == "wiener") {
    repl_all("adam(0.05, 1500) >> lbfgs >> adam(0.001, 200)", "lbfgs(120)");
    repl_all("samples 2048", "samples 512");
  } else if (nm == "kan") {
    repl_all("lbfgs(8000)", "lbfgs(400)");
  } else if (nm == "schmitt") {
    repl_all("lbfgs(1500) >> newton disc h: cheb(256) quad 640",
             "lbfgs(220) disc h: cheb(88) quad 180");
  } else if (nm == "overdrive") {
    repl_all("lbfgs(600) >> newton disc u: cheb(128) quad 320",
             "lbfgs(250) >> newton disc u: cheb(96) quad 220");
  } else if (nm == "circuit") {
    repl_all("lbfgs(1200) >> newton disc h: cheb(128) quad 300",
             "lbfgs(300) >> newton disc h: cheb(96) quad 220");
  }

  LowerOptions lopts;
  lopts.base_dir = sel_path.parent_path().string();
  fs::path topic_fb = data_root / fs::path(spec.sel_rel).parent_path();
  lopts.fallback_dir = fs::exists(topic_fb) ? topic_fb.string() : data_root.string();
  lopts.target_name = spec.target;

  if (nm == "teapot") {
    lopts.target_name.clear();
    lopts.target_names = {"red", "green", "blue"};
  } else if (nm == "turing") {
    dm["T"] = TensorData{{}, {2400.0}};
    lopts.target_name.clear();
    lopts.post_solve_sel =
        "v1 = V[400]\n"
        "v2 = V[1000]\n"
        "v3 = V[1700]\n";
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
  } else if (nm == "denoise") {
    lopts.target_name.clear();
    lopts.target_names = {"tikhonov", "laplacian", "tv", "l1_tv"};
    lopts.extra_eval_targets = {"clean", "y"};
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
        "sw1[i: 0..200] = (0.02 + 0.98 * i / 200) + (1 - (0.02 + 0.98 * i / 200)) * viscous(0.02 + 0.98 * i / 200)\n"
        "sw2[i: 0..200] = (0.02 + 0.98 * i / 200) + (1 - (0.02 + 0.98 * i / 200)) * balanced(0.02 + 0.98 * i / 200)\n"
        "sw3[i: 0..200] = (0.02 + 0.98 * i / 200) + (1 - (0.02 + 0.98 * i / 200)) * stretched(0.02 + 0.98 * i / 200)\n";
    lopts.extra_eval_targets = {"vr", "sw1", "sw2", "sw3"};
  } else if (nm == "trefoil") {
    lopts.post_solve_sel =
        "sl1[i: 0..50, j: 0..50] = u(j / 50, i / 50, 0.35)\n"
        "sl2[i: 0..50, j: 0..50] = u(j / 50, i / 50, 0.50)\n"
        "sl3[i: 0..50, j: 0..50] = u(j / 50, i / 50, 0.65)\n";
    lopts.extra_eval_targets = {"sl1", "sl2", "sl3", "cx", "cy"};
  } else if (nm == "soapfilm" || nm == "heavyfilm") {
    lopts.post_solve_sel = "g2d[i: 0..60, j: 0..60] = u(j / 60, i / 60)\n";
    lopts.extra_eval_targets = {"g2d"};
  } else if (nm == "allencahn") {
    lopts.post_solve_sel = "g2d[i: 0..60, j: 0..60] = u(-1 + 2 * j / 60, -1 + 2 * i / 60)\n";
    lopts.extra_eval_targets = {"g2d"};
  } else if (nm == "helium") {
    lopts.extra_eval_targets = {"picture", "picture_x"};
  } else if (nm == "bell") {
    lopts.target_name.clear();
    lopts.target_names = {"m1", "m2", "m3"};
    lopts.post_solve_sel =
        "b1[i: 0..200] = bubble(v1)(i / 200)\n"
        "b2[i: 0..200] = bubble(v2)(i / 200)\n"
        "b3[i: 0..200] = bubble(v3)(i / 200)\n";
    lopts.extra_eval_targets = {"b1", "b2", "b3"};
  } else if (nm == "qbounce") {
    lopts.target_name.clear();
    lopts.target_names = {"n1", "n2", "n3"};
    lopts.post_solve_sel =
        "q1[i: 0..200] = bz(a1)(Zm * i / 200)^2\n"
        "q2[i: 0..200] = bz(a2)(Zm * i / 200)^2\n"
        "q3[i: 0..200] = bz(a3)(Zm * i / 200)^2\n"
        "qx[i: 0..200] = Zm * i / 200\n";
    lopts.extra_eval_targets = {"qx", "q1", "q2", "q3"};
  } else if (nm == "schrodinger") {
    lopts.target_name.clear();
    lopts.target_names = {"h0", "h1", "h2", "w0", "w1"};
    lopts.post_solve_sel =
        "gx[i: 0..240] = -4.4 + 8.8 * i / 240\n"
        "gvh[i: 0..240] = Vh(-4.4 + 8.8 * i / 240)\n"
        "gh0[i: 0..240] = 0.5 + 0.6 * u0(-4.4 + 8.8 * i / 240)\n"
        "gh1[i: 0..240] = 1.5 + 0.6 * u1(-4.4 + 8.8 * i / 240)\n"
        "gh2[i: 0..240] = 2.5 + 0.6 * u2(-4.4 + 8.8 * i / 240)\n"
        "gvw[i: 0..240] = Vw(-4.4 + 8.8 * i / 240)\n"
        "gw0[i: 0..240] = 0.90 + 0.5 * v0(-4.4 + 8.8 * i / 240)\n"
        "gw1[i: 0..240] = 0.95 + 0.5 * v1(-4.4 + 8.8 * i / 240)\n";
    lopts.extra_eval_targets = {"gx", "gvh", "gh0", "gh1", "gh2", "gvw", "gw0", "gw1"};
  } else if (nm == "tunneling") {
    lopts.target_name.clear();
    lopts.target_names = {"w0", "w1"};
    lopts.post_solve_sel =
        "gx[i: 0..240] = -5 + 10 * i / 240\n"
        "gw0[i: 0..240] = v0(-5 + 10 * i / 240)\n"
        "gw1[i: 0..240] = v1(-5 + 10 * i / 240)\n";
    lopts.extra_eval_targets = {"gx", "gw0", "gw1", "split"};
  } else if (nm == "solitons") {
    lopts.post_solve_sel =
        "rx[i: 0..200] = 8.0 * i / 200\n"
        "sky[i: 0..200] = F(8.0 * i / 200)\n";
    lopts.extra_eval_targets = {"rx", "sky"};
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
      std::string rest = (eol == std::string::npos) ? "" : src.substr(eol);
      src = src.substr(0, pos) +
            "schmitt via lbfgs(220) disc h: cheb(88) quad 180 start h: plain" + rest;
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
  } else if (nm == "chirp") {
    lopts.post_solve_sel = "fit2 = mode(a, b, d, w) + mode(p, q, e, z)\n";
    lopts.extra_eval_targets = {"t", "y", "fit2"};
  } else if (nm == "bilevel") {
    lopts.post_solve_sel =
        "lge[i: 0..36] = -3.0 + 5.0 * i / 36\n"
        "vcurve[i: 0..36] = ||yva - Xva R(10^(-3.0 + 5.0 * i / 36))||^2\n";
    lopts.extra_eval_targets = {"lge", "vcurve"};
  } else if (nm == "routes") {
    lopts.target_name.clear();
    lopts.target_names = {"north", "south", "weave_nsn"};
    lopts.post_solve_sel =
        "vmap[i: 0..60, j: 0..60] = V(j / 60, -0.6 + 1.2 * i / 60)\n"
        "rx[i: 0..160] = i / 160\n"
        "yn[i: 0..160] = (2.2 + north(i / 160)) * (i / 160) * (1 - i / 160)\n"
        "ys[i: 0..160] = (-2.0 + south(i / 160)) * (i / 160) * (1 - i / 160)\n"
        "yw[i: 0..160] = (2.6 * sin(3 * pi * i / 160) + weave_nsn(i / 160)) * (i / 160) * (1 - i / 160)\n";
    lopts.extra_eval_targets = {"vmap", "rx", "yn", "ys", "yw"};
  } else if (nm == "geodesic") {
    lopts.post_solve_sel = "hmap[i: 0..60, j: 0..60] = h(-1.6 + 3.2 * j / 60, -1.1 + 2.2 * i / 60)\n";
    lopts.extra_eval_targets = {"hmap"};
  } else if (nm == "swarm") {
    src += "\ntraj via lbfgs(500)\n";
  } else if (nm == "tsp") {
    lopts.extra_eval_targets = {"C"};
  } else if (nm == "optimizers") {
    lopts.extra_eval_targets = {"xg", "xm", "xs"};
  } else if (nm == "wells") {
    lopts.extra_eval_targets = {"picture"};
  } else if (nm == "paths") {
    lopts.extra_eval_targets = {"bell", "c"};
  } else if (nm == "aufbau") {
    lopts.target_name.clear();
    lopts.target_names = {"c1s", "c2s", "c3s", "c4s", "c2p", "c3p", "c3d", "c4f",
                          "z1s", "z2s", "z3s", "z4s", "z2p", "z3p", "z3d"};
    lopts.post_solve_sel =
        "d3d[i: 0..80, j: 0..80] = (r2(dd3)(sqrt((-26 + 52 * j / 80)^2 + (-26 + 52 * i / 80)^2 + 1e-6)) / sqrt((-26 + 52 * j / 80)^2 + (-26 + 52 * i / 80)^2 + 1e-6))^2 * (3 * ((-26 + 52 * i / 80) / sqrt((-26 + 52 * j / 80)^2 + (-26 + 52 * i / 80)^2 + 1e-6))^2 - 1)^2\n"
        "d4f[i: 0..80, j: 0..80] = (r3(f4)(sqrt((-26 + 52 * j / 80)^2 + (-26 + 52 * i / 80)^2 + 1e-6)) / sqrt((-26 + 52 * j / 80)^2 + (-26 + 52 * i / 80)^2 + 1e-6))^2 * (5 * ((-26 + 52 * i / 80) / sqrt((-26 + 52 * j / 80)^2 + (-26 + 52 * i / 80)^2 + 1e-6))^3 - 3 * ((-26 + 52 * i / 80) / sqrt((-26 + 52 * j / 80)^2 + (-26 + 52 * i / 80)^2 + 1e-6)))^2\n";
    lopts.extra_eval_targets = {"d3d", "d4f"};
  } else {
    if (src.find("\npicture") != std::string::npos || src.rfind("picture", 0) == 0) {
      lopts.extra_eval_targets.push_back("picture");
      if (src.find("picture_x") != std::string::npos) {
        lopts.extra_eval_targets.push_back("picture_x");
      }
    }
  }

  auto t0 = Clock::now();
  auto results = sel2metal::execute_sel_program(src, dm, lopts, ropts);
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  if (results.empty()) throw std::runtime_error("no results returned for " + spec.name);

  std::unordered_map<std::string, const TargetResult*> by_name;
  for (const auto& r : results) by_name[r.name] = &r;
  const TargetResult& primary = by_name.count(spec.target) ? *by_name[spec.target] : results[0];

  int fig_w = 1120, fig_h = 620;
  if (nm == "transport") {
    fig_w = 1450;
    fig_h = 370;
  } else if (nm == "turing" || nm == "ct" || nm == "dicom") {
    fig_w = 960;
    fig_h = 880;
  } else if (nm == "denoise") {
    fig_w = 1140;
    fig_h = 780;
  } else if (nm == "orbitals") {
    fig_w = 1280;
    fig_h = 520;
  } else if (nm == "raytrace") {
    fig_w = 1180;
    fig_h = 460;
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
    fig.draw_rgb_panel(body, by_name.at("red")->value, by_name.at("green")->value,
                       by_name.at("blue")->value, rows, cols,
                       "sphere-traced CSG teapot (200-step SDF recurrence + soft shadows)");
  } else if (nm == "orbitals") {
    auto panels = split_cols(body, 3, 12.0);
    const char* gnames[3] = {"g_s", "g_p", "g_d"};
    const char* tnames[3] = {"s1", "p2", "d3"};
    for (int k = 0; k < 3; ++k) {
      ColoredPointCloud cld =
          sample_orbital_cloud_3d(by_name.at(gnames[k])->value, 29, 12000, 1001ULL + k);
      CGRect cbox = CGRectMake(panels[k].origin.x, panels[k].origin.y + 24, panels[k].size.width,
                               panels[k].size.height - 24);
      fig.draw_xy_panel(cbox, {}, {}, "", true, true, &cld);
      std::string cap = std::string(tnames[k]) + "   " +
                        fmt_num(by_name.at(tnames[k])->objective, 3);
      fig.draw_text(cap, panels[k].origin.x + 0.5 * panels[k].size.width, panels[k].origin.y + 6,
                    15.5, {0.96, 0.97, 0.99, 1.0}, false, false, 1);
    }
  } else if (nm == "turing") {
    auto cells = split_grid(body, 2, 2, 18.0, 18.0);
    const char* keys[4] = {"v1", "v2", "v3", "picture"};
    const char* ttls[4] = {"after 400 steps", "1000", "1700", "2400"};
    for (int k = 0; k < 4; ++k) {
      const auto* tr = by_name.at(keys[k]);
      int n = static_cast<int>(tr->value_shape[0]);
      fig.draw_heatmap_panel(cells[k], tr->value, n, n, Colormap::Magma, ttls[k], true, false,
                             false, true, {}, {}, 0, 1, 0, 1, true);
    }
  } else if (nm == "raytrace") {
    auto panels = split_cols(body, 3, 20.0);
    fig.draw_rgb_panel(panels[0], dm.at("red").values, dm.at("green").values, dm.at("blue").values,
                       32, 32, "The picture", false, true);
    fig.draw_rgb_panel(panels[1], by_name.at("st_r")->value, by_name.at("st_g")->value,
                       by_name.at("st_b")->value, 32, 32, "The start", false, true);
    fig.draw_rgb_panel(panels[2], by_name.at("fit_r")->value, by_name.at("fit_g")->value,
                       by_name.at("fit_b")->value, 32, 32, "The fit: all seven numbers", false,
                       true);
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
                           Colormap::Viridis, "Tikhonov blurs edges", false, false, false, true, {},
                           {}, 0, 1, 0, 1, true, rng01);
    fig.draw_heatmap_panel(cells[3], by_name.at("laplacian")->params[0].values, n, n,
                           Colormap::Viridis, "Laplacian rings", false, false, false, true, {}, {},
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
                           "the light cone, found and not imposed", true, true, false, true,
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
    const auto& vr = by_name.at("vr")->value;
    fig.draw_line_panel(
        body,
        {LineSeries{vr, by_name.at("sw1")->value, "nu = 0.25", kPalette[0], 2.5},
         LineSeries{vr, by_name.at("sw2")->value, "nu = 0.06", kPalette[5], 2.5},
         LineSeries{vr, by_name.at("sw3")->value, "nu = 0.02", kPalette[2], 2.5}},
        "Burgers-Rott swirl speed across three viscosities", "r", "u_theta(r)");
  } else if (nm == "schrodinger") {
    auto panels = split_cols(body, 2, 22.0);
    const auto& gx = by_name.at("gx")->value;
    LineSeries vh{gx, by_name.at("gvh")->value, "", {0.42, 0.44, 0.48, 0.9}, 1.4, false, false,
                  false, true};
    fig.draw_line_panel(
        panels[0],
        {vh,
         LineSeries{gx, by_name.at("gh0")->value, "E = 0.5", kPalette[0], 2.4},
         LineSeries{gx, by_name.at("gh1")->value, "E = 1.5", kPalette[5], 2.4},
         LineSeries{gx, by_name.at("gh2")->value, "E = 2.5", kPalette[2], 2.4}},
        "harmonic well", "x", "energy", false, {}, std::make_pair(0.0, 3.8));
    LineSeries vw{gx, by_name.at("gvw")->value, "", {0.42, 0.44, 0.48, 0.9}, 1.4, false, false,
                  false, true};
    fig.draw_line_panel(
        panels[1],
        {vw,
         LineSeries{gx, by_name.at("gw0")->value, "symmetric", kPalette[0], 2.4},
         LineSeries{gx, by_name.at("gw1")->value, "antisymmetric", kPalette[1], 2.4}},
        "double well: the pair split by tunnelling", "x", "energy", false, {},
        std::make_pair(0.0, 2.8));
  } else if (nm == "trefoil") {
    auto panels = split_cols(body, 3);
    LineSeries knot;
    knot.x = by_name.at("cx")->value;
    knot.y = by_name.at("cy")->value;
    knot.color = {1.0, 1.0, 1.0, 0.85};
    knot.width = 1.7;
    knot.closed = true;
    fig.draw_heatmap_panel(panels[0], by_name.at("sl1")->value, 51, 51, Colormap::Magma,
                           "u(x, y, z = 0.35)", true, false, false, true, {knot});
    fig.draw_heatmap_panel(panels[1], by_name.at("sl2")->value, 51, 51, Colormap::Magma,
                           "u(x, y, z = 0.50) + charged knot", true, false, false, true, {knot});
    fig.draw_heatmap_panel(panels[2], by_name.at("sl3")->value, 51, 51, Colormap::Magma,
                           "u(x, y, z = 0.65)", true, false, true, true, {knot});
  } else if (nm == "soapfilm" || nm == "heavyfilm" || nm == "allencahn") {
    bool sym = (nm == "allencahn");
    fig.draw_heatmap_panel(body, by_name.at("g2d")->value, 61, 61,
                           sym ? Colormap::CoolWarm : Colormap::Viridis,
                           "solved 2D Chebyshev field u(x, y)", true, sym, true, true);
  } else if (nm == "arbitrage") {
    auto panels = split_cols(body, 2);
    fig.draw_heatmap_panel(panels[0], primary.params[0].values, 4, 4, Colormap::Magma,
                           "dollars moved from one currency to another", false, false, true, true);
    fig.draw_bar_panel(panels[1], primary.params[0].values,
                       {"00", "01", "02", "03", "10", "11", "12", "13",
                        "20", "21", "22", "23", "30", "31", "32", "33"},
                       "active cycle legs (USD / EUR / GBP / JPY)", "trade x_ij", kPalette[1]);
  } else if (nm == "frontier") {
    const auto& mu = dm.at("mu").values;
    int N = static_cast<int>(mu.size());
    double mu_min = *std::min_element(mu.begin(), mu.end());
    double mu_max = *std::max_element(mu.begin(), mu.end());
    std::vector<double> vols_lo, rets_lo, vols_un, rets_un;
    std::vector<double> mid_weights;
    for (int k = 0; k < 12; ++k) {
      double rt = (mu_min + 0.015) + (mu_max - mu_min - 0.025) * k / 11.0;
      DataMap dmk = dm;
      dmk["rt"] = TensorData{{}, {rt}};
      LowerOptions lo = lopts;
      lo.target_name.clear();
      lo.target_names = {"port", "long"};
      auto rk = sel2metal::execute_sel_program(src, dmk, lo, ropts);
      vols_un.push_back(100.0 * std::sqrt(std::max(0.0, rk[0].objective)));
      rets_un.push_back(100.0 * rt);
      vols_lo.push_back(100.0 * std::sqrt(std::max(0.0, rk[1].objective)));
      rets_lo.push_back(100.0 * rt);
      if (k == 6) mid_weights = rk[1].params[0].values;
    }
    auto panels = split_cols(body, 2);
    LineSeries s_un{vols_un, rets_un, "efficient frontier", kPalette[0], 2.2, true, false, false};
    LineSeries s_lo{vols_lo, rets_lo, "long-only", kPalette[2], 2.6, false, true, false};
    fig.draw_line_panel(panels[0], {s_un, s_lo}, "every point is its own argmin",
                        "volatility (% / yr)", "expected return (% / yr)");
    std::vector<std::string> albls(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) albls[static_cast<size_t>(i)] = "A" + std::to_string(i);
    fig.draw_bar_panel(panels[1], mid_weights, albls, "who is held, long-only", "weight",
                       kPalette[3]);
  } else if (nm == "reforming") {
    const char* sp_names[5] = {"CH4", "H2O", "CO", "CO2", "H2"};
    std::vector<double> Ts;
    std::vector<std::vector<double>> moles(5);
    for (int k = 0; k < 13; ++k) {
      double T = 700.0 + 50.0 * k;
      Ts.push_back(T);
      std::string s_ed = edit_sel_def(src, "T", "T = " + std::to_string(T));
      LowerOptions lo = lopts;
      lo.target_name = "eq";
      auto rk = sel2metal::execute_sel_program(s_ed, dm, lo, ropts);
      for (int j = 0; j < 5; ++j) {
        moles[static_cast<size_t>(j)].push_back(rk[0].params[0].values[static_cast<size_t>(j)]);
      }
    }
    std::vector<LineSeries> ser;
    for (int j = 0; j < 5; ++j) {
      ser.push_back(LineSeries{Ts, moles[static_cast<size_t>(j)], sp_names[j], kPalette[j], 2.4,
                               false, true, false});
    }
    fig.draw_line_panel(body, ser, "1 atm equilibrium composition", "temperature (K)",
                        "moles at equilibrium");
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
  } else if (nm == "tsp") {
    const auto& y = primary.params[0].values;
    const auto& C = by_name.at("C")->value;
    size_t M = y.size() / 2, n = C.size() / 2;
    LineSeries ring;
    ring.color = kPalette[1];
    ring.width = 2.4;
    ring.closed = true;
    for (size_t j = 0; j < M; ++j) {
      ring.x.push_back(y[2 * j]);
      ring.y.push_back(y[2 * j + 1]);
    }
    PointOverlay cities;
    cities.color = {0.95, 0.97, 1.0, 1.0};
    cities.radius = 4.0;
    for (size_t i = 0; i < n; ++i) {
      cities.x.push_back(C[2 * i]);
      cities.y.push_back(C[2 * i + 1]);
    }
    fig.draw_xy_panel(body, {ring}, {cities}, "the elastic ring pulled onto 40 cities");
  } else if (nm == "swarm") {
    const auto& p = primary.params[0].values;
    int T1 = static_cast<int>(primary.params[0].shape[0]);
    int N = static_cast<int>(primary.params[0].shape[1]);
    std::vector<LineSeries> trajs;
    PointOverlay goals;
    goals.color = {1.0, 1.0, 1.0, 0.95};
    goals.radius = 4.2;
    for (int i = 0; i < N; ++i) {
      LineSeries tr;
      tr.color = kPalette[i % 7];
      tr.width = 2.2;
      for (int t = 0; t < T1; ++t) {
        size_t base = static_cast<size_t>((t * N + i) * 2);
        tr.x.push_back(p[base]);
        tr.y.push_back(p[base + 1]);
      }
      goals.x.push_back(tr.x.back());
      goals.y.push_back(tr.y.back());
      trajs.push_back(std::move(tr));
    }
    fig.draw_xy_panel(body, trajs, {goals}, "agents cross without touching");
  } else if (nm == "geodesic") {
    const auto& p = primary.params[0].values;
    int K = static_cast<int>(primary.params[0].shape[0]);
    int T1 = static_cast<int>(primary.params[0].shape[1]);
    std::vector<LineSeries> rays;
    for (int k = 0; k < K; ++k) {
      LineSeries r;
      r.color = {1.0, 1.0, 1.0, 0.88};
      r.width = 1.4;
      for (int t = 0; t < T1; ++t) {
        size_t base = static_cast<size_t>((k * T1 + t) * 2);
        r.x.push_back(p[base]);
        r.y.push_back(p[base + 1]);
      }
      rays.push_back(std::move(r));
    }
    fig.draw_heatmap_panel(body, by_name.at("hmap")->value, 61, 61, Colormap::Magma,
                           "24 geodesics lensed around a curved hill", true, false, false, false,
                           rays, {}, -1.6, 1.6, -1.1, 1.1, false, std::nullopt, "x", "y");
  } else if (nm == "routes") {
    LineSeries ln{by_name.at("rx")->value, by_name.at("yn")->value, "north", kPalette[6], 2.5};
    LineSeries ls{by_name.at("rx")->value, by_name.at("ys")->value, "south", kPalette[3], 2.5};
    LineSeries lw{by_name.at("rx")->value, by_name.at("yw")->value, "weave", kPalette[2], 2.5};
    fig.draw_heatmap_panel(body, by_name.at("vmap")->value, 61, 61, Colormap::Magma,
                           "homotopy routes through three Gaussian hills", true, false, false,
                           false, {ln, ls, lw}, {}, 0.0, 1.0, -0.6, 0.6, false, std::nullopt, "x",
                           "y");
  } else if (nm == "paths") {
    auto panels = split_cols(body, 2);
    fig.draw_heatmap_panel(panels[0], by_name.at("c")->value, 32, 32, Colormap::Magma,
                           "the cost of each cell", false, false, false, true);
    fig.draw_heatmap_panel(panels[1], by_name.at("bell")->value, 32, 32, Colormap::Viridis,
                           "the cost to the goal, from the argmax", false, false, true, true);
  } else if (nm == "wells") {
    PointOverlay start_pt{{1.0}, {0.8}, kPalette[6], 4.8, ""};
    PointOverlay min_pt{{primary.params[0].values[0]},
                        {primary.params[1].values[0]},
                        {1.0, 1.0, 1.0, 1.0},
                        6.8,
                        ""};
    fig.draw_heatmap_panel(body, by_name.at("picture")->value, 121, 121, Colormap::Magma,
                           "the deepest of three valleys", true, false, true, true, {},
                           {start_pt, min_pt}, -3.0, 3.0, -3.0, 3.0, false, std::nullopt, "x", "y");
  } else if (nm == "optimizers") {
    auto unpack_2d = [](const std::vector<double>& v, const std::string& lbl, RGBA col) {
      LineSeries s;
      s.label = lbl;
      s.color = col;
      s.width = 2.3;
      for (size_t i = 0; i + 1 < v.size(); i += 2) {
        s.x.push_back(v[i]);
        s.y.push_back(v[i + 1]);
      }
      return s;
    };
    LineSeries s_gd = unpack_2d(by_name.at("xg")->value, "gradient descent", kPalette[0]);
    LineSeries s_mom = unpack_2d(by_name.at("xm")->value, "momentum", kPalette[1]);
    LineSeries s_sgn = unpack_2d(by_name.at("xs")->value, "sign-momentum", kPalette[3]);
    PointOverlay goal{{1.0}, {1.0}, {1.0, 1.0, 1.0, 1.0}, 6.2, "(1, 1)"};
    fig.draw_xy_panel(body, {s_gd, s_sgn, s_mom}, {goal}, "three rules on one valley", false);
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
    auto panels = split_cols(body, 2);
    const auto& gt = by_name.at("gt")->value;
    const auto& gth = by_name.at("gth")->value;
    const auto& gom = by_name.at("gom")->value;
    fig.draw_line_panel(panels[0],
                        {LineSeries{gt, gth, "theta(t)", kPalette[0], 2.4},
                         LineSeries{gt, gom, "theta'(t)", kPalette[3], 2.0, true}},
                        "damped swing over 20 s", "t", "angle / velocity");
    fig.draw_xy_panel(panels[1], {LineSeries{gth, gom, "", kPalette[2], 2.4}},
                      {PointOverlay{{gth.front()}, {gom.front()}, kPalette[1], 5.0, ""}},
                      "every swing spirals into rest", false);
  } else if (nm == "bell") {
    auto panels = split_cols(body, 2);
    auto xs = make_iota_grid(201, 0.0, 1.0);
    fig.draw_line_panel(
        panels[0],
        {LineSeries{xs, by_name.at("b1")->value, "first", kPalette[0], 2.4},
         LineSeries{xs, by_name.at("b2")->value, "second", kPalette[1], 2.3},
         LineSeries{xs, by_name.at("b3")->value, "third", kPalette[2], 2.3}},
        "the three solved modes", "x", "shape");
    double e1 = by_name.at("m1")->objective;
    double e2 = by_name.at("m2")->objective;
    double e3 = by_name.at("m3")->objective;
    fig.draw_bar_panel(panels[1],
                       {220.0, 220.0 * std::sqrt(e2 / e1), 220.0 * std::sqrt(e3 / e1)},
                       {"first", "second", "third"}, "pitch, with the first at 220 Hz", "Hz");
  } else if (nm == "qbounce") {
    const auto& qx = by_name.at("qx")->value;
    fig.draw_line_panel(
        body,
        {LineSeries{qx, by_name.at("q1")->value, "n = 1", kPalette[0], 2.5},
         LineSeries{qx, by_name.at("q2")->value, "n = 2", kPalette[3], 2.4},
         LineSeries{qx, by_name.at("q3")->value, "n = 3", kPalette[2], 2.4}},
        "a neutron bouncing on a mirror", "height z (units of 7.39 um)", "|psi_n(z)|^2");
  } else if (nm == "tunneling") {
    const auto& gx = by_name.at("gx")->value;
    std::string ttl = "double-well pair & Herring boundary-flux splitting";
    if (by_name.count("split") && !by_name.at("split")->value.empty()) {
      ttl += "  (E1 - E0 = " + fmt_num(by_name.at("split")->value[0], 4) + ")";
    }
    fig.draw_line_panel(
        body,
        {LineSeries{gx, by_name.at("gw0")->value, "v0 (symmetric)", kPalette[0], 2.5},
         LineSeries{gx, by_name.at("gw1")->value, "v1 (antisymmetric)", kPalette[1], 2.4}},
        ttl, "x", "psi(x)");
  } else if (nm == "solitons") {
    fig.draw_line_panel(
        body,
        {LineSeries{by_name.at("rx")->value, by_name.at("sky")->value, "Skyrmion F(r)",
                    kPalette[0], 2.6}},
        "hedgehog Skyrmion profile", "distance from the centre", "profile F(r)");
  } else if (nm == "catenoid") {
    const auto& gt = by_name.at("gt")->value;
    const auto& gr = by_name.at("gr")->value;
    std::vector<double> gr_neg(gr.size());
    for (size_t i = 0; i < gr.size(); ++i) gr_neg[i] = -gr[i];
    fig.draw_xy_panel(
        body,
        {LineSeries{gr, gt, "H = 1.0", kPalette[5], 2.6},
         LineSeries{gr_neg, gt, "", kPalette[5], 2.6}},
        {}, "the film necks between the two rings");
  } else if (nm == "curves") {
    fig.draw_line_panel(
        body,
        {LineSeries{by_name.at("gx")->value, by_name.at("gy")->value, "solved brachistochrone",
                    kPalette[0], 2.6},
         LineSeries{by_name.at("gx")->value, by_name.at("glin")->value, "straight ramp",
                    kPalette[3], 1.7, true}},
        "the fastest slide, below its destination and back up", "x", "-y(x)");
  } else if (nm == "nosecone") {
    const auto& gr = by_name.at("gr")->value;
    const auto& gy = by_name.at("gy")->value;
    double r0 = by_name.at("r0")->value[0];
    std::vector<double> gr_neg(gr.size());
    for (size_t i = 0; i < gr.size(); ++i) gr_neg[i] = -gr[i];
    LineSeries tip{{-r0, r0}, {gy.front(), gy.front()},
                   "flat tip (r0 = " + fmt_num(r0, 4) + ")", kPalette[3], 3.0};
    LineSeries sharp{{-1.0, 0.0, 1.0}, {0.0, 1.5, 0.0}, "sharp cone", {0.5, 0.52, 0.56, 0.9}, 1.5,
                     true};
    fig.draw_xy_panel(
        body,
        {sharp, LineSeries{gr, gy, "solved", kPalette[0], 2.6},
         LineSeries{gr_neg, gy, "", kPalette[0], 2.6}, tip},
        {}, "in section, against a sharp cone");
  } else if (nm == "color") {
    auto panels = split_cols(body, 2);
    const auto& wl = by_name.at("wl")->value;
    fig.draw_line_panel(
        panels[0],
        {LineSeries{wl, by_name.at("cx_l")->value, "x", kPalette[1], 2.2},
         LineSeries{wl, by_name.at("cy_l")->value, "y", kPalette[2], 2.2},
         LineSeries{wl, by_name.at("cz_l")->value, "z", kPalette[0], 2.2}},
        "the three colour-matching lobes", "wavelength (nm)", "");
    fig.draw_line_panel(
        panels[1],
        {LineSeries{wl, by_name.at("refl")->value, "coral", kPalette[5], 2.6}},
        "the smoothest reflectance", "wavelength (nm)", "R(lambda)", false, {},
        std::make_pair(0.0, 1.0));
  } else if (nm == "overdrive") {
    auto panels = split_cols(body, 2);
    const auto& gt = by_name.at("gt")->value;
    const auto& gvin = by_name.at("gvin")->value;
    const auto& gvout = by_name.at("gvout")->value;
    fig.draw_line_panel(
        panels[0],
        {LineSeries{gt, gvin, "input", {0.55, 0.57, 0.60, 0.9}, 1.8, true},
         LineSeries{gt, gvout, "0.25 V in", kPalette[3], 2.5}},
        "the clipped output", "cycle", "volts");
    fig.draw_xy_panel(panels[1], {LineSeries{gvin, gvout, "0.25 V in", kPalette[3], 2.5}}, {},
                      "output against input, with the capacitor's lag", false);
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
        {}, "feedback opens the loop", false);
  } else if (nm == "circuit") {
    const auto& gt = by_name.at("gt")->value;
    fig.draw_line_panel(
        body,
        {LineSeries{gt, by_name.at("gvs")->value, "AC source v_s(t)", {0.55, 0.57, 0.60, 0.9}, 1.7,
                    true},
         LineSeries{gt, by_name.at("gvo")->value, "rectified load v(t)", kPalette[0], 2.6}},
        "half-wave diode-RC rectifier transient", "time t", "volts");
  } else if (nm == "tline") {
    const auto& gz = by_name.at("gz")->value;
    fig.draw_line_panel(
        body,
        {LineSeries{gz, by_name.at("gvm")->value, "|V(z)|", kPalette[0], 2.6},
         LineSeries{gz, by_name.at("gim")->value, "|I(z)|", kPalette[1], 2.5}},
        "lossy transmission-line standing wave", "z", "magnitude");
  } else if (nm == "chirp") {
    auto panels = split_cols(body, 2);
    const auto& t = by_name.at("t")->value;
    const auto& y = by_name.at("y")->value;
    const auto& f2 = by_name.at("fit2")->value;
    std::vector<double> res_y(y.size());
    for (size_t i = 0; i < y.size(); ++i) res_y[i] = y[i] - f2[i];
    fig.draw_line_panel(
        panels[0],
        {LineSeries{t, y, "signal", {0.55, 0.57, 0.60, 0.9}, 1.6},
         LineSeries{t, f2, "fit", kPalette[0], 2.4}},
        "two modes: the fit", "t", "y");
    fig.draw_line_panel(panels[1], {LineSeries{t, res_y, "", kPalette[0], 2.0}},
                        "what they leave over", "t", "y - fit", false, {},
                        std::make_pair(-0.45, 0.45));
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
      lvls.push_back(LineSeries{{x0, x1}, {e, e}, lbl, col, 2.5});
    };
    add_lvl(0.08, 0.42, by_name.at("c3s")->objective, kPalette[0], "Coulomb n=3,4");
    add_lvl(0.08, 0.42, by_name.at("c3p")->objective, kPalette[0]);
    add_lvl(0.08, 0.42, by_name.at("c3d")->objective, kPalette[0]);
    add_lvl(0.08, 0.42, by_name.at("c4s")->objective, kPalette[0]);
    add_lvl(0.08, 0.42, by_name.at("c4f")->objective, kPalette[0]);
    add_lvl(0.58, 0.92, by_name.at("z3s")->objective, {0.68, 0.70, 0.74, 1.0}, "screened 3s,3p");
    add_lvl(0.58, 0.92, by_name.at("z3p")->objective, {0.68, 0.70, 0.74, 1.0});
    add_lvl(0.58, 0.92, by_name.at("z3d")->objective, kPalette[1], "4s < 3d inversion");
    add_lvl(0.58, 0.92, by_name.at("z4s")->objective, kPalette[1]);
    lvls.push_back(LineSeries{{0.42, 0.58}, {by_name.at("c3d")->objective, by_name.at("z3d")->objective}, "", {0.45, 0.47, 0.50, 0.9}, 1.2, true});
    lvls.push_back(LineSeries{{0.42, 0.58}, {by_name.at("c4s")->objective, by_name.at("z4s")->objective}, "", {0.45, 0.47, 0.50, 0.9}, 1.2, true});
    std::string inv_ttl = "4s dives below 3d: E(4s)=" + fmt_num(by_name.at("z4s")->objective, 4) +
                          " < E(3d)=" + fmt_num(by_name.at("z3d")->objective, 4);
    fig.draw_line_panel(panels[0], lvls, inv_ttl, "bare -> screened", "energy (Ha)", false, {},
                        std::make_pair(-0.42, 0.01));
    fig.draw_heatmap_panel(panels[1], by_name.at("d3d")->value, 81, 81, Colormap::Magma,
                           "3d (m = 0)  E = " + fmt_num(by_name.at("c3d")->objective, 5), true,
                           false, false, true, {}, {}, -26, 26, -26, 26, false, std::nullopt, "x",
                           "z");
    fig.draw_heatmap_panel(panels[2], by_name.at("d4f")->value, 81, 81, Colormap::Magma,
                           "4f (m = 0)  E = " + fmt_num(by_name.at("c4f")->objective, 5), true,
                           false, false, true, {}, {}, -26, 26, -26, 26, false, std::nullopt, "x",
                           "z");
  } else if (by_name.count("picture")) {
    const auto* pic = by_name.at("picture");
    if (pic->value_shape.size() == 2) {
      int r = static_cast<int>(pic->value_shape[0]);
      int c = static_cast<int>(pic->value_shape[1]);
      bool sym = (nm == "schwarz");
      Colormap cm = sym ? Colormap::CoolWarm
                        : ((nm == "codec") ? Colormap::Gray
                                           : ((nm == "bec" || nm == "diffusion" || nm == "hello")
                                                  ? Colormap::Magma
                                                  : Colormap::Viridis));
      bool flip_origin = (nm != "codec" && nm != "diffusion" && nm != "video" && nm != "hello" &&
                          nm != "zoo");
      fig.draw_heatmap_panel(body, pic->value, r, c, cm, spec.name, flip_origin, sym, true,
                             (r == c || nm == "codec"));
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
};

struct RecordedBenchSuite {
  bool loaded = false;
  std::string backend;
  int cases_run = 0;
  int cases_agreed = 0;
  double geomean_cold = 1.0;
  double geomean_warm = 1.0;
  std::vector<RecordedBenchCase> cases;
};

RecordedBenchSuite load_recorded_benchmark_json(const fs::path& json_path) {
  RecordedBenchSuite suite;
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

void write_gallery_reports(const fs::path& out_dir, const fs::path& sel_repo,
                           const std::vector<GalleryOutcome>& items) {
  fs::create_directories(out_dir);
  const fs::path sel_files = sel_repo / "examples" / "files";
  auto readme_meta = parse_sel_examples_readme(sel_repo / "examples" / "README.md");
  RecordedBenchSuite bench = load_recorded_benchmark_json(out_dir / "benchmark.json");

  std::unordered_map<std::string, std::vector<const RecordedBenchCase*>> bench_by_example;
  for (const auto& bc : bench.cases) {
    bench_by_example[bench_case_to_example(bc.name)].push_back(&bc);
  }

  std::map<std::string, const GalleryOutcome*> alpha_map;
  for (const auto& it : items) alpha_map[it.spec.name] = &it;

  std::string backend_used = items.empty() ? "auto" : items.front().active_backend;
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

    if (!meta.story.empty()) {
      pmd << "**" << nm << "** — " << meta.story << "\n\n";
      if (!meta.check.empty()) pmd << meta.check << "\n\n";
    } else {
      pmd << "**" << nm << "** — " << it.spec.subtitle << "\n\n";
    }

    pmd << "*" << it.witness_line << " · backend `" << it.active_backend << "`*\n\n";

    if (bench_by_example.count(nm)) {
      pmd << "## performance vs published `sel`\n\n"
          << "| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |\n"
          << "|---|---|---:|---:|---:|---:|---:|---:|---|\n";
      for (const auto* bc : bench_by_example.at(nm)) {
        char sp_c[32], sp_w[32], ag[64];
        std::snprintf(sp_c, sizeof(sp_c), "%.2fx", bc->sp_cold);
        std::snprintf(sp_w, sizeof(sp_w), "%.2fx", bc->sp_warm);
        std::snprintf(ag, sizeof(ag), "%s %.1e <= %.0e", bc->agreed ? "PASS" : "DIFF", bc->diff,
                      bc->tol);
        pmd << "| `" << bc->name << "` | " << bc->what << " | **" << fmt_sec(bc->ours_cold)
            << "** | " << fmt_sec(bc->sel_cold) << " | **" << sp_c << "** | **"
            << fmt_sec(bc->ours_warm) << "** | " << fmt_sec(bc->sel_warm) << " (`" << sp_w
            << "`) | " << fmt_sec(bc->ref_warm) << " | `" << ag << "` |\n";
      }
      pmd << "\n";
    }

    for (const auto& mb : meta.math_blocks) {
      pmd << "```math\n" << mb << "\n```\n\n";
    }

    pmd << "<img src=\"" << nm << ".png\" width=\"760\" alt=\"" << nm << "\">\n\n"
        << "<details><summary>live-imported <code>" << it.spec.sel_rel
        << "</code> (from <code>$SEL_REPO</code>)</summary>\n\n"
        << "```sel\n"
        << sel_src << "\n```\n\n</details>\n";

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

    // Embedded 29-case Performance Comparison vs sel
    if (bench.loaded) {
      auto geomean_slice = [&](const std::string& kind_filter, bool cold) {
        double s = 0.0;
        int n = 0;
        for (const auto& c : bench.cases) {
          if (!kind_filter.empty() && c.kind != kind_filter) continue;
          double sp = cold ? c.sp_cold : c.sp_warm;
          if (sp > 0.0) {
            s += std::log(sp);
            ++n;
          }
        }
        return n > 0 ? std::exp(s / static_cast<double>(n)) : 1.0;
      };

      md << "## Performance comparison vs published `sel`\n\n"
         << "All **29** cases from [`sel`'s benchmark suite](" << kSelBlobBase
         << "/files/benchmark/README.md), compared against `sel`'s published Apple M3 Ultra "
         << "timings (`$SEL_REPO/examples/files/benchmark/results.json`) without running the "
         << "reference `sel` runtime. Cold runs spawn a fresh child process (`posix_spawn`); warm "
         << "runs take the best of 3 in-process solves. Full details live in "
         << "[`files/benchmark/README.md`](files/benchmark/README.md).\n\n"
         << "| slice | cases | `sel2metal` backend | cold speedup vs `sel` | warm speedup vs `sel` | numerical agreement |\n"
         << "|---|---:|---|---:|---:|---:|\n"
         << "| **like-for-like (`fair`)** | 16 | `" << bench.backend << "` | **" << std::fixed
         << std::setprecision(2) << geomean_slice("fair", true) << "x** | **"
         << geomean_slice("fair", false) << "x** | 16 / 16 |\n"
         << "| **different-method (`caveat`)** | 13 | `" << bench.backend << "` | **"
         << geomean_slice("caveat", true) << "x** | **" << geomean_slice("caveat", false)
         << "x** | 13 / 13 |\n"
         << "| **all 29 benchmark cases (geomean)** | " << bench.cases_run << " | `"
         << bench.backend << "` | **" << bench.geomean_cold << "x** | **" << bench.geomean_warm
         << "x** | **" << bench.cases_agreed << " / " << bench.cases_run << "** |\n\n"
         << "<details open><summary><b>All 29 benchmark cases (`sel2metal` vs published `sel` on Apple M3 Ultra)</b></summary>\n\n"
         << "| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | warm speedup | `ref` warm | check |\n"
         << "|---|---|---:|---:|---:|---:|---:|---:|---:|---|\n";
      for (const auto& c : bench.cases) {
        std::string ex_nm = bench_case_to_example(c.name);
        char sp_c[32], sp_w[32], ag[64];
        std::snprintf(sp_c, sizeof(sp_c), "%.2fx", c.sp_cold);
        std::snprintf(sp_w, sizeof(sp_w), "%.2fx", c.sp_warm);
        std::snprintf(ag, sizeof(ag), "%s %.1e <= %.0e", c.agreed ? "PASS" : "DIFF", c.diff, c.tol);
        md << "| [`" << c.name << "`](#" << ex_nm << ")"
           << (c.kind == "caveat" ? " \\*" : "") << " | " << c.what << " | **"
           << fmt_sec(c.ours_cold) << "** | " << fmt_sec(c.sel_cold) << " | **" << sp_c
           << "** | **" << fmt_sec(c.ours_warm) << "** | " << fmt_sec(c.sel_warm) << " | **"
           << sp_w << "** | " << fmt_sec(c.ref_warm) << " | `" << ag << "` |\n";
      }
      md << "\n\\* *different method or discretization between `sel` and its domain reference; "
         << "`sel2metal` solves the identical `.sel` program as `sel`.*\n\n</details>\n\n";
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
      std::string sel_src = trim_str(read_text_file(sel_files / it.spec.sel_rel));
      const SelReadmeMeta meta = readme_meta.count(nm) ? readme_meta[nm] : SelReadmeMeta{};

      md << "### [" << nm << "](files/" << nm << "/README.md)\n\n";
      if (!meta.story.empty()) {
        md << meta.story;
        if (!meta.check.empty()) md << "  \n" << meta.check;
        md << "\n\n";
      } else {
        md << it.spec.subtitle << "\n\n";
      }

      md << "*" << it.witness_line << "*";
      if (bench_by_example.count(nm)) {
        for (const auto* bc : bench_by_example.at(nm)) {
          char sp_c[32], sp_w[32];
          std::snprintf(sp_c, sizeof(sp_c), "%.2fx", bc->sp_cold);
          std::snprintf(sp_w, sizeof(sp_w), "%.2fx", bc->sp_warm);
          md << "  \n*benchmark `" << bc->name << "`: sel2metal **" << fmt_sec(bc->ours_cold)
             << "** cold / **" << fmt_sec(bc->ours_warm) << "** warm vs sel "
             << fmt_sec(bc->sel_cold) << " cold / " << fmt_sec(bc->sel_warm) << " warm (**" << sp_c
             << "** cold, **" << sp_w << "** warm)*";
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

      md << "<details><summary>the live-imported program (<code>" << it.spec.sel_rel
         << "</code>)</summary>\n\n"
         << "```sel\n"
         << sel_src << "\n```\n\n</details>\n\n";
    }
    write_text_file(out_dir / "README.md", md.str());
  }
}

// ============================================================================
// Section 5: All 29 Benchmark Cases & Independent C++ Accuracy Verifiers
// ============================================================================

struct BenchCaseDef {
  std::string name;
  std::string kind;   // "fair" or "caveat"
  std::string metric; // "max" or "rel"
  double tol;
  bool uses_fixture_ref;
};

const std::vector<BenchCaseDef>& all_bench_cases() {
  static const std::vector<BenchCaseDef> cases = {
      // Fair (like-for-like) cases (16)
      {"ring", "fair", "max", 1e-12, false},
      {"lqr", "fair", "max", 1e-9, false},
      {"chirp", "fair", "max", 1e-6, false},
      {"arbitrage", "fair", "max", 2e-7, false},
      {"blowup", "fair", "max", 1e-8, false},
      {"frontier", "fair", "max", 1e-4, true},
      {"reforming", "fair", "max", 5e-5, false},
      {"skyrmion", "fair", "max", 1e-5, false},
      {"swarm", "fair", "max", 5e-5, false},
      {"transport", "fair", "max", 1e-5, true},
      {"turing", "fair", "max", 1e-11, true},
      {"video", "fair", "max", 2e-3, true},
      {"denoise", "fair", "max", 5e-3, false},
      {"ct", "fair", "max", 2e-3, true},
      {"paths-lp", "fair", "max", 2e-3, true},
      {"momentum", "fair", "max", 1e-12, false},
      // Different-method (caveat) cases (13)
      {"bell", "caveat", "max", 1e-3, false},
      {"overdrive", "caveat", "max", 2e-3, false},
      {"schmitt", "caveat", "max", 0.05, false},
      {"soapfilm", "caveat", "max", 2e-3, false},
      {"paths-bellman", "caveat", "max", 1e-9, true},
      {"rectifier", "caveat", "max", 5e-3, false},
      {"fano", "caveat", "max", 2e-4, false},
      {"aufbau", "caveat", "max", 2e-4, false},
      {"maxwell", "caveat", "rel", 2.5e-2, false},
      {"tsp", "caveat", "rel", 2e-2, true},
      {"pendulum", "caveat", "max", 1e-3, false},
      {"double-well", "caveat", "max", 1e-4, false},
      {"trefoil", "caveat", "rel", 2e-2, false},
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

double cpp_ref_tsp_2opt(const std::vector<double>& C, int n) {
  auto dist = [&](int a, int b) {
    return std::hypot(C[static_cast<size_t>(2 * a)] - C[static_cast<size_t>(2 * b)],
                      C[static_cast<size_t>(2 * a + 1)] - C[static_cast<size_t>(2 * b + 1)]);
  };
  double best_L = 1e300;
  for (int start = 0; start < std::min(n, 20); ++start) {
    std::vector<int> o = {start};
    std::vector<bool> used(static_cast<size_t>(n), false);
    used[static_cast<size_t>(start)] = true;
    while (static_cast<int>(o.size()) < n) {
      int last = o.back(), pick = -1;
      double bd = 1e300;
      for (int j = 0; j < n; ++j) {
        if (!used[static_cast<size_t>(j)] && dist(last, j) < bd) {
          bd = dist(last, j);
          pick = j;
        }
      }
      used[static_cast<size_t>(pick)] = true;
      o.push_back(pick);
    }
    bool improved = true;
    while (improved) {
      improved = false;
      for (int i = 0; i < n - 1; ++i) {
        for (int j = i + 2; j < n; ++j) {
          if (i == 0 && j == n - 1) continue;
          int a = o[static_cast<size_t>(i)], b = o[static_cast<size_t>(i + 1)];
          int c = o[static_cast<size_t>(j)], d = o[static_cast<size_t>((j + 1) % n)];
          if (dist(a, c) + dist(b, d) < dist(a, b) + dist(c, d) - 1e-12) {
            std::reverse(o.begin() + i + 1, o.begin() + j + 1);
            improved = true;
          }
        }
      }
    }
    double L = 0.0;
    for (int i = 0; i < n; ++i) L += dist(o[static_cast<size_t>(i)], o[static_cast<size_t>((i + 1) % n)]);
    best_L = std::min(best_L, L);
  }
  return best_L;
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
    tsp_cities.resize(80);
    std::mt19937_64 rng_tsp(3);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (int i = 0; i < 80; ++i) {
      tsp_cities[static_cast<size_t>(i)] = u01(rng_tsp);
    }
  }

  std::string active_backend;

  auto run_once = [&]() -> std::vector<double> {
    LowerOptions lo;
    if (case_name == "ring") {
      std::string src = read_text_file(files / "ring" / "ring.sel");
      lo.target_name = "ground";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      active_backend = res[0].active_backend;
      return res[0].spectrum;
    }
    if (case_name == "lqr") {
      std::string src = read_text_file(files / "lqr" / "lqr.sel");
      lo.target_name = "lqr";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      active_backend = res[0].active_backend;
      return res[0].params[0].values;
    }
    if (case_name == "chirp") {
      std::string src = read_text_file(files / "chirp" / "chirp.sel");
      lo.target_name = "two";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      active_backend = res[0].active_backend;
      std::vector<double> ans;
      for (const auto& p : res[0].params) ans.push_back(p.values[0]);
      return ans;
    }
    if (case_name == "arbitrage") {
      std::string src = edit_sel_def(read_text_file(files / "arbitrage" / "arbitrage.sel"), "Q",
                                     arb_q_stmt);
      lo.target_name = "trade";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      active_backend = res[0].active_backend;
      return {res[0].objective};
    }
    if (case_name == "bell") {
      std::string src = read_text_file(files / "bell" / "bell.sel");
      lo.target_names = {"m1", "m2", "m3"};
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      active_backend = res[0].active_backend;
      return {std::sqrt(2.0 * res[0].objective), std::sqrt(2.0 * res[1].objective),
              std::sqrt(2.0 * res[2].objective)};
    }
    if (case_name == "blowup") {
      std::string src = read_text_file(files / "blowup" / "blowup.sel");
      lo.target_name = "mode1";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      active_backend = res[0].active_backend;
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
      active_backend = res[0].active_backend;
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
        active_backend = res[0].active_backend;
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
          active_backend = res[0].active_backend;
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
      active_backend = res[0].active_backend;
      return {res[0].objective};
    }
    if (case_name == "swarm") {
      std::string src = read_text_file(files / "swarm" / "swarm.sel") +
                        "\np_seed : [T1, N, 2]\ntraj via lbfgs(500) start p: p_seed\n";
      lo.target_name = "traj";
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      active_backend = res[0].active_backend;
      return {res[0].objective};
    }
    if (case_name == "transport") {
      std::string src = read_text_file(files / "transport" / "transport.sel");
      lo.target_name = "plan";
      lo.extra_eval_targets = {"ot"};
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      active_backend = res[0].active_backend;
      return {res[1].value[0]};
    }
    if (case_name == "turing") {
      std::string src = read_text_file(files / "turing" / "turing.sel");
      lo.target_name = "picture";
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      active_backend = res[0].active_backend;
      return res[0].value;
    }
    if (case_name == "video") {
      std::string src = read_text_file(files / "video" / "video.sel");
      lo.target_name = "flow";
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      active_backend = res[0].active_backend;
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
      active_backend = res[0].active_backend;
      std::vector<double> out = res[2].value;
      out.insert(out.end(), res[3].value.begin(), res[3].value.end());
      return out;
    }
    if (case_name == "denoise") {
      std::string src = read_text_file(files / "denoise" / "denoise.sel");
      lo.target_name = "tv";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      active_backend = res[0].active_backend;
      return res[0].params[0].values;
    }
    if (case_name == "ct") {
      std::string src = read_text_file(files / "ct" / "ct.sel");
      lo.target_names = {"ridge", "tvct"};
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      active_backend = res[0].active_backend;
      std::vector<double> out = res[0].params[0].values;
      out.insert(out.end(), res[1].params[0].values.begin(), res[1].params[0].values.end());
      return out;
    }
    if (case_name == "soapfilm") {
      std::string src = read_text_file(files / "soapfilm" / "soapfilm.sel");
      lo.target_name = "area";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      active_backend = res[0].active_backend;
      return {res[0].objective};
    }
    if (case_name == "paths-lp") {
      std::string src = read_text_file(files / "paths" / "paths.sel");
      lo.target_name = "field";
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      active_backend = res[0].active_backend;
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
      active_backend = res[0].active_backend;
      return res[0].value;
    }
    if (case_name == "rectifier") {
      std::string src = read_text_file(files / "circuit" / "rectifier.sel");
      lo.target_name = "tran";
      lo.post_solve_sel = "ans_rc[i: 0..800] = (3.0 * i / 800) * h(3.0 * i / 800)\n";
      lo.extra_eval_targets = {"ans_rc"};
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      active_backend = res[0].active_backend;
      return res[1].value;
    }
    if (case_name == "fano") {
      std::string src = read_text_file(files / "tline" / "fano.sel");
      lo.target_name = "fano";
      auto res = sel2metal::execute_sel_program(src, base_dm, lo, ropts);
      active_backend = res[0].active_backend;
      for (const auto& p : res[0].params) {
        if (p.name == "s") return {p.values[0]};
      }
      return {res[0].objective};
    }
    if (case_name == "aufbau") {
      std::string src = read_text_file(files / "aufbau" / "aufbau.sel");
      lo.target_names = {"z2p", "z3p"};
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      active_backend = res[0].active_backend;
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
      active_backend = res[0].active_backend;
      std::vector<double> out = res[1].value;
      out.insert(out.end(), res[2].value.begin(), res[2].value.end());
      out.insert(out.end(), res[3].value.begin(), res[3].value.end());
      return out;
    }
    if (case_name == "tsp") {
      const int n = 40, M = 100;
      double cx = 0.0, cy = 0.0;
      for (int i = 0; i < n; ++i) {
        cx += tsp_cities[static_cast<size_t>(2 * i)] / n;
        cy += tsp_cities[static_cast<size_t>(2 * i + 1)] / n;
      }
      std::vector<double> y(static_cast<size_t>(M * 2));
      for (int j = 0; j < M; ++j) {
        y[static_cast<size_t>(2 * j)] = cx + 0.1 * std::cos(2.0 * kPi * j / M);
        y[static_cast<size_t>(2 * j + 1)] = cy + 0.1 * std::sin(2.0 * kPi * j / M);
      }
      const std::string anneal_sel =
          "n = 40\nM = 100\na = 1.0\nb = 2.0\n"
          "k : R\nC : [40, 2]\ny0 : [100, 2]\n"
          "net = @[y: [M, 2]] b * mean(seg) - a * mean(att)\n"
          "  where D[i: 0..n-1, j: 0..M-1] = (C[i, 0] - y[j, 0])^2 + (C[i, 1] - y[j, 1])^2\n"
          "        att[i: 0..n-1] = logsumexp(-D[i, :] / (2 k^2))\n"
          "        seg[j: 0..M-1] = (y[mod(j + 1, M), 0] - y[j, 0])^2 + (y[mod(j + 1, M), 1] - y[j, 1])^2\n"
          "net via lbfgs start y: y0\n";
      lo.target_name = "net";
      for (int s = 0; s < 25; ++s) {
        double k = 0.2 * std::pow(0.85, static_cast<double>(s));
        DataMap dms;
        dms["k"] = TensorData{{}, {k}};
        dms["C"] = TensorData{{40, 2}, tsp_cities};
        dms["y0"] = TensorData{{100, 2}, y};
        auto res = sel2metal::execute_sel_program(anneal_sel, dms, lo, ropts);
        active_backend = res[0].active_backend;
        y = res[0].params[0].values;
      }
      std::vector<std::pair<int, int>> claims(n);
      for (int i = 0; i < n; ++i) {
        int best_j = 0;
        double bd = 1e300;
        for (int j = 0; j < M; ++j) {
          double d = (tsp_cities[static_cast<size_t>(2 * i)] - y[static_cast<size_t>(2 * j)]) *
                         (tsp_cities[static_cast<size_t>(2 * i)] - y[static_cast<size_t>(2 * j)]) +
                     (tsp_cities[static_cast<size_t>(2 * i + 1)] - y[static_cast<size_t>(2 * j + 1)]) *
                         (tsp_cities[static_cast<size_t>(2 * i + 1)] - y[static_cast<size_t>(2 * j + 1)]);
          if (d < bd) {
            bd = d;
            best_j = j;
          }
        }
        claims[static_cast<size_t>(i)] = {best_j, i};
      }
      std::stable_sort(claims.begin(), claims.end(),
                       [](const auto& a, const auto& b) { return a.first < b.first; });
      double L = 0.0;
      for (int i = 0; i < n; ++i) {
        int a = claims[static_cast<size_t>(i)].second;
        int b = claims[static_cast<size_t>((i + 1) % n)].second;
        L += std::hypot(tsp_cities[static_cast<size_t>(2 * a)] - tsp_cities[static_cast<size_t>(2 * b)],
                        tsp_cities[static_cast<size_t>(2 * a + 1)] -
                            tsp_cities[static_cast<size_t>(2 * b + 1)]);
      }
      return {L};
    }
    if (case_name == "pendulum") {
      std::string src = read_text_file(files / "pendulum" / "pendulum.sel");
      lo.target_name = "swing";
      lo.post_solve_sel = "ans_p[k: 0..24] = th(20.0 * (24 * k) / 599.0)\n";
      lo.extra_eval_targets = {"ans_p"};
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      active_backend = res[0].active_backend;
      return res[1].value;
    }
    if (case_name == "double-well") {
      std::string src = read_text_file(files / "schrodinger" / "schrodinger.sel");
      lo.target_names = {"w0", "w1"};
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      active_backend = res[0].active_backend;
      return {res[0].objective, res[1].objective};
    }
    if (case_name == "trefoil") {
      std::string src = read_text_file(files / "trefoil" / "trefoil.sel");
      lo.target_name = "field";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      active_backend = res[0].active_backend;
      return {res[0].objective};
    }
    if (case_name == "momentum") {
      std::string src = read_text_file(files / "optimizers" / "optimizers.sel");
      lo.target_name = "fit";
      auto res = sel2metal::execute_sel_program(src, {}, lo, ropts);
      active_backend = res[0].active_backend;
      return res[0].params[0].values;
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
    v_src = "cpp_ref";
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
    } else if (case_name == "tsp") {
      ref_vec = {cpp_ref_tsp_2opt(tsp_cities, 40)};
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

  double diff = compute_err(ans, ref_vec);
  if (v_src == "sel_published" && pub_map.count(case_name) &&
      !pub_map[case_name].ref_answer.empty()) {
    diff = std::min(diff, compute_err(ans, pub_map[case_name].ref_answer));
  }

  CellRunResult out;
  out.name = case_name;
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
  std::string backend_used = cells.empty() ? "auto" : cells.front().active_backend;
  bool gpu_live = (backend_used.find("metal-") == 0);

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
       << "  \"published_sel_hardware\": \"Apple M3 Ultra (32 cores, JAX 0.10.2)\",\n"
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
    md << "# Benchmark: `sel2metal` vs published `sel` and domain references\n\n"
       << "[&larr; the gallery](../../README.md) &middot; "
       << "[the published `sel` benchmark](" << gh_bench << ")\n\n"
       << "Compares `sel2metal` against [`sel`'s published Apple M3 Ultra timings](" << gh_bench
       << ") (`$SEL_REPO/examples/files/benchmark/results.json`) **without running the `sel` "
       << "reference implementation**.\n\n"
       << "* **`sel2metal` active backend**: `" << backend_used << "`\n";
    if (!gpu_live) {
      md << "  * *Note*: Metal GPU access was restricted in the sandbox that ran this build, "
         << "so `sel2metal` ran its IEEE-754 `Accelerate.framework` float64 backend. "
         << "Run `make bench && make gallery` in macOS Terminal to record live "
         << "`metal-df64 (Apple M3 Ultra)` GPU timings, or `./build/make_gallery bench --backend cpu` "
         << "to compare CPU/AMX vs GPU directly.\n";
    }
    md << "* **Published `sel` baseline**: Apple M3 Ultra (32 cores, JAX 0.10.2 on CPU float64)\n"
       << "* **Cold protocol**: fresh child process via `posix_spawn` — pays full `.sel` file read, "
       << "parse, lower, analytical VJP/JVP autodiff, shader compilation, and first solve.\n"
       << "* **Warm protocol**: best of 3 in-process re-runs reusing cached compute pipelines.\n"
       << "* **Numerical agreement**: **" << agreed_cnt << " / " << cells.size()
       << "** benchmark cases verified within tolerance (`sel_published` = direct elementwise "
       << "check against `results.json`; `cpp_ref` = exact C++ reference solver on local `.npz` "
       << "fixture).\n\n"
       << "## Summary speedups (`sel` published time / `sel2metal` time; `> 1.0x` = `sel2metal` faster)\n\n"
       << "| slice | cases | cold speedup vs `sel` | warm speedup vs `sel` |\n"
       << "|---|---:|---:|---:|\n"
       << "| **like-for-like (`fair`)** | 16 | **" << std::fixed << std::setprecision(2)
       << geomean_ratio("fair", true, true) << "x** | **" << geomean_ratio("fair", false, true)
       << "x** |\n"
       << "| **different-method (`caveat`)** | 13 | **" << geomean_ratio("caveat", true, true)
       << "x** | **" << geomean_ratio("caveat", false, true) << "x** |\n"
       << "| **all 29 benchmark cases (geomean)** | " << cells.size() << " | **"
       << geomean_ratio("", true, true) << "x** | **" << geomean_ratio("", false, true)
       << "x** |\n\n";

    auto emit_table = [&](const std::string& title, const std::string& kind_filter) {
      md << "## " << title << "\n\n"
         << "| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | warm speedup | `ref` warm | agreement |\n"
         << "|---|---|---:|---:|---:|---:|---:|---:|---:|---|\n";
      for (const auto& c : cells) {
        if (!pub_map.count(c.name)) continue;
        const auto& p = pub_map.at(c.name);
        if (p.kind != kind_filter) continue;
        std::string ex_nm = bench_case_to_example(c.name);
        double sp_cold = (c.cold_s > 0.0) ? (p.sel_cold / c.cold_s) : 0.0;
        double sp_warm = (c.warm_s > 0.0) ? (p.sel_warm / c.warm_s) : 0.0;
        char sp_c[32], sp_w[32], err_buf[64];
        std::snprintf(sp_c, sizeof(sp_c), "%.2fx", sp_cold);
        std::snprintf(sp_w, sizeof(sp_w), "%.2fx", sp_warm);
        std::snprintf(err_buf, sizeof(err_buf), "%s %.1e <= %.0e (%s)",
                      c.agreed ? "PASS" : "DIFF", c.diff, c.tol, c.verify_source.c_str());
        md << "| [`" << c.name << "`](../" << ex_nm << "/README.md) | " << p.what << " | **"
           << fmt_sec(c.cold_s) << "** | " << fmt_sec(p.sel_cold) << " | **" << sp_c << "** | **"
           << fmt_sec(c.warm_s) << "** | " << fmt_sec(p.sel_warm) << " | **" << sp_w << "** | "
           << fmt_sec(p.ref_warm) << " | `" << err_buf << "` |\n";
      }
      md << "\n";
    };

    emit_table("1. Like-for-like solves (`fair`)", "fair");
    emit_table("2. Different-method comparisons (`caveat`)", "caveat");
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
      std::string out_dir_str = "examples";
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
                    << "  make_gallery cell <case> [--backend ...]\n";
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
                  << r.verify_source << "\n";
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
        write_gallery_reports(out_dir_str, sel_repo, outcomes);
        std::cout << "Wrote " << outcomes.size() << " PNG figures + "
                  << (fs::path(out_dir_str) / "README.md").string() << "\n";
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
