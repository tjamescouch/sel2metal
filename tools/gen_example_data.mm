#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include "data_loader.hpp"
#include "ir.hpp"
#include "npz.hpp"

#include <pwd.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using sel2metal::DataMap;
using sel2metal::Shape;
using sel2metal::TensorData;

constexpr double kPi = 3.14159265358979323846;

TensorData scalar_td(double v) { return TensorData{{}, {v}}; }

TensorData vec_td(std::vector<double> vals) {
  int64_t n = static_cast<int64_t>(vals.size());
  return TensorData{{n}, std::move(vals)};
}

TensorData normal_td(std::mt19937_64& rng, const Shape& shape, double mean = 0.0,
                     double sd = 1.0) {
  int64_t n = sel2metal::shape_numel(shape);
  std::normal_distribution<double> dist(mean, sd);
  std::vector<double> vals(static_cast<size_t>(n));
  for (double& v : vals) v = dist(rng);
  return TensorData{shape, std::move(vals)};
}

TensorData zeros_td(const Shape& shape) {
  int64_t n = sel2metal::shape_numel(shape);
  return TensorData{shape, std::vector<double>(static_cast<size_t>(n), 0.0)};
}

TensorData ones_td(const Shape& shape, double fill = 1.0) {
  int64_t n = sel2metal::shape_numel(shape);
  return TensorData{shape, std::vector<double>(static_cast<size_t>(n), fill)};
}

TensorData linspace_td(double a, double b, int64_t n) {
  std::vector<double> vals(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    double t = (n <= 1) ? 0.0 : static_cast<double>(i) / static_cast<double>(n - 1);
    vals[static_cast<size_t>(i)] = a + t * (b - a);
  }
  return TensorData{{n}, std::move(vals)};
}

bool should_write(const fs::path& p, bool force) {
  std::error_code ec;
  if (force) return true;
  return !fs::exists(p, ec);
}

void save_npz(const fs::path& p, const DataMap& m) {
  fs::create_directories(p.parent_path());
  sel2metal::write_npz_uncompressed(p.string(), m);
}

bool read_f32_bin(const fs::path& p, size_t expected_elems, std::vector<double>& out) {
  std::error_code ec;
  if (!fs::exists(p, ec)) return false;
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return false;
  std::vector<float> buf(expected_elems);
  ifs.read(reinterpret_cast<char*>(buf.data()),
           static_cast<std::streamsize>(expected_elems * sizeof(float)));
  if (static_cast<size_t>(ifs.gcount()) != expected_elems * sizeof(float)) return false;
  out.resize(expected_elems);
  for (size_t i = 0; i < expected_elems; ++i) out[i] = static_cast<double>(buf[i]);
  return true;
}

fs::path find_sibling_sellab() {
  std::vector<fs::path> cands = {"../sellab"};
  if (const char* home = std::getenv("HOME")) {
    if (*home) cands.push_back(fs::path(home) / "dev" / "sellab");
  }
  if (struct passwd* pw = getpwuid(getuid())) {
    if (pw->pw_dir && *pw->pw_dir) cands.push_back(fs::path(pw->pw_dir) / "dev" / "sellab");
  }
  std::error_code ec;
  for (const auto& c : cands) {
    if (fs::exists(c / "examples", ec)) return c;
  }
  return {};
}

// Loads Grace Hopper sample portrait in grayscale [0, 1] via macOS ImageIO if present on disk.
bool try_load_grace_hopper_gray(std::vector<double>& pixels, int& H, int& W) {
  // matplotlib ships the photograph. Every Python environment near sel,
  // sellab or this checkout is looked in, not only the first sellab found: a
  // sellab checkout without one used to hide the next that had it, and the
  // stand-in was drawn in the portrait's place with nothing said.
  std::error_code ec;
  std::vector<fs::path> roots;
  if (const char* given = std::getenv("SEL2METAL_PORTRAIT")) {
    if (*given && fs::exists(given, ec)) roots.push_back(given);
  }
  auto add_envs = [&](const fs::path& dir) {
    if (dir.empty()) return;
    roots.push_back(dir / ".venv");
    roots.push_back(dir.parent_path() / ".venv");
  };
  add_envs("../sellab");
  if (const char* sel = std::getenv("SEL_REPO")) {
    if (*sel) add_envs(fs::absolute(sel, ec));
  }
  add_envs("../sel");
  if (const char* home = std::getenv("HOME")) {
    if (*home) {
      add_envs(fs::path(home) / "dev" / "sellab");
      add_envs(fs::path(home) / "dev" / "sel");
    }
  }
  fs::path found;
  for (const auto& root : roots) {
    if (!found.empty()) break;
    if (fs::is_regular_file(root, ec)) {   // SEL2METAL_PORTRAIT names the file itself
      found = root;
      break;
    }
    if (!fs::exists(root / "lib", ec)) continue;
    for (const auto& entry : fs::directory_iterator(root / "lib", ec)) {
      if (!entry.is_directory(ec)) continue;
      fs::path cand = entry.path() / "site-packages" / "matplotlib" / "mpl-data" / "sample_data" /
                      "grace_hopper.jpg";
      if (fs::exists(cand, ec)) {
        found = cand;
        break;
      }
    }
  }
  if (found.empty()) {
    std::cerr << "gen_example_data: matplotlib's grace_hopper.jpg was not found; codec and video "
                 "are made from a drawn stand-in. Set SEL2METAL_PORTRAIT to the file.\n";
    return false;
  }
  std::cerr << "gen_example_data: portrait " << found.string() << "\n";

  NSString* ns_path = [NSString stringWithUTF8String:found.string().c_str()];
  NSURL* url = [NSURL fileURLWithPath:ns_path];
  CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
  if (!src) return false;
  CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
  CFRelease(src);
  if (!img) return false;

  W = static_cast<int>(CGImageGetWidth(img));
  H = static_cast<int>(CGImageGetHeight(img));
  if (W < 512 || H < 512) {
    CGImageRelease(img);
    return false;
  }

  CGColorSpaceRef rgb_cs = CGColorSpaceCreateDeviceRGB();
  std::vector<uint8_t> rgba(static_cast<size_t>(H * W * 4), 0);
  uint32_t binfo = static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) |
                   static_cast<uint32_t>(kCGBitmapByteOrder32Big);
  CGContextRef ctx = CGBitmapContextCreate(rgba.data(), static_cast<size_t>(W),
                                           static_cast<size_t>(H), 8, static_cast<size_t>(W * 4),
                                           rgb_cs, binfo);
  CGColorSpaceRelease(rgb_cs);
  if (!ctx) {
    CGImageRelease(img);
    return false;
  }
  CGContextDrawImage(ctx, CGRectMake(0, 0, W, H), img);
  CGContextRelease(ctx);
  CGImageRelease(img);

  pixels.resize(static_cast<size_t>(H * W));
  for (int i = 0; i < H * W; ++i) {
    double r = rgba[static_cast<size_t>(i * 4 + 0)] / 255.0;
    double g = rgba[static_cast<size_t>(i * 4 + 1)] / 255.0;
    double b = rgba[static_cast<size_t>(i * 4 + 2)] / 255.0;
    pixels[static_cast<size_t>(i)] = 0.299 * r + 0.587 * g + 0.114 * b;
  }
  return true;
}

void write_gray_png(const fs::path& path, int w, int h, const std::vector<uint8_t>& pixels) {
  fs::create_directories(path.parent_path());
  CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
  CGDataProviderRef prov =
      CGDataProviderCreateWithData(nullptr, pixels.data(), pixels.size(), nullptr);
  CGImageRef img = CGImageCreate(static_cast<size_t>(w), static_cast<size_t>(h), 8, 8,
                                 static_cast<size_t>(w), cs, kCGBitmapByteOrderDefault, prov,
                                 nullptr, false, kCGRenderingIntentDefault);
  NSString* ns_path = [NSString stringWithUTF8String:path.string().c_str()];
  NSURL* url = [NSURL fileURLWithPath:ns_path];
  CGImageDestinationRef dst =
      CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, nullptr);
  if (!dst || !img) {
    if (dst) CFRelease(dst);
    if (img) CGImageRelease(img);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);
    throw std::runtime_error("failed to write PNG: " + path.string());
  }
  CGImageDestinationAddImage(dst, img, nullptr);
  bool ok = CGImageDestinationFinalize(dst);
  CFRelease(dst);
  CGImageRelease(img);
  CGDataProviderRelease(prov);
  CGColorSpaceRelease(cs);
  if (!ok) throw std::runtime_error("failed to finalize PNG: " + path.string());
}

// Rasterizes a glyph using CoreText into an offscreen mask and samples `n` normalized 2D points
std::vector<double> sample_glyph_points(NSString* glyph_str, int64_t n, uint64_t seed) {
  const int W = 256, H = 256;
  std::vector<uint8_t> mask(static_cast<size_t>(W * H), 0);
  CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
  CGContextRef ctx = CGBitmapContextCreate(mask.data(), W, H, 8, W, cs, kCGImageAlphaNone);
  CGContextSetGrayFillColor(ctx, 0.0, 1.0);
  CGContextFillRect(ctx, CGRectMake(0, 0, W, H));

  CTFontRef font = CTFontCreateWithName(CFSTR("Helvetica-Bold"), 190.0, nullptr);
  NSDictionary* attrs = @{
    (__bridge NSString*)kCTFontAttributeName : (__bridge id)font,
    (__bridge NSString*)kCTForegroundColorFromContextAttributeName : @YES
  };
  NSAttributedString* astr = [[NSAttributedString alloc] initWithString:glyph_str attributes:attrs];
  CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)astr);
  CGFloat ascent = 0, descent = 0, leading = 0;
  double tw = CTLineGetTypographicBounds(line, &ascent, &descent, &leading);
  CGContextSetGrayFillColor(ctx, 1.0, 1.0);
  CGContextSetTextPosition(ctx, 0.5 * (W - tw), 0.5 * (H - (ascent - descent)) + descent * 0.5);
  CTLineDraw(line, ctx);

  CFRelease(line);
  CFRelease(font);
  CGContextRelease(ctx);
  CGColorSpaceRelease(cs);

  std::vector<std::pair<int, int>> inside;
  for (int r = 0; r < H; ++r) {
    for (int c = 0; c < W; ++c) {
      if (mask[static_cast<size_t>(r * W + c)] > 128) inside.push_back({c, H - 1 - r});
    }
  }

  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> jitter(-0.5, 0.5);
  std::vector<double> pts(static_cast<size_t>(n * 2), 0.0);
  if (inside.empty()) return pts;
  std::uniform_int_distribution<size_t> pick(0, inside.size() - 1);
  double mx = 0.0, my = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    auto [cx, cy] = inside[pick(rng)];
    double px = static_cast<double>(cx) + jitter(rng);
    double py = static_cast<double>(cy) + jitter(rng);
    pts[static_cast<size_t>(2 * i)] = px;
    pts[static_cast<size_t>(2 * i + 1)] = py;
    mx += px;
    my += py;
  }
  mx /= static_cast<double>(n);
  my /= static_cast<double>(n);
  double max_abs = 1e-12;
  for (int64_t i = 0; i < n; ++i) {
    pts[static_cast<size_t>(2 * i)] -= mx;
    pts[static_cast<size_t>(2 * i + 1)] -= my;
    max_abs = std::max(max_abs, std::abs(pts[static_cast<size_t>(2 * i)]));
    max_abs = std::max(max_abs, std::abs(pts[static_cast<size_t>(2 * i + 1)]));
  }
  for (double& v : pts) v /= max_abs;
  return pts;
}

void make_ct_sinogram_npz(const fs::path& out_path, int64_t N, int64_t views, double I0,
                          uint64_t seed, bool chest_anatomy = false) {
  struct Ellipse {
    double d, x0, y0, a, b, ph;
  };
  const double sc = static_cast<double>(N) / 48.0;
  std::vector<Ellipse> ellipses;
  if (!chest_anatomy) {
    ellipses = {
        {0.050, 0.0 * sc, 0.0 * sc, 20.0 * sc, 16.0 * sc, 0.0},
        {-0.030, -8.0 * sc, 1.0 * sc, 5.0 * sc, 8.5 * sc, 0.25},
        {-0.030, 8.0 * sc, 1.0 * sc, 5.0 * sc, 8.5 * sc, -0.25},
        {0.045, 0.0 * sc, 10.5 * sc, 3.2 * sc, 3.2 * sc, 0.0},
        {0.030, 8.0 * sc, 2.0 * sc, 1.8 * sc, 1.8 * sc, 0.0},
        {0.020, 0.0 * sc, -9.0 * sc, 4.0 * sc, 2.5 * sc, 0.0},
    };
  } else {
    ellipses = {
        {0.042, 0.0 * sc, 0.0 * sc, 21.0 * sc, 15.0 * sc, 0.0},
        {-0.034, -8.8 * sc, 1.2 * sc, 7.8 * sc, 9.8 * sc, 0.18},
        {-0.034, 8.8 * sc, 1.2 * sc, 7.8 * sc, 9.8 * sc, -0.18},
        {0.022, -2.5 * sc, 3.8 * sc, 5.6 * sc, 4.8 * sc, -0.25},
        {0.048, 0.0 * sc, -9.8 * sc, 3.8 * sc, 3.0 * sc, 0.0},
        {-0.032, 0.0 * sc, -9.4 * sc, 1.3 * sc, 1.1 * sc, 0.0},
        {0.030, -2.8 * sc, -6.2 * sc, 1.8 * sc, 1.8 * sc, 0.0},
        {0.038, -19.2 * sc, 0.0 * sc, 1.2 * sc, 6.0 * sc, 0.0},
        {0.038, 19.2 * sc, 0.0 * sc, 1.2 * sc, 6.0 * sc, 0.0},
    };
  }
  int64_t half = static_cast<int64_t>(std::ceil(static_cast<double>(N) / std::sqrt(2.0))) + 1;
  int64_t S = 2 * half + 1;
  std::vector<double> s(static_cast<size_t>(S));
  for (int64_t i = 0; i < S; ++i) s[static_cast<size_t>(i)] = static_cast<double>(i - half);
  std::vector<double> th(static_cast<size_t>(views));
  for (int64_t v = 0; v < views; ++v) {
    th[static_cast<size_t>(v)] = kPi * static_cast<double>(v) / static_cast<double>(views);
  }
  std::vector<double> c(static_cast<size_t>(N));
  for (int64_t i = 0; i < N; ++i) {
    c[static_cast<size_t>(i)] = static_cast<double>(i) - 0.5 * static_cast<double>(N - 1);
  }

  std::mt19937_64 rng(seed);
  std::vector<double> I(static_cast<size_t>(views * S), I0);
  for (int64_t v = 0; v < views; ++v) {
    double ang = th[static_cast<size_t>(v)];
    for (int64_t t = 0; t < S; ++t) {
      double p = 0.0;
      for (const auto& e : ellipses) {
        double ca = std::cos(ang - e.ph), sa = std::sin(ang - e.ph);
        double r2 = (e.a * ca) * (e.a * ca) + (e.b * sa) * (e.b * sa);
        double tt = s[static_cast<size_t>(t)] - (e.x0 * std::cos(ang) + e.y0 * std::sin(ang));
        if (r2 > tt * tt) {
          p += 2.0 * e.d * e.a * e.b * std::sqrt(r2 - tt * tt) / r2;
        }
      }
      double mean_cnt = I0 * std::exp(-p);
      std::poisson_distribution<int64_t> pd(std::max(1.0, mean_cnt));
      I[static_cast<size_t>(v * S + t)] = static_cast<double>(std::max<int64_t>(1, pd(rng)));
    }
  }

  DataMap dm;
  dm["I"] = TensorData{{views, S}, std::move(I)};
  dm["I0"] = scalar_td(I0);
  dm["th"] = vec_td(std::move(th));
  dm["s"] = vec_td(std::move(s));
  dm["c"] = vec_td(std::move(c));
  dm["m"] = scalar_td(static_cast<double>(N));
  dm["V"] = scalar_td(static_cast<double>(views));
  dm["l2"] = scalar_td(6.0);
  dm["ltv"] = scalar_td(0.1);
  dm["eps"] = scalar_td(1e-6);
  save_npz(out_path, dm);
}

void gen_programs_and_root_assets(const fs::path& ex, bool force) {
  std::mt19937_64 rng(20260101ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(0.0, 1.0);

  fs::path p_npz = ex / "programs.npz";
  if (should_write(p_npz, force)) {
    const int64_t d = 8;
    TensorData X = normal_td(rng, {40, d});
    TensorData Xv = normal_td(rng, {30, d});
    std::vector<double> wt(static_cast<size_t>(d));
    for (double& v : wt) v = nd(rng);

    std::vector<double> y(40, 0.0), yv(30, 0.0);
    for (int64_t i = 0; i < 40; ++i) {
      double s = 0.5 * nd(rng);
      for (int64_t j = 0; j < d; ++j) {
        s += X.values[static_cast<size_t>(i * d + j)] * wt[static_cast<size_t>(j)];
      }
      y[static_cast<size_t>(i)] = s;
    }
    for (int64_t i = 0; i < 30; ++i) {
      double s = 0.5 * nd(rng);
      for (int64_t j = 0; j < d; ++j) {
        s += Xv.values[static_cast<size_t>(i * d + j)] * wt[static_cast<size_t>(j)];
      }
      yv[static_cast<size_t>(i)] = s;
    }

    std::vector<double> xs(120), ys(60);
    for (int64_t i = 0; i < 30; ++i) {
      xs[static_cast<size_t>(2 * i)] = 2.5 + nd(rng);
      xs[static_cast<size_t>(2 * i + 1)] = 2.5 + nd(rng);
      ys[static_cast<size_t>(i)] = 1.0;
      xs[static_cast<size_t>(2 * (30 + i))] = -2.5 + nd(rng);
      xs[static_cast<size_t>(2 * (30 + i) + 1)] = -2.5 + nd(rng);
      ys[static_cast<size_t>(30 + i)] = -1.0;
    }

    const double centres[3][2] = {{0.0, 0.0}, {4.0, 0.0}, {0.0, 4.0}};
    std::vector<double> xk(180);
    for (int c = 0; c < 3; ++c) {
      for (int i = 0; i < 30; ++i) {
        size_t base = static_cast<size_t>((c * 30 + i) * 2);
        xk[base] = centres[c][0] + 0.3 * nd(rng);
        xk[base + 1] = centres[c][1] + 0.3 * nd(rng);
      }
    }

    std::vector<double> Xm(400), Ym(200);
    for (int i = 0; i < 100; ++i) {
      double a = kPi * ud(rng);
      Xm[static_cast<size_t>(2 * i)] = std::cos(a) + 0.08 * nd(rng);
      Xm[static_cast<size_t>(2 * i + 1)] = std::sin(a) + 0.08 * nd(rng);
      Ym[static_cast<size_t>(i)] = 0.0;
      double b = kPi * ud(rng);
      Xm[static_cast<size_t>(2 * (100 + i))] = 1.0 - std::cos(b) + 0.08 * nd(rng);
      Xm[static_cast<size_t>(2 * (100 + i) + 1)] = 0.5 - std::sin(b) + 0.08 * nd(rng);
      Ym[static_cast<size_t>(100 + i)] = 1.0;
    }

    std::vector<double> Xg(1000);
    for (int i = 0; i < 500; ++i) {
      Xg[static_cast<size_t>(2 * i)] = 1.0 + 0.5 * nd(rng);
      Xg[static_cast<size_t>(2 * i + 1)] = -3.0 + 2.0 * nd(rng);
    }

    DataMap dm;
    dm["X"] = std::move(X);
    dm["y"] = vec_td(std::move(y));
    dm["Xv"] = std::move(Xv);
    dm["yv"] = vec_td(std::move(yv));
    dm["xs"] = TensorData{{60, 2}, std::move(xs)};
    dm["ys"] = vec_td(std::move(ys));
    dm["C"] = scalar_td(1.0);
    dm["xk"] = TensorData{{90, 2}, std::move(xk)};
    dm["k"] = scalar_td(3.0);
    dm["c"] = scalar_td(0.3);
    dm["kk"] = scalar_td(4.0);
    dm["Xm"] = TensorData{{200, 2}, std::move(Xm)};
    dm["Ym"] = vec_td(std::move(Ym));
    dm["Qa"] = normal_td(rng, {5, 4});
    dm["Ka"] = normal_td(rng, {7, 4});
    dm["Va"] = normal_td(rng, {7, 3});
    dm["Am"] = TensorData{{2, 2}, {1.0, 0.1, 0.0, 1.0}};
    dm["Bm"] = TensorData{{2, 1}, {0.0, 0.1}};
    dm["x0"] = TensorData{{2}, {1.0, 0.0}};
    dm["H"] = scalar_td(20.0);
    dm["Xg"] = TensorData{{500, 2}, std::move(Xg)};
    dm["TX"] = normal_td(rng, {12, 6, 3});
    dm["TY"] = normal_td(rng, {12, 6});
    dm["Bg"] = normal_td(rng, {3, 2});
    dm["cg"] = normal_td(rng, {3});
    dm["dg"] = normal_td(rng, {2});
    dm["Xr"] = normal_td(rng, {256, 1}, 3.0, 0.5);
    save_npz(p_npz, dm);
  }

  fs::path p_corpus = ex / "corpus.txt";
  if (should_write(p_corpus, force)) {
    const char* alpha = "abcd ";
    const double P[5][5] = {
        {0.05, 0.65, 0.15, 0.10, 0.05},
        {0.10, 0.05, 0.65, 0.10, 0.10},
        {0.10, 0.10, 0.05, 0.60, 0.15},
        {0.15, 0.10, 0.05, 0.05, 0.65},
        {0.60, 0.15, 0.10, 0.10, 0.05},
    };
    std::mt19937_64 crng(20260102ULL);
    std::string text;
    text.reserve(20001);
    int cur = 0;
    text.push_back(alpha[cur]);
    for (int i = 0; i < 20000; ++i) {
      double u = ud(crng);
      double acc = 0.0;
      int nxt = 4;
      for (int j = 0; j < 5; ++j) {
        acc += P[cur][j];
        if (u <= acc) {
          nxt = j;
          break;
        }
      }
      cur = nxt;
      text.push_back(alpha[cur]);
    }
    fs::create_directories(p_corpus.parent_path());
    std::ofstream ofs(p_corpus, std::ios::binary);
    ofs << text;
  }

  // Prefer ~/.cache/sel/tinyshakespeare.txt if present; otherwise write a rich 65-char Shakespeare
  // corpus so vocab(C) == 65 (matching `lp[a: 0..64, b: 0..64]`).
  fs::path p_shake = ex / "hello" / "tinyshakespeare.txt";
  if (should_write(p_shake, force)) {
    std::error_code ec;
    fs::path cached_shake;
    if (const char* home = std::getenv("HOME")) {
      if (*home) {
        fs::path c = fs::path(home) / ".cache" / "sel" / "tinyshakespeare.txt";
        if (fs::exists(c, ec)) cached_shake = c;
      }
    }
    if (cached_shake.empty()) {
      if (struct passwd* pw = getpwuid(getuid())) {
        if (pw->pw_dir && *pw->pw_dir) {
          fs::path c = fs::path(pw->pw_dir) / ".cache" / "sel" / "tinyshakespeare.txt";
          if (fs::exists(c, ec)) cached_shake = c;
        }
      }
    }
    fs::create_directories(p_shake.parent_path());
    if (!cached_shake.empty()) {
      fs::copy_file(cached_shake, p_shake, fs::copy_options::overwrite_existing, ec);
    } else {
      const char* vocab65 =
          "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
      fs::path sellab = find_sibling_sellab();
      std::vector<double> prob_mat;
      bool wrote_from_probs = false;
      if (!sellab.empty() &&
          read_f32_bin(sellab / "examples" / "files" / "hello" / "data" / "picture.bin",
                       65 * 65, prob_mat)) {
        const char* seed_text =
            "GLOUCESTER:\nNow is the winter of our discontent;\n"
            "Prince of Verona, well-met with Xanthippe!\n"
            "KING HENRY & QUEEN ELIZABETH: Zounds! Judge quickly: 'twixt Duke Humphrey, "
            "Lord Oxford, & Sir Walter, vex'd majesty pays $3 for pure virtue?\n\n";
        std::string out = seed_text;
        out.reserve(65000);
        std::mt19937_64 srng(777ULL);
        int cur = 0;
        for (int i = 0; i < 64000; ++i) {
          double u = ud(srng);
          double acc = 0.0;
          int nxt = 1; // space fallback
          for (int j = 0; j < 65; ++j) {
            acc += prob_mat[static_cast<size_t>(cur * 65 + j)];
            if (u <= acc) {
              nxt = j;
              break;
            }
          }
          out.push_back(vocab65[nxt]);
          cur = nxt;
        }
        std::ofstream ofs(p_shake, std::ios::binary);
        ofs << out;
        wrote_from_probs = true;
      }
      if (!wrote_from_probs) {
        const char* stanza =
            "First Citizen:\nBefore we proceed any further, hear me speak!\n\n"
            "All:\nSpeak, speak.\n\n"
            "First Citizen:\nYou are all resolved rather to die than to famish?\n\n"
            "All:\nResolved. resolved.\n\n"
            "GLOUCESTER:\nNow is the winter of our discontent\n"
            "Made glorious summer by this sun of York;\n"
            "And all the clouds that lour'd upon our house\n"
            "In the deep bosom of the ocean buried.\n\n"
            "KING HENRY & QUEEN ELIZABETH:\n"
            "Prince of Verona, well-met with Xanthippe!\n"
            "Zounds! Judge quickly: 'twixt Duke Humphrey, Lord Oxford, & Sir Walter,\n"
            "vex'd majesty pays $3 for pure virtue, brave zeal, & quiet prayer.\n\n"
            "JULIET & ROMEO:\n"
            "O Romeo, Romeo! wherefore art thou Romeo?\n"
            "Deny thy father and refuse thy name;\n"
            "What's in a name? That which we call a rose\n"
            "By any other word would smell as sweet.\n\n"
            "HAMLET:\nTo be, or not to be: that is the question:\n"
            "Whether 'tis nobler in the mind to suffer\n"
            "The slings and arrows of outrageous fortune,\n"
            "Or to take arms against a sea of troubles,\n"
            "And by opposing end them?\n\n";
        std::string out;
        while (out.size() < 48000) out += stanza;
        std::ofstream ofs(p_shake, std::ios::binary);
        ofs << out;
      }
    }
  }

  fs::path p_tm2 = ex / "transformer" / "markov2.txt";
  if (should_write(p_tm2, force)) {
    std::mt19937_64 mrng(1);
    std::vector<int> toks = {0, 1};
    toks.reserve(20002);
    for (int i = 0; i < 20000; ++i) {
      double u = ud(mrng);
      int nxt = (u < 0.9) ? ((toks[toks.size() - 2] + 1) % 4)
                          : static_cast<int>(mrng() % 4ULL);
      toks.push_back(nxt);
    }
    std::string out;
    out.reserve(toks.size());
    for (int t : toks) out.push_back("abcd"[t]);
    fs::create_directories(p_tm2.parent_path());
    std::ofstream ofs(p_tm2, std::ios::binary);
    ofs << out;
  }

  fs::path p_img_marker = ex / "imgs" / "light" / "39.png";
  if (should_write(p_img_marker, force)) {
    std::mt19937_64 irng(20260103ULL);
    const std::pair<std::string, double> classes[2] = {{"dark", 0.1}, {"light", 0.9}};
    for (const auto& [cls, centre] : classes) {
      for (int k = 0; k < 40; ++k) {
        std::vector<uint8_t> pix(12 * 12);
        for (int r = 0; r < 12; ++r) {
          for (int c = 0; c < 12; ++c) {
            bool inner = (r >= 3 && r < 9 && c >= 3 && c < 9);
            double v = inner ? (centre + 0.05 * nd(irng)) : (0.5 + 0.25 * nd(irng));
            v = std::clamp(v, 0.0, 1.0);
            pix[static_cast<size_t>(r * 12 + c)] =
                static_cast<uint8_t>(std::llround(v * 255.0));
          }
        }
        write_gray_png(ex / "imgs" / cls / (std::to_string(k) + ".png"), 12, 12, pix);
      }
    }
  }
}

void gen_domain_npz_files(const fs::path& ex, const std::string& sel_repo, bool force) {
  std::mt19937_64 rng(20260201ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(0.0, 1.0);
  fs::path sellab = find_sibling_sellab();

  std::vector<double> hopper_gray;
  int hopper_h = 0, hopper_w = 0;
  bool has_hopper = try_load_grace_hopper_gray(hopper_gray, hopper_h, hopper_w);

  auto portrait_pixel = [&](int r, int c) -> double {
    if (has_hopper) {
      int rr = std::clamp(r, 0, hopper_h - 1);
      int cc = std::clamp(c, 0, hopper_w - 1);
      return hopper_gray[static_cast<size_t>(rr * hopper_w + cc)];
    }
    double y = (static_cast<double>(r) - 288.0) / 260.0;
    double x = (static_cast<double>(c) - 256.0) / 230.0;
    double bg = 0.22 + 0.12 * y - 0.08 * x;
    double head = (x * x / 0.18 + (y + 0.18) * (y + 0.18) / 0.26 <= 1.0) ? 0.78 : bg;
    if (y > 0.28 && (x * x / 0.55 + (y - 0.55) * (y - 0.55) / 0.35 <= 1.0)) head = 0.14;
    if (std::abs(x) < 0.14 && y > 0.22 && y < 0.48 && std::abs(x) < (y - 0.18) * 0.6) head = 0.88;
    double eye_l = (x + 0.14) * (x + 0.14) + (y + 0.22) * (y + 0.22);
    double eye_r = (x - 0.14) * (x - 0.14) + (y + 0.22) * (y + 0.22);
    if (eye_l < 0.004 || eye_r < 0.004) head = 0.18;
    head += 0.04 * std::sin(14.0 * x) * std::cos(14.0 * y);
    return std::clamp(head, 0.0, 1.0);
  };

  auto portrait_bilinear = [&](double r, double c) -> double {
    double r0f = std::floor(r), c0f = std::floor(c);
    int r0 = static_cast<int>(r0f), c0 = static_cast<int>(c0f);
    double fr = r - r0f, fc = c - c0f;
    double v00 = portrait_pixel(r0, c0);
    double v01 = portrait_pixel(r0, c0 + 1);
    double v10 = portrait_pixel(r0 + 1, c0);
    double v11 = portrait_pixel(r0 + 1, c0 + 1);
    return (1.0 - fr) * ((1.0 - fc) * v00 + fc * v01) + fr * ((1.0 - fc) * v10 + fc * v11);
  };

  // 1. bilevel/data.npz
  if (should_write(ex / "bilevel" / "data.npz", force)) {
    std::error_code ec;
    fs::path repo_bilevel = fs::path(sel_repo) / "examples" / "files" / "bilevel" / "data.npz";
    if (!sel_repo.empty() && fs::exists(repo_bilevel, ec)) {
      fs::create_directories((ex / "bilevel"));
      fs::copy_file(repo_bilevel, ex / "bilevel" / "data.npz",
                    fs::copy_options::overwrite_existing, ec);
    } else {
      const int64_t d = 5, d2 = 3;
      TensorData Xtr = normal_td(rng, {24, d});
      TensorData Xva = normal_td(rng, {60, d});
      std::vector<double> w_true = {1.2, -0.8, 0.5, 0.0, -0.4};
      std::vector<double> ytr(24), yva(60);
      for (int64_t i = 0; i < 24; ++i) {
        double s = 0.35 * nd(rng);
        for (int64_t j = 0; j < d; ++j) {
          s += Xtr.values[static_cast<size_t>(i * d + j)] * w_true[static_cast<size_t>(j)];
        }
        ytr[static_cast<size_t>(i)] = s;
      }
      for (int64_t i = 0; i < 60; ++i) {
        double s = 0.35 * nd(rng);
        for (int64_t j = 0; j < d; ++j) {
          s += Xva.values[static_cast<size_t>(i * d + j)] * w_true[static_cast<size_t>(j)];
        }
        yva[static_cast<size_t>(i)] = s;
      }
      TensorData THtr = normal_td(rng, {8, d2}, 0.5, 0.6);
      TensorData THva = THtr;
      for (double& v : THva.values) v += 0.15 * nd(rng);

      std::vector<double> u(40), xobs(41);
      double x = 1.0, v = 0.3;
      const double dt = 0.05, damp = 0.4, stiff = 2.5;
      xobs[0] = x;
      for (int t = 0; t < 40; ++t) {
        u[static_cast<size_t>(t)] = std::sin(0.2 * static_cast<double>(t));
        double xn = x + dt * v;
        double vn = v + dt * (u[static_cast<size_t>(t)] - stiff * x - damp * v);
        x = xn;
        v = vn;
        xobs[static_cast<size_t>(t + 1)] = x;
      }

      DataMap dm;
      dm["d"] = scalar_td(static_cast<double>(d));
      dm["d2"] = scalar_td(static_cast<double>(d2));
      dm["Xtr"] = std::move(Xtr);
      dm["ytr"] = vec_td(std::move(ytr));
      dm["Xva"] = std::move(Xva);
      dm["yva"] = vec_td(std::move(yva));
      dm["THtr"] = std::move(THtr);
      dm["THva"] = std::move(THva);
      dm["x0"] = scalar_td(1.0);
      dm["u"] = vec_td(std::move(u));
      dm["xobs"] = vec_td(std::move(xobs));
      save_npz(ex / "bilevel" / "data.npz", dm);
    }
  }

  // 2. xray/xray.npz
  if (should_write(ex / "xray" / "xray.npz", force)) {
    std::error_code ec;
    fs::path repo_xray = fs::path(sel_repo) / "examples" / "files" / "xray" / "xray.npz";
    if (!sel_repo.empty() && fs::exists(repo_xray, ec)) {
      DataMap raw = sel2metal::load_data_file(repo_xray.string());
      DataMap dm;
      dm["Ev"] = raw.count("Ev") ? raw["Ev"] : raw.at("E");
      dm["kram"] = raw.at("kram");
      dm["lines"] = raw.at("lines");
      dm["KA"] = raw.at("KA");
      dm["KC"] = raw.at("KC");
      dm["mA"] = raw.count("mA") ? raw["mA"] : raw.at("m_al");
      dm["mC"] = raw.count("mC") ? raw["mC"] : raw.at("m_cu");
      dm["sg"] = raw.count("sg") ? raw["sg"] : scalar_td(raw.at("sigma").values.at(0));
      dm["K"] = scalar_td(static_cast<double>(dm["Ev"].values.size()));
      dm["MA"] = scalar_td(static_cast<double>(dm["mA"].values.size()));
      dm["MC"] = scalar_td(static_cast<double>(dm["mC"].values.size()));
      dm["lam"] = scalar_td(30.0);
      save_npz(ex / "xray" / "xray.npz", dm);
    }
  }

  // 3. circuit/{ladder,rectifier,tunnel}.npz
  if (should_write(ex / "circuit" / "ladder.npz", force)) {
    const int64_t nf = 8, m = 15;
    std::vector<double> B(static_cast<size_t>(m * nf), 0.0);
    int row = 0;
    for (int i = 0; i < 8; ++i, ++row) B[static_cast<size_t>(row * nf + i)] = 1.0;
    for (int i = 0; i < 7; ++i, ++row) {
      B[static_cast<size_t>(row * nf + i)] = 1.0;
      B[static_cast<size_t>(row * nf + i + 1)] = -1.0;
    }
    std::vector<double> I(static_cast<size_t>(nf), 0.0);
    I[0] = 1.0;
    DataMap dm;
    dm["m"] = scalar_td(static_cast<double>(m));
    dm["nf"] = scalar_td(static_cast<double>(nf));
    dm["B"] = TensorData{{m, nf}, std::move(B)};
    dm["g"] = ones_td({m}, 1.0);
    dm["I"] = vec_td(std::move(I));
    save_npz(ex / "circuit" / "ladder.npz", dm);
  }
  if (should_write(ex / "circuit" / "rectifier.npz", force)) {
    DataMap dm;
    dm["C"] = scalar_td(0.5);
    dm["R"] = scalar_td(4.0);
    dm["T"] = scalar_td(3.0);
    dm["Vm"] = scalar_td(2.0);
    dm["isat"] = scalar_td(0.01);
    dm["vt"] = scalar_td(0.12);
    save_npz(ex / "circuit" / "rectifier.npz", dm);
  }
  if (should_write(ex / "circuit" / "tunnel.npz", force)) {
    DataMap dm;
    dm["Rb"] = scalar_td(10.0);
    dm["Vb"] = scalar_td(1.02);
    dm["v0"] = scalar_td(1.1);
    save_npz(ex / "circuit" / "tunnel.npz", dm);
  }

  // 4. codec/{codec,decode}.npz — Grace Hopper portrait (600x512 -> 36 x 31 = 1116 zero-mean 32x32 patches)
  if (should_write(ex / "codec" / "codec.npz", force)) {
    const int H_im = has_hopper ? hopper_h : 600;
    const int W_im = has_hopper ? hopper_w : 512;
    const int P = 32, step = 16;
    const int nr = (H_im - P) / step + 1;
    const int nc = (W_im - P) / step + 1;
    const int64_t R = static_cast<int64_t>(nr * nc), D = 1024, Hh = 96, K = 16;
    std::vector<double> X(static_cast<size_t>(R * D), 0.0);
    std::vector<double> means(static_cast<size_t>(R), 0.0);
    int64_t pidx = 0;
    for (int pr = 0; pr < nr; ++pr) {
      for (int pc = 0; pc < nc; ++pc, ++pidx) {
        double mean = 0.0;
        size_t base = static_cast<size_t>(pidx * D);
        for (int dr = 0; dr < P; ++dr) {
          for (int dc = 0; dc < P; ++dc) {
            double v = portrait_pixel(pr * step + dr, pc * step + dc);
            X[base + static_cast<size_t>(dr * P + dc)] = v;
            mean += v;
          }
        }
        mean /= static_cast<double>(D);
        means[static_cast<size_t>(pidx)] = mean;
        for (int64_t k = 0; k < D; ++k) X[base + static_cast<size_t>(k)] -= mean;
      }
    }
    std::mt19937_64 c_rng(0);
    DataMap dm;
    dm["R"] = scalar_td(static_cast<double>(R));
    dm["D"] = scalar_td(static_cast<double>(D));
    dm["Hh"] = scalar_td(static_cast<double>(Hh));
    dm["K"] = scalar_td(static_cast<double>(K));
    dm["s2"] = scalar_td(0.003);
    dm["X"] = TensorData{{R, D}, std::move(X)};
    dm["means"] = vec_td(std::move(means));
    dm["Ns"] = normal_td(c_rng, {R, K});
    save_npz(ex / "codec" / "codec.npz", dm);
  }
  if (should_write(ex / "codec" / "decode.npz", force)) {
    const int64_t Re = 288, D = 1024, Hh = 96, K = 16, K2 = 32;
    std::vector<double> Xe(static_cast<size_t>(Re * D), 0.0);
    for (int64_t p = 0; p < Re; ++p) {
      int pr = static_cast<int>(p / 16) * 32, pc = static_cast<int>(p % 16) * 32;
      double mean = 0.0;
      for (int dr = 0; dr < 32; ++dr) {
        for (int dc = 0; dc < 32; ++dc) {
          double v = portrait_pixel(pr + dr, pc + dc);
          Xe[static_cast<size_t>(p * D + dr * 32 + dc)] = v;
          mean += v;
        }
      }
      mean /= 1024.0;
      for (int64_t k = 0; k < D; ++k) Xe[static_cast<size_t>(p * D + k)] -= mean;
    }
    DataMap dm;
    dm["Re"] = scalar_td(static_cast<double>(Re));
    dm["D"] = scalar_td(static_cast<double>(D));
    dm["Hh"] = scalar_td(static_cast<double>(Hh));
    dm["K"] = scalar_td(static_cast<double>(K));
    dm["K2"] = scalar_td(static_cast<double>(K2));
    dm["Xe"] = TensorData{{Re, D}, std::move(Xe)};
    dm["W1"] = normal_td(rng, {Hh, D}, 0.0, 0.04);
    dm["b1"] = zeros_td({Hh});
    dm["W2"] = normal_td(rng, {K2, Hh}, 0.0, 0.06);
    dm["b2"] = zeros_td({K2});
    dm["V1"] = normal_td(rng, {Hh, K}, 0.0, 0.08);
    dm["c1"] = zeros_td({Hh});
    dm["V2"] = normal_td(rng, {D, Hh}, 0.0, 0.04);
    dm["c2"] = zeros_td({D});
    save_npz(ex / "codec" / "decode.npz", dm);
  }

  // 5. ct/ct.npz & dicom/dicom.npz (real CT_small.dcm sinogram from sellab if present!)
  if (should_write(ex / "ct" / "ct.npz", force)) {
    make_ct_sinogram_npz(ex / "ct" / "ct.npz", 48, 30, 5000.0, 20260204ULL, false);
  }
  if (should_write(ex / "dicom" / "dicom.npz", force)) {
    bool wrote_real = false;
    if (!sellab.empty()) {
      fs::path dd = sellab / "examples" / "files" / "dicom" / "data";
      std::vector<double> I_vec, th_vec, s_vec, c_vec;
      if (read_f32_bin(dd / "1-data.I.bin", 90 * 95, I_vec) &&
          read_f32_bin(dd / "3-data.th.bin", 90, th_vec) &&
          read_f32_bin(dd / "4-data.s.bin", 95, s_vec) &&
          read_f32_bin(dd / "5-data.c.bin", 64, c_vec)) {
        DataMap dm;
        dm["I"] = TensorData{{90, 95}, std::move(I_vec)};
        dm["I0"] = scalar_td(20000.0);
        dm["th"] = vec_td(std::move(th_vec));
        dm["s"] = vec_td(std::move(s_vec));
        dm["c"] = vec_td(std::move(c_vec));
        dm["m"] = scalar_td(64.0);
        dm["V"] = scalar_td(90.0);
        dm["l2"] = scalar_td(12.0);
        dm["ltv"] = scalar_td(0.024);
        dm["eps"] = scalar_td(1e-8);
        save_npz(ex / "dicom" / "dicom.npz", dm);
        wrote_real = true;
      }
    }
    if (!wrote_real) {
      make_ct_sinogram_npz(ex / "dicom" / "dicom.npz", 64, 60, 20000.0, 20260205ULL, true);
    }
  }

  // 6. diffusion/ddpm.npz — exact 40-step DDPM schedule matching diffusion/reference.py!
  if (should_write(ex / "diffusion" / "ddpm.npz", force)) {
    const int T = 40;
    std::vector<double> betas(T), alpha_bar(T);
    double prod = 1.0;
    for (int t = 0; t < T; ++t) {
      betas[static_cast<size_t>(t)] = 1e-4 + (0.25 - 1e-4) * static_cast<double>(t) / 39.0;
      prod *= (1.0 - betas[static_cast<size_t>(t)]);
      alpha_bar[static_cast<size_t>(t)] = prod;
    }

    const int64_t N = 8192, Dout = 64, Din = 72;
    std::mt19937_64 drng(7);
    std::uniform_real_distribution<double> shift_u(-0.10, 0.10);
    std::normal_distribution<double> dnd(0.0, 1.0);
    std::vector<double> Xin(static_cast<size_t>(N * Din), 0.0);
    std::vector<double> Yeps(static_cast<size_t>(N * Dout), 0.0);

    for (int64_t n = 0; n < N; ++n) {
      int cls = static_cast<int>(drng() % 4ULL);
      int t = static_cast<int>(drng() % static_cast<uint64_t>(T));
      double ab = alpha_bar[static_cast<size_t>(t)];
      double sa = std::sqrt(ab), sb = std::sqrt(1.0 - ab);
      double sx = shift_u(drng), sy = shift_u(drng);
      const double w = 0.24;

      for (int r = 0; r < 8; ++r) {
        double yy = -1.0 + 2.0 * static_cast<double>(r) / 7.0 - sy;
        for (int c = 0; c < 8; ++c) {
          double xx = -1.0 + 2.0 * static_cast<double>(c) / 7.0 - sx;
          bool m = false;
          if (cls == 0) { // plus (+)
            m = ((std::abs(xx) < w && std::abs(yy) < 0.78) ||
                 (std::abs(yy) < w && std::abs(xx) < 0.78));
          } else if (cls == 1) { // cross (x)
            double r1 = std::abs(xx - yy) / std::sqrt(2.0);
            double r2 = std::abs(xx + yy) / std::sqrt(2.0);
            m = ((r1 < w || r2 < w) && std::abs(xx) < 0.78 && std::abs(yy) < 0.78);
          } else if (cls == 2) { // hollow box
            double ax = std::max(std::abs(xx), std::abs(yy));
            m = (ax > 0.44 && ax < 0.80);
          } else { // ring
            double rad = std::hypot(xx, yy);
            m = (rad > 0.42 && rad < 0.78);
          }
          double clean = m ? 1.0 : -1.0;
          double eps = dnd(drng);
          int i = r * 8 + c;
          Yeps[static_cast<size_t>(n * Dout + i)] = eps;
          Xin[static_cast<size_t>(n * Din + i)] = sa * clean + sb * eps;
        }
      }
      double tf = static_cast<double>(t) / 39.0;
      size_t base = static_cast<size_t>(n * Din + Dout);
      Xin[base + 0] = tf;
      Xin[base + 1] = std::sin(kPi * tf);
      Xin[base + 2] = std::cos(kPi * tf);
      Xin[base + 3] = std::sin(2.0 * kPi * tf);
      Xin[base + 4 + static_cast<size_t>(cls)] = 1.0;
    }
    DataMap dm;
    dm["Din"] = scalar_td(static_cast<double>(Din));
    dm["Dout"] = scalar_td(static_cast<double>(Dout));
    dm["Xin"] = TensorData{{N, Din}, std::move(Xin)};
    dm["Yeps"] = TensorData{{N, Dout}, std::move(Yeps)};
    save_npz(ex / "diffusion" / "ddpm.npz", dm);
  }

  // 7. frontier/frontier.npz — exact annualized 8-asset moments matching frontier/reference.py
  if (should_write(ex / "frontier" / "frontier.npz", force)) {
    const int64_t N = 8;
    std::vector<double> mu = {
        -0.031242691896, 0.022387611843, 0.119242923274, -0.013740828734,
        0.094900785343,  -0.058556716258, 0.028886251119, 0.027327792183,
    };
    std::vector<double> S = {
        0.033962332064, 0.017732224141, 0.017952713656, 0.020491399515, 0.017478871041, 0.030349108660, 0.029698991170, 0.016360744503,
        0.017732224141, 0.020787572532, 0.011161426462, 0.011506798264, 0.010117669786, 0.017462236285, 0.015378286336, 0.008122544975,
        0.017952713656, 0.011161426462, 0.022241045602, 0.009319148918, 0.010916630708, 0.018482712651, 0.016612600266, 0.009986998958,
        0.020491399515, 0.011506798264, 0.009319148918, 0.032192170360, 0.011066455741, 0.018888389065, 0.019277571597, 0.010206159444,
        0.017478871041, 0.010117669786, 0.010916630708, 0.011066455741, 0.021496570429, 0.017139704960, 0.016520032343, 0.009062464329,
        0.030349108660, 0.017462236285, 0.018482712651, 0.018888389065, 0.017139704960, 0.039047571924, 0.028553819955, 0.016086496312,
        0.029698991170, 0.015378286336, 0.016612600266, 0.019277571597, 0.016520032343, 0.028553819955, 0.038092601520, 0.015977612358,
        0.016360744503, 0.008122544975, 0.009986998958, 0.010206159444, 0.009062464329, 0.016086496312, 0.015977612358, 0.014606609096,
    };
    DataMap dm;
    dm["N"] = scalar_td(static_cast<double>(N));
    dm["S"] = TensorData{{N, N}, std::move(S)};
    dm["mu"] = vec_td(std::move(mu));
    dm["rf"] = scalar_td(0.02);
    dm["rt"] = scalar_td(0.11);
    save_npz(ex / "frontier" / "frontier.npz", dm);
  }

  // 8. grpo/grpo.npz (structured multi-tier reward table matching grpo/variants.py)
  if (should_write(ex / "grpo" / "grpo.npz", force)) {
    const int64_t C = 32, K = 16;
    std::mt19937_64 grng(0);
    std::normal_distribution<double> gnd(0.0, 0.35);
    std::vector<double> cs(static_cast<size_t>(C));
    std::vector<double> r(static_cast<size_t>(C * K), 0.0);
    std::vector<double> W0(static_cast<size_t>(C * K), 0.0);
    for (int64_t c = 0; c < C; ++c) {
      cs[static_cast<size_t>(c)] = static_cast<double>(c);
      int64_t best_a = (c * 5 + 3) % K;
      int64_t runner_a = (best_a + 5) % K;
      r[static_cast<size_t>(c * K + best_a)] = 1.0;
      r[static_cast<size_t>(c * K + runner_a)] = 0.45;
      for (int64_t a = 0; a < K; ++a) W0[static_cast<size_t>(c * K + a)] = gnd(grng);
    }
    DataMap dm;
    dm["C"] = scalar_td(static_cast<double>(C));
    dm["K"] = scalar_td(static_cast<double>(K));
    dm["G"] = scalar_td(8.0);
    dm["b"] = scalar_td(0.04);
    dm["e"] = scalar_td(0.2);
    dm["p0"] = scalar_td(0.5);
    dm["W0"] = TensorData{{C, K}, std::move(W0)};
    dm["cs"] = vec_td(std::move(cs));
    dm["r"] = TensorData{{C, K}, std::move(r)};
    save_npz(ex / "grpo" / "grpo.npz", dm);
  }

  // 9. h2plus/h2plus.npz & merton/policy.npz
  if (should_write(ex / "h2plus" / "h2plus.npz", force)) {
    DataMap dm;
    dm["R0"] = scalar_td(2.0);
    save_npz(ex / "h2plus" / "h2plus.npz", dm);
  }
  if (should_write(ex / "merton" / "policy.npz", force)) {
    const int64_t T = 16;
    std::vector<double> tv(static_cast<size_t>(T + 1)), dw(static_cast<size_t>(T + 1));
    for (int64_t i = 0; i <= T; ++i) {
      double t = static_cast<double>(i) / static_cast<double>(T);
      tv[static_cast<size_t>(i)] = t;
      dw[static_cast<size_t>(i)] = std::exp(-0.05 * t);
    }
    DataMap dm;
    dm["T"] = scalar_td(static_cast<double>(T));
    dm["tv"] = vec_td(std::move(tv));
    dm["dw"] = vec_td(std::move(dw));
    dm["zs"] = zeros_td({T});
    save_npz(ex / "merton" / "policy.npz", dm);
  }

  // 10. paths/paths.npz
  if (should_write(ex / "paths" / "paths.npz", force)) {
    const int64_t n = 32, gi = 29, gj = 29;
    std::mt19937_64 prng(7);
    std::vector<double> M(static_cast<size_t>(n * n), 1.0);
    std::vector<double> V0(static_cast<size_t>(n * n), 1e9);
    std::vector<double> c(static_cast<size_t>(n * n), 1.0);
    for (int64_t i = 0; i < n; ++i) {
      double y = static_cast<double>(i) / static_cast<double>(n - 1);
      for (int64_t j = 0; j < n; ++j) {
        double x = static_cast<double>(j) / static_cast<double>(n - 1);
        double val = 1.0 + 1.5 * std::exp(-((x - 0.3) * (x - 0.3) + (y - 0.7) * (y - 0.7)) / 0.02) +
                     1.2 * std::exp(-((x - 0.7) * (x - 0.7) + (y - 0.25) * (y - 0.25)) / 0.03) +
                     0.3 * ud(prng);
        bool wall1 = (i == n / 4) && !(j >= (3 * n) / 4 && j < (3 * n) / 4 + 3);
        bool wall2 = (i == (5 * n) / 8) && !(j >= n / 8 && j < n / 8 + 3);
        c[static_cast<size_t>(i * n + j)] = (wall1 || wall2) ? 60.0 : val;
      }
    }
    M[static_cast<size_t>(gi * n + gj)] = 0.0;
    V0[static_cast<size_t>(gi * n + gj)] = 0.0;
    DataMap dm;
    dm["n"] = scalar_td(static_cast<double>(n));
    dm["K"] = scalar_td(96.0);
    dm["gi"] = scalar_td(static_cast<double>(gi));
    dm["gj"] = scalar_td(static_cast<double>(gj));
    dm["M"] = TensorData{{n, n}, std::move(M)};
    dm["V0"] = TensorData{{n, n}, std::move(V0)};
    dm["c"] = TensorData{{n, n}, std::move(c)};
    save_npz(ex / "paths" / "paths.npz", dm);
  }

  // 11. pll/{detector,detector_02,detector_06,detector_10,pll}.npz (exact signals() from pll/reference.py)
  auto write_pll_detector = [&](const fs::path& p, double noise) {
    if (!should_write(p, force)) return;
    const int64_t T = 201, M = 128;
    std::mt19937_64 prng(1);
    std::uniform_real_distribution<double> u05(-0.5, 0.5);
    std::normal_distribution<double> pnd(0.0, 1.0);
    std::vector<double> off(M), freq(M), rw(M, 0.0);
    for (int64_t m = 0; m < M; ++m) off[static_cast<size_t>(m)] = u05(prng);
    std::vector<double> step_n(T * M);
    for (double& v : step_n) v = 0.08 * pnd(prng);
    for (int64_t m = 0; m < M; ++m) freq[static_cast<size_t>(m)] = 0.03 * pnd(prng);

    std::vector<double> theta(T * M), y(T * M);
    for (int64_t t = 0; t < T; ++t) {
      for (int64_t m = 0; m < M; ++m) {
        rw[static_cast<size_t>(m)] += step_n[static_cast<size_t>(t * M + m)];
        double th = off[static_cast<size_t>(m)] + rw[static_cast<size_t>(m)] +
                    static_cast<double>(t) * freq[static_cast<size_t>(m)];
        theta[static_cast<size_t>(t * M + m)] = th;
        y[static_cast<size_t>(t * M + m)] = th + noise * pnd(prng);
      }
    }
    DataMap dm;
    dm["theta"] = TensorData{{T, M}, std::move(theta)};
    dm["y"] = TensorData{{T, M}, std::move(y)};
    save_npz(p, dm);
  };
  write_pll_detector(ex / "pll" / "detector.npz", 0.6);
  write_pll_detector(ex / "pll" / "detector_02.npz", 0.2);
  write_pll_detector(ex / "pll" / "detector_06.npz", 0.6);
  write_pll_detector(ex / "pll" / "detector_10.npz", 1.0);
  if (should_write(ex / "pll" / "pll.npz", force)) {
    std::mt19937_64 pll_rng(0);
    DataMap dm;
    dm["k0"] = TensorData{{2}, {0.2, 0.01}};
    dm["nz"] = normal_td(pll_rng, {401}, 0.0, 0.6);
    save_npz(ex / "pll" / "pll.npz", dm);
  }

  // 12. raytrace/raytrace.npz
  if (should_write(ex / "raytrace" / "raytrace.npz", force)) {
    const int S = 32;
    const double eye_z = -3.0;
    double lx = -0.55, ly = 0.72, lz = -0.42;
    double ln = std::sqrt(lx * lx + ly * ly + lz * lz);
    lx /= ln;
    ly /= ln;
    lz /= ln;
    const double cx = 0.38, cy = 0.22, cz = 0.15, rad = 0.68;
    const double cr = 0.95, cg = 0.42, cb = 0.18;

    std::vector<double> dx(S * S), dy(S * S), dz(S * S), red(S * S), green(S * S), blue(S * S);
    auto soft = [](double a) { return 0.5 * (a + std::sqrt(a * a + 0.001)); };
    auto sig = [](double a) { return 1.0 / (1.0 + std::exp(-14.0 * a)); };

    for (int i = 0; i < S; ++i) {
      double v = 1.0 - 2.0 * static_cast<double>(i) / static_cast<double>(S - 1);
      for (int j = 0; j < S; ++j) {
        double u = -1.0 + 2.0 * static_cast<double>(j) / static_cast<double>(S - 1);
        double w = 1.8;
        double rl = std::sqrt(u * u + v * v + w * w);
        double rx = u / rl, ry = v / rl, rz = w / rl;
        size_t idx = static_cast<size_t>(i * S + j);
        dx[idx] = rx;
        dy[idx] = ry;
        dz[idx] = rz;

        double b = -rx * cx - ry * cy + rz * (eye_z - cz);
        double disc = b * b - (cx * cx + cy * cy + (eye_z - cz) * (eye_z - cz) - rad * rad);
        double hit = sig(disc);
        double t = -b - std::sqrt(soft(disc));
        double nx = (rx * t - cx) / rad;
        double ny = (ry * t - cy) / rad;
        double nz = (eye_z + rz * t - cz) / rad;
        double diff = 0.14 + 0.86 * soft(nx * lx + ny * ly + nz * lz);
        double hx = lx - rx, hy = ly - ry, hz = lz - rz;
        double hn = std::sqrt(hx * hx + hy * hy + hz * hz);
        double spec = 0.62 * std::pow(soft((nx * hx + ny * hy + nz * hz) / hn), 24.0);
        auto sky = [&](double low, double rise) { return low + rise * (0.5 + 0.5 * ry); };
        red[idx] = hit * (cr * diff + spec) + (1.0 - hit) * sky(0.04, 0.05);
        green[idx] = hit * (cg * diff + spec) + (1.0 - hit) * sky(0.05, 0.07);
        blue[idx] = hit * (cb * diff + spec) + (1.0 - hit) * sky(0.13, 0.16);
      }
    }
    DataMap dm;
    dm["dx"] = vec_td(std::move(dx));
    dm["dy"] = vec_td(std::move(dy));
    dm["dz"] = vec_td(std::move(dz));
    dm["red"] = vec_td(std::move(red));
    dm["green"] = vec_td(std::move(green));
    dm["blue"] = vec_td(std::move(blue));
    dm["lx"] = scalar_td(lx);
    dm["ly"] = scalar_td(ly);
    dm["lz"] = scalar_td(lz);
    save_npz(ex / "raytrace" / "raytrace.npz", dm);
  }

  // 13. slowrl/slowrl.npz
  if (should_write(ex / "slowrl" / "slowrl.npz", force)) {
    std::vector<double> PI(24 * 6, 0.0);
    for (int i = 0; i < 24; ++i) {
      std::vector<int> adm;
      for (int b = 0; b < 6; ++b) {
        if ((b + 1) * 4 - 1 < i) adm.push_back(b);
      }
      for (int b : adm) {
        PI[static_cast<size_t>(i * 6 + b)] = 1.0 / static_cast<double>(adm.size());
      }
    }
    DataMap dm;
    dm["PI"] = TensorData{{24, 6}, std::move(PI)};
    save_npz(ex / "slowrl" / "slowrl.npz", dm);
  }

  // 14a. stories/stories_full.npz: sel's own corpus, where sel has downloaded
  // it (its cache: $SEL_CACHE, or ~/.cache/sel), normalised and split as sel's
  // run.py and reference.py do. Not written if the corpus is not there; the
  // gallery then runs the small program on stories.npz and says so.
  if (should_write(ex / "stories" / "stories_full.npz", force)) {
    fs::path cache;
    if (const char* c = std::getenv("SEL_CACHE")) cache = c;
    else if (const char* home = std::getenv("HOME")) cache = fs::path(home) / ".cache" / "sel";
    std::ifstream in(cache / "tinystories.txt", std::ios::binary);
    if (in) {
      std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      // reference.normalize: fold the typographic characters to ASCII...
      const std::pair<const char*, const char*> fold[] = {
          {"\xE2\x80\x9C", "\""}, {"\xE2\x80\x9D", "\""}, {"\xC2\x93", "\""}, {"\xC2\x94", "\""},
          {"\xE2\x80\x98", "'"},  {"\xE2\x80\x99", "'"},  {"\xC2\x92", "'"},  {"`", "'"},
          {"\xE2\x80\x93", "-"},  {"\xE2\x80\x94", "-"},  {"\xE2\x80\xA6", "..."},
          {"\xC3\xA9", "e"},      {"\xC3\xB1", "n"}};
      for (const auto& [from, to] : fold) {
        std::string out;
        out.reserve(raw.size());
        const size_t fl = std::strlen(from);
        size_t at = 0;
        for (size_t hit; (hit = raw.find(from, at)) != std::string::npos; at = hit + fl) {
          out.append(raw, at, hit - at);
          out.append(to);
        }
        out.append(raw, at, std::string::npos);
        raw.swap(out);
      }
      // ...then strip each story and join them with a blank line
      auto is_space = [](unsigned char c) {
        return c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '\f' || c == '\v';
      };
      const std::string mark = "<|endoftext|>";
      std::string text;
      text.reserve(raw.size());
      bool first = true;
      for (size_t at = 0;;) {
        size_t hit = raw.find(mark, at);
        size_t lo = at, hi = (hit == std::string::npos) ? raw.size() : hit;
        while (lo < hi && is_space(static_cast<unsigned char>(raw[lo]))) ++lo;
        while (hi > lo && is_space(static_cast<unsigned char>(raw[hi - 1]))) --hi;
        if (!first) text += "\n\n";
        text.append(raw, lo, hi - lo);
        first = false;
        if (hit == std::string::npos) break;
        at = hit + mark.size();
      }
      bool present[256] = {false};
      bool ascii = true;
      for (unsigned char ch : text) {
        present[ch] = true;
        ascii = ascii && ch < 128;
      }
      int lut[256], V = 0;
      for (int b = 0; b < 256; ++b) lut[b] = present[b] ? V++ : -1;   // sorted, as sel's vocab is
      const int64_t HOLD = 262144, L = 128, R = 256;
      const int64_t n = static_cast<int64_t>(text.size());
      if (ascii && n > HOLD + L) {
        std::vector<double> ids(text.size());
        for (size_t i = 0; i < text.size(); ++i) {
          ids[i] = static_cast<double>(lut[static_cast<unsigned char>(text[i])]);
        }
        const int64_t ntr = n - HOLD, stride = (HOLD - L - 1) / R;
        std::vector<double> Xte(static_cast<size_t>(R * L)), Yte(static_cast<size_t>(R * L));
        for (int64_t r = 0; r < R; ++r) {
          for (int64_t c = 0; c < L; ++c) {
            Xte[static_cast<size_t>(r * L + c)] = ids[static_cast<size_t>(ntr + r * stride + c)];
            Yte[static_cast<size_t>(r * L + c)] = ids[static_cast<size_t>(ntr + r * stride + c + 1)];
          }
        }
        std::cout << "stories_full: " << n << " characters, vocabulary " << V << "; training on "
                  << ntr << ", " << R << " held-out windows; first ids " << ids[0] << " " << ids[1]
                  << " " << ids[2] << " " << ids[3] << ", last " << ids[text.size() - 2] << " "
                  << ids[text.size() - 1] << "\n";
        DataMap dm;
        dm["V"] = scalar_td(static_cast<double>(V));
        dm["Str"] = vec_td(std::vector<double>(ids.begin(), ids.begin() + ntr));
        dm["Xte"] = TensorData{{R, L}, std::move(Xte)};
        dm["Yte"] = TensorData{{R, L}, std::move(Yte)};
        save_npz(ex / "stories" / "stories_full.npz", dm);
      }
    }
  }

  // 14. stories/stories.npz (load real TinyStories windows from sellab if present!)
  if (should_write(ex / "stories" / "stories.npz", force)) {
    bool wrote_real = false;
    if (!sellab.empty()) {
      fs::path sd = sellab / "examples" / "files" / "stories" / "data";
      std::vector<double> str_v, xte_v, yte_v;
      if (read_f32_bin(sd / "27-data.Str.bin", 4096, str_v) &&
          read_f32_bin(sd / "29-data.Xte.bin", 256 * 128, xte_v) &&
          read_f32_bin(sd / "30-data.Yte.bin", 256 * 128, yte_v)) {
        DataMap dm;
        dm["V"] = scalar_td(75.0);
        dm["Str"] = vec_td(std::move(str_v));
        dm["Xte"] = TensorData{{256, 128}, std::move(xte_v)};
        dm["Yte"] = TensorData{{256, 128}, std::move(yte_v)};
        save_npz(ex / "stories" / "stories.npz", dm);
        wrote_real = true;
      }
    }
    if (!wrote_real) {
      const char* story_snippet =
          "Once upon a time, there was a little girl named Lily. She loved to play in the sunny "
          "garden with her friendly dog Max. Every morning they looked for bright yellow flowers "
          "under the tall oak tree, laughed together, and shared a sweet red apple.\n\n";
      auto cdata = sel2metal::load_text_corpus;
      (void)cdata;
      std::string text;
      while (text.size() < 24000) text += story_snippet;
      bool present[256] = {false};
      for (unsigned char ch : text) present[ch] = true;
      int lut[256], V = 0;
      for (int b = 0; b < 256; ++b) lut[b] = present[b] ? V++ : -1;
      std::vector<double> ids(text.size());
      for (size_t i = 0; i < text.size(); ++i) {
        ids[i] = static_cast<double>(lut[static_cast<unsigned char>(text[i])]);
      }
      const int64_t Ntr = 16000, Nte = 64, L = 128;
      std::vector<double> Str(ids.begin(), ids.begin() + Ntr);
      std::vector<double> Xte(Nte * L), Yte(Nte * L);
      for (int64_t r = 0; r < Nte; ++r) {
        size_t off = static_cast<size_t>(Ntr + r * 37);
        for (int64_t c = 0; c < L; ++c) {
          Xte[static_cast<size_t>(r * L + c)] = ids[(off + static_cast<size_t>(c)) % ids.size()];
          Yte[static_cast<size_t>(r * L + c)] =
              ids[(off + static_cast<size_t>(c + 1)) % ids.size()];
        }
      }
      DataMap dm;
      dm["V"] = scalar_td(static_cast<double>(V));
      dm["Str"] = vec_td(std::move(Str));
      dm["Xte"] = TensorData{{Nte, L}, std::move(Xte)};
      dm["Yte"] = TensorData{{Nte, L}, std::move(Yte)};
      save_npz(ex / "stories" / "stories.npz", dm);
    }
  }

  // 15. swarm/{swarm,swarm_gallery}.npz
  auto write_swarm_instance = [&](const fs::path& p, int64_t N, int64_t T, double rot,
                                  double frac) {
    if (!should_write(p, force)) return;
    const double dmin = frac * 2.0 * std::sin(kPi / static_cast<double>(N));
    std::vector<double> P0(static_cast<size_t>(N * 2)), P1(static_cast<size_t>(N * 2));
    for (int64_t i = 0; i < N; ++i) {
      double a = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(N);
      P0[static_cast<size_t>(2 * i)] = std::cos(a);
      P0[static_cast<size_t>(2 * i + 1)] = std::sin(a);
      P1[static_cast<size_t>(2 * i)] = std::cos(a + rot);
      P1[static_cast<size_t>(2 * i + 1)] = std::sin(a + rot);
    }
    std::vector<double> dmin2(static_cast<size_t>(N * N), dmin * dmin);
    for (int64_t i = 0; i < N; ++i) dmin2[static_cast<size_t>(i * N + i)] = 0.0;
    DataMap dm;
    dm["N"] = scalar_td(static_cast<double>(N));
    dm["T"] = scalar_td(static_cast<double>(T));
    dm["T1"] = scalar_td(static_cast<double>(T + 1));
    dm["lam"] = scalar_td(2.0);
    dm["P0"] = TensorData{{N, 2}, std::move(P0)};
    dm["P1"] = TensorData{{N, 2}, std::move(P1)};
    dm["dmin2"] = TensorData{{N, N}, std::move(dmin2)};
    save_npz(p, dm);
  };
  write_swarm_instance(ex / "swarm" / "swarm.npz", 8, 24, 0.75 * kPi, 0.46);
  write_swarm_instance(ex / "swarm" / "swarm_gallery.npz", 24, 40, 0.98 * kPi, 0.90);

  // 16. teapot/teapot.npz: the rays sel's own picture is drawn from
  // (examples/files/teapot/reference.py, rays): 720 x 540 pixels, four rays a
  // pixel a quarter-pixel off centre, which the figure averages.
  if (should_write(ex / "teapot" / "teapot.npz", force)) {
    const int cols = 720, rows = 540, samples = 4;
    const double eye[3] = {0.15, 0.85, 4.15};
    double ahead[3] = {0.12 - eye[0], 0.10 - eye[1], 0.0 - eye[2]};
    const double al = std::sqrt(ahead[0] * ahead[0] + ahead[1] * ahead[1] + ahead[2] * ahead[2]);
    for (double& v : ahead) v /= al;
    // right = ahead x (0, 1, 0), up = right x ahead
    double right[3] = {-ahead[2], 0.0, ahead[0]};
    const double rl = std::sqrt(right[0] * right[0] + right[2] * right[2]);
    for (double& v : right) v /= rl;
    const double up[3] = {right[1] * ahead[2] - right[2] * ahead[1],
                          right[2] * ahead[0] - right[0] * ahead[2],
                          right[0] * ahead[1] - right[1] * ahead[0]};
    const double step = 2.0 / (rows - 1);
    const double shifts[4][2] = {{-0.25, -0.25}, {-0.25, 0.25}, {0.25, -0.25}, {0.25, 0.25}};
    const size_t npix = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::vector<double> dx(samples * npix), dy(samples * npix), dz(samples * npix);
    for (int s = 0; s < samples; ++s) {
      for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
          const double u = (j - (cols - 1) / 2.0 + shifts[s][0]) * step;
          const double v = ((rows - 1) / 2.0 - i + shifts[s][1]) * step;
          const double d[3] = {u * right[0] + v * up[0] + 2.35 * ahead[0],
                               u * right[1] + v * up[1] + 2.35 * ahead[1],
                               u * right[2] + v * up[2] + 2.35 * ahead[2]};
          const double dl = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
          const size_t idx = static_cast<size_t>(s) * npix + static_cast<size_t>(i) * cols + j;
          dx[idx] = d[0] / dl;
          dy[idx] = d[1] / dl;
          dz[idx] = d[2] / dl;
        }
      }
    }
    DataMap dm;
    dm["dx"] = vec_td(std::move(dx));
    dm["dy"] = vec_td(std::move(dy));
    dm["dz"] = vec_td(std::move(dz));
    dm["rows"] = scalar_td(static_cast<double>(rows));
    dm["cols"] = scalar_td(static_cast<double>(cols));
    dm["samples"] = scalar_td(static_cast<double>(samples));
    save_npz(ex / "teapot" / "teapot.npz", dm);
  }

  // 17. tline/{fano,line,match}.npz
  if (should_write(ex / "tline" / "fano.npz", force)) {
    DataMap dm;
    dm["c"] = scalar_td(2.0);
    dm["om"] = linspace_td(0.5, 1.5, 41);
    save_npz(ex / "tline" / "fano.npz", dm);
  }
  if (should_write(ex / "tline" / "line.npz", force)) {
    DataMap dm;
    dm["C"] = scalar_td(1.0);
    dm["G"] = scalar_td(0.05);
    dm["L"] = scalar_td(1.0);
    dm["R"] = scalar_td(0.3);
    dm["Rl"] = scalar_td(0.5);
    dm["Xl"] = scalar_td(0.4);
    dm["l"] = scalar_td(2.0);
    dm["om"] = scalar_td(1.0);
    save_npz(ex / "tline" / "line.npz", dm);
  }
  if (should_write(ex / "tline" / "match.npz", force)) {
    DataMap dm;
    dm["d0"] = scalar_td(1.93);
    dm["l0"] = scalar_td(0.53);
    dm["gr"] = scalar_td(-0.0108303);
    dm["gi"] = scalar_td(0.649819);
    save_npz(ex / "tline" / "match.npz", dm);
  }

  // 18. transport/{transport,transport_bench}.npz (@ -> lambda CoreText glyph point clouds!)
  if (should_write(ex / "transport" / "transport.npz", force)) {
    const int64_t n = 440, m = 360;
    std::vector<double> X = sample_glyph_points(@"@", n, 101ULL);
    std::vector<double> Y = sample_glyph_points(@"\u03BB", m, 202ULL);
    DataMap dm;
    dm["n"] = scalar_td(static_cast<double>(n));
    dm["m"] = scalar_td(static_cast<double>(m));
    dm["eps"] = scalar_td(0.01);
    dm["X"] = TensorData{{n, 2}, std::move(X)};
    dm["Y"] = TensorData{{m, 2}, std::move(Y)};
    dm["a"] = ones_td({n}, 1.0 / static_cast<double>(n));
    dm["b"] = ones_td({m}, 1.0 / static_cast<double>(m));
    save_npz(ex / "transport" / "transport.npz", dm);
  }
  if (should_write(ex / "transport" / "transport_bench.npz", force)) {
    const int64_t n = 2200, m = 1800;
    std::vector<double> X = sample_glyph_points(@"@", n, 101ULL);
    std::vector<double> Y = sample_glyph_points(@"\u03BB", m, 202ULL);
    DataMap dm;
    dm["n"] = scalar_td(static_cast<double>(n));
    dm["m"] = scalar_td(static_cast<double>(m));
    dm["eps"] = scalar_td(0.01);
    dm["X"] = TensorData{{n, 2}, std::move(X)};
    dm["Y"] = TensorData{{m, 2}, std::move(Y)};
    dm["a"] = ones_td({n}, 1.0 / static_cast<double>(n));
    dm["b"] = ones_td({m}, 1.0 / static_cast<double>(m));
    save_npz(ex / "transport" / "transport_bench.npz", dm);
  }

  // 19. turing/{turing,turing_bench}.npz (128x128 Gray-Scott 5-square seeded start matching reference.py!)
  auto write_turing = [&](const fs::path& p, int64_t n, int64_t T, int64_t T0, int64_t W) {
    std::mt19937_64 trng(0);
    std::normal_distribution<double> tnd(0.0, 1.0);
    std::vector<double> U0(static_cast<size_t>(n * n), 1.0);
    std::vector<double> V0(static_cast<size_t>(n * n), 0.0);
    const double sc = static_cast<double>(n) / 128.0;
    const int seeds[5][2] = {
        {static_cast<int>(64 * sc), static_cast<int>(64 * sc)},
        {static_cast<int>(20 * sc), static_cast<int>(30 * sc)},
        {static_cast<int>(100 * sc), static_cast<int>(90 * sc)},
        {static_cast<int>(30 * sc), static_cast<int>(100 * sc)},
        {static_cast<int>(95 * sc), static_cast<int>(25 * sc)},
    };
    int hw = std::max(2, static_cast<int>(4 * sc));
    for (const auto& s : seeds) {
      for (int r = std::max(0, s[0] - hw); r < std::min<int>(static_cast<int>(n), s[0] + hw); ++r) {
        for (int c = std::max(0, s[1] - hw); c < std::min<int>(static_cast<int>(n), s[1] + hw); ++c) {
          U0[static_cast<size_t>(r * n + c)] = 0.50;
          V0[static_cast<size_t>(r * n + c)] = 0.25;
        }
      }
    }
    for (int64_t idx = 0; idx < n * n; ++idx) {
      U0[static_cast<size_t>(idx)] += 0.02 * tnd(trng);
      V0[static_cast<size_t>(idx)] += 0.02 * std::abs(tnd(trng));
    }
    DataMap dm;
    dm["n"] = scalar_td(static_cast<double>(n));
    dm["Du"] = scalar_td(0.16);
    dm["Dv"] = scalar_td(0.08);
    dm["T"] = scalar_td(static_cast<double>(T));
    dm["T0"] = scalar_td(static_cast<double>(T0));
    dm["W"] = scalar_td(static_cast<double>(W));
    dm["dt"] = scalar_td(1.0);
    dm["f"] = scalar_td(0.0367);
    dm["k"] = scalar_td(0.0649);
    dm["th0"] = TensorData{{2}, {0.05, 0.05}};
    dm["U0"] = TensorData{{n, n}, std::move(U0)};
    dm["V0"] = TensorData{{n, n}, std::move(V0)};
    save_npz(p, dm);
  };
  if (should_write(ex / "turing" / "turing.npz", force)) {
    write_turing(ex / "turing" / "turing.npz", 128, 3500, 2000, 25);
  }
  if (should_write(ex / "turing" / "turing_bench.npz", force)) {
    write_turing(ex / "turing" / "turing_bench.npz", 128, 400, 300, 15);
  }

  // 20. video/{video,video_bench}.npz — Grace Hopper portrait camera pan + independently moving block!
  auto write_video = [&](const fs::path& p, int64_t n) {
    const double sc = static_cast<double>(n) / 192.0; // 1.0 for 192x192, 0.5 for 96x96
    const double inv_sc = 1.0 / sc;
    const double blk = 48.0 * sc;
    auto frame_at = [&](int t) {
      std::vector<double> fr(static_cast<size_t>(n * n), 0.0);
      double oy = 40.0 + 1.3 * t;
      double ox = 40.0 + 0.8 * t;
      double box_y = (30.0 - 0.9 * t) * sc;
      double box_x = (100.0 + 1.6 * t) * sc;
      for (int64_t r = 0; r < n; ++r) {
        for (int64_t c = 0; c < n; ++c) {
          double v = portrait_bilinear(oy + r * inv_sc, ox + c * inv_sc);
          double tr = static_cast<double>(r) - box_y;
          double tc = static_cast<double>(c) - box_x;
          if (tr >= 0.0 && tr < blk - 1.0 && tc >= 0.0 && tc < blk - 1.0) {
            v = portrait_bilinear(300.0 + tr * inv_sc, 60.0 + tc * inv_sc);
          }
          fr[static_cast<size_t>(r * n + c)] = v;
        }
      }
      return fr;
    };
    auto I1 = frame_at(0);
    auto I2 = frame_at(1);
    std::vector<double> Ix(static_cast<size_t>(n * n)), Iy(static_cast<size_t>(n * n)),
        It(static_cast<size_t>(n * n));
    for (int64_t r = 0; r < n; ++r) {
      for (int64_t c = 0; c < n; ++c) {
        size_t idx = static_cast<size_t>(r * n + c);
        if (r == 0) {
          Ix[idx] = I1[static_cast<size_t>(1 * n + c)] - I1[idx];
        } else if (r == n - 1) {
          Ix[idx] = I1[idx] - I1[static_cast<size_t>((n - 2) * n + c)];
        } else {
          Ix[idx] = 0.5 * (I1[static_cast<size_t>((r + 1) * n + c)] -
                           I1[static_cast<size_t>((r - 1) * n + c)]);
        }
        if (c == 0) {
          Iy[idx] = I1[static_cast<size_t>(r * n + 1)] - I1[idx];
        } else if (c == n - 1) {
          Iy[idx] = I1[idx] - I1[static_cast<size_t>(r * n + (n - 2))];
        } else {
          Iy[idx] = 0.5 * (I1[static_cast<size_t>(r * n + (c + 1))] -
                           I1[static_cast<size_t>(r * n + (c - 1))]);
        }
        It[idx] = I2[idx] - I1[idx];
      }
    }
    DataMap dm;
    dm["n"] = scalar_td(static_cast<double>(n));
    dm["lam"] = scalar_td(0.02);
    dm["Ix"] = TensorData{{n, n}, std::move(Ix)};
    dm["Iy"] = TensorData{{n, n}, std::move(Iy)};
    dm["It"] = TensorData{{n, n}, std::move(It)};
    save_npz(p, dm);
  };
  if (should_write(ex / "video" / "video.npz", force)) {
    write_video(ex / "video" / "video.npz", 96);
  }
  if (should_write(ex / "video" / "video_bench.npz", force)) {
    write_video(ex / "video" / "video_bench.npz", 192);
  }

  // 21. zoo/data.npz
  if (should_write(ex / "zoo" / "data.npz", force)) {
    std::error_code ec;
    fs::path repo_zoo = fs::path(sel_repo) / "examples" / "files" / "zoo" / "data.npz";
    if (!sel_repo.empty() && fs::exists(repo_zoo, ec)) {
      fs::create_directories(ex / "zoo");
      fs::copy_file(repo_zoo, ex / "zoo" / "data.npz", fs::copy_options::overwrite_existing, ec);
    } else {
      const int64_t C = 16, K = 16, Np = 4000;
      std::vector<double> cs(static_cast<size_t>(C));
      std::vector<double> r(static_cast<size_t>(C * K), 0.0);
      for (int64_t c = 0; c < C; ++c) {
        cs[static_cast<size_t>(c)] = static_cast<double>(c);
        r[static_cast<size_t>(c * K + c)] = 1.0;
        r[static_cast<size_t>(c * K + ((c + 1) % K))] = 0.4;
      }
      std::vector<double> pc(static_cast<size_t>(Np)), pw(static_cast<size_t>(Np)),
          pl(static_cast<size_t>(Np));
      for (int64_t i = 0; i < Np; ++i) {
        int64_t c = static_cast<int64_t>(rng() % static_cast<uint64_t>(C));
        int64_t w = c;
        int64_t l = (c + 2 + static_cast<int64_t>(rng() % static_cast<uint64_t>(K - 2))) % K;
        pc[static_cast<size_t>(i)] = static_cast<double>(c);
        pw[static_cast<size_t>(i)] = static_cast<double>(w);
        pl[static_cast<size_t>(i)] = static_cast<double>(l);
      }
      DataMap dm;
      dm["zoo_C"] = scalar_td(static_cast<double>(C));
      dm["zoo_K"] = scalar_td(static_cast<double>(K));
      dm["zoo_W0"] = normal_td(rng, {C, K}, 0.0, 0.5);
      dm["zoo_cs"] = vec_td(std::move(cs));
      dm["zoo_r"] = TensorData{{C, K}, std::move(r)};
      dm["zoo_pc"] = vec_td(std::move(pc));
      dm["zoo_pw"] = vec_td(std::move(pw));
      dm["zoo_pl"] = vec_td(std::move(pl));
      save_npz(ex / "zoo" / "data.npz", dm);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    bool force = false;
    fs::path out_dir = "build/sel_data";
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--force" || a == "-f") {
        force = true;
      } else {
        out_dir = a;
      }
    }
    try {
      std::string sel_repo = sel2metal::discover_sel_repo();
      gen_programs_and_root_assets(out_dir, force);
      gen_domain_npz_files(out_dir, sel_repo, force);
      return 0;
    } catch (const std::exception& e) {
      std::cerr << "gen_example_data error: " << e.what() << "\n";
      return 1;
    }
  }
}
