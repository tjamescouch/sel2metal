#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include "ir.hpp"
#include "npz.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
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
      for (int64_t j = 0; j < d; ++j) s += X.values[static_cast<size_t>(i * d + j)] * wt[static_cast<size_t>(j)];
      y[static_cast<size_t>(i)] = s;
    }
    for (int64_t i = 0; i < 30; ++i) {
      double s = 0.5 * nd(rng);
      for (int64_t j = 0; j < d; ++j) s += Xv.values[static_cast<size_t>(i * d + j)] * wt[static_cast<size_t>(j)];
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
    std::ofstream ofs(p_corpus, std::ios::binary);
    ofs << text;
  }

  fs::path p_tm2 = ex / "transformer" / "markov2.txt";
  if (should_write(p_tm2, force)) {
    std::error_code ec;
    fs::path p_mm2 = ex / "modern" / "markov2.txt";
    if (fs::exists(p_mm2, ec)) {
      fs::create_directories(p_tm2.parent_path());
      fs::copy_file(p_mm2, p_tm2, fs::copy_options::overwrite_existing, ec);
    } else {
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

void gen_domain_npz_files(const fs::path& ex, bool force) {
  std::mt19937_64 rng(20260201ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(0.0, 1.0);

  // 1. bilevel/data.npz
  if (should_write(ex / "bilevel" / "data.npz", force)) {
    const int64_t d = 5, d2 = 3;
    TensorData Xtr = normal_td(rng, {24, d});
    TensorData Xva = normal_td(rng, {60, d});
    std::vector<double> w_true = {1.2, -0.8, 0.5, 0.0, -0.4};
    std::vector<double> ytr(24), yva(60);
    for (int64_t i = 0; i < 24; ++i) {
      double s = 0.35 * nd(rng);
      for (int64_t j = 0; j < d; ++j) s += Xtr.values[static_cast<size_t>(i * d + j)] * w_true[static_cast<size_t>(j)];
      ytr[static_cast<size_t>(i)] = s;
    }
    for (int64_t i = 0; i < 60; ++i) {
      double s = 0.35 * nd(rng);
      for (int64_t j = 0; j < d; ++j) s += Xva.values[static_cast<size_t>(i * d + j)] * w_true[static_cast<size_t>(j)];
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

  // 2. circuit/{ladder,rectifier,tunnel}.npz
  if (should_write(ex / "circuit" / "ladder.npz", force)) {
    const int64_t nf = 8, m = 15;
    std::vector<double> B(static_cast<size_t>(m * nf), 0.0);
    int row = 0;
    // Shunt branches to ground on each node 0..7
    for (int i = 0; i < 8; ++i, ++row) {
      B[static_cast<size_t>(row * nf + i)] = 1.0;
    }
    // Series branches between i and i+1 for i = 0..6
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

  // 3. codec/{codec,decode}.npz
  auto make_glyph_patch = [&](int idx, std::vector<double>& dst, size_t offset) {
    double cx = 15.5 + 4.0 * std::sin(0.37 * idx);
    double cy = 15.5 + 4.0 * std::cos(0.29 * idx);
    double rad = 6.0 + (idx % 5);
    for (int r = 0; r < 32; ++r) {
      for (int c = 0; c < 32; ++c) {
        double dx = c - cx, dy = r - cy;
        double d2 = dx * dx + dy * dy;
        dst[offset + static_cast<size_t>(r * 32 + c)] =
            std::exp(-d2 / (2.0 * rad * rad));
      }
    }
  };
  if (should_write(ex / "codec" / "codec.npz", force)) {
    const int64_t R = 1116, D = 1024, Hh = 96, K = 16;
    std::vector<double> X(static_cast<size_t>(R * D), 0.0);
    for (int64_t i = 0; i < R; ++i) make_glyph_patch(static_cast<int>(i), X, static_cast<size_t>(i * D));
    DataMap dm;
    dm["R"] = scalar_td(static_cast<double>(R));
    dm["D"] = scalar_td(static_cast<double>(D));
    dm["Hh"] = scalar_td(static_cast<double>(Hh));
    dm["K"] = scalar_td(static_cast<double>(K));
    dm["s2"] = scalar_td(0.003);
    dm["X"] = TensorData{{R, D}, std::move(X)};
    dm["Ns"] = normal_td(rng, {R, K});
    save_npz(ex / "codec" / "codec.npz", dm);
  }
  if (should_write(ex / "codec" / "decode.npz", force)) {
    const int64_t Re = 288, D = 1024, Hh = 96, K = 16, K2 = 32;
    std::vector<double> Xe(static_cast<size_t>(Re * D), 0.0);
    for (int64_t i = 0; i < Re; ++i) make_glyph_patch(static_cast<int>(i), Xe, static_cast<size_t>(i * D));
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

  // 4. ct/ct.npz
  if (should_write(ex / "ct" / "ct.npz", force)) {
    const int64_t m = 48, V = 30, S = 71;
    const double I0 = 5000.0;
    TensorData c = linspace_td(-23.5, 23.5, m);
    TensorData s = linspace_td(-35.0, 35.0, S);
    std::vector<double> th(static_cast<size_t>(V));
    for (int64_t v = 0; v < V; ++v) th[static_cast<size_t>(v)] = kPi * static_cast<double>(v) / static_cast<double>(V);

    std::vector<double> phantom(static_cast<size_t>(m * m), 0.0);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < m; ++j) {
        double y = c.values[static_cast<size_t>(i)] / 24.0;
        double x = c.values[static_cast<size_t>(j)] / 24.0;
        if (x * x / 0.45 + y * y / 0.70 <= 1.0) phantom[static_cast<size_t>(i * m + j)] = 0.03;
        if ((x - 0.2) * (x - 0.2) + (y - 0.15) * (y - 0.15) <= 0.06) {
          phantom[static_cast<size_t>(i * m + j)] = 0.06;
        }
      }
    }
    std::vector<double> I(static_cast<size_t>(V * S), I0);
    for (int64_t v = 0; v < V; ++v) {
      double ct = std::cos(th[static_cast<size_t>(v)]), st = std::sin(th[static_cast<size_t>(v)]);
      for (int64_t t = 0; t < S; ++t) {
        double proj = 0.0;
        for (int64_t i = 0; i < m; ++i) {
          for (int64_t j = 0; j < m; ++j) {
            double w = std::max(0.0, 1.0 - std::abs(c.values[static_cast<size_t>(j)] * ct +
                                                    c.values[static_cast<size_t>(i)] * st -
                                                    s.values[static_cast<size_t>(t)]));
            proj += w * phantom[static_cast<size_t>(i * m + j)];
          }
        }
        I[static_cast<size_t>(v * S + t)] = std::max(1.0, I0 * std::exp(-proj));
      }
    }
    DataMap dm;
    dm["m"] = scalar_td(static_cast<double>(m));
    dm["V"] = scalar_td(static_cast<double>(V));
    dm["I0"] = scalar_td(I0);
    dm["eps"] = scalar_td(1e-6);
    dm["l2"] = scalar_td(6.0);
    dm["ltv"] = scalar_td(0.1);
    dm["c"] = std::move(c);
    dm["s"] = std::move(s);
    dm["th"] = vec_td(std::move(th));
    dm["I"] = TensorData{{V, S}, std::move(I)};
    save_npz(ex / "ct" / "ct.npz", dm);
  }

  // 5. diffusion/ddpm.npz
  if (should_write(ex / "diffusion" / "ddpm.npz", force)) {
    const int64_t N = 2048, Dout = 64, Din = 72;
    std::vector<double> Xin(static_cast<size_t>(N * Din), 0.0);
    std::vector<double> Yeps(static_cast<size_t>(N * Dout), 0.0);
    for (int64_t n = 0; n < N; ++n) {
      int cls = static_cast<int>(n % 4);
      int t = 1 + static_cast<int>(n % 40);
      double alpha_bar = std::pow(0.92, t);
      double sa = std::sqrt(alpha_bar), sb = std::sqrt(1.0 - alpha_bar);
      for (int64_t i = 0; i < Dout; ++i) {
        int r = static_cast<int>(i / 8), c = static_cast<int>(i % 8);
        double clean = ((cls == 0 && (r == 3 || c == 3)) || (cls == 1 && r == c) ||
                        (cls == 2 && (r + c == 7)) ||
                        (cls == 3 && r >= 2 && r <= 5 && c >= 2 && c <= 5))
                           ? 1.0
                           : -1.0;
        double eps = nd(rng);
        Yeps[static_cast<size_t>(n * Dout + i)] = eps;
        Xin[static_cast<size_t>(n * Din + i)] = sa * clean + sb * eps;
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

  // 6. frontier/frontier.npz
  if (should_write(ex / "frontier" / "frontier.npz", force)) {
    const int64_t N = 8;
    TensorData A = normal_td(rng, {N, N}, 0.0, 0.06);
    std::vector<double> S(static_cast<size_t>(N * N), 0.0);
    for (int64_t i = 0; i < N; ++i) {
      for (int64_t j = 0; j < N; ++j) {
        double acc = (i == j) ? 0.015 : 0.0;
        for (int64_t k = 0; k < N; ++k) {
          acc += A.values[static_cast<size_t>(i * N + k)] * A.values[static_cast<size_t>(j * N + k)];
        }
        S[static_cast<size_t>(i * N + j)] = acc;
      }
    }
    DataMap dm;
    dm["N"] = scalar_td(static_cast<double>(N));
    dm["S"] = TensorData{{N, N}, std::move(S)};
    dm["mu"] = linspace_td(0.01, 0.12, N);
    dm["rf"] = scalar_td(0.02);
    dm["rt"] = scalar_td(0.05);
    save_npz(ex / "frontier" / "frontier.npz", dm);
  }

  // 7. grpo/grpo.npz
  if (should_write(ex / "grpo" / "grpo.npz", force)) {
    const int64_t C = 32, K = 16;
    std::vector<double> cs(static_cast<size_t>(C));
    std::vector<double> r(static_cast<size_t>(C * K), 0.0);
    for (int64_t c = 0; c < C; ++c) {
      cs[static_cast<size_t>(c)] = static_cast<double>(c);
      r[static_cast<size_t>(c * K + (c % K))] = 1.0;
    }
    DataMap dm;
    dm["C"] = scalar_td(static_cast<double>(C));
    dm["K"] = scalar_td(static_cast<double>(K));
    dm["G"] = scalar_td(8.0);
    dm["b"] = scalar_td(0.04);
    dm["e"] = scalar_td(0.2);
    dm["p0"] = scalar_td(0.5);
    dm["W0"] = zeros_td({C, K});
    dm["cs"] = vec_td(std::move(cs));
    dm["r"] = TensorData{{C, K}, std::move(r)};
    save_npz(ex / "grpo" / "grpo.npz", dm);
  }

  // 8. h2plus/h2plus.npz
  if (should_write(ex / "h2plus" / "h2plus.npz", force)) {
    DataMap dm;
    dm["R0"] = scalar_td(2.0);
    save_npz(ex / "h2plus" / "h2plus.npz", dm);
  }

  // 9. merton/policy.npz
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
    std::vector<double> M(static_cast<size_t>(n * n), 1.0);
    std::vector<double> V0(static_cast<size_t>(n * n), 1e9);
    std::vector<double> c(static_cast<size_t>(n * n), 1.0);
    for (int64_t i = 0; i < n; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        c[static_cast<size_t>(i * n + j)] = 1.0 + 0.3 * ud(rng);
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

  // 11. pll/{detector,pll}.npz
  if (should_write(ex / "pll" / "detector.npz", force)) {
    const int64_t T = 201, N = 128;
    TensorData th = normal_td(rng, {T, N}, 0.0, 0.35);
    std::vector<double> y(static_cast<size_t>(T * N));
    for (size_t i = 0; i < y.size(); ++i) y[i] = std::sin(th.values[i]) + 0.1 * nd(rng);
    DataMap dm;
    dm["theta"] = std::move(th);
    dm["y"] = TensorData{{T, N}, std::move(y)};
    save_npz(ex / "pll" / "detector.npz", dm);
  }
  if (should_write(ex / "pll" / "pll.npz", force)) {
    DataMap dm;
    dm["k0"] = TensorData{{2}, {0.2, 0.01}};
    dm["nz"] = normal_td(rng, {401}, 0.0, 0.05);
    save_npz(ex / "pll" / "pll.npz", dm);
  }

  // 12. raytrace/raytrace.npz
  if (should_write(ex / "raytrace" / "raytrace.npz", force)) {
    const int W = 32, H = 32;
    std::vector<double> dx(W * H), dy(W * H), dz(W * H), r(W * H), g(W * H), b(W * H);
    for (int i = 0; i < H; ++i) {
      for (int j = 0; j < W; ++j) {
        double u = (2.0 * (j + 0.5) / W - 1.0) * 0.55;
        double v = (1.0 - 2.0 * (i + 0.5) / H) * 0.55;
        double w = 1.0;
        double len = std::sqrt(u * u + v * v + w * w);
        size_t idx = static_cast<size_t>(i * W + j);
        dx[idx] = u / len;
        dy[idx] = v / len;
        dz[idx] = w / len;
        r[idx] = 0.08 + 0.04 * (v + 0.55);
        g[idx] = 0.10 + 0.05 * (v + 0.55);
        b[idx] = 0.24 + 0.06 * (v + 0.55);
      }
    }
    DataMap dm;
    dm["dx"] = vec_td(std::move(dx));
    dm["dy"] = vec_td(std::move(dy));
    dm["dz"] = vec_td(std::move(dz));
    dm["red"] = vec_td(std::move(r));
    dm["green"] = vec_td(std::move(g));
    dm["blue"] = vec_td(std::move(b));
    dm["lx"] = scalar_td(-0.550744);
    dm["ly"] = scalar_td(0.720974);
    dm["lz"] = scalar_td(-0.420568);
    save_npz(ex / "raytrace" / "raytrace.npz", dm);
  }

  // 13. slowrl/slowrl.npz
  if (should_write(ex / "slowrl" / "slowrl.npz", force)) {
    std::vector<double> PI(24 * 6, 0.0);
    for (int i = 0; i < 24; ++i) {
      int b = std::max(0, (i / 4) - 2);
      PI[static_cast<size_t>(i * 6 + b)] = 1.0;
    }
    DataMap dm;
    dm["PI"] = TensorData{{24, 6}, std::move(PI)};
    save_npz(ex / "slowrl" / "slowrl.npz", dm);
  }

  // 14. stories/stories.npz
  if (should_write(ex / "stories" / "stories.npz", force)) {
    const int64_t V = 30, Ntr = 6000, Nte = 32, L = 128;
    std::vector<double> Str(static_cast<size_t>(Ntr));
    for (int64_t i = 0; i < Ntr; ++i) Str[static_cast<size_t>(i)] = static_cast<double>((i * 7 + (i / 5)) % V);
    std::vector<double> Xte(static_cast<size_t>(Nte * L)), Yte(static_cast<size_t>(Nte * L));
    for (int64_t r = 0; r < Nte; ++r) {
      for (int64_t c = 0; c < L; ++c) {
        int64_t pos = r * 17 + c;
        Xte[static_cast<size_t>(r * L + c)] = static_cast<double>((pos * 7 + (pos / 5)) % V);
        int64_t p1 = pos + 1;
        Yte[static_cast<size_t>(r * L + c)] = static_cast<double>((p1 * 7 + (p1 / 5)) % V);
      }
    }
    DataMap dm;
    dm["V"] = scalar_td(static_cast<double>(V));
    dm["Str"] = vec_td(std::move(Str));
    dm["Xte"] = TensorData{{Nte, L}, std::move(Xte)};
    dm["Yte"] = TensorData{{Nte, L}, std::move(Yte)};
    save_npz(ex / "stories" / "stories.npz", dm);
  }

  // 15. swarm/swarm.npz
  if (should_write(ex / "swarm" / "swarm.npz", force)) {
    const int64_t N = 8, T = 24;
    std::vector<double> P0(static_cast<size_t>(N * 2)), P1(static_cast<size_t>(N * 2));
    for (int64_t i = 0; i < N; ++i) {
      double a = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(N);
      P0[static_cast<size_t>(2 * i)] = std::cos(a);
      P0[static_cast<size_t>(2 * i + 1)] = std::sin(a);
      P1[static_cast<size_t>(2 * i)] = -std::cos(a + 0.3);
      P1[static_cast<size_t>(2 * i + 1)] = -std::sin(a + 0.3);
    }
    std::vector<double> dmin2(static_cast<size_t>(N * N), 0.123952);
    for (int64_t i = 0; i < N; ++i) dmin2[static_cast<size_t>(i * N + i)] = 0.0;
    DataMap dm;
    dm["N"] = scalar_td(static_cast<double>(N));
    dm["T"] = scalar_td(static_cast<double>(T));
    dm["T1"] = scalar_td(static_cast<double>(T + 1));
    dm["lam"] = scalar_td(2.0);
    dm["P0"] = TensorData{{N, 2}, std::move(P0)};
    dm["P1"] = TensorData{{N, 2}, std::move(P1)};
    dm["dmin2"] = TensorData{{N, N}, std::move(dmin2)};
    save_npz(ex / "swarm" / "swarm.npz", dm);
  }

  // 16. teapot/teapot.npz (also upgrade if missing 'rows'/'cols')
  fs::path p_teapot = ex / "teapot" / "teapot.npz";
  bool need_teapot = should_write(p_teapot, force);
  if (!need_teapot) {
    try {
      auto cur = sel2metal::load_data_file(p_teapot.string());
      if (!cur.count("rows") || !cur.count("cols")) need_teapot = true;
    } catch (...) {
      need_teapot = true;
    }
  }
  if (need_teapot) {
    const int cols = 64, rows = 48;
    // Camera eye=[0.15, 0.85, 4.15], target=[0.05, 0.0, 0.0], fov ~38 deg
    const double ex0 = 0.15, ey0 = 0.85, ez0 = 4.15;
    const double tx0 = 0.05, ty0 = 0.0, tz0 = 0.0;
    double fx = tx0 - ex0, fy = ty0 - ey0, fz = tz0 - ez0;
    double fl = std::sqrt(fx * fx + fy * fy + fz * fz);
    fx /= fl;
    fy /= fl;
    fz /= fl;
    // right = normalize(cross(f, [0,1,0])) = normalize([-fz, 0, fx])
    double rx = -fz, ry = 0.0, rz = fx;
    double rl = std::sqrt(rx * rx + rz * rz);
    rx /= rl;
    rz /= rl;
    // up = cross(r, f)
    double ux = ry * fz - rz * fy;
    double uy = rz * fx - rx * fz;
    double uz = rx * fy - ry * fx;

    const double aspect = static_cast<double>(cols) / static_cast<double>(rows);
    const double scale = 0.36;
    std::vector<double> dx(rows * cols), dy(rows * cols), dz(rows * cols);
    for (int i = 0; i < rows; ++i) {
      for (int j = 0; j < cols; ++j) {
        double px = (2.0 * (j + 0.5) / cols - 1.0) * aspect * scale;
        double py = (1.0 - 2.0 * (i + 0.5) / rows) * scale;
        double vx = fx + px * rx + py * ux;
        double vy = fy + px * ry + py * uy;
        double vz = fz + px * rz + py * uz;
        double vl = std::sqrt(vx * vx + vy * vy + vz * vz);
        size_t idx = static_cast<size_t>(i * cols + j);
        dx[idx] = vx / vl;
        dy[idx] = vy / vl;
        dz[idx] = vz / vl;
      }
    }
    DataMap dm;
    dm["dx"] = vec_td(std::move(dx));
    dm["dy"] = vec_td(std::move(dy));
    dm["dz"] = vec_td(std::move(dz));
    dm["rows"] = scalar_td(static_cast<double>(rows));
    dm["cols"] = scalar_td(static_cast<double>(cols));
    save_npz(p_teapot, dm);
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

  // 18. transport/transport.npz
  if (should_write(ex / "transport" / "transport.npz", force)) {
    const int64_t n = 220, m = 180;
    std::vector<double> X(static_cast<size_t>(n * 2)), Y(static_cast<size_t>(m * 2));
    for (int64_t i = 0; i < n; ++i) {
      double a = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(n);
      X[static_cast<size_t>(2 * i)] = 0.85 * std::cos(a) + 0.03 * nd(rng);
      X[static_cast<size_t>(2 * i + 1)] = 0.85 * std::sin(a) + 0.03 * nd(rng);
    }
    for (int64_t j = 0; j < m; ++j) {
      double a = 2.0 * kPi * static_cast<double>(j) / static_cast<double>(m);
      Y[static_cast<size_t>(2 * j)] = 0.5 + 0.5 * std::cos(a) + 0.03 * nd(rng);
      Y[static_cast<size_t>(2 * j + 1)] = -0.3 + 0.6 * std::sin(a) + 0.03 * nd(rng);
    }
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

  // 19. turing/turing.npz
  if (should_write(ex / "turing" / "turing.npz", force)) {
    const int64_t n = 48;
    std::vector<double> U0(static_cast<size_t>(n * n), 1.0);
    std::vector<double> V0(static_cast<size_t>(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        size_t idx = static_cast<size_t>(i * n + j);
        U0[idx] = 1.0 + 0.01 * nd(rng);
        V0[idx] = 0.01 * ud(rng);
        if (i >= 20 && i < 28 && j >= 20 && j < 28) {
          U0[idx] = 0.50;
          V0[idx] = 0.25;
        }
      }
    }
    DataMap dm;
    dm["n"] = scalar_td(static_cast<double>(n));
    dm["Du"] = scalar_td(0.16);
    dm["Dv"] = scalar_td(0.08);
    dm["T"] = scalar_td(120.0);
    dm["T0"] = scalar_td(80.0);
    dm["W"] = scalar_td(15.0);
    dm["dt"] = scalar_td(1.0);
    dm["f"] = scalar_td(0.0367);
    dm["k"] = scalar_td(0.0649);
    dm["th0"] = TensorData{{2}, {0.05, 0.05}};
    dm["U0"] = TensorData{{n, n}, std::move(U0)};
    dm["V0"] = TensorData{{n, n}, std::move(V0)};
    save_npz(ex / "turing" / "turing.npz", dm);
  }

  // 20. video/video.npz
  if (should_write(ex / "video" / "video.npz", force)) {
    const int64_t n = 64;
    std::vector<double> Ix(static_cast<size_t>(n * n)), Iy(static_cast<size_t>(n * n)),
        It(static_cast<size_t>(n * n));
    for (int64_t i = 0; i < n; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        double x = (static_cast<double>(j) - 31.5) / 10.0;
        double y = (static_cast<double>(i) - 31.5) / 10.0;
        double g = std::exp(-0.5 * (x * x + y * y));
        double gx = -x * g * 0.1;
        double gy = -y * g * 0.1;
        size_t idx = static_cast<size_t>(i * n + j);
        Ix[idx] = gx;
        Iy[idx] = gy;
        It[idx] = -(0.6 * gx - 0.4 * gy);
      }
    }
    DataMap dm;
    dm["n"] = scalar_td(static_cast<double>(n));
    dm["lam"] = scalar_td(0.02);
    dm["Ix"] = TensorData{{n, n}, std::move(Ix)};
    dm["Iy"] = TensorData{{n, n}, std::move(Iy)};
    dm["It"] = TensorData{{n, n}, std::move(It)};
    save_npz(ex / "video" / "video.npz", dm);
  }

  // 21. zoo/data.npz
  if (should_write(ex / "zoo" / "data.npz", force)) {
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

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    bool force = false;
    fs::path examples_dir = "examples";
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--force" || a == "-f") {
        force = true;
      } else {
        examples_dir = a;
      }
    }
    try {
      gen_programs_and_root_assets(examples_dir, force);
      gen_domain_npz_files(examples_dir, force);
      return 0;
    } catch (const std::exception& e) {
      std::cerr << "gen_example_data error: " << e.what() << "\n";
      return 1;
    }
  }
}
