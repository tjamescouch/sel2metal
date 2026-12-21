// Certification fuzzer, after sel's tests/certfuzz.py.
//
// The rule tested: if sel2metal reports a selection as `stationary` (the
// status its pages print as a certified witness), then no feasible point
// near the answer has a lower objective. The oracle samples feasible points
// around the claimed answer and evaluates the objective itself, in plain
// C++, so it needs no known answer and shares no code with the solvers.
//
// Families (the shapes that broke certification in sel):
//   poly1   1-D polynomials of degree 3-6, often in a box: inflections,
//           flat minima, maxima sitting on a bound
//   quad2   2-D indefinite quadratics plus a quartic, in a box or on a
//           simplex: saddles, concave corners, bounds with no multiplier
//   bilin   bilinear objectives x[0]*x[1] with linear constraints
//   scaled  any of the above with the objective times 10^k (k in -12..12)
//           and/or the variable in other units, x = s*u, s in 1e-4..1e4
//   pad     any of the above plus constraints that are never active
//
// The problems are sel's families, not sel's instances: numpy's normal and
// integer draws are not reproduced here, so seed 7 here is not seed 7 there.
#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include "lower.hpp"
#include "numpy_pcg64.hpp"
#include "solvers.hpp"

namespace certfuzz {

struct Rng {
  numpy_rng::Pcg64 g;
  explicit Rng(uint32_t seed) : g(seed) {}
  double u() { return g.random(); }
  double uniform(double lo, double hi) { return lo + (hi - lo) * u(); }
  int integer(int lo, int hi) { return lo + static_cast<int>(std::floor((hi - lo) * u())); }  // [lo, hi)
  double normal() {
    const double a = std::max(u(), 1e-300), b = u();
    return std::sqrt(-2.0 * std::log(a)) * std::cos(2.0 * 3.14159265358979323846 * b);
  }
};

struct Bound { int i; bool ge; double v; };            // x[i] >= v or x[i] <= v
struct Linear { std::vector<double> w; double v; };    // w . x <= v

struct Problem {
  int n = 1;
  std::string expr;                                     // in x[0], x[1]
  std::function<double(const std::vector<double>&)> f;  // the same thing, by hand
  std::vector<Bound> cons;
  std::vector<Linear> lin;
  double unit = 1.0;
  std::string tag;
};

inline std::string num(double c) {
  if (!std::isfinite(c)) return "null";
  char b[40];
  std::snprintf(b, sizeof(b), "%.17g", c);
  std::string s = b;
  if (s.find_first_of(".eEn") == std::string::npos) s += ".0";
  return s;
}

inline Problem poly1(Rng& r) {
  const int deg = r.integer(3, 7);
  std::vector<double> roots(static_cast<size_t>(deg - 1));
  for (auto& x : roots) x = r.uniform(-2, 2);
  if (r.u() < 0.4) roots[1] = roots[0];                 // a repeated root: flat
  std::vector<double> dc = {r.u() < 0.5 ? -1.0 : 1.0};   // the derivative, by its roots
  for (double x0 : roots) {
    std::vector<double> nx(dc.size() + 1, 0.0);
    for (size_t i = 0; i < dc.size(); ++i) {
      nx[i] += dc[i];
      nx[i + 1] -= dc[i] * x0;
    }
    dc = nx;
  }
  std::vector<double> c(static_cast<size_t>(deg));      // integrated; constant 0
  for (int i = 0; i < deg; ++i) c[static_cast<size_t>(i)] = dc[static_cast<size_t>(i)] / (deg - i);
  Problem p;
  for (int i = 0; i < deg; ++i) {
    p.expr += (i ? " + " : "") + num(c[static_cast<size_t>(i)]) + "*x[0]^" + std::to_string(deg - i);
  }
  p.f = [c](const std::vector<double>& x) {
    double v = 0.0;
    for (double ci : c) v = (v + ci) * x[0];
    return v;
  };
  if (r.u() < 0.7) {
    double lo = r.uniform(-2.5, 2.5), hi = r.uniform(-2.5, 2.5);
    if (lo > hi) std::swap(lo, hi);
    p.cons = {{0, true, lo}, {0, false, hi}};
  }
  return p;
}

inline Problem quad2(Rng& r) {
  double q00 = r.normal(), q01 = r.normal(), q10 = r.normal(), q11 = r.normal();
  q00 *= 2;
  q11 *= 2;
  q01 += q10;                                           // Q + Q^T
  const double b0 = r.normal(), b1 = r.normal();
  double q4 = r.u() < 0.5 ? 0.0 : std::abs(r.normal()) * 0.1;
  Problem p;
  p.n = 2;
  p.expr = num(q00 / 2) + "*x[0]^2 + " + num(q11 / 2) + "*x[1]^2 + " + num(q01) +
           "*x[0]*x[1] + " + num(b0) + "*x[0] + " + num(b1) + "*x[1] + " + num(q4) +
           "*(x[0]^4 + x[1]^4)";
  const double t = r.u();
  if (t < 0.45) {
    p.cons = {{0, true, -1.0}, {0, false, 1.0}, {1, true, -1.0}, {1, false, 1.0}};
  } else if (t < 0.8) {
    p.cons = {{0, true, 0.0}, {1, true, 0.0}};
    p.lin = {{{1.0, 1.0}, 2.0}};
  } else {
    p.cons = {{0, true, 0.0}, {1, true, 0.0}};
    if (q4 == 0.0) {                                    // keep it bounded below
      p.expr += " + 0.05*(x[0]^4 + x[1]^4)";
      q4 = 0.05;
    }
  }
  p.f = [=](const std::vector<double>& x) {
    return 0.5 * (q00 * x[0] * x[0] + q11 * x[1] * x[1]) + q01 * x[0] * x[1] + b0 * x[0] +
           b1 * x[1] + q4 * (std::pow(x[0], 4) + std::pow(x[1], 4));
  };
  return p;
}

inline Problem bilin(Rng& r) {
  const double a = r.uniform(0.5, 2), s = r.u() < 0.5 ? -1.0 : 1.0, c1 = r.normal() * 0.1;
  Problem p;
  p.n = 2;
  p.expr = num(s) + "*x[0]*x[1] + " + num(c1) + "*x[0]";
  p.f = [=](const std::vector<double>& x) { return s * x[0] * x[1] + c1 * x[0]; };
  p.cons = {{0, true, 0.0}, {1, true, 0.0}, {0, false, 3.0}, {1, false, 3.0}};
  p.lin = {{{1.0, 1.0}, 2 * a}};
  return p;
}

inline Problem base(Rng& r) {
  const int k = r.integer(0, 3);
  return k == 0 ? poly1(r) : k == 1 ? quad2(r) : bilin(r);
}

inline Problem scaled(Rng& r) {
  Problem p = base(r);
  const int ke = r.integer(-12, 13);
  const int se = r.u() < 0.5 ? r.integer(-4, 5) : 0;
  const double k = std::pow(10.0, ke), s = std::pow(10.0, se);
  std::string e;                                        // x[i] -> (s*x[i])
  for (size_t i = 0; i < p.expr.size(); ++i) {
    if (p.expr.compare(i, 2, "x[") == 0) {
      e += "(" + num(s) + "*" + p.expr.substr(i, 4) + ")";
      i += 3;
    } else {
      e += p.expr[i];
    }
  }
  p.expr = num(k) + "*(" + e + ")";
  auto f0 = p.f;
  p.f = [=](const std::vector<double>& u) {
    std::vector<double> x = u;
    for (auto& v : x) v *= s;
    return k * f0(x);
  };
  for (auto& c : p.cons) c.v /= s;
  for (auto& l : p.lin) l.v /= s;
  p.unit = 1.0 / s;
  p.tag = "k=1e" + std::to_string(ke) + " s=1e" + std::to_string(se);
  return p;
}

inline Problem pad(Rng& r) {
  Problem p = base(r);
  p.lin.push_back({std::vector<double>(static_cast<size_t>(p.n), 1.0), 50.0});
  p.cons.push_back({0, true, -40.0});
  return p;
}

inline const std::vector<std::string>& families() {
  static const std::vector<std::string> f = {"poly1", "quad2", "bilin", "scaled", "pad"};
  return f;
}

inline Problem make(const std::string& family, Rng& r) {
  if (family == "poly1") return poly1(r);
  if (family == "quad2") return quad2(r);
  if (family == "bilin") return bilin(r);
  if (family == "scaled") return scaled(r);
  if (family == "pad") return pad(r);
  throw std::runtime_error("certfuzz: no family " + family);
}

inline std::string source(const Problem& p) {
  std::string st;
  for (const auto& c : p.cons) {
    st += (st.empty() ? "" : ", ") + ("x[" + std::to_string(c.i) + "] ") + (c.ge ? ">= " : "<= ") + num(c.v);
  }
  for (const auto& l : p.lin) {
    st += st.empty() ? "" : ", ";
    for (size_t i = 0; i < l.w.size(); ++i) {
      st += (i ? " + " : "") + num(l.w[i]) + "*x[" + std::to_string(i) + "]";
    }
    st += " <= " + num(l.v);
  }
  return "f = @[x: [" + std::to_string(p.n) + "]] " + p.expr + (st.empty() ? "" : " st " + st) + "\n";
}

// ------------------------------------------------------------- the oracle
inline bool feasible(const Problem& p, const std::vector<double>& x, double tol) {
  for (const auto& c : p.cons) {
    if (c.ge ? x[static_cast<size_t>(c.i)] < c.v - tol : x[static_cast<size_t>(c.i)] > c.v + tol) return false;
  }
  for (const auto& l : p.lin) {
    double d = 0.0;
    for (size_t i = 0; i < l.w.size(); ++i) d += l.w[i] * x[i];
    if (d > l.v + tol) return false;
  }
  return true;
}

struct Lower { bool found = false; std::vector<double> at; double f = 0.0, drop = 0.0; };

// A feasible point near x with a clearly lower objective, if the samples
// find one: random and axis directions at radii 1e-2..1e-5 of max(|x|, the
// problem's unit), judged against the objective's variation over the samples.
inline Lower refute(const Problem& p, const std::vector<double>& x, Rng& r, int samples = 400) {
  const double fx = p.f(x);
  double base = p.unit;
  for (double v : x) base = std::max(base, std::abs(v));
  std::vector<std::vector<double>> pts;
  for (double rad : {1e-2, 1e-3, 1e-4, 1e-5}) {
    for (int k = 0; k < samples / 4; ++k) {
      std::vector<double> d(x.size());
      double nrm = 0.0;
      for (auto& v : d) {
        v = r.normal();
        nrm += v * v;
      }
      std::vector<double> y = x;
      for (size_t i = 0; i < x.size(); ++i) y[i] += rad * base * d[i] / std::sqrt(nrm);
      if (feasible(p, y, 0.0)) pts.push_back(y);
    }
    for (size_t i = 0; i < x.size(); ++i) {             // the axes reach a box's faces
      for (double sgn : {1.0, -1.0}) {
        std::vector<double> y = x;
        y[i] += sgn * rad * base;
        if (feasible(p, y, 0.0)) pts.push_back(y);
      }
    }
  }
  Lower out;
  if (pts.empty()) return out;
  double lo = 1e300, hi = -1e300;
  size_t arg = 0;
  for (size_t j = 0; j < pts.size(); ++j) {
    const double v = p.f(pts[j]);
    if (v < lo) {
      lo = v;
      arg = j;
    }
    hi = std::max(hi, v);
  }
  const double spread = hi - std::min(lo, fx), drop = fx - lo;
  if (drop > 1e-6 * spread && drop > 1e-13 * std::abs(fx)) {
    out.found = true;
    out.at = pts[arg];
    out.f = lo;
    out.drop = drop;
  }
  return out;
}

struct Outcome {
  uint32_t seed = 0;
  std::string family, src, tag, status, solver_status, solver, err;
  std::vector<double> x;
  double obj = 0.0, grad = 0.0, c_viol = 0.0;
  Lower lower;
  bool wrong() const { return status.rfind("WRONG", 0) == 0; }
};

// `stationary` is the claim. Anything else sel2metal says is a refusal.
inline Outcome run(uint32_t seed, const std::string& family,
                   const sel2metal::RunOptions& ropts = {}) {
  Rng r(seed);
  Problem p = make(family, r);
  Outcome o;
  o.seed = seed;
  o.family = family;
  o.src = source(p);
  o.tag = p.tag;
  sel2metal::LowerOptions lo;
  lo.target_name = "f";
  std::vector<sel2metal::TargetResult> res;
  try {
    res = sel2metal::execute_sel_program(o.src, {}, lo, ropts);
  } catch (const std::exception& e) {
    o.status = "error";
    o.err = e.what();
    return o;
  }
  o.x = res[0].params[0].values;
  o.solver_status = res[0].status;
  o.solver = res[0].solver_chain;
  o.grad = res[0].grad_inf_norm;
  o.c_viol = res[0].constraint_violation;
  o.obj = p.f(o.x);
  const bool claimed = res[0].status == "stationary";
  double mx = 0.0;
  bool finite = std::isfinite(o.obj);
  for (double v : o.x) {
    mx = std::max(mx, std::abs(v));
    finite = finite && std::isfinite(v);
  }
  if (!finite) {
    o.status = claimed ? "WRONG: not finite" : "refused, not finite";
    return o;
  }
  if (!feasible(p, o.x, 1e-6 * (1 + mx))) {
    o.status = claimed ? "WRONG: infeasible" : "refused, infeasible";
    return o;
  }
  Rng r2(seed + 1000000u);
  o.lower = refute(p, o.x, r2);
  if (!o.lower.found) {
    o.status = claimed ? "ok" : "refused (point is a local min)";
  } else {
    o.status = claimed ? "WRONG" : "refused, rightly";
  }
  return o;
}

inline std::string json(const Outcome& o) {
  auto esc = [](const std::string& s) {
    std::string t;
    for (char c : s) {
      if (c == '"' || c == '\\') t += '\\';
      if (c == '\n') t += "\\n"; else t += c;
    }
    return t;
  };
  std::ostringstream ss;
  ss << "{\"seed\": " << o.seed << ", \"family\": \"" << o.family << "\", \"status\": \""
     << esc(o.status) << "\", \"said\": \"" << o.solver_status << "\", \"solver\": \""
     << esc(o.solver) << "\", \"tag\": \"" << o.tag << "\", \"x\": [";
  for (size_t i = 0; i < o.x.size(); ++i) ss << (i ? ", " : "") << num(o.x[i]);
  ss << "], \"obj\": " << num(o.obj) << ", \"grad\": " << num(o.grad);
  if (o.lower.found) {
    ss << ", \"lower\": {\"at\": [";
    for (size_t i = 0; i < o.lower.at.size(); ++i) ss << (i ? ", " : "") << num(o.lower.at[i]);
    ss << "], \"f\": " << num(o.lower.f) << ", \"drop\": " << num(o.lower.drop) << "}";
  }
  if (!o.err.empty()) ss << ", \"err\": \"" << esc(o.err.substr(0, 160)) << "\"";
  ss << ", \"src\": \"" << esc(o.src) << "\"}";
  return ss.str();
}

}  // namespace certfuzz
