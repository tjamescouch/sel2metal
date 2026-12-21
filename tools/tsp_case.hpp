// The travelling-salesman benchmark case, in one place: sel's instance, the
// annealed elastic net, the tour read off the ring, and the references the
// tour is held against. tools/make_gallery.mm runs it as the `tsp` benchmark
// case and tests/test_main.cpp holds it to sel's published tour.
//
// What is compared with what:
//   - the benchmark's agreement column compares the LENGTH OF THE DECODED
//     TOUR with the length sel publishes for the same 40 cities
//     ($SEL_REPO/examples/files/benchmark/results.json). Same instance, same
//     method, same quantity.
//   - 2-opt and brute force are a different question (how good is the
//     relaxation), answered beside it and never called an optimum.
#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "lower.hpp"
#include "npz.hpp"
#include "numpy_pcg64.hpp"
#include "solvers.hpp"

namespace tsp_case {

// sel's schedule: examples/files/tsp/run.py (K0, RATIO, STAGES)
inline constexpr double kK0 = 0.2, kRatio = 0.85;
inline constexpr int kStages = 25;

// reference.make_cities(n, seed): np.random.default_rng(seed).random((n, 2))
inline std::vector<double> make_cities(int n, uint32_t seed) {
  numpy_rng::Pcg64 g(seed);
  std::vector<double> C(static_cast<size_t>(2 * n));
  for (auto& v : C) v = g.random();
  return C;
}

// The lines of tsp.sel that say what is minimized. The program below restates
// them with the temperature, the cities and the start as inputs; a test holds
// these lines to the live file so the restatement cannot drift.
inline std::string objective_lines() {
  return "net = @[y: [M, 2]] b * mean(seg) - a * mean(att)\n"
         "  where D[i: 0..n-1, j: 0..M-1] = (C[i, 0] - y[j, 0])^2 + (C[i, 1] - y[j, 1])^2\n"
         "        att[i: 0..n-1] = logsumexp(-D[i, :] / (2 k^2))\n"
         "        seg[j: 0..M-1] = (y[mod(j + 1, M), 0] - y[j, 0])^2 + (y[mod(j + 1, M), 1] - y[j, 1])^2\n"
         "net via lbfgs start y: y0\n";
}

// run.py's anneal: a ring of M points around the centroid, then kStages
// solves at shrinking temperature, each warm-started from the last ring.
inline std::vector<double> anneal(const std::vector<double>& C, int n, int M,
                                  const sel2metal::RunOptions& ropts,
                                  std::string* backend = nullptr) {
  const double pi = 3.14159265358979323846;
  double cx = 0.0, cy = 0.0;
  for (int i = 0; i < n; ++i) {
    cx += C[static_cast<size_t>(2 * i)] / n;
    cy += C[static_cast<size_t>(2 * i + 1)] / n;
  }
  std::vector<double> y(static_cast<size_t>(2 * M));
  for (int j = 0; j < M; ++j) {
    y[static_cast<size_t>(2 * j)] = cx + 0.1 * std::cos(2.0 * pi * j / M);
    y[static_cast<size_t>(2 * j + 1)] = cy + 0.1 * std::sin(2.0 * pi * j / M);
  }
  const std::string src = "n = " + std::to_string(n) + "\nM = " + std::to_string(M) +
                          "\na = 1.0\nb = 2.0\nk : R\nC : [" + std::to_string(n) +
                          ", 2]\ny0 : [" + std::to_string(M) + ", 2]\n" + objective_lines();
  sel2metal::LowerOptions lo;
  lo.target_name = "net";
  for (int s = 0; s < kStages; ++s) {
    sel2metal::DataMap dm;
    dm["k"] = sel2metal::TensorData{{}, {kK0 * std::pow(kRatio, static_cast<double>(s))}};
    dm["C"] = sel2metal::TensorData{{n, 2}, C};
    dm["y0"] = sel2metal::TensorData{{M, 2}, y};
    // only the last stage is an answer: the others are starts for the next
    // one, and are not checked for a lower point nearby
    sel2metal::RunOptions stage = ropts;
    stage.probe_lower_point = (s == kStages - 1);
    auto res = sel2metal::execute_sel_program(src, dm, lo, stage);
    if (backend) *backend = res[0].active_backend;
    y = res[0].params[0].values;
  }
  return y;
}

// reference.read_tour: each city claims its nearest ring point and the
// ring's order is the tour. Returns the order and how many distinct ring
// points were claimed; it is a tour only when that is every city.
inline std::pair<std::vector<int>, int> read_tour(const std::vector<double>& C,
                                                  const std::vector<double>& y) {
  const int n = static_cast<int>(C.size() / 2), M = static_cast<int>(y.size() / 2);
  std::vector<std::pair<int, int>> claims(static_cast<size_t>(n));
  std::set<int> distinct;
  for (int i = 0; i < n; ++i) {
    int best = 0;
    double bd = 1e300;
    for (int j = 0; j < M; ++j) {
      const double dx = C[static_cast<size_t>(2 * i)] - y[static_cast<size_t>(2 * j)];
      const double dy = C[static_cast<size_t>(2 * i + 1)] - y[static_cast<size_t>(2 * j + 1)];
      if (dx * dx + dy * dy < bd) {
        bd = dx * dx + dy * dy;
        best = j;
      }
    }
    claims[static_cast<size_t>(i)] = {best, i};
    distinct.insert(best);
  }
  std::stable_sort(claims.begin(), claims.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  std::vector<int> order;
  for (const auto& c : claims) order.push_back(c.second);
  return {order, static_cast<int>(distinct.size())};
}

inline double tour_length(const std::vector<double>& C, const std::vector<int>& order) {
  const size_t n = order.size();
  double L = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const size_t a = static_cast<size_t>(order[i]), b = static_cast<size_t>(order[(i + 1) % n]);
    L += std::hypot(C[2 * a] - C[2 * b], C[2 * a + 1] - C[2 * b + 1]);
  }
  return L;
}

// Independent of read_tour: every city once, nothing else.
inline void require_tour(const std::vector<int>& order, int n, int distinct) {
  std::vector<int> sorted = order;
  std::sort(sorted.begin(), sorted.end());
  std::vector<int> all(static_cast<size_t>(n));
  std::iota(all.begin(), all.end(), 0);
  if (sorted != all) throw std::runtime_error("tsp: the decoded route is not a permutation of the cities");
  if (distinct != n) {
    throw std::runtime_error("tsp: only " + std::to_string(distinct) + " of " +
                             std::to_string(n) + " cities got a ring point of their own");
  }
}

// Nearest-neighbour starts polished by 2-opt, the best of `starts`. A
// heuristic: an upper bound on the optimum, not the optimum. sel's 2-opt
// draws its start cities at random; this one starts from cities 0, 1, ...,
// so on the same instance the two can differ.
inline double two_opt(const std::vector<double>& C, int starts = 20) {
  const int n = static_cast<int>(C.size() / 2);
  auto dist = [&](int a, int b) {
    return std::hypot(C[static_cast<size_t>(2 * a)] - C[static_cast<size_t>(2 * b)],
                      C[static_cast<size_t>(2 * a + 1)] - C[static_cast<size_t>(2 * b + 1)]);
  };
  double best = 1e300;
  for (int start = 0; start < std::min(n, starts); ++start) {
    std::vector<int> o = {start};
    std::vector<bool> used(static_cast<size_t>(n), false);
    used[static_cast<size_t>(start)] = true;
    while (static_cast<int>(o.size()) < n) {
      int pick = -1;
      double bd = 1e300;
      for (int j = 0; j < n; ++j) {
        if (!used[static_cast<size_t>(j)] && dist(o.back(), j) < bd) {
          bd = dist(o.back(), j);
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
          const int a = o[static_cast<size_t>(i)], b = o[static_cast<size_t>(i + 1)];
          const int c = o[static_cast<size_t>(j)], d = o[static_cast<size_t>((j + 1) % n)];
          if (dist(a, c) + dist(b, d) < dist(a, b) + dist(c, d) - 1e-12) {
            std::reverse(o.begin() + i + 1, o.begin() + j + 1);
            improved = true;
          }
        }
      }
    }
    best = std::min(best, tour_length(C, o));
  }
  return best;
}

// The optimal tour by enumeration, city 0 fixed. For n of 10 or so.
inline double exact(const std::vector<double>& C) {
  const int n = static_cast<int>(C.size() / 2);
  std::vector<int> o(static_cast<size_t>(n));
  std::iota(o.begin(), o.end(), 0);
  double best = 1e300;
  do {
    best = std::min(best, tour_length(C, o));
  } while (std::next_permutation(o.begin() + 1, o.end()));
  return best;
}

}  // namespace tsp_case
