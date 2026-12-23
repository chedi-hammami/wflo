// paper_benchmark.hpp -- the pairwise power model behind the published numbers of
//   J. Hancock, M. Craven, C. McNeile, arXiv:2512.17582 (Windfarm A / B, North Sea regime).
//
// IMPORTANT: this is the model implemented in the authors' public code
// (github.com/jamesshancock/WindfarmLayoutOptimization_2, windfarmQUBO.py), which differs from the
// paper's printed formulas.  Verified against the published optima (bench/paper_model.py):
//   * grid pitch      = side / L                       (paper text: floor(side/res)+1, i.e. side/(L-1))
//   * wake membership = fixed +-15 deg cone, downstream  (paper text: r_t + a*s cone); `a` only enters the deficit
//   * deficit         = u = v (1 - sqrt(1-Ct) (r_t/r_w)^2), r_w = r_t + a*dist
//                                                       (standard Jensen: v (1 - (1 - sqrt(1-Ct)) (r_t/r_w)^2))
//   * Ct              = linear interpolation of the published Ct(v) table at the free speed v_d
//   * wind angle      = flow direction, counter-clockwise from +x (column), +y = increasing row index
// Choosing the text's formulas instead changes the full-grid power by 11-48 % and does NOT reproduce
// the published 4100 / 10250.  Power = M * sum_d p_d v_d^3/3 - F(x), F = sum_{i<j} w_ij x_i x_j.
#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "wake_graph.hpp"

namespace wflo {

struct PaperKernel {
  double r_t = 82.0, a = 0.094;
  double cone_half_deg = 15.0;
  bool code_deficit = true;  // false -> standard Jensen deficit (for the sensitivity table)
};

struct PaperInstance {
  std::string name;
  int L = 0, M = 0;
  double side = 0;
  PaperKernel kernel;
  std::vector<WindDir> rose;  // angle_deg = flow direction (math convention)
  double published = std::numeric_limits<double>::quiet_NaN();  // Gurobi value reported in the paper
};

inline std::vector<WindDir> north_sea_rose() {
  return {{0, 9.77, .063},   {30, 8.34, .059},  {60, 7.93, .055},   {90, 10.18, .078},  {120, 8.14, .083},  {150, 8.24, .065},
          {180, 9.05, .114}, {210, 11.59, .146}, {240, 12.11, .121}, {270, 11.90, .085}, {300, 10.38, .064}, {330, 8.14, .067}};
}

inline double paper_ct(double v) {  // np.interp on the published NorthSea table (clamped)
  static const double V[] = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
  static const double C[] = {0.7, 0.722386304, 0.773588333, 0.773285946, 0.767899317, 0.732727569, 0.688896343, 0.623028669,
                             0.500046699, 0.373661747, 0.293230676, 0.238407400, 0.196441644, 0.163774674, 0.137967245,
                             0.117309371, 0.100578122, 0.086883163, 0.075565832, 0.066131748, 0.058204932, 0.051495998};
  constexpr int n = 22;
  if (v <= V[0]) return C[0];
  if (v >= V[n - 1]) return C[n - 1];
  for (int i = 1; i < n; ++i)
    if (v <= V[i]) return C[i - 1] + (C[i] - C[i - 1]) * (v - V[i - 1]) / (V[i] - V[i - 1]);
  return C[n - 1];
}

// The five published instances (Table 5 of the paper; Gurobi values).
inline PaperInstance paper_instance(char farm, int L) {
  PaperInstance I;
  I.rose = north_sea_rose();
  I.L = L;
  if (farm == 'A') { I.side = 3940.0; I.M = 16; }
  else if (farm == 'B') { I.side = 7872.0; I.M = 49; }
  else throw std::invalid_argument("--farm must be A or B");
  if (L < 2 || L > 400) throw std::invalid_argument("--L must be in [2, 400]");
  I.name = std::string("paper") + farm + "_" + std::to_string(L) + "x" + std::to_string(L);
  struct P { char f; int l; double v; };
  for (const P& p : {P{'A', 4, 4100}, P{'A', 7, 4662}, P{'A', 9, 4745}, P{'B', 7, 10250}, P{'B', 9, 11423}})
    if (p.f == farm && p.l == L) I.published = p.v;
  return I;
}

// Builds the symmetric pair graph w_ij = sum over BOTH directed wakes (i->j and j->i), all directions.
inline WakeGraph build_paper_graph(const PaperInstance& I, double* diag_out = nullptr) {
  const double t0 = now_sec();
  const int L = I.L, n = L * L;
  const double bw = I.side / L;
  const PaperKernel& K = I.kernel;
  WakeGraph G;
  G.cfg.n_side = L;
  G.cfg.rotor_d = 2.0 * K.r_t;
  G.cfg.spacing_m = bw;
  G.cfg.k = K.a;
  G.cfg.ct = 0.0;
  G.cfg.eps = 0.0;
  G.cfg.tail_frac = 0.0;
  G.cfg.rose = I.rose;
  G.cfg.objective = Objective::CubicPowerLoss;
  G.xs.resize(n);
  G.ys.resize(n);
  for (int i = 0; i < n; ++i) { G.xs[i] = (i % L) * bw; G.ys[i] = (i / L) * bw; }
  std::vector<double> W(static_cast<size_t>(n) * n, 0.0);  // directed: W[i*n+j] = loss of turbine at j caused by i
  double diag = 0.0;
  const double half = K.cone_half_deg * std::numbers::pi / 180.0;
  for (const auto& d : I.rose) {
    const double v = d.speed, p = d.prob, ct = paper_ct(v), alpha = d.angle_deg * std::numbers::pi / 180.0;
    diag += p * v * v * v / 3.0;
    const double ca = std::cos(alpha), sa = std::sin(alpha);
    for (int i = 0; i < n; ++i) {
      const int i0 = i / L, j0 = i % L;
      for (int j = 0; j < n; ++j) {
        if (i == j) continue;
        const double dx = ((j % L) - j0) * bw, dy = ((j / L) - i0) * bw;
        const double theta = std::atan2(dy, dx);
        const double dth = std::atan2(std::sin(theta - alpha), std::cos(theta - alpha));
        if (!(std::fabs(dth) < half && (dx * ca + dy * sa) > 0)) continue;
        const double dist = std::sqrt(dx * dx + dy * dy);
        const double rw = K.r_t + K.a * dist;
        const double q = (K.r_t / rw) * (K.r_t / rw);
        const double u = K.code_deficit ? v * (1.0 - std::sqrt(1.0 - ct) * q) : v * (1.0 - (1.0 - std::sqrt(1.0 - ct)) * q);
        W[static_cast<size_t>(i) * n + j] += p * (v * v * v - u * u * u) / 3.0;
      }
    }
  }
  if (diag_out) *diag_out = diag;
  CsrGraph& g = G.g;
  g.n = n;
  g.head.assign(n + 1, 0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (i != j && (W[static_cast<size_t>(i) * n + j] + W[static_cast<size_t>(j) * n + i]) > 0) ++g.head[i + 1];
  for (int i = 0; i < n; ++i) g.head[i + 1] += g.head[i];
  g.to.resize(g.head[n]);
  g.w.resize(g.head[n]);
  for (int i = 0; i < n; ++i) {
    int64_t c = g.head[i];
    for (int j = 0; j < n; ++j) {
      const double w = i == j ? 0.0 : W[static_cast<size_t>(i) * n + j] + W[static_cast<size_t>(j) * n + i];
      if (w > 0) { g.to[c] = j; g.w[c++] = w; }
    }
  }
  G.pairs_total = static_cast<uint64_t>(n) * (n - 1) / 2;
  G.kept_undirected = static_cast<uint64_t>(g.nnz()) / 2;
  G.edge_density = G.pairs_total ? static_cast<double>(G.kept_undirected) / static_cast<double>(G.pairs_total) : 0.0;
  G.pair_evals = static_cast<uint64_t>(n) * n * I.rose.size();
  G.build_seconds = now_sec() - t0;
  return G;
}

}  // namespace wflo
