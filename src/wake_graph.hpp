// wake_graph.hpp -- sparse wake-interaction graph for discrete WFLO.
//
// Model (see README.md for the full derivation and simplifications):
//   * N = n_side^2 candidate cells on a square grid, pitch `spacing_m`.
//   * Wind rose {(alpha_d, v_d, p_d)}: angle (deg, direction the wind comes FROM),
//     free-stream speed, probability.
//   * Katic-Jensen wake: a turbine at downstream distance s and crosswind offset c
//     from an upstream turbine sees the fractional speed deficit
//         delta(s, c) = (1 - sqrt(1 - Ct)) * (D / (D + 2 k s))^2 * A_overlap / A_rotor,
//     where A_overlap is the exact circle-circle intersection of the rotor disc
//     (radius D/2) with the wake disc (radius D/2 + k s).
//   * Linear superposition of speed deficits => the expected speed loss is a quadratic
//     form in x. The symmetric pair weight is
//         w_ij = sum_d p_d * v_d * delta(|s_d|, |c_d|)        (only one of i,j is
//         downstream of the other in a given direction, and delta depends only on
//         |s|, |c|, so the weight is symmetric by construction).
//   * Objective (minimised):  F(x) = sum_{i<j} w_ij x_i x_j,  subject to sum x = M.
//
// Complexity: neighbours are enumerated by walking, for every node, grid rows and
// solving four linear inequalities per row that describe the (hourglass-shaped) wake
// double cone |c| < D + k|s|, |s| <= s_max.  This is the "bounding box" test: cells
// outside the cone are never touched, so the build is O(N * |D| * (rows + cone cells))
// instead of O(N^2 |D|).

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <functional>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace wflo {

inline double now_sec() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

struct WindDir {
  double angle_deg;  // direction the wind blows FROM (0 = from north, 90 = from east)
  double speed;      // free-stream speed v_d [m/s]
  double prob;       // probability p_d
};

// A smooth, deterministic default rose with a prevailing south-westerly wind.
inline std::vector<WindDir> default_wind_rose(int n_dir = 8) {
  std::vector<WindDir> rose;
  double total = 0.0;
  for (int d = 0; d < n_dir; ++d) {
    const double th = 360.0 * d / n_dir;
    const double phi = (th - 225.0) * std::numbers::pi / 180.0;
    const double p = 1.0 + 0.8 * std::cos(phi) + 0.3 * std::cos(2.0 * phi);
    rose.push_back({th, 8.0 + 1.5 * std::cos(phi), p});
    total += p;
  }
  for (auto& r : rose) r.prob /= total;
  return rose;
}

// Which pairwise coefficient the graph stores.
//   SpeedLoss      w_ij = sum_d p_d v_d delta_ij,d                       (expected speed-deficit proxy)
//   CubicPowerLoss w_ij = sum_d (p_d/3) (v_d^3 - u_ij,d^3),  u = v(1-delta)   (pairwise cubic power loss)
// Both are exact for a single wake pair; neither is the full multi-wake power (see power_model.hpp).
enum class Objective { SpeedLoss, CubicPowerLoss };
inline const char* objective_name(Objective o) { return o == Objective::SpeedLoss ? "speed" : "power"; }

struct WakeConfig {
  int n_side = 9;
  double spacing_m = 630.0;  // cell pitch (5 D for D = 126 m)
  double rotor_d = 126.0;    // rotor diameter D
  double ct = 0.8;           // thrust coefficient
  double k = 0.05;           // wake decay constant (offshore ~0.04-0.05, onshore ~0.075)
  std::vector<WindDir> rose = default_wind_rose(8);
  double eps = 1e-3;         // prune undirected pairs with w_ij < eps  (eps <= 0 keeps all)
  // Spatial cutoff: per-direction contributions from downstream distance s > s_max are
  // not enumerated, where s_max is chosen so that their total per-pair mass is at most
  //   tau = tail_frac * eps.   tail_frac <= 0 (or eps <= 0) disables the cutoff.
  double tail_frac = 1e-3;
  Objective objective = Objective::SpeedLoss;
  int build_threads = 0;     // 0 = hardware_concurrency
  // Memory control for the truncation certificate.  The top-K bound for a layout of M
  // turbines needs only the K = M(M-1)/2 LARGEST dropped weights.  If max_turbines > 0 the
  // builder keeps only the K_max = max_turbines(max_turbines-1)/2 largest (bounded min-heap),
  // so the bound is EXACT for every M <= max_turbines at O(K_max) memory instead of
  // O(#dropped).  0 = keep every dropped weight (any M allowed).
  int max_turbines = 0;
};

// ---------------------------------------------------------------------------------
// Exact Katic-Jensen deficit with partial rotor/wake overlap.
// s = downstream distance (> 0), cross = crosswind offset of the rotor centre.
// ---------------------------------------------------------------------------------
inline double jensen_deficit(double s, double cross, double rotor_d, double ct, double k) {
  const double R = 0.5 * rotor_d;
  const double Rw = R + k * s;
  const double d = std::fabs(cross);
  if (d >= R + Rw) return 0.0;
  double frac;
  if (d <= Rw - R) {
    frac = 1.0;  // rotor fully inside the wake cone
  } else {
    auto clamp1 = [](double v) { return std::max(-1.0, std::min(1.0, v)); };
    const double a1 = std::acos(clamp1((d * d + R * R - Rw * Rw) / (2.0 * d * R)));
    const double a2 = std::acos(clamp1((d * d + Rw * Rw - R * R) / (2.0 * d * Rw)));
    const double rad = (-d + R + Rw) * (d + R - Rw) * (d - R + Rw) * (d + R + Rw);
    const double area = R * R * a1 + Rw * Rw * a2 - 0.5 * std::sqrt(std::max(0.0, rad));
    frac = area / (std::numbers::pi * R * R);
  }
  const double c0 = 1.0 - std::sqrt(1.0 - ct);
  const double rr = R / Rw;  // = D / (D + 2 k s)
  return c0 * rr * rr * frac;
}

// ---------------------------------------------------------------------------------
// Configuration validation.  Rejects NaN/Inf (every comparison below is written so that
// NaN FAILS the check) and sizes whose int arithmetic would overflow.
// ---------------------------------------------------------------------------------
inline constexpr int kMaxSide = 46340;  // floor(sqrt(2^31-1)): n_side^2 fits in int32

inline void validate_wake_config(const WakeConfig& c) {
  auto bad = [](const char* m) { throw std::invalid_argument(std::string("invalid wake configuration: ") + m); };
  if (!(c.n_side >= 1 && c.n_side <= kMaxSide)) bad("n_side must be in [1, 46340]");
  if (!(std::isfinite(c.rotor_d) && c.rotor_d > 0)) bad("rotor_d must be finite and > 0");
  if (!(std::isfinite(c.spacing_m) && c.spacing_m >= c.rotor_d)) bad("spacing_m must be finite and >= rotor_d");
  if (!(std::isfinite(c.k) && c.k > 0)) bad("k must be finite and > 0");
  if (!(std::isfinite(c.ct) && c.ct > 0 && c.ct < 1)) bad("ct must be in (0, 1)");
  if (!std::isfinite(c.eps)) bad("eps must be finite");
  if (!std::isfinite(c.tail_frac)) bad("tail_frac must be finite");
  if (c.build_threads < 0) bad("build_threads must be >= 0");
  if (c.max_turbines < 0) bad("max_turbines must be >= 0");
  if (c.rose.empty()) bad("empty wind rose");
  double psum = 0.0;
  for (const auto& d : c.rose) {
    if (!(std::isfinite(d.angle_deg) && std::isfinite(d.speed) && std::isfinite(d.prob))) bad("non-finite wind-rose entry");
    if (!(d.speed > 0 && d.prob >= 0)) bad("wind-rose entries need speed > 0 and prob >= 0");
    psum += d.prob;
  }
  if (!(std::isfinite(psum) && psum > 0)) bad("wind probabilities must sum to a positive finite value");
}

// Layout validity: 0 < M < N.
inline void validate_turbine_count(int64_t N, int64_t M) {
  if (!(M > 0 && M < N))
    throw std::invalid_argument("need 0 < turbines M < candidate cells N (got M=" + std::to_string(M) +
                                ", N=" + std::to_string(N) + ")");
}

struct TruncationReport {
  int M = 0;
  uint64_t K = 0;               // M(M-1)/2 undirected pairs inside any feasible layout
  double eps = 0.0;
  uint64_t num_dropped = 0;     // evaluated undirected pairs with 0 < w < eps
  uint64_t topk_terms = 0;      // min(num_dropped, K)
  double uniform_bound = 0.0;   // K * eps
  double topk_bound = 0.0;      // sum of the top `topk_terms` dropped weights
  double tail_per_pair = 0.0;   // tau (0 if the spatial cutoff is inactive)
  double tail_term = 0.0;       // K * tau
};

struct CsrGraph {
  int n = 0;
  std::vector<int64_t> head;  // size n+1
  std::vector<int32_t> to;    // size nnz (each undirected edge stored twice)
  std::vector<double> w;      // size nnz
  int64_t nnz() const { return static_cast<int64_t>(to.size()); }
  int degree(int i) const { return static_cast<int>(head[i + 1] - head[i]); }
  size_t bytes() const {
    return head.size() * sizeof(int64_t) + to.size() * sizeof(int32_t) + w.size() * sizeof(double);
  }
};

struct WakeGraph {
  WakeConfig cfg;
  std::vector<double> xs, ys;  // cell coordinates [m]
  CsrGraph g;

  uint64_t pairs_total = 0;     // N(N-1)/2
  uint64_t kept_undirected = 0;
  uint64_t dropped_count = 0;   // evaluated pairs with 0 < w < eps
  std::vector<double> dropped;  // their weights (exact, for the top-K bound)
  double edge_density = 0.0;    // kept_undirected / pairs_total
  double w_sum_pv = 0.0;        // sum_d of the direction scale (p_d v_d, or p_d v_d^3 for the cubic objective); tail bound uses coef <= scale*delta
  double c0 = 0.0;              // 1 - sqrt(1 - Ct)
  double tau = 0.0;             // per-pair mass of the omitted tail (0 if cutoff inactive)
  double s_max = std::numeric_limits<double>::infinity();
  bool cutoff_active = false;
  uint64_t pair_evals = 0;      // number of (pair, direction) deficit evaluations performed
  double build_seconds = 0.0;

  // Top-K truncation report.  Works IN PLACE on `dropped` (no 8*|dropped|-byte copy):
  // nth_element only permutes the vector, and the sum of the K largest entries does not
  // depend on the permutation, so the method can be called repeatedly (different M).
  // Call release_dropped() once all reports are computed to free the storage.
  TruncationReport truncation(int M) {
    if (M < 0) throw std::invalid_argument("truncation(): M must be >= 0");
    TruncationReport r;
    r.M = M;
    r.K = static_cast<uint64_t>(M) * static_cast<uint64_t>(std::max(0, M - 1)) / 2;
    r.eps = cfg.eps;
    r.num_dropped = dropped_count;
    if (dropped_released)
      throw std::logic_error("truncation(): dropped weights were released; compute reports first");
    if (cfg.max_turbines > 0 && M > cfg.max_turbines)
      throw std::invalid_argument("truncation(): M exceeds the max_turbines the graph was built for");
    r.topk_terms = std::min<uint64_t>(dropped_count, r.K);
    r.uniform_bound = static_cast<double>(r.K) * std::max(0.0, cfg.eps);
    if (r.topk_terms > 0 && r.topk_terms < dropped.size()) {
      std::nth_element(dropped.begin(), dropped.begin() + static_cast<std::ptrdiff_t>(r.topk_terms) - 1,
                       dropped.end(), std::greater<double>());
    }
    long double s = 0.0L;
    for (uint64_t i = 0; i < r.topk_terms; ++i) s += dropped[i];
    r.topk_bound = static_cast<double>(s);
    r.tail_per_pair = tau;
    r.tail_term = static_cast<double>(r.K) * tau;
    return r;
  }
  void release_dropped() {
    std::vector<double>().swap(dropped);
    dropped_released = true;
  }
  bool dropped_released = false;
};

namespace detail {

struct Dir {
  double fx, fy;  // unit flow vector (direction the wind blows TO)
  double pv;      // coefficient scale: p_d*v_d (speed loss) or p_d*v_d^3 (cubic power loss)
  bool cubic;
};
// pair coefficient of one wake with velocity deficit `delta`:
//   speed: pv*delta;   cubic: pv*(1-(1-delta)^3)/3 = pv*delta*(1 - delta + delta^2/3)   (<= pv*delta)
inline double coef(const Dir& d, double delta) {
  return d.cubic ? d.pv * delta * (1.0 - delta + delta * delta / 3.0) : d.pv * delta;
}

inline std::vector<Dir> make_dirs(const WakeConfig& cfg) {
  std::vector<Dir> out;
  for (const auto& r : cfg.rose) {
    const double th = r.angle_deg * std::numbers::pi / 180.0;
    double fx = -std::sin(th), fy = -std::cos(th);  // wind FROM th blows toward th+180
    if (std::fabs(fx) < 1e-12) fx = 0.0;
    if (std::fabs(fy) < 1e-12) fy = 0.0;
    const bool cubic = cfg.objective == Objective::CubicPowerLoss;
    out.push_back({fx, fy, cubic ? r.prob * r.speed * r.speed * r.speed : r.prob * r.speed, cubic});
  }
  return out;
}

// Solve alpha*dc <= beta, intersecting into [lo, hi].  Returns false if infeasible.
inline bool clip(double alpha, double beta, double scale, double& lo, double& hi) {
  if (std::fabs(alpha) < 1e-12 * scale) return beta >= -1e-9 * scale;
  const double b = beta / alpha;
  if (alpha > 0) hi = std::min(hi, b); else lo = std::max(lo, b);
  return lo <= hi + 1e-6;
}

// Real interval of column offsets dc (for row offset dr) such that the cell is in the
// downstream half-wake of the flow vector (gx, gy): s >= tol, s <= s_max, |c| <= D + k s.
inline bool half_interval(double a, double D, double k, double s_max, double tol, double gx,
                          double gy, int dr, double& lo, double& hi) {
  lo = -std::numeric_limits<double>::infinity();
  hi = std::numeric_limits<double>::infinity();
  const double r = a * dr;
  if (!clip(-a * gx, -tol + r * gy, a, lo, hi)) return false;               // s >= tol
  if (!clip(a * gx, s_max - r * gy, a, lo, hi)) return false;               // s <= s_max
  if (!clip(a * (gy - k * gx), D + r * gx + k * r * gy, a, lo, hi)) return false;   // c - k s <= D
  if (!clip(-a * (gy + k * gx), D - r * gx + k * r * gy, a, lo, hi)) return false;  // -c - k s <= D
  return true;
}

struct Pair {
  int32_t u, v;
  double w;
};

struct ThreadOut {
  std::vector<Pair> kept;
  std::vector<double> dropped;  // all dropped weights, or (cap > 0) the cap largest as a min-heap
  uint64_t dropped_n = 0;       // total number of dropped pairs seen
  uint64_t evals = 0;
  void add_dropped(double w, uint64_t cap) {
    ++dropped_n;
    if (cap == 0) { dropped.push_back(w); return; }
    if (dropped.size() < cap) {
      dropped.push_back(w);
      if (dropped.size() == cap) std::make_heap(dropped.begin(), dropped.end(), std::greater<double>());
    } else if (w > dropped.front()) {
      std::pop_heap(dropped.begin(), dropped.end(), std::greater<double>());
      dropped.back() = w;
      std::push_heap(dropped.begin(), dropped.end(), std::greater<double>());
    }
  }
};

template <class F>
inline void parallel_for(int count, int threads, F&& body) {
  threads = std::max(1, std::min(threads, count));
  std::atomic<int> next{0};
  auto worker = [&](int tid) {
    for (;;) {
      const int i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= count) break;
      body(i, tid);
    }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; ++t) pool.emplace_back(worker, t);
  worker(0);
  for (auto& t : pool) t.join();
}

}  // namespace detail

// Reference (O(D) per pair, no cutoff) weight.  The wind directions are precomputed ONCE.
// NB: this shares jensen_deficit() with the builder, so it validates enumeration/cutoff
// logic, not the kernel physics; the kernel is checked against an independent numerical
// quadrature in tests/ (see tests/reference_jensen.csv).
class ExactEvaluator {
 public:
  explicit ExactEvaluator(const WakeConfig& cfg_in) : cfg_(cfg_in) {
    double psum = 0.0;
    for (const auto& r : cfg_.rose) psum += r.prob;
    for (auto& r : cfg_.rose) r.prob /= psum;  // same normalisation as the builder
    dirs_ = detail::make_dirs(cfg_);
  }
  double pair_weight(double dx, double dy) const {
    const double tol = 1e-6 * cfg_.rotor_d;
    double w = 0.0;
    for (const auto& d : dirs_) {
      const double s = std::fabs(dx * d.fx + dy * d.fy);
      const double c = dx * d.fy - dy * d.fx;
      if (s < tol) continue;
      w += detail::coef(d, jensen_deficit(s, c, cfg_.rotor_d, cfg_.ct, cfg_.k));
    }
    return w;
  }
  double pair_weight(const std::vector<double>& xs, const std::vector<double>& ys, int i, int j) const {
    return pair_weight(xs[j] - xs[i], ys[j] - ys[i]);
  }
  double layout_objective(const std::vector<double>& xs, const std::vector<double>& ys,
                          const std::vector<int>& act) const {
    long double s = 0.0L;
    for (size_t a = 0; a < act.size(); ++a)
      for (size_t b = a + 1; b < act.size(); ++b) s += pair_weight(xs, ys, act[a], act[b]);
    return static_cast<double>(s);
  }

 private:
  WakeConfig cfg_;
  std::vector<detail::Dir> dirs_;
};

inline double exact_pair_weight(const WakeConfig& cfg, const std::vector<double>& xs,
                                const std::vector<double>& ys, int i, int j) {
  return ExactEvaluator(cfg).pair_weight(xs, ys, i, j);
}

inline WakeGraph build_wake_graph(const WakeConfig& cfg_in) {
  const double t0 = now_sec();
  WakeGraph G;
  G.cfg = cfg_in;
  WakeConfig& cfg = G.cfg;
  validate_wake_config(cfg);
  double psum = 0.0;
  for (const auto& r : cfg.rose) psum += r.prob;
  for (auto& r : cfg.rose) r.prob /= psum;  // normalise

  const int ns = cfg.n_side;
  const int n = ns * ns;  // safe: validated n_side <= 46340
  const double a = cfg.spacing_m, D = cfg.rotor_d, k = cfg.k;
  G.xs.resize(n);
  G.ys.resize(n);
  for (int r = 0; r < ns; ++r)
    for (int c = 0; c < ns; ++c) {
      G.xs[r * ns + c] = c * a;
      G.ys[r * ns + c] = r * a;
    }
  G.pairs_total = static_cast<uint64_t>(n) * static_cast<uint64_t>(n - 1) / 2;

  const auto dirs = detail::make_dirs(cfg);
  G.w_sum_pv = 0.0;
  for (const auto& d : dirs) G.w_sum_pv += d.pv;
  G.c0 = 1.0 - std::sqrt(1.0 - cfg.ct);

  // Spatial cutoff.  Any (pair, direction) contribution at downstream distance s is at
  // most  pv_d * c0 * (D/(D+2ks))^2.  Summed over directions it is <= Wsum*c0*(...)^2.
  // Choose s_max so that this is <= tau := tail_frac * eps.
  const double s_diag = std::sqrt(2.0) * (ns - 1) * a;
  double s_max = std::numeric_limits<double>::infinity();
  double tau_target = (cfg.eps > 0 && cfg.tail_frac > 0) ? cfg.eps * cfg.tail_frac : 0.0;
  if (tau_target > 0) {
    if (G.w_sum_pv * G.c0 <= tau_target) s_max = 0.0;
    else s_max = D * (std::sqrt(G.w_sum_pv * G.c0 / tau_target) - 1.0) / (2.0 * k);
  }
  G.s_max = s_max;
  G.cutoff_active = s_max < s_diag;
  G.tau = G.cutoff_active ? tau_target : 0.0;
  const double s_max_eff = G.cutoff_active ? s_max : std::numeric_limits<double>::infinity();
  const double tol = 1e-6 * D;
  const double eps = cfg.eps;
  const uint64_t dropped_cap =
      cfg.max_turbines > 0 ? static_cast<uint64_t>(cfg.max_turbines) * static_cast<uint64_t>(cfg.max_turbines - 1) / 2 : 0;

  int threads = cfg.build_threads > 0 ? cfg.build_threads
                                      : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  std::vector<detail::ThreadOut> outs(threads);
  std::vector<std::vector<double>> acc(threads);
  std::vector<std::vector<int32_t>> touched(threads);
  for (int t = 0; t < threads; ++t) acc[t].assign(n, 0.0);

  // One work item = one grid row of "owner" nodes i; only partners j > i are enumerated.
  detail::parallel_for(ns, threads, [&](int row0, int tid) {
    auto& A = acc[tid];
    auto& T = touched[tid];
    auto& out = outs[tid];
    for (int c0i = 0; c0i < ns; ++c0i) {
      const int i = row0 * ns + c0i;
      T.clear();
      for (const auto& d : dirs) {
        for (int half = 1; half >= -1; half -= 2) {
          const double gx = half * d.fx, gy = half * d.fy;
          for (int dr = 0; row0 + dr < ns; ++dr) {
            double lo, hi;
            if (!detail::half_interval(a, D, k, s_max_eff, tol, gx, gy, dr, lo, hi)) continue;
            // clamp to the grid in floating point first (lo/hi may be +-inf)
            const double flo = std::max(lo - 1e-6, static_cast<double>(-c0i));
            const double fhi = std::min(hi + 1e-6, static_cast<double>(ns - 1 - c0i));
            if (flo > fhi) continue;
            int ilo = static_cast<int>(std::ceil(flo));
            int ihi = static_cast<int>(std::floor(fhi));
            if (dr == 0) ilo = std::max(ilo, 1);
            for (int dc = ilo; dc <= ihi; ++dc) {
              const double dx = dc * a, dy = dr * a;
              const double ss = dx * d.fx + dy * d.fy;
              if (half * ss < tol) continue;
              const double s = half * ss;
              const double cr = dx * d.fy - dy * d.fx;
              ++out.evals;
              const double val = detail::coef(d, jensen_deficit(s, cr, D, cfg.ct, k));
              if (val <= 0.0) continue;
              const int j = (row0 + dr) * ns + c0i + dc;
              if (A[j] == 0.0) T.push_back(j);
              A[j] += val;
            }
          }
        }
      }
      for (int32_t j : T) {
        const double w = A[j];
        A[j] = 0.0;
        if (eps <= 0.0 || w >= eps) out.kept.push_back({static_cast<int32_t>(i), j, w});
        else out.add_dropped(w, dropped_cap);
      }
    }
  });

  // Merge -> CSR (each undirected edge stored in both rows, rows sorted by column).
  uint64_t kept = 0;
  for (auto& o : outs) {
    kept += o.kept.size();
    G.dropped_count += o.dropped_n;
    G.pair_evals += o.evals;
  }
  {
    // Move the largest per-thread vector into G.dropped (no copy), append the others and
    // free each source immediately; with a cap, re-trim to the `cap` largest after each append.
    size_t big = 0;
    for (size_t t = 1; t < outs.size(); ++t) if (outs[t].dropped.size() > outs[big].dropped.size()) big = t;
    G.dropped = std::move(outs[big].dropped);
    auto trim = [&]() {
      if (dropped_cap > 0 && G.dropped.size() > dropped_cap) {
        std::nth_element(G.dropped.begin(), G.dropped.begin() + static_cast<std::ptrdiff_t>(dropped_cap) - 1, G.dropped.end(),
                         std::greater<double>());
        G.dropped.resize(dropped_cap);
      }
    };
    trim();
    for (size_t t = 0; t < outs.size(); ++t) {
      if (t == big) continue;
      G.dropped.insert(G.dropped.end(), outs[t].dropped.begin(), outs[t].dropped.end());
      std::vector<double>().swap(outs[t].dropped);
      trim();
    }
  }
  G.kept_undirected = kept;
  G.edge_density = G.pairs_total ? static_cast<double>(kept) / static_cast<double>(G.pairs_total) : 0.0;

  CsrGraph& g = G.g;
  g.n = n;
  g.head.assign(n + 1, 0);
  for (auto& o : outs)
    for (const auto& p : o.kept) {
      ++g.head[p.u + 1];
      ++g.head[p.v + 1];
    }
  for (int i = 0; i < n; ++i) g.head[i + 1] += g.head[i];
  g.to.resize(g.head[n]);
  g.w.resize(g.head[n]);
  {
    std::vector<int64_t> cur(g.head.begin(), g.head.end() - 1);
    for (auto& o : outs) {
      for (const auto& p : o.kept) {
        g.to[cur[p.u]] = p.v;
        g.w[cur[p.u]++] = p.w;
        g.to[cur[p.v]] = p.u;
        g.w[cur[p.v]++] = p.w;
      }
      std::vector<detail::Pair>().swap(o.kept);
    }
  }
  detail::parallel_for(n, threads, [&](int i, int) {
    const int64_t b = g.head[i], e = g.head[i + 1];
    const int64_t m = e - b;
    if (m < 2) return;
    std::vector<std::pair<int32_t, double>> tmp(static_cast<size_t>(m));
    for (int64_t q = 0; q < m; ++q) tmp[q] = {g.to[b + q], g.w[b + q]};
    std::sort(tmp.begin(), tmp.end());
    for (int64_t q = 0; q < m; ++q) {
      g.to[b + q] = tmp[q].first;
      g.w[b + q] = tmp[q].second;
    }
  });

  G.build_seconds = now_sec() - t0;
  return G;
}

}  // namespace wflo
