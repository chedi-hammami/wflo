// solvers.hpp -- three solvers for  min F(x) = sum_{i<j} w_ij x_i x_j  s.t. sum x = M.
//
//   1. solve_exact_bb      exact branch-and-bound (dense weights, small N)
//   2. solve_dense_sa      soft-penalty simulated annealing on the dense QUBO (N <= 256)
//      solve_sparse_sa     the SAME soft-penalty SA, but on the CSR graph (no dense matrix);
//                          bit-for-bit identical dynamics to solve_dense_sa (tested)
//   3. solve_pt_csr        multithreaded CSR 2-opt parallel tempering (hard cardinality)
//
// 2-opt move (u active -> inactive, v inactive -> active), with field[i] = sum_j w_ij x_j:
//     delta = field[v] - field[u] - w_uv                                  (O(1))
// The accepted-move update touches only the CSR rows of u and v:
//     for j in N(u): field[j] -= w_uj;   for j in N(v): field[j] += w_vj   (O(deg u + deg v))

#pragma once

#include <sys/resource.h>

#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "wake_graph.hpp"

namespace wflo {

#define WFLO_CHECK(cond, msg)                                                          \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "WFLO_CHECK failed: %s  [%s:%d] %s\n", #cond, __FILE__,     \
                   __LINE__, msg);                                                     \
      std::abort();                                                                    \
    }                                                                                  \
  } while (0)

inline double peak_rss_mb() {
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  return static_cast<double>(ru.ru_maxrss) / 1024.0;  // Linux: KiB -> MiB
}

// ------------------------------------------------------------------------- RNG
struct Rng {
  uint64_t s[4];
  explicit Rng(uint64_t seed = 1) {
    for (auto& v : s) {  // splitmix64 seeding
      seed += 0x9E3779B97F4A7C15ull;
      uint64_t z = seed;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      v = z ^ (z >> 31);
    }
  }
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  uint64_t next() {  // xoshiro256**
    const uint64_t r = rotl(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return r;
  }
  // xoshiro256** jump(): advances the state by 2^128 steps.  Stream r of a family is the
  // base generator after r jumps, so streams are PROVABLY non-overlapping for any run
  // shorter than 2^128 draws (vs. merely "different seeds").
  void jump() {
    static constexpr uint64_t J[4] = {0x180ec6d33cfd0abaull, 0xd5a61266f0c9392cull,
                                      0xa9582618e03fc9aaull, 0x39abdc4529b1661cull};
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint64_t jw : J)
      for (int b = 0; b < 64; ++b) {
        if (jw & (1ull << b)) { s0 ^= s[0]; s1 ^= s[1]; s2 ^= s[2]; s3 ^= s[3]; }
        next();
      }
    s[0] = s0; s[1] = s1; s[2] = s2; s[3] = s3;
  }
  // Stream `index` of the family rooted at `seed`.
  static Rng stream(uint64_t seed, int index) {
    Rng r(seed);
    for (int i = 0; i < index; ++i) r.jump();
    return r;
  }
  uint32_t below(uint32_t n) {  // multiply-shift, bias < n / 2^32 (negligible for n <= 1e5)
    return static_cast<uint32_t>((static_cast<uint64_t>(static_cast<uint32_t>(next() >> 32)) * n) >> 32);
  }
  double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
};

// ----------------------------------------------------------- O(1) edge-weight lookup
// CSR gives O(deg) neighbour iteration; a swap proposal also needs w_uv in O(1), so we
// keep an open-addressing hash of the undirected edges (16 B/slot, load factor <= 0.5).
class EdgeHash {
 public:
  explicit EdgeHash(const CsrGraph& g) {
    uint64_t E = 0;
    for (int i = 0; i < g.n; ++i)
      for (int64_t e = g.head[i]; e < g.head[i + 1]; ++e) E += (g.to[e] > i);
    uint64_t cap = 16;
    while (cap < 2 * E + 2) cap <<= 1;
    mask_ = cap - 1;
    int lg = 0;
    while ((1ull << lg) < cap) ++lg;
    shift_ = 64 - lg;
    slots_.assign(cap, Slot{kEmpty, 0.0});
    for (int i = 0; i < g.n; ++i)
      for (int64_t e = g.head[i]; e < g.head[i + 1]; ++e)
        if (g.to[e] > i) insert(i, g.to[e], g.w[e]);
  }
  double get(int u, int v) const {
    if (u > v) std::swap(u, v);
    const uint64_t key = (static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(v);
    uint64_t h = (key * 0x9E3779B97F4A7C15ull) >> shift_;
    for (;;) {
      const Slot& s = slots_[h];
      if (s.key == key) return s.val;
      if (s.key == kEmpty) return 0.0;
      h = (h + 1) & mask_;
    }
  }
  size_t bytes() const { return slots_.size() * sizeof(Slot); }

 private:
  struct Slot { uint64_t key; double val; };
  static constexpr uint64_t kEmpty = ~0ull;
  void insert(int u, int v, double w) {
    const uint64_t key = (static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(v);
    uint64_t h = (key * 0x9E3779B97F4A7C15ull) >> shift_;
    while (slots_[h].key != kEmpty) h = (h + 1) & mask_;
    slots_[h] = {key, w};
  }
  std::vector<Slot> slots_;
  uint64_t mask_ = 0;
  int shift_ = 0;
};

// ------------------------------------------------- zero-memory edge lookup (binary search)
// Rows are sorted by neighbour id, so w_uv is found in O(log deg(u)) with NO auxiliary
// storage (EdgeHash costs ~2.5x the CSR itself at the 50k-node scale).  Searching the
// shorter row keeps the cost at O(log min(deg u, deg v)).
class CsrEdgeLookup {
 public:
  explicit CsrEdgeLookup(const CsrGraph& g) : g_(g) {}
  double get(int u, int v) const {
    if (g_.degree(u) > g_.degree(v)) std::swap(u, v);
    const auto first = g_.to.begin() + g_.head[u];
    const auto last = g_.to.begin() + g_.head[u + 1];
    const auto it = std::lower_bound(first, last, static_cast<int32_t>(v));
    if (it == last || *it != v) return 0.0;
    return g_.w[static_cast<size_t>(it - g_.to.begin())];
  }
  size_t bytes() const { return 0; }

 private:
  const CsrGraph& g_;
};

// ------------------------------------------------------------------ shared helpers
inline std::vector<double> to_dense(const CsrGraph& g) {
  std::vector<double> W(static_cast<size_t>(g.n) * g.n, 0.0);
  for (int i = 0; i < g.n; ++i)
    for (int64_t e = g.head[i]; e < g.head[i + 1]; ++e) W[static_cast<size_t>(i) * g.n + g.to[e]] = g.w[e];
  return W;
}

// F(x) from scratch, O(M * deg).
inline double objective_full(const CsrGraph& g, const std::vector<int>& active) {
  std::vector<char> mark(g.n, 0);
  for (int u : active) mark[u] = 1;
  long double s = 0.0L;
  for (int u : active)
    for (int64_t e = g.head[u]; e < g.head[u + 1]; ++e)
      if (g.to[e] > u && mark[g.to[e]]) s += g.w[e];
  return static_cast<double>(s);
}

inline double objective_dense(const std::vector<double>& W, int n, const std::vector<int>& active) {
  long double s = 0.0L;
  for (size_t a = 0; a < active.size(); ++a)
    for (size_t b = a + 1; b < active.size(); ++b) s += W[static_cast<size_t>(active[a]) * n + active[b]];
  return static_cast<double>(s);
}

struct SolverResult {
  std::string name;
  double best_obj = std::numeric_limits<double>::quiet_NaN();
  std::vector<int> best_active;
  double seconds = 0.0;
  uint64_t attempts = 0, accepted = 0;
  double feasible_rate = std::numeric_limits<double>::quiet_NaN();
  bool proved_optimal = false;
  uint64_t nodes = 0;
  double extra = 0.0;  // solver-specific (see callers)
};

// Greedy + 2-opt hill climb on the dense matrix (used to seed the exact solver).
inline double dense_local_search(const std::vector<double>& W, int n, int M, Rng& rng,
                                 std::vector<int>& act_out) {
  validate_turbine_count(n, M);
  std::vector<int> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  for (int i = n - 1; i > 0; --i) std::swap(perm[i], perm[rng.below(i + 1)]);
  std::vector<char> x(n, 0);
  for (int i = 0; i < M; ++i) x[perm[i]] = 1;
  std::vector<double> field(n, 0.0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (x[j]) field[i] += W[static_cast<size_t>(i) * n + j];
  for (;;) {
    double best = -1e-12;
    int bu = -1, bv = -1;
    for (int u = 0; u < n; ++u) {
      if (!x[u]) continue;
      for (int v = 0; v < n; ++v) {
        if (x[v]) continue;
        const double d = field[v] - field[u] - W[static_cast<size_t>(u) * n + v];
        if (d < best) { best = d; bu = u; bv = v; }
      }
    }
    if (bu < 0) break;
    x[bu] = 0; x[bv] = 1;
    for (int j = 0; j < n; ++j) {
      field[j] -= W[static_cast<size_t>(bu) * n + j];
      field[j] += W[static_cast<size_t>(bv) * n + j];
    }
  }
  act_out.clear();
  for (int i = 0; i < n; ++i) if (x[i]) act_out.push_back(i);
  return objective_dense(W, n, act_out);
}

// Numerical tolerance of every B&B comparison.  The optimality certificate is therefore
// "optimal up to kBbTol in floating point", NOT an exact-arithmetic proof.
inline constexpr double kBbTol = 1e-12;

// ===================================================================== 1. exact B&B
// Lower bound at a node (S chosen, `need` more required among remaining R):
//   added cost >= sum_{v in T} [ field_S(v) + 1/2 * (sum of the need-1 smallest w_vu, u in R\v) ]
// because every pair inside the new set T is counted from both ends and bounded below by
// the smallest available weights; take the `need` smallest such scores.  Weights >= 0.
class BranchAndBound {
 public:
  BranchAndBound(const std::vector<double>& Wdense, int n, int M, double time_limit_s)
      : n_(n), M_(M), limit_(time_limit_s) {
    // relabel: low total weight first (likely members), so include-first finds good sets early
    std::vector<double> tot(n, 0.0);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) tot[i] += Wdense[static_cast<size_t>(i) * n + j];
    order_.resize(n);
    std::iota(order_.begin(), order_.end(), 0);
    std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return tot[a] < tot[b]; });
    W_.assign(static_cast<size_t>(n) * n, 0.0);
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b) W_[static_cast<size_t>(a) * n + b] = Wdense[static_cast<size_t>(order_[a]) * n + order_[b]];
    field_.assign(n, 0.0);
    sc_.assign(n, 0.0);
    tmp_.assign(n, 0.0);
  }

  SolverResult run(double incumbent_obj, const std::vector<int>& incumbent_set) {
    SolverResult r;
    r.name = "exact_bb";
    t0_ = now_sec();
    best_ = incumbent_obj;
    best_set_ = incumbent_set;
    dfs(0, 0, 0.0);
    r.seconds = now_sec() - t0_;
    r.best_obj = best_;
    r.best_active = best_set_;
    r.proved_optimal = !timeout_;
    r.nodes = nodes_;
    r.feasible_rate = 1.0;
    return r;
  }

 private:
  void dfs(int idx, int t, double cost) {
    if (timeout_) return;
    ++nodes_;
    if ((nodes_ & 1023) == 0 && now_sec() - t0_ > limit_) { timeout_ = true; return; }
    const int need = M_ - t;
    const int rem = n_ - idx;
    if (need == 0) {
      if (cost < best_ - kBbTol) {
        best_ = cost;
        best_set_.clear();
        for (int v : chosen_) best_set_.push_back(order_[v]);
        std::sort(best_set_.begin(), best_set_.end());
      }
      return;
    }
    if (rem < need) return;
    // lower bound
    for (int v = idx; v < n_; ++v) {
      double g = 0.0;
      if (need > 1) {
        int m = 0;
        for (int u = idx; u < n_; ++u)
          if (u != v) tmp_[m++] = W_[static_cast<size_t>(v) * n_ + u];
        const int take = std::min(need - 1, m);
        if (take < m) std::nth_element(tmp_.begin(), tmp_.begin() + take, tmp_.begin() + m);
        for (int q = 0; q < take; ++q) g += tmp_[q];
      }
      sc_[v] = field_[v] + 0.5 * g;
    }
    if (need < rem) std::nth_element(sc_.begin() + idx, sc_.begin() + idx + need - 1, sc_.begin() + n_);
    double lb = cost;
    for (int q = 0; q < need; ++q) lb += sc_[idx + q];
    if (lb >= best_ - kBbTol) return;

    // include idx
    const double add = field_[idx];
    for (int v = idx + 1; v < n_; ++v) field_[v] += W_[static_cast<size_t>(idx) * n_ + v];
    chosen_.push_back(idx);
    dfs(idx + 1, t + 1, cost + add);
    chosen_.pop_back();
    for (int v = idx + 1; v < n_; ++v) field_[v] -= W_[static_cast<size_t>(idx) * n_ + v];
    // exclude idx
    dfs(idx + 1, t, cost);
  }

  int n_, M_;
  double limit_, t0_ = 0.0, best_ = 0.0;
  bool timeout_ = false;
  uint64_t nodes_ = 0;
  std::vector<int> order_, chosen_, best_set_;
  std::vector<double> W_, field_, sc_, tmp_;
};

inline SolverResult solve_exact_bb(const std::vector<double>& W, int n, int M, double time_limit_s,
                                   uint64_t seed = 1) {
  validate_turbine_count(n, M);
  Rng rng(seed);
  std::vector<int> inc;
  double best = std::numeric_limits<double>::infinity();
  std::vector<int> cur;
  const double t0 = now_sec();
  for (int rep = 0; rep < 64; ++rep) {
    const double v = dense_local_search(W, n, M, rng, cur);
    if (v < best) { best = v; inc = cur; }
  }
  BranchAndBound bb(W, n, M, time_limit_s);
  SolverResult r = bb.run(best + 1e-9, inc);
  r.seconds = now_sec() - t0;
  r.best_obj = objective_dense(W, n, r.best_active);
  return r;
}

// ============================================================ 2. dense soft-penalty SA
// E(x) = F(x) + lambda * (sum x - M)^2 on the *dense* QUBO matrix; single-bit flips.
struct DenseSaResult : SolverResult {
  double final_feasible_rate = 0.0;   // fraction of runs whose final state has sum x == M
  double feasible_time_frac = 0.0;    // fraction of all steps spent in feasible states
  double mean_final_obj = std::numeric_limits<double>::quiet_NaN();  // mean F over runs ending feasible
};

inline DenseSaResult solve_dense_sa(const std::vector<double>& W, int n, int M, double lambda,
                                    int runs, uint64_t steps, uint64_t seed) {
  validate_turbine_count(n, M);
  DenseSaResult res;
  res.name = "dense_sa";
  const double t0 = now_sec();
  Rng rng(seed);
  double best = std::numeric_limits<double>::infinity();
  std::vector<int> best_act;
  int final_feas = 0;
  long double final_obj_sum = 0.0L;
  uint64_t feas_steps = 0;
  std::vector<char> x(n);
  std::vector<double> field(n);
  std::vector<int> perm(n);

  // temperature scale from a random feasible state
  double fbar = 0.0;
  {
    std::iota(perm.begin(), perm.end(), 0);
    for (int i = n - 1; i > 0; --i) std::swap(perm[i], perm[rng.below(i + 1)]);
    std::vector<int> a(perm.begin(), perm.begin() + M);
    fbar = std::max(1e-9, 2.0 * objective_dense(W, n, a) / M);
  }
  const double T0 = 0.5 * (lambda + fbar), T1 = 0.01 * fbar;
  const double cool = std::pow(T1 / T0, 1.0 / static_cast<double>(std::max<uint64_t>(1, steps)));

  for (int run = 0; run < runs; ++run) {
    for (int i = n - 1; i > 0; --i) std::swap(perm[i], perm[rng.below(i + 1)]);
    std::fill(x.begin(), x.end(), 0);
    for (int i = 0; i < M; ++i) x[perm[i]] = 1;
    std::fill(field.begin(), field.end(), 0.0);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        if (x[j]) field[i] += W[static_cast<size_t>(i) * n + j];
    int S = M;
    long double F = 0.0L;
    for (int i = 0; i < n; ++i) if (x[i]) F += field[i];
    F *= 0.5L;
    double T = T0;
    for (uint64_t st = 0; st < steps; ++st, T *= cool) {
      const int i = static_cast<int>(rng.below(n));
      const int sign = x[i] ? -1 : +1;
      const double dF = sign * field[i];
      const int S2 = S + sign;
      const double q1 = static_cast<double>(S - M), q2 = static_cast<double>(S2 - M);
      const double dPen = lambda * (q2 * q2 - q1 * q1);
      const double d = dF + dPen;
      if (d <= 0.0 || rng.uniform() < std::exp(-d / T)) {
        x[i] ^= 1;
        S = S2;
        F += dF;
        const double* row = &W[static_cast<size_t>(i) * n];
        for (int j = 0; j < n; ++j) field[j] += sign * row[j];
        if (S == M && static_cast<double>(F) < best - 1e-12) {
          best = static_cast<double>(F);
          best_act.clear();
          for (int q = 0; q < n; ++q) if (x[q]) best_act.push_back(q);
        }
      }
      res.attempts++;
      if (S == M) ++feas_steps;
    }
    if (S == M) { ++final_feas; final_obj_sum += F; }
  }
  res.seconds = now_sec() - t0;
  if (!best_act.empty()) best = objective_dense(W, n, best_act);
  res.best_obj = best_act.empty() ? std::numeric_limits<double>::quiet_NaN() : best;
  res.best_active = best_act;
  res.final_feasible_rate = static_cast<double>(final_feas) / runs;
  if (final_feas > 0) res.mean_final_obj = static_cast<double>(final_obj_sum / final_feas);
  res.feasible_time_frac = static_cast<double>(feas_steps) / static_cast<double>(runs * steps);
  res.feasible_rate = res.final_feasible_rate;
  return res;
}

// ===================================================== 2b. sparse soft-penalty SA (CSR)
// Identical objective, schedule, RNG consumption and acceptance rule to solve_dense_sa, but
// the single-bit-flip field update only walks the CSR row of the flipped node, so memory is
// O(N + nnz) instead of O(N^2).  The penalty lambda*(S-M)^2 is rank-one and never
// materialised: its flip delta is lambda*((S'-M)^2-(S-M)^2).
inline DenseSaResult solve_sparse_sa(const CsrGraph& g, int M, double lambda, int runs, uint64_t steps,
                                     uint64_t seed) {
  const int n = g.n;
  validate_turbine_count(n, M);
  DenseSaResult res;
  res.name = "sparse_sa";
  const double t0 = now_sec();
  Rng rng(seed);
  double best = std::numeric_limits<double>::infinity();
  std::vector<int> best_act;
  int final_feas = 0;
  long double final_obj_sum = 0.0L;
  uint64_t feas_steps = 0;
  std::vector<char> x(n);
  std::vector<double> field(n);
  std::vector<int> perm(n);
  double fbar = 0.0;
  {
    std::iota(perm.begin(), perm.end(), 0);
    for (int i = n - 1; i > 0; --i) std::swap(perm[i], perm[rng.below(i + 1)]);
    std::vector<int> a(perm.begin(), perm.begin() + M);
    fbar = std::max(1e-9, 2.0 * objective_full(g, a) / M);
  }
  const double T0 = 0.5 * (lambda + fbar), T1 = 0.01 * fbar;
  const double cool = std::pow(T1 / T0, 1.0 / static_cast<double>(std::max<uint64_t>(1, steps)));
  for (int run = 0; run < runs; ++run) {
    for (int i = n - 1; i > 0; --i) std::swap(perm[i], perm[rng.below(i + 1)]);
    std::fill(x.begin(), x.end(), 0);
    for (int i = 0; i < M; ++i) x[perm[i]] = 1;
    for (int i = 0; i < n; ++i) {
      double f = 0.0;
      for (int64_t e = g.head[i]; e < g.head[i + 1]; ++e)
        if (x[g.to[e]]) f += g.w[e];
      field[i] = f;
    }
    int S = M;
    long double F = 0.0L;
    for (int i = 0; i < n; ++i) if (x[i]) F += field[i];
    F *= 0.5L;
    double T = T0;
    for (uint64_t st = 0; st < steps; ++st, T *= cool) {
      const int i = static_cast<int>(rng.below(n));
      const int sign = x[i] ? -1 : +1;
      const double dF = sign * field[i];
      const int S2 = S + sign;
      const double q1 = static_cast<double>(S - M), q2 = static_cast<double>(S2 - M);
      const double d = dF + lambda * (q2 * q2 - q1 * q1);
      if (d <= 0.0 || rng.uniform() < std::exp(-d / T)) {
        x[i] ^= 1;
        S = S2;
        F += dF;
        for (int64_t e = g.head[i]; e < g.head[i + 1]; ++e) field[g.to[e]] += sign * g.w[e];
        if (S == M && static_cast<double>(F) < best - 1e-12) {
          best = static_cast<double>(F);
          best_act.clear();
          for (int q = 0; q < n; ++q) if (x[q]) best_act.push_back(q);
        }
      }
      res.attempts++;
      if (S == M) ++feas_steps;
    }
    if (S == M) { ++final_feas; final_obj_sum += F; }
  }
  res.seconds = now_sec() - t0;
  if (!best_act.empty()) best = objective_full(g, best_act);
  res.best_obj = best_act.empty() ? std::numeric_limits<double>::quiet_NaN() : best;
  res.best_active = best_act;
  res.final_feasible_rate = static_cast<double>(final_feas) / runs;
  if (final_feas > 0) res.mean_final_obj = static_cast<double>(final_obj_sum / final_feas);
  res.feasible_time_frac = static_cast<double>(feas_steps) / static_cast<double>(static_cast<uint64_t>(runs) * steps);
  res.feasible_rate = res.final_feasible_rate;
  return res;
}

// ============================================== 3. CSR 2-opt parallel tempering
struct PtParams {
  int replicas = 16;
  int threads = 0;                       // 0 = min(replicas, hardware_concurrency)
  uint64_t attempts_per_replica = 1000000;
  int rounds = 200;                      // exchange rounds (attempts are split evenly)
  double t_min = 0.0, t_max = 0.0;       // <= 0 -> auto (from sampled move deltas)
  uint64_t seed = 1;
  bool check = false;                    // assertion mode: verify incremental state
  uint64_t check_every = 1;              // in assertion mode, every k-th accepted move
  // Ladder tuning (0 = off): `tune_iters` pilot phases, each `tune_frac` of the production
  // budget, re-spacing the temperatures (T_min, T_max fixed) to equalise the adjacent-pair
  // exchange rates.  Pilot work is reported separately and NOT counted in `attempts`.
  int tune_iters = 0;
  double tune_frac = 0.03;
};

struct Replica {
  std::vector<int32_t> list, where;  // list[0..M) active, list[M..n) inactive
  std::vector<double> field;
  double cur = 0.0, best_val = 0.0;
  std::vector<int32_t> best_active;
  bool at_best = true;
  Rng rng{1};
  uint64_t attempts = 0, accepted = 0, since_check = 0;
};

inline void replica_init(Replica& R, const CsrGraph& g, int M, Rng rng) {
  const int n = g.n;
  R.rng = rng;
  R.list.resize(n);
  R.where.resize(n);
  std::iota(R.list.begin(), R.list.end(), 0);
  for (int i = n - 1; i > 0; --i) std::swap(R.list[i], R.list[R.rng.below(i + 1)]);
  for (int i = 0; i < n; ++i) R.where[R.list[i]] = i;
  R.field.assign(n, 0.0);
  for (int i = 0; i < M; ++i) {
    const int u = R.list[i];
    for (int64_t e = g.head[u]; e < g.head[u + 1]; ++e) R.field[g.to[e]] += g.w[e];
  }
  long double s = 0.0L;
  for (int i = 0; i < M; ++i) s += R.field[R.list[i]];
  R.cur = static_cast<double>(0.5L * s);
  R.best_val = R.cur;
  R.at_best = true;
  R.best_active.clear();
}

// Full recomputation of the replica's invariants; aborts on mismatch.
inline void replica_verify(const Replica& R, const CsrGraph& g, int M) {
  const int n = g.n;
  std::vector<int> act(R.list.begin(), R.list.begin() + M);
  const double full = objective_full(g, act);
  const double tol = 1e-9 * (1.0 + std::fabs(full));
  WFLO_CHECK(std::fabs(full - R.cur) <= tol, "incremental objective != full recomputation");
  std::vector<double> f(n, 0.0);
  for (int u : act)
    for (int64_t e = g.head[u]; e < g.head[u + 1]; ++e) f[g.to[e]] += g.w[e];
  for (int i = 0; i < n; ++i)
    WFLO_CHECK(std::fabs(f[i] - R.field[i]) <= 1e-9 * (1.0 + std::fabs(f[i])), "field[] drifted");
  for (int i = 0; i < n; ++i) WFLO_CHECK(R.list[R.where[i]] == i, "list/where inconsistent");
  for (int i = 0; i < M; ++i) WFLO_CHECK(R.where[R.list[i]] < M, "active set corrupted");
}

template <class Lookup>
inline void replica_run(Replica& R, const CsrGraph& g, const Lookup& H, int M, double T, uint64_t steps,
                        const PtParams& P) {
  const int n = g.n;
  const double beta = 1.0 / T;
  const uint32_t nact = static_cast<uint32_t>(M), nina = static_cast<uint32_t>(n - M);
  for (uint64_t it = 0; it < steps; ++it) {
    const int u = R.list[R.rng.below(nact)];
    const int v = R.list[M + R.rng.below(nina)];
    const double wuv = H.get(u, v);
    const double d = R.field[v] - R.field[u] - wuv;  // O(1) swap delta
    ++R.attempts;
    bool acc = d <= 0.0;
    if (!acc) {
      const double z = d * beta;
      acc = z < 40.0 && R.rng.uniform() < std::exp(-z);
    }
    if (!acc) continue;
    if (d > 0.0 && R.at_best) {  // leaving the best state: snapshot lazily
      R.best_active.assign(R.list.begin(), R.list.begin() + M);
      R.at_best = false;
    }
    const int pu = R.where[u], pv = R.where[v];
    R.list[pu] = v; R.list[pv] = u;
    R.where[v] = pu; R.where[u] = pv;
    for (int64_t e = g.head[u]; e < g.head[u + 1]; ++e) R.field[g.to[e]] -= g.w[e];
    for (int64_t e = g.head[v]; e < g.head[v + 1]; ++e) R.field[g.to[e]] += g.w[e];
    R.cur += d;
    ++R.accepted;
    if (R.cur < R.best_val - 1e-12) { R.best_val = R.cur; R.at_best = true; }
    if (P.check && ++R.since_check >= P.check_every) {
      R.since_check = 0;
      replica_verify(R, g, M);
    }
  }
}

// Per-phase wall-clock accounting (seconds).  `total` covers everything inside
// solve_pt_csr, from entry to the verified final answer.
struct PtTimes {
  double init = 0, calibrate = 0, tune = 0, search = 0, finalize = 0, total = 0;
};

struct PtResult : SolverResult {
  double t_min = 0, t_max = 0;
  uint64_t exch_tried = 0, exch_acc = 0;
  double max_drift = 0.0;
  int threads = 0, replicas = 0;
  size_t hash_bytes = 0, replica_bytes = 0;
  // diagnostics (production phase only; indexed by temperature slot, 0 = coldest)
  std::vector<double> temps;
  std::vector<uint64_t> slot_attempts, slot_accepted;       // size R
  std::vector<uint64_t> edge_tried, edge_accepted;           // size R-1 (slot s <-> s+1)
  std::vector<uint64_t> round_trips;                         // per replica: completed cold->hot->cold trips
  PtTimes times;
  int tune_phases_run = 0;
  double local_acc_rate() const { return attempts ? static_cast<double>(accepted) / static_cast<double>(attempts) : 0.0; }
  double edge_rate(size_t s) const { return edge_tried[s] ? static_cast<double>(edge_accepted[s]) / static_cast<double>(edge_tried[s]) : 0.0; }
  uint64_t total_round_trips() const { return std::accumulate(round_trips.begin(), round_trips.end(), uint64_t{0}); }
};

template <class Lookup>
inline PtResult solve_pt_csr(const CsrGraph& g, const Lookup& H, int M, PtParams P) {
  const double t_entry = now_sec();
  const int n = g.n;
  validate_turbine_count(n, M);
  if (P.rounds < 1) throw std::invalid_argument("rounds must be >= 1");
  if (P.replicas < 2) throw std::invalid_argument("replicas must be >= 2");
  if (!(std::isfinite(P.t_min) && std::isfinite(P.t_max))) throw std::invalid_argument("non-finite temperature");
  PtResult res;
  res.name = "csr_pt";
  const int R = P.replicas;
  int nthreads = P.threads > 0 ? P.threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  nthreads = std::max(1, std::min(nthreads, R));
  res.threads = nthreads;
  res.replicas = R;

  // RNG streams (xoshiro256** jump-ahead, non-overlapping): 0..R-1 replicas, R exchange,
  // R+1 calibration probe.
  std::vector<Replica> reps(R);
  for (int r = 0; r < R; ++r) replica_init(reps[r], g, M, Rng::stream(P.seed, r));
  res.times.init = now_sec() - t_entry;

  // ---- temperature ladder from sampled deltas of a random feasible state
  const double t_cal = now_sec();
  if (P.t_min <= 0 || P.t_max <= 0) {
    Rng rng = Rng::stream(P.seed, R + 1);
    Replica probe;
    replica_init(probe, g, M, rng);
    long double sum = 0, sum2 = 0;
    const int S = 20000;
    for (int q = 0; q < S; ++q) {
      const int u = probe.list[rng.below(M)], v = probe.list[M + rng.below(n - M)];
      const double d = probe.field[v] - probe.field[u] - H.get(u, v);
      sum += std::fabs(d);
      sum2 += static_cast<long double>(d) * d;
    }
    const double mabs = static_cast<double>(sum / S);
    const double sd = std::sqrt(static_cast<double>(sum2 / S));
    if (P.t_max <= 0) P.t_max = std::max(1e-12, 0.15 * sd);
    if (P.t_min <= 0) P.t_min = std::max(1e-12, 0.03 * std::max(mabs, 1e-12));
    if (P.t_min >= P.t_max) P.t_min = 0.05 * P.t_max;
  }
  res.t_min = P.t_min;
  res.t_max = P.t_max;
  std::vector<double> temp(R);
  for (int s = 0; s < R; ++s)
    temp[s] = P.t_min * std::pow(P.t_max / P.t_min, static_cast<double>(s) / (R - 1));  // slot 0 = coldest
  res.times.calibrate = now_sec() - t_cal;

  std::vector<int> slot_rep(R), rep_slot(R);
  std::iota(slot_rep.begin(), slot_rep.end(), 0);
  std::iota(rep_slot.begin(), rep_slot.end(), 0);

  // diagnostics (reset between pilot and production phases)
  std::vector<uint64_t> slot_att(R, 0), slot_acc(R, 0), edge_try(R - 1, 0), edge_acc(R - 1, 0);
  std::vector<uint64_t> trips(R, 0);
  std::vector<int> trip_state(R, 0);  // 0 unseen, 1 last at cold, 2 reached hot since cold
  Rng xrng = Rng::stream(P.seed, R);
  int round_done = 0;

  auto on_round_complete = [&]() noexcept {
    const int parity = round_done & 1;
    for (int s = parity; s + 1 < R; s += 2) {
      Replica& a = reps[slot_rep[s]];      // colder
      Replica& b = reps[slot_rep[s + 1]];  // hotter
      const double bd = 1.0 / temp[s] - 1.0 / temp[s + 1];
      const double x = bd * (a.cur - b.cur);
      ++edge_try[s];
      if (x >= 0.0 || xrng.uniform() < std::exp(x)) {
        std::swap(slot_rep[s], slot_rep[s + 1]);
        rep_slot[slot_rep[s]] = s;
        rep_slot[slot_rep[s + 1]] = s + 1;
        ++edge_acc[s];
      }
    }
    // round-trip bookkeeping: a trip = cold -> hot -> cold
    {
      const int rc = slot_rep[0], rh = slot_rep[R - 1];
      if (trip_state[rc] == 2) ++trips[rc];
      trip_state[rc] = 1;
      if (trip_state[rh] == 1) trip_state[rh] = 2;
    }
    ++round_done;
  };

  // runs `nrounds` exchange rounds of `steps` local attempts each (all replicas, all threads)
  auto run_phase = [&](int nrounds, uint64_t steps) {
    std::barrier sync(nthreads, on_round_complete);
    auto worker = [&](int tid) {
      for (int round = 0; round < nrounds; ++round) {
        for (int r = tid; r < R; r += nthreads) {
          const int sl = rep_slot[r];
          const uint64_t a0 = reps[r].accepted;
          replica_run(reps[r], g, H, M, temp[sl], steps, P);
          slot_att[sl] += steps;                       // distinct replicas <-> distinct slots: no race
          slot_acc[sl] += reps[r].accepted - a0;
        }
        sync.arrive_and_wait();
      }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < nthreads; ++t) pool.emplace_back(worker, t);
    worker(0);
    for (auto& t : pool) t.join();
  };
  auto reset_diag = [&]() {
    std::fill(slot_att.begin(), slot_att.end(), 0);
    std::fill(slot_acc.begin(), slot_acc.end(), 0);
    std::fill(edge_try.begin(), edge_try.end(), 0);
    std::fill(edge_acc.begin(), edge_acc.end(), 0);
    std::fill(trips.begin(), trips.end(), 0);
    std::fill(trip_state.begin(), trip_state.end(), 0);
  };

  const int rounds = P.rounds;
  const uint64_t steps_per_round = std::max<uint64_t>(1, P.attempts_per_replica / rounds);

  // ---- optional ladder tuning on pilot phases
  const double t_tune = now_sec();
  for (int it = 0; it < P.tune_iters; ++it) {
    reset_diag();
    const int pr = std::max(10, static_cast<int>(rounds * P.tune_frac));
    run_phase(pr, steps_per_round);
    std::vector<double> gap(R - 1), want(R - 1);
    double tot = 0.0;
    for (int s = 0; s + 1 < R; ++s) {
      gap[s] = std::log(temp[s + 1] / temp[s]);
      const double a = edge_try[s] ? static_cast<double>(edge_acc[s]) / static_cast<double>(edge_try[s]) : 0.5;
      const double aa = std::min(0.95, std::max(1e-4, a));
      // -ln(a) ~ c*gap^2  =>  equalising a  <=>  gap_new ~ gap / sqrt(-ln a)
      want[s] = gap[s] / std::sqrt(-std::log(aa));
      tot += want[s];
    }
    const double span = std::log(P.t_max / P.t_min);
    double lt = std::log(P.t_min);
    temp[0] = P.t_min;
    for (int s = 0; s + 1 < R; ++s) {
      const double target = want[s] * span / tot;
      lt += 0.3 * gap[s] + 0.7 * target;  // damped update
      temp[s + 1] = std::exp(lt);
    }
    // renormalise so the hot end is exactly t_max
    const double lo = std::log(P.t_min), hi = std::log(P.t_max), cur_hi = std::log(temp[R - 1]);
    for (int s = 0; s < R; ++s) temp[s] = std::exp(lo + (std::log(temp[s]) - lo) * (hi - lo) / (cur_hi - lo));
    ++res.tune_phases_run;
  }
  res.times.tune = now_sec() - t_tune;

  // ---- production phase (pilot work excluded from the reported counters)
  reset_diag();
  for (auto& rp : reps) { rp.attempts = 0; rp.accepted = 0; }
  round_done = 0;
  const double t_search = now_sec();
  run_phase(rounds, steps_per_round);
  res.times.search = now_sec() - t_search;

  // ---- collect + verify
  const double t_fin = now_sec();
  double best = std::numeric_limits<double>::infinity();
  std::vector<int> best_act;
  int feasible = 0;
  for (int r = 0; r < R; ++r) {
    Replica& rp = reps[r];
    if (rp.at_best) rp.best_active.assign(rp.list.begin(), rp.list.begin() + M);
    int cnt = 0;
    for (int i = 0; i < n; ++i) cnt += (rp.where[i] < M);
    if (cnt == M && static_cast<int>(rp.best_active.size()) == M) ++feasible;
    std::vector<int> act(rp.best_active.begin(), rp.best_active.end());
    const double full = objective_full(g, act);
    std::vector<int> fin(rp.list.begin(), rp.list.begin() + M);
    res.max_drift = std::max(res.max_drift, std::fabs(objective_full(g, fin) - rp.cur));
    if (full < best) { best = full; best_act = act; }
    res.attempts += rp.attempts;
    res.accepted += rp.accepted;
  }
  std::sort(best_act.begin(), best_act.end());
  res.best_obj = best;
  res.best_active = best_act;
  res.feasible_rate = static_cast<double>(feasible) / R;
  res.hash_bytes = H.bytes();
  res.replica_bytes = static_cast<size_t>(R) * (static_cast<size_t>(n) * (2 * sizeof(int32_t) + sizeof(double)) +
                                               static_cast<size_t>(M) * sizeof(int32_t));
  res.exch_tried = std::accumulate(edge_try.begin(), edge_try.end(), uint64_t{0});
  res.exch_acc = std::accumulate(edge_acc.begin(), edge_acc.end(), uint64_t{0});
  res.temps = temp;
  res.slot_attempts = slot_att; res.slot_accepted = slot_acc;
  res.edge_tried = edge_try; res.edge_accepted = edge_acc;
  res.round_trips = trips;
  res.times.finalize = now_sec() - t_fin;
  res.times.total = now_sec() - t_entry;
  res.seconds = res.times.total;  // end-to-end solver time; search-only time is times.search
  return res;
}

}  // namespace wflo
