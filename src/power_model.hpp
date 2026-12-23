// power_model.hpp -- independent NONLINEAR wind-farm power evaluator (not used by the solvers).
//
// The solvers optimise a pairwise (quadratic) surrogate of the wake loss.  This header scores a
// finished layout with a physically richer model so the surrogate can be judged against it:
//   * per wind direction every active turbine i receives the single-wake deficits delta_ji of all
//     upstream turbines j (same Katic-Jensen single-wake kernel as the graph, but with the
//     direction's thrust coefficient Ct(v_d) when a Ct curve is supplied);
//   * superposition:  LINEAR   U_i = v (1 - min(1, sum_j delta_ji))
//                     RSS      U_i = v (1 - sqrt(sum_j delta_ji^2))      (Katic et al. 1986)
//   * turbine power P(U): zero below cut-in, cubic between cut-in and rated, rated (=1) up to
//     cut-out, zero above;   efficiency = sum_d p_d sum_i P(U_id) / sum_d p_d M P(v_d).
// Not modelled: turbulence, wake meandering, local (rather than free-stream) Ct, terrain.
#pragma once

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "wake_graph.hpp"

namespace wflo {

struct PowerModelCfg {
  double cut_in = 3.0, rated = 12.0, cut_out = 25.0;  // m/s; power normalised so P(rated) = 1
  std::vector<std::pair<double, double>> ct_curve;     // (speed, Ct) pairs, ascending; empty -> constant Ct

  void validate() const {
    if (!(std::isfinite(cut_in) && std::isfinite(rated) && std::isfinite(cut_out) && cut_in > 0 && cut_in < rated && rated < cut_out))
      throw std::invalid_argument("power curve needs 0 < cut_in < rated < cut_out (finite)");
    double prev = -1.0;
    for (const auto& [v, ct] : ct_curve) {
      if (!(std::isfinite(v) && std::isfinite(ct) && v > prev && ct > 0 && ct < 1)) throw std::invalid_argument("ct curve: speeds ascending, Ct in (0,1)");
      prev = v;
    }
  }
  double power(double u) const {
    if (!(u > cut_in) || u >= cut_out) return 0.0;
    if (u >= rated) return 1.0;
    const double a = cut_in * cut_in * cut_in;
    return (u * u * u - a) / (rated * rated * rated - a);
  }
  double ct_at(double v, double ct_const) const {
    if (ct_curve.empty()) return ct_const;
    if (v <= ct_curve.front().first) return ct_curve.front().second;
    if (v >= ct_curve.back().first) return ct_curve.back().second;
    for (size_t i = 1; i < ct_curve.size(); ++i)
      if (v <= ct_curve[i].first) {
        const auto& [v0, c0] = ct_curve[i - 1];
        const auto& [v1, c1] = ct_curve[i];
        return c0 + (c1 - c0) * (v - v0) / (v1 - v0);
      }
    return ct_curve.back().second;
  }
};

struct PowerReport {
  double eff_lin = 0, eff_rss = 0;  // wake power / free-stream power (1 = no wake loss)
};

class PowerEvaluator {
 public:
  PowerEvaluator(const WakeConfig& cfg, const PowerModelCfg& pm) : D_(cfg.rotor_d), k_(cfg.k), pm_(pm) {
    pm_.validate();
    double psum = 0.0;
    for (const auto& r : cfg.rose) psum += r.prob;
    for (const auto& r : cfg.rose) {
      const double th = r.angle_deg * std::numbers::pi / 180.0;
      double fx = -std::sin(th), fy = -std::cos(th);
      if (std::fabs(fx) < 1e-12) fx = 0.0;
      if (std::fabs(fy) < 1e-12) fy = 0.0;
      dirs_.push_back({fx, fy, r.prob / psum, r.speed, pm_.ct_at(r.speed, cfg.ct)});
    }
  }

  PowerReport evaluate(const std::vector<double>& xs, const std::vector<double>& ys, const std::vector<int>& act) const {
    const size_t m = act.size();
    std::vector<double> s1(m), s2(m);
    double nl = 0, nr = 0, den = 0;
    const double tol = 1e-6 * D_;
    for (const auto& d : dirs_) {
      std::fill(s1.begin(), s1.end(), 0.0);
      std::fill(s2.begin(), s2.end(), 0.0);
      for (size_t a = 0; a < m; ++a)
        for (size_t b = a + 1; b < m; ++b) {
          const double dx = xs[act[b]] - xs[act[a]], dy = ys[act[b]] - ys[act[a]];
          const double s = dx * d.fx + dy * d.fy;
          if (std::fabs(s) < tol) continue;
          const double c = dx * d.fy - dy * d.fx;
          const double del = jensen_deficit(std::fabs(s), c, D_, d.ct, k_);
          if (del <= 0.0) continue;
          const size_t tgt = s > 0 ? b : a;  // b is downstream of a iff (r_b - r_a).flow > 0
          s1[tgt] += del;
          s2[tgt] += del * del;
        }
      double pl = 0, pr = 0;
      for (size_t i = 0; i < m; ++i) {
        pl += pm_.power(d.v * (1.0 - std::min(1.0, s1[i])));
        pr += pm_.power(d.v * (1.0 - std::min(1.0, std::sqrt(s2[i]))));
      }
      nl += d.p * pl;
      nr += d.p * pr;
      den += d.p * static_cast<double>(m) * pm_.power(d.v);
    }
    PowerReport r;
    r.eff_lin = den > 0 ? nl / den : 1.0;
    r.eff_rss = den > 0 ? nr / den : 1.0;
    return r;
  }

 private:
  struct D {
    double fx, fy, p, v, ct;
  };
  double D_, k_;
  PowerModelCfg pm_;
  std::vector<D> dirs_;
};

}  // namespace wflo
