// main.cpp -- CLI for the sparse-QUBO WFLO research repository.
//
//   wflo selftest
//   wflo refcheck FILE                      (independent kernel reference, tests/reference_jensen.csv)
//   wflo bench     [--layout-dir results] [--instances 5:8,9:18,16:40] > results/benchmark.csv
//   wflo stress    [--n-side 224] [--turbines 2500] [--no-header] >> results/benchmark.csv
//   wflo multiseed [--n-side 24] [--turbines 120] [--seeds 30] [--match-time] > results/multiseed.csv
//
// CSV rows go to stdout; human-readable logs go to stderr.  Every row carries the seed and
// the full model configuration (D, pitch, Ct, k, wind rose) so it is self-describing.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "paper_benchmark.hpp"
#include "power_model.hpp"
#include "solvers.hpp"
#include "wake_graph.hpp"

using namespace wflo;

namespace {

PowerModelCfg g_power;  // set once from --power-curve / --ct-curve in main()

// ------------------------------------------------------------------ argument parsing
struct Args {
  std::string mode;
  std::map<std::string, std::string> kv;
  bool has(const std::string& k) const { return kv.count(k) > 0; }
  std::string str(const std::string& k, const std::string& d) const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
  double num(const std::string& k, double d, double lo = -1e300, double hi = 1e300) const {
    auto it = kv.find(k);
    if (it == kv.end()) return d;
    size_t pos = 0;
    double v = 0;
    try { v = std::stod(it->second, &pos); } catch (...) { pos = 0; }
    if (pos != it->second.size() || !std::isfinite(v)) throw std::invalid_argument("--" + k + ": not a finite number: '" + it->second + "'");
    if (v < lo || v > hi) throw std::invalid_argument("--" + k + ": " + it->second + " is out of range");
    return v;
  }
  // Checked integer: default range [0, 2^31-1] so every int cast downstream is safe.
  long long integer(const std::string& k, long long d, long long lo = 0, long long hi = 2147483647LL) const {
    auto it = kv.find(k);
    if (it == kv.end()) return d;
    size_t pos = 0;
    long long v = 0;
    try { v = std::stoll(it->second, &pos); } catch (...) { pos = 0; }
    if (pos != it->second.size()) throw std::invalid_argument("--" + k + ": not an integer: '" + it->second + "'");
    if (v < lo || v > hi) throw std::invalid_argument("--" + k + ": " + it->second + " is out of range [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return v;
  }
};

Args parse_args(int argc, char** argv) {
  Args a;
  if (argc >= 2) a.mode = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string s = argv[i];
    if (s.rfind("--", 0) != 0) throw std::invalid_argument("unexpected argument: " + s);
    s = s.substr(2);
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a.kv[s] = argv[++i];
    else a.kv[s] = "1";
  }
  return a;
}

// "angle:speed:prob,angle:speed:prob,..."
std::vector<WindDir> parse_rose(const std::string& s) {
  std::vector<WindDir> rose;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    double a, v, p;
    int used = 0;
    if (std::sscanf(item.c_str(), "%lf:%lf:%lf%n", &a, &v, &p, &used) != 3 || item.find_first_not_of(" \t", static_cast<size_t>(used)) != std::string::npos)
      throw std::invalid_argument("bad --rose entry '" + item + "' (want angle:speed:prob)");
    rose.push_back({a, v, p});
  }
  return rose;
}

std::string rose_string(const std::vector<WindDir>& rose) {  // '|'-separated, CSV-safe
  std::string out;
  char buf[96];
  for (size_t i = 0; i < rose.size(); ++i) {
    std::snprintf(buf, sizeof buf, "%s%.10g:%.10g:%.10g", i ? "|" : "", rose[i].angle_deg, rose[i].speed, rose[i].prob);
    out += buf;
  }
  return out;
}

PowerModelCfg parse_power(const Args& A) {
  PowerModelCfg p;
  if (A.has("power-curve")) {
    double a, b, c;
    int used = 0;
    const std::string s = A.str("power-curve", "");
    if (std::sscanf(s.c_str(), "%lf:%lf:%lf%n", &a, &b, &c, &used) != 3 || static_cast<size_t>(used) != s.size())
      throw std::invalid_argument("--power-curve wants cut_in:rated:cut_out");
    p.cut_in = a; p.rated = b; p.cut_out = c;
  }
  if (A.has("ct-curve")) {
    std::stringstream ss(A.str("ct-curve", ""));
    std::string it;
    while (std::getline(ss, it, ',')) {
      double v, ct;
      int used = 0;
      if (std::sscanf(it.c_str(), "%lf:%lf%n", &v, &ct, &used) != 2 || static_cast<size_t>(used) != it.size())
        throw std::invalid_argument("--ct-curve wants speed:ct,speed:ct,...");
      p.ct_curve.push_back({v, ct});
    }
  }
  p.validate();
  return p;
}

WakeConfig make_config(const Args& A, int n_side, double eps_default, double tail_default, int max_turbines = 0) {
  WakeConfig c;
  c.n_side = n_side;
  c.rotor_d = A.num("rotor-d", 126.0);
  c.spacing_m = A.num("spacing", 5.0 * c.rotor_d);
  c.ct = A.num("ct", 0.8);
  c.k = A.num("k", 0.05);
  c.eps = A.num("eps", eps_default);
  c.tail_frac = A.num("tail-frac", tail_default);
  c.build_threads = static_cast<int>(A.integer("threads", 0, 0, 4096));
  c.max_turbines = A.has("keep-all-dropped") ? 0 : max_turbines;
  {
    const std::string o = A.str("objective", "speed");
    if (o != "speed" && o != "power") throw std::invalid_argument("--objective must be 'speed' or 'power'");
    c.objective = o == "power" ? Objective::CubicPowerLoss : Objective::SpeedLoss;
  }
  c.rose = A.has("rose") ? parse_rose(A.str("rose", "")) : default_wind_rose(static_cast<int>(A.integer("n-dir", 8, 1, 3600)));
  validate_wake_config(c);
  return c;
}

PtParams pt_params(const Args& A, uint64_t attempts_per_replica, int replicas_default) {
  PtParams P;
  P.replicas = static_cast<int>(A.integer("replicas", replicas_default, 2, 65536));
  P.threads = static_cast<int>(A.integer("threads", 0, 0, 4096));
  P.attempts_per_replica = static_cast<uint64_t>(A.integer("pt-attempts", static_cast<long long>(attempts_per_replica), 1, 1000000000000000LL));
  P.rounds = static_cast<int>(A.integer("rounds", 400, 1, 100000000));
  P.t_min = A.num("t-min", 0.0);
  P.t_max = A.num("t-max", 0.0);
  P.seed = static_cast<uint64_t>(A.integer("seed", 1, 0, 4000000000000000000LL));
  P.check = A.has("assert");
  P.check_every = static_cast<uint64_t>(A.integer("assert-every", 1, 1, 4000000000000000000LL));
  P.tune_iters = static_cast<int>(A.integer("tune-ladder", 0, 0, 1000));
  P.tune_frac = A.num("tune-frac", 0.03, 1e-4, 1.0);
  return P;
}

// ------------------------------------------------------------------------ CSV output
constexpr const char* kHeader =
    "instance,n_side,N,M,solver,param,seed,best_obj,exact_obj,gap_pct,feasible_rate,"
    "runtime_total_s,search_s,attempts_per_s,flips_per_s,local_acc,exch_acc,round_trips,lookup,"
    "peak_rss_mb,csr_mb,lookup_mb,dense_qubo_mb,nnz_directed,edge_density,eps,tail_frac,"
    "bound_uniform,bound_topk,tail_term,build_s,lookup_build_s,exact_rescore_s,exact_model_obj,trunc_err,"
    "rotor_d,spacing_m,ct,k,n_dir,rose,objective,power_eff_lin,power_eff_rss,note";

// RFC-4180 quoting: wrap in quotes (doubling embedded quotes) if the field has , \" or a newline.
std::string csv_q(const std::string& s) {
  if (s.find_first_of(",\"\n\r") == std::string::npos) return s;
  std::string o = "\"";
  for (char ch : s) { if (ch == '"') o += '"'; o += ch; }
  return o + "\"";
}

std::string fnum(double v, int prec = 6) {
  if (std::isnan(v)) return "";
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.*g", prec, v);
  return buf;
}
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
template <class T> constexpr double dbl(T v) { return static_cast<double>(v); }
constexpr double mb(size_t bytes) { return static_cast<double>(bytes) / 1e6; }

struct RowCtx {
  std::string instance;
  int n_side = 0, N = 0, M = 0;
  double exact_obj = kNaN;
  double csr_mb = 0, dense_mb = 0, density = 0, eps = 0, tail_frac = 0, build_s = 0;
  int64_t nnz = 0;
  TruncationReport tr;
  WakeConfig cfg;
};

struct Row {
  std::string solver, param, lookup = "";
  uint64_t seed = 0;
  double best = kNaN, feas = kNaN, total_s = kNaN, search_s = kNaN, att_ps = kNaN, flips_ps = kNaN;
  double local_acc = kNaN, exch_acc = kNaN, lookup_mb = kNaN, lookup_build_s = kNaN, rescore_s = kNaN;
  double f_exact = kNaN, eff_lin = kNaN, eff_rss = kNaN;
  int64_t round_trips = -1;
  std::string note;
};

void emit_row(const RowCtx& c, const Row& r) {
  double gap = kNaN;
  if (!std::isnan(c.exact_obj) && !std::isnan(r.best) && c.exact_obj > 0) gap = 100.0 * (r.best - c.exact_obj) / c.exact_obj;
  const double trunc_err = (!std::isnan(r.f_exact) && !std::isnan(r.best)) ? r.f_exact - r.best : kNaN;
  std::printf("%s,%d,%d,%d,%s,%s,%llu,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%lld,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%zu,%s,%s,%s,%s,%s\n",
              csv_q(c.instance).c_str(), c.n_side, c.N, c.M, csv_q(r.solver).c_str(), csv_q(r.param).c_str(), (unsigned long long)r.seed,
              fnum(r.best, 10).c_str(), fnum(c.exact_obj, 10).c_str(), fnum(gap, 4).c_str(), fnum(r.feas, 4).c_str(),
              fnum(r.total_s, 5).c_str(), fnum(r.search_s, 5).c_str(), fnum(r.att_ps, 5).c_str(), fnum(r.flips_ps, 5).c_str(),
              fnum(r.local_acc, 4).c_str(), fnum(r.exch_acc, 4).c_str(),
              r.round_trips < 0 ? "" : std::to_string(r.round_trips).c_str(), csv_q(r.lookup).c_str(),
              fnum(peak_rss_mb(), 6).c_str(), fnum(c.csr_mb, 6).c_str(), fnum(r.lookup_mb, 6).c_str(),
              fnum(c.dense_mb, 8).c_str(), static_cast<long long>(c.nnz), fnum(c.density, 6).c_str(), fnum(c.eps, 6).c_str(),
              fnum(c.tail_frac, 6).c_str(), fnum(c.tr.uniform_bound, 8).c_str(), fnum(c.tr.topk_bound, 8).c_str(),
              fnum(c.tr.tail_term, 8).c_str(), fnum(c.build_s, 5).c_str(), fnum(r.lookup_build_s, 5).c_str(),
              fnum(r.rescore_s, 5).c_str(), fnum(r.f_exact, 9).c_str(), fnum(trunc_err, 5).c_str(),
              fnum(c.cfg.rotor_d, 8).c_str(), fnum(c.cfg.spacing_m, 8).c_str(), fnum(c.cfg.ct, 8).c_str(),
              fnum(c.cfg.k, 8).c_str(), c.cfg.rose.size(), csv_q(rose_string(c.cfg.rose)).c_str(), objective_name(c.cfg.objective),
              fnum(r.eff_lin, 8).c_str(), fnum(r.eff_rss, 8).c_str(), csv_q(r.note).c_str());
  std::fflush(stdout);
}

void log_graph(const WakeGraph& G, const TruncationReport& tr, int M) {
  const double n = G.g.n;
  const double dense_bytes = n * n * 8.0;
  std::fprintf(stderr,
               "[graph] N=%d  M=%d  eps=%.3g  build=%.2fs  pair-evals=%llu\n"
               "[graph] undirected edges kept=%llu (density %.4f%% of %llu pairs)  nnz(directed)=%lld  dropped(0<w<eps)=%llu\n"
               "[graph] CSR = %.2f MB   vs   dense N^2*8B = %.2f MB (%.2f GB)   ratio %.1fx\n"
               "[bound] K=M(M-1)/2=%llu  uniform K*eps = %.6g   top-%llu dropped sum = %.6g   cutoff %s (s_max=%.1f m, tail/pair=%.3g, K*tail=%.6g)\n",
               G.g.n, M, G.cfg.eps, G.build_seconds, (unsigned long long)G.pair_evals,
               (unsigned long long)G.kept_undirected, 100.0 * G.edge_density, (unsigned long long)G.pairs_total,
               (long long)G.g.nnz(), (unsigned long long)G.dropped_count, mb(G.g.bytes()), dense_bytes / 1e6,
               dense_bytes / 1e9, dense_bytes / std::max<double>(1.0, dbl(G.g.bytes())), (unsigned long long)tr.K,
               tr.uniform_bound, (unsigned long long)tr.topk_terms, tr.topk_bound, G.cutoff_active ? "ACTIVE" : "inactive",
               G.s_max, tr.tail_per_pair, tr.tail_term);
}

RowCtx make_ctx(const std::string& inst, int ns, int M, WakeGraph& G) {
  RowCtx c;
  c.instance = inst;
  c.n_side = ns; c.N = ns * ns; c.M = M;
  c.csr_mb = mb(G.g.bytes());
  c.dense_mb = static_cast<double>(c.N) * c.N * 8.0 / 1e6;
  c.density = G.edge_density; c.eps = G.cfg.eps; c.tail_frac = G.cfg.tail_frac; c.build_s = G.build_seconds;
  c.nnz = G.g.nnz();
  c.tr = G.truncation(M);
  c.cfg = G.cfg;
  return c;
}

void save_layout(const std::string& path, const WakeGraph& G, const std::vector<int>& active) {
  std::ofstream f(path);
  if (!f) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return; }
  f << "id,row,col,x_m,y_m\n";
  const int ns = G.cfg.n_side;
  for (int id : active) f << id << ',' << id / ns << ',' << id % ns << ',' << G.xs[id] << ',' << G.ys[id] << '\n';
  std::fprintf(stderr, "[layout] wrote %s (%zu turbines)\n", path.c_str(), active.size());
}

// Append the temperature-slot / exchange-edge diagnostics of one PT run.
void write_diag(const std::string& path, const std::string& label, const PtResult& r) {
  if (path.empty()) return;
  const bool fresh = !std::ifstream(path).good();
  std::ofstream f(path, std::ios::app);
  if (fresh) f << "run,slot,temperature,attempts,accepted,local_acc,edge_to_next_tried,edge_to_next_accepted,edge_acc\n";
  for (size_t s = 0; s < r.temps.size(); ++s) {
    const bool has_edge = s + 1 < r.temps.size();
    f << label << ',' << s << ',' << r.temps[s] << ',' << r.slot_attempts[s] << ',' << r.slot_accepted[s] << ','
      << (r.slot_attempts[s] ? double(r.slot_accepted[s]) / double(r.slot_attempts[s]) : 0.0) << ','
      << (has_edge ? std::to_string(r.edge_tried[s]) : "") << ',' << (has_edge ? std::to_string(r.edge_accepted[s]) : "") << ','
      << (has_edge ? std::to_string(r.edge_rate(s)) : "") << '\n';
  }
}

void fill_power(Row& w, const WakeGraph& G, const std::vector<int>& act) {
  if (act.empty()) return;
  const PowerReport r = PowerEvaluator(G.cfg, g_power).evaluate(G.xs, G.ys, act);
  w.eff_lin = r.eff_lin;
  w.eff_rss = r.eff_rss;
}

struct PtRun {
  PtResult r;
  double lookup_build_s = 0, lookup_mb = 0, rescore_s = 0, f_exact = kNaN, eff_lin = kNaN, eff_rss = kNaN;
  std::string lookup;
};

PtRun run_pt(const WakeGraph& G, const ExactEvaluator& EV, int M, const PtParams& P, const std::string& lookup) {
  PtRun o;
  o.lookup = lookup;
  if (lookup == "hash") {
    const double t = now_sec();
    EdgeHash H(G.g);
    o.lookup_build_s = now_sec() - t;
    o.lookup_mb = mb(H.bytes());
    o.r = solve_pt_csr(G.g, H, M, P);
  } else if (lookup == "bsearch") {
    CsrEdgeLookup H(G.g);
    o.r = solve_pt_csr(G.g, H, M, P);
  } else {
    throw std::invalid_argument("--lookup must be 'hash' or 'bsearch'");
  }
  const double t = now_sec();
  o.f_exact = EV.layout_objective(G.xs, G.ys, o.r.best_active);
  o.rescore_s = now_sec() - t;
  {
    const PowerReport pr = PowerEvaluator(G.cfg, g_power).evaluate(G.xs, G.ys, o.r.best_active);
    o.eff_lin = pr.eff_lin;
    o.eff_rss = pr.eff_rss;
  }
  return o;
}

Row pt_row(const PtRun& o, uint64_t seed, const std::string& param_extra = "") {
  const PtResult& r = o.r;
  Row w;
  w.solver = "csr_pt";
  char p[96];
  std::snprintf(p, sizeof p, "R%d_T%d%s", r.replicas, r.threads, param_extra.c_str());
  w.param = p;
  w.seed = seed;
  w.best = r.best_obj; w.feas = r.feasible_rate;
  w.total_s = r.times.total; w.search_s = r.times.search;
  w.att_ps = dbl(r.attempts) / std::max(1e-12, r.times.search);
  w.flips_ps = 2.0 * dbl(r.accepted) / std::max(1e-12, r.times.search);
  w.local_acc = r.local_acc_rate();
  w.exch_acc = dbl(r.exch_acc) / dbl(std::max<uint64_t>(1, r.exch_tried));
  w.round_trips = static_cast<int64_t>(r.total_round_trips());
  w.lookup = o.lookup; w.lookup_mb = o.lookup_mb; w.lookup_build_s = o.lookup_build_s;
  w.rescore_s = o.rescore_s; w.f_exact = o.f_exact; w.eff_lin = o.eff_lin; w.eff_rss = o.eff_rss;
  char note[256];
  std::snprintf(note, sizeof note, "T=[%.4g,%.4g];init_s=%.4g;calib_s=%.4g;tune_s=%.4g;finalize_s=%.4g;tune_phases=%d",
                r.t_min, r.t_max, r.times.init, r.times.calibrate, r.times.tune, r.times.finalize, r.tune_phases_run);
  w.note = note;
  return w;
}

void log_pt(const PtRun& o) {
  const PtResult& r = o.r;
  std::fprintf(stderr,
               "[csr_pt] R=%d threads=%d lookup=%s T=[%.3g,%.3g] best=%.9g feasible=%.0f%%  total=%.2fs (init %.2f calib %.2f tune %.2f search %.2f final %.2f)\n"
               "         %.3g attempts/s  local-acc=%.2f%%  exch-acc=%.2f%%  round-trips=%llu  drift=%.2e  exact-model F=%.9g (rescore %.2fs)\n",
               r.replicas, r.threads, o.lookup.c_str(), r.t_min, r.t_max, r.best_obj, 100 * r.feasible_rate, r.times.total,
               r.times.init, r.times.calibrate, r.times.tune, r.times.search, r.times.finalize,
               dbl(r.attempts) / std::max(1e-12, r.times.search), 100 * r.local_acc_rate(),
               100.0 * dbl(r.exch_acc) / dbl(std::max<uint64_t>(1, r.exch_tried)), (unsigned long long)r.total_round_trips(), r.max_drift,
               o.f_exact, o.rescore_s);
  std::fprintf(stderr, "         per-edge exchange acc:");
  for (size_t s = 0; s + 1 < r.temps.size(); ++s) std::fprintf(stderr, " %.2f", r.edge_rate(s));
  std::fprintf(stderr, "\n");
}

// ------------------------------------------------------------------------- bench
int run_bench(const Args& A) {
  std::string spec = A.str("instances", "5:8,9:18,16:40");
  std::vector<std::pair<int, int>> inst;
  {
    std::stringstream ss(spec);
    std::string it;
    while (std::getline(ss, it, ',')) {
      int s, m, used = 0;
      if (std::sscanf(it.c_str(), "%d:%d%n", &s, &m, &used) != 2 || static_cast<size_t>(used) != it.size()) throw std::invalid_argument("bad --instances entry '" + it + "'");
      if (s < 1 || s > kMaxSide) throw std::invalid_argument("n_side out of range in --instances");
      validate_turbine_count(static_cast<int64_t>(s) * s, m);
      inst.push_back({s, m});
    }
  }
  const std::string layout_dir = A.str("layout-dir", "results");
  const std::string diag = A.str("diag", "");
  const std::string lookup = A.str("lookup", "bsearch");
  const double budget = A.num("budget", 20000.0, 1e-6, 1e12);  // PT attempts per replica per node
  const uint64_t seed = static_cast<uint64_t>(A.integer("seed", 1, 0, 4000000000000000000LL));
  if (!A.has("no-header")) std::printf("%s\n", kHeader);

  for (auto [ns, M] : inst) {
    const int N = ns * ns;
    WakeConfig cfg = make_config(A, ns, 1e-3, 1e-3, M);
    WakeGraph G = build_wake_graph(cfg);
    RowCtx ctx = make_ctx(std::to_string(ns) + "x" + std::to_string(ns), ns, M, G);
    G.release_dropped();
    log_graph(G, ctx.tr, M);
    const ExactEvaluator EV(G.cfg);

    std::vector<double> W;
    if (N <= 256) W = to_dense(G.g);
    std::vector<int> best_layout;
    double best_val = std::numeric_limits<double>::infinity();
    auto consider = [&](const SolverResult& r) {
      if (!std::isnan(r.best_obj) && r.best_obj < best_val) { best_val = r.best_obj; best_layout = r.best_active; }
    };

    if (N <= A.integer("bb-max-n", 36)) {
      SolverResult r = solve_exact_bb(W, N, M, A.num("bb-time", 120.0), seed);
      std::fprintf(stderr, "[exact] N=%d M=%d obj=%.9g nodes=%llu %.2fs proved=%d\n", N, M, r.best_obj,
                   (unsigned long long)r.nodes, r.seconds, (int)r.proved_optimal);
      if (r.proved_optimal) ctx.exact_obj = r.best_obj;
      Row w;
      w.solver = "exact_bb"; w.param = r.proved_optimal ? "proved" : "timeout"; w.seed = seed;
      w.best = r.best_obj; w.feas = 1.0; w.total_s = r.seconds; w.search_s = r.seconds;
      w.note = "nodes=" + std::to_string(r.nodes) + ";tol=" + fnum(kBbTol, 3);
      emit_row(ctx, w);
      consider(r);
    }

    if (N <= 256 || A.has("force-sparse-sa")) {
      double lam_ref = 0.0;  // worst-case marginal gain of dropping one turbine
      for (int i = 0; i < N; ++i) {
        double s = 0;
        for (int64_t e = G.g.head[i]; e < G.g.head[i + 1]; ++e) s += G.g.w[e];
        lam_ref = std::max(lam_ref, s);
      }
      const int runs = static_cast<int>(A.integer("sa-runs", 20));
      const uint64_t steps = static_cast<uint64_t>(A.num("sa-steps-per-node", 4000.0) * N);
      for (double mult : {0.02, 0.1, 0.5, 1.0, 4.0}) {
        for (int variant = 0; variant < 2; ++variant) {
          if (variant == 0 && N > 256) continue;  // dense baseline only where it fits
          DenseSaResult r = variant == 0 ? solve_dense_sa(W, N, M, mult * lam_ref, runs, steps, seed + 17)
                                         : solve_sparse_sa(G.g, M, mult * lam_ref, runs, steps, seed + 17);
          char param[64];
          std::snprintf(param, sizeof param, "lambda_x%.2f", mult);
          Row w;
          w.solver = r.name; w.param = param; w.seed = seed + 17;
          w.best = r.best_obj; w.feas = r.final_feasible_rate; w.total_s = w.search_s = r.seconds;
          w.att_ps = dbl(r.attempts) / r.seconds;
          if (!r.best_active.empty()) { const double t = now_sec(); w.f_exact = EV.layout_objective(G.xs, G.ys, r.best_active); w.rescore_s = now_sec() - t; fill_power(w, G, r.best_active); }
          char note[200];
          std::snprintf(note, sizeof note, "lambda=%.4g;feasible_time_frac=%.4f;mean_final_obj=%s;runs=%d;best_obj=best_feasible_visited", mult * lam_ref,
                        r.feasible_time_frac, fnum(r.mean_final_obj, 6).c_str(), runs);
          w.note = note;
          std::fprintf(stderr, "[%-9s] %-14s lambda=%-9.4g final-feasible=%3.0f%%  feas-time=%5.1f%%  best-feasible-visited=%s  %.2fs\n", r.name.c_str(), param,
                       mult * lam_ref, 100 * r.final_feasible_rate, 100 * r.feasible_time_frac, fnum(r.best_obj, 9).c_str(), r.seconds);
          emit_row(ctx, w);
          consider(r);
        }
      }
    }

    {
      PtParams P = pt_params(A, static_cast<uint64_t>(budget * N), 16);
      PtRun o = run_pt(G, EV, M, P, lookup);
      log_pt(o);
      write_diag(diag, ctx.instance, o.r);
      emit_row(ctx, pt_row(o, P.seed));
      std::fprintf(stderr, "[trunc] F_stored=%.9g  F_exact=%.9g  actual error=%.3g  (a-priori top-K bound %.3g + tail %.3g)\n", o.r.best_obj,
                   o.f_exact, o.f_exact - o.r.best_obj, ctx.tr.topk_bound, ctx.tr.tail_term);
      consider(o.r);
    }

    if (!best_layout.empty() && !layout_dir.empty()) save_layout(layout_dir + "/layout_" + ctx.instance + ".csv", G, best_layout);
    std::fprintf(stderr, "\n");
  }
  return 0;
}

// ------------------------------------------------------------------------ stress
int run_stress(const Args& A) {
  const int ns = static_cast<int>(A.integer("n-side", 224, 1, kMaxSide));
  if (ns < 1 || ns > kMaxSide) throw std::invalid_argument("--n-side out of range");
  const int N = ns * ns;
  const int M = static_cast<int>(A.integer("turbines", 2500));
  validate_turbine_count(N, M);
  const std::string lookup = A.str("lookup", "hash");
  WakeConfig cfg = make_config(A, ns, 0.005, 0.25, M);
  WakeGraph G = build_wake_graph(cfg);
  RowCtx ctx = make_ctx("stress_" + std::to_string(ns) + "x" + std::to_string(ns), ns, M, G);
  G.release_dropped();  // top-K report computed; free the dropped-weight storage before searching
  log_graph(G, ctx.tr, M);
  if (!A.has("no-header")) std::printf("%s\n", kHeader);
  const ExactEvaluator EV(G.cfg);

  PtParams P = pt_params(A, static_cast<uint64_t>(A.num("budget", 300.0, 1e-6, 1e12) * N), 16);
  P.check_every = static_cast<uint64_t>(A.integer("assert-every", 100000, 1, 4000000000000000000LL));
  PtRun o = run_pt(G, EV, M, P, lookup);
  log_pt(o);
  write_diag(A.str("diag", ""), ctx.instance, o.r);
  std::fprintf(stderr, "[stress] peak RSS %.1f MB  (CSR %.1f + lookup %.1f + replicas %.1f MB; dense QUBO would be %.0f MB)\n", peak_rss_mb(), ctx.csr_mb,
               o.lookup_mb, mb(o.r.replica_bytes), ctx.dense_mb);
  Rng rr(12345);
  std::vector<int> perm(N);
  std::iota(perm.begin(), perm.end(), 0);
  for (int i = N - 1; i > 0; --i) std::swap(perm[i], perm[rr.below(i + 1)]);
  const double f_rand = objective_full(G.g, std::vector<int>(perm.begin(), perm.begin() + M));
  std::fprintf(stderr, "[stress] random layout F=%.6g -> PT best F=%.6g | exact-model F=%.6g (actual truncation error %.3g, a-priori top-K %.3g + tail %.3g)\n",
               f_rand, o.r.best_obj, o.f_exact, o.f_exact - o.r.best_obj, ctx.tr.topk_bound, ctx.tr.tail_term);
  Row w = pt_row(o, P.seed);
  w.note += ";random_layout_obj=" + fnum(f_rand, 6) + ";replica_mb=" + fnum(mb(o.r.replica_bytes), 5);
  emit_row(ctx, w);
  return 0;
}

// ---------------------------------------------------------------------- multiseed
struct Stats {
  double best = kNaN, mean = kNaN, median = kNaN, sd = kNaN, worst = kNaN;
  int n = 0;
};
Stats summarize(std::vector<double> v) {
  v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return std::isnan(x); }), v.end());
  Stats s;
  s.n = static_cast<int>(v.size());
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  s.best = v.front(); s.worst = v.back();
  s.median = v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
  double m = 0;
  for (double x : v) m += x;
  m /= dbl(v.size());
  s.mean = m;
  double ss = 0;
  for (double x : v) ss += (x - m) * (x - m);
  s.sd = v.size() > 1 ? std::sqrt(ss / dbl(v.size() - 1)) : 0.0;
  return s;
}

// Welch two-sample comparison (normal approximation of the t tail; fine for n >= ~20) and a
// percentile-bootstrap 95% CI of mean(a) - mean(b).
struct Compare { double diff = kNaN, se = kNaN, p = kNaN, lo = kNaN, hi = kNaN; };
Compare compare_means(std::vector<double> a, std::vector<double> b, uint64_t seed) {
  auto clean = [](std::vector<double>& v) { v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return std::isnan(x); }), v.end()); };
  clean(a); clean(b);
  Compare c;
  if (a.size() < 2 || b.size() < 2) return c;
  const Stats sa = summarize(a), sb = summarize(b);
  c.diff = sa.mean - sb.mean;
  c.se = std::sqrt(sa.sd * sa.sd / dbl(a.size()) + sb.sd * sb.sd / dbl(b.size()));
  c.p = c.se > 0 ? std::erfc(std::fabs(c.diff / c.se) / std::sqrt(2.0)) : 1.0;
  Rng rng(seed);
  std::vector<double> d(4000);
  for (auto& x : d) {
    double ma = 0, mb = 0;
    for (size_t i = 0; i < a.size(); ++i) ma += a[rng.below(static_cast<uint32_t>(a.size()))];
    for (size_t i = 0; i < b.size(); ++i) mb += b[rng.below(static_cast<uint32_t>(b.size()))];
    x = ma / dbl(a.size()) - mb / dbl(b.size());
  }
  std::sort(d.begin(), d.end());
  c.lo = d[static_cast<size_t>(0.025 * dbl(d.size()))];
  c.hi = d[static_cast<size_t>(0.975 * dbl(d.size()))];
  return c;
}

double lam_ref_of(const CsrGraph& g) {  // worst-case marginal gain of dropping one turbine
  double lam = 0.0;
  for (int i = 0; i < g.n; ++i) {
    double s = 0;
    for (int64_t e = g.head[i]; e < g.head[i + 1]; ++e) s += g.w[e];
    lam = std::max(lam, s);
  }
  return lam;
}

// One sparse-SA run whose step count is set from a per-call speed pilot so that its wall-clock
// matches `seconds` (the PT run of the SAME seed).  Setup cost is inside both timings.
DenseSaResult sa_matched(const CsrGraph& g, int M, double lambda, double seconds, uint64_t seed, uint64_t& steps_out) {
  const double t = now_sec();
  (void)solve_sparse_sa(g, M, lambda, 1, 100000, seed);
  const double rate = 100000.0 / std::max(1e-9, now_sec() - t);
  steps_out = static_cast<uint64_t>(std::max(1000.0, rate * seconds));
  return solve_sparse_sa(g, M, lambda, 1, steps_out, seed + 1000);
}

struct MsInst {
  int ns = 0, M = 0;
  WakeGraph G;
  RowCtx ctx;
  std::unique_ptr<ExactEvaluator> EV;
};
MsInst make_ms_inst(const Args& A, const std::string& tag, int ns, int M) {
  validate_turbine_count(static_cast<int64_t>(ns) * ns, M);
  MsInst I;
  I.ns = ns; I.M = M;
  I.G = build_wake_graph(make_config(A, ns, 1e-3, 1e-3, M));
  I.ctx = make_ctx(tag + "_" + std::to_string(ns) + "x" + std::to_string(ns), ns, M, I.G);
  I.G.release_dropped();
  I.EV = std::make_unique<ExactEvaluator>(I.G.cfg);
  return I;
}
std::vector<double> parse_list(const std::string& s) {
  std::vector<double> v;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ',')) {
    size_t pos = 0;
    double x = std::stod(t, &pos);
    if (pos != t.size() || !std::isfinite(x)) throw std::invalid_argument("bad list entry '" + t + "'");
    v.push_back(x);
  }
  if (v.empty()) throw std::invalid_argument("empty list");
  return v;
}

// Protocol (all hyper-parameters chosen BEFORE the evaluation seeds are touched):
//   1. TUNING on a different instance (--tune-n-side/--tune-turbines) and different seeds
//      (base 900000): pick PT `rounds` from --pt-rounds-grid and the SA penalty multiplier from
//      --sa-lambda-mults, each by lowest mean objective (SA settings with any infeasible run lose).
//   2. EVALUATION on the target instance with --seeds fresh seeds; for EVERY seed SA's step
//      count is set so its wall-clock matches that seed's PT run.
//   3. Welch test + bootstrap CI of mean(SA) - mean(PT), and the achieved SA/PT time ratio.
int run_multiseed(const Args& A) {
  const int ns = static_cast<int>(A.integer("n-side", 24, 1, kMaxSide));
  const int N = ns * ns;
  const int M = static_cast<int>(A.integer("turbines", std::max(2, N / 5), 1, 2147483647LL));
  const int seeds = static_cast<int>(A.integer("seeds", 30, 1, 1000000));
  const int tseeds = static_cast<int>(A.integer("tune-seeds", 6, 1, 1000000));
  const int tns = static_cast<int>(A.integer("tune-n-side", std::max(4, ns - 2), 1, kMaxSide));
  const int tM = static_cast<int>(A.integer("tune-turbines", std::max(2, static_cast<int>(std::lround(dbl(M) * dbl(tns * tns) / dbl(N)))), 1, 2147483647LL));
  if (tns == ns && A.integer("tune-turbines", M) == M) throw std::invalid_argument("tuning instance must differ from the evaluation instance");
  const uint64_t seed0 = static_cast<uint64_t>(A.integer("seed", 1, 0, 4000000000000000000LL));
  const uint64_t tune_base = 900000;
  const std::string lookup = A.str("lookup", "bsearch");
  const double budget = A.num("budget", 2000.0, 1e-6, 1e12);
  std::vector<int> rgrid;
  for (double x : parse_list(A.str("pt-rounds-grid", "400,1600,4000"))) rgrid.push_back(static_cast<int>(x));
  const std::vector<double> mults = parse_list(A.str("sa-lambda-mults", "0.02,0.05,0.1,0.2"));

  MsInst T = make_ms_inst(A, "tune", tns, tM);
  MsInst E = make_ms_inst(A, "ms", ns, M);
  log_graph(E.G, E.ctx.tr, M);
  if (!A.has("no-header")) std::printf("%s\n", kHeader);

  // ---- 1. tuning
  int best_rounds = rgrid[0];
  double best_pt_mean = std::numeric_limits<double>::infinity(), tune_pt_time = 0;
  std::fprintf(stderr, "\n[tune] instance %s (M=%d), %d seeds each\n", T.ctx.instance.c_str(), tM, tseeds);
  for (int r : rgrid) {
    std::vector<double> o, t;
    for (int s = 0; s < tseeds; ++s) {
      PtParams P = pt_params(A, static_cast<uint64_t>(budget * dbl(tns * tns)), 16);
      P.seed = tune_base + static_cast<uint64_t>(s); P.rounds = r;
      PtRun run = run_pt(T.G, *T.EV, tM, P, lookup);
      emit_row(T.ctx, pt_row(run, P.seed, "_tune_rounds" + std::to_string(r)));
      o.push_back(run.r.best_obj); t.push_back(run.r.times.total);
    }
    const Stats so = summarize(o), st = summarize(t);
    std::fprintf(stderr, "[tune] PT rounds=%-6d mean obj %.5f (sd %.4f)  mean time %.2fs\n", r, so.mean, so.sd, st.mean);
    if (so.mean < best_pt_mean) { best_pt_mean = so.mean; best_rounds = r; tune_pt_time = st.mean; }
  }
  double best_mult = mults[0], best_sa_mean = std::numeric_limits<double>::infinity();
  const double tlam = lam_ref_of(T.G.g);
  for (double mult : mults) {
    std::vector<double> o;
    int fails = 0;
    for (int s = 0; s < tseeds; ++s) {
      uint64_t steps = 0;
      DenseSaResult r = sa_matched(T.G.g, tM, mult * tlam, tune_pt_time, tune_base + static_cast<uint64_t>(s), steps);
      Row w;
      w.solver = "sparse_sa"; w.param = "lambda_x" + fnum(mult, 3) + "_tune"; w.seed = tune_base + static_cast<uint64_t>(s) + 1000;
      w.best = r.best_obj; w.feas = r.final_feasible_rate; w.total_s = w.search_s = r.seconds;
      w.note = "steps=" + std::to_string(steps);
      emit_row(T.ctx, w);
      if (std::isnan(r.best_obj)) ++fails; else o.push_back(r.best_obj);
    }
    const Stats so = summarize(o);
    const double score = fails ? std::numeric_limits<double>::infinity() : so.mean;
    std::fprintf(stderr, "[tune] SA lambda=%.3f*lam_ref  mean obj %s  infeasible runs %d/%d\n", mult, fails ? "n/a" : fnum(so.mean, 5).c_str(), fails, tseeds);
    if (score < best_sa_mean) { best_sa_mean = score; best_mult = mult; }
  }
  std::fprintf(stderr, "[tune] -> chosen: PT rounds=%d, SA lambda=%.3f*lam_ref (matched time on tuning instance %.2fs)\n\n", best_rounds, best_mult, tune_pt_time);

  // ---- 2. evaluation
  const double elam = lam_ref_of(E.G.g);
  std::vector<double> pt_obj, sa_obj, pt_s, sa_s;
  int sa_fail = 0;
  for (int si = 0; si < seeds; ++si) {
    const uint64_t seed = seed0 + static_cast<uint64_t>(si);
    PtParams P = pt_params(A, static_cast<uint64_t>(budget * dbl(N)), 16);
    P.seed = seed; P.rounds = best_rounds;
    PtRun o = run_pt(E.G, *E.EV, M, P, lookup);
    emit_row(E.ctx, pt_row(o, seed));
    write_diag(A.str("diag", ""), E.ctx.instance + "_seed" + std::to_string(seed), o.r);
    uint64_t steps = 0;
    DenseSaResult r = sa_matched(E.G.g, M, best_mult * elam, o.r.times.total, seed, steps);
    Row s;
    s.solver = "sparse_sa"; s.param = "lambda_x" + fnum(best_mult, 3); s.seed = seed + 1000;
    s.best = r.best_obj; s.feas = r.final_feasible_rate; s.total_s = s.search_s = r.seconds; s.att_ps = dbl(r.attempts) / r.seconds;
    if (!r.best_active.empty()) { const double t = now_sec(); s.f_exact = E.EV->layout_objective(E.G.xs, E.G.ys, r.best_active); s.rescore_s = now_sec() - t; fill_power(s, E.G, r.best_active); }
    s.note = "steps=" + std::to_string(steps) + ";matched_to_pt_s=" + fnum(o.r.times.total, 4);
    emit_row(E.ctx, s);
    pt_obj.push_back(o.r.best_obj); pt_s.push_back(o.r.times.total);
    sa_obj.push_back(r.best_obj); sa_s.push_back(r.seconds);
    if (std::isnan(r.best_obj)) ++sa_fail;
  }

  // ---- 3. statistics
  const Stats p = summarize(pt_obj), q = summarize(sa_obj);
  const Compare c = compare_means(sa_obj, pt_obj, 12345);
  int wins = 0, ties = 0;
  for (size_t i = 0; i < pt_obj.size(); ++i) if (!std::isnan(sa_obj[i])) { wins += sa_obj[i] < pt_obj[i] - 1e-9; ties += std::fabs(sa_obj[i] - pt_obj[i]) <= 1e-9; }
  std::fprintf(stderr, "[multiseed] %s  N=%d M=%d  %d evaluation seeds (objective on the stored graph; lower is better)\n", E.ctx.instance.c_str(), N, M, seeds);
  std::fprintf(stderr, "%-26s %5s %10s %10s %10s %9s %10s %9s\n", "solver", "n", "best", "mean", "median", "sd", "worst", "mean_s");
  std::fprintf(stderr, "%-26s %5d %10.5f %10.5f %10.5f %9.5f %10.5f %9.3f\n", ("csr_pt rounds=" + std::to_string(best_rounds)).c_str(), p.n, p.best, p.mean, p.median, p.sd, p.worst, summarize(pt_s).mean);
  std::fprintf(stderr, "%-26s %5d %10.5f %10.5f %10.5f %9.5f %10.5f %9.3f\n", ("sparse_sa lam=" + fnum(best_mult, 3)).c_str(), q.n, q.best, q.mean, q.median, q.sd, q.worst, summarize(sa_s).mean);
  std::fprintf(stderr, "[multiseed] SA time / PT time = %.3f (per-seed matched);  SA infeasible runs: %d\n", summarize(sa_s).mean / summarize(pt_s).mean, sa_fail);
  std::fprintf(stderr, "[multiseed] mean(SA) - mean(PT) = %+.5f   Welch p = %.3f   bootstrap 95%% CI [%+.5f, %+.5f]   SA better in %d/%d seed pairs (%d ties)\n",
               c.diff, c.p, c.lo, c.hi, wins, seeds, ties);
  return 0;
}

// -------------------------------------------------------------------------- truncsweep
// (1) For each epsilon: build, certify (top-K + tail), optimise, re-score exactly; report the
//     certified bound against the ACTUAL error F_exact - F_stored of the optimised layouts and
//     the memory/time price of a smaller epsilon.
// (2) --eta-list: smallest epsilon on a halving ladder whose certificate B_K + K*tau <= eta
//     (no solver involved), with the graph size it costs.
int run_truncsweep(const Args& A) {
  const int ns = static_cast<int>(A.integer("n-side", 40, 1, kMaxSide));
  const int N = ns * ns;
  const int M = static_cast<int>(A.integer("turbines", std::max(2, N / 8), 1, 2147483647LL));
  validate_turbine_count(N, M);
  const int seeds = static_cast<int>(A.integer("seeds", 2, 1, 1000000));
  const double budget = A.num("budget", 1500.0, 1e-6, 1e12);
  const double tail = A.num("tail-frac", 1e-2, -1e300, 1e300);
  const std::vector<double> eps_list = parse_list(A.str("eps-list", "0.04,0.02,0.01,0.005,0.0025,0.00125,0.0005"));
  if (!A.has("no-header")) std::printf("%s\n", kHeader);
  std::fprintf(stderr, "[truncsweep] N=%d M=%d K=%llu  tail_frac=%g  %d seeds, budget %g/node\n", N, M, (unsigned long long)M * (M - 1) / 2, tail, seeds, budget);
  std::fprintf(stderr, "%9s %10s %9s %8s %12s %12s %12s %12s %9s %9s\n", "eps", "edges", "CSR_MB", "build_s", "bound(topK+K*tau)", "F_stored", "F_exact", "actual_err", "err/F %", "bound/err");
  for (double eps : A.has("no-sweep") ? std::vector<double>{} : eps_list) {
    WakeConfig cfg = make_config(A, ns, eps, tail, M);
    WakeGraph G = build_wake_graph(cfg);
    RowCtx ctx = make_ctx("trunc_" + std::to_string(ns) + "x" + std::to_string(ns), ns, M, G);
    G.release_dropped();
    const ExactEvaluator EV(G.cfg);
    std::vector<double> fs, fe;
    for (int s = 0; s < seeds; ++s) {
      PtParams P = pt_params(A, static_cast<uint64_t>(budget * dbl(N)), 16);
      P.seed = static_cast<uint64_t>(A.integer("seed", 1, 0, 4000000000000000000LL)) + static_cast<uint64_t>(s);
      P.rounds = static_cast<int>(A.integer("rounds", 4000, 1, 100000000));
      PtRun o = run_pt(G, EV, M, P, "bsearch");
      emit_row(ctx, pt_row(o, P.seed));
      fs.push_back(o.r.best_obj); fe.push_back(o.f_exact);
    }
    const double b = ctx.tr.topk_bound + ctx.tr.tail_term;
    const double mfs = summarize(fs).mean, mfe = summarize(fe).mean;
    std::fprintf(stderr, "%9.5g %10llu %9.3f %8.2f %12.4f %12.5f %12.5f %12.5f %9.3f %9.1f\n", eps, (unsigned long long)G.kept_undirected, ctx.csr_mb, G.build_seconds, b, mfs, mfe,
                 mfe - mfs, 100.0 * (mfe - mfs) / mfe, (mfe - mfs) > 1e-12 ? b / (mfe - mfs) : kNaN);
  }
  if (A.has("eta-list")) {
    const double max_edges = A.num("max-edges", 3e7, 1, 1e12);
    std::fprintf(stderr, "\n[eta] smallest eps on a halving ladder with certified bound <= eta  (no solver; M=%d)\n%10s %10s %10s %10s %12s %9s %8s\n", M, "eta", "eps*", "edges", "density%", "bound", "CSR_MB", "build_s");
    for (double eta : parse_list(A.str("eta-list", ""))) {
      double eps = A.num("eps-start", 0.04, 1e-12, 1e3);
      bool ok = false;
      for (int it = 0; it < 40 && !ok; ++it, eps *= 0.5) {
        WakeGraph G = build_wake_graph(make_config(A, ns, eps, tail, M));
        const TruncationReport tr = G.truncation(M);
        const double b = tr.topk_bound + tr.tail_term;
        const bool over = dbl(G.kept_undirected) > max_edges;
        if (b <= eta || over || it == 39) {
          std::fprintf(stderr, "%10.4g %10.4g %10llu %10.2f %12.5g %9.2f %8.2f %s\n", eta, eps, (unsigned long long)G.kept_undirected, 100.0 * G.edge_density, b, mb(G.g.bytes()), G.build_seconds,
                       b <= eta ? "" : (over ? "(stopped: edge cap)" : "(not reached)"));
          ok = true;
        }
      }
    }
  }
  return 0;
}

// ------------------------------------------------------------------------ proxycheck
std::vector<double> ranks_of(const std::vector<double>& v) {
  std::vector<size_t> idx(v.size());
  std::iota(idx.begin(), idx.end(), size_t{0});
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return v[a] < v[b]; });
  std::vector<double> r(v.size());
  for (size_t i = 0; i < idx.size();) {
    size_t j = i;
    while (j + 1 < idx.size() && v[idx[j + 1]] == v[idx[i]]) ++j;
    for (size_t q = i; q <= j; ++q) r[idx[q]] = 0.5 * dbl(i + j);
    i = j + 1;
  }
  return r;
}
double pearson(const std::vector<double>& a, const std::vector<double>& b) {
  const double n = dbl(a.size());
  double ma = 0, mb = 0;
  for (size_t i = 0; i < a.size(); ++i) { ma += a[i]; mb += b[i]; }
  ma /= n; mb /= n;
  double sab = 0, saa = 0, sbb = 0;
  for (size_t i = 0; i < a.size(); ++i) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) * (a[i] - ma); sbb += (b[i] - mb) * (b[i] - mb); }
  return sab / std::sqrt(saa * sbb);
}
double spearman(const std::vector<double>& a, const std::vector<double>& b) { return pearson(ranks_of(a), ranks_of(b)); }

// Simulated annealing directly on the NONLINEAR model (O(M^2 D) per evaluation): a slow reference
// that is only practical on small instances.
std::vector<int> nonlinear_sa(const WakeGraph& G, const PowerEvaluator& PE, int M, bool rss, uint64_t steps, uint64_t seed, double& best_eff) {
  const int n = G.g.n;
  Rng rng(seed);
  std::vector<int> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  for (int i = n - 1; i > 0; --i) std::swap(perm[i], perm[rng.below(i + 1)]);
  auto eff = [&]() {
    const PowerReport r = PE.evaluate(G.xs, G.ys, std::vector<int>(perm.begin(), perm.begin() + M));
    return rss ? r.eff_rss : r.eff_lin;
  };
  double cur = eff();
  best_eff = cur;
  std::vector<int> best(perm.begin(), perm.begin() + M);
  const double T0 = 4e-3, T1 = 1e-5, cool = std::pow(T1 / T0, 1.0 / dbl(std::max<uint64_t>(1, steps)));
  double T = T0;
  for (uint64_t st = 0; st < steps; ++st, T *= cool) {
    const int i = static_cast<int>(rng.below(static_cast<uint32_t>(M))), j = M + static_cast<int>(rng.below(static_cast<uint32_t>(n - M)));
    std::swap(perm[i], perm[j]);
    const double e = eff();
    const double d = cur - e;  // we MINIMISE (1 - eff)
    if (d <= 0.0 || rng.uniform() < std::exp(-d / T)) {
      cur = e;
      if (cur > best_eff) { best_eff = cur; best.assign(perm.begin(), perm.begin() + M); }
    } else {
      std::swap(perm[i], perm[j]);
    }
  }
  return best;
}

// A: how well do the two quadratic surrogates RANK layouts under the nonlinear power model?
// B: does optimising the cubic power-loss surrogate give better nonlinear power than the speed proxy?
// C: (--nl-steps > 0) reference SA directly on the nonlinear model.
int run_proxycheck(const Args& A) {
  const int ns = static_cast<int>(A.integer("n-side", 16, 1, kMaxSide));
  const int N = ns * ns;
  const int M = static_cast<int>(A.integer("turbines", std::max(2, N * 5 / 32), 1, 2147483647LL));
  validate_turbine_count(N, M);
  const int nl = static_cast<int>(A.integer("layouts", 600, 20, 1000000));
  const int seeds = static_cast<int>(A.integer("seeds", 10, 2, 1000000));
  const double sa_seconds = A.num("sa-seconds", 1.0, 1e-3, 1e6);
  const uint64_t nl_steps = static_cast<uint64_t>(A.integer("nl-steps", 0, 0, 1000000000000LL));
  WakeConfig cs = make_config(A, ns, 1e-3, 1e-3, M), cp = cs;
  cs.objective = Objective::SpeedLoss;
  cp.objective = Objective::CubicPowerLoss;
  WakeGraph Gs = build_wake_graph(cs), Gp = build_wake_graph(cp);
  Gs.release_dropped(); Gp.release_dropped();
  const PowerEvaluator PE(Gs.cfg, g_power);
  std::fprintf(stderr, "[proxycheck] N=%d M=%d  power curve %.1f/%.1f/%.1f m/s, Ct %s\n", N, M, g_power.cut_in, g_power.rated, g_power.cut_out,
               g_power.ct_curve.empty() ? "constant" : "curve");

  // ---- A: layout ensemble spanning random -> near-optimal (annealed at a ladder of temperatures)
  CsrEdgeLookup Hs(Gs.g);
  std::vector<double> Fs, Fp, Ll, Lr;
  PtParams P0;
  for (int l = 0; l < nl; ++l) {
    Replica R;
    replica_init(R, Gs.g, M, Rng::stream(777, l));
    const double T = 2e-3 * std::pow(0.4 / 2e-3, dbl(l) / dbl(nl - 1));
    replica_run(R, Gs.g, Hs, M, T, 30000, P0);
    const std::vector<int> act(R.list.begin(), R.list.begin() + M);
    Fs.push_back(objective_full(Gs.g, act));
    Fp.push_back(objective_full(Gp.g, act));
    const PowerReport r = PE.evaluate(Gs.xs, Gs.ys, act);
    Ll.push_back(1.0 - r.eff_lin);
    Lr.push_back(1.0 - r.eff_rss);
  }
  auto quartile = [&](const std::vector<double>& key) {  // indices of the best 25% by `key`
    std::vector<size_t> idx(key.size());
    std::iota(idx.begin(), idx.end(), size_t{0});
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return key[a] < key[b]; });
    idx.resize(idx.size() / 4);
    return idx;
  };
  auto sub = [](const std::vector<double>& v, const std::vector<size_t>& idx) { std::vector<double> o; for (size_t i : idx) o.push_back(v[i]); return o; };
  const auto top = quartile(Fs);
  std::fprintf(stderr, "\n[A] Spearman rank correlation between surrogate objective and nonlinear power LOSS (1 - efficiency), %d layouts\n", nl);
  std::fprintf(stderr, "%-34s %14s %14s\n", "", "vs linear-sup.", "vs RSS-sup.");
  std::fprintf(stderr, "%-34s %14.4f %14.4f\n", "speed-loss surrogate, all layouts", spearman(Fs, Ll), spearman(Fs, Lr));
  std::fprintf(stderr, "%-34s %14.4f %14.4f\n", "cubic power surrogate, all layouts", spearman(Fp, Ll), spearman(Fp, Lr));
  std::fprintf(stderr, "%-34s %14.4f %14.4f\n", "speed-loss, best quartile (by F)", spearman(sub(Fs, top), sub(Ll, top)), spearman(sub(Fs, top), sub(Lr, top)));
  std::fprintf(stderr, "%-34s %14.4f %14.4f\n", "cubic power, same layouts", spearman(sub(Fp, top), sub(Ll, top)), spearman(sub(Fp, top), sub(Lr, top)));
  std::fprintf(stderr, "    nonlinear power loss over the ensemble: min %.4f  max %.4f (linear), min %.4f  max %.4f (RSS)\n",
               summarize(Ll).best, summarize(Ll).worst, summarize(Lr).best, summarize(Lr).worst);

  // ---- B: optimise each surrogate with the same tuned sparse SA, evaluate on the nonlinear model
  std::vector<double> el[2], er[2];
  const char* names[2] = {"speed", "power"};
  for (int o = 0; o < 2; ++o) {
    const WakeGraph& G = o == 0 ? Gs : Gp;
    const double lam = A.num("sa-lambda-mult", 0.05, 1e-6, 1e6) * lam_ref_of(G.g);
    for (int s = 0; s < seeds; ++s) {
      uint64_t steps = 0;
      DenseSaResult r = sa_matched(G.g, M, lam, sa_seconds, 5000 + static_cast<uint64_t>(s), steps);
      if (r.best_active.empty()) continue;
      const PowerReport pr = PE.evaluate(G.xs, G.ys, r.best_active);
      el[o].push_back(pr.eff_lin);
      er[o].push_back(pr.eff_rss);
    }
  }
  std::fprintf(stderr, "\n[B] nonlinear efficiency of layouts optimised for each surrogate (sparse SA, %.1fs each, %d seeds; higher = better)\n", sa_seconds, seeds);
  for (int o = 0; o < 2; ++o) {
    const Stats a = summarize(el[o]), b = summarize(er[o]);
    std::fprintf(stderr, "  optimised for %-6s: linear eff %.5f (sd %.5f, best %.5f)   RSS eff %.5f (sd %.5f, best %.5f)\n", names[o], a.mean, a.sd, a.worst, b.mean, b.sd, b.worst);
  }
  {
    std::vector<double> a = er[1], b = er[0];
    for (auto& x : a) x = -x;
    for (auto& x : b) x = -x;  // compare_means(power, speed) of (-eff) -> negative diff means power-optimised is better
    const Compare cr = compare_means(a, b, 99);
    std::vector<double> a2 = el[1], b2 = el[0];
    for (auto& x : a2) x = -x;
    for (auto& x : b2) x = -x;
    const Compare cl = compare_means(a2, b2, 98);
    std::fprintf(stderr, "  mean eff(power-opt) - mean eff(speed-opt):  RSS %+.5f (Welch p %.3f, 95%% CI [%+.5f, %+.5f])   linear %+.5f (p %.3f)\n", -cr.diff, cr.p, -cr.hi, -cr.lo, -cl.diff, cl.p);
  }
  Rng rr(4242);
  std::vector<double> rnd;
  for (int s = 0; s < 200; ++s) {
    std::vector<int> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    for (int i = N - 1; i > 0; --i) std::swap(perm[i], perm[rr.below(i + 1)]);
    rnd.push_back(PE.evaluate(Gs.xs, Gs.ys, std::vector<int>(perm.begin(), perm.begin() + M)).eff_rss);
  }
  std::fprintf(stderr, "  random layouts: RSS eff %.5f (sd %.5f)\n", summarize(rnd).mean, summarize(rnd).sd);

  // ---- C: reference SA on the nonlinear model
  if (nl_steps > 0) {
    std::vector<double> best;
    for (int s = 0; s < static_cast<int>(A.integer("nl-seeds", 3, 1, 1000)); ++s) {
      double e = 0;
      const double t = now_sec();
      (void)nonlinear_sa(Gs, PE, M, true, nl_steps, 321 + static_cast<uint64_t>(s), e);
      best.push_back(e);
      std::fprintf(stderr, "[C] nonlinear SA (RSS) seed %d: eff %.5f  (%.1fs, %llu steps)\n", s, e, now_sec() - t, (unsigned long long)nl_steps);
    }
    const Stats b = summarize(best);
    std::fprintf(stderr, "[C] nonlinear-SA best RSS eff %.5f, mean %.5f   vs surrogate-optimised best: speed %.5f, power %.5f\n", b.worst, b.mean, summarize(er[0]).worst, summarize(er[1]).worst);
  }
  return 0;
}

// ------------------------------------------------------------------------------ paper
// Reproduction of the published Windfarm A/B benchmark (arXiv:2512.17582, Table 5).
//  * M == N (A 4x4, B 7x7): a single feasible layout -> pure check of the objective construction.
//  * otherwise: exact B&B (time-limited), PT and time-matched sparse SA over many seeds, reporting
//    how often each reaches the published Gurobi value and whether any seed EXCEEDS it.
int run_paper(const Args& A) {
  const char farm = A.str("farm", "A")[0];
  const int L = static_cast<int>(A.integer("L", 7, 2, 400));
  PaperInstance I = paper_instance(farm, L);
  if (A.has("jensen-deficit")) I.kernel.code_deficit = false;
  if (A.has("cone-deg")) I.kernel.cone_half_deg = A.num("cone-deg", 15.0, 0.1, 89.0);
  if (A.has("M")) { I.M = static_cast<int>(A.integer("M", I.M, 1, 1000000)); I.published = kNaN; }  // diagnostic override
  double diag = 0.0;
  WakeGraph G = build_paper_graph(I, &diag);
  const int N = L * L, M = I.M;
  std::fprintf(stderr, "[paper] %s  N=%d M=%d side=%.0f m pitch=%.2f m  free power/turbine %.4f  edges=%llu (%.1f%% of pairs)  published=%s\n", I.name.c_str(), N, M, I.side, I.side / L, diag,
               (unsigned long long)G.kept_undirected, 100.0 * G.edge_density, std::isnan(I.published) ? "n/a" : fnum(I.published, 6).c_str());
  if (M == N) {
    std::vector<int> all(N);
    std::iota(all.begin(), all.end(), 0);
    const double p = dbl(M) * diag - objective_full(G.g, all);
    std::fprintf(stderr, "[paper] only ONE feasible layout (all %d sites). power = %.4f   published = %s   -> %s\n", N, p, fnum(I.published, 6).c_str(),
                 std::fabs(p - I.published) < 0.5 ? "MATCH (|diff| < 0.5)" : "MISMATCH");
    return std::fabs(p - I.published) < 0.5 ? 0 : 1;
  }
  validate_turbine_count(N, M);
  RowCtx ctx = make_ctx(I.name, L, M, G);
  ctx.cfg = G.cfg;
  if (!A.has("no-header")) std::printf("%s\n", kHeader);
  const int seeds = static_cast<int>(A.integer("seeds", 30, 1, 1000000));
  const uint64_t seed0 = static_cast<uint64_t>(A.integer("seed", 1, 0, 4000000000000000000LL));
  const double budget = A.num("budget", 20000.0, 1e-6, 1e12);
  const double tol = 0.5;  // published values are integers
  auto pw = [&](double f) { return dbl(M) * diag - f; };
  auto note = [&](double f) { return "power=" + fnum(pw(f), 10) + ";published=" + fnum(I.published, 8); };
  std::vector<double> pt_p, pt_s;
  std::map<std::string, std::vector<double>> sa_p;
  std::vector<double> mults;
  for (double x : parse_list(A.str("sa-lambda-mults", "0.05,0.2,1.0"))) mults.push_back(x);
  double best_seen = -1e300;
  std::vector<int> best_layout;
  auto track = [&](const SolverResult& r) { if (!r.best_active.empty() && pw(r.best_obj) > best_seen) { best_seen = pw(r.best_obj); best_layout = r.best_active; } };

  if (N <= A.integer("bb-max-n", 100, 0, 100000)) {
    const std::vector<double> Wd = to_dense(G.g);
    SolverResult r = solve_exact_bb(Wd, N, M, A.num("bb-time", 60.0, 0.0, 1e6), seed0);
    std::fprintf(stderr, "[exact B&B] best power %.4f  nodes=%llu  %.1fs  %s\n", pw(r.best_obj), (unsigned long long)r.nodes, r.seconds,
                 r.proved_optimal ? "PROVED OPTIMAL" : "time limit (not proved)");
    Row w;
    w.solver = "exact_bb"; w.param = r.proved_optimal ? "proved" : "timeout"; w.seed = seed0;
    w.best = r.best_obj; w.feas = 1.0; w.total_s = w.search_s = r.seconds; w.note = note(r.best_obj) + ";nodes=" + std::to_string(r.nodes);
    emit_row(ctx, w);
    track(r);
  }
  const double lam_ref = lam_ref_of(G.g);
  CsrEdgeLookup H(G.g);
  for (int si = 0; si < seeds; ++si) {
    const uint64_t seed = seed0 + static_cast<uint64_t>(si);
    PtParams P = pt_params(A, static_cast<uint64_t>(budget * dbl(N)), 16);
    P.seed = seed;
    PtRun o;
    o.lookup = "bsearch";
    o.r = solve_pt_csr(G.g, H, M, P);
    Row w = pt_row(o, seed);
    w.note += ";" + note(o.r.best_obj);
    emit_row(ctx, w);
    pt_p.push_back(pw(o.r.best_obj)); pt_s.push_back(o.r.times.total);
    track(o.r);
    for (double mult : mults) {
      uint64_t steps = 0;
      DenseSaResult r = sa_matched(G.g, M, mult * lam_ref, o.r.times.total, seed, steps);
      Row s;
      s.solver = "sparse_sa"; s.param = "lambda_x" + fnum(mult, 3); s.seed = seed + 1000;
      s.best = r.best_obj; s.feas = r.final_feasible_rate; s.total_s = s.search_s = r.seconds;
      s.note = "steps=" + std::to_string(steps) + ";" + (std::isnan(r.best_obj) ? std::string("infeasible") : note(r.best_obj));
      emit_row(ctx, s);
      sa_p[s.param].push_back(std::isnan(r.best_obj) ? kNaN : pw(r.best_obj));
      track(r);
    }
  }
  auto report = [&](const std::string& name, const std::vector<double>& v) {
    const Stats st = summarize(v);
    int hit = 0, over = 0;
    for (double x : v) if (!std::isnan(x)) { hit += x >= I.published - tol; over += x > I.published + tol; }
    std::fprintf(stderr, "%-22s n=%-3d best %10.3f  mean %10.3f  median %10.3f  sd %8.3f  worst %10.3f | reached published: %d/%d  exceeded: %d\n", name.c_str(), st.n, st.best == kNaN ? 0 : st.worst,
                 st.mean, st.median, st.sd, st.best, hit, st.n, over);
  };
  std::fprintf(stderr, "\n[paper] %s power (higher = better) over %d seeds, published Gurobi value %s\n", I.name.c_str(), seeds, fnum(I.published, 6).c_str());
  report("csr_pt", pt_p);
  for (auto& [k, v] : sa_p) report("sparse_sa:" + k, v);
  std::fprintf(stderr, "[paper] best power found by anything: %.4f   (published %s, diff %+.4f)\n", best_seen, fnum(I.published, 6).c_str(), best_seen - I.published);
  if (A.has("layout-out") && !best_layout.empty()) {
    std::ofstream lo(A.str("layout-out", ""));
    std::string bits(static_cast<size_t>(N), '0');
    for (int id : best_layout) bits[static_cast<size_t>(id)] = '1';
    lo << "farm,L,M,layout,power\n" << farm << ',' << L << ',' << M << ',' << bits << ',' << fnum(best_seen, 17) << '\n';
  }
  return 0;
}

// recomputes the power of the Python reference layouts (tests/reference_paper.csv)
int run_refcheck_paper(const char* path) {
  std::ifstream f(path);
  if (!f) { std::fprintf(stderr, "refcheck-paper: cannot open %s\n", path); return 2; }
  std::string line;
  std::getline(f, line);
  std::map<std::pair<char, int>, std::pair<WakeGraph, double>> cache;
  int n = 0, bad = 0;
  double worst = 0.0;
  while (std::getline(f, line)) {
    std::stringstream ss(line);
    std::string fs, ls, ms, lay, ps;
    if (!std::getline(ss, fs, ',') || !std::getline(ss, ls, ',') || !std::getline(ss, ms, ',') || !std::getline(ss, lay, ',') || !std::getline(ss, ps, ',')) continue;
    const char farm = fs[0];
    const int L = std::stoi(ls), M = std::stoi(ms);
    auto key = std::make_pair(farm, L);
    if (!cache.count(key)) {
      double d = 0;
      WakeGraph G = build_paper_graph(paper_instance(farm, L), &d);
      cache.emplace(key, std::make_pair(std::move(G), d));
    }
    auto& [G, diag] = cache.at(key);
    std::vector<int> act;
    for (size_t i = 0; i < lay.size(); ++i) if (lay[i] == '1') act.push_back(static_cast<int>(i));
    const double p = dbl(M) * diag - objective_full(G.g, act);
    const double ref = std::stod(ps), err = std::fabs(p - ref);
    worst = std::max(worst, err);
    ++n;
    if (err > 1e-6 || static_cast<int>(act.size()) != M) { if (++bad <= 5) std::fprintf(stderr, "  MISMATCH %c%d: C++ %.10f  python %.10f\n", farm, L, p, ref); }
  }
  std::fprintf(stderr, "[refcheck-paper] %d layouts, worst |C++ - python| = %.3g  -> %s\n", n, worst, bad || n == 0 ? "FAIL" : "PASS");
  return bad || n == 0 ? 1 : 0;
}

// ------------------------------------------------------------ independent kernel reference
// tests/reference_jensen.csv is produced by scripts/make_reference_jensen.py, which computes
// the rotor/wake overlap by NUMERICAL QUADRATURE (no circle-lens formula), independently of
// jensen_deficit().  columns: D,Ct,k,s,c,delta
int run_refcheck(const Args& A, const char* path) {
  (void)A;
  std::ifstream f(path);
  if (!f) { std::fprintf(stderr, "refcheck: cannot open %s\n", path); return 2; }
  std::string line;
  std::getline(f, line);  // header
  int n = 0, bad = 0;
  double worst = 0.0;
  while (std::getline(f, line)) {
    double D, Ct, k, s, c, ref;
    if (std::sscanf(line.c_str(), "%lf,%lf,%lf,%lf,%lf,%lf", &D, &Ct, &k, &s, &c, &ref) != 6) continue;
    const double v = jensen_deficit(s, c, D, Ct, k);
    const double err = std::fabs(v - ref);
    worst = std::max(worst, err);
    ++n;
    if (err > 2e-7 + 1e-6 * std::fabs(ref)) {
      if (++bad <= 5) std::fprintf(stderr, "  MISMATCH D=%g Ct=%g k=%g s=%g c=%g: C++=%.10g ref=%.10g\n", D, Ct, k, s, c, v, ref);
    }
  }
  std::fprintf(stderr, "[refcheck] %d cases, worst |C++ - quadrature| = %.3g  -> %s\n", n, worst, bad || n == 0 ? "FAIL" : "PASS");
  return (bad || n == 0) ? 1 : 0;
}

// ---------------------------------------------------------------------- selftest
#define EXPECT(cond, ...)                                  \
  do {                                                     \
    if (!(cond)) {                                         \
      std::fprintf(stderr, "  FAIL: " __VA_ARGS__);        \
      std::fprintf(stderr, "\n");                          \
      ++failures;                                          \
    }                                                      \
  } while (0)

template <class F>
bool throws_invalid(F&& f) {
  try { f(); } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
  return false;
}

int run_selftest(const Args& A) {
  int failures = 0;

  // 0) closed-form kernel values (hand-checkable) and wind-direction geometry
  {
    const double D = 126, Ct = 0.8, k = 0.05;
    const double c0 = 1.0 - std::sqrt(0.2);
    // fully shadowed rotor at s = 5D: delta = c0 * (1/(1+2*0.05*5))^2 = c0 / 2.25
    EXPECT(std::fabs(jensen_deficit(5 * D, 0.0, D, Ct, k) - c0 / 2.25) < 1e-14, "closed-form centreline deficit");
    EXPECT(jensen_deficit(5 * D, D + k * 5 * D + 1e-9, D, Ct, k) == 0.0, "no deficit outside the wake cone");
    // rotor edge exactly on the wake edge (|c| = Rw - R + 0 ... ) deficit continuous: full -> partial
    const double Rw = 0.5 * D + k * 5 * D, edge = Rw - 0.5 * D;
    EXPECT(std::fabs(jensen_deficit(5 * D, edge - 1e-9, D, Ct, k) - jensen_deficit(5 * D, edge + 1e-9, D, Ct, k)) < 1e-7, "deficit continuity at full/partial boundary");
    // half-overlap sanity: monotone decreasing in |c|
    double prev = 1e9;
    for (int q = 0; q <= 40; ++q) {
      const double v = jensen_deficit(4 * D, q * 0.05 * D, D, Ct, k);
      EXPECT(v <= prev + 1e-15, "deficit not monotone in crosswind offset");
      prev = v;
    }
    // geometry: single wind direction FROM the west (270 deg) blows toward +x, so for a pair
    // in the same row the EAST turbine is the downstream one; weight must equal p*v*delta(a,0).
    WakeConfig cfg;
    cfg.n_side = 3; cfg.eps = 0; cfg.tail_frac = 0;
    cfg.rose = {{270.0, 8.0, 1.0}};
    WakeGraph G = build_wake_graph(cfg);
    const double a = cfg.spacing_m;
    auto w01 = [&](int i, int j) {  // look up w_ij in CSR
      for (int64_t e = G.g.head[i]; e < G.g.head[i + 1]; ++e) if (G.g.to[e] == j) return G.g.w[e];
      return 0.0;
    };
    EXPECT(std::fabs(w01(0, 1) - 8.0 * jensen_deficit(a, 0.0, D, Ct, k)) < 1e-14, "same-row weight, wind from west");
    EXPECT(std::fabs(w01(0, 4) - 8.0 * jensen_deficit(a, a, D, Ct, k)) < 1e-14, "diagonal pair: s=a, c=a");
    EXPECT(w01(0, 3) == 0.0, "pair perpendicular to the wind has no wake (c = a > wake width)");
  }

  // 0b) validation: every one of these must be rejected, none may crash
  {
    auto cfg_with = [](auto mut) { WakeConfig c; mut(c); return c; };
    const double nan = std::nan("");
    EXPECT(throws_invalid([&] { build_wake_graph(cfg_with([&](WakeConfig& c) { c.eps = nan; })); }), "NaN eps accepted");
    EXPECT(throws_invalid([&] { build_wake_graph(cfg_with([&](WakeConfig& c) { c.ct = nan; })); }), "NaN ct accepted");
    EXPECT(throws_invalid([&] { build_wake_graph(cfg_with([&](WakeConfig& c) { c.k = std::numeric_limits<double>::infinity(); })); }), "inf k accepted");
    EXPECT(throws_invalid([&] { build_wake_graph(cfg_with([&](WakeConfig& c) { c.n_side = 50000; })); }), "overflowing n_side accepted");
    EXPECT(throws_invalid([&] { build_wake_graph(cfg_with([&](WakeConfig& c) { c.rose[0].prob = nan; })); }), "NaN wind prob accepted");
    EXPECT(throws_invalid([&] { build_wake_graph(cfg_with([&](WakeConfig& c) { c.rose[0].speed = -1; })); }), "negative speed accepted");
    EXPECT(throws_invalid([&] { validate_turbine_count(25, 25); }), "M == N accepted");
    EXPECT(throws_invalid([&] { validate_turbine_count(25, 0); }), "M == 0 accepted");
    std::vector<double> W(25, 0.0);
    EXPECT(throws_invalid([&] { solve_exact_bb(W, 5, 9, 1.0); }), "B&B accepted M > N");
    EXPECT(throws_invalid([&] { solve_dense_sa(W, 5, 9, 1.0, 1, 10, 1); }), "dense SA accepted M > N");
    WakeConfig c5; c5.n_side = 3;
    WakeGraph g5 = build_wake_graph(c5);
    CsrEdgeLookup L5(g5.g);
    EXPECT(throws_invalid([&] { solve_pt_csr(g5.g, L5, 40, PtParams{}); }), "PT accepted M > N");
    EXPECT(throws_invalid([&] { solve_sparse_sa(g5.g, 40, 1.0, 1, 10, 1); }), "sparse SA accepted M > N");
  }

  // 1) cone-walk builder vs brute-force O(N^2 |D|) reference, incl. active cutoff
  for (int variant = 0; variant < 6; ++variant) {
    WakeConfig cfg = make_config(A, variant >= 2 ? 14 : 9, variant == 0 ? 1e-3 : (variant == 5 ? 4.0 : (variant == 3 ? 5e-2 : 5e-3)),
                                 variant == 0 ? 1e-3 : ((variant == 3 || variant == 5) ? 1.0 : 0.5));
    if (variant == 2) cfg.k = 0.12;
    if (variant >= 4) cfg.objective = Objective::CubicPowerLoss;
    cfg.rose = {{0, 9, 0.2}, {37.5, 8, 0.15}, {90, 7, 0.2}, {135, 8.5, 0.15}, {200, 10, 0.2}, {271.3, 6, 0.1}};
    WakeGraph G = build_wake_graph(cfg);
    const int N = G.g.n;
    const ExactEvaluator EV(G.cfg);
    double max_err = 0.0;
    uint64_t kept = 0;
    bool sym = true;
    std::vector<double> Wd = to_dense(G.g);
    for (int i = 0; i < N; ++i)
      for (int j = i + 1; j < N; ++j) {
        const double wx = EV.pair_weight(G.xs, G.ys, i, j);
        const double ws = Wd[static_cast<size_t>(i) * N + j];
        if (Wd[static_cast<size_t>(j) * N + i] != ws) sym = false;
        if (ws > 0) ++kept;
        const double err = wx - ws;
        if (ws > 0) { max_err = std::max(max_err, std::fabs(err)); EXPECT(ws >= G.cfg.eps, "kept edge below eps"); }
        EXPECT(err >= -1e-12, "stored weight exceeds exact weight (%d,%d)", i, j);
        EXPECT(err <= G.tau + 1e-12 || wx < G.cfg.eps + G.tau, "tail error exceeds tau (%d,%d) err=%g tau=%g", i, j, err, G.tau);
        if (ws == 0) EXPECT(wx < G.cfg.eps + G.tau + 1e-12, "missing edge (%d,%d): exact=%g", i, j, wx);
      }
    EXPECT(sym, "dense matrix not symmetric");
    EXPECT(kept == G.kept_undirected, "kept count mismatch %llu vs %llu", (unsigned long long)kept, (unsigned long long)G.kept_undirected);
    std::fprintf(stderr, "[selftest 1.%d] N=%d kept=%llu dropped(evaluated)=%llu cutoff=%s tau=%.3g max|exact-stored| on kept=%.3g\n", variant, N,
                 (unsigned long long)G.kept_undirected, (unsigned long long)G.dropped_count, G.cutoff_active ? "ACTIVE" : "off", G.tau, max_err);

    // 2) truncation bound on random layouts; repeated calls are consistent; release is final
    const int M = std::min(N - 1, 20);
    const TruncationReport tr = G.truncation(M);
    const TruncationReport tr2 = G.truncation(M);
    EXPECT(tr.topk_bound == tr2.topk_bound, "truncation() not idempotent");
    EXPECT(G.truncation(M + 1).topk_bound >= tr.topk_bound, "top-K bound not monotone in M");
    EXPECT(G.truncation(M).topk_bound == tr.topk_bound, "truncation() changed after other M");
    EXPECT(tr.topk_bound <= tr.uniform_bound + 1e-12, "top-K bound looser than uniform bound");
    Rng rng(99 + variant);
    double worst_gap = 0.0;
    for (int t = 0; t < 400; ++t) {
      std::vector<int> perm(N);
      std::iota(perm.begin(), perm.end(), 0);
      for (int i = N - 1; i > 0; --i) std::swap(perm[i], perm[rng.below(i + 1)]);
      std::vector<int> act(perm.begin(), perm.begin() + M);
      const double Ftrue = EV.layout_objective(G.xs, G.ys, act);
      const double Fst = objective_full(G.g, act);
      worst_gap = std::max(worst_gap, Ftrue - Fst);
      EXPECT(Ftrue - Fst >= -1e-9, "stored objective exceeds true objective");
      EXPECT(Ftrue - Fst <= tr.topk_bound + tr.tail_term + 1e-9, "truncation bound violated: %g > %g", Ftrue - Fst, tr.topk_bound + tr.tail_term);
    }
    std::fprintf(stderr, "[selftest 2.%d] worst observed |F_true-F_stored| = %.4g   <=  top-K %.4g (+tail %.4g)   <=  K*eps %.4g\n", variant, worst_gap,
                 tr.topk_bound, tr.tail_term, tr.uniform_bound);
    {  // capped builder gives the IDENTICAL certificate for every M <= max_turbines, in O(K_max) memory
      WakeConfig capped = cfg;
      capped.max_turbines = M;
      WakeGraph Gc = build_wake_graph(capped);
      EXPECT(Gc.dropped.size() <= static_cast<size_t>(M) * (M - 1) / 2, "capped builder stores too many dropped weights");
      EXPECT(Gc.dropped_count == G.dropped_count, "capped builder miscounts dropped pairs");
      for (int mm : {2, M / 2, M}) EXPECT(Gc.truncation(mm).topk_bound == G.truncation(mm).topk_bound, "capped top-K bound differs at M=%d", mm);
      EXPECT(throws_invalid([&] { Gc.truncation(M + 1); }), "capped graph answered M > max_turbines");
    }
    if (variant == 0) {
      G.release_dropped();
      EXPECT(G.dropped.capacity() == 0, "release_dropped did not free storage");
      bool threw = false;
      try { G.truncation(M); } catch (const std::logic_error&) { threw = true; }
      EXPECT(threw, "truncation() after release must throw");
    }
  }

  // 3) O(1) swap delta vs full recomputation, and both edge-lookup structures agree
  {
    WakeConfig cfg = make_config(A, 10, 5e-3, 1e-3);
    WakeGraph G = build_wake_graph(cfg);
    EdgeHash H(G.g);
    CsrEdgeLookup B(G.g);
    const int N = G.g.n, M = 30;
    Replica R;
    replica_init(R, G.g, M, Rng(5));
    uint64_t with_edge = 0, without = 0;
    for (int t = 0; t < 20000; ++t) {
      const int u = R.list[R.rng.below(M)], v = R.list[M + R.rng.below(N - M)];
      const double w = H.get(u, v);
      EXPECT(B.get(u, v) == w && B.get(v, u) == w, "bsearch lookup != hash lookup (%d,%d)", u, v);
      (w > 0 ? with_edge : without)++;
      const double d = R.field[v] - R.field[u] - w;
      std::vector<int> a(R.list.begin(), R.list.begin() + M), b = a;
      for (auto& q : b) if (q == u) q = v;
      const double ref = objective_full(G.g, b) - objective_full(G.g, a);
      EXPECT(std::fabs(d - ref) < 1e-9, "delta %.12g vs full %.12g (w_uv=%g)", d, ref, w);
      if (t % 3 == 0) {
        const int pu = R.where[u], pv = R.where[v];
        R.list[pu] = v; R.list[pv] = u; R.where[v] = pu; R.where[u] = pv;
        for (int64_t e = G.g.head[u]; e < G.g.head[u + 1]; ++e) R.field[G.g.to[e]] -= G.g.w[e];
        for (int64_t e = G.g.head[v]; e < G.g.head[v + 1]; ++e) R.field[G.g.to[e]] += G.g.w[e];
        R.cur += d;
        replica_verify(R, G.g, M);
      }
    }
    for (int u = 0; u < N; ++u) for (int v = 0; v < N; ++v) if (u != v) EXPECT(B.get(u, v) == H.get(u, v), "exhaustive lookup mismatch");
    std::fprintf(stderr, "[selftest 3] swap-delta checks: %llu with edge(u,v), %llu without; hash == bsearch on all %d^2 pairs\n", (unsigned long long)with_edge, (unsigned long long)without, N);
    EXPECT((with_edge > 100 && without > 100) || without == 0, "did not exercise both delta branches");
  }

  // 4) B&B vs brute-force enumeration
  {
    WakeConfig cfg = make_config(A, 4, 1e-3, 1e-3);
    WakeGraph G = build_wake_graph(cfg);
    const int N = 16, M = 6;
    std::vector<double> W = to_dense(G.g);
    double brute = std::numeric_limits<double>::infinity();
    for (uint32_t mask = 0; mask < (1u << N); ++mask) {
      if (__builtin_popcount(mask) != M) continue;
      std::vector<int> act;
      for (int i = 0; i < N; ++i) if (mask >> i & 1) act.push_back(i);
      brute = std::min(brute, objective_dense(W, N, act));
    }
    SolverResult r = solve_exact_bb(W, N, M, 60.0, 3);
    std::fprintf(stderr, "[selftest 4] brute=%.10g  B&B=%.10g  nodes=%llu\n", brute, r.best_obj, (unsigned long long)r.nodes);
    EXPECT(r.proved_optimal && std::fabs(brute - r.best_obj) < 1e-9, "B&B disagrees with brute force");
  }

  // 5) parallel tempering in assertion mode + diagnostics invariants + ladder tuning
  {
    WakeConfig cfg = make_config(A, 9, 1e-3, 1e-3);
    WakeGraph G = build_wake_graph(cfg);
    EdgeHash H(G.g);
    PtParams P;
    P.replicas = 6; P.threads = 3; P.attempts_per_replica = 60000; P.rounds = 40; P.check = true; P.check_every = 1; P.seed = 4;
    PtResult r = solve_pt_csr(G.g, H, 18, P);
    std::fprintf(stderr, "[selftest 5] PT(assert) best=%.9g accepted=%llu feasible=%.0f%% drift=%.2e trips=%llu\n", r.best_obj, (unsigned long long)r.accepted,
                 100 * r.feasible_rate, r.max_drift, (unsigned long long)r.total_round_trips());
    EXPECT(r.feasible_rate == 1.0 && r.accepted > 0, "PT feasibility/accept check");
    EXPECT(std::fabs(objective_full(G.g, r.best_active) - r.best_obj) < 1e-12, "reported best != recomputed");
    uint64_t sa = 0, sc = 0, et = 0, ea = 0;
    for (size_t s = 0; s < r.slot_attempts.size(); ++s) { sa += r.slot_attempts[s]; sc += r.slot_accepted[s]; }
    for (size_t s = 0; s < r.edge_tried.size(); ++s) { et += r.edge_tried[s]; ea += r.edge_accepted[s]; EXPECT(r.edge_accepted[s] <= r.edge_tried[s], "edge acc > tried"); }
    EXPECT(sa == r.attempts && sc == r.accepted, "per-slot counters do not sum to the global ones");
    EXPECT(et == r.exch_tried && ea == r.exch_acc, "per-edge counters do not sum to the global ones");
    EXPECT(r.times.total >= r.times.search && r.times.search > 0, "phase timing inconsistent");
    EXPECT(r.times.init + r.times.calibrate + r.times.tune + r.times.search + r.times.finalize <= r.times.total + 1e-3, "phase times exceed total");
    // determinism: identical seed, 1 thread vs 3 threads -> identical result (exchange RNG and replica RNGs are independent of scheduling)
    PtParams P1 = P; P1.check = false; P1.threads = 1;
    PtParams P3 = P1; P3.threads = 3;
    PtResult a = solve_pt_csr(G.g, H, 18, P1), b = solve_pt_csr(G.g, H, 18, P3);
    EXPECT(a.best_obj == b.best_obj && a.accepted == b.accepted && a.exch_acc == b.exch_acc, "PT result depends on thread count");
    // lookup type must not change the trajectory
    CsrEdgeLookup BL(G.g);
    PtResult c = solve_pt_csr(G.g, BL, 18, P1);
    EXPECT(a.best_obj == c.best_obj && a.accepted == c.accepted, "PT trajectory depends on lookup structure");
    // ladder tuning keeps endpoints and monotonicity
    PtParams PT = P1; PT.tune_iters = 3; PT.attempts_per_replica = 120000;
    PtResult t = solve_pt_csr(G.g, H, 18, PT);
    bool mono = true;
    for (size_t s = 1; s < t.temps.size(); ++s) mono = mono && t.temps[s] > t.temps[s - 1];
    EXPECT(mono && std::fabs(t.temps.front() / t.t_min - 1) < 1e-12 && std::fabs(t.temps.back() / t.t_max - 1) < 1e-9, "tuned ladder invalid");
    EXPECT(t.tune_phases_run == 3 && t.feasible_rate == 1.0, "tuned PT run failed");
    std::fprintf(stderr, "[selftest 5b] thread-count/lookup invariance OK; tuned ladder valid (T0=%.4g .. T%zu=%.4g)\n", t.temps.front(), t.temps.size() - 1, t.temps.back());
  }

  // 6) sparse soft-penalty SA reproduces dense SA exactly (same RNG draws, same arithmetic)
  {
    WakeConfig cfg = make_config(A, 8, 1e-3, 1e-3);
    WakeGraph G = build_wake_graph(cfg);
    const int N = G.g.n, M = 14;
    std::vector<double> W = to_dense(G.g);
    double lam = 0.0;
    for (int i = 0; i < N; ++i) { double s = 0; for (int64_t e = G.g.head[i]; e < G.g.head[i + 1]; ++e) s += G.g.w[e]; lam = std::max(lam, s); }
    int identical = 0, total = 0;
    for (double mult : {0.1, 0.5, 1.0}) {
      DenseSaResult d = solve_dense_sa(W, N, M, mult * lam, 4, 20000, 7);
      DenseSaResult s = solve_sparse_sa(G.g, M, mult * lam, 4, 20000, 7);
      ++total;
      const bool same = (std::isnan(d.best_obj) && std::isnan(s.best_obj)) || (d.best_active == s.best_active);
      identical += same;
      EXPECT(same, "sparse SA diverged from dense SA (lambda x%.1f): %.12g vs %.12g", mult, d.best_obj, s.best_obj);
      EXPECT(d.final_feasible_rate == s.final_feasible_rate && std::fabs(d.feasible_time_frac - s.feasible_time_frac) < 1e-12, "SA feasibility stats differ");
    }
    std::fprintf(stderr, "[selftest 6] sparse SA == dense SA on %d/%d penalty settings\n", identical, total);
  }


  // 7) nonlinear power model + cubic power-loss coefficient, against hand-computed values
  {
    const double D = 126, k = 0.05, c0 = 1.0 - std::sqrt(0.2), a = 5 * D;
    auto dfull = [&](double s) { return c0 * (D / (D + 2 * k * s)) * (D / (D + 2 * k * s)); };  // centreline, full overlap
    PowerModelCfg pm;
    EXPECT(pm.power(2.0) == 0.0 && pm.power(12.0) == 1.0 && pm.power(30.0) == 0.0 && pm.power(3.0) == 0.0, "power curve end points");
    EXPECT(pm.power(7.5) > 0.0 && pm.power(7.5) < pm.power(9.0) && pm.power(9.0) < 1.0, "power curve not monotone");
    EXPECT(std::fabs(pm.power(8.0) - (512.0 - 27.0) / (1728.0 - 27.0)) < 1e-14, "cubic power-curve value");
    PowerModelCfg pc = pm;
    pc.ct_curve = {{4, 0.9}, {8, 0.7}, {12, 0.5}};
    EXPECT(std::fabs(pc.ct_at(6, 0.8) - 0.8) < 1e-14 && pc.ct_at(1, 0.8) == 0.9 && pc.ct_at(30, 0.8) == 0.5 && std::fabs(pc.ct_at(10, 0.8) - 0.6) < 1e-14, "Ct curve interpolation");
    EXPECT(throws_invalid([&] { PowerModelCfg b; b.cut_in = 20; b.validate(); }), "bad power curve accepted");
    WakeConfig cfg;
    cfg.n_side = 3; cfg.rose = {{270.0, 8.0, 1.0}};  // wind from the west -> flows toward +x
    const double v = 8.0;
    // one turbine: no wake
    EXPECT(std::fabs(PowerEvaluator(cfg, pm).evaluate({0.0}, {0.0}, {0}).eff_lin - 1.0) < 1e-14, "single turbine efficiency");
    // two turbines in a row: downstream sees U = v(1 - delta(a)); both superpositions coincide
    {
      const PowerReport r = PowerEvaluator(cfg, pm).evaluate({0.0, a}, {0.0, 0.0}, {0, 1});
      const double want = (pm.power(v) + pm.power(v * (1 - dfull(a)))) / (2 * pm.power(v));
      EXPECT(std::fabs(r.eff_lin - want) < 1e-13 && std::fabs(r.eff_rss - want) < 1e-13, "two-turbine efficiency %.12g vs %.12g", r.eff_lin, want);
      const PowerReport rev = PowerEvaluator(cfg, pm).evaluate({a, 0.0}, {0.0, 0.0}, {0, 1});  // index order must not matter
      EXPECT(std::fabs(rev.eff_lin - want) < 1e-13, "efficiency depends on index order");
    }
    // three in a row: linear adds deficits, RSS adds squares
    {
      const PowerReport r = PowerEvaluator(cfg, pm).evaluate({0.0, a, 2 * a}, {0.0, 0.0, 0.0}, {0, 1, 2});
      const double d1 = dfull(a), d2 = dfull(2 * a);
      const double lin = (pm.power(v) + pm.power(v * (1 - d1)) + pm.power(v * (1 - d1 - d2))) / (3 * pm.power(v));
      const double rss = (pm.power(v) + pm.power(v * (1 - d1)) + pm.power(v * (1 - std::sqrt(d1 * d1 + d2 * d2)))) / (3 * pm.power(v));
      EXPECT(std::fabs(r.eff_lin - lin) < 1e-13, "linear superposition %.12g vs %.12g", r.eff_lin, lin);
      EXPECT(std::fabs(r.eff_rss - rss) < 1e-13, "RSS superposition %.12g vs %.12g", r.eff_rss, rss);
      EXPECT(r.eff_rss > r.eff_lin, "RSS should give less loss than linear");
    }
    // cubic pair coefficient: p v^3 (1-(1-delta)^3)/3, and it is bounded by p v^3 delta
    {
      WakeConfig cc = cfg;
      cc.objective = Objective::CubicPowerLoss;
      cc.eps = 0; cc.tail_frac = 0;
      WakeGraph G = build_wake_graph(cc);
      double w01 = 0;
      for (int64_t e = G.g.head[0]; e < G.g.head[1]; ++e) if (G.g.to[e] == 1) w01 = G.g.w[e];
      const double del = dfull(a), want = v * v * v * (1.0 - std::pow(1.0 - del, 3)) / 3.0;
      EXPECT(std::fabs(w01 - want) < 1e-12, "cubic pair weight %.12g vs %.12g", w01, want);
      EXPECT(w01 <= v * v * v * del + 1e-15, "cubic coefficient exceeds p v^3 delta (tail bound premise)");
    }
  }

  std::fprintf(stderr, failures ? "SELFTEST FAILED (%d)\n" : "SELFTEST PASSED\n", failures);
  return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc >= 3 && std::string(argv[1]) == "refcheck") return run_refcheck(Args{}, argv[2]);
    if (argc >= 3 && std::string(argv[1]) == "refcheck-paper") return run_refcheck_paper(argv[2]);
    Args A = parse_args(argc, argv);
    g_power = parse_power(A);
    if (A.mode == "bench") return run_bench(A);
    if (A.mode == "stress") return run_stress(A);
    if (A.mode == "multiseed") return run_multiseed(A);
    if (A.mode == "truncsweep") return run_truncsweep(A);
    if (A.mode == "proxycheck") return run_proxycheck(A);
    if (A.mode == "paper") return run_paper(A);
    if (A.mode == "selftest") return run_selftest(A);
    std::fprintf(stderr,
                 "usage: %s selftest\n"
                 "       %s refcheck tests/reference_jensen.csv\n"
                 "       %s bench     [--instances 5:8,9:18,16:40] [--layout-dir DIR] [--lookup hash|bsearch] [--diag FILE] [--eps E] [--assert]\n"
                 "                    [--replicas R] [--threads T] [--budget B] [--seed S] [--rose a:v:p,...] [--tune-ladder N]\n"
                 "       %s stress    [--n-side 224] [--turbines 2500] [--eps E] [--tail-frac F] [--budget B] [--lookup hash|bsearch] [--no-header]\n"
                 "       %s multiseed [--n-side 24] [--turbines M] [--seeds 30] [--tune-seeds 6] [--tune-n-side S] [--pt-rounds-grid 400,1600,4000] [--sa-lambda-mults ...]\n"
                 "       %s proxycheck [--n-side 16] [--turbines M] [--layouts 600] [--seeds 10] [--sa-seconds 1] [--nl-steps S] [--power-curve 3:12:25] [--ct-curve v:ct,...]\n"
                 "       %s truncsweep [--n-side 40] [--turbines M] [--eps-list a,b,..] [--eta-list a,b,..] [--seeds 2]\n",
                 argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
}
