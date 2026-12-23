# Sparse-QUBO Wind Farm Layout Optimization (discrete WFLO), C++20

A self-contained research repository: **hard-cardinality 2-opt search on a CSR wake graph**,
instead of a dense soft-penalty QUBO.

* Zero external C++ dependencies (`<thread>`, `<barrier>`, POSIX `getrusage` only).
* Everything optimizes one objective: expected wake loss `F(x) = Σ_{i<j} w_ij x_i x_j`, `Σ x_i = M`.

## Citation and what is taken from it

J. Hancock, M. Craven, C. McNeile, *Investigating methods to solve large windfarm optimization
problems with a minimum number of qubits using circuit-based quantum computers*,
[arXiv:2512.17582](https://arxiv.org/abs/2512.17582) (quant-ph, 19 Dec 2025).

Taken from the paper (as I read its abstract/introduction): the discrete grid formulation
`x ∈ {0,1}^N`, a wind regime `{(α_d, v_d, p_d)}_{d∈D}`, and linear superposition of wake effects
over the regime, which makes the objective quadratic. I did **not** transcribe the paper's exact
coefficients; the pair weights below are my own Katic-Jensen derivation with the same structure.
Compare against the paper's Q-matrix before drawing quantitative conclusions.

## Layout

```
src/wake_graph.hpp   grid, wind rose, validation, Katic-Jensen kernel, CSR builder, truncation certificate, ExactEvaluator
src/paper_benchmark.hpp  pairwise power model behind the published Windfarm A/B numbers (arXiv:2512.17582)
src/power_model.hpp   independent NONLINEAR power evaluator (power curve, Ct(v), linear / RSS wake superposition)
src/solvers.hpp      exact B&B, dense + sparse soft-penalty SA, CSR 2-opt parallel tempering (+diagnostics, ladder tuning)
src/main.cpp         CLI: selftest | refcheck | refcheck-paper | bench | stress | multiseed | truncsweep | proxycheck | paper
tests/reference_jensen.csv   kernel reference values computed by independent numerical quadrature
scripts/make_reference_jensen.py   regenerates that file (mpmath tanh-sinh; no circle-lens formula)
scripts/plot_results.py            layouts, runtime/graph-size, multi-seed boxplot
CMakeLists.txt, Makefile, .github/workflows/ci.yml, requirements.txt
results/             reference output of the commands below
docs/AUDIT_RESPONSE.md   point-by-point status against the peer-review audit
docs/PAPER_REPRODUCTION.md   P5.1: reproduction of the published benchmark and the B 9x9 discrepancy
bench/               independent Python model, MILP cross-check, script to evaluate layouts with the authors' code
```

## Build and run

```bash
cmake -S . -B build -DWFLO_WERROR=ON && cmake --build build -j && ctest --test-dir build --output-on-failure
# or, without CMake:   make test            (g++ >= 11 for <barrier>)
# sanitizers:          cmake -S . -B build-san -DWFLO_SANITIZE=address,undefined   (or thread)

build/wflo selftest                                   # also run by ctest, ~0.2 s
build/wflo refcheck tests/reference_jensen.csv        # kernel vs independent quadrature (668 cases)
build/wflo bench --layout-dir results --diag results/diag_bench.csv > results/benchmark.csv
build/wflo stress --no-header --lookup bsearch --diag results/diag_stress.csv >> results/benchmark.csv
build/wflo multiseed --n-side 16 --turbines 40 --seeds 30 --tune-seeds 5 --budget 6000 \
      --diag results/diag_multiseed.csv > results/multiseed_16x16.csv      # tunes on a different instance, then evaluates
build/wflo truncsweep --n-side 40 --turbines 200 --eta-list 10,1,0.1 > results/truncsweep_40x40.csv 2> results/truncsweep.log
build/wflo proxycheck --n-side 16 --turbines 40 --seeds 12 2> results/proxycheck_16x16.log     # surrogate vs nonlinear power
build/wflo proxycheck --n-side 9 --turbines 18 --nl-steps 5000000 2> results/proxycheck_9x9.log   # + direct nonlinear-SA reference
build/wflo paper --farm A --L 4; build/wflo paper --farm B --L 7        # single-layout checks vs published 4100 / 10250
build/wflo paper --farm A --L 7 --seeds 30 --budget 8000 > results/paper_A7.csv 2> results/paper_A7.log   # also A9, B9
python3 bench/verify_with_authors_code.py --repo /path/to/WindfarmLayoutOptimization_2 --layout results/paper_B9_best_layout.csv
pip install -r requirements.txt && python3 scripts/plot_results.py
```

Builds use `-ffp-contract=off`: without it `-march=native` fuses multiply-adds and the chaotic PT
trajectories (hence the *seed-1* result on 16×16: 5.297 vs 5.121) change with the build flags.
With it the output is bit-identical across `-march` settings (verified). Different compilers/libm
`exp` can still differ in the last ulp.

Flags: `--instances n:M,...`, `--eps`, `--tail-frac`, `--k`, `--ct`, `--spacing`, `--rotor-d`,
`--rose "0:9:0.3,90:8:0.2,225:10:0.5"`, `--replicas`, `--rounds`, `--threads`, `--budget`, `--seed`,
`--objective speed|power`, `--power-curve cut_in:rated:cut_out`, `--ct-curve v:ct,...` (evaluator only), `--lookup hash|bsearch`, `--tune-ladder N`, `--diag FILE` (per-slot temperature, local acceptance and
per-edge exchange acceptance), `--tune-seeds/--tune-n-side/--pt-rounds-grid` (multiseed tuning protocol), `--keep-all-dropped`.
Invalid input (NaN/Inf parameters, `M ≥ N`, `n_side > 46340`, malformed numbers) exits with code 2 and a message.
Run stress in its own process: `peak_rss_mb` is the process high-water mark.

## Model

Cells sit on an `n_side × n_side` grid with pitch `a` (default 5D, D = 126 m). A wind direction
`d` has angle `α_d` (direction the wind comes from), speed `v_d`, probability `p_d`.
For turbines at downstream distance `s > 0` and crosswind offset `c`:

```
δ(s,c) = (1 − √(1−Ct)) · (D / (D + 2ks))² · A_overlap / A_rotor
```

`A_overlap` is the exact circle-circle intersection of the rotor disc (radius D/2) with the wake
disc (radius D/2 + ks), so partial shadowing is exact and `δ = 0` iff `|c| ≥ D + ks`.
Under linear superposition the expected speed loss of the layout is a quadratic form. Because
`δ` depends only on `(|s|, |c|)`, and exactly one of the two turbines is downstream of the other,

```
w_ij = Σ_d p_d v_d δ(|s_d|, |c_d|) = w_ji ≥ 0,      F(x) = Σ_{i<j} w_ij x_i x_j.
```

### Why the soft penalty densifies

`λ(Σx − M)² = λ[ Σ_i (1−2M) x_i + 2 Σ_{i<j} x_i x_j + M² ]` (using `x_i² = x_i`) adds `2λ` to
**every** off-diagonal pair, so the N×N matrix is fully dense, and `λ` has to beat the largest
marginal saving from deleting one turbine (`max_i Σ_j w_ij`) without freezing the annealer.
The hard 2-opt invariant removes both problems.

### Wake-graph construction (no O(N²) work)

For each node `i` and each direction, each grid row `dr ≥ 0` is intersected with the
double-cone `{ s ≥ tol, s ≤ s_max, |c| ≤ D + ks }` (both halves, `s>0` and `s<0`). That is four
linear inequalities in the column offset, so each row yields one interval of candidate cells
(the bounding-box check); only those cells get the exact overlap test. Partner `j > i` only,
per-direction contributions are accumulated in a scratch array, then the pair weight is
compared with `ε`. Rows of nodes are distributed over `std::thread`s. At N = 50,176 this costs
~1.9×10^8 deficit evaluations instead of ~1.0×10^10 (= N²/2 × 8 directions). Validated against a brute-force O(N²|D|)
reference in `selftest` (kept edges match to 4e-16, dropped/missing pairs accounted for).

### Spatial cutoff

Any `(pair, direction)` contribution at distance `s` is at most `p_d v_d c0 (D/(D+2ks))²`
(`c0 = 1−√(1−Ct)`). Summing over directions, everything beyond `s_max` is at most
`τ := W c0 (D/(D+2k s_max))²` with `W = Σ_d p_d v_d`. We choose `s_max` so `τ = tail_frac · ε`,
i.e. `s_max = D(√(W c0/τ) − 1)/(2k)`. The cutoff is "active" only if `s_max` is smaller than the grid
diagonal; otherwise `τ = 0` and nothing is lost. It was inactive for N ≤ 256 here and active for
the 50k stress run (`s_max` = 76 km, `τ` = 1.25e-3 per pair).

## 2-opt delta, exactly

Let `field_i = Σ_j w_ij x_j` (`w_ii = 0`). Swap `x' = x − e_u + e_v` with `x_u = 1`, `x_v = 0`.

* Terms containing `u` disappear: `−x_u Σ_{j≠u} w_uj x_j = −field_u` (note `v` is inactive, so it is
  not in this sum).
* Terms containing `v` appear: `Σ_{j≠v} w_vj x'_j`. In `x'`, `u` is off, so this is
  `field_v − w_vu x_u = field_v − w_uv`. This is the **(u,v) correction**: `field_v` still counts
  the old active `u`, which is no longer there.
* The pair `(u,v)` itself contributes nothing before (`x_v = 0`) or after (`x'_u = 0`).

```
ΔF = field_v − field_u − w_uv                                            (w_uv = 0 if no edge)
```

After accepting: `field_j ← field_j − w_ju + w_jv` for all `j`, which only touches `N(u) ∪ N(v)`:
`O(deg u + deg v)`; the objective is updated as `F += ΔF`.

Implementation note: the swap proposal needs one edge weight `w_uv`. Two interchangeable lookups
are provided (`--lookup`): `bsearch` (default for bench/multiseed; binary search in the sorted CSR row,
O(log deg), **zero extra memory**) and `hash` (`EdgeHash`, open addressing, expected O(1), but 537 MB =
2.5× the CSR at the stress size and ~20–25 % faster per attempt in a short single-core run (not re-measured at full budget)). The two give bit-identical
trajectories (tested). `--assert` (and `selftest`) recompute `F` and all of `field[]` from scratch after
accepted moves and abort on any mismatch; `selftest` also checks the delta against brute force on
20,000 random swaps (6,018 with and 13,982 without the edge `(u,v)`).

## Truncation error bound

Prune undirected pairs with stored weight `w_ij < ε`. Let `P` be the dropped pairs
(`0 < w_ij < ε`), `|P| = num_dropped`, and `K = M(M−1)/2`. For any feasible `x`,

```
0 ≤ F_exact(x) − F_stored(x) ≤ Σ_{(i,j)∈P} w_ij x_i x_j  (+ K·τ if the cutoff is active).
```

**Proof.** Stored and exact objectives differ only on dropped pairs (and by the tail mass `≤ τ`
on every pair if the cutoff is active). A layout with `M` turbines contains exactly `K` pairs, so
the dropped pairs it contains form a subset `S ⊆ P` with `|S| ≤ min(|P|, K)`. Each `w_ij ≥ 0`, so
`Σ_S w ≤` the sum of the `min(|P|,K)` largest elements of `P`, which is the reported **top-k
bound**. Every element is `< ε`, so this is `< min(|P|,K)·ε ≤ K·ε`, the reported **uniform
bound**. The tail term adds at most `τ` for each of the `K` pairs (omitted contributions are
nonnegative and total `≤ τ` per pair). ∎ (`selftest` checks the inequality chain on 1,600 random
layouts over 4 configurations, including one with the cutoff forced active.)

The builder logs `uniform_bound`, `topk_bound` and `tail_term` (CSV columns `bound_uniform`,
`bound_topk`, `tail_term`); add `tail_term` to either bound for the fully rigorous guarantee.


**Memory of the certificate.** The top-k bound for `M` turbines only needs the `K = M(M−1)/2`
largest dropped weights, so with `max_turbines = M` (the CLI sets it) the builder keeps a bounded
min-heap of `K` weights instead of all 85.7 M (686 MB → 25 MB at the stress size). The bound is
**identical** (tested against the keep-everything builder). `truncation(M)` rejects `M > max_turbines`.

**What the bound is and is not.** It bounds `F_exact − F_stored` for *every* feasible layout. It is
**not** a solution-quality guarantee: if the solver has suboptimality `g` on the truncated problem then
`F(x̂) − F* ≤ B_K + Kτ + g`, and PT does not supply `g` (only B&B does, for tiny N).
## Testing and verification

`ctest` (19 tests; run on GCC 13 and Clang 18 with `-Werror`, ASan+UBSan, TSan; also in the CI workflow):

* `selftest`: closed-form kernel values and wind-direction geometry (hand-computed, single-direction
  rose); input-validation rejects; cone-walk builder vs brute force on 4 configs (incl. active cutoff);
  truncation bound on 1,600 random layouts; capped-heap certificate == full certificate; 20,000 swap deltas
  vs recomputation; hash == bsearch on all pairs; B&B vs brute-force enumeration; PT in assertion mode;
  per-slot/per-edge counters sum to the global ones; **PT result independent of thread count and lookup
  structure**; tuned ladder valid; sparse SA == dense SA bit-for-bit on 3 penalty settings.
* `kernel_reference`: `jensen_deficit` vs 668 values from independent numerical quadrature
  (worst deviation 2.6e-9, at near-tangent circles). The earlier brute-force test reused
  `jensen_deficit`, so it validated enumeration, not physics; this one validates the kernel.
* CLI smoke/rejection tests (NaN eps, bad Ct, junk after `--rose`, negative `--pt-attempts`, absurd `--replicas`) and a **CSV well-formedness** test (every row has the header's field count; free-text fields are RFC-4180 quoted).

Also checked manually: clean under `-Wall -Wextra -Wpedantic -Wconversion -Wshadow`, ASan+UBSan and TSan.
Clang's `-Wsign-conversion` (502 hits on deliberate signed index arithmetic) is disabled for Clang only; GCC does not enable it for C++. Not tested: the CI workflow itself on GitHub.

## Reference results

Measured in a **1-vCPU, 3 GB Linux container**, g++ 13.3, `-O3 -ffp-contract=off`, single thread.
`ε = 1e-3`, 8-direction rose, `D = 126 m`, `a = 5D`, `Ct = 0.8`, `k = 0.05`, seed 1. All numbers are in
`results/` (CSV rows carry seed, D, pitch, Ct, k and the full wind rose).

| instance | M | exact B&B | CSR PT, 16 replicas, seed 1 | PT total time | exch. acc. | round trips |
|---|---|---|---|---|---|---|
| 5×5 (N=25) | 8 | **2.04423543** (proved, 9,049 nodes, 0.01 s) | 2.04423543 | 0.37 s | 89 % | 63 |
| 9×9 (N=81) | 18 | not attempted | 3.02680984 | 1.4 s | 84 % | 20 |
| 16×16 (N=256) | 40 | not attempted | 5.12051733 | 5.8 s | 65 % | 3 |

B&B optimality is "up to `kBbTol = 1e-12` in floating point", not an exact-arithmetic proof.
`total` is end-to-end inside the solver; the CSV also splits init / calibration / tuning / search /
finalization, hash build and exact re-scoring separately.

### Multi-seed comparison, 16×16, M = 40 (corrected protocol)

Hyper-parameters are chosen **before** the evaluation seeds are used: PT `rounds` ∈ {400, 1600, 4000} and the
SA penalty ∈ {0.02, 0.05, 0.1, 0.2}·λ_ref are tuned on a *different* instance (14×14, M = 31) with different
seeds (5 each). On the target instance, for **every** seed SA's step count is set so its wall-clock matches that
seed's PT run. 30 fresh seeds. Committed run (`results/multiseed_16x16.csv`):

| solver (tuned) | best | mean | median | sd | worst | mean time | nonlinear RSS efficiency |
|---|---|---|---|---|---|---|---|
| csr_pt, rounds = 4000 | 5.1205 | 5.304 | 5.321 | 0.076 | 5.392 | 1.21 s | 0.95901 |
| sparse SA, λ = 0.05·λ_ref | **4.9293** | **5.255** | 5.299 | 0.130 | 5.420 | 1.17 s (ratio 0.965) | 0.95946 |

mean(SA) − mean(PT) = −0.049 (≈0.9 %), Welch **p = 0.075**, bootstrap 95 % CI [−0.102, +0.003], SA better in 17/30
seed pairs.

**This comparison is not robust, and an earlier claim of mine was wrong.** A previous run of the *identical*
protocol gave −0.074 with p = 0.007. PT is bit-reproducible, but SA's step count comes from a wall-clock speed
pilot, so SA results shift with machine load. Treat the evidence as "SA is at least as good as PT here, probably
slightly better", not as a significant win. In physical terms the gap is negligible: 0.045 percentage points of
nonlinear (RSS) power efficiency against a run-to-run sd of 0.07–0.10. SA's best single layout (4.929 vs 5.121) is
clearly better, i.e. PT does not reliably reach the best optimum found. Caveats: one target instance, one wind rose,
one core, 5 tuning seeds, and PT's replicas/ladder were not tuned. The README's earlier claim that hard cardinality is
the better formulation is **not supported**; what the data support is "dense QUBO materialisation is unnecessary".

### Dense soft-penalty SA baseline (dense matrix, 20 runs per λ)

Unchanged from the original study; see `results/bench.log` and the `dense_sa` / `sparse_sa` rows (identical
values by construction). Small λ is infeasible, large λ freezes; `best_obj` is the best *feasible state
visited* (generous), the mean over feasible final states is in the `note` column.

### Stress test, N = 224² = 50,176, M = 2,500, ε = 0.005, 16 replicas, `--budget 300`

| quantity | original | now |
|---|---|---|
| edges kept / dropped | 8.89 M / 85.7 M | same |
| CSR | 213.9 MB | 213.9 MB |
| edge lookup | hash 536.9 MB | `bsearch` 0 MB (hash: 537 MB, optional) |
| dropped-weight storage for the bound | 686 MB (+686 MB copy) | 25 MB (bounded top-K heap) |
| **process peak RSS** | **1,516 MB** | **369 MB** (734 MB with `--lookup hash`) |
| PT search time / throughput | 61 s / 3.9e6 attempts/s | 54-96 s across runs / 2.7-4.4e6 attempts/s (shared single core, noisy) |
| top-K bound / tail term | 13,157 / 3,905 | 13,157 / 3,905 (identical) |

The reported PT time now covers the whole solver, but the *measured* wall-clock here is dominated by the
search phase (init 0.05 s, calibration 0.01 s, finalization 0.07 s, exact re-scoring 0.09 s).
The stress run's exchange acceptance is **0.20 %** with **0 round trips**, uniformly across the ladder: 16
replicas are far too few at N = 50k. A probe with 128 replicas (`--budget 12 --rounds 600`) gives ≈70 %
exchange acceptance (still 0 round trips; those need on the order of R² rounds). The stress objective
numbers below are therefore not from a mixing sampler.

### Truncation: certified bound vs actual error (40×40, M = 200, 2 seeds per ε)

`wflo truncsweep` (cutoff inactive, tail_frac = 0.01·ε; `results/truncsweep.log`, `truncation.png`):

| ε | edges | CSR MB | certified bound | F_stored | F_exact | actual error | bound / error |
|---|---|---|---|---|---|---|---|
| 0.04 | 37,450 | 0.91 | 580.0 | 14.81 | 45.31 | 30.49 (67 %) | 19× |
| 0.01 | 90,866 | 2.19 | 181.4 | 33.06 | 43.87 | 10.81 (25 %) | 17× |
| 0.005 | 156,900 | 3.78 | 87.4 | 40.61 | 43.93 | 3.33 (7.6 %) | 26× |
| 0.00125 | 208,297 | 5.01 | 4.63 | 43.61 | 43.68 | 0.078 (0.18 %) | 60× |
| 0.0005 | 212,612 | 5.12 | 0.111 | 43.87 | 43.87 | 0.002 (0.005 %) | 54× |

* The optimizer **exploits** the pruned edges: coarse ε gives a low stored objective that the exact model
  does not confirm, and the exact objective of the returned layout is worse (45.3 vs ≈43.7–43.9).
* The a-priori certificate is 17–60× looser than the realised error, so a certificate-driven ε is wasteful.
* **η-controlled rebuild** (`--eta-list`, halves ε until `B_K + Kτ ≤ η`): η = 10 → ε* = 0.00125 (5.0 MB);
  η = 1 → 0.000625; η = 0.1 → 0.000156 (5.1 MB). Here the certified graph is ~17 % dense, i.e. nearly the full wake graph.
* At the 50k stress scale the price is prohibitive: reaching η = 1000 (still 6× the stored objective 159.5)
  needs > 3×10⁷ edges (732 MB CSR; bound still 4,685 at the edge cap, ε = 0.00125). An a-priori certificate
  does not scale; use exact re-scoring of the final layout, and refine on a denser graph.

### PT mixing vs replica count (64×64, M = 400, ε = 1e-3, constant total work 1.2×10⁸ attempts, 1 seed)

| replicas | rounds | exchange acc. | best (stored) | exact | round trips |
|---|---|---|---|---|---|
| 16 | 4,000 | 13 % | **81.30** | 82.02 | 0 |
| 32 | 8,000 | 46 % | 81.92 | 82.64 | 0 |
| 64 | 16,000 | 73 % | 82.88 | 83.57 | 0 |
| 128 | 24,000 | 87 % | 83.62 | 84.30 | 0 |
| 64 + `--tune-ladder 3` | 16,000 | 72 % | 82.40 | 83.13 | 0 |

More replicas fix exchange acceptance but, at fixed total work, make the objective *worse* and never produce a
round trip (single seed; the tuned-ladder gain is within noise). Mixing at scale is therefore **not solved**: it
needs many more rounds per replica (round trips scale roughly with R²) or a different move set, not just more replicas.

### Physical model: how good are the quadratic surrogates? (`proxycheck`)

Two surrogates are available (`--objective`): **speed** `w_ij = Σ_d p_d v_d δ_ij,d` and **power** (pairwise cubic)
`w_ij = Σ_d (p_d/3)(v_d³ − u_ij,d³)`, `u = v(1−δ)`. The truncation certificate carries over: `(1−(1−δ)³)/3 ≤ δ`, so the
tail bound uses `Σ p_d v_d³` in place of `Σ p_d v_d` (checked against brute force with the cutoff active).
`power_model.hpp` scores finished layouts with an independent nonlinear model: per-direction deficits from all upstream
turbines, **linear** or **RSS** (Katic) superposition, a cubic power curve (cut-in 3, rated 12, cut-out 25 m/s) and an
optional `Ct(v)` curve. Every solver row in the CSVs now carries `power_eff_lin` / `power_eff_rss`.

(A) Spearman rank correlation between surrogate and nonlinear power *loss*, 600 layouts from random to near-optimal
(16×16, M = 40, constant Ct):

| | vs linear superposition | vs RSS superposition |
|---|---|---|
| speed surrogate, all layouts | 0.997 | 0.992 |
| cubic surrogate, all layouts | **0.9998** | 0.993 |
| speed surrogate, best quartile | 0.967 | 0.878 |
| cubic surrogate, same layouts | 0.998 | 0.878 |

Both surrogates rank layouts almost perfectly overall; the cubic one is nearly exact against linear superposition
(as constructed). Among *near-optimal* layouts under RSS superposition both fall to ≈ 0.88: the pairwise form cannot
fully capture how multiple wakes combine. With a speed-dependent `Ct(v)` in the evaluator the picture is unchanged.

(B) Layouts optimised for each surrogate (same tuned sparse SA, 12 seeds, 1 s each), scored on the nonlinear model,
mean RSS efficiency difference (power-optimised − speed-optimised): −0.00096 (λ = 0.05·λ_ref), +0.00111 (0.02),
+0.00092 (0.1), −0.00048 with a Ct curve (p = 0.16). **The sign flips with the penalty setting and every difference is
≈ 0.1 percentage points, the size of the SA noise, so there is no evidence that either surrogate gives better
nonlinear power.** Random layouts reach only 0.846; optimised ones 0.955–0.962 (RSS).

(C) 9×9, M = 18: annealing *directly on the nonlinear RSS model* (5,000,000 steps, 3 seeds, ~20 s each) converges on every
seed to efficiency **0.94645**, exactly the best value reached by both surrogate-optimised layouts (10 seeds each,
`results/proxycheck_9x9.log`). At this size the surrogate optimum coincides with the nonlinear-model optimum.
Not demonstrated: the same at 16×16 and above (the direct nonlinear SA is far too slow there).

### Published benchmark reproduction (P5.1, `docs/PAPER_REPRODUCTION.md`)

`wflo paper` rebuilds the model behind arXiv:2512.17582's Windfarm A/B results. The published numbers follow the authors'
*code*, not the printed formulas (fixed ±15° wake cone, deficit `v(1−√(1−Ct)(r_t/r_w)²)`, pitch `side/L`); with those, A 4×4 and
B 7×7 (single feasible layouts) give 4099.7 / 10250.4 against the published 4100 / 10250, and the C++ agrees with an independent
Python model and with the authors' own `WindfarmQ` to < 1e-3. Optimization instances (30 seeds):

| instance | published | exact B&B | PT (defaults) | SA at its best penalty |
|---|---|---|---|---|
| A 7×7, M=16 | 4662 | 4662.063, **proved optimal** | 30/30 | 30/30 (at 0.2·λ_ref only) |
| A 9×9, M=16 | 4745 | 4744.923 (not proved) | 30/30 | 10/10 (at 0.1·λ_ref only) |
| B 9×9, M=49 | 11423 | 11470.437 (not proved) | **20/20 at 11470.437** | 10/10 (at 0.5·λ_ref only) |

**B 9×9: the published "optimal" 11423 is beatable**: a 49-turbine layout scoring 11470.4367 (+0.42 %) is confirmed by my C++ code, my
Python model and the authors' unmodified code. Cause unresolved (not a cardinality/penalty effect; a Gurobi limit is plausible).
PT reaches the best value on every seed with no penalty to tune; SA only inside a narrow instance-dependent penalty window
(oracle-tuned SA ties PT). This supports robustness, not better optima.

## Honest caveats (read before using results)

1. **The pruned objective can be exploited by the optimizer at large M.** In the stress run PT drives the
   *stored* objective from 780 (random) to 159.5, but the exact, unpruned model gives 414.7: truncation error
   255. The bound (13,157 + 3,905) is valid but vacuous (`K·ε` dwarfs the objective). Trust the sparse
   surrogate only when `K·ε ≪ F`; always re-score with the exact model (the CLI does: `exact_model_obj`,
   `trunc_err`). The 5×5, 9×9, 16×16 runs are unaffected (nothing pruned).
2. **Modeling simplifications:** regular grid; the graph/solvers use the single-wake Jensen/Katic kernel with a
   *pairwise* coefficient (speed or cubic power loss), constant `Ct`; multi-wake effects (RSS, `Ct(v)`) exist only in the
   independent evaluator, not in the optimised objective; no turbulence, meandering, local `Ct`, terrain. The power
   curve is a generic normalised curve, not a specific turbine. Efficiencies are relative to free-stream power, not AEP in MWh.
3. **Not comparable to the cited paper.** Different wind rose, rotor, pitch, Ct, objective and grid sizes;
   no shared benchmark instance has been reproduced.
4. **PT is a heuristic with no optimality gap**; only 5×5 is certified. RNG: replicas, exchange and
   calibration use non-overlapping xoshiro256** jump-ahead streams (2^128 apart); results are independent of
   thread count (tested), but depend on the build's floating-point contraction unless `-ffp-contract=off`.
5. Multithreaded performance has been exercised with 3 threads in tests/TSan but not benchmarked at 20 threads;
   SA step counts are set from a wall-clock speed pilot, so SA rows are not bit-reproducible (PT rows are).

## CSV columns

`(45 columns)` `instance,n_side,N,M,solver,param,seed,best_obj,exact_obj,gap_pct,feasible_rate,runtime_total_s,search_s,
attempts_per_s,flips_per_s,local_acc,exch_acc,round_trips,lookup,peak_rss_mb,csr_mb,lookup_mb,dense_qubo_mb,
nnz_directed,edge_density,eps,tail_frac,bound_uniform,bound_topk,tail_term,build_s,lookup_build_s,
exact_rescore_s,exact_model_obj,trunc_err,rotor_d,spacing_m,ct,k,n_dir,rose,objective,power_eff_lin,power_eff_rss,note`. `rose` is
`angle:speed:prob` joined by `|`. `--diag` writes a separate per-temperature-slot CSV
(temperature, attempts, accepted, local acceptance, exchange acceptance to the next slot).
