# Response to the peer-review audit

Status legend: **Done** = implemented and tested; **Partly** = diagnosed/mitigated, research work remains;
**Open** = not started (deliberately deferred to the research phase).

| Audit item | Status | What was done / what remains |
|---|---|---|
| Truncation: `tmp` copy of 85.7 M dropped weights; dropped vector kept during search | Done | In-place `nth_element` (no copy); `release_dropped()`; bounded top-K min-heap in the builder (`max_turbines`) so only K weights are ever stored; certificate identical (tested). Stress peak RSS 1516 → 369 MB. |
| EdgeHash 2.5× CSR memory; try binary search | Done | `CsrEdgeLookup` (zero memory), selectable `--lookup`; bit-identical trajectories; ~20-25 % slower per attempt at stress scale (measured, 1 core). |
| Timer starts late / stops early; exact rescoring re-allocates directions per pair | Done | `PtTimes` (init, calibrate, tune, search, finalize, total); hash build and exact re-score timed separately; `ExactEvaluator` precomputes directions once. |
| Only global exchange acceptance reported | Done | Per-edge exchange counters, per-slot local acceptance, replica round-trip counts, `--diag` CSV. |
| Ladder untuned | Partly | `--tune-ladder N` (equalises per-edge acceptance, endpoints fixed). Improves flatness, **did not improve objective** on 16×16. Stress needs ≫16 replicas (128 → ~70 % exchange acc.). |
| Statistically separated RNG streams | Done | xoshiro256** `jump()` streams (non-overlapping 2^128 apart) for replicas, exchange and calibration. |
| Missing sparse soft-penalty baseline | Done | `solve_sparse_sa` (CSR, rank-one penalty delta); identical to dense SA bit-for-bit (tested). |
| Fair multi-seed benchmarks, equal budgets | Partly | `multiseed` mode (per-seed rows, best/mean/median/sd, `--match-time`). One instance, 12 seeds so far; need ≥30 seeds, more instances, time-to-target. **Finding: sparse SA is competitive with / better than PT at equal time on 16×16.** |
| Input validation (M ≥ N, `n_side²` overflow, NaN) | Done | `validate_wake_config`, `validate_turbine_count`, checked in every solver; CLI numeric parsing rejects non-finite/trailing junk; `main` catches and exits 2. Tested. |
| B&B tolerance qualification | Done (documented) | `kBbTol` named and reported; certificate is "to tolerance". Interval/exact arithmetic not done. |
| Packaging: README paths vs archive, build, tests, CI, pinned deps | Done | `src/ scripts/ tests/ results/` layout, CMake + CTest, Makefile, GitHub Actions (GCC/Clang, ASan/UBSan, TSan), `requirements.txt`. **CI not executed on GitHub; Clang not tested locally. No LICENSE added (your choice).** |
| Config not preserved in CSV | Done | Seed, D, pitch, Ct, k, rose, tail_frac in every row. Compiler/CPU manifest not yet written. |
| Kernel validated only against itself | Done | 668-case quadrature reference (`refcheck`), closed-form tests, wind-direction geometry test. |
| Reproducibility across builds | Done (new finding) | FMA contraction changed PT trajectories (16×16 seed 1: 5.297 vs 5.121); fixed with `-ffp-contract=off`. |
| Speed-loss proxy ≠ power; linear vs RSS superposition; constant Ct | **Open** | Phase I: pairwise cubic power-loss weights, nonlinear power-curve evaluator, `Ct(v)`. |
| Truncation error certificate meaningful at large M | **Open** | Needs target-η rebuild loop (`B_K + Kτ ≤ η`) and the `+ g` solver-gap bound with B&B/relaxation for small N. |
| Reproduce a published benchmark instance | **Open** | Needs the paper's coefficients/instances. |
| Competitive exact/MIQP baseline, 30+ seeds, real wind data | **Open** | |

## Second review (v2) and v3 progress

| v2 finding | Status | Evidence |
|---|---|---|
| **P0** Clang CI broken (502 `-Wsign-conversion`) | Done | Reproduced with Clang 18 (502, same count); `-Wno-sign-conversion` for Clang only; 13/13 ctest pass on GCC 13 and Clang 18 with `-Werror`. |
| **P0** Malformed CSV (unquoted `T=[a,b]` in `note`) | Done | `csv_q` quoting for all string fields; `tests/check_csv.py` in ctest (bench + multiseed); committed CSVs regenerated. |
| Input validation gaps (`sscanf` trailing junk, narrowing, negative unsigned) | Done | Checked `integer(k, d, lo, hi)` / `num(...)` with range errors; strict `--rose`/`--instances`; 3 new rejection tests. |
| **P1** SA time target fixed to first PT seed (SA got 8–26 % more time) | Done | Per-seed pilot-based matching; achieved SA/PT time ratio 0.981 over 30 seeds. |
| **P1** λ tuned on the evaluation data | Done | Tuning on a different instance (14×14) and seeds; PT `rounds` tuned the same way. |
| **P1** 12 seeds, no significance | Done (1 instance) | 30 seeds, Welch p, bootstrap CI. **Not robust:** two runs of the same protocol gave p = 0.007 and p = 0.075 (SA step counts depend on wall-clock). Verdict: SA at least as good as PT, practically equal in power (0.045 pp). More instances still needed. |
| **P2** Error-controlled truncation (`B_K + Kτ ≤ η`) | Done (tooling) | `truncsweep --eta-list`; sweep of bound vs actual error vs memory. Finding: certificate is 17–60× loose and unaffordable at 50k scale. |
| **P3** PT stress mixing | Diagnosed, **not solved** | Replica-scaling study: exchange acceptance ↑ (13→87 %) but objective worse at fixed work and 0 round trips. |
| **P4** Physical power evaluator (cubic pairwise loss, nonlinear power curve, Ct(v), RSS) | Done (evaluator + objective) | `power_model.hpp` (linear + RSS, power curve, Ct curve; hand-computed tests); `--objective power` with a verified tail bound; `proxycheck` experiments (ranking, optimisation, direct nonlinear SA at 9×9). Open: Ct(v) and RSS *inside* the optimised objective; validation against a published turbine/site. |
| **P5** Published-benchmark reproduction | Open | Needs the paper's instances/coefficients. |
| **P6** 30+ seeds on several instances, MIQP/exact baseline, real wind data | Open | One instance done. |
| **P5.1** Reproduce Windfarm A/B published values | Done (A4, A7, A9, B7); **B9 discrepancy found** | `wflo paper`, `docs/PAPER_REPRODUCTION.md`. Model = authors' code (not the paper's printed formulas). A7 optimum proved (4662.06). B 9×9: 11470.44 > published 11423, verified with the authors' own code. |
| **P5.2** Multi-instance PT vs SA, frozen hyper-parameters, held-out instances | Partly | Penalty-sensitivity data on A7/A9/B9 collected (oracle-tuned SA ties PT; untuned SA fails). Synthetic families 32×32, 64×64 and a tuning/test split on the paper instances still to do. |
| P5.3–P5.5 physical evaluation of the paper layouts, scaling/approximation, Alltwalis | Open | Alltwalis needs the prohibited-site masks (figure only; ask authors). |
