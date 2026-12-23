# P5.1: reproduction of the published Windfarm A/B benchmark (arXiv:2512.17582)

Reference: J. Hancock, M. Craven, C. McNeile, *Investigating methods to solve large windfarm optimization problems with a
minimum number of qubits using circuit-based quantum computers* (Dec 2025), Table 5 "Gurobi value", with the authors'
public code (`github.com/jamesshancock/WindfarmLayoutOptimization_2`, `windfarmQUBO.py`).

## 1. The published numbers come from the authors' code, not from the paper's printed formulas

Five model choices were tested against the two instances that have exactly one feasible layout (A 4×4 with M=16 and
B 7×7 with M=49), so no optimizer is involved (`bench/paper_model.py`, `wflo paper`):

| deficit | pitch | wake membership | A 4×4 | B 7×7 | |
|---|---|---|---|---|---|
| **code**: `u = v(1 − √(1−Ct)(r_t/r_w)²)` | **side/L** | **fixed ±15° cone** | **4099.7** | **10250.4** | **matches published 4100 / 10250** |
| code | side/L | `r_t + a·s` cone (paper text) | 4711.6 | 13400.9 | |
| code | side/(L−1) | ±15° | 4562.9 | 11599.4 | |
| standard Jensen `v(1 − (1−√(1−Ct))(r_t/r_w)²)` | side/L | ±15° | 4695.8 | 13006.9 | |
| standard Jensen | side/(L−1) | `r_t + a·s` cone | 5218.8 | 15259.8 | |

Consequences: (i) pitch is `side/L` (the paper's Eq. 29 says `⌊side/res⌋+1`); (ii) wake *membership* is a fixed ±15°
cone and `a` only enters the deficit; (iii) the implemented deficit multiplies **√(1−Ct)**, so it *decreases* as thrust
increases, the opposite of the Jensen model and of Eq. (6) as printed; (iv) the wind angle is the flow direction measured
counter-clockwise from +x (the compass reading gives 4358 on A 4×4). Ct is `np.interp` of the published table at v_d.
`src/paper_benchmark.hpp` implements exactly this; `tests/reference_paper.csv` (60 layouts from the independent Python model)
agrees with the C++ to 3.6e-12; the authors' own `WindfarmQ` gives 4099.6635 and 10250.3647 on the two single layouts.

## 2. Optimization instances (30 seeds; PT 16 replicas/400 rounds untuned; B&B 60 s; time-matched SA)

| instance | N, M | published | exact B&B | PT, default settings | SA, best λ (oracle-tuned) | SA, other λ tried |
|---|---|---|---|---|---|---|
| A 7×7 | 49, 16 | 4662 | **4662.0626, PROVED OPTIMAL** (9.8M nodes, 32 s) | 4662.0626 on **30/30** | 30/30 at 0.2·λ_ref | 0.05: 0/30 (mean 4630); 1.0: 0/30 (mean 4554) |
| A 9×9 | 81, 16 | 4745 | 4744.9229 (not proved in 60 s) | 4744.9229 on **30/30** (10/10 rerun) | 10/10 at 0.1·λ_ref | 0.003–0.02: 0/10; 0.05: 0/30; 0.2: 0/30; 1.0: 0/30 |
| B 9×9 | 81, 49 | 11423 | 11470.4367 (not proved in 50 s) | **11470.4367 on 20/20** | 10/10 at 0.5·λ_ref | 0.1: 0/10; 0.2: 0/20 (mean 11369); 1.0: 0/20 |

(4744.9229 rounds to the published 4745.) A and the two single-layout instances reproduce the published values.

## 3. Discrepancy: the published B 9×9 value is not optimal for the authors' own model

Three independent searches (exact B&B incumbent, PT on 20/20 seeds, tuned SA) find power **11470.4367 with exactly 49 turbines**,
47.4 (0.42 %) above the published "optimal" 11423. The layout was checked three ways: the C++ objective, the independent Python
model (`bench/paper_model.py`) and **the authors' unmodified `WindfarmQ`** (`bench/verify_with_authors_code.py`) all give 11470.4367
(`results/paper_B9_best_layout.csv`). A feasible layout beating the published optimum proves the published value is not the
maximum of this model. Candidate explanations (not resolved):

* a Gurobi time/MIP-gap limit in the original run (not stated in the paper); a 0.4 % gap is far above Gurobi's default 1e-4;
* a cardinality effect is **ruled out**: with the authors' penalty `λ(2S²−(1+4M)S)`, λ = 200, the penalised optimum is at S = 49
  (marginal gain of a 50th turbine is only +53 < 200), and no neighbouring S reproduces 11423 (S=48: 11398, S=47: 11322);
* an unreported settings difference for B 9×9 only. The authors should be asked.

I have not proved 11470.4367 optimal; it is a verified lower bound on the true optimum of the model (a certificate that 11423 is
beatable, not that 11470.4367 is the best).

## 4. What this says about PT vs SA (and what it does not)

On all three instances PT with default settings reached the best-known value on every seed, with no penalty to tune. SA reached it
only at a narrow, instance-dependent penalty (0.2, 0.1 and 0.5 times λ_ref for A7, A9, B9); one grid step either side fails on every
seed. The oracle-tuned SA ties PT, so the supported claim is **robustness (no penalty hyper-parameter), not better optima**. The tuned
values above were chosen on the same instances (an upper bound for SA); the earlier synthetic study (tuned on a separate instance)
found tuned SA at least as good as PT (p = 0.075), so the PT-vs-SA question depends on the penalty-tuning protocol and is **not** settled here.

## 5. Not done / limits

* B&B could not prove optimality for A 9×9 and B 9×9 (60 s); HiGHS MILP with `y ≥ x_i+x_j−1` did not close the gap on 49 nodes in 100 s
  (`bench/exact_milp.py`, kept as an independent cross-check, weak formulation).
* Gurobi was not available; the published value is taken from the paper's Table 5.
* Alltwalis (prohibited sites read from a figure) and the paper's quantum solvers are out of scope.
