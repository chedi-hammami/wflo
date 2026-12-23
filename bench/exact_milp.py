"""Exact optimum of  max  diag*M - sum_{i<j} w_ij x_i x_j,  sum x = M  via an independent MILP (HiGHS).
Linearisation: y_ij >= x_i + x_j - 1, y_ij >= 0 (valid because w_ij >= 0 and we minimise)."""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

def solve_exact(diag, W, M, time_limit=600, mip_rel_gap=0.0):
    n = W.shape[0]
    Ws = W + W.T
    pairs = [(i, j, Ws[i, j]) for i in range(n) for j in range(i + 1, n) if Ws[i, j] > 0]
    ne = len(pairs)
    c = np.concatenate([np.zeros(n), [w for _, _, w in pairs]])
    A = lil_matrix((ne + 1, n + ne))
    lb = np.full(ne + 1, -np.inf); ub = np.zeros(ne + 1)
    for e, (i, j, _) in enumerate(pairs):
        A[e, i] = 1; A[e, j] = 1; A[e, n + e] = -1; ub[e] = 1          # x_i + x_j - y_e <= 1
    A[ne, :n] = 1; lb[ne] = ub[ne] = M                                   # sum x = M
    integrality = np.concatenate([np.ones(n), np.zeros(ne)])
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lb, ub), integrality=integrality,
               bounds=Bounds(np.zeros(n + ne), np.ones(n + ne)),
               options=dict(time_limit=time_limit, mip_rel_gap=mip_rel_gap, disp=False))
    x = np.round(res.x[:n]).astype(int)
    return x, diag * M - res.fun, res
