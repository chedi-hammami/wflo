"""Re-implementation of the pairwise power objective of Hancock et al. (arXiv:2512.17582), written
from the authors' public code (github.com/jamesshancock/WindfarmLayoutOptimization_2, windfarmQUBO.py)
with switchable variants so that every ambiguity between the paper text and the code can be tested
against the published Gurobi optima.
power(x) = sum_i x_i * sum_d p_d v_d^3/3  -  sum_d sum_{(i->j)} x_i x_j (p_d/3)(v_d^3 - u_ij,d^3)"""
import math
import numpy as np

NORTH_SEA = [(0,9.77,.063),(30,8.34,.059),(60,7.93,.055),(90,10.18,.078),(120,8.14,.083),(150,8.24,.065),
             (180,9.05,.114),(210,11.59,.146),(240,12.11,.121),(270,11.90,.085),(300,10.38,.064),(330,8.14,.067)]
CT_V = [4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25]
CT_C = [0.7,0.722386304,0.773588333,0.773285946,0.767899317,0.732727569,0.688896343,0.623028669,0.500046699,
        0.373661747,0.293230676,0.238407400,0.196441644,0.163774674,0.137967245,0.117309371,0.100578122,
        0.086883163,0.075565832,0.066131748,0.058204932,0.051495998]
FARMS = {"A": dict(side=3940.0, M=16), "B": dict(side=7872.0, M=49)}
R_T, A_WAKE = 82.0, 0.094

def build_W(farm, L, deficit="code", pitch="side/L", cone="angle15", angle="math"):
    """Return (diag, W) with W[i,j] = directed wake loss coefficient of turbine i on site j (summed over directions)."""
    side = FARMS[farm]["side"]
    bw = side / L if pitch == "side/L" else side / (L - 1)
    n = L * L
    W = np.zeros((n, n))
    diag = sum(p * v**3 / 3 for _, v, p in NORTH_SEA)
    for (alpha_deg, v, p) in NORTH_SEA:
        ct = float(np.interp(v, CT_V, CT_C))
        alpha = math.radians(alpha_deg if angle == "math" else (270.0 - alpha_deg))  # 'compass': wind FROM alpha_deg
        for i in range(n):
            i0, j0 = divmod(i, L)
            for j in range(n):
                if i == j: continue
                ii, jj = divmod(j, L)
                dx, dy = (jj - j0) * bw, (ii - i0) * bw
                dist = math.hypot(dx, dy)
                theta = math.atan2(dy, dx)
                dth = math.atan2(math.sin(theta - alpha), math.cos(theta - alpha))
                if cone == "angle15":
                    inside = abs(dth) < math.radians(15) and (dx * math.cos(alpha) + dy * math.sin(alpha)) > 0
                else:  # r_t + a*s cone (paper text): inside iff perpendicular offset < wake radius
                    s = dx * math.cos(alpha) + dy * math.sin(alpha)
                    c = abs(-dx * math.sin(alpha) + dy * math.cos(alpha))
                    inside = s > 1e-9 and c < R_T + A_WAKE * s
                if not inside: continue
                rw = R_T + A_WAKE * dist
                if deficit == "code":      # u = v (1 - sqrt(1-Ct) (r/rw)^2)   <- authors' code
                    u = v * (1 - math.sqrt(1 - ct) * (R_T / rw) ** 2)
                else:                      # standard Jensen: u = v (1 - (1 - sqrt(1-Ct)) (r/rw)^2)
                    u = v * (1 - (1 - math.sqrt(1 - ct)) * (R_T / rw) ** 2)
                W[i, j] += p * (v**3 - u**3) / 3
    return diag, W

def power(diag, W, x):
    x = np.asarray(x, float)
    return diag * x.sum() - x @ W @ x
