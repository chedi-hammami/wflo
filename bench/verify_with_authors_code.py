#!/usr/bin/env python3
"""Evaluate a layout with the AUTHORS' unmodified WindfarmQ() (arXiv:2512.17582, ref. [46]).

  git clone https://github.com/jamesshancock/WindfarmLayoutOptimization_2 /tmp/wfl2
  python3 bench/verify_with_authors_code.py --repo /tmp/wfl2 --layout results/paper_B9_best_layout.csv

Their module imports qiskit etc. at import time; we stub `includes`/`helpers` (numpy/math/matplotlib only) and
memoise their cone function purely for speed.  Their code is not redistributed here (no licence in the repo).
"""
import argparse, csv, functools, os, sys, tempfile, shutil
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--layout", help="CSV with columns farm,L,M,layout,power (as written by `wflo paper --layout-out`)")
a = ap.parse_args()
tmp = tempfile.mkdtemp()
shutil.copy(os.path.join(a.repo, "windfarmQUBO.py"), tmp)
open(os.path.join(tmp, "includes.py"), "w").write("import numpy as np, math, itertools, sys\nimport matplotlib; matplotlib.use('Agg')\nimport matplotlib.pyplot as plt\n")
open(os.path.join(tmp, "helpers.py"), "w").write("")
sys.path.insert(0, tmp)
import windfarmQUBO as w
w.cone_maker_with_radius = functools.lru_cache(maxsize=None)(w.cone_maker_with_radius)

D = [[0, 9.77, .063], [30, 8.34, .059], [60, 7.93, .055], [90, 10.18, .078], [120, 8.14, .083], [150, 8.24, .065], [180, 9.05, .114],
     [210, 11.59, .146], [240, 12.11, .121], [270, 11.90, .085], [300, 10.38, .064], [330, 8.14, .067]]
SIDE = {"A": 3940.0, "B": 7872.0}

def Qfor(farm, L, m):
    return w.WindfarmQ(dict(len_grid=L, case="NorthSea", D=D, turbine_r=82, a=0.094, m=m, E=0.0, P=[], lam1=0, lam2=0, lam3=0, box_width=SIDE[farm] / L))

for farm, L, m, pub in (("A", 4, 16, 4100), ("B", 7, 49, 10250)):
    Q = Qfor(farm, L, m); x = np.ones(L * L)
    print(f"authors' code, full grid {farm}{L}x{L}: power {-(x @ Q @ x):.4f}   published Gurobi {pub}")
if a.layout:
    for r in csv.DictReader(open(a.layout)):
        L, m = int(r["L"]), int(r["M"])
        x = np.array([int(c) for c in r["layout"]], float)
        Q = Qfor(r["farm"], L, m)
        print(f"authors' code, {r['farm']}{L}x{L}, layout with {int(x.sum())} turbines: power {-(x @ Q @ x):.4f}   (ours: {float(r['power']):.4f})")
