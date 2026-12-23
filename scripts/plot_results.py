#!/usr/bin/env python3
"""Plot WFLO layouts and the runtime / memory comparison.

usage: python3 scripts/plot_results.py [--dir results] [--csv results/benchmark.csv] [--multiseed results/multiseed_16x16.csv]
Writes results/layouts.png, results/runtime_memory.png and (if a multiseed CSV exists) results/multiseed.png.

NOTE: peak_rss_mb is the process high-water mark.  It is only a per-instance memory figure for rows
produced by a fresh `wflo stress` process; in `bench` it is cumulative and is therefore NOT plotted.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(s, default=float("nan")):
    try:
        return float(s)
    except (TypeError, ValueError):
        return default


def plot_layouts(rows, d):
    # (instance, grid side) for every layout file present, e.g. layout_9x9.csv
    items = []
    for name in ("9x9", "16x16"):
        p = os.path.join(d, f"layout_{name}.csv")
        if os.path.exists(p):
            items.append((name, p))
    if not items:
        print("no layout_*.csv found")
        return
    fig, axes = plt.subplots(1, len(items), figsize=(6 * len(items), 6), squeeze=False)
    for ax, (name, path) in zip(axes[0], items):
        side = int(name.split("x")[0])
        pts = read_csv(path)
        pitch = None
        cols = [int(r["col"]) for r in pts]
        rws = [int(r["row"]) for r in pts]
        ax.scatter([c for r in range(side) for c in range(side)], [r for r in range(side) for c in range(side)],
                   s=6, c="lightgray", zorder=1, label="candidate cells")
        ax.scatter(cols, rws, s=140, c="tab:blue", edgecolors="k", zorder=2, label=f"turbines (M={len(pts)})")
        obj = next((r["best_obj"] for r in rows if r["instance"] == name and r["solver"] == "csr_pt"), "")
        ax.set_title(f"{name} grid  |  PT best wake loss = {fnum(obj):.4f}" if obj else f"{name} grid")
        ax.set_aspect("equal")
        ax.set_xlim(-0.7, side - 0.3)
        ax.set_ylim(-0.7, side - 0.3)
        ax.set_xlabel("column (east)")
        ax.set_ylabel("row (north)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8)
    fig.tight_layout()
    out = os.path.join(d, "layouts.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("wrote", out)


def plot_runtime_memory(rows, d):
    insts = []
    for r in rows:
        if r["instance"] not in insts:
            insts.append(r["instance"])
    solvers = ["exact_bb", "dense_sa", "sparse_sa", "csr_pt"]
    colors = {"exact_bb": "tab:green", "dense_sa": "tab:orange", "sparse_sa": "tab:olive", "csr_pt": "tab:blue"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))

    # runtime: dense_sa = the lambda sweep (sum of all penalty settings), others one row each
    width = 0.2
    for k, s in enumerate(solvers):
        ys = []
        for inst in insts:
            t = sum(fnum(r["runtime_total_s"], 0.0) for r in rows if r["instance"] == inst and r["solver"] == s)
            ys.append(t if t > 0 else float("nan"))
        a1.bar([i + (k - 1.5) * width for i in range(len(insts))], ys, width, label=s, color=colors[s])
    a1.set_yscale("log")
    a1.set_xticks(range(len(insts)))
    a1.set_xticklabels(insts, rotation=15)
    a1.set_ylabel("wall time [s] (SA rows = whole lambda sweep; PT = end-to-end)")
    a1.set_title("Runtime per solver")
    a1.legend()
    a1.grid(axis="y", alpha=0.3)

    # memory: CSR graph vs dense QUBO vs the (optional) hash lookup (measured sizes, not RSS)
    csr = [next(fnum(r["csr_mb"]) for r in rows if r["instance"] == i) for i in insts]
    dense = [next(fnum(r["dense_qubo_mb"]) for r in rows if r["instance"] == i) for i in insts]
    w = 0.27
    xs = range(len(insts))
    a2.bar([i - w / 2 for i in xs], dense, w, label="dense QUBO (N^2 * 8 B)", color="tab:red")
    a2.bar([i + w / 2 for i in xs], csr, w, label="CSR (head,to,weight)", color="tab:blue")
    a2.set_yscale("log")
    a2.set_xticks(list(xs))
    a2.set_xticklabels(insts, rotation=15)
    a2.set_ylabel("MB (decimal)")
    a2.set_title("Graph storage: CSR vs dense QUBO")
    a2.legend()
    a2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(d, "runtime_memory.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("wrote", out)


def plot_trunc(path, d):
    rows = read_csv(path)
    by = {}
    for r in rows:
        by.setdefault(fnum(r["eps"]), []).append(r)
    eps = sorted(by, reverse=True)
    mean = lambda xs: sum(xs) / len(xs)
    err = [mean([fnum(r["exact_model_obj"]) - fnum(r["best_obj"]) for r in by[e]]) for e in eps]
    bound = [fnum(by[e][0]["bound_topk"]) + fnum(by[e][0]["tail_term"]) for e in eps]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.loglog(eps, bound, "o-", label="certified bound  B_K + K*tau")
    ax.loglog(eps, [max(x, 1e-4) for x in err], "s-", label="actual error  F_exact - F_stored")
    ax.invert_xaxis()
    ax.set_xlabel("epsilon (pruning threshold)")
    ax.set_ylabel("objective units")
    ax.set_title(f"Truncation: bound vs actual error ({rows[0]['instance']}, M={rows[0]['M']})")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    out = os.path.join(d, "truncation.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("wrote", out)


def plot_multiseed(path, d):
    rows = [r for r in read_csv(path) if r["instance"].startswith("ms_")]
    groups = {}
    for r in rows:
        key = r["solver"] + (":" + r["param"] if r["solver"] == "sparse_sa" else "")
        v = fnum(r["best_obj"])
        if v == v:
            groups.setdefault(key, []).append(v)
    keys = sorted(groups, key=lambda k: sum(groups[k]) / len(groups[k]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot([groups[k] for k in keys], showmeans=True)
    ax.set_xticks(range(1, len(keys) + 1))
    ax.set_xticklabels(keys)
    for i, k in enumerate(keys, 1):
        ax.scatter([i] * len(groups[k]), groups[k], s=10, alpha=0.5, c="k", zorder=3)
    ax.set_ylabel("best objective over one run (lower is better)")
    ax.set_title(f"{rows[0]['instance']}  N={rows[0]['N']} M={rows[0]['M']}  ({len(groups[keys[0]])} seeds)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(d, "multiseed.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--multiseed", default=None)
    a = ap.parse_args()
    rows = read_csv(a.csv or os.path.join(a.dir, "benchmark.csv"))
    plot_layouts(rows, a.dir)
    plot_runtime_memory(rows, a.dir)
    ms = a.multiseed or os.path.join(a.dir, "multiseed_16x16.csv")
    if os.path.exists(ms):
        plot_multiseed(ms, a.dir)
    tr = os.path.join(a.dir, "truncsweep_40x40.csv")
    if os.path.exists(tr):
        plot_trunc(tr, a.dir)
