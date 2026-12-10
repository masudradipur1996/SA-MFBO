#!/usr/bin/env python3
"""Benefit of the direction arm as a function of dimension.

For each sweep dimension d (Rosenbrock, d in {2, ..., 100}):
    benefit(d) = [AUC(value-only) - AUC(ungated)] / AUC(value-only),
where AUC is the area under the median simple-regret curve (trapezoid
rule, log10 regret) over the shared post-initialisation budget grid. The
plot marks the threshold D_MIN = 15. Confidence intervals come from a
bootstrap over seed-level curves.

Methods compared: SA-MFBO-ungated (direction arm eligible at every d) and
SA-MFBO-noDirection (value arm only).
Usage: python3 analysis/ablations/direction_benefit.py [--regime 2level]
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from analysis import common
from analysis.plot_style import save_fig, COLW_IN
from benchmark.registry import SWEEP_SUITE, NDIM, D_MIN


def auc_rows(rdir, method, bench):
    grid, mat = common.curves_on_grid(rdir, method, bench, kind="sr")
    if mat is None or mat.shape[0] == 0:
        return None, None
    return grid, np.trapezoid(np.log10(np.maximum(mat, 1e-12)), grid, axis=1)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="2level", choices=["2level", "3level"])
    a = ap.parse_args()
    rdir = common.results_dir(a.regime)
    rng = np.random.default_rng(0)
    dims, med, lo, hi = [], [], [], []
    for bench in SWEEP_SUITE:
        _, auc_v = auc_rows(rdir, "SA-MFBO-noDirection", bench)
        _, auc_f = auc_rows(rdir, "SA-MFBO-ungated", bench)
        if auc_v is None or auc_f is None:
            continue
        boots = []
        for _ in range(2000):
            v = auc_v[rng.integers(0, len(auc_v), len(auc_v))].mean()
            f = auc_f[rng.integers(0, len(auc_f), len(auc_f))].mean()
            boots.append((v - f) / max(abs(v), 1e-12))
        dims.append(NDIM[bench])
        med.append(float(np.median(boots)))
        lo.append(float(np.percentile(boots, 2.5)))
        hi.append(float(np.percentile(boots, 97.5)))
    if not dims:
        sys.exit("no sweep results yet -- run hpc_run/run_dimension_sweep.sh first")
    order = np.argsort(dims)
    dims = np.array(dims)[order]
    med, lo, hi = np.array(med)[order], np.array(lo)[order], np.array(hi)[order]
    fig, ax = plt.subplots(figsize=(COLW_IN, 2.3))
    ax.axhline(0.0, color="0.6", lw=0.7)
    ax.axvline(D_MIN, color="#D55E00", lw=1.0, ls="--")
    ax.text(D_MIN * 1.06, ax.get_ylim()[1] if med.max() > 0 else 0.02,
            f"deployed gate $D_{{\\min}}={D_MIN}$", fontsize=6, color="#D55E00")
    ax.plot(dims, med, "o-", color="#000000", lw=1.3, ms=3.5)
    ax.fill_between(dims, lo, hi, color="#000000", alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_xticks(dims)
    ax.set_xticklabels([str(d) for d in dims], fontsize=6)
    ax.minorticks_off()
    ax.set_xlabel("dimension $d$")
    ax.set_ylabel("direction-arm benefit\n(rel. AUC gain vs value-only)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig(fig, common.out_dir("ablation"), f"direction_benefit_{a.regime}")
