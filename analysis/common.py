"""Loaders and curve utilities shared by the figure and statistics scripts.
Reads the per-round JSONL logs under output/results/<regime>/raw/.

Conventions:
  * the x-axis is the budget spent after the shared initialisation;
  * simple regret uses the running best observed target-fidelity value;
  * inference regret uses the logged `inference_regret` field. Random
    search and CMA-ES have no surrogate, so their inference regret equals
    their simple regret.
"""
from __future__ import annotations
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark.registry import REGISTRY, DISPLAY, EXP_SUITE, SUITE_3LEVEL, NDIM, \
    default_budget  # noqa: E402
from analysis.plot_style import style_of, save_fig, COLW_IN, TEXTW_IN  # noqa: E402

FMAX = {}
for _n, _e in REGISTRY.items():
    _f = _e["cls"].fmax
    FMAX[_n] = _f if _f is not None else np.nan
OPT_BUDGET = {n: default_budget(n) for n in REGISTRY}
MAIN_METHODS = ["Random", "CMA-ES", "SF-LogEI", "TuRBO", "SF-MES",
                "MF-MES", "rMFBO", "CAGES", "SA-MFBO"]
ABLATION_METHODS = ["SA-MFBO", "SA-MFBO-noScreen", "SA-MFBO-noCorrection",
                    "SA-MFBO-noDirection", "SA-MFBO-noValue"]


def results_dir(regime: str) -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = os.path.join(root, "output", "results", regime, "raw")
    # fallback: files directly under output/results/<regime>/
    return d if os.path.isdir(d) else os.path.join(root, "output", "results", regime)


def out_dir(kind: str) -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "output", kind)


def discover(rdir, method, bench):
    runs = []
    for f in sorted(glob.glob(os.path.join(rdir, f"{method}__{bench}__seed*.jsonl"))):
        try:
            ev = [json.loads(l) for l in open(f) if l.strip()]
        except Exception:
            continue
        ip = [e for e in ev if e.get("event") == "init_point"]
        rd = [e for e in ev if e.get("event") == "round"]
        if rd:
            runs.append({"init": ip, "rounds": rd,
                         "seed": int(re.search(r"seed(\d+)", f).group(1))})
    return runs


def reference_value(bench):
    """Reference value (fmax) used to compute the regret of a benchmark."""
    return FMAX[bench]


def _trajectory(run, fmax, kind="sr"):
    t0 = run["init"][-1]["spent"] if run["init"] else 0.0
    xs, ys = [0.0], []
    b0 = max((e["best_hf"] for e in run["init"] if e.get("best_hf") is not None),
             default=None)
    if b0 is None:
        xs = []
    else:
        ys.append(abs(fmax - b0))
    for e in run["rounds"]:
        sr = abs(e.get("simple_regret", np.nan))
        if kind == "ir":
            v = e.get("inference_regret")
            sr = abs(v) if v is not None and np.isfinite(v) else sr
        xs.append(e["spent"] - t0)
        ys.append(sr)
    xs = np.asarray(xs, float)
    ys = np.minimum.accumulate(np.asarray(ys, float)) if kind == "sr" \
        else np.asarray(ys, float)
    return xs, ys


def curves_on_grid(rdir, method, bench, kind="sr", npts=260):
    runs = discover(rdir, method, bench)
    if not runs:
        return None, None
    fmax = reference_value(bench)
    grid = np.linspace(0.0, OPT_BUDGET[bench], npts)
    rows = []
    for r in runs:
        xs, ys = _trajectory(r, fmax, kind)
        if len(xs) == 0:
            continue
        idx = np.clip(np.searchsorted(xs, grid, side="right") - 1, 0, len(ys) - 1)
        rows.append(ys[idx])
    return grid, (np.vstack(rows) if rows else None)


def final_errors(rdir, method, bench):
    runs = discover(rdir, method, bench)
    fmax = reference_value(bench)
    out = []
    for r in runs:
        xs, ys = _trajectory(r, fmax, "sr")
        if len(ys):
            out.append(ys[-1])
    return np.asarray(out)


def per_round_walltime(rdir, method, bench):
    """Median seconds of optimizer overhead per round, per seed."""
    med = []
    for r in discover(rdir, method, bench):
        ts = [e["elapsed_s"] for e in r["rounds"]]
        if len(ts) >= 2:
            med.append(float(np.median(np.diff(ts))))
    return np.asarray(med)


def fidelity_spend(rdir, method, bench, fids):
    """Fraction of TOTAL spend (init included) per fidelity tag."""
    spend = {round(f, 3): 0.0 for f in fids}

    def add(f, c):
        key = min(spend, key=lambda t: abs(t - f))
        spend[key] += c

    for r in discover(rdir, method, bench):
        prev = 0.0
        for e in r["init"]:
            c = e["spent"] - prev
            prev = e["spent"]
            add(e.get("fidelity", 1.0), max(c, 0.0))
        for e in r["rounds"]:
            c = e.get("cost", 0) or 0
            if "cost_lo" in e:  # SA-MFBO splits a round across arms
                add(fids[0], e.get("cost_lo") or 0)
                if len(fids) == 3:
                    add(fids[1], e.get("cost_md") or 0)
                add(1.0, (e.get("cost_hi") or 0))
            else:
                add(e.get("fidelity", 1.0), c)
    tot = sum(spend.values())
    return {k: (100 * v / tot if tot else 0.0) for k, v in spend.items()}


def mean_ci(mat, level=95):
    from scipy import stats
    n = mat.shape[0]
    m = mat.mean(0)
    if n < 2:
        return m, np.zeros_like(m)
    h = stats.t.ppf(0.5 + level / 200, n - 1) * mat.std(0, ddof=1) / np.sqrt(n)
    return m, h


def median_ci(mat, level=95, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = mat.shape[0]
    med = np.median(mat, 0)
    if n < 3:
        return med, med.copy(), med.copy()
    idx = rng.integers(0, n, (B, n))
    boot = np.median(mat[idx, :], 1)
    return med, np.percentile(boot, (100 - level) / 2, 0), \
        np.percentile(boot, 100 - (100 - level) / 2, 0)


def suite_for(regime):
    return EXP_SUITE if regime == "2level" else SUITE_3LEVEL


def convergence_grid_figure(regime, methods, kind, stat, title_stat):
    """Shared builder for the four convergence figures (sr/ir x median/mean)."""
    import matplotlib.pyplot as plt
    benches = suite_for(regime)
    rdir = results_dir(regime)
    ncol = 4
    nrow = int(np.ceil(len(benches) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(TEXTW_IN, 1.9 * nrow))
    axes = np.atleast_2d(axes)
    for k, bench in enumerate(benches):
        ax = axes[k // ncol][k % ncol]
        plotted = False
        for m in methods:
            grid, mat = curves_on_grid(rdir, m, bench, kind)
            if mat is None or mat.shape[0] == 0:
                continue
            st = style_of(m)
            if stat == "median":
                mid, lo, hi = median_ci(mat)
            else:
                mid, h = mean_ci(mat)
                lo, hi = mid - h, mid + h
            ax.plot(grid, np.maximum(mid, 1e-12), color=st["color"], ls=st["ls"],
                    label=m, lw=1.2)
            ax.fill_between(grid, np.maximum(lo, 1e-12), np.maximum(hi, 1e-12),
                            color=st["color"], alpha=0.15, lw=0)
            plotted = True
        ax.set_yscale("log")
        ax.set_title(DISPLAY[bench])
        ax.grid(True, alpha=0.3)
        if k // ncol == nrow - 1:
            ax.set_xlabel("budget spent (TF equivalents)")
        if k % ncol == 0:
            lbl = "simple regret" if kind == "sr" else "inference regret"
            ax.set_ylabel(f"{title_stat} {lbl}")
        if not plotted:
            ax.text(0.5, 0.5, "no results yet", ha="center", va="center",
                    transform=ax.transAxes, fontsize=7, color="0.5")
    for k in range(len(benches), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    handles, labels = None, None
    for row in axes:
        for ax in row:
            h, l = ax.get_legend_handles_labels()
            if len(l) > (0 if labels is None else len(labels)):
                handles, labels = h, l
    if labels:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 9),
                   bbox_to_anchor=(0.5, -0.04), frameon=True)
    fig.tight_layout()
    return fig
