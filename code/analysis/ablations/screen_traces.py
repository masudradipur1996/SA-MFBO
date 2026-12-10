#!/usr/bin/env python3
"""Screen traces on the Hartmann6Screen benchmark: residual quantile q-hat
and screen weight S_m per round for each lower-fidelity source.
Usage: python3 analysis/ablations/screen_traces.py [--regime 3level]
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from analysis import common
from analysis.plot_style import save_fig, COLW_IN

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="3level", choices=["2level", "3level"])
    ap.add_argument("--bench", default="Hartmann6Screen")
    a = ap.parse_args()
    rdir = common.results_dir(a.regime)
    runs = common.discover(rdir, "SA-MFBO", a.bench)
    if not runs:
        sys.exit(f"no SA-MFBO runs for {a.bench} under {rdir}")
    fig, axes = plt.subplots(2, 1, figsize=(COLW_IN, 3.4), sharex=True)
    fields = [("S_lo", "S (irrelevant, tag 0.2)", "#D55E00"),
              ("S_md", "S (good LF, tag 0.6)", "#009E73")]
    qfields = [("q_lo", "$\\hat q$ (irrelevant)", "#D55E00"),
               ("q_md", "$\\hat q$ (good LF)", "#009E73")]
    for (fld, lab, col) in fields:
        rows = [[e.get(fld, np.nan) for e in r["rounds"]] for r in runs]
        L = min(map(len, rows))
        mat = np.array([r[:L] for r in rows], float)
        med = np.nanmedian(mat, 0)
        axes[0].plot(np.arange(L), med, color=col, label=lab, lw=1.3)
        axes[0].fill_between(np.arange(L), np.nanpercentile(mat, 25, 0),
                             np.nanpercentile(mat, 75, 0), color=col, alpha=0.15, lw=0)
    axes[0].set_ylabel("screen weight $S_m$"); axes[0].legend(fontsize=6)
    axes[0].grid(alpha=0.3)
    for (fld, lab, col) in qfields:
        rows = [[e.get(fld, np.nan) for e in r["rounds"]] for r in runs]
        L = min(map(len, rows))
        mat = np.array([r[:L] for r in rows], float)
        axes[1].plot(np.arange(L), np.nanmedian(mat, 0), color=col, label=lab, lw=1.3)
    axes[1].set_yscale("log"); axes[1].set_ylabel("conformal radius $\\hat q_m$")
    axes[1].set_xlabel("round"); axes[1].legend(fontsize=6); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    save_fig(fig, common.out_dir("ablation"), f"screen_traces_{a.regime}")
