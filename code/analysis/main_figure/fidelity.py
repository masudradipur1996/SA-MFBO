#!/usr/bin/env python3
"""Stacked fidelity-allocation bars: % of total budget spent per level.
Usage: python3 analysis/main_figure/fidelity.py [--regime ...] [--methods ...]"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from analysis import common
from analysis.plot_style import save_fig, TEXTW_IN

_LEVEL_COLORS = {0.2: "#56B4E9", 0.6: "#E69F00", 1.0: "#000000"}
_LEVEL_NAMES = {0.2: "low", 0.6: "mid", 1.0: "target"}

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="2level", choices=["2level", "3level"])
    ap.add_argument("--methods", nargs="+",
                    default=[m for m in common.MAIN_METHODS
                             if m not in ("Random", "CMA-ES", "SF-LogEI", "TuRBO", "SF-MES")])
    a = ap.parse_args()
    fids = (0.2, 1.0) if a.regime == "2level" else (0.2, 0.6, 1.0)
    benches = common.suite_for(a.regime)
    rdir = common.results_dir(a.regime)
    fig, ax = plt.subplots(figsize=(TEXTW_IN, 2.6))
    width = 0.8 / len(a.methods)
    xs = np.arange(len(benches))
    for i, m in enumerate(a.methods):
        bottoms = np.zeros(len(benches))
        for f in fids:
            vals = np.array([common.fidelity_spend(rdir, m, b, fids).get(round(f, 3), 0.0)
                             for b in benches])
            pos = xs + (i - len(a.methods) / 2) * width + width / 2
            ax.bar(pos, vals, width, bottom=bottoms, color=_LEVEL_COLORS[f],
                   edgecolor="white", linewidth=0.3,
                   label=_LEVEL_NAMES[f] if i == 0 else None)
            bottoms += vals
        for x in xs:  # method initial under each bar group
            ax.text(x + (i - len(a.methods) / 2) * width + width / 2, -6, m[:2],
                    ha="center", fontsize=5, rotation=90)
    ax.set_ylabel("% of total spend"); ax.set_ylim(0, 100)
    ax.set_xticks(xs); ax.set_xticklabels([common.DISPLAY[b] for b in benches],
                                          rotation=20, ha="right")
    ax.legend(title="fidelity", fontsize=6)
    fig.tight_layout()
    save_fig(fig, common.out_dir("main_figures"), "fidelity_" + a.regime)
