#!/usr/bin/env python3
"""Optimizer wall-clock overhead per iteration (median across rounds/seeds).
Usage: python3 analysis/main_figure/clocktime.py [--regime ...] [--methods ...]"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from analysis import common
from analysis.plot_style import save_fig, style_of, TEXTW_IN

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="2level", choices=["2level", "3level"])
    ap.add_argument("--methods", nargs="+", default=common.MAIN_METHODS)
    a = ap.parse_args()
    benches = common.suite_for(a.regime)
    rdir = common.results_dir(a.regime)
    fig, ax = plt.subplots(figsize=(TEXTW_IN, 2.6))
    width = 0.8 / len(a.methods)
    xs = np.arange(len(benches))
    for i, m in enumerate(a.methods):
        med = [np.median(w) if (w := common.per_round_walltime(rdir, m, b)).size else np.nan
               for b in benches]
        ax.bar(xs + (i - len(a.methods) / 2) * width + width / 2, med, width,
               color=style_of(m)["color"], label=m)
    ax.set_yscale("log"); ax.set_ylabel("median seconds / iteration")
    ax.set_xticks(xs); ax.set_xticklabels([common.DISPLAY[b] for b in benches],
                                          rotation=20, ha="right")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(ncol=3, fontsize=6)
    fig.tight_layout()
    save_fig(fig, common.out_dir("main_figures"), "clocktime_" + a.regime)
