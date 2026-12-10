#!/usr/bin/env python3
"""Final simple-regret box plots (one panel per benchmark, seeds as points).
Usage: python3 analysis/main_figure/box.py [--regime ...] [--methods ...]"""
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
    ncol, nrow = 4, int(np.ceil(len(benches) / 4))
    fig, axes = plt.subplots(nrow, ncol, figsize=(TEXTW_IN, 2.1 * nrow))
    axes = np.atleast_2d(axes)
    for k, bench in enumerate(benches):
        ax = axes[k // ncol][k % ncol]
        data, labels, colors = [], [], []
        for m in a.methods:
            fe = common.final_errors(rdir, m, bench)
            if fe.size:
                data.append(np.maximum(fe, 1e-12)); labels.append(m)
                colors.append(style_of(m)["color"])
        if data:
            bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
            for patch, c in zip(bp["boxes"], colors):
                patch.set_facecolor(c); patch.set_alpha(0.5)
            for med in bp["medians"]:
                med.set_color("black")
            for i, d in enumerate(data):  # seeds as jittered points
                ax.scatter(np.full(len(d), i + 1) + np.random.default_rng(0).uniform(-0.12, 0.12, len(d)),
                           d, s=4, color=colors[i], zorder=3, alpha=0.8)
            ax.set_xticks(range(1, len(labels) + 1))
            ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=6)
        ax.set_yscale("log"); ax.grid(True, axis="y", alpha=0.3)
        ax.set_title(common.DISPLAY[bench])
        if k % ncol == 0:
            ax.set_ylabel("final simple regret")
    for k in range(len(benches), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig.tight_layout()
    save_fig(fig, common.out_dir("main_figures"), "box_" + a.regime)
