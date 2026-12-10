#!/usr/bin/env python3
"""Mean inference-regret convergence, full suite, one panel per benchmark.
Usage: python3 analysis/main_figure/infremean.py [--regime 2level|3level] [--methods ...]"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from analysis import common
from analysis.plot_style import save_fig

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="2level", choices=["2level", "3level"])
    ap.add_argument("--methods", nargs="+", default=common.MAIN_METHODS)
    a = ap.parse_args()
    fig = common.convergence_grid_figure(a.regime, a.methods, "ir", "mean", "Mean".lower())
    save_fig(fig, common.out_dir("main_figures"), "infremean_" + a.regime)
