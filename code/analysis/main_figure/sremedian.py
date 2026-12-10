#!/usr/bin/env python3
"""Median simple-regret convergence, full suite, one panel per benchmark.
Usage: python3 analysis/main_figure/sremedian.py [--regime 2level|3level] [--methods ...]"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from analysis import common
from analysis.plot_style import save_fig

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="2level", choices=["2level", "3level"])
    ap.add_argument("--methods", nargs="+", default=common.MAIN_METHODS)
    a = ap.parse_args()
    fig = common.convergence_grid_figure(a.regime, a.methods, "sr", "median", "Median".lower())
    save_fig(fig, common.out_dir("main_figures"), "sremedian_" + a.regime)
