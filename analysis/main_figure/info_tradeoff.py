#!/usr/bin/env python3
import argparse
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullLocator

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # run from the repository root

from analysis import common  # noqa: E402
from analysis.plot_style import style_of, TEXTW_IN  # noqa: E402
from analysis.main_figure._shared import save_both  # noqa: E402

BENCH = [
    ("XGBoost20", 20),
    ("Rosenbrock20", 20),
    ("RastriginSR20", 20),
    ("RastriginSR50", 50),
    ("MFB7Region50", 50),
    ("Rosenbrock100", 100),
    ("RastriginSR100", 100),
    ("LassoDNA180", 180),
]

LOCAL_METHOD = "SA-MFBO"
LOCAL_ARM = "A"          # direction arm tag in the SA-MFBO round logs
GLOBAL_METHOD = "MF-MES"


def _split_base(rdir):
    """common.results_dir() may return the regime root or already the
    .../raw folder; normalise to (base_dir) so base/raw and base/status
    both resolve correctly either way."""
    if os.path.basename(os.path.normpath(rdir)) == "raw":
        return os.path.dirname(os.path.normpath(rdir))
    return rdir


def round_productivity(raw_dir, status_dir, method, bench, arm=None):
    """Fraction of (method's, optionally arm-filtered) rounds in which the
    incumbent (simple_regret) strictly improved, pooled over all seeds."""
    improvements, rounds = 0, 0
    pattern = f"{raw_dir}/{method}__{bench}__seed*.jsonl"
    files = glob.glob(pattern)
    if not files:
        return np.nan, 0, 0
    for f in files:
        stem = os.path.basename(f)[:-6]
        status = f"{status_dir}/{stem}.ok"
        if not os.path.exists(status):
            continue
        prev = None
        for line in open(f):
            try:
                e = json.loads(line)
            except Exception:
                continue
            if e.get("event") != "round":
                continue
            sr = e.get("simple_regret")
            if sr is None or not np.isfinite(sr):
                continue
            if arm is not None and str(e.get("arm", "")).upper() != arm:
                prev = sr  # keep incumbent tracking through other-arm rounds
                continue
            if prev is not None:
                rounds += 1
                if sr < prev - 1e-12:
                    improvements += 1
            prev = sr
    if rounds == 0:
        return np.nan, 0, len(files)
    return improvements / rounds, rounds, len(files)


def make_figure(regime):
    print(f"GENERATING INFO_TRADEOFF {regime}  [script version: bottom-legend-v3]")

    rdir = common.results_dir(regime)
    base = _split_base(rdir)
    raw_dir = os.path.join(base, "raw")
    status_dir = os.path.join(base, "status")
    print(f"  raw_dir:    {os.path.abspath(raw_dir)}")
    print(f"  status_dir: {os.path.abspath(status_dir)}")

    n_json = len(glob.glob(f"{raw_dir}/*.jsonl"))
    if n_json == 0:
        raise SystemExit(
            f"\nERROR: '{raw_dir}' contains 0 .jsonl files.\n"
            "This script reads raw per-round logs from the campaign output "
            "tree, which lives on the HPC cluster only. Run it there.\n"
        )
    print(f"  found {n_json} .jsonl files")

    local, glob_ = {}, {}
    for bench, d in BENCH:
        rl, nl, fl = round_productivity(raw_dir, status_dir, LOCAL_METHOD, bench, arm=LOCAL_ARM)
        rg, ng, fg = round_productivity(raw_dir, status_dir, GLOBAL_METHOD, bench, arm=None)
        local.setdefault(d, []).append(rl)
        glob_.setdefault(d, []).append(rg)
        print(f"  {bench:16s} d={d:4d}  local={rl:.3f} (n={nl:5d}, files={fl})"
              f"   global={rg:.3f} (n={ng:5d}, files={fg})")

    dims = sorted(local)
    local_med = [np.nanmedian(local[d]) for d in dims]
    glob_med = [np.nanmedian(glob_[d]) for d in dims]

    fig, ax = plt.subplots(figsize=(TEXTW_IN, 2.6))


    ax.fill_between(dims, glob_med, local_med, color="0.85", zorder=0,
                    label="productivity gap")

    for series, med, color_key, label, marker in [
        (local, local_med, LOCAL_METHOD,
         "local directional information (SA-MFBO direction-arm rounds)", "s"),
        (glob_, glob_med, GLOBAL_METHOD,
         "global surrogate refinement (MF-MES rounds)", "o"),
    ]:
        color = style_of(color_key)["color"]
        ax.plot(dims, med, "-", color=color, lw=1.8,
                marker=marker, ms=4.5, label=label, zorder=3)
        for d in dims:
            for v in series[d]:
                if np.isfinite(v):
                    ax.scatter(d, v, s=10, facecolors="white",
                               edgecolors=color, linewidths=0.7, zorder=4)

    # Print the value of the near-zero line just above it.
    for d, v in zip(dims, glob_med):
        ax.annotate(f"{v:.3f}", (d, v), textcoords="offset points",
                    xytext=(0, 7), ha="center", va="bottom", fontsize=9.5,
                    color=style_of(GLOBAL_METHOD)["color"],
                    bbox=dict(facecolor="white", edgecolor="none",
                              pad=0.5, alpha=0.85))

    ax.set_xscale("log")
    ax.set_xlim(18, 200)
    ax.set_xticks(dims)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel("dimension $d$", fontsize=13)
    ax.set_ylabel("per-round productivity", fontsize=13)
    ax.set_ylim(-0.06, 0.9)

    handles, labels = ax.get_legend_handles_labels()
    order = [1, 2, 0]  # local, global, shaded-gap patch last
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              fontsize=10, loc="lower left",
              bbox_to_anchor=(0.0, -0.42, 1.0, 0.12),
              mode="expand", ncol=3, frameon=True,
              columnspacing=1.2, handlelength=1.4)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.44)  # extra room below the x-axis label
    save_both(fig, f"info_tradeoff_{regime}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime", default="2level", choices=["2level", "3level"])
    args = parser.parse_args()
    make_figure(args.regime)


if __name__ == "__main__":
    main()