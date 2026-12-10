#!/usr/bin/env python3
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import (
    FuncFormatter,
    MaxNLocator,
    NullFormatter,
    NullLocator,
    StrMethodFormatter,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from analysis import common  # noqa: E402
from analysis.plot_style import style_of, TEXTW_IN  # noqa: E402


LOG_FLOOR = 1e-12

DEFAULT_METHODS = [
    "Random",
    "CMA-ES",
    "SF-LogEI",
    "TuRBO",
    "SF-MES",
    "MF-MES",
    "rMFBO",
    "CAGES",
    "SA-MFBO",
]

FIDELITY_METHODS = [
    "MF-MES",
    "rMFBO",
    "CAGES",
    "SA-MFBO",
]

DISPLAY_OVERRIDE = {
    "Forrester1": "Forrester-1",
    "Hartmann6": "Hartmann-6",
    "Borehole8": "Borehole-8",
    "XGBoost12": "XGBoost-12",
    "XGBoost20": "XGBoost-20",
    "Rosenbrock20": "Rosenbrock-20",
    "RastriginSR20": "Rastrigin-SR-20",
    "RastriginSR50": "Rastrigin-SR-50",
    "MFB7Region50": "MFB7 (region-biased)-50",
    "Rosenbrock100": "Rosenbrock-100",
    "RastriginSR100": "Rastrigin-SR-100",
    "LassoDNA180": "Lasso-DNA-180",
}


def bench_title(bench: str) -> str:
    return DISPLAY_OVERRIDE.get(bench, common.DISPLAY.get(bench, bench))


def selected_regimes(regime: str):
    return ["2level", "3level"] if regime == "all" else [regime]


def save_both(fig, stem: str):
    out_dir = os.path.abspath(common.out_dir("main_figures"))
    os.makedirs(out_dir, exist_ok=True)

    pdf = os.path.join(out_dir, f"{stem}.pdf")
    png = os.path.join(out_dir, f"{stem}.png")

    for path in (pdf, png):
        if os.path.exists(path):
            os.remove(path)

    fig.savefig(
        pdf,
        format="pdf",
        bbox_inches="tight",
        facecolor="white",
        transparent=False,
    )

    fig.savefig(
        png,
        format="png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        transparent=False,
    )

    plt.close(fig)

    print(f"Saved PDF -> {pdf}")
    print(f"Saved PNG -> {png}")


def log_tick_formatter(y, _pos=None):
    if y <= 0 or not np.isfinite(y):
        return ""

    exp = int(np.floor(np.log10(y)))
    mant = y / (10.0 ** exp)

    if np.isclose(mant, 1.0, rtol=0.0, atol=1e-8):
        return rf"$10^{{{exp}}}$"

    if np.isclose(mant, 2.0, rtol=0.0, atol=1e-8):
        return rf"$2\times10^{{{exp}}}$"

    if np.isclose(mant, 5.0, rtol=0.0, atol=1e-8):
        return rf"$5\times10^{{{exp}}}$"

    return ""


def remove_minor_ticks(ax):
    ax.minorticks_off()

    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())

    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.set_xticks([], minor=True)
    ax.set_yticks([], minor=True)

    ax.tick_params(
        axis="both",
        which="minor",
        bottom=False,
        top=False,
        left=False,
        right=False,
        length=0,
    )


def nice_log_limits(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    values = values[values > 0]

    if values.size == 0:
        return 1e-3, 1e0

    lo, hi = np.percentile(values, [1, 99])

    lo = max(LOG_FLOOR, lo / 1.35)
    hi = hi * 1.35

    if hi <= lo:
        hi = lo * 10.0

    if hi / lo < 8.0:
        center = np.sqrt(lo * hi)
        lo = center / 6.0
        hi = center * 6.0

    lo_exp = int(np.floor(np.log10(lo)))
    hi_exp = int(np.ceil(np.log10(hi)))

    return 10.0 ** lo_exp, 10.0 ** hi_exp


def clean_log_ticks(lo, hi, max_ticks=6):
    ticks = []

    lo_exp = int(np.floor(np.log10(lo))) - 1
    hi_exp = int(np.ceil(np.log10(hi))) + 1

    for exp in range(lo_exp, hi_exp + 1):
        for mant in (1.0, 2.0, 5.0):
            tick = mant * (10.0 ** exp)
            if lo <= tick <= hi:
                ticks.append(tick)

    ticks = sorted(set(ticks))

    if not ticks:
        return [lo, hi]

    if len(ticks) <= max_ticks:
        return ticks

    power_ticks = []

    for tick in ticks:
        exp = int(np.floor(np.log10(tick)))
        mant = tick / (10.0 ** exp)

        if np.isclose(mant, 1.0, rtol=0.0, atol=1e-8):
            power_ticks.append(tick)

    if len(power_ticks) >= 3:
        return power_ticks

    idx = np.linspace(0, len(ticks) - 1, max_ticks).round().astype(int)
    return [ticks[i] for i in idx]


def choose_axis_scale(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    values = values[values > 0]

    if values.size == 0:
        return "log"

    lo, hi = np.percentile(values, [2, 98])

    if lo <= 0:
        return "linear"

    return "linear" if hi / lo < 6.0 else "log"


def apply_y_axis(ax, values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        remove_minor_ticks(ax)
        return

    scale = choose_axis_scale(values)

    if scale == "log":
        lo, hi = nice_log_limits(values)

        ax.set_yscale("log")
        ax.set_ylim(lo, hi)

        ticks = clean_log_ticks(lo, hi, max_ticks=6)

        ax.set_yticks(ticks, minor=False)
        ax.yaxis.set_major_formatter(FuncFormatter(log_tick_formatter))

    else:
        lo, hi = np.percentile(values, [1, 99])
        pad = 0.10 * max(hi - lo, 1e-12)

        ax.set_yscale("linear")
        ax.set_ylim(lo - pad, hi + pad)

        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune=None))

        if hi >= 100:
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        elif hi >= 10:
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
        elif hi >= 1:
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
        else:
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))

    remove_minor_ticks(ax)


def robust_matrix_filter(mat, mult=4.0):
    if mat is None or mat.shape[0] < 6:
        return mat

    final_vals = mat[:, -1]
    finite = np.isfinite(final_vals)

    if finite.sum() < 6:
        return mat

    q1, q3 = np.percentile(final_vals[finite], [25, 75])
    iqr = q3 - q1

    if iqr <= 0:
        return mat

    high = q3 + mult * iqr
    keep = finite & (final_vals <= high)

    if keep.sum() >= max(3, mat.shape[0] // 2):
        removed = mat.shape[0] - keep.sum()

        if removed:
            print(f"Removed {removed} extreme seed trajectory/trajectories.")

        return mat[keep]

    return mat


def robust_vector_filter(values, mult=4.0):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size < 6:
        return values

    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1

    if iqr <= 0:
        return values

    low = max(0.0, q1 - mult * iqr)
    high = q3 + mult * iqr

    filtered = values[(values >= low) & (values <= high)]

    if filtered.size >= max(3, values.size // 2):
        removed = values.size - filtered.size

        if removed:
            print(f"Removed {removed} extreme outlier(s).")

        return filtered

    return values


def mean_ci_95(mat):
    mat = np.asarray(mat, dtype=float)

    mid = np.nanmean(mat, axis=0)
    n = mat.shape[0]

    if n < 2:
        return mid, mid.copy(), mid.copy()

    se = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(n)
    h = 1.96 * se

    return mid, mid - h, mid + h


def format_panel(ax, title):
    ax.set_title(title, pad=6)
    ax.set_xlabel("")
    ax.set_ylabel("")

    remove_minor_ticks(ax)

    ax.grid(True, which="major", alpha=0.24, linewidth=0.55)
    ax.grid(False, which="minor")


def add_shared_labels_and_legend(
        fig,
        axes,
        ylabel,
        xlabel=None,
        legend_handles=None,
        legend_labels=None,
        ncol=9,
):
    fig.subplots_adjust(
        left=0.085,
        right=0.995,
        top=0.970,
        bottom=0.175,
        hspace=0.45,
        wspace=0.42,
    )

    if ylabel:
        fig.text(
            0.020,
            0.550,
            ylabel,
            rotation=90,
            va="center",
            ha="center",
            fontsize=10.5,
        )

    if xlabel:
        fig.text(
            0.500,
            0.090,
            xlabel,
            va="center",
            ha="center",
            fontsize=10.5,
        )

    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="lower center",
            ncol=min(len(legend_labels), ncol),
            frameon=True,
            bbox_to_anchor=(0.5, 0.015),
            handlelength=1.8,
            columnspacing=1.2,
        )