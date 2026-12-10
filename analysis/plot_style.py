"""Figure style shared by all plots: Times-compatible serif text with STIX
maths, TrueType font embedding, and sizes chosen for a 3.31 in column.

Each method keeps one colour and one marker in every figure. The palette
is the Okabe-Ito colour-blind-safe set.
"""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLW_IN = 3.31          # AAAI \columnwidth
TEXTW_IN = 7.0          # AAAI \textwidth (two-column span)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Nimbus Roman No9 L",
                   "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType fonts
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "lines.linewidth": 1.4, "lines.markersize": 3.5,
    "axes.linewidth": 0.6, "grid.linewidth": 0.4,
    "legend.framealpha": 0.9, "legend.handlelength": 1.6,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})

# Okabe-Ito with two extensions; SA-MFBO is black.
METHOD_STYLE = {
    "Random":               dict(color="#999999", marker="v", ls=":"),
    "CMA-ES":               dict(color="#E69F00", marker="^", ls="--"),
    "SF-LogEI":             dict(color="#56B4E9", marker="s", ls="--"),
    "TuRBO":                dict(color="#009E73", marker="D", ls="--"),
    "SF-MES":               dict(color="#F0E442", marker="P", ls="--"),
    "MF-MES":               dict(color="#0072B2", marker="o", ls="-"),
    "CAGES":                dict(color="#9467bd", marker="P", ls="-."),
    "MF-GP-UCB":            dict(color="#D55E00", marker="X", ls="-"),
    "rMFBO":                dict(color="#CC79A7", marker="*", ls="-"),
    "SA-MFBO":              dict(color="#000000", marker="p", ls="-"),
    "SA-MFBO-noScreen":     dict(color="#0072B2", marker="o", ls="--"),
    "SA-MFBO-noCorrection": dict(color="#D55E00", marker="X", ls="--"),
    "SA-MFBO-noDirection":  dict(color="#009E73", marker="D", ls="--"),
    "SA-MFBO-noValue":      dict(color="#CC79A7", marker="*", ls="--"),
}


def style_of(method: str) -> dict:
    return METHOD_STYLE.get(method, dict(color="#333333", marker=".", ls="-"))


def save_fig(fig, out_dir: str, stem: str):
    """Save the figure as PDF and PNG."""
    os.makedirs(out_dir, exist_ok=True)
    pdf = os.path.join(out_dir, f"{stem}.pdf")
    png = os.path.join(out_dir, f"{stem}.png")
    fig.savefig(pdf)
    fig.savefig(png)
    plt.close(fig)
    print(f"wrote {pdf} (+ .png)")
