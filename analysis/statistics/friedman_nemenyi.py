#!/usr/bin/env python3
"""Friedman omnibus test across benchmarks followed by a Nemenyi
critical-difference diagram (Demsar, 2006) of mean ranks over per-benchmark
mean final errors; emitted at final budget and at 50% budget.
Writes cd_diagram_{final,half}_<regime>.{pdf,png} + friedman_<regime>.txt."""
import argparse, os, sys
import numpy as np
from scipy.stats import friedmanchisquare
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from analysis import common
from analysis.plot_style import save_fig
from benchmark.registry import GROUPS

Q_ALPHA_05 = {2: 1.960, 3: 2.344, 4: 2.569, 5: 2.728, 6: 2.850,
              7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def error_at(rdir, method, bench, frac):
    grid, mat = common.curves_on_grid(rdir, method, bench, kind="sr")
    if mat is None:
        return np.nan
    j = min(len(grid) - 1, int(round(frac * (len(grid) - 1))))
    return float(mat[:, j].mean())


def cd_plot(avg_ranks, cd, title):
    import matplotlib.pyplot as plt
    order = sorted(avg_ranks, key=avg_ranks.get)
    k = len(order)
    lo = np.floor(min(avg_ranks.values())); hi = np.ceil(max(avg_ranks.values()))
    fig, ax = plt.subplots(figsize=(6.8, 0.42 * k + 1.5))
    ax.set_xlim(lo - 0.3, hi + 0.3); ax.set_ylim(0, k + 2.5)
    ax.spines[["left", "right", "bottom"]].set_visible(False)
    ax.xaxis.tick_top(); ax.set_xticks(np.arange(lo, hi + 1))
    ax.get_yaxis().set_visible(False)
    ax.plot([lo, lo + cd], [k + 1.8, k + 1.8], lw=2.5, color="k")
    ax.text(lo + cd / 2, k + 2.1, f"CD = {cd:.2f}", ha="center")
    for i, m in enumerate(order):
        y = k - i; r = avg_ranks[m]
        side, x_lab = (("right", lo - 0.25) if i < k / 2 else ("left", hi + 0.25))
        ax.plot([r, r, x_lab], [k + 1.2, y, y], lw=0.8, color="k")
        ax.text(x_lab, y, f"{m} ({r:.2f})", ha=side, va="center", fontsize=7)
    ax.axhline(k + 1.2, color="k", lw=0.8)
    # clique bars: groups within one CD of each other are not distinguishable
    ranks = sorted(avg_ranks.values())
    cliques, start = [], 0
    while start < k:
        end = start
        while end + 1 < k and ranks[end + 1] - ranks[start] <= cd:
            end += 1
        if end > start:
            cliques.append((ranks[start], ranks[end]))
        start += 1
    merged = []
    for c in cliques:
        if merged and c[1] <= merged[-1][1]:
            continue
        merged.append(c)
    for j, (a_, b_) in enumerate(merged):
        ax.plot([a_ - 0.05, b_ + 0.05], [k + 0.85 - 0.28 * j] * 2, lw=2.5,
                color="0.35", solid_capstyle="round")
    ax.set_title(title, fontsize=8)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="2level", choices=["2level", "3level"])
    ap.add_argument("--methods", nargs="+", default=common.MAIN_METHODS)
    a = ap.parse_args()
    rdir = common.results_dir(a.regime)
    benches = common.suite_for(a.regime)
    out = common.out_dir("statistics"); os.makedirs(out, exist_ok=True)
    report = []
    for tag, frac in (("final", 1.0), ("half", 0.5)):
        E = np.array([[error_at(rdir, m, b, frac) for m in a.methods] for b in benches])
        keep = ~np.isnan(E).any(axis=1)
        E = E[keep]
        if E.shape[0] < 3:
            report.append(f"[{tag}] fewer than 3 complete benchmarks -- skipped")
            continue
        ranks = np.apply_along_axis(lambda r: np.argsort(np.argsort(r)) + 1.0, 1, E)
        avg = {m: float(ranks[:, i].mean()) for i, m in enumerate(a.methods)}
        stat, p = friedmanchisquare(*[E[:, i] for i in range(E.shape[1])])
        k, N = len(a.methods), E.shape[0]
        cd = Q_ALPHA_05[min(k, 10)] * np.sqrt(k * (k + 1) / (6.0 * N))
        report.append(f"[{tag}] Friedman chi2={stat:.2f} p={p:.4g} over N={N} "
                      f"benchmarks; CD(0.05)={cd:.2f}; ranks: " +
                      ", ".join(f"{m}={avg[m]:.2f}" for m in sorted(avg, key=avg.get)))
        fig = cd_plot(avg, cd, f"Nemenyi CD, {tag} budget ({a.regime})")
        save_fig(fig, out, f"cd_diagram_{tag}_{a.regime}")
    # Mean ranks per benchmark group.
    for gname in ("low", "medium", "high", "direction", "unreliable", "real"):
        gb = [b for b in GROUPS.get(gname, []) if b in benches]
        if len(gb) < 2:
            continue
        E = np.array([[error_at(rdir, m, b, 1.0) for m in a.methods] for b in gb])
        keep = ~np.isnan(E).any(axis=1)
        E = E[keep]
        if E.shape[0] < 2:
            report.append(f"[group {gname}] insufficient complete benchmarks")
            continue
        ranks = np.apply_along_axis(lambda r: np.argsort(np.argsort(r)) + 1.0, 1, E)
        avg = {m: float(ranks[:, i].mean()) for i, m in enumerate(a.methods)}
        report.append(f"[group {gname}, N={E.shape[0]}] ranks: " +
                      ", ".join(f"{m}={avg[m]:.2f}" for m in sorted(avg, key=avg.get)))
    path = os.path.join(out, f"friedman_{a.regime}.txt")
    open(path, "w").write("\n".join(report) + "\n")
    print("\n".join(report))
