#!/usr/bin/env python3
"""Per-benchmark effect sizes vs every baseline: median regret ratio with
bootstrap 95% CI, and rank-biserial correlation from the Wilcoxon statistic.
Writes effect_sizes_<regime>.csv to output/statistics/."""
import argparse, csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from analysis import common
from analysis.statistics.wilcoxon_holm import final_by_seed

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="2level", choices=["2level", "3level"])
    ap.add_argument("--target", default="SA-MFBO")
    a = ap.parse_args()
    rdir = common.results_dir(a.regime)
    rng = np.random.default_rng(0)
    rows = []
    for base in [m for m in common.MAIN_METHODS if m != a.target]:
        for bench in common.suite_for(a.regime):
            t, b = final_by_seed(rdir, a.target, bench), final_by_seed(rdir, base, bench)
            seeds = sorted(set(t) & set(b))
            if len(seeds) < 5:
                continue
            xt = np.array([t[s] for s in seeds]); xb = np.array([b[s] for s in seeds])
            boots = []
            for _ in range(2000):
                idx = rng.integers(0, len(seeds), len(seeds))
                boots.append(np.median(xt[idx]) / max(np.median(xb[idx]), 1e-15))
            d = xt - xb
            n_pos, n_neg = int((d < 0).sum()), int((d > 0).sum())  # xt lower = target wins
            rbc = (n_pos - n_neg) / max(n_pos + n_neg, 1)
            rows.append(dict(baseline=base, benchmark=common.DISPLAY[bench], n=len(seeds),
                             ratio=float(np.median(xt) / max(np.median(xb), 1e-15)),
                             ratio_lo=float(np.percentile(boots, 2.5)),
                             ratio_hi=float(np.percentile(boots, 97.5)),
                             rank_biserial=float(rbc)))
    out = common.out_dir("statistics"); os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"effect_sizes_{a.regime}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("wrote", path, f"({len(rows)} rows)")
