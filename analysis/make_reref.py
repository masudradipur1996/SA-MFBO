#!/usr/bin/env python3
"""Compute a regret shift for Lasso-DNA when a run found a value better than
the offline reference. Writes output/statistics/reref.json.
"""
import glob, json, os
mins = {}
for f in glob.glob("output/results/*/raw/*__LassoDNA180__*.jsonl"):
    for line in open(f):
        try: e = json.loads(line)
        except json.JSONDecodeError: continue
        for key in ("simple_regret", "final_simple_regret"):
            v = e.get(key)
            if v is not None:
                mins["LassoDNA180"] = min(mins.get("LassoDNA180", 0.0), float(v))
os.makedirs("output/statistics", exist_ok=True)
shifts = {k: v for k, v in mins.items() if v < 0}
json.dump(shifts, open("output/statistics/reref.json", "w"), indent=1)
print("re-reference shifts:", shifts or "none needed")
