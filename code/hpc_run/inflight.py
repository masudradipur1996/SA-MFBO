#!/usr/bin/env python
"""Progress of every run that has started but not finished.
  --full     one row per job: method, benchmark, seed, spent/budget, %,
             rounds, runtime so far, minutes since the last log update
  --active   only jobs updated in the last 15 minutes
"""
import glob, json, os, sys, time
FULL, ACTIVE = "--full" in sys.argv, "--active" in sys.argv

def scan(path):
    budget, spent, rounds, elapsed = None, 0.0, 0, 0.0
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try: e = json.loads(line)
                except json.JSONDecodeError: continue
                if e.get("event") == "start": budget = (e.get("meta") or {}).get("budget")
                if "spent" in e: spent = e["spent"]
                if "elapsed_s" in e: elapsed = e["elapsed_s"]
                if e.get("event") == "round": rounds = e.get("round", rounds)
    except OSError: return None
    return budget, spent, rounds, elapsed

def hm(s): return f"{int(s//3600)}h{int(s%3600//60):02d}m"

rows, now = [], time.time()
for regime in ("2level", "3level"):
    st = f"output/results/{regime}/status"
    done = {f.rsplit(".",1)[0] for f in os.listdir(st)} if os.path.isdir(st) else set()
    for p in glob.glob(f"output/results/{regime}/raw/*.jsonl"):
        stem = os.path.basename(p)[:-6]
        if stem in done: continue
        r = scan(p)
        if r is None: continue
        budget, spent, rounds, elapsed = r
        age = (now - os.path.getmtime(p)) / 60
        if ACTIVE and age > 15: continue
        m, b, sd = stem.split("__")
        rows.append((regime, m, b, sd.replace("seed",""), budget or 0, spent,
                     100*spent/budget if budget else float("nan"), rounds, elapsed, age))

print(f"{'ACTIVE' if ACTIVE else 'IN-FLIGHT'} RUNS: {len(rows)}   ({time.strftime('%H:%M:%S')})")
if FULL:
    print(f"{'reg':6s} {'method':22s} {'benchmark':16s} {'seed':4s} {'spent/budget':>13s} {'%':>6s} {'rnd':>4s} {'runtime':>8s} {'upd':>7s}")
    for r in sorted(rows, key=lambda r: (r[1], r[2], r[3])):
        print(f"{r[0][:6]:6s} {r[1]:22s} {r[2]:16s} {r[3]:4s} {r[5]:6.1f}/{r[4]:<6.0f} {r[6]:6.1f} {r[7]:4d} {hm(r[8]):>8s} {r[9]:6.1f}m")
else:
    by = {}
    for r in rows: by.setdefault((r[0], r[2]), []).append(r)
    print(f"{'regime':8s} {'benchmark':16s} {'running':>7s} {'min%':>6s} {'med%':>6s} {'max%':>6s} {'stale>15m':>9s}")
    for (rg, b), v in sorted(by.items()):
        p = sorted(x[6] for x in v); stale = sum(1 for x in v if x[9] > 15)
        print(f"{rg:8s} {b:16s} {len(v):7d} {p[0]:6.1f} {p[len(p)//2]:6.1f} {p[-1]:6.1f} {stale:9d}")
