#!/usr/bin/env bash
cd "$(dirname "$0")/.."
python - "$@" <<'EOF'
import glob, json, os, sys, time
sys.path.insert(0, os.getcwd())
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import config
from hpc_run.job_manager import build_grid
from benchmark.registry import suite, SCREEN_SUITE, SWEEP_SUITE, PANEL_A, default_budget
from algorithm.registry import ABLATION_METHODS
SEEDS = [config.DEFAULT_SEED_BASE + i for i in range(config.DEFAULT_SEEDS)]

def full_grid(regime):
    g = build_grid(config.DEFAULT_METHODS, suite(regime), SEEDS)
    g += build_grid(ABLATION_METHODS, suite(regime) + SCREEN_SUITE, SEEDS)
    if regime == "2level":
        g += build_grid(["SA-MFBO-ungated", "SA-MFBO-noDirection"], SWEEP_SUITE, SEEDS)
        g += build_grid(["SA-MFBO-ungated"], PANEL_A, SEEDS)
    return {(j["method"], j["benchmark"], j["seed"]) for j in g}

def scan(p):
    budget, spent, rnd, el = None, 0.0, 0, 0.0
    try:
        for line in open(p):
            try: e = json.loads(line)
            except Exception: continue
            if e.get("event") == "start": budget = (e.get("meta") or {}).get("budget")
            if "spent" in e: spent = e["spent"]
            if "elapsed_s" in e: el = e["elapsed_s"]
            if e.get("event") == "round": rnd = e.get("round", rnd)
    except OSError: return None
    return budget, spent, rnd, el

want = sys.argv[1] if len(sys.argv) > 1 else None
regimes = [want] if want else ["2level", "3level"]
now = time.time()
active_rows, remaining_by_bench = [], {}
print("=" * 104)
for r in regimes:
    grid = full_grid(r)
    st = f"output/results/{r}/status"
    ok = {f[:-3] for f in os.listdir(st) if f.endswith(".ok")} if os.path.isdir(st) else set()
    fails = len(glob.glob(st + "/*.fail"))
    done = {k for k in grid if f"{k[0]}__{k[1]}__seed{k[2]}" in ok}
    active, act_spent, act_left = set(), 0.0, 0.0
    for p in glob.glob(f"output/results/{r}/raw/*.jsonl"):
        stem = os.path.basename(p)[:-6]
        m, b, sd = stem.split("__"); key = (m, b, int(sd[4:]))
        if key in done or key not in grid or (now - os.path.getmtime(p)) / 60 > 15:
            continue
        res = scan(p)
        if res is None: continue
        budget, spent, rnd, el = res
        bud = budget or default_budget(b)
        active.add(key); act_spent += spent; act_left += max(bud - spent, 0)
        active_rows.append((r, m, b, str(key[2]), spent, bud - spent, bud,
                            100*spent/bud if bud else 0, rnd, el, (now-os.path.getmtime(p))/60))
    queued = grid - done - active
    q_budget = sum(default_budget(b) for (_, b, _) in queued)
    for (_, b, _) in queued:
        remaining_by_bench.setdefault(b, [0, 0.0])
        remaining_by_bench[b][0] += 1; remaining_by_bench[b][1] += default_budget(b)
    for (_, b, _) in active:
        remaining_by_bench.setdefault(b, [0, 0.0])
        remaining_by_bench[b][0] += 1
    for row in active_rows:
        if row[0] == r: remaining_by_bench[row[2]][1] += row[5]
    print(f"  {r.upper():7s} COMPLETED {len(done):5d}/{len(grid)} ({100*len(done)/len(grid):5.1f}%)  "
          f"ACTIVE {len(active):3d}  QUEUED {len(queued):4d}  failed: {fails}")
    print(f"          budget in active runs: spent {act_spent:8.1f} | remaining {act_left:8.1f}   "
          f"|   untouched budget in queue: {q_budget:9.1f}")
print("=" * 104)
print("  REMAINING WORK BY BENCHMARK (active + queued jobs, budget units left):")
for b, (n, bud) in sorted(remaining_by_bench.items(), key=lambda kv: -kv[1][1]):
    print(f"    {b:16s} jobs left {n:4d}   budget left {bud:9.1f}")
print("=" * 104)
print(f"  ACTIVE JOBS: {len(active_rows)}   ({time.strftime('%H:%M:%S')})")
print(f"  {'reg':6s} {'method':22s} {'benchmark':16s} {'seed':4s} {'done':>7s} {'left':>7s} {'%':>6s} {'rnd':>4s} {'runtime':>8s} {'upd':>6s}")
for x in sorted(active_rows, key=lambda x: -x[7]):
    print(f"  {x[0][:6]:6s} {x[1]:22s} {x[2]:16s} {x[3]:4s} {x[4]:7.1f} {x[5]:7.1f} {x[7]:6.1f} "
          f"{x[8]:4d} {int(x[9]//3600)}h{int(x[9]%3600//60):02d}m {x[10]:5.1f}m")
EOF
