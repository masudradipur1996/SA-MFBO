"""Protocol consistency tests. Run before launching:
    PYTHONWARNINGS=ignore python3 tests/test_protocol.py [output/results/2level/raw]
Checks (1) benchmark optima against literature values, (2) the cost
model, (3) the initial budget per benchmark, and (4) for every existing
run log, that the reported cumulative spend equals the sum of the
per-query costs.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config  # noqa: E402
import torch  # noqa: E402
from benchmark.registry import EXP_SUITE, REGISTRY, build_benchmark, init_budget  # noqa: E402

CHEAP_COST = 0.1  # lower-fidelity cost in the two-level regime
FAILURES = []


def check(name, cond):
    print(f"  [{'ok' if cond else 'FAIL'}] {name}")
    if not cond:
        FAILURES.append(name)


def test_optima():
    refs = {"Forrester1": 6.020740, "Branin2": -0.397887, "Hartmann6": 3.322368,
            "Rosenbrock100": 0.0, "RastriginSR100": 0.0}
    xstars = {
        "Forrester1": [0.757249],
        "Branin2": [-3.141593, 12.275],
        "Hartmann6": [0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573],
        "Rosenbrock100": [1.0] * 100,
        "RastriginSR100": [0.1] * 100,
    }
    for b, ref in refs.items():
        p = build_benchmark(b, seed=0)
        x = torch.tensor([xstars[b]], dtype=torch.double)
        v = float(p._true_value(x, torch.tensor([1.0], dtype=torch.double)))
        check(f"{b}: value at x* matches fmax ({v:.4f} vs {ref:.4f})", abs(v - ref) < 1e-3)
        check(f"{b}: registry fmax matches literature", abs(p.fmax - ref) < 1e-3)


def test_cost_model():
    p = build_benchmark("Branin2", seed=0)
    c_lo = float(p.cost(torch.tensor([0.2], dtype=torch.double), CHEAP_COST))
    c_hi = float(p.cost(torch.tensor([1.0], dtype=torch.double), CHEAP_COST))
    check(f"cost(0.2) == 0.1 (got {c_lo:.4f})", abs(c_lo - 0.1) < 1e-9)
    check(f"cost(1.0) == 1.0 (got {c_hi:.4f})", abs(c_hi - 1.0) < 1e-9)


def test_budgets():
    for b in EXP_SUITE:
        e = REGISTRY[b]
        ndim = e["kwargs"].get("ndim") or e["cls"].ndim
        if ndim >= 50:
            want = (150, 20)
        elif ndim >= 15:
            want = (120, 25)
        else:
            want = (80, 25)
        check(f"{b}: budget/init = {want}", (e["default_budget"], init_budget(b)) == want)


def check_spend_consistency(results_dir):
    logs = sorted(glob.glob(os.path.join(results_dir, "*.jsonl")))
    if not logs:
        print("  (no run logs found; spend check skipped)")
        return
    for f in logs:
        ev = [json.loads(l) for l in open(f) if l.strip()]
        total = sum(e["spent"] - prev for prev, e in
                    zip([0.0] + [x["spent"] for x in ev if x.get("event") == "init_point"][:-1],
                        [x for x in ev if x.get("event") == "init_point"]))
        rounds = [e for e in ev if e.get("event") == "round"]
        total += sum(e.get("cost", 0.0) or 0.0 for e in rounds)
        reported = rounds[-1]["spent"] if rounds else total
        name = os.path.basename(f)
        check(f"{name}: sum(costs) == reported spend "
              f"({total:.3f} vs {reported:.3f})", abs(total - reported) < 1e-6)


if __name__ == "__main__":
    results = sys.argv[1] if len(sys.argv) > 1 else "output/results/2level/raw"
    print("Benchmark optima:")
    test_optima()
    print("Cost model:")
    test_cost_model()
    print("Budgets:")
    test_budgets()
    print(f"Spend consistency ({results}):")
    check_spend_consistency(results)
    print(f"\n{'ALL CHECKS PASSED' if not FAILURES else f'{len(FAILURES)} FAILURES'}")
    sys.exit(1 if FAILURES else 0)
