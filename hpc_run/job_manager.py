"""Builds the (method, benchmark, seed) job grid, finds the jobs that have
not completed (from the status markers written by RunLogger), and runs
them in parallel. Interrupted campaigns resume from the missing jobs.
"""
from __future__ import annotations
import functools
import os
import sys
import time
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402 (config must be imported before torch)

from algorithm.core.logging_utils import RunLogger, status_of  # noqa: E402
from benchmark.registry import build_benchmark, default_budget, init_budget, NDIM, DISPATCH_LAST  # noqa: E402
from algorithm.registry import get_run_fn, SPEED_RANK  # noqa: E402


def job_sort_key(j):
    from algorithm.registry import DISPATCH_RANK
    return (j["benchmark"] in DISPATCH_LAST,
            DISPATCH_RANK.get(j["method"], 5),
            NDIM.get(j["benchmark"], 0), j["seed"])


def build_grid(methods, benchmarks, seeds):
    """Job grid in dispatch order: XGBoost benchmarks last; otherwise faster
    methods first and ascending dimension within each method.
    """
    grid = [{"method": m, "benchmark": b, "seed": s}
            for m in methods for b in benchmarks for s in seeds]
    grid.sort(key=job_sort_key)
    return grid


def filter_missing(grid, results_dir, include_failed: bool = True):
    """Return the jobs without an 'ok' status marker. If `include_failed`,
    jobs that failed earlier are retried as well.
    """
    missing = []
    for job in grid:
        st = status_of(results_dir, job["method"], job["benchmark"], job["seed"])
        if st == "pending" or (include_failed and st == "fail"):
            missing.append(job)
    return missing


def summarize_status(grid, results_dir):
    from collections import Counter
    counts = Counter(status_of(results_dir, j["method"], j["benchmark"], j["seed"]) for j in grid)
    return dict(counts)


def _execute_one(job, results_dir, budget_map, cheap_cost, target_cost_kwargs, rho):
    method, benchmark, seed = job["method"], job["benchmark"], job["seed"]
    try:
        return _execute_one_inner(job, results_dir, budget_map, cheap_cost,
                                  target_cost_kwargs, rho)
    except Exception as e:  # noqa: BLE001
        # A failure before the RunLogger exists (for example a missing
        # dependency) still writes a .fail marker and does not stop the pool.
        import json as _json
        import traceback as _tb
        st = os.path.join(results_dir, "status")
        os.makedirs(st, exist_ok=True)
        marker = os.path.join(st, f"{method}__{benchmark}__seed{seed}.fail")
        try:
            with open(marker, "w") as f:
                _json.dump({"status": "fail", "stage": "setup",
                            "error": repr(e), "traceback": _tb.format_exc()}, f)
        except OSError:
            pass
        return job, "fail", {"error": repr(e)}


def _execute_one_inner(job, results_dir, budget_map, cheap_cost, target_cost_kwargs, rho):
    method, benchmark, seed = job["method"], job["benchmark"], job["seed"]
    regime = os.environ.get("SAMBO_FIDELITY_REGIME", "2level")
    config.apply_regime(regime)
    problem = build_benchmark(benchmark, seed=seed, regime=regime)
    budget = budget_map.get(benchmark) or default_budget(benchmark)
    os.environ["SAMBO_INIT_BUDGET"] = str(init_budget(benchmark))
    run_fn = get_run_fn(method)
    fids = problem.fidelities()
    logger = RunLogger(results_dir, method, benchmark, seed,
                        meta={"budget": budget, "cheap_cost": cheap_cost, "rho": rho,
                              "regime": regime, "fidelities": list(fids),
                              "costs": {str(k): v for k, v in problem.COSTS[regime].items()}})
    try:
        kwargs = {"low_fidelity": fids[0], "target_fidelity": fids[-1]}
        if len(fids) == 3:
            kwargs["medium_fidelity"] = fids[1]
        if method in ("DiscrepancyBO", "DiscrepancyBO-TR"):
            kwargs["rho_min"] = rho  # relative-reduction fidelity-gate threshold (--rho)
        final, payload = run_fn(problem, budget, cheap_cost, seed, logger, **kwargs)
        logger.finish_ok(final, payload)
        return job, "ok", final
    except Exception as e:  # noqa: BLE001 (one failed run must not stop the pool)
        logger.finish_fail(e)
        return job, "fail", {"error": str(e)}


def _indexed_execute(jobs, results_dir, budget_map, cheap_cost, rho, idx):
    return idx, _execute_one(jobs[idx], results_dir, budget_map, cheap_cost, None, rho)


def _preload_heavy_stack():
    """Import the numerical stack once in the dispatcher before forking, so
    that workers inherit the loaded modules instead of importing them again.
    """
    import importlib
    missing = []
    for mod in ("torch", "gpytorch", "botorch", "scipy", "sklearn", "cma",
                "xgboost", "LassoBench"):
        try:
            importlib.import_module(mod)
        except Exception as e:
            missing.append(f"{mod} ({e})")
    from algorithm import registry as _areg
    for m in _areg.ALL_METHODS:
        try:
            _areg.get_run_fn(m)          # imports every algorithm module
        except Exception as e:
            missing.append(f"method {m} ({e})")
    if missing:
        print("[preload] WARNING -- unavailable at launch (their jobs will be "
              "marked .fail and retried on the next launch after you install "
              "the package):\n           " + "\n           ".join(missing),
              flush=True)


def _worker_init():
    # env thread caps are inherited, but re-assert torch's runtime setting
    import torch
    try:
        torch.set_num_threads(int(os.environ.get("SAMBO_THREADS_PER_WORKER", "1")))
    except Exception:
        pass


def dispatch(jobs, results_dir, budget_map, cheap_cost, rho, workers=1,
             start_method=None, progress_every: int = 1):
    """Run `jobs` (a list of {method, benchmark, seed} dicts), in parallel if
    workers > 1, printing a progress line per completed job.
    """
    if start_method is None:
        # Workers are forked by default so that they inherit the preloaded
        # modules. Set SAMBO_START_METHOD=spawn on platforms without fork.
        start_method = os.environ.get("SAMBO_START_METHOD",
                                      "fork" if sys.platform.startswith("linux") else "spawn")
    n = len(jobs)
    if n == 0:
        print("Nothing to do -- all jobs already completed.")
        return
    print(f"Total jobs: {n}  |  workers={workers}  |  threads/worker="
          f"{os.environ.get('SAMBO_THREADS_PER_WORKER', '1')}  |  start_method={start_method}")

    if workers <= 1:
        for i in range(n):
            job, status, info = _execute_one(jobs[i], results_dir, budget_map, cheap_cost, None, rho)
            print(f"  [progress] {i + 1}/{n} done  ({status}: {job['method']}/{job['benchmark']}/seed{job['seed']})",
                  flush=True)
        return

    if start_method == "fork":
        _preload_heavy_stack()
    ctx = get_context(start_method)
    done = 0
    t0 = time.time()
    with ctx.Pool(processes=workers, initializer=_worker_init) as p:
        worker = functools.partial(_indexed_execute, jobs, results_dir, budget_map, cheap_cost, rho)
        for idx, (job, status, info) in p.imap_unordered(worker, range(n)):
            done += 1
            if done % progress_every == 0 or done == n:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-9)
                eta = (n - done) / max(rate, 1e-9)
                print(f"  [progress] {done}/{n} done  ({status}: {job['method']}/{job['benchmark']}/"
                      f"seed{job['seed']})  elapsed={elapsed:.0f}s  eta={eta:.0f}s", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Job grid status / resume check")
    ap.add_argument("--methods", nargs="+", default=config.DEFAULT_METHODS)
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=config.DEFAULT_SEEDS)
    ap.add_argument("--seed-base", type=int, default=config.DEFAULT_SEED_BASE)
    ap.add_argument("--results-dir", default=config.RESULTS_DIR)
    ap.add_argument("--check", action="store_true", help="print status summary and exit")
    args = ap.parse_args()

    seeds = [args.seed_base + i for i in range(args.seeds)]
    grid = build_grid(args.methods, args.benchmarks, seeds)
    summary = summarize_status(grid, args.results_dir)
    print(f"Grid size: {len(grid)}  |  status: {summary}")
    missing = filter_missing(grid, args.results_dir)
    print(f"Missing/failed jobs: {len(missing)}")
