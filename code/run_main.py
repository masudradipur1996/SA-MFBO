#!/usr/bin/env python3
"""Serial entry point for local runs (one job at a time). Use hpc_run/ for
parallel execution.

Examples
--------
Quick installation check:
    python3 run_main.py --quick

One SA-MFBO setting in the two-level regime:
    python3 run_main.py --methods SA-MFBO --benchmarks Forrester1 --seeds 2

Three-level regime on one benchmark:
    python3 run_main.py --regime 3level --benchmarks Hartmann6 --seeds 2

Completed runs are skipped when the command is run again.
"""
from __future__ import annotations
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402 (config must be imported before torch)

from hpc_run.job_manager import build_grid, filter_missing, summarize_status, dispatch  # noqa: E402
from benchmark.registry import REGISTRY, suite  # noqa: E402
from algorithm.registry import ALL_METHODS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regime", choices=["2level", "3level"], default=config.DEFAULT_REGIME,
                    help="Fidelity regime; benchmarks expose the matching published level set.")
    ap.add_argument("--methods", nargs="+", default=config.DEFAULT_METHODS, choices=ALL_METHODS)
    ap.add_argument("--benchmarks", nargs="+", default=None, choices=list(REGISTRY),
                    help="Default: the full suite for the chosen regime.")
    ap.add_argument("--seeds", type=int, default=config.DEFAULT_SEEDS)
    ap.add_argument("--seed-base", type=int, default=config.DEFAULT_SEED_BASE)
    ap.add_argument("--budget", type=float, default=None,
                    help="Override the per-benchmark protocol budget (rarely needed).")
    ap.add_argument("--cost", type=float, default=config.DEFAULT_CHEAP_COST,
                    help="2-level regime only: override the LOW-fidelity cost "
                         "(rho sensitivity). Default: the benchmark's own ladder.")
    ap.add_argument("--results-dir", default=None,
                    help="Default: output/results/<regime>.")
    ap.add_argument("--quick", action="store_true",
                    help="Tiny smoke run: Random + SF-LogEI on Forrester, 2 seeds.")
    ap.add_argument("--status", action="store_true", help="Print grid status and exit.")
    ap.add_argument("--no-resume", action="store_true",
                    help="Re-run even jobs that already completed.")
    args = ap.parse_args()

    config.apply_regime(args.regime)
    benchmarks = args.benchmarks or suite(args.regime)
    methods, seeds_n = args.methods, args.seeds
    if args.quick:
        methods, benchmarks, seeds_n = ["Random", "SF-LogEI"], ["Forrester1"], 2

    seeds = [args.seed_base + i for i in range(seeds_n)]
    results_dir = args.results_dir or config.results_dir(args.regime)
    os.makedirs(results_dir, exist_ok=True)

    grid = build_grid(methods, benchmarks, seeds)
    if args.status:
        print(summarize_status(grid, results_dir))
        return
    jobs = grid if args.no_resume else filter_missing(grid, results_dir)
    budget_map = {b: args.budget for b in benchmarks} if args.budget else {}
    # Serial execution. Use hpc_run/ for parallel runs.
    dispatch(jobs, results_dir, budget_map, args.cost, rho=None, workers=1)


if __name__ == "__main__":
    main()
