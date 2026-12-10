"""Live progress display, read from the status markers written by RunLogger."""
from __future__ import annotations
import argparse
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from algorithm.core.logging_utils import status_of  # noqa: E402


def snapshot(methods, benchmarks, seeds, results_dir):
    done = defaultdict(lambda: defaultdict(int))
    failed = defaultdict(lambda: defaultdict(int))
    for m in methods:
        for b in benchmarks:
            for s in seeds:
                st = status_of(results_dir, m, b, s)
                if st == "ok":
                    done[m][b] += 1
                elif st == "fail":
                    failed[m][b] += 1

    total_expected = len(methods) * len(benchmarks) * len(seeds)
    total_done = sum(done[m][b] for m in methods for b in benchmarks)
    total_failed = sum(failed[m][b] for m in methods for b in benchmarks)

    print("=" * 72)
    print(f"  PROGRESS  {total_done}/{total_expected} ok   "
          f"({100 * total_done / max(1, total_expected):.1f}%)   "
          f"failed: {total_failed}   pending: {total_expected - total_done - total_failed}")
    print("=" * 72)

    print("\nBy METHOD:")
    for m in methods:
        d = sum(done[m][b] for b in benchmarks)
        tot = len(benchmarks) * len(seeds)
        bar = "#" * int(30 * d / max(1, tot))
        print(f"  {m:10} {d:4d}/{tot:<4d} [{bar:<30}]")

    print("\nBy BENCHMARK:")
    for b in benchmarks:
        d = sum(done[m][b] for m in methods)
        tot = len(methods) * len(seeds)
        bar = "#" * int(30 * d / max(1, tot))
        print(f"  {b:26} {d:4d}/{tot:<4d} [{bar:<30}]")

    print(f"\nMETHOD x BENCHMARK (done/{len(seeds)}):")
    header = "  " + " " * 12 + "".join(f"{b[:11]:>12}" for b in benchmarks)
    print(header)
    for m in methods:
        row = f"  {m:12}"
        for b in benchmarks:
            row += f"{done[m][b]:>8}/{len(seeds):<3}"
        print(row)
    print()
    return total_done, total_expected


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=config.DEFAULT_METHODS)
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=config.DEFAULT_SEEDS)
    ap.add_argument("--seed-base", type=int, default=config.DEFAULT_SEED_BASE)
    ap.add_argument("--results-dir", default=os.path.join(config.RESULTS_DIR, os.environ.get("SAMBO_FIDELITY_REGIME", "2level")))
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=int, default=10)
    args = ap.parse_args()

    seeds = [args.seed_base + i for i in range(args.seeds)]
    if not args.watch:
        snapshot(args.methods, args.benchmarks, seeds, args.results_dir)
    else:
        try:
            while True:
                os.system("clear")
                print(f"(refresh {args.interval}s, Ctrl+C to stop)  {time.strftime('%H:%M:%S')}")
                d, t = snapshot(args.methods, args.benchmarks, seeds, args.results_dir)
                if d >= t:
                    print("ALL JOBS COMPLETE.")
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\n(monitor stopped; jobs keep running in the background)")
