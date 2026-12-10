#!/usr/bin/env python
"""Campaign dispatcher, called by the hpc_run/*.sh wrappers.

Environment variables (all optional):
    REGIME / SAMBO_FIDELITY_REGIME   2level | 3level        (default 2level)
    CAMPAIGN_MODE   campaign | main | ablation | sweep       (default campaign)
    WORKERS         worker count (-1 = all cores)             (default 8)
    BENCHMARKS / METHODS / EXCLUDE   space-separated overrides

'campaign' combines the main grid, the ablation grid, the screening study,
and (two-level only) the dimension sweep in one queue.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    import config  # noqa: E402 (config must be imported before torch)
    regime = os.environ.get("SAMBO_FIDELITY_REGIME") or os.environ.get("REGIME", "2level")
    config.apply_regime(regime)

    from hpc_run.job_manager import build_grid, filter_missing, dispatch, job_sort_key
    from benchmark.registry import suite, SCREEN_SUITE, SWEEP_SUITE, PANEL_A
    from algorithm.registry import ABLATION_METHODS

    mode = os.environ.get("CAMPAIGN_MODE", "campaign")
    seeds = [config.DEFAULT_SEED_BASE + i for i in range(config.DEFAULT_SEEDS)]
    rd = config.results_dir(regime)
    os.makedirs(rd, exist_ok=True)

    benches = os.environ.get("BENCHMARKS", "").split() or suite(regime)
    methods = os.environ.get("METHODS", "").split() or config.DEFAULT_METHODS

    grid = []
    if mode in ("campaign", "main"):
        grid += build_grid(methods, benches, seeds)
    if mode in ("campaign", "ablation"):
        grid += build_grid(ABLATION_METHODS, benches + SCREEN_SUITE, seeds)
    if mode in ("campaign", "sweep") and regime == "2level" \
            and not os.environ.get("BENCHMARKS"):
        grid += build_grid(["SA-MFBO-ungated", "SA-MFBO-noDirection"], SWEEP_SUITE, seeds)
        grid += build_grid(["SA-MFBO-ungated"], PANEL_A, seeds)

    excl = set(os.environ.get("EXCLUDE", "").split())
    seen, uniq = set(), []
    for j in grid:
        key = (j["method"], j["benchmark"], j["seed"])
        if key in seen or j["benchmark"] in excl:
            continue
        seen.add(key)
        uniq.append(j)
    # Restore the dispatch order across the combined grid.
    uniq.sort(key=job_sort_key)

    jobs = filter_missing(uniq, rd)
    print(f"[campaign {regime}] interpreter={sys.executable}", flush=True)
    print(f"[campaign {regime}] mode={mode} grid={len(uniq)} unique, "
          f"pending={len(jobs)}", flush=True)
    dispatch(jobs, rd, {}, None, rho=None,
             workers=config.resolve_workers(int(os.environ.get("WORKERS", 8))))


if __name__ == "__main__":
    main()
