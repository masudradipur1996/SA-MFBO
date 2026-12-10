"""LassoBench DNA (d = 180): weighted-Lasso hyperparameter tuning.

Wraps LassoBench (Sehic, Gramfort, Salmon and Nardi, AutoML-Conf 2022;
github.com/ksehic/LassoBench), RealBenchmark('DNA',
mf_opt='discrete_fidelity'). LassoBench defines five fidelities as
coordinate-descent tolerances [0.2, 0.1, 1e-2, 1e-3, 1e-4]; tolerance 1e-4
is the target.
    two-level:   tolerances {0.2, 1e-4}        tags {0.2, 1.0}
    three-level: tolerances {0.2, 1e-2, 1e-4}  tags {0.2, 0.6, 1.0}

Costs follow the common ladder {0.1, sqrt(0.1), 1.0}, which is the ladder
used for the experiments in the paper. If a file
benchmark/lasso_dna_costs.json exists, the measured wall-clock ratios it
contains are used instead; `python -m benchmark.lasso_dna --calibrate`
writes that file.

Objective: LassoBench returns a cross-validation loss to minimise, which
is negated here. REFERENCE_VALUE is the best value from an offline random
search with coordinate refinement at the target fidelity
(`python -m benchmark.lasso_dna --reference`).
"""
from __future__ import annotations
import json
import os
import warnings
import numpy as np
import torch
from .base import Benchmark, TAG_LOW, TAG_MID, TAG_TARGET

_COSTS_FILE = os.path.join(os.path.dirname(__file__), "lasso_dna_costs.json")
_TOL_INDEX = {TAG_LOW: 0, TAG_MID: 2, TAG_TARGET: 4}  # index into [0.2, 0.1, 1e-2, 1e-3, 1e-4]

REFERENCE_VALUE = -0.019172410890578306  # offline reference value


def _load_costs():
    if os.path.exists(_COSTS_FILE):
        raw = json.load(open(_COSTS_FILE))
        return {float(k): float(v) for k, v in raw.items()}
    warnings.warn("lasso_dna_costs.json not found: using the common cost ladder "
                  "(0.1, sqrt(0.1), 1.0).")
    return {TAG_LOW: 0.1, TAG_MID: 0.1 ** 0.5, TAG_TARGET: 1.0}


class LassoDNA180(Benchmark):
    name = "LassoDNA180"
    ndim = 180
    # If no reference value is set, regret is measured against 0.
    fmax = REFERENCE_VALUE if REFERENCE_VALUE is not None else 0.0
    noise_sd = 0.0  # deterministic cross-validation criterion

    def __init__(self, seed: int = 0, regime: str = "2level"):
        super().__init__(seed=seed, regime=regime)
        self._bench = None
        c = _load_costs()
        self.COSTS = {"2level": {TAG_LOW: c[TAG_LOW], TAG_TARGET: 1.0},
                      "3level": dict(c)}

    def _lazy(self):
        if self._bench is None:
            import LassoBench  # pip install git+https://github.com/ksehic/LassoBench.git
            self._bench = LassoBench.RealBenchmark(pick_data="DNA",
                                                   mf_opt="discrete_fidelity")
            assert self._bench.n_features == self.ndim
        return self._bench

    @property
    def bounds(self):
        return torch.tensor([[-1.0] * self.ndim, [1.0] * self.ndim], dtype=torch.double)

    def _level_value(self, x, tag):
        bench = self._lazy()
        idx = _TOL_INDEX[min(_TOL_INDEX, key=lambda t: abs(t - float(tag)))]
        x2 = x.reshape(-1, self.ndim)
        vals = [-float(bench.fidelity_evaluate(np.asarray(x2[i].tolist()),
                                               index_fidelity=idx))
                for i in range(x2.shape[0])]
        return torch.tensor(vals, dtype=torch.double).reshape(x.shape[:-1])


def _calibrate(n=20, seed=0):
    import time
    b = LassoDNA180(regime="3level")
    rng = np.random.default_rng(seed)
    med = {}
    for tag in (TAG_LOW, TAG_MID, TAG_TARGET):
        ts = []
        for _ in range(n):
            x = torch.tensor(rng.uniform(-1, 1, size=(1, 180)), dtype=torch.double)
            t0 = time.perf_counter()
            b._level_value(x, tag)
            ts.append(time.perf_counter() - t0)
        med[tag] = float(np.median(ts))
    costs = {str(t): med[t] / med[TAG_TARGET] for t in med}
    costs[str(TAG_TARGET)] = 1.0
    json.dump(costs, open(_COSTS_FILE, "w"), indent=2)
    print("wrote", _COSTS_FILE, costs)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--reference", action="store_true")
    a = ap.parse_args()
    if a.calibrate:
        _calibrate()
    if a.reference:
        # 500-point random search and coordinate refinement at the target fidelity.
        b = LassoDNA180(regime="2level")
        rng = np.random.default_rng(0)
        best_x, best = None, -np.inf
        for i in range(500):
            x = torch.tensor(rng.uniform(-1, 1, size=(1, 180)), dtype=torch.double)
            v = float(b._level_value(x, TAG_TARGET))
            if v > best:
                best, best_x = v, x.clone()
        for _ in range(3):  # coordinate refinement sweeps
            for j in range(180):
                for delta in (-0.1, 0.1):
                    cand = best_x.clone(); cand[0, j] = float(np.clip(cand[0, j] + delta, -1, 1))
                    v = float(b._level_value(cand, TAG_TARGET))
                    if v > best:
                        best, best_x = v, cand
        print("REFERENCE_VALUE =", best)
