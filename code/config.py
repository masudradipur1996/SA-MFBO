"""Central configuration. Import this module first in any entry point: it
sets the thread limits before numpy and torch are imported.
"""
from __future__ import annotations
import os

_TPW = os.environ.get("SAMBO_THREADS_PER_WORKER", "1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _TPW)

import torch  # noqa: E402
try:
    torch.set_num_threads(int(_TPW))
except Exception:
    pass

DEFAULT_SEEDS = 10  # number of seeds per method and benchmark
DEFAULT_SEED_BASE = 7100
DEFAULT_CHEAP_COST = None  # None: each benchmark's own cost ladder;
                            # a float overrides the lower-fidelity cost in the two-level regime only.
DEFAULT_REGIME = "2level"   # "2level" | "3level"
DEFAULT_WORKERS = 1
MAX_ROUNDS = 600
DTYPE = torch.double

DEFAULT_METHODS = ["Random", "CMA-ES", "SF-LogEI", "TuRBO", "SF-MES",
                   "MF-MES", "rMFBO", "CAGES", "SA-MFBO"]

OUTPUT_DIR = "output"
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")


def results_dir(regime: str) -> str:
    return os.path.join(RESULTS_DIR, regime)


def apply_regime(regime: str):
    """Set the environment variables that the algorithms read to select the
    fidelity regime.
    """
    if regime == "2level":
        os.environ["SAMBO_TWO_FIDELITY"] = "1"
    else:
        os.environ.pop("SAMBO_TWO_FIDELITY", None)
    os.environ["SAMBO_FIDELITY_REGIME"] = regime


def resolve_workers(workers=None) -> int:
    ncpu = os.cpu_count() or 1
    if workers is not None:
        w = int(workers)
        if w == -1:
            return max(1, ncpu)
        if w == 0:
            return max(1, ncpu - 1)
        return max(1, w)
    for key in ("SAMBO_WORKERS", "SLURM_CPUS_PER_TASK", "PBS_NP", "NSLOTS"):
        val = os.environ.get(key)
        if val:
            try:
                return max(1, int(val))
            except ValueError:
                pass
    return DEFAULT_WORKERS
