"""Benchmark registry.

Budgets are total target-fidelity equivalents, including initialisation:
    d <= 12        80  (25 initial)
    15 <= d <= 30  120 (25 initial)
    d >= 50        150 (20 initial)

PANEL_A  low-dimensional benchmarks (d < 15, direction arm disabled).
PANEL_B  benchmarks with d >= 15 (direction arm available).

SUPP_SUITE, SCREEN_SUITE, and SWEEP_SUITE hold additional benchmarks that
are not part of the comparison reported in the paper.

The three-level suite contains every benchmark with an intermediate
fidelity. Borehole has none and is evaluated in the two-level regime only.
"""
from .forrester import Forrester
from .branin import Branin
from .hartmann6 import Hartmann6
from .borehole import Borehole
from .xgboost12 import XGBoost12
from .xgboost20 import XGBoost20
from .rosenbrock100 import Rosenbrock100
from .rastrigin_sr100 import RastriginSR100
from .mfb7 import MFB7Region
from .lasso_dna import LassoDNA180
from .hartmann6_screen import Hartmann6Screen

D_MIN = 15  # direction-arm eligibility threshold (mirrors algorithm.sa_mfbo)


def _budget(ndim):
    if ndim >= 50:
        return 150, 20  # same budget for all d >= 50
    if ndim >= 15:
        return 120, 25
    return 80, 25


def _entry(cls, ndim=None, **kw):
    d = ndim if ndim is not None else cls.ndim
    budget, init = _budget(d)
    kwargs = dict(kw)
    if ndim is not None:
        kwargs["ndim"] = ndim
    return {"cls": cls, "kwargs": kwargs, "default_budget": budget, "init_budget": init}


REGISTRY = {
    # Panel A: d < 15 (direction arm disabled)
    "Forrester1":      _entry(Forrester),
    "Hartmann6":       _entry(Hartmann6),
    "Borehole8":       _entry(Borehole),
    "XGBoost12":       _entry(XGBoost12),
    # Panel B: d >= 15
    "XGBoost20":       _entry(XGBoost20),
    "Rosenbrock20":    _entry(Rosenbrock100, ndim=20),
    "RastriginSR20":   _entry(RastriginSR100, ndim=20),
    "Rosenbrock50":    _entry(Rosenbrock100, ndim=50),
    "RastriginSR50":   _entry(RastriginSR100, ndim=50),
    "MFB7Region50":    _entry(MFB7Region, ndim=50),
    "Rosenbrock100":   _entry(Rosenbrock100, ndim=100),
    "RastriginSR100":  _entry(RastriginSR100, ndim=100),
    "LassoDNA180":     _entry(LassoDNA180),
    # Additional benchmarks
    "Branin2":         _entry(Branin),
    # Screening study (protocol of rMFBO, Sec. 7.3)
    "Hartmann6Screen": _entry(Hartmann6Screen),
    # Dimension sweep on Rosenbrock (d = 20, 50, 100 reuse the Panel B
    # entries above)
    "Rosenbrock2":     _entry(Rosenbrock100, ndim=2),
    "Rosenbrock5":     _entry(Rosenbrock100, ndim=5),
    "Rosenbrock8":     _entry(Rosenbrock100, ndim=8),
    "Rosenbrock12":    _entry(Rosenbrock100, ndim=12),
    "Rosenbrock15":    _entry(Rosenbrock100, ndim=15),
    "Rosenbrock30":    _entry(Rosenbrock100, ndim=30),
}

DISPLAY = {
    "Forrester1": "Forrester", "Hartmann6": "Hartmann", "Borehole8": "Borehole",
    "XGBoost12": "XGBoost-12", "XGBoost20": "XGBoost-20", "Branin2": "Branin",
    "Rosenbrock20": "Rosenbrock-20", "RastriginSR20": "Rastrigin-SR-20",
    "Rosenbrock50": "Rosenbrock-50", "RastriginSR50": "Rastrigin-SR-50",
    "MFB7Region50": "MFB7 (region-biased)-50",
    "Rosenbrock100": "Rosenbrock-100", "RastriginSR100": "Rastrigin-SR-100",
    "LassoDNA180": "Lasso-DNA-180", "Hartmann6Screen": "Hartmann (screen)",
    **{f"Rosenbrock{d}": f"Rosenbrock-{d}" for d in (2, 5, 8, 12, 15, 30)},
}

PANEL_A = ["Forrester1", "Hartmann6", "Borehole8", "XGBoost12"]
PANEL_B = ["XGBoost20", "Rosenbrock20", "RastriginSR20",
           "RastriginSR50", "MFB7Region50", "Rosenbrock100", "RastriginSR100",
           "LassoDNA180"]
EXP_SUITE = PANEL_A + PANEL_B
SUPP_SUITE = ["Branin2", "Rosenbrock50"]
SCREEN_SUITE = ["Hartmann6Screen"]
SWEEP_SUITE = ["Rosenbrock2", "Rosenbrock5", "Rosenbrock8", "Rosenbrock12",
               "Rosenbrock15", "Rosenbrock20", "Rosenbrock30", "Rosenbrock50",
               "Rosenbrock100"]
SUITE_3LEVEL = [b for b in EXP_SUITE if b != "Borehole8"]
DEFAULT_SUITE = EXP_SUITE

NDIM = {name: (e["kwargs"].get("ndim") or e["cls"].ndim) for name, e in REGISTRY.items()}
DIRECTION_ACTIVE = {name: NDIM[name] >= D_MIN for name in REGISTRY}

# Benchmark groups for subgroup mean ranks
GROUPS = {
    "low":        PANEL_A,
    "medium":     [b for b in PANEL_B if 15 <= NDIM[b] <= 30],
    "high":       [b for b in PANEL_B if NDIM[b] >= 50 and b != "LassoDNA180"],
    "real":       ["XGBoost12", "XGBoost20", "LassoDNA180"],
    "direction":  PANEL_B,
    "unreliable": ["MFB7Region50"] + SCREEN_SUITE,
}

# Dispatch order: the XGBoost tasks are the longest jobs and run last. All
# other benchmarks run in ascending dimension within each method.
DISPATCH_LAST = ("XGBoost12", "XGBoost20")

# Two-level benchmarks whose settings are shared with the three-level regime.
CARRYOVER_2LEVEL = {"Hartmann6": "Hartmann6", "Borehole8": "Borehole8"}


def build_benchmark(name: str, seed: int = 0, regime: str = "2level"):
    if name not in REGISTRY:
        raise KeyError(f"Unknown benchmark {name!r}. Available: {list(REGISTRY)}")
    e = REGISTRY[name]
    return e["cls"](seed=seed, regime=regime, **e["kwargs"])


def default_budget(name: str) -> int:
    return REGISTRY[name]["default_budget"]


def init_budget(name: str) -> int:
    return REGISTRY[name]["init_budget"]


def suite(regime: str):
    return EXP_SUITE if regime == "2level" else SUITE_3LEVEL
