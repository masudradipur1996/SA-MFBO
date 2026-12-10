"""Method registry. SPEED_RANK orders dispatch so fast methods execute
first within each benchmark. Ablation variants reuse the SA-MFBO entry
point with a component disabled via SAMBO_ABLATE."""
import importlib
import os

_MODULES = {
    "Random":    "algorithm.random_search",
    "CMA-ES":    "algorithm.cma_es",
    "SF-LogEI":  "algorithm.sf_logei",
    "TuRBO":     "algorithm.turbo",
    "SF-MES":    "algorithm.sf_mes",
    "MF-MES":    "algorithm.mf_mes",
    "MF-GP-UCB": "algorithm.mf_gp_ucb",
    "CAGES": "algorithm.cages",
    "rMFBO":     "algorithm.rmfbo",
    "SA-MFBO":   "algorithm.sa_mfbo",
}
_ABLATIONS = {
    "SA-MFBO-noScreen":     "no_screen",
    "SA-MFBO-noCorrection": "no_correction",
    "SA-MFBO-noDirection":  "no_armA",
    "SA-MFBO-noValue":      "no_armB",
}
# Diagnostic variant: direction arm eligible at every dimension
# (SAMBO_D_MIN=0).
_ENV_VARIANTS = {
    "SA-MFBO-ungated": ("SAMBO_D_MIN", "0"),
}
ALL_METHODS = list(_MODULES) + list(_ABLATIONS) + list(_ENV_VARIANTS)
MAIN_METHODS = list(_MODULES)
ABLATION_METHODS = ["SA-MFBO"] + list(_ABLATIONS)  # full method is the ablation reference
# Dispatch order: fast methods first, then SA-MFBO and its variants, then
# the most expensive baselines.
DISPATCH_RANK = {
    "Random": 0, "CMA-ES": 1, "SF-LogEI": 2, "SF-MES": 3, "TuRBO": 4,
    "rMFBO": 5, "SA-MFBO": 6,
    "SA-MFBO-noScreen": 7, "SA-MFBO-noCorrection": 7,
    "SA-MFBO-noDirection": 7, "SA-MFBO-noValue": 7, "SA-MFBO-ungated": 7,
    "MF-GP-UCB": 8, "MF-MES": 9,
    "CAGES": 8,
}
SPEED_RANK = {m: i for i, m in enumerate(_MODULES)}
SPEED_RANK.update({m: len(_MODULES) - 1 for m in _ABLATIONS})
SPEED_RANK.update({m: len(_MODULES) - 1 for m in _ENV_VARIANTS})


def get_run_fn(name: str):
    if name in _MODULES:
        return importlib.import_module(_MODULES[name]).run
    if name in _ENV_VARIANTS:
        base = importlib.import_module("algorithm.sa_mfbo").run
        var, val = _ENV_VARIANTS[name]

        def run_env(*args, **kw):
            prev = os.environ.get(var)
            os.environ[var] = val
            try:
                return base(*args, **kw)
            finally:
                if prev is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = prev
        return run_env
    if name in _ABLATIONS:
        base = importlib.import_module("algorithm.sa_mfbo").run
        flag = _ABLATIONS[name]

        def run(*args, **kw):
            prev = os.environ.get("SAMBO_ABLATE")
            os.environ["SAMBO_ABLATE"] = flag
            try:
                return base(*args, **kw)
            finally:
                if prev is None:
                    os.environ.pop("SAMBO_ABLATE", None)
                else:
                    os.environ["SAMBO_ABLATE"] = prev
        return run
    raise KeyError(f"Unknown method {name!r}. Available: {ALL_METHODS}")


get_run = get_run_fn
