"""MF-MES: cost-aware multi-fidelity max-value entropy search (Takeno et
al., 2020).

A joint GP over (x, fidelity) is fitted to all observations. Each round the
cost-adjusted acquisition is maximised by gradient-based optimisation with
the fidelity fixed to each of {low, medium, target} in turn, and the
(location, fidelity) pair with the highest score is queried.
"""
from __future__ import annotations
import torch
import config
from botorch.acquisition.cost_aware import InverseCostWeightedUtility
from botorch.optim import optimize_acqf
from algorithm.base import sobol_initial_design, balanced_fidelity_init_3tier, simple_regret, \
    inference_regret, augment
from algorithm.core.gp_utils import update_model
from algorithm.core.acquisition import _MFAcqf, ACQF_NAME, build_tag_cost_model

RANK_FANTASIES = 32
N_INIT_PER_DIM = 2
NUM_RESTARTS = 8
RAW_SAMPLES = 256


from algorithm.base import log_init_curve


def run(problem, budget: float, cheap_cost: float, seed: int, logger,
        target_fidelity: float = 1.0, low_fidelity: float = 0.2, medium_fidelity: float = 0.6,
        **kwargs) -> dict:
    torch.manual_seed(seed)
    ndim = problem.ndim
    bounds = problem.bounds
    fmax = problem.fmax
    full_bounds = problem.design_bounds_with_fidelity()

    n_init = min(max(6, N_INIT_PER_DIM * ndim), 20)
    import os as _os
    if _os.environ.get("SAMBO_INIT_BUDGET"):
        # Shared experimental protocol: fixed initial budget in target equivalents,
        # split as 7 target points, 7 intermediate points, and the remainder at
        # the lowest fidelity.
        _B = float(_os.environ["SAMBO_INIT_BUDGET"])
        _cl = float(problem.cost(torch.tensor([low_fidelity], dtype=torch.double), cheap_cost))
        _cm = float(problem.cost(torch.tensor([medium_fidelity], dtype=torch.double), cheap_cost))
        _nh = 7
        _nm = 0 if _os.environ.get("SAMBO_TWO_FIDELITY") else 7
        _nl = max(0, int((_B - _nh * 1.0 - _nm * _cm) // _cl))
        n_init = _nl + _nm + _nh
        init_x = sobol_initial_design(bounds, n_init, seed)
        fid_init = torch.cat([torch.full((_nl,), low_fidelity, dtype=torch.double),
                              torch.full((_nm,), medium_fidelity, dtype=torch.double),
                              torch.full((_nh,), target_fidelity, dtype=torch.double)])
    else:
        init_x = sobol_initial_design(bounds, n_init, seed)
        fid_init = balanced_fidelity_init_3tier(n_init, seed, low_fidelity, medium_fidelity, target_fidelity)
    train_x = torch.cat([init_x, fid_init.unsqueeze(-1)], dim=1)
    train_obj = problem.evaluate(train_x)
    log_init_curve(logger, train_x, train_obj, problem, target_fidelity, cheap_cost)
    spent = float(problem.cost(fid_init, cheap_cost).sum())
    budget_left = budget - spent

    cost_model = build_tag_cost_model(problem, cheap_cost)
    cost_aware_utility = InverseCostWeightedUtility(cost_model=cost_model)

    def project(X):
        Xp = X.clone()
        Xp[..., ndim] = target_fidelity
        return Xp

    round_idx = 0
    sr = simple_regret(train_x, train_obj, ndim, fmax, target_fidelity)
    ir = sr
    while budget_left > 1e-9:
        round_idx += 1
        model = update_model(train_x, train_obj, ndim)

        candidate_locs = bounds[0] + (bounds[1] - bounds[0]) * torch.rand(500, ndim, dtype=torch.double)
        candidate_set = torch.cat([candidate_locs, torch.full((500, 1), target_fidelity, dtype=torch.double)], dim=1)
        acqf = _MFAcqf(model=model, num_fantasies=RANK_FANTASIES, project=project,
                        candidate_set=candidate_set, cost_aware_utility=cost_aware_utility)

        best_score, best_x = -float("inf"), None
        import os as _os2
        _fids = (low_fidelity, target_fidelity) if _os2.environ.get("SAMBO_TWO_FIDELITY") \
            else (low_fidelity, medium_fidelity, target_fidelity)
        for s in _fids:
            x_s, val_s = optimize_acqf(
                acq_function=acqf, bounds=full_bounds, q=1,
                num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES,
                fixed_features={ndim: s},
            )
            score_s = float(val_s)
            if score_s > best_score:
                best_score, best_x = score_s, x_s.clone()

        chosen_fidelity = float(best_x[0, ndim])
        cost_val = float(problem.cost(torch.tensor([chosen_fidelity], dtype=torch.double), cheap_cost))
        if cost_val > budget_left and budget_left > 0:
            best_x = best_x.clone()
            best_x[0, ndim] = low_fidelity
            cost_val = float(problem.cost(torch.tensor([low_fidelity], dtype=torch.double), cheap_cost))

        new_obj = problem.evaluate(best_x)
        train_x, train_obj = augment(best_x, new_obj, train_x, train_obj)
        budget_left -= cost_val
        spent += cost_val

        sr = simple_regret(train_x, train_obj, ndim, fmax, target_fidelity)
        ir = inference_regret(model, ndim, fmax, bounds, target_fidelity)
        logger.log_round(round=round_idx, fidelity=float(best_x[0, -1]), cost=cost_val,
                          spent=spent, budget_total=budget, budget_left=budget_left,
                          simple_regret=sr, inference_regret=ir, acqf=ACQF_NAME)
        if round_idx > config.MAX_ROUNDS:
            break

    final = {"final_simple_regret": sr, "final_inference_regret": ir, "rounds": round_idx}
    payload = {"train_x": train_x, "train_obj": train_obj,
               "simple_regret": sr, "inference_regret": ir}
    return final, payload
