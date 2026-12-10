"""SF-MES: single-fidelity max-value entropy search (Wang and Jegelka,
2017), using BoTorch's qMaxValueEntropy. Queries the target fidelity only.
"""
from __future__ import annotations
import torch
import config
from algorithm.acquisitions import mes_candidate_set, make_mes
from algorithm.base import sobol_initial_design, simple_regret, augment, optimize_candidate
from algorithm.core.gp_utils import build_single_fidelity_gp, robust_fit

N_INIT_PER_DIM = 2
N_MV_CANDIDATE_SET = 500  # candidate set size for max-value sampling
NUM_FANTASIES = 16


from algorithm.base import log_init_curve


def run(problem, budget: float, cheap_cost: float, seed: int, logger,
        target_fidelity: float = 1.0, **kwargs) -> dict:
    torch.manual_seed(seed)
    ndim = problem.ndim
    bounds = problem.bounds
    fmax = problem.fmax
    target_cost = float(problem.cost(torch.tensor([target_fidelity]), cheap_cost))

    n_init = min(max(6, N_INIT_PER_DIM * ndim), 20)
    import os as _os
    if _os.environ.get("SAMBO_INIT_BUDGET"):
        # Shared experimental protocol: the initial budget is given in target
        # equivalents and a single-fidelity method spends all of it at the target
        # fidelity.
        n_init = int(round(float(_os.environ["SAMBO_INIT_BUDGET"])))
    init_x = sobol_initial_design(bounds, n_init, seed)
    fid_col = torch.full((n_init, 1), target_fidelity, dtype=torch.double)
    train_x_full = torch.cat([init_x, fid_col], dim=1)
    train_obj = problem.evaluate(train_x_full)
    log_init_curve(logger, train_x_full, train_obj, problem, target_fidelity, cheap_cost)
    spent = target_cost * n_init
    budget_left = budget - spent
    round_idx = 0
    sr = simple_regret(train_x_full, train_obj, ndim, fmax, target_fidelity)
    ir = sr

    while budget_left >= target_cost - 1e-9:
        round_idx += 1
        train_x = train_x_full[:, :ndim]
        model = build_single_fidelity_gp(train_x, train_obj)
        robust_fit(model)
        model.eval()

        candidate_set = mes_candidate_set(bounds, N_MV_CANDIDATE_SET)
        acqf = make_mes(model, candidate_set, NUM_FANTASIES)
        new_x = optimize_candidate(acqf, bounds)

        new_x_full = torch.cat([new_x, torch.full((1, 1), target_fidelity, dtype=torch.double)], dim=1)
        new_obj = problem.evaluate(new_x_full)
        train_x_full, train_obj = augment(new_x_full, new_obj, train_x_full, train_obj)
        budget_left -= target_cost
        spent += target_cost

        sr = simple_regret(train_x_full, train_obj, ndim, fmax, target_fidelity)
        probe = bounds[0] + (bounds[1] - bounds[0]) * torch.rand(512, ndim, dtype=torch.double)
        with torch.no_grad():
            mu = model.posterior(probe).mean.squeeze(-1)
        ir = float(fmax - float(mu.max()))
        logger.log_round(round=round_idx, fidelity=target_fidelity, cost=target_cost,
                          spent=spent, budget_total=budget, budget_left=budget_left,
                          simple_regret=sr, inference_regret=ir, acqf="qMaxValueEntropy (Wang & Jegelka 2017)")
        if round_idx > config.MAX_ROUNDS:
            break

    final = {"final_simple_regret": sr, "final_inference_regret": ir, "rounds": round_idx}
    payload = {"train_x": train_x_full, "train_obj": train_obj,
               "simple_regret": sr, "inference_regret": ir}
    return final, payload
