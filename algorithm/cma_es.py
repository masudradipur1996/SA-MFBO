"""CMA-ES baseline (Hansen & Ostermeier, 2001) via pycma, target
fidelity only, on the normalized [0,1]^d domain."""
from __future__ import annotations
import os
import cma
import numpy as np
import torch
from algorithm.base import sobol_initial_design, simple_regret, augment, log_init_curve
import config

SIGMA0 = 0.3


def run(problem, budget: float, cheap_cost: float, seed: int, logger,
        target_fidelity: float = 1.0, **kwargs) -> dict:
    torch.manual_seed(seed)
    ndim, bounds, fmax = problem.ndim, problem.bounds, problem.fmax
    target_cost = float(problem.cost(torch.tensor([target_fidelity]), cheap_cost))

    n_init = int(round(float(os.environ.get("SAMBO_INIT_BUDGET", 20))))
    init_x = sobol_initial_design(bounds, n_init, seed)
    fid_col = torch.full((n_init, 1), target_fidelity, dtype=torch.double)
    train_x_full = torch.cat([init_x, fid_col], dim=1)
    train_obj = problem.evaluate(train_x_full)
    log_init_curve(logger, train_x_full, train_obj, problem, target_fidelity, cheap_cost)
    spent = target_cost * n_init
    budget_left = budget - spent
    round_idx = 0
    sr = simple_regret(train_x_full, train_obj, ndim, fmax, target_fidelity)

    u0 = ((init_x[int(torch.argmax(train_obj))] - bounds[0]) / (bounds[1] - bounds[0])).numpy()
    es = cma.CMAEvolutionStrategy(u0, SIGMA0, {"bounds": [0.0, 1.0], "seed": seed + 1, "maxstd": float("inf"),
                                               "verbose": -9})

    def evaluate_one(u):
        nonlocal train_x_full, train_obj, budget_left, spent, round_idx, sr
        round_idx += 1
        x = bounds[0] + (bounds[1] - bounds[0]) * torch.as_tensor(np.asarray(u), dtype=torch.double)
        new_x_full = torch.cat([x, torch.tensor([target_fidelity], dtype=torch.double)]).unsqueeze(0)
        new_obj = problem.evaluate(new_x_full)
        train_x_full, train_obj = augment(new_x_full, new_obj, train_x_full, train_obj)
        budget_left -= target_cost
        spent += target_cost
        sr = simple_regret(train_x_full, train_obj, ndim, fmax, target_fidelity)
        logger.log_round(round=round_idx, fidelity=target_fidelity, cost=target_cost,
                         spent=spent, budget_total=budget, budget_left=budget_left,
                         simple_regret=sr, inference_regret=sr, acqf="CMA-ES (pycma)")
        return -float(new_obj)

    while (budget_left // target_cost + 1e-9 >= es.popsize
           and round_idx + es.popsize <= config.MAX_ROUNDS):
        sols = es.ask()
        es.tell(sols, [evaluate_one(u) for u in sols])
    while budget_left >= target_cost - 1e-9 and round_idx < config.MAX_ROUNDS:
        evaluate_one(np.clip(es.result.xfavorite, 0.0, 1.0))

    final = {"final_simple_regret": sr, "final_inference_regret": sr, "rounds": round_idx}
    payload = {"train_x": train_x_full, "train_obj": train_obj,
               "simple_regret": sr, "inference_regret": sr}
    return final, payload
