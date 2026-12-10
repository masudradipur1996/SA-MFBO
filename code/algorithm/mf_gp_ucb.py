"""MF-GP-UCB baseline (Kandasamy et al., 2016). Not part of the comparison
reported in the paper.

- Joint GP over (x, fidelity), as for the other multi-fidelity baselines.
- Location: maximise UCB(x) = mu + sqrt(beta_t) * sigma at the target
  fidelity.
- Fidelity: query the lower fidelity if its posterior standard deviation at
  the chosen location, scaled by sqrt(beta_t), exceeds the fraction
  GAMMA_FRAC of the observed output range; otherwise query the target.
- beta_t = 0.2 * d * log(2 t).

The loop, initial design, budget accounting, and logging follow mf_mes.py.
"""
from __future__ import annotations
import math
import os
import torch
import config
from botorch.acquisition import UpperConfidenceBound
from botorch.optim import optimize_acqf
from algorithm.base import sobol_initial_design, balanced_fidelity_init_3tier, simple_regret, \
    inference_regret, augment, log_init_curve
from algorithm.core.gp_utils import update_model

NUM_RESTARTS = 8
RAW_SAMPLES = 256
N_INIT_PER_DIM = 2
GAMMA_FRAC = 0.2   # fidelity-escalation threshold as a fraction of output range


def run(problem, budget: float, cheap_cost: float, seed: int, logger,
        target_fidelity: float = 1.0, low_fidelity: float = 0.2, medium_fidelity: float = 0.6,
        **kwargs) -> dict:
    torch.manual_seed(seed)
    ndim = problem.ndim
    bounds = problem.bounds
    fmax = problem.fmax
    full_bounds = problem.design_bounds_with_fidelity()

    n_init = min(max(6, N_INIT_PER_DIM * ndim), 20)
    if os.environ.get("SAMBO_INIT_BUDGET"):
        _B = float(os.environ["SAMBO_INIT_BUDGET"])
        _cl = float(problem.cost(torch.tensor([low_fidelity], dtype=torch.double), cheap_cost))
        _cm = float(problem.cost(torch.tensor([medium_fidelity], dtype=torch.double), cheap_cost))
        _nh = 7
        _nm = 0 if os.environ.get("SAMBO_TWO_FIDELITY") else 7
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

    round_idx = 0
    sr = simple_regret(train_x, train_obj, ndim, fmax, target_fidelity)
    ir = sr
    while budget_left > 1e-9:
        round_idx += 1
        model = update_model(train_x, train_obj, ndim)

        beta_t = 0.2 * ndim * math.log(2.0 * round_idx + 1.0)
        acqf = UpperConfidenceBound(model=model, beta=beta_t)
        best_x, _ = optimize_acqf(
            acq_function=acqf, bounds=full_bounds, q=1,
            num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES,
            fixed_features={ndim: target_fidelity},
        )

        # Fidelity rule: query the lower fidelity while it is still locally uncertain.
        x_lo = best_x.clone()
        x_lo[0, ndim] = low_fidelity
        with torch.no_grad():
            std_lo = float(model.posterior(x_lo).variance.clamp_min(1e-12).sqrt())
        y_range = float(train_obj.max() - train_obj.min()) or 1.0
        chosen_fidelity = low_fidelity if math.sqrt(beta_t) * std_lo > GAMMA_FRAC * y_range \
            else target_fidelity
        best_x = best_x.clone()
        best_x[0, ndim] = chosen_fidelity
        cost_val = float(problem.cost(torch.tensor([chosen_fidelity], dtype=torch.double), cheap_cost))
        if cost_val > budget_left and budget_left > 0:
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
                         simple_regret=sr, inference_regret=ir, acqf="MF-GP-UCB")
        if round_idx > config.MAX_ROUNDS:
            break

    final = {"final_simple_regret": sr, "final_inference_regret": ir, "rounds": round_idx}
    payload = {"train_x": train_x, "train_obj": train_obj,
               "simple_regret": sr, "inference_regret": ir}
    return final, payload
