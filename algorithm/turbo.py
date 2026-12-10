"""TuRBO-1 (Eriksson et al., 2019): single trust region, Thompson
sampling on lengthscale-weighted candidate boxes, target fidelity only.
Restarts the region on collapse instead of terminating."""
from __future__ import annotations
import os
import torch
from algorithm.base import sobol_initial_design, simple_regret, augment, log_init_curve
from algorithm.core.gp_utils import build_single_fidelity_gp, robust_fit
from algorithm.core.trust_region import TrustRegion
import config

LENGTH_INIT = 0.8
LENGTH_MIN = 0.5 ** 7
LENGTH_MAX = 1.6
N_CANDIDATES = 512


def _tr_bounds(model, bounds, x_center, length):
    ndim = bounds.shape[1]
    try:
        ls = model.covar_module.base_kernel.lengthscale.detach().squeeze()
    except AttributeError:
        ls = torch.ones(ndim, dtype=torch.double)
    if ls.numel() != ndim:
        ls = torch.ones(ndim, dtype=torch.double) * float(ls.mean())
    w = ls / ls.mean()
    w = w / torch.prod(w) ** (1.0 / ndim)
    half = 0.5 * length * w * (bounds[1] - bounds[0])
    lo = torch.max(x_center - half, bounds[0])
    hi = torch.min(x_center + half, bounds[1])
    return lo, hi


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
    ir = sr

    tr = TrustRegion(ndim, length_init=LENGTH_INIT, length_min=LENGTH_MIN,
                     length_max=LENGTH_MAX, success_tol=3)
    restarts = 0
    best_val = float(train_obj.max())

    while budget_left >= target_cost - 1e-9 and round_idx < config.MAX_ROUNDS:
        round_idx += 1
        train_x = train_x_full[:, :ndim]
        model = build_single_fidelity_gp(train_x, train_obj)
        robust_fit(model)
        model.eval()

        x_center = train_x[int(torch.argmax(train_obj))]
        lo, hi = _tr_bounds(model, bounds, x_center, tr.length)
        cand = lo + (hi - lo) * torch.rand(N_CANDIDATES, ndim, dtype=torch.double)
        with torch.no_grad():
            samples = model.posterior(cand).rsample(torch.Size([1])).squeeze()
        new_x = cand[int(torch.argmax(samples))].unsqueeze(0)

        new_x_full = torch.cat([new_x, torch.full((1, 1), target_fidelity, dtype=torch.double)], dim=1)
        new_obj = problem.evaluate(new_x_full)
        train_x_full, train_obj = augment(new_x_full, new_obj, train_x_full, train_obj)
        budget_left -= target_cost
        spent += target_cost

        improved = float(new_obj) > best_val + 1e-3 * abs(best_val)
        best_val = max(best_val, float(new_obj))
        tr.update(improved)
        if tr.length <= tr.length_min + 1e-12:
            tr.length = LENGTH_INIT
            tr.n_success = tr.n_fail = 0
            restarts += 1

        sr = simple_regret(train_x_full, train_obj, ndim, fmax, target_fidelity)
        probe = bounds[0] + (bounds[1] - bounds[0]) * torch.rand(512, ndim, dtype=torch.double)
        with torch.no_grad():
            mu = model.posterior(probe).mean.squeeze(-1)
        ir = float(fmax - float(mu.max()))
        logger.log_round(round=round_idx, fidelity=target_fidelity, cost=target_cost,
                         spent=spent, budget_total=budget, budget_left=budget_left,
                         simple_regret=sr, inference_regret=ir,
                         tr_length=tr.length, tr_restarts=restarts,
                         acqf="TuRBO-1 (Eriksson et al. 2019)")

    final = {"final_simple_regret": sr, "final_inference_regret": ir,
             "rounds": round_idx, "tr_restarts": restarts}
    payload = {"train_x": train_x_full, "train_obj": train_obj,
               "simple_regret": sr, "inference_regret": ir}
    return final, payload
