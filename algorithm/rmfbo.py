"""rMFBO (Mikkola, Martinelli, Filstroff and Kaski, 2023) on top of MF-MES.

Each round has two proposals:

1. A pseudo single-fidelity track proposes x_pSF by single-fidelity MES on
   a GP fitted to the target-fidelity observations.
2. The multi-fidelity track proposes (x_MF, fidelity) exactly as MF-MES
   does (see mf_mes.py).

The multi-fidelity proposal is accepted when both conditions of the rMFBO
paper (its Eqs. 4-5) hold:

  (a) the posterior standard deviation of the joint model at
      (x_pSF, target) is at most c1;
  (b) the cost-adjusted information gain of the multi-fidelity proposal
      is at least c2.

Otherwise x_pSF is queried at the target fidelity. We use c1 = c2 = 0.1,
the values reported in the rMFBO experiments.

Difference from the original method: the pseudo single-fidelity model is
fitted to genuine target-fidelity observations only and does not use
pseudo-observations from the joint model.
"""
from __future__ import annotations
import torch
import config
from botorch.acquisition.cost_aware import InverseCostWeightedUtility
from algorithm.acquisitions import mes_candidate_set, make_mes
from botorch.optim import optimize_acqf
from algorithm.base import sobol_initial_design, balanced_fidelity_init_3tier, simple_regret, \
    inference_regret, augment, optimize_candidate
from algorithm.core.gp_utils import update_model, build_single_fidelity_gp, robust_fit
from algorithm.core.acquisition import _MFAcqf, ACQF_NAME, build_tag_cost_model

RANK_FANTASIES = 32
N_INIT_PER_DIM = 2
NUM_RESTARTS = 8
RAW_SAMPLES = 256
C1_DEFAULT = 0.1
C2_DEFAULT = 0.1
N_MV_CANDIDATE_SET = 500


from algorithm.base import log_init_curve


def run(problem, budget: float, cheap_cost: float, seed: int, logger,
        target_fidelity: float = 1.0, low_fidelity: float = 0.2, medium_fidelity: float = 0.6,
        c1: float = C1_DEFAULT, c2: float = C2_DEFAULT, **kwargs) -> dict:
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
        is_target_mask = (train_x[:, ndim] - target_fidelity).abs() < 1e-9
        X_target_only = train_x[is_target_mask][:, :ndim]
        y_target_only = train_obj[is_target_mask]

        model = update_model(train_x, train_obj, ndim)   # joint MF model

        # --- pseudo single-fidelity track: target data only ---
        if X_target_only.shape[0] >= 3:
            sf_model = build_single_fidelity_gp(X_target_only, y_target_only)
            robust_fit(sf_model)
            sf_model.eval()
            candidate_set_sf = mes_candidate_set(bounds, N_MV_CANDIDATE_SET)
            sf_acqf = make_mes(sf_model, candidate_set_sf, 16)
            x_pSF = optimize_candidate(sf_acqf, bounds)
        else:
            x_pSF = bounds[0] + (bounds[1] - bounds[0]) * torch.rand(1, ndim, dtype=torch.double)

        # --- multi-fidelity track: same three-way comparison as mf_mes.py ---
        candidate_locs = bounds[0] + (bounds[1] - bounds[0]) * torch.rand(N_MV_CANDIDATE_SET, ndim, dtype=torch.double)
        candidate_set = torch.cat([candidate_locs, torch.full((N_MV_CANDIDATE_SET, 1), target_fidelity, dtype=torch.double)], dim=1)
        mf_acqf = _MFAcqf(model=model, num_fantasies=RANK_FANTASIES, project=project,
                           candidate_set=candidate_set, cost_aware_utility=cost_aware_utility)

        best_score, best_x = -float("inf"), None
        import os as _os2
        _fids = (low_fidelity, target_fidelity) if _os2.environ.get("SAMBO_TWO_FIDELITY") \
            else (low_fidelity, medium_fidelity, target_fidelity)
        for s in _fids:
            x_s, val_s = optimize_acqf(
                acq_function=mf_acqf, bounds=full_bounds, q=1,
                num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES,
                fixed_features={ndim: s},
            )
            score_s = float(val_s)
            if score_s > best_score:
                best_score, best_x = score_s, x_s.clone()
        x_MF, fidelity_MF = best_x[:, :ndim], float(best_x[0, ndim])

        # --- acceptance conditions (rMFBO Eqs. 4-5) ---
        x_pSF_at_target = torch.cat([x_pSF, torch.full((1, 1), target_fidelity, dtype=torch.double)], dim=1)
        with torch.no_grad():
            sigma_MF_at_pSF = float(model.posterior(x_pSF_at_target).variance.clamp_min(1e-12).sqrt().squeeze())
        cond_a = sigma_MF_at_pSF <= c1
        cond_b = best_score >= c2

        if cond_a and cond_b:
            chosen_x, chosen_fidelity = x_MF, fidelity_MF
        else:
            chosen_x, chosen_fidelity = x_pSF, target_fidelity

        new_x = torch.cat([chosen_x, torch.full((1, 1), chosen_fidelity, dtype=torch.double)], dim=1)
        cost_val = float(problem.cost(torch.tensor([chosen_fidelity], dtype=torch.double), cheap_cost))
        if cost_val > budget_left and budget_left > 0:
            new_x = new_x.clone()
            new_x[0, ndim] = low_fidelity
            chosen_fidelity = low_fidelity
            cost_val = float(problem.cost(torch.tensor([low_fidelity], dtype=torch.double), cheap_cost))

        new_obj = problem.evaluate(new_x)
        train_x, train_obj = augment(new_x, new_obj, train_x, train_obj)
        budget_left -= cost_val
        spent += cost_val

        sr = simple_regret(train_x, train_obj, ndim, fmax, target_fidelity)
        ir = inference_regret(model, ndim, fmax, bounds, target_fidelity)
        logger.log_round(round=round_idx, fidelity=chosen_fidelity, cost=cost_val,
                          spent=spent, budget_total=budget, budget_left=budget_left,
                          simple_regret=sr, inference_regret=ir,
                          sigma_MF_at_pSF=sigma_MF_at_pSF, cost_adjusted_MI=best_score,
                          gate_accepted_MF=bool(cond_a and cond_b), acqf=ACQF_NAME)
        if round_idx > config.MAX_ROUNDS:
            break

    final = {"final_simple_regret": sr, "final_inference_regret": ir, "rounds": round_idx}
    payload = {"train_x": train_x, "train_obj": train_obj,
               "simple_regret": sr, "inference_regret": ir}
    return final, payload
