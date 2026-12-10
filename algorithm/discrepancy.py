"""Discrepancy-corrected multi-fidelity surrogate.

1. Fit a target GP to the target-fidelity observations.
2. For each lower-fidelity observation, form the discrepancy sample
   delta_i = y_low(x_i) - mu_target(x_i).
3. Fit a discrepancy GP to these samples.
4. Correct each lower-fidelity observation, y_low - mu_delta(x), and
   inflate its noise by the discrepancy GP variance.
5. Fuse the corrected lower-fidelity data and the target data in one
   heteroscedastic GP.

The discrepancy GP has fixed hyperparameters: a single shared lengthscale
set to a fraction of the median nearest-neighbour spacing of the
lower-fidelity points in normalised coordinates, unit signal variance
(discrepancy samples are standardised), and a small fixed noise. The
confidence rho(x) = 1 - Var_post(x) / Var_prior is dimensionless and lies
in [0, 1].
"""
from __future__ import annotations
import torch
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.models.transforms.input import Normalize
from botorch.acquisition import qLogExpectedImprovement
from gpytorch.kernels import MaternKernel, ScaleKernel
from algorithm.core.gp_utils import robust_fit
from algorithm.base import sobol_initial_design, balanced_fidelity_init, optimize_candidate, decoupled_candidate_selection, simple_regret as base_simple_regret, augment

N_INIT_PER_DIM = 2

# Fraction of the median nearest-neighbour spacing used as the shared
# lengthscale of the discrepancy GP.
DELTA_LS_FRACTION = 0.7
# Default minimum relative variance reduction to trust cheap fidelity.
DEFAULT_RHO_MIN = 0.65
# Fixed, small delta-GP observation noise (standardized space).
DELTA_GP_NOISE = 1e-4


def _median_nn_normalized(X: torch.Tensor, bounds: torch.Tensor) -> float:
    """Median nearest-neighbour Euclidean distance of X in normalized
    [0,1]^d design space (comparable across benchmarks of any raw scale)."""
    lo, hi = bounds[0], bounds[1]
    Xn = (X - lo) / (hi - lo).clamp_min(1e-12)
    n = Xn.shape[0]
    if n < 2:
        return 0.5
    d = torch.cdist(Xn, Xn)
    d.fill_diagonal_(float("inf"))
    return float(d.min(dim=1).values.median())


def _delta_lengthscale(X_cheap: torch.Tensor, bounds: torch.Tensor) -> float:
    """Discrepancy GP lengthscale in normalised coordinates:
    DELTA_LS_FRACTION times the median nearest-neighbour spacing, clamped to
    a valid range.
    """
    ndim = X_cheap.shape[-1]
    d_nn = _median_nn_normalized(X_cheap, bounds)
    diag = ndim ** 0.5
    ls = DELTA_LS_FRACTION * d_nn
    return float(min(max(ls, 0.03), 0.9 * diag))


def _build_delta_gp(X_cheap, discrepancy_sample, bounds):
    """Discrepancy GP with fixed hyperparameters: data-driven lengthscale,
    unit signal variance, small fixed noise, single shared kernel.
    """
    ndim = X_cheap.shape[-1]
    ls = _delta_lengthscale(X_cheap, bounds)

    base_kernel = MaternKernel(nu=2.5, ard_num_dims=None)  # single shared lengthscale
    base_kernel.lengthscale = ls
    base_kernel.raw_lengthscale.requires_grad_(False)

    covar_module = ScaleKernel(base_kernel)
    covar_module.outputscale = 1.0  # discrepancy samples are standardised
    covar_module.raw_outputscale.requires_grad_(False)

    model = SingleTaskGP(
        X_cheap, discrepancy_sample.unsqueeze(-1),
        covar_module=covar_module,
        input_transform=Normalize(d=ndim, bounds=bounds),
        outcome_transform=Standardize(m=1),
    )
    model.likelihood.noise = DELTA_GP_NOISE
    model.likelihood.noise_covar.raw_noise.requires_grad_(False)
    # No hyperparameter fitting: all values are fixed.
    model.eval()
    return model


def delta_confidence(delta_model, x) -> float:
    """Relative variance reduction rho(x) = 1 - Var_post / Var_prior of the
    discrepancy GP, in [0, 1]. Zero means no support from nearby
    lower-fidelity data; one means the discrepancy is fully determined.

    The model's input transform is applied explicitly, because calling the
    model directly does not apply it.
    """
    delta_model.eval()
    with torch.no_grad():
        x_tf = delta_model.input_transform(x) if delta_model.input_transform is not None else x
        var_post = float(delta_model(x_tf).variance.squeeze())
    var_prior = float(delta_model.covar_module.outputscale)  # latent prior variance, since k(x, x) = 1
    if var_prior <= 0:
        return 0.0
    return 1.0 - var_post / var_prior


def fit_discrepancy_corrected_surrogate(X_cheap, y_cheap, X_target, y_target, ndim, bounds,
                                         var_cheap_base=1e-4, var_target_base=1e-4):
    """Returns (fused_model, X_fused, y_fused, yvar_fused, target_only_model, delta_model)."""
    if X_target.shape[0] >= 3:
        target_model = SingleTaskGP(X_target, y_target, outcome_transform=Standardize(m=1))
        robust_fit(target_model)
        target_model.eval()
        with torch.no_grad():
            post = target_model.posterior(X_cheap) if X_cheap.shape[0] > 0 else None
    else:
        target_model = None
        post = None

    if X_cheap.shape[0] > 0 and target_model is not None:
        with torch.no_grad():
            target_pred_mean = post.mean.squeeze(-1)
            target_pred_var = post.variance.squeeze(-1)
        discrepancy_sample = y_cheap.squeeze(-1) - target_pred_mean
        if X_cheap.shape[0] >= 3:
            delta_model = _build_delta_gp(X_cheap, discrepancy_sample, bounds)
            with torch.no_grad():
                dpost = delta_model.posterior(X_cheap)
                delta_mean = dpost.mean.squeeze(-1)
                delta_var = dpost.variance.squeeze(-1)
        else:
            delta_model = None
            delta_mean = torch.zeros(X_cheap.shape[0], dtype=torch.double)
            delta_var = torch.full((X_cheap.shape[0],), 1.0, dtype=torch.double)
        y_cheap_corrected = y_cheap.squeeze(-1) - delta_mean
        yvar_cheap_corrected = var_cheap_base + delta_var + target_pred_var
    else:
        delta_model = None
        y_cheap_corrected = y_cheap.squeeze(-1) if X_cheap.shape[0] > 0 else torch.tensor([], dtype=torch.double)
        yvar_cheap_corrected = torch.full((X_cheap.shape[0],), 1.0, dtype=torch.double)

    X_fused = torch.cat([X_cheap, X_target], dim=0)
    y_fused = torch.cat([y_cheap_corrected, y_target.squeeze(-1)]).unsqueeze(-1)
    yvar_fused = torch.cat([yvar_cheap_corrected,
                             torch.full((X_target.shape[0],), var_target_base, dtype=torch.double)]).unsqueeze(-1)

    fused_model = SingleTaskGP(X_fused, y_fused, train_Yvar=yvar_fused.clamp_min(1e-6),
                                outcome_transform=Standardize(m=1))
    robust_fit(fused_model)
    fused_model.eval()
    return fused_model, X_fused, y_fused, yvar_fused, target_model, delta_model


def fit_discrepancy_corrected_surrogate_3tier(X_low, y_low, X_medium, y_medium, X_target, y_target,
                                               ndim, bounds, var_base=1e-4):
    """Three-tier version of `fit_discrepancy_corrected_surrogate`: one target
    GP, one discrepancy GP per lower tier, and one fused surrogate.

    Returns (fused_model, target_model, delta_model_low, delta_model_medium).
    """
    if X_target.shape[0] >= 3:
        target_model = SingleTaskGP(X_target, y_target, outcome_transform=Standardize(m=1))
        robust_fit(target_model)
        target_model.eval()
    else:
        target_model = None

    def _correct_tier(X_tier, y_tier):
        if X_tier.shape[0] == 0 or target_model is None:
            delta_model = None
            y_corrected = y_tier.squeeze(-1) if X_tier.shape[0] > 0 else torch.tensor([], dtype=torch.double)
            yvar_corrected = torch.full((X_tier.shape[0],), 1.0, dtype=torch.double)
            return delta_model, y_corrected, yvar_corrected
        with torch.no_grad():
            post = target_model.posterior(X_tier)
            target_pred_mean = post.mean.squeeze(-1)
            target_pred_var = post.variance.squeeze(-1)
        discrepancy_sample = y_tier.squeeze(-1) - target_pred_mean
        if X_tier.shape[0] >= 3:
            delta_model = _build_delta_gp(X_tier, discrepancy_sample, bounds)
            with torch.no_grad():
                dpost = delta_model.posterior(X_tier)
                delta_mean = dpost.mean.squeeze(-1)
                delta_var = dpost.variance.squeeze(-1)
        else:
            delta_model = None
            delta_mean = torch.zeros(X_tier.shape[0], dtype=torch.double)
            delta_var = torch.full((X_tier.shape[0],), 1.0, dtype=torch.double)
        y_corrected = y_tier.squeeze(-1) - delta_mean
        yvar_corrected = var_base + delta_var + target_pred_var
        return delta_model, y_corrected, yvar_corrected

    delta_model_low, y_low_corrected, yvar_low_corrected = _correct_tier(X_low, y_low)
    delta_model_medium, y_medium_corrected, yvar_medium_corrected = _correct_tier(X_medium, y_medium)

    X_fused = torch.cat([X_low, X_medium, X_target], dim=0)
    y_fused = torch.cat([y_low_corrected, y_medium_corrected, y_target.squeeze(-1)]).unsqueeze(-1)
    yvar_fused = torch.cat([yvar_low_corrected, yvar_medium_corrected,
                             torch.full((X_target.shape[0],), var_base, dtype=torch.double)]).unsqueeze(-1)

    fused_model = SingleTaskGP(X_fused, y_fused, train_Yvar=yvar_fused.clamp_min(1e-6),
                                outcome_transform=Standardize(m=1))
    robust_fit(fused_model)
    fused_model.eval()
    return fused_model, target_model, delta_model_low, delta_model_medium


def run(problem, budget: float, cheap_cost: float, seed: int, logger,
        target_fidelity: float = 1.0, cheap_fidelity: float = 0.2,
        rho_min: float = DEFAULT_RHO_MIN, **kwargs) -> dict:
    kwargs.pop("delta_var_threshold", None)  # accepted for backward compatibility and ignored
    torch.manual_seed(seed)
    ndim = problem.ndim
    bounds = problem.bounds
    fmax = problem.fmax

    n_init = min(max(6, N_INIT_PER_DIM * ndim), 20)
    init_x = sobol_initial_design(bounds, n_init, seed)
    fid_init = balanced_fidelity_init(n_init, seed, cheap_fidelity, target_fidelity)
    train_x = torch.cat([init_x, fid_init.unsqueeze(-1)], dim=1)
    train_obj = problem.evaluate(train_x)
    spent = float(problem.cost(fid_init, cheap_cost).sum())
    budget_left = budget - spent
    round_idx = 0
    sr = base_simple_regret(train_x, train_obj, ndim, fmax, target_fidelity)
    ir = sr

    while budget_left > 1e-9:
        round_idx += 1
        cmask = (train_x[:, ndim] - cheap_fidelity).abs() < 1e-9
        tmask = (train_x[:, ndim] - target_fidelity).abs() < 1e-9
        X_cheap, y_cheap = train_x[cmask][:, :ndim], train_obj[cmask]
        X_target, y_target = train_x[tmask][:, :ndim], train_obj[tmask]

        fused_model, Xf, yf, yvarf, target_model, delta_model = fit_discrepancy_corrected_surrogate(
            X_cheap, y_cheap, X_target, y_target, ndim, bounds)

        acqf = qLogExpectedImprovement(fused_model, best_f=yf.max())

        # Query the lower fidelity only where the discrepancy GP is confident.
        # The lower-fidelity candidate is searched near existing lower-fidelity
        # data (see decoupled_candidate_selection in algorithm/base.py).
        if delta_model is not None:
            ls_n = _delta_lengthscale(X_cheap, bounds)
            x_next, chosen_fidelity, rho, x_target, x_cheap_cand = decoupled_candidate_selection(
                acqf, bounds, X_cheap, ls_n, cheap_fidelity, target_fidelity,
                gate_fn=lambda x: delta_confidence(delta_model, x),
                threshold=rho_min, higher_is_better=True, cheap_values=y_cheap.squeeze(-1),
                n_target=X_target.shape[0], n_cheap=X_cheap.shape[0])
        else:
            rho = float("nan")
            x_next = optimize_candidate(acqf, bounds)
            chosen_fidelity = target_fidelity

        cost_val = float(problem.cost(torch.tensor([chosen_fidelity], dtype=torch.double), cheap_cost))
        if cost_val > budget_left and budget_left > 0:
            chosen_fidelity = cheap_fidelity
            cost_val = float(problem.cost(torch.tensor([chosen_fidelity], dtype=torch.double), cheap_cost))

        new_x = torch.cat([x_next, torch.full((1, 1), chosen_fidelity, dtype=torch.double)], dim=1)
        new_obj = problem.evaluate(new_x)
        train_x, train_obj = augment(new_x, new_obj, train_x, train_obj)
        budget_left -= cost_val
        spent += cost_val

        sr = base_simple_regret(train_x, train_obj, ndim, fmax, target_fidelity)
        with torch.no_grad():
            probe = bounds[0] + (bounds[1] - bounds[0]) * torch.rand(256, ndim, dtype=torch.double)
            mu = fused_model.posterior(probe).mean.squeeze(-1)
        ir = float(fmax - float(mu.max()))

        logger.log_round(round=round_idx, fidelity=chosen_fidelity, cost=cost_val,
                          spent=spent, budget_total=budget, budget_left=budget_left,
                          simple_regret=sr, inference_regret=ir,
                          delta_rho=(float(rho) if delta_model is not None else float('nan')))
        if round_idx > 500:
            break

    final = {"final_simple_regret": sr, "final_inference_regret": ir, "rounds": round_idx}
    payload = {"train_x": train_x, "train_obj": train_obj, "simple_regret": sr, "inference_regret": ir}
    return final, payload
