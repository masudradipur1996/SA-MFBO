"""Interface and utilities shared by all optimisers.

Every algorithm module exposes

    run(problem, budget, cheap_cost, seed, logger, **kwargs) -> dict

so that methods are dispatched identically and share the same initial
design, regret computation, and incumbent bookkeeping.
"""
from __future__ import annotations
import torch
from torch.quasirandom import SobolEngine
from botorch.optim import optimize_acqf

NUM_RESTARTS = 10
RAW_SAMPLES = 512
LOCAL_NUM_RESTARTS = 5
LOCAL_RAW_SAMPLES = 128
LOCAL_MARGIN_MULT = 0.6
MIN_TARGET_FRACTION = 0.15


def optimize_candidate(acqf, bounds: torch.Tensor,
                        num_restarts: int = NUM_RESTARTS, raw_samples: int = RAW_SAMPLES) -> torch.Tensor:
    """Multi-start gradient-based maximisation of an acquisition function
    over `bounds`.
    """
    x_next, _ = optimize_acqf(
        acq_function=acqf, bounds=bounds, q=1,
        num_restarts=num_restarts, raw_samples=raw_samples,
    )
    return x_next


def _local_tier_candidate(acqf, bounds: torch.Tensor, X_tier: torch.Tensor, ls_normalized: float,
                           tier_values: torch.Tensor = None, margin_mult: float = LOCAL_MARGIN_MULT):
    """Maximise the acquisition function inside a small box centred on one
    existing point of a fidelity tier (the best-valued one if `tier_values`
    is given, otherwise the first row).

    `ls_normalized` is an isotropic lengthscale in normalised coordinates;
    it is divided by sqrt(d) to obtain the per-dimension half-width. The
    centre is clamped into `bounds` first. Returns None if the tier has
    fewer than two points.
    """
    if X_tier.shape[0] < 2:
        return None
    ndim = bounds.shape[1]
    center_idx = int(torch.argmax(tier_values)) if tier_values is not None else 0
    center = torch.clamp(X_tier[center_idx], min=bounds[0], max=bounds[1])
    per_dim_margin_normalized = ls_normalized / (ndim ** 0.5)
    raw_margin = margin_mult * per_dim_margin_normalized * (bounds[1] - bounds[0])
    lo = torch.clamp(center - raw_margin, min=bounds[0])
    hi = torch.clamp(center + raw_margin, max=bounds[1])
    tier_bounds = torch.stack([lo, hi])
    return optimize_candidate(acqf, tier_bounds, num_restarts=LOCAL_NUM_RESTARTS, raw_samples=LOCAL_RAW_SAMPLES)


def decoupled_candidate_selection_3tier(acqf, bounds: torch.Tensor,
                                         X_low: torch.Tensor, ls_low: float,
                                         X_medium: torch.Tensor, ls_medium: float,
                                         low_fidelity: float, medium_fidelity: float, target_fidelity: float,
                                         gate_fn_low, threshold_low: float,
                                         gate_fn_medium, threshold_medium: float,
                                         higher_is_better: bool = True,
                                         low_values: torch.Tensor = None, medium_values: torch.Tensor = None,
                                         margin_mult: float = LOCAL_MARGIN_MULT,
                                         n_target: int = None, n_low: int = None, n_medium: int = None,
                                         min_target_fraction: float = MIN_TARGET_FRACTION):
    """Three-tier version of `decoupled_candidate_selection`. The lower tiers
    are tried in cost order (low, then medium) and the target fidelity is
    the fallback. The target-fraction floor is checked once, before any
    tier is tried.

    Returns (x_next, chosen_fidelity, gate_value_or_nan, x_target,
             x_low_or_None, x_medium_or_None).
    """
    x_target = optimize_candidate(acqf, bounds)

    if n_target is not None and n_low is not None and n_medium is not None:
        total = n_target + n_low + n_medium
        if total > 0 and (n_target / total) < min_target_fraction:
            return x_target, target_fidelity, float("nan"), x_target, None, None

    x_low = _local_tier_candidate(acqf, bounds, X_low, ls_low, low_values, margin_mult)
    gate_value_low = float("nan")
    if x_low is not None:
        gate_value_low = gate_fn_low(x_low)
        accept_low = (gate_value_low >= threshold_low) if higher_is_better else (gate_value_low <= threshold_low)
        if accept_low:
            return x_low, low_fidelity, gate_value_low, x_target, x_low, None

    x_medium = _local_tier_candidate(acqf, bounds, X_medium, ls_medium, medium_values, margin_mult)
    gate_value_medium = float("nan")
    if x_medium is not None:
        gate_value_medium = gate_fn_medium(x_medium)
        accept_medium = (gate_value_medium >= threshold_medium) if higher_is_better else (gate_value_medium <= threshold_medium)
        if accept_medium:
            return x_medium, medium_fidelity, gate_value_medium, x_target, x_low, x_medium

    # Both tiers were rejected or unavailable: fall back to the target and
    # report the last computed gate value, so that logs distinguish a rejected
    # tier from one that was never tried.
    last_gate_value = gate_value_medium if x_medium is not None else gate_value_low
    return x_target, target_fidelity, last_gate_value, x_target, x_low, x_medium


def decoupled_candidate_selection(acqf, bounds: torch.Tensor, X_cheap: torch.Tensor, ls_normalized: float,
                                   cheap_fidelity: float, target_fidelity: float,
                                   gate_fn, threshold: float, higher_is_better: bool = True,
                                   cheap_values: torch.Tensor = None,
                                   margin_mult: float = LOCAL_MARGIN_MULT,
                                   n_target: int = None, n_cheap: int = None,
                                   min_target_fraction: float = MIN_TARGET_FRACTION):
    """Select the next query by choosing the location and the fidelity
    separately.

    x_target maximises the acquisition function over the full domain.
    x_cheap maximises it inside a local box around one existing
    lower-fidelity point (the best-valued one if `cheap_values` is given),
    so that it lies close to lower-fidelity data by construction. The gate
    statistic `gate_fn` is evaluated at x_cheap. If it passes, the query is
    (x_cheap, cheap_fidelity); otherwise it is (x_target, target_fidelity).

    Target-fraction floor: if `n_target` and `n_cheap` are given and the
    fraction of target-fidelity queries so far is below
    `min_target_fraction`, the target fidelity is used regardless of the
    gate, so that the discrepancy model keeps being checked against target
    data.

    `ls_normalized` is an isotropic lengthscale in normalised [0, 1]^d
    coordinates. It is divided by sqrt(d) to obtain the per-dimension
    half-width of the local box. The box centre is clamped into `bounds`
    before the margin is applied.

    `higher_is_better` is True for gates that accept when
    gate_value >= threshold and False for distance-type gates.

    Returns (x_next, chosen_fidelity, gate_value, x_target, x_cheap_or_None).
    """
    ndim = bounds.shape[1]
    x_target = optimize_candidate(acqf, bounds)

    if X_cheap.shape[0] < 2:
        return x_target, target_fidelity, float("nan"), x_target, None

    if n_target is not None and n_cheap is not None:
        total = n_target + n_cheap
        if total > 0 and (n_target / total) < min_target_fraction:
            return x_target, target_fidelity, float("nan"), x_target, None

    center_idx = int(torch.argmax(cheap_values)) if cheap_values is not None else 0
    center = torch.clamp(X_cheap[center_idx], min=bounds[0], max=bounds[1])
    per_dim_margin_normalized = ls_normalized / (ndim ** 0.5)  # per-dimension half-width
    raw_margin = margin_mult * per_dim_margin_normalized * (bounds[1] - bounds[0])  # in original units
    lo = torch.clamp(center - raw_margin, min=bounds[0])
    hi = torch.clamp(center + raw_margin, max=bounds[1])
    cheap_bounds = torch.stack([lo, hi])
    x_cheap = optimize_candidate(acqf, cheap_bounds,
                                  num_restarts=LOCAL_NUM_RESTARTS, raw_samples=LOCAL_RAW_SAMPLES)

    gate_value = gate_fn(x_cheap)
    accept = (gate_value >= threshold) if higher_is_better else (gate_value <= threshold)
    if accept:
        return x_cheap, cheap_fidelity, gate_value, x_target, x_cheap
    return x_target, target_fidelity, gate_value, x_target, x_cheap


def sobol_initial_design(bounds: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    """n Sobol-sequence points in [0,1]^d, mapped to `bounds` (2, d)."""
    d = bounds.shape[1]
    sobol = SobolEngine(dimension=d, scramble=True, seed=seed)
    u = sobol.draw(n).to(torch.double)
    return bounds[0] + (bounds[1] - bounds[0]) * u


def balanced_fidelity_init_3tier(n_init: int, seed: int, low_fidelity: float, medium_fidelity: float,
                                  target_fidelity: float, p_low: float = 0.5, p_medium: float = 0.3,
                                  min_each: int = 3) -> torch.Tensor:
    """Three-tier version of `balanced_fidelity_init`: fidelities are drawn
    with probabilities (p_low, p_medium, 1 - p_low - p_medium), with at
    least `min_each` points guaranteed for every tier.
    """
    g = torch.Generator().manual_seed(seed + 999_983)
    probs = torch.tensor([p_low, p_medium, max(0.0, 1.0 - p_low - p_medium)], dtype=torch.double)
    idx = torch.multinomial(probs, n_init, replacement=True, generator=g)
    fid_values = torch.tensor([low_fidelity, medium_fidelity, target_fidelity], dtype=torch.double)
    fid = fid_values[idx]

    k = min(min_each, n_init // 3)
    for level_idx, level_fid in enumerate(fid_values):
        count = int((fid == level_fid).sum())
        if count >= k:
            continue
        needed = k - count
        # take from the other tier with the largest surplus
        other_idxs = [i for i in range(3) if i != level_idx]
        other_idxs.sort(key=lambda i: -int((fid == fid_values[i]).sum()))
        for donor_i in other_idxs:
            if needed <= 0:
                break
            donor_fid = fid_values[donor_i]
            donor_positions = (fid == donor_fid).nonzero(as_tuple=True)[0]
            surplus = donor_positions.shape[0] - k
            take = min(needed, max(surplus, 0))
            if take > 0:
                fid[donor_positions[:take]] = level_fid
                needed -= take
    return fid


def balanced_fidelity_init(n_init: int, seed: int, cheap_fidelity: float, target_fidelity: float,
                            p_cheap: float = 0.7, min_each: int = 3) -> torch.Tensor:
    """Random Bernoulli(p_cheap) fidelity assignment with at least `min_each`
    points guaranteed for both fidelities. A discrepancy model needs at
    least three lower-fidelity points, and a method that starts with fewer
    would never acquire more.
    """
    g = torch.Generator().manual_seed(seed + 999_983)  # independent of the Sobol design stream
    fid = torch.where(torch.rand(n_init, generator=g, dtype=torch.double) < p_cheap,
                       torch.full((n_init,), cheap_fidelity, dtype=torch.double),
                       torch.full((n_init,), target_fidelity, dtype=torch.double))
    k = min(min_each, n_init // 2)
    n_cheap = int((fid == cheap_fidelity).sum())
    n_target = n_init - n_cheap
    if n_cheap < k:
        target_idx = (fid == target_fidelity).nonzero(as_tuple=True)[0]
        fid[target_idx[: (k - n_cheap)]] = cheap_fidelity
    elif n_target < k:
        cheap_idx = (fid == cheap_fidelity).nonzero(as_tuple=True)[0]
        fid[cheap_idx[: (k - n_target)]] = target_fidelity
    return fid


def is_target(fid_col: torch.Tensor, target_fidelity: float = 1.0, tol: float = 1e-9) -> torch.Tensor:
    return (fid_col - target_fidelity).abs() < tol


def simple_regret(train_x: torch.Tensor, train_obj: torch.Tensor, ndim: int,
                   fmax: float, target_fidelity: float = 1.0) -> float:
    """Simple regret based on the best value observed at the target fidelity.
    Lower-fidelity evaluations are not credited.
    """
    mask = is_target(train_x[:, ndim], target_fidelity)
    if not mask.any():
        return float(fmax)  # no target evaluation yet: maximal regret
    best = float(train_obj[mask].max())
    return float(fmax - best)


def inference_regret(model, ndim: int, fmax: float, bounds: torch.Tensor,
                      target_fidelity: float = 1.0, n_probe: int = 512) -> float:
    """Regret of the posterior-mean maximiser at the target fidelity,
    estimated on a random sample of the design space.
    """
    probe = bounds[0] + (bounds[1] - bounds[0]) * torch.rand(n_probe, ndim, dtype=torch.double)
    Xp = torch.cat([probe, torch.full((n_probe, 1), target_fidelity, dtype=torch.double)], dim=1)
    with torch.no_grad():
        post = model.posterior(Xp)
        mu = post.mean.squeeze(-1)
    best = float(mu.max())
    return float(fmax - best)


def augment(new_x, new_obj, train_x, train_obj):
    return torch.cat([train_x, new_x], dim=0), torch.cat([train_obj, new_obj], dim=0)



def log_init_curve(logger, train_x_full, train_obj, problem, target_fidelity, cheap_cost):
    """Emit one 'init_point' event per initialization evaluation, in
    evaluation order, so analysis can draw the full budget axis from 0
    (training phase included). Tracks cumulative spend and the running
    best high-fidelity value."""
    import torch as _t
    ndim = problem.ndim
    fmax = problem.fmax
    spent = 0.0
    best_hf = None
    for i in range(train_x_full.shape[0]):
        fid = float(train_x_full[i, ndim])
        spent += float(problem.cost(_t.tensor([fid], dtype=_t.double), cheap_cost))
        if abs(fid - target_fidelity) < 1e-9:
            v = float(train_obj[i])
            best_hf = v if best_hf is None else max(best_hf, v)
        logger.log_round(event="init_point", spent=round(spent, 6),
                         best_hf=best_hf,
                         abs_err=(abs(fmax - best_hf) if best_hf is not None else None))
