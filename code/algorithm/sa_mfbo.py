"""SA-MFBO: Structure-Aware Multi-Fidelity Bayesian Optimisation.

Each round selects one of two mechanisms through an adaptive portfolio.

Direction mechanism (arm A)
    Lower-fidelity evaluations estimate a search direction at the incumbent
    with SPSA. The estimate is corrected by the gradient of the discrepancy
    GP posterior mean, weighted by the calibration screen. Local candidates
    are ranked by the posterior mean of the fused GP and the best ones are
    evaluated at the target fidelity.

Value mechanism (arm B)
    One target-fidelity query that maximises LogEI on the target GP inside
    a TuRBO-style trust region.

Portfolio
    EXP3-style importance-weighted update on the cost-normalised incumbent
    improvement of the selected arm.

Safeguards
    The direction arm is eligible only for d >= D_MIN, when at least one
    lower fidelity passes the calibration screen, and while its probe
    budget share is not exhausted. The first round after a trust-region
    restart uses the value arm. The recommendation is the best observed
    target-fidelity point.

Equation numbers in the comments refer to the paper.
"""
from __future__ import annotations
import math
import torch
import config
from botorch.acquisition import qLogExpectedImprovement
from algorithm.core.trust_region import TrustRegion
from algorithm.base import sobol_initial_design, optimize_candidate, \
    simple_regret as base_simple_regret, augment
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from algorithm.discrepancy import (
    delta_confidence, _build_delta_gp, _delta_lengthscale,
)

# Surrogate models. Value models are fitted by marginal likelihood and
# fall back to a fixed isotropic lengthscale if the fit fails. Discrepancy
# GPs use fixed hyperparameters.


def _fit_value_gp(X, y, ndim, bounds):
    """Fit a SingleTaskGP by marginal likelihood. Falls back to a fixed
    isotropic lengthscale if the fit fails. Returns (model, mle_ok).
    """
    model = SingleTaskGP(X, y,
                         input_transform=Normalize(d=ndim, bounds=bounds),
                         outcome_transform=Standardize(m=1))
    try:
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        model.eval()
        return model, True
    except Exception:
        try:
            model.covar_module.base_kernel.lengthscale = _delta_lengthscale(X, bounds)
        except Exception:
            pass
        model.eval()
        return model, False


def _fit_stack(X_lo, y_lo, X_md, y_md, X_hi, y_hi, ndim, bounds):
    """Fit the target GP, one discrepancy GP per lower fidelity (relative to
    the target posterior mean), and the fused GP.
    Returns (fused, hf_model, d_lo, d_md, hf_mle, fused_mle).
    """
    hf_model, hf_mle = (None, False)
    if X_hi.shape[0] >= 3:
        hf_model, hf_mle = _fit_value_gp(X_hi, y_hi, ndim, bounds)

    def tier(Xt, yt):
        if Xt.shape[0] == 0 or hf_model is None:
            return None, yt
        with torch.no_grad():
            mu_hi = hf_model.posterior(Xt).mean.squeeze(-1)
        disc = yt.squeeze(-1) - mu_hi
        try:
            dm = _build_delta_gp(Xt, disc, bounds)
            with torch.no_grad():
                dmu = dm.posterior(Xt).mean.squeeze(-1)
            return dm, (yt.squeeze(-1) - dmu).unsqueeze(-1)
        except Exception:
            return None, yt

    d_lo, y_lo_c = tier(X_lo, y_lo)
    d_md, y_md_c = tier(X_md, y_md)
    X_all = torch.cat([X_lo, X_md, X_hi], dim=0)
    y_all = torch.cat([y_lo_c, y_md_c, y_hi], dim=0)
    fused, fused_mle = _fit_value_gp(X_all, y_all, ndim, bounds)
    return fused, hf_model, d_lo, d_md, hf_mle, fused_mle

# ---- fixed configuration ----
N_INIT_PER_DIM = 2
MIN_N_INIT = 9
D_MIN = 15  # direction arm is eligible for d >= D_MIN


def _d_min() -> int:
    """Direction-arm threshold, read at call time so that the ungated
    variant (SAMBO_D_MIN=0) takes effect after import.
    """
    import os as _os
    return int(_os.environ.get("SAMBO_D_MIN", str(D_MIN)))
K_PAIRS = 3  # SPSA probe pairs per direction round (k)
MU_COEFF = 0.1  # base probe radius coefficient
M_LINE = 3  # target evaluations per direction round (n_hf)
BETA_CHEAP = 0.25  # cap on SPSA probe spending, as a fraction of the total budget
CFS_ALPHA = 0.1  # alpha of Eq. (8)
CFS_Q0 = 2.0  # Q_0 of Eq. (9)
CFS_SMIN = 0.3  # C_min of Eq. (11)
HEDGE_ETA = 0.8  # portfolio learning rate (eta)
HEDGE_GAMMA = 0.25  # portfolio exploration rate (gamma)
BB_CLIP = (0.2, 5.0)  # clip interval of the Barzilai-Borwein scale
LINE_GRID = 257
PLANE_GRID = 25
IG_SHRINK, IG_EXPAND, IG_PROBE_N = 0.02, 0.15, 64


def _avg_var(model, probe):
    with torch.no_grad():
        return float(model.posterior(probe).variance.squeeze(-1).mean())


def _delta_mean_grad(delta_model, c):
    if delta_model is None:
        return None
    try:
        cg = c.clone().detach().unsqueeze(0).requires_grad_(True)
        mu = delta_model.posterior(cg).mean.sum()
        g, = torch.autograd.grad(mu, cg)
        return g.squeeze(0).detach()
    except Exception:
        return None


def _conformal_q(delta_model, X_tier, y_delta, alpha=CFS_ALPHA):
    """Empirical (1 - alpha) quantile of the standardised discrepancy
    residuals on the fidelity's own observations (Eqs. 7-8). The index of
    the order statistic is capped at the number of observations.
    """
    if delta_model is None or X_tier.shape[0] < 4:
        return None
    try:
        with torch.no_grad():
            post = delta_model.posterior(X_tier)
            mu = post.mean.squeeze(-1)
            sd = post.variance.clamp_min(1e-12).sqrt().squeeze(-1)
        r = ((y_delta.squeeze(-1) - mu).abs() / sd)
        n = r.shape[0]
        k = min(n - 1, int(math.ceil((n + 1) * (1 - alpha))) - 1)
        return float(torch.sort(r).values[k])
    except Exception:
        return None


def _screen(delta_model, q, x):
    if delta_model is None or q is None:
        return 0.0
    conf = delta_confidence(delta_model, x.unsqueeze(0))
    if conf != conf:
        conf = 0.0
    return max(0.0, min(1.0, conf)) * min(1.0, CFS_Q0 / max(q, 1e-9))


def _safe_candidate(acqf, model, tr_bounds, gen):
    """Acquisition optimisation with numerical fallbacks: L-BFGS on the
    acquisition function, then scoring of 512 random points, then the
    posterior-mean maximiser, then the trust-region centre. Never raises.
    """
    try:
        return optimize_candidate(acqf, tr_bounds).squeeze(0)
    except Exception:
        pass
    D = tr_bounds.shape[1]
    cand = tr_bounds[0] + (tr_bounds[1] - tr_bounds[0]) * torch.rand(512, D, generator=gen, dtype=torch.double)
    try:
        with torch.no_grad():
            sc = acqf(cand.unsqueeze(1)).squeeze(-1)
        sc = torch.nan_to_num(sc, nan=float("-inf"), posinf=float("-inf"))
        if torch.isfinite(sc).any():
            return cand[torch.argmax(sc)]
    except Exception:
        pass
    try:
        with torch.no_grad():
            mu = model.posterior(cand).mean.squeeze(-1)
        mu = torch.nan_to_num(mu, nan=float("-inf"), posinf=float("-inf"))
        if torch.isfinite(mu).any():
            return cand[torch.argmax(mu)]
    except Exception:
        pass
    return (tr_bounds[0] + tr_bounds[1]) / 2.0


def _spsa(problem, c, mu_vec, k, fid, bounds, gen):
    D = c.shape[-1]
    xs, deltas, scales = [], [], []
    for _ in range(k):
        d = (torch.randint(0, 2, (D,), generator=gen, dtype=torch.double) * 2 - 1)
        step = mu_vec * d
        with torch.no_grad():
            hi_room = torch.where(step > 0, (bounds[1] - c) / step, (bounds[0] - c) / step)
            lo_room = torch.where(step > 0, (c - bounds[0]) / step, (c - bounds[1]) / step)
            sc = float(torch.clamp(torch.min(hi_room.min(), lo_room.min()), max=1.0))
        if sc < 0.05:
            continue
        xs += [c + sc * step, c - sc * step]; deltas.append(d); scales.append(sc)
    if not xs:
        return None, None, None, 0
    X = torch.stack(xs)
    Xf = torch.cat([X, torch.full((X.shape[0], 1), fid, dtype=torch.double)], dim=1)
    y = problem.evaluate(Xf)
    g = torch.zeros(D, dtype=torch.double)
    for i, (d, sc) in enumerate(zip(deltas, scales)):
        g += float(y[2 * i] - y[2 * i + 1]) / (2.0 * sc * mu_vec * d)
    return g / len(deltas), Xf, y, X.shape[0]


def _line_pts(score, c, direction, tr_bounds, m):
    d = direction / direction.norm().clamp_min(1e-12)
    with torch.no_grad():
        pos = torch.where(d > 0, (tr_bounds[1] - c) / d, (tr_bounds[0] - c) / d)
        neg = torch.where(d > 0, (c - tr_bounds[0]) / d, (c - tr_bounds[1]) / d)
        mask = d.abs() > 1e-12
        t_max = float(pos[mask].min().clamp(min=0.0)); t_min = -float(neg[mask].min().clamp(min=0.0))
    if t_max - t_min < 1e-9:
        return None
    ts = torch.linspace(t_min, t_max, LINE_GRID, dtype=torch.double)
    P = c.unsqueeze(0) + ts.unsqueeze(-1) * d.unsqueeze(0)
    sc = torch.nan_to_num(score(P), nan=float("-inf"), posinf=float("-inf"))
    sep = (t_max - t_min) / (2.0 * m)
    chosen, tt = [], []
    for i in torch.argsort(sc, descending=True):
        t = float(ts[i])
        if all(abs(t - u) >= sep for u in tt):
            chosen.append(P[i]); tt.append(t)
        if len(chosen) == m:
            break
    return chosen


def _plane_pts(score, c, d1r, d2r, tr_bounds, m):
    d1 = d1r / d1r.norm().clamp_min(1e-12)
    d2 = d2r - (d2r @ d1) * d1
    if d2.norm() < 1e-9:
        return None
    d2 = d2 / d2.norm()
    def ext(d):
        pos = torch.where(d > 0, (tr_bounds[1] - c) / d, (tr_bounds[0] - c) / d)
        neg = torch.where(d > 0, (c - tr_bounds[0]) / d, (c - tr_bounds[1]) / d)
        msk = d.abs() > 1e-12
        return -float(neg[msk].min().clamp(min=0.0)), float(pos[msk].min().clamp(min=0.0))
    a0, a1 = ext(d1); b0, b1 = ext(d2)
    if a1 - a0 < 1e-9 or b1 - b0 < 1e-9:
        return None
    A, B = torch.meshgrid(torch.linspace(a0, a1, PLANE_GRID, dtype=torch.double),
                          torch.linspace(b0, b1, PLANE_GRID, dtype=torch.double), indexing='ij')
    P = c.unsqueeze(0) + A.reshape(-1, 1) * d1.unsqueeze(0) + B.reshape(-1, 1) * d2.unsqueeze(0)
    ok = ((P >= tr_bounds[0] - 1e-12) & (P <= tr_bounds[1] + 1e-12)).all(-1)
    P, Af, Bf = P[ok], A.reshape(-1)[ok], B.reshape(-1)[ok]
    if P.shape[0] == 0:
        return None
    sc = torch.nan_to_num(score(P), nan=float("-inf"), posinf=float("-inf"))
    sep = 0.5 * min(a1 - a0, b1 - b0) / m
    chosen, cc = [], []
    for i in torch.argsort(sc, descending=True):
        ab = (float(Af[i]), float(Bf[i]))
        if all((ab[0]-u)**2 + (ab[1]-v)**2 >= sep**2 for u, v in cc):
            chosen.append(P[i]); cc.append(ab)
        if len(chosen) == m:
            break
    return chosen


from algorithm.base import log_init_curve


def run(problem, budget: float, cheap_cost: float, seed: int, logger,
        target_fidelity: float = 1.0, low_fidelity: float = 0.2, medium_fidelity: float = 0.6,
        k_pairs: int = K_PAIRS, mu_coeff: float = MU_COEFF, m_line: int = M_LINE,
        beta_cheap: float = BETA_CHEAP, **kwargs) -> dict:
    torch.manual_seed(seed)
    _abl = __import__("os").environ.get("SAMBO_ABLATE", "")  # "" | no_screen | no_correction | no_armA | no_armB
    ndim, bounds, fmax = problem.ndim, problem.bounds, problem.fmax

    cost_of = lambda f: float(problem.cost(torch.tensor([f], dtype=torch.double), cheap_cost))
    # Default initial design, used when no shared protocol is set: the cost
    # model determines the share of lower-fidelity points.
    import os as _os
    B_init = float(min(max(5, 2 * ndim), 20))
    c_lo, c_md = cost_of(low_fidelity), cost_of(medium_fidelity)
    if _os.environ.get("SAMBO_INIT_BUDGET"):
        # Shared experimental protocol: every multi-fidelity method starts from
        # 7 target points, 7 intermediate points (three-level regime only), and
        # spends the rest of the initial budget at the lowest fidelity.
        B_init = float(_os.environ["SAMBO_INIT_BUDGET"])
        n_hi_init = 7
        n_md_init = 0 if _os.environ.get("SAMBO_TWO_FIDELITY") else 7
        n_lo_init = max(0, int((B_init - n_hi_init - n_md_init * c_md) // c_lo))
    else:
        phi = 0.3 * max(0.0, 1.0 - c_lo)
        n_hi_init = max(4, int(round((1.0 - phi) * B_init)))
        cheap_budget = max(0.0, B_init - n_hi_init)
        n_lo_init = min(int((0.67 * cheap_budget) // max(c_lo, 1e-9)), int(2 * B_init))
        n_md_init = min(int((0.33 * cheap_budget) // max(c_md, 1e-9)), int(B_init))
    n_init = n_lo_init + n_md_init + n_hi_init
    init_x = sobol_initial_design(bounds, n_init, seed)
    fid_init = torch.cat([torch.full((n_lo_init,), low_fidelity, dtype=torch.double),
                          torch.full((n_md_init,), medium_fidelity, dtype=torch.double),
                          torch.full((n_hi_init,), target_fidelity, dtype=torch.double)])
    train_x = torch.cat([init_x, fid_init.unsqueeze(-1)], dim=1)
    train_obj = problem.evaluate(train_x)
    log_init_curve(logger, train_x, train_obj, problem, target_fidelity, cheap_cost)
    spent = float(problem.cost(fid_init, cheap_cost).sum())
    budget_left = budget - spent
    spsa_spent = 0.0
    round_idx = 0
    sr = base_simple_regret(train_x, train_obj, ndim, fmax, target_fidelity)
    ir = sr

    # The trust region starts at its maximum length, so the value arm searches
    # the full domain until repeated failures shrink it.
    tr = TrustRegion(ndim, length_init=1.0, fail_tol=max(4, min(ndim // 2, 10)))
    momentum = None
    prev_c, prev_g = None, None            # Barzilai-Borwein state
    force_B = False  # the first round after a restart uses the value arm
    logw = torch.zeros(2, dtype=torch.double)  # portfolio log-weights [A, B]
    imp_scale = None
    armA_tried = False  # the first eligible direction round is assigned to arm A
    g_spsa = torch.Generator().manual_seed(seed * 104729 + 17)

    while budget_left > 1e-9:
        round_idx += 1
        lm = (train_x[:, ndim] - low_fidelity).abs() < 1e-9
        mm = (train_x[:, ndim] - medium_fidelity).abs() < 1e-9
        tm = (train_x[:, ndim] - target_fidelity).abs() < 1e-9
        X_lo, y_lo = train_x[lm][:, :ndim], train_obj[lm]
        X_md, y_md = train_x[mm][:, :ndim], train_obj[mm]
        X_hi, y_hi = train_x[tm][:, :ndim], train_obj[tm]
        best_prev = float(y_hi.max()) if y_hi.numel() else float(train_obj.max())

        fused, hf_model, d_lo, d_md, hf_mle, fused_mle = _fit_stack(
            X_lo, y_lo, X_md, y_md, X_hi, y_hi, ndim, bounds)

        # Value acquisition uses the target GP. The fused GP only ranks the
        # directional candidates.
        vmodel = hf_model if hf_model is not None else fused
        if tr.should_restart():
            center = sobol_initial_design(bounds, 1, seed * 1000 + round_idx).squeeze(0)
            tr.restart(); momentum = None; prev_c = prev_g = None
            force_B = True
        elif X_hi.shape[0] > 0:
            center = X_hi[torch.argmax(y_hi.squeeze(-1))]  # best observed target-fidelity point
        else:
            center = (bounds[0] + bounds[1]) / 2
        if tr.length >= tr.length_max - 1e-9:
            tr_bounds = bounds.clone()  # full domain while the region is at its maximum length
        else:
            lo_b, hi_b = tr.box(center, bounds)
            tr_bounds = torch.stack([lo_b, hi_b])

        # ---- calibration screen (Eqs. 7-11) ----
        def tier_q(dm, Xt, y_t):
            if dm is None or Xt.shape[0] < 4:
                return None
            with torch.no_grad():
                mu_hi = hf_model.posterior(Xt).mean.squeeze(-1) if hf_model is not None and X_hi.shape[0] >= 3 else None
            if mu_hi is None:
                return None
            y_delta = (y_t.squeeze(-1) - mu_hi).unsqueeze(-1)  # discrepancy relative to the target posterior mean
            return _conformal_q(dm, Xt, y_delta)
        q_lo = tier_q(d_lo, X_lo, y_lo)
        q_md = tier_q(d_md, X_md, y_md)
        S_lo = _screen(d_lo, q_lo, center)
        S_md = _screen(d_md, q_md, center)
        # Eligibility depends on the calibration factor C_m only (Eq. 11).
        cal_lo = min(1.0, CFS_Q0 / max(q_lo, 1e-9)) if q_lo is not None else 0.0
        cal_md = min(1.0, CFS_Q0 / max(q_md, 1e-9)) if q_md is not None else 0.0
        if _abl == "no_screen":
            cal_lo = cal_md = 1.0
            S_lo = 1.0 if q_lo is not None else S_lo
            S_md = 1.0 if q_md is not None else S_md

        # ---- arm selection (Eq. 17) ----
        armA_ok = (ndim >= _d_min()) and not force_B
        spsa_cost = 2 * k_pairs * cost_of(low_fidelity if S_lo >= S_md else medium_fidelity)
        armA_ok = armA_ok and (spsa_spent + spsa_cost <= beta_cheap * budget) \
            and (budget_left > spsa_cost + cost_of(target_fidelity)) \
            and max(cal_lo, cal_md) >= CFS_SMIN and _abl != "no_armA"
        if armA_ok:
            base_p = torch.softmax(logw, dim=0)
            pA = (1 - HEDGE_GAMMA) * float(base_p[0]) + HEDGE_GAMMA / 2.0
            if not armA_tried:
                arm, pA = 'A', max(pA, 0.5)  # first eligible direction round
            else:
                arm = 'A' if float(torch.rand(1, generator=g_spsa)) < pA else 'B'
        else:
            arm, pA = 'B', 0.0
        force_B = False

        round_cost, n_lo = 0.0, 0
        vertex_used = False
        n_md_e, n_hi_e = 0, 0
        c_lo = c_md = c_hi = 0.0
        grad_mode, bb = 'none', 1.0

        def hf_eval(x):
            nonlocal round_cost, n_hi_e, c_hi, budget_left, spent, train_x, train_obj
            cv = cost_of(target_fidelity)
            if cv > budget_left:
                return False
            nx = torch.cat([x.unsqueeze(0), torch.full((1, 1), target_fidelity, dtype=torch.double)], dim=1)
            ny = problem.evaluate(nx)
            train_x, train_obj = augment(nx, ny, train_x, train_obj)
            budget_left -= cv; spent += cv; round_cost += cv; n_hi_e += 1; c_hi += cv
            return True

        def mean_score(P):
            with torch.no_grad():
                return fused.posterior(P).mean.squeeze(-1)

        if _abl == 'no_armB' and armA_ok:
            arm = 'A'
        if arm == 'A':
            g_fid = low_fidelity if S_lo >= S_md else medium_fidelity
            g_delta_model = d_lo if g_fid == low_fidelity else d_md
            S_use = max(S_lo, S_md)
            mu_vec = mu_coeff * bb * tr.length * (bounds[1] - bounds[0]) / 2.0
            # If the incumbent lies on the boundary, probe around a point projected
            # inward so that the symmetric SPSA pairs remain feasible.
            c_probe = torch.min(torch.max(center, bounds[0] + mu_vec), bounds[1] - mu_vec)
            g_raw, Xg, yg, n_ev = _spsa(problem, c_probe, mu_vec, k_pairs, g_fid, bounds, g_spsa)
            if g_raw is not None:
                armA_tried = True
                train_x, train_obj = augment(Xg, yg, train_x, train_obj)
                ce = n_ev * cost_of(g_fid)
                round_cost += ce; budget_left -= ce; spent += ce; spsa_spent += ce
                if g_fid == low_fidelity:
                    n_lo += n_ev; c_lo += ce
                else:
                    n_md_e += n_ev; c_md += ce
                gd = _delta_mean_grad(g_delta_model, center)
                # grad f = grad f_low - grad delta (Eq. 13)
                if _abl == "no_correction":
                    g_hat, grad_mode = g_raw, "raw"
                else:
                    g_hat = g_raw - S_use * gd if gd is not None else g_raw
                grad_mode = 'shrunk' if gd is not None else 'raw'
                # Barzilai-Borwein scale (Eq. 14)
                if prev_c is not None and prev_g is not None:
                    s_v, y_v = center - prev_c, g_hat - prev_g
                    denom = float(y_v @ y_v)
                    if denom > 1e-12:
                        bb_new = abs(float(s_v @ y_v)) / denom
                        base = float((mu_coeff * tr.length * (bounds[1] - bounds[0]) / 2.0).mean())
                        bb = min(max(bb_new / max(base, 1e-9), BB_CLIP[0]), BB_CLIP[1])
                prev_c, prev_g = center.clone(), g_hat.clone()
                pts = _plane_pts(mean_score, center, g_hat, momentum, tr_bounds, m_line) \
                    if momentum is not None else None
                if pts is None:
                    pts = _line_pts(mean_score, center, g_hat, tr_bounds, m_line)
                if pts is None:
                    pts = [_safe_candidate(qLogExpectedImprovement(vmodel, best_f=best_prev),
                                           vmodel, tr_bounds, g_spsa)]
                # Line case: evaluate the two best-ranked points, fit a parabola through
                # them and the incumbent, and place the third evaluation at its vertex
                # when the vertex is a maximum inside the bracket that predicts an
                # improvement. Otherwise evaluate the third-ranked point.
                vertex_used = False
                if momentum is None and len(pts) >= 3 and X_hi.shape[0] > 0:
                    d_unit = g_hat / g_hat.norm().clamp_min(1e-12)
                    f_c = float(y_hi.max())
                    done, tv, yv = [], [], []
                    for x in pts[:2]:
                        n_before = train_obj.shape[0]
                        if not hf_eval(x):
                            break
                        done.append(x)
                        tv.append(float((x - center) @ d_unit))
                        yv.append(float(train_obj[n_before]))
                    third = pts[2]
                    if len(done) == 2 and abs(tv[0] - tv[1]) > 1e-12 and min(abs(tv[0]), abs(tv[1])) > 1e-12:
                        t1, t2 = tv; y1, y2 = yv
                        den1 = t1 * (t1 - t2); den2 = t2 * (t2 - t1)
                        a = (y1 - f_c) / den1 + (y2 - f_c) / den2
                        b = -((y1 - f_c) * t2 / den1 + (y2 - f_c) * t1 / den2)
                        if a < -1e-12:                       # concave => interior maximum
                            t_star = -b / (2 * a)
                            lo_t, hi_t = min(0.0, t1, t2), max(0.0, t1, t2)
                            pred = f_c + b * t_star + a * t_star ** 2
                            if lo_t < t_star < hi_t and pred > max(f_c, y1, y2):
                                cand = (center + t_star * d_unit).clamp(bounds[0], bounds[1])
                                third, vertex_used = cand, True
                    hf_eval(third)
                else:
                    for x in pts:
                        if not hf_eval(x):
                            break
            else:
                arm = 'B'  # probes infeasible at this centre: use the value arm

        if arm == 'B':
            acqf = qLogExpectedImprovement(vmodel, best_f=best_prev)
            hf_eval(_safe_candidate(acqf, vmodel, tr_bounds, g_spsa))

        # step direction of this round's best target evaluation
        tm2 = (train_x[:, ndim] - target_fidelity).abs() < 1e-9
        if tm2.any():
            Xt2, yt2 = train_x[tm2][:, :ndim], train_obj[tm2].squeeze(-1)
            step = Xt2[torch.argmax(yt2)] - center
            if step.norm() > 1e-9:
                momentum = step / step.norm()
            best_now = float(yt2.max())
        else:
            best_now = best_prev

        tr.update(best_now > best_prev + 1e-12)  # success and failure counters update the trust region

        # Portfolio reward: cost-normalised improvement, importance-weighted (Eqs. 18-19).
        imp = max(0.0, best_now - best_prev)
        if imp_scale is None or imp > imp_scale:
            imp_scale = max(imp, 1e-9)
        if round_cost > 1e-12 and armA_ok:
            r = (imp / imp_scale) / max(round_cost, 1e-9)
            idx = 0 if arm == 'A' else 1
            prob = pA if arm == 'A' else (1.0 - pA)
            logw[idx] += HEDGE_ETA * r / max(prob, 1e-3)
            logw -= logw.max()  # numerical stability

        sr = base_simple_regret(train_x, train_obj, ndim, fmax, target_fidelity)
        with torch.no_grad():
            pr = bounds[0] + (bounds[1] - bounds[0]) * torch.rand(256, ndim, dtype=torch.double)
            ir = float(fmax - float(fused.posterior(pr).mean.max()))
        logger.log_round(round=round_idx, fidelity=target_fidelity, cost=round_cost,
                         spent=spent, budget_total=budget, budget_left=budget_left,
                         simple_regret=sr, inference_regret=ir, tr_length=tr.length,
                         delta_rho=float(max(S_lo, S_md)), arm=arm, pA=pA,
                         grad_mode=grad_mode, bb=bb, S_lo=S_lo, S_md=S_md,
                         q_lo=q_lo if q_lo is not None else float('nan'),
                         q_md=q_md if q_md is not None else float('nan'),
                         n_lo=n_lo, n_md=n_md_e, n_hi=n_hi_e,
                         hf_mle=bool(hf_mle), fused_mle=bool(fused_mle),
                         vertex_used=bool(vertex_used) if arm == 'A' else False,
                         init_lo=n_lo_init, init_md=n_md_init, init_hi=n_hi_init,
                         cost_lo=c_lo, cost_md=c_md, cost_hi=c_hi,
                         spsa_spent=spsa_spent)
        if round_cost <= 1e-12:
            break
        if round_idx > config.MAX_ROUNDS:
            break

    final = {"final_simple_regret": sr, "final_inference_regret": ir, "rounds": round_idx}
    payload = {"train_x": train_x, "train_obj": train_obj, "simple_regret": sr, "inference_regret": ir}
    return final, payload
