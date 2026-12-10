"""CAGES: Cost-Aware Gradient Entropy Search (Tang and Paulson, 2024,
arXiv:2405.07760), reimplemented from the paper and the authors' public
code (github.com/PaulsonLab/CAGES).

As in the reference: a MixedSingleTaskGP over (x, source) with an ARD-RBF
continuous kernel; an inner loop of queries chosen by the gradient
information gain per unit cost,
0.5 * (logdet Sigma_old - logdet Sigma_new) / cost(source), optimised over
the local box theta +/- 0.1 in normalised coordinates; a GP refit after
every query; then a normalised gradient step of size 0.05 and an
evaluation of the new incumbent at the target source.

Adaptations to this benchmark protocol:
  (i)   the initial design shared by all methods, with the incumbent
        started at the best initial target-fidelity point;
  (ii)  budget accounting in target equivalents using each benchmark's
        cost ladder, with fidelity tags treated as categorical sources;
  (iii) for tractability in high dimension, the inner loop uses
        min(ceil(d/2), 25) queries (SAMBO_CAGES_INNER overrides) and the
        GP is trained on the most recent 512 observations
        (SAMBO_CAGES_WINDOW);
  (iv)  the acquisition value is computed with an exact rank-one downdate,
        which gives the same value as the reference at lower cost.
"""
from __future__ import annotations
import math
import os

import torch
from botorch import fit_gpytorch_mll
from botorch.acquisition import AnalyticAcquisitionFunction
from botorch.models.gp_regression_mixed import MixedSingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim.optimize import optimize_acqf_mixed
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import RBFKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood

import config
from algorithm.base import log_init_curve, sobol_initial_design

LR = 0.05  # step size in normalised coordinates
BOX = 0.1  # half-width of the local acquisition box (normalised)
NUM_RESTARTS, RAW_SAMPLES = 5, 20


def _cont_kernel_factory(batch_shape, ard_num_dims, active_dims):
    return RBFKernel(batch_shape=batch_shape, ard_num_dims=ard_num_dims,
                     active_dims=active_dims,
                     lengthscale_constraint=GreaterThan(1e-4))


def _fit(train_xn, train_obj, ndim):
    lik = GaussianLikelihood(noise_constraint=GreaterThan(1e-4))
    model = MixedSingleTaskGP(train_xn, train_obj.view(-1, 1),
                              outcome_transform=Standardize(m=1),
                              likelihood=lik, cat_dims=[ndim],
                              cont_kernel_factory=_cont_kernel_factory)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    try:
        fit_gpytorch_mll(mll)
    except Exception:
        pass  # keep the previous hyperparameters, as in the reference
    return model


class _KernelParts:
    """Access to the two summands of the MixedSingleTaskGP kernel, with shape
    checks.
    """

    def __init__(self, model, ndim):
        self.model, self.D = model, ndim
        k = model.covar_module.kernels
        self.scale0, self.scale1 = k[0].outputscale, k[1].outputscale
        self.cont0 = k[0].base_kernel.kernels[0]
        self.cont1 = k[1].base_kernel.kernels[0]
        self.cat1 = k[1].base_kernel.kernels[1]

    def k_xX_dx(self, xn, Xn):
        """d/dx K(x, X), shape (n, D, N)."""
        D, n, N = self.D, xn.shape[0], Xn.shape[0]
        xc, Xc = xn[:, :D], Xn[:, :D]
        K1 = self.scale0 * self.cont0(xc, Xc).to_dense()
        K2 = self.scale1 * self.cont1(xc, Xc).to_dense()
        Kcat = self.cat1(xn, Xn).to_dense()
        ls0 = self.cont0.lengthscale.detach()
        ls1 = self.cont1.lengthscale.detach()
        diff = xc.view(n, 1, D) - Xc.view(1, N, D)
        d1 = -(diff * K1.view(n, N, 1)).transpose(1, 2) / (ls0.view(1, D, 1) ** 2)
        d2 = -(diff * (K2 * Kcat).view(n, N, 1)).transpose(1, 2) / (ls1.view(1, D, 1) ** 2)
        return d1 + d2

    def k_dx_dx(self, xn):
        """d2/dx2 K(x, x) at a single point, shape (D, D)."""
        D = self.D
        ls0 = self.cont0.lengthscale.detach()
        ls1 = self.cont1.lengthscale.detach()
        Kcat = self.cat1(xn, xn).to_dense().squeeze()
        return (self.scale0 * torch.eye(D, dtype=xn.dtype) / ls0.view(D, 1) ** 2
                + self.scale1 * Kcat * torch.eye(D, dtype=xn.dtype) / ls1.view(D, 1) ** 2)


class _State:
    """Quantities cached after each refit for the rank-one acquisition."""

    def __init__(self, model, theta_n, ndim):
        self.parts = _KernelParts(model, ndim)
        X = model.train_inputs[0]
        self.X = X
        noise = model.likelihood.noise.detach()
        K = model.covar_module(X, X).to_dense() + noise * torch.eye(len(X), dtype=X.dtype)
        self.K_inv = torch.linalg.inv(K)
        self.noise = noise
        self.kdx = self.parts.k_xX_dx(theta_n, X)[0]           # (D, N)
        self.A = self.kdx @ self.K_inv                          # (D, N)
        var = self.parts.k_dx_dx(theta_n) - self.A @ self.kdx.T
        var = 0.5 * (var + var.T) + 1e-10 * torch.eye(var.shape[0], dtype=X.dtype)
        self.var_old = var
        self.var_old_inv = torch.linalg.inv(var)
        sign, self.logdet_old = torch.linalg.slogdet(var)
        self.theta_n = theta_n

    def gradient(self, model):
        Y = model.train_targets
        prior = model.mean_module(self.X)[0]
        return (self.A @ (Y - prior)).detach()


class _GradInfoPerCost(AnalyticAcquisitionFunction):
    """0.5 * (logdet_old - logdet_new) / cost, by exact rank-one downdate."""

    def __init__(self, model, state, cost_of_tag, ndim):
        super().__init__(model=model)
        self.state, self.cost_of_tag, self.D = state, cost_of_tag, ndim

    def forward(self, thetas):
        st, out = self.state, []
        for cand in thetas:                      # (q=1, D+1)
            xn = cand.view(1, -1)
            kXc = st.parts.model.covar_module(st.X, xn).to_dense().view(-1)   # (N,)
            kcc = (st.parts.model.covar_module(xn, xn).to_dense().view(())
                   + st.noise)
            # In exact arithmetic s >= noise (kcc includes it) and the
            # rank-one reduction factor lies in [0, 1]; enforce both so the
            # surface stays finite and differentiable near training points.
            s = (kcc - kXc @ st.K_inv @ kXc).clamp_min(1e-8)
            w = st.A @ kXc - st.parts.k_xX_dx(st.theta_n, xn)[0].view(-1)     # (D,)
            # logdet(var_old - w w^T / s) = logdet_old + log(1 - w^T var_old_inv w / s)
            red = (1.0 - (w @ st.var_old_inv @ w) / s).clamp(1e-9, 1.0)
            gain = -0.5 * torch.log(red)
            tag = float(cand.view(-1)[self.D])
            out.append((gain / self.cost_of_tag[round(tag, 6)]).view(1))
        return torch.cat(out)


def run(problem, budget: float, cheap_cost: float, seed: int, logger,
        target_fidelity: float = 1.0, low_fidelity: float = 0.2,
        medium_fidelity: float = 0.6, **kwargs):
    torch.manual_seed(seed)
    ndim, bounds, fmax = problem.ndim, problem.bounds, problem.fmax
    lb, ub = bounds[0], bounds[1]
    span = (ub - lb).clamp_min(1e-12)
    two_level = bool(os.environ.get("SAMBO_TWO_FIDELITY"))
    tags = [low_fidelity, target_fidelity] if two_level else \
           [low_fidelity, medium_fidelity, target_fidelity]
    cost_of = {round(t, 6): float(problem.cost(torch.tensor([t], dtype=torch.double),
                                               cheap_cost)) for t in tags}

    # --- initial design shared with the other multi-fidelity methods ---
    _B = float(os.environ.get("SAMBO_INIT_BUDGET", 20))
    _cl = cost_of[round(low_fidelity, 6)]
    _nh = 7
    _nm = 0 if two_level else 7
    _cm = 0.0 if two_level else cost_of[round(medium_fidelity, 6)]
    _nl = max(0, int((_B - _nh * 1.0 - _nm * _cm) // _cl))
    n_init = _nl + _nm + _nh
    init_x = sobol_initial_design(bounds, n_init, seed)
    fid_init = torch.cat([torch.full((_nl,), low_fidelity, dtype=torch.double),
                          torch.full((_nm,), medium_fidelity, dtype=torch.double),
                          torch.full((_nh,), target_fidelity, dtype=torch.double)])
    train_x = torch.cat([init_x, fid_init.unsqueeze(-1)], dim=1)
    train_obj = problem.evaluate(train_x)
    log_init_curve(logger, train_x, train_obj, problem, target_fidelity, cheap_cost)
    spent = float(problem.cost(fid_init, cheap_cost).sum())

    hf = fid_init == target_fidelity
    best_hf = float(train_obj[hf].max())
    theta_x = train_x[hf][int(train_obj[hf].argmax()), :ndim].clone()

    n_inner = int(os.environ.get("SAMBO_CAGES_INNER", min(max(1, math.ceil(ndim / 2)), 25)))
    window = int(os.environ.get("SAMBO_CAGES_WINDOW", 512))
    tgt_cost = cost_of[round(target_fidelity, 6)]

    def norm(x):
        return (x - lb) / span

    round_idx, sr, ir = 0, fmax - best_hf, fmax - best_hf
    while spent + tgt_cost <= budget and round_idx < config.MAX_ROUNDS:
        xw = train_x[-window:]
        xn_w = torch.cat([norm(xw[:, :ndim]), xw[:, ndim:]], dim=1)
        model = _fit(xn_w, train_obj[-window:], ndim)
        theta_n = torch.cat([norm(theta_x), torch.tensor([target_fidelity],
                            dtype=torch.double)]).view(1, -1)
        state = _State(model, theta_n, ndim)

        for _ in range(n_inner):
            affordable = [t for t in tags if spent + cost_of[round(t, 6)] + tgt_cost <= budget]
            if not affordable:
                break
            acq = _GradInfoPerCost(model, state, cost_of, ndim)
            lo = (theta_n[0, :ndim] - BOX).clamp(0.0, 1.0)
            hi = (theta_n[0, :ndim] + BOX).clamp(0.0, 1.0)
            b = torch.stack([torch.cat([lo, torch.tensor([min(tags)], dtype=torch.double)]),
                             torch.cat([hi, torch.tensor([max(tags)], dtype=torch.double)])])
            try:
                try:
                    cand, _v = optimize_acqf_mixed(
                        acq_function=acq, bounds=b, q=1,
                        fixed_features_list=[{ndim: t} for t in affordable],
                        num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES,
                        options={"maxiter": 60},
                        retry_on_optimization_warning=False)
                except TypeError:  # older BoTorch versions do not accept the retry argument
                    cand, _v = optimize_acqf_mixed(
                        acq_function=acq, bounds=b, q=1,
                        fixed_features_list=[{ndim: t} for t in affordable],
                        num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES,
                        options={"maxiter": 60})
            except Exception:
                break
            tag = float(cand[0, ndim])
            x_raw = lb + span * cand[0, :ndim]
            new_pt = torch.cat([x_raw, torch.tensor([tag], dtype=torch.double)]).view(1, -1)
            y_new = problem.evaluate(new_pt)
            train_x = torch.cat([train_x, new_pt])
            train_obj = torch.cat([train_obj, y_new])
            spent += cost_of[round(tag, 6)]
            if abs(tag - target_fidelity) < 1e-9:
                best_hf = max(best_hf, float(y_new))
            xw = train_x[-window:]
            xn_w = torch.cat([norm(xw[:, :ndim]), xw[:, ndim:]], dim=1)
            model = _fit(xn_w, train_obj[-window:], ndim)
            state = _State(model, theta_n, ndim)

        grad = state.gradient(model)
        gn = grad.norm().clamp_min(1e-12)
        theta_normed = (norm(theta_x) + LR * grad / gn).clamp(0.0, 1.0)
        theta_x = lb + span * theta_normed
        inc = torch.cat([theta_x, torch.tensor([target_fidelity],
                        dtype=torch.double)]).view(1, -1)
        y_inc_t = problem.evaluate(inc)
        y_inc = float(y_inc_t.reshape(-1)[0])
        train_x = torch.cat([train_x, inc])
        train_obj = torch.cat([train_obj, y_inc_t])
        spent += tgt_cost
        best_hf = max(best_hf, y_inc)
        round_idx += 1
        sr, ir = fmax - best_hf, fmax - y_inc
        logger.log_round(round=round_idx, fidelity=target_fidelity, cost=tgt_cost,
                         spent=spent, budget_total=budget, budget_left=budget - spent,
                         best_hf=best_hf, simple_regret=sr, inference_regret=ir,
                         acqf="CAGES-gradinfo")

    final = {"final_simple_regret": sr, "final_inference_regret": ir, "rounds": round_idx}
    payload = {"train_x": train_x, "train_obj": train_obj,
               "simple_regret": sr, "inference_regret": ir}
    return final, payload
