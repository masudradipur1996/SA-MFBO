"""Gaussian process construction and fitting utilities. Fitting uses
`fit_gpytorch_mll` and retries with increasing Cholesky jitter on numerical
failure.
"""
from __future__ import annotations
import warnings
import torch
import gpytorch
from botorch.models.gp_regression_fidelity import SingleTaskMultiFidelityGP
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import GammaPrior


def build_mf_gp(train_x: torch.Tensor, train_obj: torch.Tensor, ndim: int,
                 kernel: str = "lineartruncated"):
    """Standard BoTorch multi-fidelity GP. The same surrogate class is used by
    all joint-model baselines, so that differences between them come from
    the acquisition rule.
    """
    fidelity_dims = [ndim]
    linear_truncated = (kernel == "lineartruncated")
    model = SingleTaskMultiFidelityGP(
        train_x, train_obj,
        outcome_transform=Standardize(m=1),
        data_fidelities=fidelity_dims,
        linear_truncated=linear_truncated,
    )
    return model


def build_single_fidelity_gp(train_x: torch.Tensor, train_obj: torch.Tensor):
    model = SingleTaskGP(train_x, train_obj, outcome_transform=Standardize(m=1))
    return model


def robust_fit(model, max_retries: int = 4) -> bool:
    """Fit a GP's hyperparameters via marginal-likelihood maximization,
    retrying with increasing Cholesky jitter on numerical failure. Returns
    True on success, False if all retries were exhausted (caller should
    treat the model as usable-but-unrefined rather than crash the run).
    """
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    jitter_schedule = [1e-6, 1e-4, 1e-2, 1e-1][:max_retries]
    last_err = None
    for jitter in jitter_schedule:
        try:
            with gpytorch.settings.cholesky_jitter(jitter), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit_gpytorch_mll(mll)
            return True
        except Exception as e:  # noqa: BLE001 - deliberately broad: numerical fit failures vary
            last_err = e
            continue
    warnings.warn(f"robust_fit: all {max_retries} attempts failed, using unfit model. "
                   f"Last error: {last_err}")
    return False


def update_model(train_x: torch.Tensor, train_obj: torch.Tensor, ndim: int,
                  kernel: str = "lineartruncated"):
    model = build_mf_gp(train_x, train_obj, ndim, kernel)
    robust_fit(model)
    return model
