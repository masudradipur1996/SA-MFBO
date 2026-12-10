"""Shared acquisition constructors. The three entropy-search baselines
(SF-MES, MF-MES, rMFBO) use one common max-value entropy construction,
defined here once and reused."""
from __future__ import annotations
import torch
from botorch.acquisition.max_value_entropy_search import (
    qMaxValueEntropy, qMultiFidelityMaxValueEntropy,
)


def mes_candidate_set(bounds, n: int, fidelity: float | None = None):
    """Uniform candidate set for max-value sampling; optionally append a
    fixed fidelity column for the multi-fidelity variant."""
    ndim = bounds.shape[1]
    cs = bounds[0] + (bounds[1] - bounds[0]) * torch.rand(n, ndim, dtype=torch.double)
    if fidelity is not None:
        cs = torch.cat([cs, torch.full((n, 1), fidelity, dtype=torch.double)], dim=1)
    return cs


def make_mes(model, candidate_set, num_fantasies: int = 16):
    return qMaxValueEntropy(model, candidate_set=candidate_set,
                            num_fantasies=num_fantasies)


def make_mf_mes(model, candidate_set, cost_aware_utility, project):
    return qMultiFidelityMaxValueEntropy(
        model, candidate_set=candidate_set,
        cost_aware_utility=cost_aware_utility, project=project)
