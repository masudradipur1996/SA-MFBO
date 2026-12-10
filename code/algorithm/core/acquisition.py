"""Multi-fidelity max-value entropy acquisition (Takeno et al., 2020) and
cost models, built on BoTorch.
"""
from __future__ import annotations
import torch
from botorch.acquisition.cost_aware import InverseCostWeightedUtility
from botorch.models.cost import AffineFidelityCostModel
from botorch.models.deterministic import DeterministicModel
from botorch.acquisition.max_value_entropy_search import (
    qMultiFidelityMaxValueEntropy as _MFAcqf,
)
ACQF_NAME = "qMultiFidelityMaxValueEntropy (Takeno et al. 2020, matching rMFBO paper's own baseline)"


def build_cost_model(fidelity_dim: int, fixed_cost: float = 0.0, target_fidelity: float = 1.0):
    """Affine cost model: cost(s) = fixed_cost + s * weight, calibrated so
    that cost(target_fidelity) == 1.0 (costs are expressed relative to one
    target-fidelity evaluation)."""
    weight = (1.0 - fixed_cost) / max(target_fidelity, 1e-8)
    return AffineFidelityCostModel(
        fidelity_weights={fidelity_dim: weight}, fixed_cost=fixed_cost
    )


class TagCostModel(DeterministicModel):
    """Step cost model over a benchmark's discrete fidelity levels:
    cost(X) is the table cost of the nearest fidelity tag.
    """

    def __init__(self, fidelity_dim: int, cost_table: dict):
        super().__init__()
        self._fid = fidelity_dim
        tags = sorted(cost_table)
        self.register_buffer("_tags", torch.tensor(tags, dtype=torch.double))
        self.register_buffer("_costs", torch.tensor([cost_table[t] for t in tags],
                                                    dtype=torch.double))
        self._num_outputs = 1

    def forward(self, X):
        s = X[..., self._fid]
        idx = (s.unsqueeze(-1) - self._tags).abs().argmin(-1)
        return self._costs[idx].unsqueeze(-1)


def build_tag_cost_model(problem, cheap_cost=None):
    """Cost model that reproduces the benchmark's cost ladder. `cheap_cost`
    overrides the lower-fidelity cost in the two-level regime.
    """
    table = {float(f): float(problem.cost(torch.tensor([f], dtype=torch.double), cheap_cost))
             for f in problem.fidelities()}
    return TagCostModel(fidelity_dim=problem.ndim, cost_table=table)


def build_mf_acquisition(model, fidelity_dim: int, num_fantasies: int,
                          candidate_set: torch.Tensor, target_fidelity: float,
                          cost_model=None):
    """Multi-fidelity acquisition without a cost-aware utility, for location
    selection only.
    """
    def project(X):
        Xp = X.clone()
        Xp[..., fidelity_dim] = target_fidelity
        return Xp

    return _MFAcqf(
        model=model,
        num_fantasies=num_fantasies,
        project=project,
        candidate_set=candidate_set,
        cost_aware_utility=None,  # no cost weighting (see docstring)
    )
