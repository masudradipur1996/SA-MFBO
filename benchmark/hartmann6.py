"""Hartmann-6 (d = 6), maximisation.

Fidelity construction of Kandasamy et al. (2016), as implemented in
Dragonfly: alpha_z = alpha - 0.1 * (1 - z) for a fidelity fraction z in
[0, 1]; z = 1 gives the exact Hartmann-6. Levels are z in {0.2, 1.0}
(two-level) and {0.2, 0.6, 1.0} (three-level), and the fidelity tag is z.
Costs follow the common ladder {0.1, sqrt(0.1), 1.0}.
"""
from __future__ import annotations
import torch
from .base import Benchmark

_ALPHA = torch.tensor([1.0, 1.2, 3.0, 3.2], dtype=torch.double)
_A = torch.tensor([
    [10, 3, 17, 3.5, 1.7, 8],
    [0.05, 10, 17, 0.1, 8, 14],
    [3, 3.5, 1.7, 10, 17, 8],
    [17, 8, 0.05, 10, 0.1, 14],
], dtype=torch.double)
_P = 1e-4 * torch.tensor([
    [1312, 1696, 5569, 124, 8283, 5886],
    [2329, 4135, 8307, 3736, 1004, 9991],
    [2348, 1451, 3522, 2883, 3047, 6650],
    [4047, 8828, 8732, 5743, 1091, 381],
], dtype=torch.double)


class Hartmann6(Benchmark):
    name = "Hartmann6"
    ndim = 6
    fmax = 3.32237

    @property
    def bounds(self):
        return torch.tensor([[0.0] * 6, [1.0] * 6], dtype=torch.double)

    def _level_value(self, x, tag):
        alpha = _ALPHA - 0.1 * (1.0 - float(tag))
        inner = (_A * (x.unsqueeze(-2) - _P) ** 2).sum(-1)
        return (alpha * torch.exp(-inner)).sum(-1)
