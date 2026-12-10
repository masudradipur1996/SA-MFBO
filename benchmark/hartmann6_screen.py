"""Hartmann-6 with an irrelevant auxiliary source. Not part of the
comparison reported in the paper.

Follows the unreliable-source protocol of rMFBO (Mikkola et al., 2023,
Sec. 7.3): the auxiliary fidelity returns a negated Rosenbrock landscape
rescaled to the output range of Hartmann-6.

Two-level: {irrelevant source (tag 0.2), target (tag 1.0)}.
Three-level: adds an informative lower fidelity at tag 0.6 (the
coefficient perturbation of hartmann6.py at fraction 0.2). Both lower
sources are charged 0.1, so that they differ in reliability only.
"""
from __future__ import annotations
import torch
from .base import Benchmark, TAG_LOW, TAG_MID, TAG_TARGET
from .hartmann6 import _ALPHA, _A, _P


class Hartmann6Screen(Benchmark):
    name = "Hartmann6Screen"
    ndim = 6
    fmax = 3.32237

    COSTS = {
        "2level": {TAG_LOW: 0.1, TAG_TARGET: 1.0},
        "3level": {TAG_LOW: 0.1, TAG_MID: 0.1, TAG_TARGET: 1.0},
    }

    @property
    def bounds(self):
        return torch.tensor([[0.0] * 6, [1.0] * 6], dtype=torch.double)

    def _hartmann(self, x, frac):
        alpha = _ALPHA - 0.1 * (1.0 - frac)
        inner = (_A * (x.unsqueeze(-2) - _P) ** 2).sum(-1)
        return (alpha * torch.exp(-inner)).sum(-1)

    def _level_value(self, x, tag):
        if abs(tag - TAG_TARGET) < 1e-9:
            return self._hartmann(x, 1.0)
        if abs(tag - TAG_MID) < 1e-9:  # informative lower fidelity
            return self._hartmann(x, 0.2)
        # irrelevant source: negated Rosenbrock on [0, 1]^6, rescaled to the
        # output range of Hartmann-6
        z = 4.0 * x - 2.0
        ros = (100.0 * (z[..., 1:] - z[..., :-1] ** 2) ** 2
               + (1.0 - z[..., :-1]) ** 2).sum(-1)
        return 3.32237 * (1.0 - ros / (3809.4 * (self.ndim - 1)))
