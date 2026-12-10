"""Forrester (d = 1), negated for maximisation.

Fidelity levels from the AVT-331 L1 benchmark suite (Mainini et al.,
arXiv:2204.07867, Sec. 2.1), which extends Forrester et al. (2008):
    f1(x) = (6x-2)^2 sin(12x-4)            target
    f3(x) = 0.75 f1 + 5(x-0.5) - 2         intermediate
    f4(x) = 0.5  f1 + 10(x-0.5) - 5        low (the 2008 low-fidelity function)

Two-level regime: {f1, f4}. Three-level regime: {f1, f3, f4}. Costs follow
the common ladder {0.1, sqrt(0.1), 1.0}.
"""
from __future__ import annotations
import torch
from .base import Benchmark, TAG_LOW, TAG_MID, TAG_TARGET


class Forrester(Benchmark):
    name = "Forrester"
    ndim = 1
    fmax = 6.020740  # negated minimum of f1, at x* = 0.757249 (AVT-331 Table 3)

    # Common cost ladder (base class defaults).

    @property
    def bounds(self):
        return torch.tensor([[0.0], [1.0]], dtype=torch.double)

    def _level_value(self, x, tag):
        z = x[..., 0]
        f1 = (6.0 * z - 2.0) ** 2 * torch.sin(12.0 * z - 4.0)
        if abs(tag - TAG_TARGET) < 1e-9:
            return -f1
        if abs(tag - TAG_MID) < 1e-9:            # AVT-331 f3
            return -(0.75 * f1 + 5.0 * (z - 0.5) - 2.0)
        return -(0.5 * f1 + 10.0 * (z - 0.5) - 5.0)  # AVT-331 f4
