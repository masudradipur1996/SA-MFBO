"""Branin (d = 2), negated for maximisation. Not part of the comparison
reported in the paper.

Fidelity construction from Dragonfly (Kandasamy et al., JMLR 2020;
github.com/dragonfly/dragonfly): the Branin parameters are perturbed
linearly in the fidelity fraction z,
    b = b0 - (1-z) * 0.01,  c = c0 - (1-z) * 0.1,  t = t0 + (1-z) * 0.005,
with b0 = 5.1/(4 pi^2), c0 = 5/pi, t0 = 1/(8 pi); z = 1 gives the exact
Branin function. Levels are z in {0.2, 1.0} (two-level) and
{0.2, 0.6, 1.0} (three-level), and the fidelity tag is z. Costs follow the
common ladder {0.1, sqrt(0.1), 1.0}.
"""
from __future__ import annotations
import math
import torch
from .base import Benchmark, TAG_TARGET


class Branin(Benchmark):
    name = "Branin"
    ndim = 2
    fmax = -0.397887  # negated Branin minimum

    @property
    def bounds(self):
        return torch.tensor([[-5.0, 0.0], [10.0, 15.0]], dtype=torch.double)

    def _level_value(self, x, tag):
        x1, x2 = x[..., 0], x[..., 1]
        z = float(tag)
        a, r, sc = 1.0, 6.0, 10.0
        b = 5.1 / (4 * math.pi ** 2) - (1.0 - z) * 0.01
        c = 5.0 / math.pi - (1.0 - z) * 0.1
        t = 1.0 / (8 * math.pi) + (1.0 - z) * 0.005
        val = a * (x2 - b * x1 ** 2 + c * x1 - r) ** 2 + sc * (1 - t) * torch.cos(x1) + sc
        return -val
