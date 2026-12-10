"""MFB7 (dimension configurable, default 50): a benchmark with
region-dependent fidelity error.

Instance 7 of the MFB suite (Wang, Jin and Doherty, IEEE TEVC
22(6):836-850, 2018; code at github.com/HandingWang/MFB), on the suite's
modified Rastrigin base:

    f(x)  = d + sum_i [x_i^2 - cos(10 pi x_i)],     x in [-1, 1]^d
    e(x, phi) = sum_i a_i(x, phi) cos(w(phi) x_i + b(phi) + pi)
    a_i(x, phi) = Theta(phi) * (1 - |x_i|)
    w = 10 pi Theta,  b = 0.5 pi Theta,  Theta(phi) = 1 - 1e-4 phi

The factor 1 - |x_i| makes the lower fidelities least accurate near the
global optimum x* = 0 and exact on the domain boundary. The optimum value
is f(x*) = 0 and the error vanishes at the target level.

Levels: phi = 10000 (target), 5000 (intermediate), 2500 (low).
"""
from __future__ import annotations
import math
import torch
from .base import Benchmark, TAG_LOW, TAG_MID, TAG_TARGET

PHI = {TAG_LOW: 2500.0, TAG_MID: 5000.0, TAG_TARGET: 10000.0}


# Charged under the common cost ladder (0.1, sqrt(0.1), 1.0). The cost
# suggested by the source is linear, phi / phi_max = {1, 0.5, 0.25}.
class MFB7Region(Benchmark):
    fmax = 0.0


    def __init__(self, ndim: int = 50, seed: int = 0, regime: str = "2level"):
        super().__init__(seed=seed, regime=regime)
        self.ndim = ndim
        self.name = f"MFB7Region{ndim}"

    @property
    def bounds(self):
        return torch.tensor([[-1.0] * self.ndim, [1.0] * self.ndim], dtype=torch.double)

    def _level_value(self, x, tag):
        f = self.ndim + (x ** 2 - torch.cos(10.0 * math.pi * x)).sum(-1)
        phi = PHI[min(PHI, key=lambda t: abs(t - float(tag)))]
        theta = 1.0 - 1e-4 * phi
        if theta <= 0:
            return -f
        a = theta * (1.0 - x.abs())
        w, b = 10.0 * math.pi * theta, 0.5 * math.pi * theta
        e = (a * torch.cos(w * x + b + math.pi)).sum(-1)
        return -(f + e)
