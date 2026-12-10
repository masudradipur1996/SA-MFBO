"""Rosenbrock, negated for maximisation. The dimension is configurable
(default 100).

Fidelity levels use the resolution-error construction of the MFB suite
(Wang, Jin and Doherty, IEEE TEVC 22(6):836-850, 2018, Eq. 6; code at
github.com/HandingWang/MFB):
    f_l(x) = f(x) + e_r(x, phi_l),
    e_r(x, phi) = sum_i a(phi) * cos(w(phi) x_i + b(phi) + pi),
    a = Theta, w = 10 pi Theta, b = 0.5 pi Theta, Theta(phi) = 1 - 1e-4 phi.
The base function is the D-dimensional Rosenbrock on [-2, 2]^D.

Levels: phi = 10000 (target, e_r = 0), 5000 (intermediate), 2500 (low).
The two-level regime uses {low, target}.

The AVT-331 Rosenbrock variant is not used because its rational term
(10 + sum 0.25 x_i)^-1 has a singularity inside [-2, 2]^D for D > 19.
"""
from __future__ import annotations
import math
import torch
from .base import Benchmark, TAG_LOW, TAG_MID, TAG_TARGET

PHI = {TAG_LOW: 2500.0, TAG_MID: 5000.0, TAG_TARGET: 10000.0}


def resolution_error(x: torch.Tensor, phi: float) -> torch.Tensor:
    theta = 1.0 - 1e-4 * phi
    if theta <= 0:
        return torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
    a, w, b = theta, 10.0 * math.pi * theta, 0.5 * math.pi * theta
    return (a * torch.cos(w * x + b + math.pi)).sum(-1)


# Charged under the common cost ladder (0.1, sqrt(0.1), 1.0). The cost
# suggested by the source is (phi/10000)^4 = {1, 0.0625, 0.0039}.
class Rosenbrock100(Benchmark):
    fmax = 0.0  # negated Rosenbrock max at (1, ..., 1); e_r = 0 at the target level


    def __init__(self, ndim: int = 100, seed: int = 0, regime: str = "2level"):
        super().__init__(seed=seed, regime=regime)
        self.ndim = ndim
        self.name = f"Rosenbrock{ndim}"

    @property
    def bounds(self):
        return torch.tensor([[-2.0] * self.ndim, [2.0] * self.ndim], dtype=torch.double)

    def _level_value(self, x, tag):
        f = (100.0 * (x[..., 1:] - x[..., :-1] ** 2) ** 2
             + (1.0 - x[..., :-1]) ** 2).sum(-1)
        return -(f + resolution_error(x, PHI[min(PHI, key=lambda t: abs(t - float(tag)))]))
