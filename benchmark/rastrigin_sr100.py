"""Shifted-rotated Rastrigin, negated for maximisation. The dimension is
configurable (default 100).

AVT-331 benchmark MF3 (Mainini et al., arXiv:2204.07867, Sec. 2.3), in its
dimension-generic form:
    f1(z) = sum_i [z_i^2 + 1 - cos(10 pi z_i)],  z = R(theta) (x - x*),
    x* = 0.1 * 1,  theta = 0.2,  domain -0.1 <= x_i <= 0.2,
    f_l(z) = f1(z) + e_r(z, phi_l),
    e_r(z, phi) = sum_i a(phi) cos^2(w(phi) z_i + b(phi) + pi),
    a = Theta, w = 10 pi Theta, b = 0.5 pi Theta, Theta(phi) = 1 - 1e-4 phi,
    phi = {10000 (target), 5000 (intermediate), 2500 (low)}.

Notes:
  * The AVT-331 text prints cos^2 in e_r, whereas the original code of Wang
    et al. (github.com/HandingWang/MFB) uses cos. The AVT-331 form is used
    here.
  * R(theta) is a chain of Givens rotations by theta in consecutive
    coordinate planes (Aguilera and Perez-Aguila, 2004). Any orthogonal R
    leaves the optimum unchanged.
"""
from __future__ import annotations
import math
import torch
from .base import Benchmark, TAG_LOW, TAG_MID, TAG_TARGET

PHI = {TAG_LOW: 2500.0, TAG_MID: 5000.0, TAG_TARGET: 10000.0}


def givens_chain(ndim: int, theta: float) -> torch.Tensor:
    """n-dimensional rotation as a product of Givens rotations in the
    (i, i+1) planes, i = 0..D-2.
    """
    R = torch.eye(ndim, dtype=torch.double)
    c, s = math.cos(theta), math.sin(theta)
    for i in range(ndim - 1):
        G = torch.eye(ndim, dtype=torch.double)
        G[i, i], G[i, i + 1], G[i + 1, i], G[i + 1, i + 1] = c, -s, s, c
        R = G @ R
    return R


# Charged under the common cost ladder (0.1, sqrt(0.1), 1.0). The cost
# suggested by the source is (1/2^(l-1))^4 = {1, 0.0625, 0.0039}.
class RastriginSR100(Benchmark):
    fmax = 0.0  # f1(x*) = 0; e_r = 0 at phi = 10000 (Theta = 0)


    def __init__(self, ndim: int = 100, seed: int = 0, regime: str = "2level"):
        super().__init__(seed=seed, regime=regime)
        self.ndim = ndim
        self.name = f"RastriginSR{ndim}"
        self._R = givens_chain(ndim, 0.2)
        self._xstar = 0.1 * torch.ones(ndim, dtype=torch.double)

    @property
    def bounds(self):
        return torch.tensor([[-0.1] * self.ndim, [0.2] * self.ndim], dtype=torch.double)

    def _level_value(self, x, tag):
        z = (x - self._xstar) @ self._R.T
        f1 = (z ** 2 + 1.0 - torch.cos(10.0 * math.pi * z)).sum(-1)
        phi = PHI[min(PHI, key=lambda t: abs(t - float(tag)))]
        theta = 1.0 - 1e-4 * phi
        if theta <= 0:
            return -f1
        a, w, b = theta, 10.0 * math.pi * theta, 0.5 * math.pi * theta
        er = (a * torch.cos(w * z + b + math.pi) ** 2).sum(-1)
        return -(f1 + er)
