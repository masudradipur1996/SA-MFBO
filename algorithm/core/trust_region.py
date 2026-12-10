"""TuRBO-style trust region (Eriksson et al., 2019)."""
from __future__ import annotations
from typing import Optional
import torch


class TrustRegion:
    def __init__(self, ndim: int, length_init: float = 0.4, length_min: float = 0.05,
                 length_max: float = 1.0, success_tol: int = 3, fail_tol: Optional[int] = None):
        self.ndim = ndim
        self.length = length_init
        self.length_min = length_min
        self.length_max = length_max
        self.success_tol = success_tol
        self.fail_tol = fail_tol or max(4, ndim // 2)
        self.n_success = 0
        self.n_fail = 0

    def update(self, improved: bool):
        if improved:
            self.n_success += 1
            self.n_fail = 0
        else:
            self.n_fail += 1
            self.n_success = 0
        if self.n_success >= self.success_tol:
            self.length = min(self.length_max, 2.0 * self.length)
            self.n_success = 0
        elif self.n_fail >= self.fail_tol:
            self.length = max(self.length_min, self.length / 2.0)
            self.n_fail = 0

    def should_restart(self) -> bool:
        """True once the region has collapsed to its minimum length."""
        return self.is_collapsed()

    def restart(self):
        """Reset the region. The caller draws the new centre."""
        self.length = 0.4
        self.n_success = 0
        self.n_fail = 0

    def box(self, center: torch.Tensor, design_bounds: torch.Tensor):
        """Return (lo, hi) bounds of the trust region box around `center`,
        clipped to the global design bounds. `design_bounds` is a (2, ndim)
        tensor [lower; upper]."""
        half = self.length / 2.0
        lo = torch.clamp(center - half, min=design_bounds[0])
        hi = torch.clamp(center + half, max=design_bounds[1])
        return lo, hi

    def anisotropic_box(self, center: torch.Tensor, design_bounds: torch.Tensor, lengthscales: torch.Tensor,
                         weight_clip: tuple = (0.3, 3.0)):
        """Axis-aligned box with per-dimension side length
        length * lengthscale_i / geometric_mean(lengthscales), as in TuRBO
        (Eriksson et al., 2019). `lengthscales` is a (ndim,) tensor.

        The weight ratio is clipped to `weight_clip` so that noisy early
        lengthscale estimates cannot collapse a dimension of the box.
        """
        ls = lengthscales.clamp_min(1e-6)
        weights = (ls / ls.log().mean().exp()).clamp(weight_clip[0], weight_clip[1])
        half = (self.length / 2.0) * weights
        lo = torch.clamp(center - half, min=design_bounds[0])
        hi = torch.clamp(center + half, max=design_bounds[1])
        return lo, hi

    def is_collapsed(self) -> bool:
        return self.length <= self.length_min * 1.0001

    def state_dict(self):
        return {"length": self.length, "n_success": self.n_success, "n_fail": self.n_fail}
