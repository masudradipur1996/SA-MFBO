"""Benchmark base class.

Every benchmark exposes discrete fidelity levels, and each level evaluates
a function taken from the literature (see the module docstrings for the
sources). There is no blending between levels.

Conventions:
  * the last column of a design tensor is the fidelity tag;
  * tags are 0.2, 0.6, and 1.0 (low, intermediate, target);
  * costs are in target-fidelity equivalents. The common cost ladder is
    {0.1, sqrt(0.1), 1.0}.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
import torch

TAG_LOW, TAG_MID, TAG_TARGET = 0.2, 0.6, 1.0
GEOM_COSTS = {TAG_LOW: 0.1, TAG_MID: 0.1 ** 0.5, TAG_TARGET: 1.0}

REGIMES = ("2level", "3level")


class Benchmark(ABC):
    name: str = "base"
    ndim: int = 0
    fmax: float | None = 0.0  # known optimum of the target level (maximisation)
    noise_sd: float = 0.01  # standard deviation of the observation noise

    # Fidelity tag to cost, per regime.
    COSTS = {
        "2level": {TAG_LOW: 0.1, TAG_TARGET: 1.0},
        "3level": dict(GEOM_COSTS),
    }

    def __init__(self, seed: int = 0, regime: str = "2level"):
        if regime not in REGIMES:
            raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")
        self.seed = seed
        self.regime = regime

    # ---- fidelity structure -------------------------------------------------
    def fidelities(self) -> tuple[float, ...]:
        return (TAG_LOW, TAG_TARGET) if self.regime == "2level" \
            else (TAG_LOW, TAG_MID, TAG_TARGET)

    def _nearest_tag(self, s: torch.Tensor) -> torch.Tensor:
        tags = torch.tensor(self.fidelities(), dtype=s.dtype, device=s.device)
        idx = (s.unsqueeze(-1) - tags).abs().argmin(-1)
        return tags[idx]

    def cost(self, s: torch.Tensor, cheap_cost: float | None = None) -> torch.Tensor:
        """Cost per row. `cheap_cost` overrides the lower-fidelity cost in the
        two-level regime only.
        """
        table = dict(self.COSTS[self.regime])
        if cheap_cost is not None and self.regime == "2level":
            table[TAG_LOW] = float(cheap_cost)
        tags = self._nearest_tag(torch.as_tensor(s, dtype=torch.double))
        out = torch.empty_like(tags)
        for tag, c in table.items():
            out[(tags - tag).abs() < 1e-9] = float(c)
        return out

    # ---- evaluation ---------------------------------------------------------
    @property
    @abstractmethod
    def bounds(self) -> torch.Tensor:
        """(2, ndim): [lower; upper], fidelity column excluded."""
        ...

    @abstractmethod
    def _level_value(self, x: torch.Tensor, tag: float) -> torch.Tensor:
        """Noiseless value of the published function at fidelity `tag`."""
        ...

    def _true_value(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        tags = self._nearest_tag(s)
        out = torch.empty(x.shape[:-1], dtype=x.dtype, device=x.device)
        for tag in self.fidelities():
            m = (tags - tag).abs() < 1e-9
            if m.any():
                out[m] = self._level_value(x[m], tag)
        return out

    def noise_std(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return self.noise_sd * torch.ones_like(s)

    def evaluate(self, X: torch.Tensor) -> torch.Tensor:
        """X: (n, ndim+1), last column = fidelity tag. Returns (n, 1)."""
        x, s = X[..., : self.ndim], X[..., self.ndim]
        val = self._true_value(x, s)
        if self.noise_sd > 0:
            val = val + torch.randn_like(val) * self.noise_std(x, s)
        return val.unsqueeze(-1)

    def design_bounds_with_fidelity(self) -> torch.Tensor:
        b = self.bounds
        fid_col = torch.tensor([[0.0], [1.0]], dtype=b.dtype)
        return torch.cat([b, fid_col], dim=1)

    # Kept for backward compatibility.
    @property
    def default_fidelities(self):
        return self.fidelities()
