"""Borehole (d = 8), negated for maximisation.

Two-level only: Xiong, Qian and Wu (2013) define one lower-fidelity model.

    HF: 2*pi*Tu*(Hu-Hl) / (ln(r/rw) * (1 + 2*L*Tu/(ln(r/rw)*rw^2*Kw) + Tu/Tl))
    LF: 5*Tu*(Hu-Hl)    / (ln(r/rw) * (1.5 + 2*L*Tu/(ln(r/rw)*rw^2*Kw) + Tu/Tl))

fmax = -7.819688, from 200 random L-BFGS-B starts over the domain.
"""
from __future__ import annotations
import torch
from .base import Benchmark, TAG_TARGET


class Borehole(Benchmark):
    name = "Borehole"
    ndim = 8
    fmax = -7.819688

    def __init__(self, seed: int = 0, regime: str = "2level"):
        if regime != "2level":
            raise ValueError("Borehole's literature construction (Xiong et al. 2013) "
                             "defines a single low fidelity; no 3-level form exists.")
        super().__init__(seed=seed, regime=regime)

    @property
    def bounds(self):
        lo = [0.05, 100.0, 63070.0, 990.0, 63.1, 700.0, 1120.0, 9855.0]
        hi = [0.15, 50000.0, 115600.0, 1110.0, 116.0, 820.0, 1680.0, 12045.0]
        return torch.tensor([lo, hi], dtype=torch.double)

    def _level_value(self, x, tag):
        rw, r, Tu, Hu, Tl, Hl, L, Kw = (x[..., i] for i in range(8))
        lnr = torch.log(r / rw)
        common = 2 * L * Tu / (lnr * rw ** 2 * Kw) + Tu / Tl
        if abs(tag - TAG_TARGET) < 1e-9:
            return -(2 * torch.pi * Tu * (Hu - Hl) / (lnr * (1.0 + common)))
        return -(5 * Tu * (Hu - Hl) / (lnr * (1.5 + common)))
