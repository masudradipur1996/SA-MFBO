"""Benchmark tests: every fidelity level reproduces its source.

  1. Published optima (Forrester, Branin, Hartmann, Borehole; the Wang and
     AVT-331 constructions have zero error at the target level).
  2. Fixed probe values for every lower level, so that any change to a
     formula, constant, cost table, or rotation matrix fails a test.

Run: python -m pytest tests/test_benchmarks.py -q
"""
import math
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import torch

from benchmark.registry import build_benchmark

T = lambda *rows: torch.tensor(rows, dtype=torch.double)


def val(bench, x, tag):
    return float(bench._level_value(x, tag))


# ---------------------------------------------------------------- Forrester
def test_forrester_published_optimum():
    f = build_benchmark("Forrester1", regime="3level")
    assert val(f, T([0.757249]), 1.0) == pytest.approx(6.020740, abs=1e-5)


def test_forrester_levels_are_exact_avt331_functions():
    f = build_benchmark("Forrester1", regime="3level")
    x = T([0.5])
    z = 0.5
    f1 = (6 * z - 2) ** 2 * math.sin(12 * z - 4)
    assert val(f, x, 0.2) == pytest.approx(-(0.5 * f1 + 10 * (z - 0.5) - 5), abs=1e-12)  # f4
    assert val(f, x, 0.6) == pytest.approx(-(0.75 * f1 + 5 * (z - 0.5) - 2), abs=1e-12)  # f3
    # fixed probe values
    assert val(f, x, 0.2) == pytest.approx(4.5453512865871595, abs=1e-9)
    assert val(f, x, 0.6) == pytest.approx(1.3180269298807388, abs=1e-9)


def test_forrester_costs():
    f2 = build_benchmark("Forrester1", regime="2level")
    f3 = build_benchmark("Forrester1", regime="3level")
    assert float(f2.cost(torch.tensor([0.2]))) == pytest.approx(0.1)  # common cost ladder
    assert f3.COSTS["3level"] == {0.2: 0.1, 0.6: 0.1 ** 0.5, 1.0: 1.0}  # common cost ladder


# ------------------------------------------------------------------- Branin
def test_branin_three_published_minima():
    b = build_benchmark("Branin2")
    for pt in [(-math.pi, 12.275), (math.pi, 2.275), (9.42478, 2.475)]:
        assert val(b, T(pt), 1.0) == pytest.approx(-0.397887, abs=1e-5)


def test_branin_kandasamy_perturbation():
    b = build_benchmark("Branin2", regime="3level")
    x1, x2, z = 0.0, 0.0, 0.2
    bb = 5.1 / (4 * math.pi ** 2) - (1 - z) * 0.01
    cc = 5 / math.pi - (1 - z) * 0.1
    tt = 1 / (8 * math.pi) + (1 - z) * 0.005
    expect = -((x2 - bb * x1 ** 2 + cc * x1 - 6) ** 2 + 10 * (1 - tt) * math.cos(x1) + 10)
    assert val(b, T([x1, x2]), 0.2) == pytest.approx(expect, abs=1e-12)
    assert val(b, T([x1, x2]), 0.2) == pytest.approx(-55.562112642270264, abs=1e-9)


# ----------------------------------------------------------------- Hartmann
def test_hartmann_published_optimum_and_lf():
    h = build_benchmark("Hartmann6", regime="3level")
    xs = T([0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573])
    assert val(h, xs, 1.0) == pytest.approx(3.32237, abs=1e-4)
    assert val(h, xs, 0.2) == pytest.approx(3.2115513871409207, abs=1e-9)  # alpha - 0.08


# ----------------------------------------------------------------- Borehole
def test_borehole_levels_and_2level_only():
    bo = build_benchmark("Borehole8")
    xm = bo.bounds.mean(0, keepdim=True)
    assert val(bo, xm, 1.0) == pytest.approx(-70.87291263681897, abs=1e-6)
    assert val(bo, xm, 0.2) == pytest.approx(-56.398719259575394, abs=1e-6)
    with pytest.raises(ValueError):
        build_benchmark("Borehole8", regime="3level")


# ----------------------------------------------------------- Rosenbrock-100
def test_rosenbrock100_target_exact_and_error_frozen():
    r = build_benchmark("Rosenbrock100", regime="3level")
    ones = torch.ones(1, 100, dtype=torch.double)
    assert val(r, ones, 1.0) == 0.0                       # Theta(10000) = 0
    assert val(r, ones, 0.2) == pytest.approx(69.2909649383464, abs=1e-9)
    assert val(r, ones, 0.6) == pytest.approx(-35.35533905932737, abs=1e-9)
    assert r.COSTS["3level"][0.2] == pytest.approx(0.1)  # common cost ladder
    assert r.COSTS["3level"][0.6] == pytest.approx(0.1 ** 0.5)


# -------------------------------------------------------- Rastrigin-SR-100
def test_rastrigin_sr_target_and_rotation():
    ra = build_benchmark("RastriginSR100", regime="3level")
    xstar = 0.1 * torch.ones(1, 100, dtype=torch.double)
    assert val(ra, xstar, 1.0) == 0.0                     # optimum invariant under R
    I = torch.eye(100, dtype=torch.double)
    assert float((ra._R @ ra._R.T - I).abs().max()) < 1e-12
    assert val(ra, xstar, 0.2) == pytest.approx(-10.983495705504499, abs=1e-9)
    probe = T([0.05] * 100)
    assert val(ra, probe, 1.0) == pytest.approx(-100.171489, abs=1e-5)
    assert val(ra, probe, 0.6) == pytest.approx(-150.141101, abs=1e-5)
    assert val(ra, probe, 0.2) == pytest.approx(-175.070187, abs=1e-5)
    assert ra.COSTS["3level"] == {0.2: 0.1, 0.6: 0.1 ** 0.5, 1.0: 1.0}


# ------------------------------------------------------------- Screen bench
def test_screen_irrelevant_source_stays_in_hartmann_range():
    s = build_benchmark("Hartmann6Screen", regime="3level")
    grid = torch.rand(256, 6, dtype=torch.double)
    v = s._level_value(grid, 0.2)
    assert float(v.min()) > -0.5 and float(v.max()) < 3.4
    xs = T([0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573])
    assert val(s, xs, 0.6) == pytest.approx(3.2115513871409207, abs=1e-9)
    assert s.COSTS["3level"] == {0.2: 0.1, 0.6: 0.1, 1.0: 1.0}  # equal costs for both lower sources


# ---------------------------------------------------------------- Structure
def test_no_blending_between_levels():
    """Querying near a tag returns that tag's function exactly; values are
    never interpolated between levels.
    """
    f = build_benchmark("Forrester1", regime="3level")
    x = T([0.3])
    assert val(f, x, 0.2) == float(f._true_value(x, torch.tensor([0.21], dtype=torch.double)))
    assert val(f, x, 1.0) == float(f._true_value(x, torch.tensor([0.95], dtype=torch.double)))


def test_regime_fidelity_sets():
    assert build_benchmark("Hartmann6").fidelities() == (0.2, 1.0)
    assert build_benchmark("Hartmann6", regime="3level").fidelities() == (0.2, 0.6, 1.0)


def test_lasso_wrapper_import_guard():
    """The wrapper can be constructed without LassoBench installed (lazy
    import).
    """
    b = build_benchmark("LassoDNA180", regime="3level")
    assert b.ndim == 180 and b.fidelities() == (0.2, 0.6, 1.0)


# --------------------------------------------------------- MFB7 (region-biased)
def test_mfb7_region_biased_error_frozen():
    m = build_benchmark("MFB7Region50", regime="3level")
    x0 = torch.zeros(1, 50, dtype=torch.double)
    assert val(m, x0, 1.0) == 0.0                      # optimum; Theta(10000) = 0
    assert val(m, x0, 0.2) == pytest.approx(14.3506, abs=1e-3)  # lower fidelity is inaccurate at the optimum
    xb = torch.ones(1, 50, dtype=torch.double)
    assert val(m, xb, 0.2) == val(m, xb, 1.0) == -50.0  # lower fidelity is exact on the boundary
    assert m.COSTS["3level"] == {0.2: 0.1, 0.6: 0.1 ** 0.5, 1.0: 1.0}  # common cost ladder


def test_dimension_parameterized_families():
    for name, d in (("Rosenbrock20", 20), ("Rosenbrock50", 50),
                    ("RastriginSR20", 20), ("RastriginSR50", 50)):
        b = build_benchmark(name, regime="3level")
        assert b.ndim == d and b.name.endswith(str(d))
        xstar = (torch.ones(1, d, dtype=torch.double) if "Rosen" in name
                 else 0.1 * torch.ones(1, d, dtype=torch.double))
        assert val(b, xstar, 1.0) == 0.0               # target level always exact


def test_panels_and_groups():
    from benchmark.registry import (PANEL_A, PANEL_B, EXP_SUITE, DIRECTION_ACTIVE,
                                    SWEEP_SUITE, SUPP_SUITE)
    assert len(EXP_SUITE) == 13 and EXP_SUITE == PANEL_A + PANEL_B
    assert all(not DIRECTION_ACTIVE[b] for b in PANEL_A)
    assert all(DIRECTION_ACTIVE[b] for b in PANEL_B)
    assert "Branin2" in SUPP_SUITE and "Branin2" not in EXP_SUITE
    assert len(SWEEP_SUITE) == 9


def test_xgboost20_cost_equals_compute_fraction():
    """Charged cost must equal (data fraction) x (rounds fraction) = f^2."""
    from benchmark.xgboost20 import XGBoost20, FRACTIONS
    b = XGBoost20(regime="3level")
    for tag, f in FRACTIONS.items():
        assert b.COSTS["3level"][tag] == pytest.approx(f ** 2)
    assert b.COSTS["3level"][0.2] == pytest.approx(0.1)  # common cost ladder
    assert b.COSTS["3level"][0.6] == pytest.approx(0.1 ** 0.5)
    assert b.ndim == 20 and b.fmax == 1.0 and b.noise_sd == 0.0
