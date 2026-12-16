from __future__ import annotations

import numpy as np
import pytest

from resonant.geometry.flat import to_params
from resonant.optimize import OptimizerSettings, Parameterization, name_matches
from resonant.presets import whistle, whistle_targets


def _par(**kw):
    return Parameterization(whistle("D"), whistle_targets("D"), OptimizerSettings(**kw))


def test_theta0_reproduces_initial_design():
    inst = whistle("D")
    par = _par()
    p = par.from_theta(par.theta0)
    p0, _ = to_params(inst)
    for a, b in ((p.hole_x, p0.hole_x), (p.hole_radius, p0.hole_radius)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-12)
    np.testing.assert_allclose(np.asarray(p.hole_chimney), np.asarray(p0.hole_chimney), atol=1e-9)
    np.testing.assert_allclose(float(p.outer_radius), float(p0.outer_radius), atol=1e-9)
    back = par.instrument(par.theta0)
    assert back.bore.length == pytest.approx(inst.bore.length)
    assert len(back.bore.segments) == 1  # collinear frusta merged back into one cylinder
    np.testing.assert_allclose(par.to_theta(back), par.theta0, atol=1e-8)


def test_names():
    par = _par()
    assert par.names[0] == "hole:L1.position"
    assert "bore.length" in par.names
    assert "bore.radius[4]" in par.names
    assert not any(n.endswith(".chimney") or n.startswith("excitation.") for n in par.names)
    par2 = _par(optimize_chimneys=True, optimize_excitation=True)
    assert "hole:R3.chimney" in par2.names
    assert "excitation.window_length" in par2.names


@pytest.mark.parametrize(
    ("name", "pattern", "expected"),
    [
        ("hole:L1.position", "hole:L1.position", True),
        ("hole:L1.position", "hole:L1", True),
        ("hole:L1.diameter", "hole:*.diameter", True),
        ("hole:L1.position", "hole:*.diameter", False),
        ("bore.radius[2]", "bore.radius", True),
        ("bore.length", "bore.radius", False),
        ("bore.length", "bore", True),
        ("hole:L10.position", "hole:L1", False),
    ],
)
def test_name_matches(name, pattern, expected):
    assert name_matches(name, pattern) is expected


def test_random_theta_respects_order_and_bounds():
    par = _par()
    rng = np.random.default_rng(1)
    ergo_max = whistle_targets("D").ergonomics.resolved().max_hole_diameter
    d = par._np
    for _ in range(200):
        th = rng.normal(scale=3.0, size=par.size)
        p = par.from_theta(th)
        x = np.asarray(p.hole_x)
        length = float(p.bore_x[-1])
        assert np.all(np.diff(x) > 0)
        assert x[0] > d["x_lo"] - 1e-12
        assert x[-1] < length - d["m_end"] + 1e-12
        assert d["len_lo"] - 1e-12 <= length <= d["len_hi"] + 1e-12
        assert np.all(np.diff(np.asarray(p.bore_x)) > 0)
        r = np.concatenate([np.asarray(p.bore_r0), np.asarray(p.bore_r1)])
        assert np.all(r > 0)
        assert np.all(np.abs(r - 0.00625) <= d["off_max"] + 1e-12)
        dia = 2 * np.asarray(p.hole_radius)
        assert np.all(dia >= d["d_lo"] - 1e-12)
        assert np.all(dia <= ergo_max + 1e-12)
        assert np.all(np.asarray(p.hole_chimney) > 0)
        assert float(p.outer_radius) >= r.max()
        # inverse map (away from saturated sigmoids)
        th1 = th / 3.0
        np.testing.assert_allclose(par.to_theta(par.instrument(th1)), th1, atol=1e-6)


def test_frozen_values_unchanged():
    frozen = ["hole:L3.position", "hole:*.diameter", "hole:R1"]
    par = _par(frozen=frozen)
    inst = whistle("D")
    assert "hole:L3.position" not in par.names
    assert not any(n.endswith(".diameter") for n in par.names)
    assert "hole:R1.position" not in par.names
    rng = np.random.default_rng(2)
    for _ in range(50):
        th = rng.normal(scale=2.0, size=par.size)
        p = par.from_theta(th)
        x = np.asarray(p.hole_x)
        assert x[2] == pytest.approx(inst.holes[2].position, abs=1e-15)
        assert x[3] == pytest.approx(inst.holes[3].position, abs=1e-15)
        assert np.all(np.diff(x) > 0)
        np.testing.assert_allclose(
            2 * np.asarray(p.hole_radius), [h.diameter for h in inst.holes], atol=1e-15
        )


def test_frozen_bore():
    par = _par(frozen=["bore.length", "bore.radius"])
    assert not any(n.startswith("bore") for n in par.names)
    th = np.random.default_rng(3).normal(size=par.size)
    p = par.from_theta(th)
    assert float(p.bore_x[-1]) == pytest.approx(0.262)
    np.testing.assert_allclose(np.asarray(p.bore_r0), 0.00625, atol=1e-15)


def test_wrong_hole_count():
    par = _par()
    with pytest.raises(ValueError, match="holes"):
        par.to_theta(whistle("D").model_copy(update={"holes": whistle("D").holes[:5]}))
