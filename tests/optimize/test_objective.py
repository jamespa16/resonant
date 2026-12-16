from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from resonant.geometry.flat import InstrumentSpec
from resonant.optimize import (
    DEFAULT_WEIGHTS,
    Objective,
    OptimizerSettings,
    Parameterization,
    hand_groups,
    register_term,
    registered_terms,
    unregister_term,
)
from resonant.optimize.objective import MISSING_NOTE_COST, pitch_loss
from resonant.presets import whistle_project
from resonant.targets import Ergonomics, TargetSpec


def _spec(names, kinds=None):
    n = len(names)
    return InstrumentSpec(
        excitation_kind="fipple",
        sounds_at="minima",
        hole_names=tuple(names),
        hole_kinds=tuple(kinds or ["finger"] * n),
        note_names=(),
        patterns=(),
        resonances=(),
    )


def test_hand_groups():
    assert hand_groups(_spec(["L1", "L2", "L3", "R1", "R2", "R3"])) == ((0, 1, 2), (3, 4, 5))
    assert hand_groups(_spec(["T", "L1", "L2", "R1"])) == ((1, 2), (3,))
    assert hand_groups(_spec(["", "", "", "", ""])) == ((0, 1, 2), (3, 4))
    assert hand_groups(_spec(["T1", "", "", ""])) == ((1, 2), (3,))
    assert hand_groups(_spec(["L1", "K", "R1"], ["finger", "keyed", "finger"])) == ((0,), (2,))


def test_pitch_loss_nan_is_finite_with_finite_gradient():
    target = jnp.array([500.0, 600.0, 700.0])
    tol = jnp.array([5.0, 5.0, 10.0])
    mask = jnp.array([1.0, 1.0, 1.0])

    def f(scale):
        freqs = jnp.array([500.0 * scale, jnp.nan, 700.0 * scale])
        return pitch_loss(freqs, target, tol, mask)[0]

    val, grad = jax.value_and_grad(f)(1.001)
    assert np.isfinite(float(val)) and np.isfinite(float(grad))
    assert float(val) == pytest.approx(MISSING_NOTE_COST / 3, rel=1e-2)
    hinge, _ = pitch_loss(jnp.array([500.0]), jnp.array([500.0]), tol[:1], mask[:1], "hinge")
    assert float(hinge) < 0.01


@pytest.fixture(scope="module")
def d_problem():
    proj = whistle_project("D")
    st = OptimizerSettings()
    assert proj.instrument is not None
    par = Parameterization(proj.instrument, proj.targets, st)
    return proj, par, st


def _with_targets(proj, **kw):
    return proj.model_copy(update={"targets": TargetSpec(**{**proj.targets.model_dump(), **kw})})


def test_terms_and_penalties(d_problem):
    proj, par, st = d_problem
    obj = Objective(proj, par, st)
    res = obj.evaluate(par.theta0)
    assert set(DEFAULT_WEIGHTS) <= set(res["terms"])
    assert res["cents"].shape == (14,)
    assert np.all(np.isfinite(res["grad"]))
    # preset R2-R3 spacing is 28 mm > 25 mm (medium hand); R1-R2 rims are 6.25 mm apart (>= 5)
    assert res["terms"]["ergonomics"] == pytest.approx(9.0, rel=1e-6)
    large = Ergonomics(hand_size="large").model_dump()
    res_l = Objective(_with_targets(proj, ergonomics=large), par, st).evaluate(par.theta0)
    assert res_l["terms"]["ergonomics"] == pytest.approx(0.75**2, rel=1e-6)  # 6.25 < 7 mm
    big = Ergonomics(max_finger_span=0.05, max_hand_span=0.1).model_dump()
    loose = Objective(_with_targets(proj, ergonomics=big), par, st).evaluate(par.theta0)
    assert loose["terms"]["ergonomics"] == 0.0
    tight = Ergonomics(max_finger_span=0.015, max_hand_span=0.03, min_finger_gap=0.01).model_dump()
    strict = Objective(_with_targets(proj, ergonomics=tight), par, st).evaluate(par.theta0)
    assert strict["terms"]["ergonomics"] > 100.0
    # a 40 mm rim-to-rim floor exceeds every adjacent gap within a hand
    roomy = Ergonomics(max_finger_span=0.05, max_hand_span=0.1, min_finger_gap=0.04).model_dump()
    crowded = Objective(_with_targets(proj, ergonomics=roomy), par, st).evaluate(par.theta0)
    assert crowded["terms"]["ergonomics"] > 100.0
    assert res["terms"]["manufacturing"] == 0.0
    st2 = OptimizerSettings(extra={"max_hole_bore_ratio": 0.3, "min_web": 15e-3})
    manu = Objective(proj, par, st2).evaluate(par.theta0)
    assert manu["terms"]["manufacturing"] > 10.0
    # total is the weighted sum
    total = sum(DEFAULT_WEIGHTS[k] * res["terms"][k] for k in DEFAULT_WEIGHTS)
    assert res["loss"] == pytest.approx(total, rel=1e-9)


def test_gradient_matches_finite_differences(d_problem):
    proj, par, st = d_problem
    obj = Objective(proj, par, st)
    rng = np.random.default_rng(0)
    x = par.theta0 + 0.05 * rng.standard_normal(par.size)
    _, g = obj.value_and_grad(x)
    for i in (0, 4, 7, 12, 14):
        e = np.zeros(par.size)
        e[i] = 1e-6
        fd = (obj.value_and_grad(x + e)[0] - obj.value_and_grad(x - e)[0]) / 2e-6
        assert g[i] == pytest.approx(fd, rel=2e-3, abs=1e-3)


def test_register_term(d_problem):
    proj, par, _ = d_problem
    calls = []

    def bore_volume(params, spec, project, air):
        calls.append(project.metadata.name)
        dx = jnp.diff(params.bore_x)
        return jnp.sum(dx * (params.bore_r0**2 + params.bore_r1**2)) * 1e6

    def broken(params, spec, project, air):
        return jnp.asarray(jnp.nan)

    register_term("test_volume", bore_volume, weight=0.5)
    register_term("test_broken", broken, weight=1.0)
    try:
        assert "test_volume" in registered_terms()
        with pytest.raises(ValueError, match="already"):
            register_term("test_volume", bore_volume)
        with pytest.raises(ValueError, match="built-in"):
            register_term("pitch", bore_volume)
        st = OptimizerSettings(weights={"test_volume": 2.0})
        obj = Objective(proj, par, st)
        res = obj.evaluate(par.theta0)
        assert calls and calls[0] == proj.metadata.name
        assert res["terms"]["test_volume"] > 0
        assert res["terms"]["test_broken"] == MISSING_NOTE_COST
        assert obj.weights["test_volume"] == 2.0
        assert np.all(np.isfinite(res["grad"]))
        st0 = OptimizerSettings(weights={"test_volume": 0.0, "test_broken": 0.0})
        assert "test_volume" not in Objective(proj, par, st0).evaluate(par.theta0)["terms"]
    finally:
        unregister_term("test_volume")
        unregister_term("test_broken")
    assert "test_volume" not in registered_terms()


def test_batch_value_matches(d_problem):
    proj, par, st = d_problem
    obj = Objective(proj, par, st)
    xs = par.theta0 + 0.1 * np.random.default_rng(1).standard_normal((3, par.size))
    vals = obj.batch_value(xs)
    for x, v in zip(xs, vals, strict=True):
        assert v == pytest.approx(obj.value_and_grad(x)[0], rel=1e-9)


def test_voicing_term(d_problem):
    from resonant.geometry.voicing import blowing_pressure

    proj, par, st = d_problem
    res = Objective(proj, par, st).evaluate(par.theta0)
    # D5-C#7 with a 5 mm window: ~130-1850 Pa, inside the band; only the weak priors remain
    assert 0.0 <= res["terms"]["voicing"] < 0.02
    assert blowing_pressure(587.33, 5e-3) == pytest.approx(0.6 * (5 * 587.33 * 5e-3) ** 2)
    # a band the top notes cannot reach costs about (octaves over)^2 per note
    st2 = OptimizerSettings(extra={"blowing_pressure_max": 500.0})
    obj = Objective(proj, par, st2)
    tight = obj.evaluate(par.theta0)
    assert tight["terms"]["voicing"] > 0.5
    # ... and the gradient shortens the window (lower jet velocity for the same pitch)
    i_w = par.names.index("excitation.window_length")
    assert tight["grad"][i_w] > 0.0
    # a zero weight drops the term from the total
    st3 = OptimizerSettings(weights={"voicing": 0.0})
    assert Objective(proj, par, st3).evaluate(par.theta0)["loss"] == pytest.approx(
        res["loss"] - DEFAULT_WEIGHTS["voicing"] * res["terms"]["voicing"], rel=1e-9
    )


def test_bore_flare_objective_gradient(d_problem):
    proj, _, _ = d_problem
    st = OptimizerSettings(bore_flare=True)
    par = Parameterization(proj.instrument, proj.targets, st)
    obj = Objective(proj, par, st)
    base = Objective(proj, *d_problem[1:]).evaluate(d_problem[1].theta0)
    res = obj.evaluate(par.theta0)
    # no flare at theta0: the same design as without the option
    np.testing.assert_allclose(res["cents"], base["cents"], atol=1e-6)
    rng = np.random.default_rng(3)
    x = par.theta0 + 0.3 * rng.standard_normal(par.size)
    _, g = obj.value_and_grad(x)
    assert np.all(np.isfinite(g))
    for name in ("bore.flare.length", "bore.flare.growth", "bore.flare.shape"):
        i = par.names.index(name)
        e = np.zeros(par.size)
        e[i] = 1e-6
        fd = (obj.value_and_grad(x + e)[0] - obj.value_and_grad(x - e)[0]) / 2e-6
        assert g[i] == pytest.approx(fd, rel=2e-3, abs=1e-3)
