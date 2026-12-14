from __future__ import annotations

import math

import numpy as np
import pytest

from resonant.acoustics.analysis import analyze_instrument
from resonant.optimize import OptimizerSettings, optimize
from resonant.optimize.cmaes import CMAES
from resonant.presets import whistle_project
from resonant.project import Project
from resonant.targets import target_frequencies


def test_cmaes_minimises_a_quadratic():
    target = np.array([1.0, -2.0, 0.5, 3.0])
    es = CMAES(np.zeros(4), 1.0, seed=0)
    for _ in range(150):
        xs = es.ask()
        es.tell(xs, np.sum((xs - target) ** 2 * [1, 10, 100, 1], axis=1))
    np.testing.assert_allclose(es.best_x, target, atol=1e-3)


@pytest.fixture(scope="module")
def d_result():
    proj = whistle_project("D")
    return proj, optimize(proj, OptimizerSettings(max_iterations=300))


@pytest.mark.slow
def test_d_whistle_preset_tuned_within_tolerance(d_result):
    proj, res = d_result
    cents = res.pitch_errors_cents
    assert len(cents) == 14
    assert max(abs(c) for c in cents.values()) <= 5.0  # achieved: < 1 cent
    assert res.info["within_tolerance"]
    assert max(abs(c) for c in res.info["initial_pitch_errors_cents"].values()) > 50
    assert res.loss < res.info["initial_loss"] / 100
    assert res.history[-1] == pytest.approx(min(res.history))
    assert res.info["n_evaluations"] > res.info["n_iterations"] > 10
    assert {"compile", "lbfgs", "total"} <= set(res.info["timings"])
    assert res.info["terms"]["ergonomics"] < 1e-3
    assert res.info["terms"]["manufacturing"] < 1e-3
    # the returned instrument reproduces the predicted tuning through the public forward model
    rows = analyze_instrument(res.instrument, target_frequencies(proj.targets), proj.conditions)
    for r in rows:
        assert r.cents == pytest.approx(cents[r.note], abs=1e-6)
    # it is a valid, saveable project
    text = proj.model_copy(update={"instrument": res.instrument}).dumps()
    assert Project.loads(text).instrument == res.instrument


@pytest.mark.slow
def test_cancel_and_resume(d_result):
    proj, full = d_result
    seen = []

    def cb(it, loss):
        seen.append((it, loss))
        return it >= 3

    res = optimize(proj, OptimizerSettings(max_iterations=300), cb)
    assert res.info["cancelled"] and res.info["n_iterations"] == 3
    assert [s[0] for s in seen] == [1, 2, 3]
    assert res.history == [s[1] for s in seen]
    resumed = optimize(proj, OptimizerSettings(max_iterations=300), initial_theta=res.info["theta"])
    assert resumed.loss <= res.loss
    assert resumed.loss == pytest.approx(full.loss, rel=0.5, abs=0.05)
    with pytest.raises(ValueError, match="shape"):
        optimize(proj, initial_theta=[0.0, 1.0])


@pytest.mark.slow
def test_frozen_parameters_unchanged():
    proj = whistle_project("D")
    frozen = ["hole:L1.position", "hole:*.diameter", "bore.length"]
    res = optimize(proj, OptimizerSettings(max_iterations=40, frozen=frozen))
    inst0, inst = proj.instrument, res.instrument
    assert inst0 is not None
    assert inst.holes[0].position == pytest.approx(inst0.holes[0].position, abs=1e-12)
    for h0, h in zip(inst0.holes, inst.holes, strict=True):
        assert h.diameter == pytest.approx(h0.diameter, abs=1e-12)
    assert inst.bore.length == pytest.approx(inst0.bore.length, abs=1e-12)
    moved = [abs(h.position - h0.position) for h0, h in zip(inst0.holes, inst.holes, strict=True)]
    assert max(moved[1:]) > 1e-4
    assert res.loss < res.info["initial_loss"]
    assert "hole:L1.position" not in res.info["theta_names"]


@pytest.mark.slow
def test_cmaes_multistart_adam_stages():
    proj = whistle_project("G")
    st = OptimizerSettings(
        method="cmaes+adam",
        n_starts=2,
        max_iterations=10,
        extra={"cmaes_generations": 3, "cmaes_popsize": 6, "adam_lr": 0.01},
    )
    res = optimize(proj, st)
    assert res.info["method"] == "multistart+cmaes+adam"
    assert {"multistart", "cmaes", "adam"} <= set(res.info["timings"])
    assert res.loss < res.info["initial_loss"]
    assert all(math.isfinite(c) for c in res.pitch_errors_cents.values())
    with pytest.raises(ValueError, match="unknown optimizer"):
        optimize(proj, OptimizerSettings(method="newton"))


@pytest.mark.slow
def test_optimize_without_instrument_uses_initial_design():
    proj = whistle_project("D").model_copy(update={"instrument": None})
    res = optimize(proj, OptimizerSettings(max_iterations=5))
    assert res.instrument.n_holes == 6
    assert res.loss < res.info["initial_loss"]
