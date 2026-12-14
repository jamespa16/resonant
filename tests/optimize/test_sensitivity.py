from __future__ import annotations

import numpy as np
import pytest

from resonant.optimize import sensitivity, tolerance_analysis, tuning_suggestions
from resonant.presets import whistle, whistle_targets


@pytest.fixture(scope="module")
def report():
    return sensitivity(whistle("D"), whistle_targets("D"))


def test_jacobian_matches_finite_differences(report):
    prob = report._problem
    assert report.jacobian.shape == (14, 6 + 6 + 5 + 1)
    assert np.all(np.isfinite(report.jacobian))
    h = 1e-3  # mm
    for j in range(len(report.parameters)):
        e = np.zeros(len(prob.p0))
        e[j] = h
        fd = (prob.cents(prob.p0 + e) - prob.cents(prob.p0 - e)) / (2 * h)
        np.testing.assert_allclose(report.jacobian[:, j], fd, rtol=2e-3, atol=2e-3)


def test_physics_signs_and_ranking(report):
    jac = report.jacobian
    p = report.parameters
    # a longer bore lowers every note; enlarging a hole raises the notes it vents
    assert np.all(jac[:, p.index("bore.length")] < 0)
    r3 = p.index("hole:R3.diameter")
    assert jac[1, r3] > 0  # E5 (R3 open)
    assert abs(jac[0, r3]) < 0.2 * jac[1, r3]  # D5 all closed: only the closed-hole volume
    ranked = report.ranked()
    assert len(ranked) == len(p)
    assert ranked[0][1] >= ranked[-1][1]
    assert "rms c/mm" in report.table(5)


def test_tolerance_analysis(report):
    tol = tolerance_analysis(report, n_samples=60, seed=1)
    assert tol.linear_std.shape == (14,)
    assert np.all(tol.linear_std > 0)
    # linear and Monte Carlo agree within sampling error
    ratio = tol.mc_std / tol.linear_std
    assert np.all((ratio > 0.6) & (ratio < 1.5))
    assert np.all(tol.mc_p95 >= tol.mc_std)
    assert "MC" in tol.table()
    zero = tolerance_analysis(
        report, {"position": 0, "diameter": 0, "bore.radius": 0, "bore.length": 0}, n_samples=0
    )
    assert np.all(zero.linear_std == 0)


def test_tuning_suggestions_recover_a_small_hole(report):
    j = report.parameters.index("hole:L2.diameter")
    # a print where L2 came out 0.4 mm too small and the bore 1 mm too long
    jl = report.parameters.index("bore.length")
    meas = -0.4 * report.jacobian[:, j] + 1.0 * report.jacobian[:, jl]
    measured = {n: float(c) for n, c in zip(report.notes, meas, strict=True)}
    sug = tuning_suggestions(whistle("D"), measured, report=report, ridge_weight=1e-4)
    assert sug.enlarge_mm.get("L2", 0.0) == pytest.approx(0.4, abs=0.05)
    assert sug.trim_foot_mm == pytest.approx(1.0, abs=0.1)
    assert max(abs(c) for c in sug.predicted_cents.values()) < 0.5
    assert not sug.notes_left_flat_or_sharp
    # sharp notes cannot be fixed by removing material
    sharp = tuning_suggestions(whistle("D"), dict.fromkeys(report.notes, 20.0), report=report)
    assert sharp.trim_foot_mm == pytest.approx(0.0, abs=1e-6)
    assert len(sharp.notes_left_flat_or_sharp) >= 7
    assert "enlarge" in sug.summary()
