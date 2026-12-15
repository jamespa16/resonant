"""Fingering design: the optimizer chooses the chart (``OptimizerSettings.design_fingerings``)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import resonant.optimize.fingerings as fmod
from resonant.optimize import OptimizerSettings, design_project, optimize
from resonant.optimize.fingerings import (
    candidate_fingerings,
    chart_complexity,
    design_chart,
    fingering_complexity,
)
from resonant.project import Project, migrate
from resonant.targets import NoteRange, TargetSpec, target_frequencies


def test_fingering_complexity():
    assert fingering_complexity("xxx|ooo") == 0.0
    assert fingering_complexity("xxxxxx") == 0.0
    assert fingering_complexity("oxx|ooo") == 2.0  # two closed holes below an open one
    assert fingering_complexity("xxx|xxh") == 1.0  # half-hole
    assert fingering_complexity("xxx|ooo", 2) == 0.25
    assert fingering_complexity("xox|xoo", 3) == 2.5


def test_candidate_fingerings():
    plain = candidate_fingerings(4, max_resonance=1, max_forks=0, half_holes=False)
    assert plain == [("xxxx", 1), ("xxxo", 1), ("xxoo", 1), ("xooo", 1), ("oooo", 1)]
    both = candidate_fingerings(4, max_resonance=2, max_forks=4, half_holes=False)
    assert len(both) == 2 * 16
    # half-holes only where allowed, and user extras (grouped) are deduplicated
    cands = candidate_fingerings(
        3,
        max_resonance=1,
        max_forks=0,
        half_hole_mask=[True, False, True],
        extra=[("x|oo", 1), ("o|xo", 1)],
    )
    assert ("xho", 1) not in cands and ("hoo", 1) in cands and ("xxh", 1) in cands
    assert cands.count(("xoo", 1)) == 1 and ("oxo", 1) in cands


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch):
    """Replace the acoustic model: each candidate plays the frequency set in ``table``."""
    table: dict[tuple[str, int], float] = {}

    def freqs(instrument, candidates, conditions=None):
        return np.array([table.get(c, math.nan) for c in candidates], dtype=float)

    monkeypatch.setattr(fmod, "candidate_frequencies", freqs)
    return table


def _small_instrument(notes: list[str]):
    targets = TargetSpec(tonic="D", notes=notes)
    _, inst = design_project("whistle", "D", n_holes=3, targets=targets)
    return targets, inst


def test_design_chart_prefers_simple_and_invents_cross_fingerings(fake_model):
    targets, inst = _small_instrument(["D5", "E5", "F5", "F#5", "D6"])
    f = target_frequencies(targets)
    cents = lambda n, c: f[n] * 2 ** (c / 1200)  # noqa: E731
    fake_model.update(
        {
            ("xxx", 1): cents("D5", 1),
            ("xxo", 1): cents("E5", 2),
            ("xoo", 1): cents("F#5", -1),
            ("xox", 1): cents("F5", 3),  # fork that plays F5
            ("xxh", 1): cents("F5", 20),  # half-hole, but out of tune
            ("xox", 2): cents("D6", 0),  # spot on, but a fork in the second register
            ("xxx", 2): cents("D6", 4),
        }
    )
    chart = design_chart(inst, targets)
    got = {
        g.note: (g.pattern.replace("|", ""), g.resonance)
        for g in chart.fingerings
        if g.note in targets.note_list()
    }
    assert got == {
        "D5": ("xxx", 1),
        "E5": ("xxo", 1),
        "F5": ("xox", 1),
        "F#5": ("xoo", 1),
        "D6": ("xxx", 2),  # simple pattern within tolerance beats the exact fork
    }
    n = len(targets.note_list())
    assert chart.note_names[:n] == targets.note_list()  # then the untargeted chart notes
    assert chart.fingerings[n:] == [
        g for g in inst.fingerings.fingerings if g.note not in targets.note_list()
    ]
    assert chart_complexity(chart, targets.note_list()) == pytest.approx((1 + 0.25) / 5)


def test_design_chart_unique_and_keep(fake_model):
    targets, inst = _small_instrument(["D5", "E5"])
    f = target_frequencies(targets)
    # one pattern is best for both notes: the assignment gives it to only one of them
    fake_model.update({("xxx", 1): f["D5"], ("xxo", 1): f["D5"] * 2 ** (150 / 1200)})
    chart = design_chart(inst, targets)
    assert [chart.get(n).pattern.replace("|", "") for n in ("D5", "E5")] == ["xxx", "xxo"]
    # a kept note keeps its charted fingering verbatim and no other note may take it
    own = {g.note: g for g in inst.fingerings.fingerings}
    chart = design_chart(inst, targets, keep=["E5"])
    assert chart.get("E5") == own["E5"]
    assert chart.get("D5").pattern.replace("|", "") != own["E5"].pattern.replace("|", "")


def test_settings_default_and_migration():
    assert OptimizerSettings().design_fingerings is True
    old = migrate({"schema_version": 2, "targets": {"notes": ["D5"]}, "optimizer": {}})
    assert old["optimizer"]["design_fingerings"] is False
    kept = migrate({"schema_version": 2, "optimizer": {"design_fingerings": True}})
    assert kept["optimizer"]["design_fingerings"] is True
    assert migrate({"schema_version": 2})["optimizer"] == {"design_fingerings": False}


@pytest.mark.slow
def test_objective_chart_override_matches_rebuilt_instrument():
    """A chart override gives the same loss as an instrument carrying that chart."""
    from resonant.optimize import Objective, Parameterization

    targets, inst = design_project("whistle", "D")
    project = Project(targets=targets, instrument=inst)
    s = OptimizerSettings(design_fingerings=False)
    other = inst.fingerings.model_copy(
        update={
            "fingerings": [
                g.model_copy(update={"pattern": "oxx|ooo"}) if g.note == "C#6" else g
                for g in inst.fingerings.fingerings
            ]
        }
    )
    par = Parameterization(inst, targets, s)
    over = Objective(project, par, s, chart=other)
    inst2 = inst.model_copy(update={"fingerings": other})
    par2 = Parameterization(inst2, targets, s)
    ref = Objective(project, par2, s)
    a, b = over.evaluate(par.theta0), ref.evaluate(par2.theta0)
    assert a["loss"] == pytest.approx(b["loss"], rel=1e-9)
    np.testing.assert_allclose(a["grad"], b["grad"], rtol=1e-7, atol=1e-12)


@pytest.mark.slow
def test_optimizer_designs_chromatic_chart():
    """Chromatic targets on a 6-hole whistle: the optimizer finds cross-fingerings itself."""
    _, inst = design_project("whistle", "D")
    targets = TargetSpec(tonic="D", range=NoteRange(lowest="A5", highest="D6", scale="chromatic"))
    s = OptimizerSettings(method="lbfgs", max_iterations=150)
    res = optimize(Project(targets=targets, instrument=inst, optimizer=s), s)
    chart = res.instrument.fingerings
    for n in targets.note_list():
        assert n in chart.note_names
    keys = [(g.pattern, g.resonance) for g in chart.fingerings]
    assert len(set(keys)) == len(keys)
    assert {"A#5", "C6"} <= set(res.info["fingerings_changed"])
    for n in targets.note_list():
        assert abs(res.pitch_errors_cents[n]) < 10.0, (n, res.pitch_errors_cents[n])
    # scale notes keep their simple open-hole fingerings
    assert chart.get("A5").pattern == "xxo|ooo" and chart.get("B5").pattern == "xoo|ooo"


@pytest.mark.slow
def test_fixed_fingerings_keep_chart():
    targets, inst = design_project("whistle", "D")
    s = OptimizerSettings(method="lbfgs", max_iterations=20, design_fingerings=False)
    res = optimize(Project(targets=targets, instrument=inst, optimizer=s), s)
    assert res.instrument.fingerings == inst.fingerings
    assert "fingering_rounds" not in res.info
