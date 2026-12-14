from __future__ import annotations

import numpy as np
import pytest

from resonant.acoustics.analysis import analyze_instrument
from resonant.optimize import (
    chart_for_notes,
    default_hole_names,
    design_project,
    initial_design,
    open_hole_chart,
    whistle_tonic,
)
from resonant.optimize.fingerings import open_hole_pattern
from resonant.presets import whistle_chart
from resonant.targets import TargetSpec, target_frequencies


def test_open_hole_chart_matches_whistle_preset():
    ours = open_hole_chart("D5", 6)
    ref = whistle_chart("D")
    assert [(f.note, f.pattern, f.resonance) for f in ours.fingerings] == [
        (f.note, f.pattern, f.resonance) for f in ref.fingerings
    ]


def test_chart_helpers():
    assert default_hole_names(6) == ["L1", "L2", "L3", "R1", "R2", "R3"]
    assert default_hole_names(7) == ["L1", "L2", "L3", "L4", "R1", "R2", "R3"]
    assert open_hole_pattern(6, 2) == "xxx|xoo"
    chart = open_hole_chart("G4", 8, scale="major", registers=1)
    assert chart.note_names[-1] == "A5"  # wraps into the next octave
    pent = open_hole_chart("A4", 5, scale="minor_pentatonic")
    assert pent.note_names[:6] == ["A4", "C5", "D5", "E5", "G5", "A5"]
    assert pent.note_names.count("A5") == 1
    c = chart_for_notes(["D5", "E5", "F#5", "D6", "E6"], 4)
    assert [f.pattern for f in c.fingerings] == ["xx|xx", "xx|xo", "xx|oo", "xx|xx", "xx|xo"]
    assert [f.resonance for f in c.fingerings] == [1, 1, 1, 2, 2]
    with pytest.raises(ValueError, match="holes"):
        chart_for_notes(["D5", "E5", "F#5", "G5"], 2)
    with pytest.raises(ValueError, match="cannot finger"):
        chart_for_notes(["D5", "E5", "G6"], 2)


def test_half_hole_and_cross_fingering_charts_are_accepted():
    from resonant.geometry import Fingering, FingeringChart

    chart = FingeringChart(
        fingerings=[
            Fingering(note="C6", pattern="oxx|ooo"),  # cross-fingering
            Fingering(note="F5", pattern="xxx|xho"),  # half-holing
        ]
    )
    assert chart.matrix()[1].tolist() == [0, 0, 0, 0, 0.5, 1]


def test_whistle_tonic():
    assert whistle_tonic("D") == "D5"
    assert whistle_tonic("G") == "G5"
    assert whistle_tonic("A") == "A4"
    assert whistle_tonic("Bb") == "Bb4"


@pytest.mark.parametrize("key", ["D", "C", "G"])
def test_initial_design_is_rule_of_thumb_close(key):
    targets, inst = design_project("whistle", key)
    assert inst.n_holes == 6
    rows = analyze_instrument(inst, target_frequencies(targets))
    cents = np.array([r.cents for r in rows], dtype=float)
    assert np.all(np.isfinite(cents))
    assert np.abs(cents[:7]).max() < 60  # first register: open-pipe estimate
    assert np.abs(cents).max() < 150


def test_initial_design_from_targets_only():
    t = TargetSpec(tonic="F", notes=["F5", "G5", "A5", "Bb5", "C6", "F6"])
    inst = initial_design(t, n_holes=4)
    assert inst.n_holes == 4
    assert [f.resonance for f in inst.fingerings.fingerings] == [1, 1, 1, 1, 1, 2]
    with pytest.raises(ValueError, match="family"):
        initial_design(t, family="clarinet")
