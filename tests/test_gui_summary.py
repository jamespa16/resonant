"""The GUI's headline numbers and sentences (plain Python: no Qt needed)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from resonant.gui.model import rebuild_instrument
from resonant.gui.summary import (
    check_hands,
    compare_tuning,
    fmt_cents,
    geometry_changes,
    group_now,
    hand_groups,
    hand_sentence,
    keyboard_range,
    parse_note_tolerances,
    pattern_display,
    summarize_tuning,
)
from resonant.presets import whistle_project
from resonant.targets import HAND_PRESETS

NOTES = ["D5", "E5", "F#5", "G5", "A5", "B5", "C#6", "D6", "E6", "F#6", "G6", "A6", "B6", "C#7"]
#: deviations read from the screenshot in the mockup
CENTS = [27, -2, 23, 44, 28, 69, 78, 43, 0, 13, 37, 5, 28, 7]


def test_mockup_headline():
    s = summarize_tuning(NOTES, np.array(CENTS, float), np.full(14, 5.0))
    assert s.headline == "3 of 14 notes within ±5¢"
    assert s.detail == "RMS 37¢ · worst C#6 +78¢ (sharp)"


def test_missing_pitch_is_never_in_tune():
    c = np.array([0.0, math.nan, 3.0])
    s = summarize_tuning(["A", "B", "C"], c, np.full(3, 5.0), np.array([440.0, 494.0, math.nan]))
    assert s.n_in_tune == 2
    assert s.no_pitch == ["B"]
    assert s.no_target == ["C"]
    assert "B has no predicted pitch" in s.detail
    assert fmt_cents(math.nan) == "no pitch"
    assert summarize_tuning(["A"], np.array([1.0]), np.array([5.0, 10.0])[:1]).tolerance == 5.0
    assert "within tolerance" in summarize_tuning(["A", "B"], c[:2], np.array([5.0, 9.0])).headline


def test_compare_counts_better_and_worse():
    cmp = compare_tuning(np.array([10.0, -5.0, 2.0, math.nan]), np.array([3.0, -8.0, 2.0, 1.0]))
    assert (cmp.better, cmp.worse) == (2, 1)
    assert cmp.text.startswith("B is better on 2 notes and worse on 1")
    assert compare_tuning(np.zeros(3), np.zeros(3)).text.startswith("These two")


def test_hands_match_optimizer_and_mockup():
    from resonant.geometry.flat import to_params
    from resonant.optimize.objective import hand_groups as opt_groups

    inst = whistle_project().instrument
    assert inst is not None
    _p, spec = to_params(inst)
    assert tuple(map(tuple, hand_groups(inst))) == opt_groups(spec)
    chk = check_hands(inst, HAND_PRESETS["medium"], "medium")
    assert chk.issues == ["R2 to R3 is 28 mm, 3 mm over the 25 mm medium-hand limit"]
    assert hand_sentence(chk, inst).endswith("Other spans fit.")
    large = check_hands(inst, HAND_PRESETS["large"])
    assert large.issues == ["R1 and R2 rims are 6.3 mm apart; fingers need 7 mm"]
    medium_gap = check_hands(inst, HAND_PRESETS["medium"]._replace(max_finger_span=0.03))
    assert medium_gap.ok
    assert "widest is R2 to R3 at 28 mm" in hand_sentence(medium_gap, inst)
    small = check_hands(inst, HAND_PRESETS["small"], "small")
    assert "R2 to R3 is 28 mm, 6 mm over the 22 mm small-hand limit" in small.issues


def test_geometry_changes_and_group_text():
    inst = whistle_project().instrument
    assert inst is not None
    holes = [h.model_dump() for h in inst.holes]
    holes[2]["position"] += 0.003
    chart = [f.model_dump() for f in inst.fingerings.fingerings]
    chart[0]["pattern"] = "xxx|xxh"
    new = rebuild_instrument(inst, holes=holes, fingerings={"fingerings": chart})
    rows = geometry_changes(inst, new)
    assert [(r.parameter, r.now, r.result) for r in rows] == [
        ("L3 position", "157.0", "160.0"),
        ("D5 fingering", "●●● ●●●", "●●● ●●◐"),
    ]
    assert geometry_changes(inst, inst) == []
    assert group_now("len", inst) == "Now 262 mm, window to foot"
    assert group_now("pos", inst) == "Now 116 to 222 mm from the window"
    assert pattern_display("xo|h") == "●○ ◐"


def test_goal_helpers():
    assert parse_note_tolerances("C#7 ±10, D5: 8 cents") == {"C#7": 10.0, "D5": 8.0}
    with pytest.raises(ValueError, match="write it like"):
        parse_note_tolerances("C#7 lots")
    lo, hi = keyboard_range(NOTES)
    assert hi - lo + 1 == 24
    assert lo == 74  # D5
