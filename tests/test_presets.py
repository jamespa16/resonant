from __future__ import annotations

import pytest

from resonant.presets import whistle, whistle_targets
from resonant.targets import target_frequencies
from resonant.units import mm


def test_d_whistle_reference(d_whistle):
    assert d_whistle.name == "D whistle"
    assert d_whistle.bore.length == pytest.approx(mm(262.0))
    assert 2 * float(d_whistle.bore.radius(0.1)) == pytest.approx(mm(12.5))
    pos = [h.position for h in d_whistle.holes]
    assert pos == sorted(pos)
    targets = whistle_targets("D")
    assert targets.note_list() == d_whistle.fingerings.note_names
    assert target_frequencies(targets)["D5"] == pytest.approx(587.33, abs=0.01)


@pytest.mark.parametrize(("key", "lowest"), [("C", "C5"), ("G", "G5"), ("A", "A4"), ("Bb", "Bb4")])
def test_whistle_other_keys(key, lowest):
    w = whistle(key)
    assert w.fingerings.note_names[0] == lowest
    assert w.name == f"{key} whistle"
    d = whistle("D")
    ratio = w.bore.length / d.bore.length
    f_ratio = (
        target_frequencies(whistle_targets("D"))["D5"]
        / target_frequencies(whistle_targets(key))[lowest]
    )
    assert ratio == pytest.approx(f_ratio)
