from __future__ import annotations

import pytest
from pydantic import ValidationError

from resonant.pitch import (
    equal_frequency,
    midi_to_note,
    note_to_midi,
    pitch_class,
    temperament_offsets,
    uses_flats,
)
from resonant.targets import (
    Ergonomics,
    NoteRange,
    TargetSpec,
    Temperament,
    Timbre,
    note_frequency,
    target_frequencies,
)
from resonant.units import mm


def test_note_parsing():
    assert note_to_midi("A4") == 69
    assert note_to_midi("C4") == 60
    assert note_to_midi("C#5") == note_to_midi("Db5") == 73
    assert note_to_midi("B♭3") == 58
    assert note_to_midi("Cb4") == 59
    assert note_to_midi("Fx4") == 67
    assert note_to_midi("C-1") == 0
    assert midi_to_note(73) == "C#5" and midi_to_note(73, flats=True) == "Db5"
    assert pitch_class("Bb") == 10
    assert uses_flats("Bb") and uses_flats("F") and not uses_flats("D") and not uses_flats("F#")
    with pytest.raises(ValueError, match="invalid"):
        note_to_midi("H4")
    assert equal_frequency(69) == 440.0
    assert equal_frequency(81, 442.0) == pytest.approx(884.0)


def test_temperaments():
    assert temperament_offsets("equal") == (0.0,) * 12
    just = temperament_offsets("just")
    assert just[7] == pytest.approx(1.955, abs=1e-3)  # pure fifth
    assert just[4] == pytest.approx(-13.686, abs=1e-3)  # pure major third
    mt = temperament_offsets("meantone")
    assert mt[0] == pytest.approx(0.0)
    assert mt[4] == pytest.approx(-13.686, abs=1e-3)  # meantone has pure major thirds
    assert mt[7] == pytest.approx(-3.422, abs=1e-3)  # fifth narrowed by 1/4 comma
    pyth = temperament_offsets("pythagorean")
    assert pyth[7] == pytest.approx(1.955, abs=1e-3)
    assert pyth[4] == pytest.approx(7.820, abs=1e-3)
    assert all(abs(c) < 30 for c in mt + just + pyth)
    with pytest.raises(ValueError, match="12"):
        temperament_offsets("custom", (1.0,))


def test_target_frequencies_equal():
    spec = TargetSpec(tonic="D", notes=["D5", "A4", "F#5"])
    f = target_frequencies(spec)
    assert list(f) == ["D5", "A4", "F#5"]
    assert f["A4"] == 440.0
    assert f["D5"] == pytest.approx(587.3295, abs=1e-3)


def test_target_frequencies_just_and_reference():
    spec = TargetSpec(tonic="D", notes=["D5", "A5", "F#5"], temperament=Temperament(name="just"))
    f = target_frequencies(spec)
    assert f["A5"] / f["D5"] == pytest.approx(1.5)
    assert f["F#5"] / f["D5"] == pytest.approx(1.25)
    assert f["D5"] == pytest.approx(equal_frequency(74))  # root stays equal-tempered
    spec442 = TargetSpec(tonic="D", notes=["A4"], reference_pitch=442.0)
    assert note_frequency("A4", spec442) == 442.0
    custom = TargetSpec(
        tonic="C",
        notes=["C4", "D4"],
        temperament=Temperament(name="custom", custom_cents=(0.0, 0.0, -10.0) + (0.0,) * 9),
    )
    assert note_frequency("D4", custom) == pytest.approx(equal_frequency(62 - 0.1))


def test_range_resolution():
    spec = TargetSpec(tonic="D", range=NoteRange(lowest="D5", highest="D6"))
    assert spec.note_list() == ["D5", "E5", "F#5", "G5", "A5", "B5", "C#6", "D6"]
    bb = TargetSpec(tonic="Bb", range=NoteRange(lowest="Bb4", highest="Bb5"))
    assert bb.note_list()[:4] == ["Bb4", "C5", "D5", "Eb5"]
    chrom = TargetSpec(tonic="C", range=NoteRange(lowest="C4", highest="C5", scale="chromatic"))
    assert len(chrom.note_list()) == 13


def test_spec_validation():
    with pytest.raises(ValidationError, match="exactly one"):
        TargetSpec(tonic="D")
    with pytest.raises(ValidationError, match="exactly one"):
        TargetSpec(tonic="D", notes=["D5"], range=NoteRange(lowest="D5", highest="D6"))
    with pytest.raises(ValidationError):
        TargetSpec(tonic="D", notes=["Q5"])
    with pytest.raises(ValidationError):
        NoteRange(lowest="D5", highest="D6", scale="nope")
    with pytest.raises(ValidationError):
        Timbre(brightness=2.0)


def test_tolerances_and_ergonomics():
    spec = TargetSpec(notes=["D5", "E5"], note_tolerances={"E5": 10.0})
    assert spec.tolerance("D5") == 5.0 and spec.tolerance("E5") == 10.0
    assert Ergonomics().resolved() == (mm(25.0), mm(52.0), mm(10.5), mm(5.0))
    small = Ergonomics(hand_size="small", max_hole_diameter=mm(8.0))
    assert small.resolved() == (mm(22.0), mm(45.0), mm(8.0), mm(4.0))
    assert Ergonomics(min_finger_gap=mm(8.0)).resolved().min_finger_gap == mm(8.0)
    with pytest.raises(ValidationError, match="min_finger_gap"):
        Ergonomics(min_finger_gap=mm(30.0))
    with pytest.raises(ValidationError, match="min_finger_gap"):
        Ergonomics(hand_size="small", max_finger_span=mm(4.0))
