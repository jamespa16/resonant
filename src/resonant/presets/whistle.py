"""Rule-of-thumb starting designs. The reference test instrument is :func:`whistle` in D.

These are NOT optimised designs: they are plausible initial guesses (from elementary
open-pipe estimates and typical commercial whistle proportions) for the optimizer and a shared
fixture for tests across modules.

D whistle reference geometry (all scaled for other keys, see :func:`whistle`):

* bore: cylinder, diameter 12.5 mm, 262 mm from window centre to foot (the full body with the
  30 mm head is ~292 mm long);
* 6 finger holes on the front, centres at 116, 135, 157, 181, 194, 222 mm from the window,
  diameters 6.5, 7.0, 6.0, 6.5, 7.0, 6.0 mm;
* fipple: window 5 x 8 mm, windway 1.2 x 8 x 30 mm;
* fingering: the standard 6-hole major-scale chart over two registers (D5-C#7).
"""

from __future__ import annotations

import math

from resonant.geometry import (
    Body,
    Bore,
    Cylinder,
    Fingering,
    FingeringChart,
    Fipple,
    Instrument,
    ToneHole,
)
from resonant.pitch import SCALES, equal_frequency, midi_to_note, pitch_class, uses_flats
from resonant.project import Metadata, Project
from resonant.targets import TargetSpec
from resonant.units import mm

_D5_MIDI = 74
_D_BORE_LENGTH = mm(262.0)
_D_BORE_RADIUS = mm(6.25)
_D_HOLE_POSITIONS = tuple(mm(v) for v in (116.0, 135.0, 157.0, 181.0, 194.0, 222.0))
_D_HOLE_DIAMETERS = tuple(mm(v) for v in (6.5, 7.0, 6.0, 6.5, 7.0, 6.0))
_HOLE_NAMES = ("L1", "L2", "L3", "R1", "R2", "R3")


def whistle_tonic_midi(key: str, octave: int | None = None) -> int:
    """MIDI number of the lowest note of a whistle in ``key``.

    By default the lowest note lies between G#4 and G5 (C, D, G whistles start in octave 5;
    A, Bb, B in octave 4), matching common soprano whistles.
    """
    pc = pitch_class(key)
    if octave is None:
        octave = 5 if pc <= 7 else 4
    return (octave + 1) * 12 + pc


def whistle_chart(key: str = "D", octave: int | None = None) -> FingeringChart:
    """Standard 6-hole whistle fingering chart: major scale, resonances (registers) 1 and 2."""
    tonic = whistle_tonic_midi(key, octave)
    flats = uses_flats(key)
    fingerings = []
    for resonance in (1, 2):
        for k, step in enumerate(SCALES["major"]):
            midi = tonic + step + 12 * (resonance - 1)
            pattern = "x" * (6 - k) + "o" * k
            fingerings.append(
                Fingering(
                    note=midi_to_note(midi, flats=flats),
                    pattern=f"{pattern[:3]}|{pattern[3:]}",
                    resonance=resonance,
                )
            )
    return FingeringChart(fingerings=fingerings)


def whistle(key: str = "D", octave: int | None = None) -> Instrument:
    """Rule-of-thumb 6-hole whistle in ``key``, scaled from the D reference.

    Axial lengths scale with wavelength (``s = f_D5 / f_tonic``); radii scale with ``sqrt(s)``.
    """
    tonic = whistle_tonic_midi(key, octave)
    s = equal_frequency(_D5_MIDI) / equal_frequency(tonic)
    rs = math.sqrt(s)
    holes = [
        ToneHole(name=n, position=p * s, diameter=d * rs)
        for n, p, d in zip(_HOLE_NAMES, _D_HOLE_POSITIONS, _D_HOLE_DIAMETERS, strict=True)
    ]
    excitation = Fipple(
        window_length=mm(5.0) * rs,
        window_width=mm(8.0) * rs,
        windway_height=mm(1.2) * rs,
        windway_width=mm(8.0) * rs,
        windway_length=mm(30.0) * rs,
    )
    flats = uses_flats(key)
    return Instrument(
        name=f"{midi_to_note(tonic, flats=flats)[:-1]} whistle",
        family="whistle",
        bore=Bore(segments=[Cylinder(length=_D_BORE_LENGTH * s, radius=_D_BORE_RADIUS * rs)]),
        holes=holes,
        excitation=excitation,
        fingerings=whistle_chart(key, octave),
        body=Body(wall_thickness=mm(3.0), head_length=mm(30.0) * rs),
    )


def whistle_targets(key: str = "D", octave: int | None = None) -> TargetSpec:
    """Targets matching :func:`whistle_chart`: equal temperament, A4 = 440 Hz, ±5 cents."""
    return TargetSpec(tonic=key, notes=whistle_chart(key, octave).note_names)


def whistle_project(key: str = "D", octave: int | None = None) -> Project:
    """A complete project for a whistle in ``key`` (preset geometry + targets)."""
    instrument = whistle(key, octave)
    return Project(
        metadata=Metadata(
            name=instrument.name,
            description="Rule-of-thumb 6-hole whistle preset (not optimised).",
        ),
        targets=whistle_targets(key, octave),
        instrument=instrument,
    )


#: Registry used by ``resonant new <preset>``: name -> project factory ``(key, octave)``.
PRESETS = {"whistle": whistle_project}
