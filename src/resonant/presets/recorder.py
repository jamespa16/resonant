"""Baroque-style recorder presets (soprano in C, alto in F).

Modelling choices (rule of thumb, not an optimised or validated design):

* bore: a cylindrical head joint followed by a gently tapering (conical) body, as in real
  baroque recorders (the foot is narrower than the head). The 1D model treats this exactly as
  a cylinder + cone;
* fipple head (windway + window + labium) as for the whistle; the window is at ``x = 0``;
* one thumb hole on the back (azimuth pi) and seven front finger holes. Real recorders use
  double holes for the two lowest finger holes; here each is a single hole of a somewhat
  larger diameter (the model has no double-hole element);
* the thumb hole is half-opened (open fraction 0.5) for the second register, with the same
  finger patterns as the low-register note one octave below, sounding the second resonance.

Dimensions were produced for the reference soprano in C (lowest note C5) by a least-squares
fit of the playing-frequency model to the equal-tempered targets, rounded to 0.1 mm, and are
scaled for other keys by exact geometric similarity (all lengths and radii with the
wavelength ratio ``f_ref/f``), which keeps the tuning but gives larger holes on the alto.
Expect tens of cents of error against a real instrument.
"""

from __future__ import annotations

from resonant.geometry import (
    Body,
    Bore,
    Cone,
    Cylinder,
    FingeringChart,
    Fipple,
    Instrument,
    ToneHole,
)
from resonant.pitch import pitch_class
from resonant.presets.common import (
    ChartEntry,
    project_for,
    targets_for,
    tonic_midi,
    transposed_chart,
    wavelength_scale,
)
from resonant.project import Project
from resonant.targets import TargetSpec
from resonant.units import mm

_REF_MIDI = 72  # C5, soprano recorder in C
_BASE_OCTAVE = 5

#: Thumb hole then seven front holes. Offsets above the lowest note (C), patterns "T|123|4567".
_ENTRIES = (
    ChartEntry(0, "x|xxx|xxxx"),
    ChartEntry(2, "x|xxx|xxxo"),
    ChartEntry(4, "x|xxx|xxoo"),
    ChartEntry(5, "x|xxx|xoxx"),
    ChartEntry(6, "x|xxx|oxxo"),
    ChartEntry(7, "x|xxx|oooo"),
    ChartEntry(8, "x|xxo|xxoo"),
    ChartEntry(9, "x|xxo|oooo"),
    ChartEntry(10, "x|xox|xooo"),
    ChartEntry(11, "x|xoo|oooo"),
    ChartEntry(12, "h|xxx|xxxx", 2),
    ChartEntry(14, "h|xxx|xxxo", 2),
    ChartEntry(16, "h|xxx|xxoo", 2),
    ChartEntry(17, "h|xxx|xoxx", 2),
    ChartEntry(19, "h|xxx|oooo", 2),
    ChartEntry(21, "h|xxo|oooo", 2),
)
_HOLE_NAMES = ("T", "L1", "L2", "L3", "R1", "R2", "R3", "R4")
_POS = (115.0, 119.1, 135.1, 151.2, 167.3, 199.2, 215.3, 231.6)
_DIA = (3.9, 5.0, 6.9, 5.8, 4.7, 7.4, 6.3, 4.2)
_LENGTH = 289.4
_HEAD = 71.1
_R_HEAD = 7.2
_R_FOOT = 5.8


def recorder_tonic_midi(key: str = "C", octave: int | None = None) -> int:
    """Lowest note: C5 for the soprano in C, F4 for the alto in F."""
    if octave is None:
        octave = 4 if pitch_class(key) >= 5 else _BASE_OCTAVE
    return tonic_midi(key, _BASE_OCTAVE, octave)


def recorder_chart(key: str = "C", octave: int | None = None) -> FingeringChart:
    """Baroque-style chart: 10 notes in the first register, 6 in the second (thumb at 0.5)."""
    return transposed_chart(_ENTRIES, recorder_tonic_midi(key, octave), key)


def recorder(key: str = "C", octave: int | None = None) -> Instrument:
    """Rule-of-thumb 7+1 hole recorder in ``key`` (C: soprano, F: alto)."""
    tonic = recorder_tonic_midi(key, octave)
    s = wavelength_scale(_REF_MIDI, tonic)
    rs = s  # full geometric similarity: keeps the tuning of the C reference
    holes = [
        ToneHole(
            name=n,
            position=mm(p) * s,
            diameter=mm(d) * rs,
            azimuth=3.141592653589793 if n == "T" else 0.0,
        )
        for n, p, d in zip(_HOLE_NAMES, _POS, _DIA, strict=True)
    ]
    return Instrument(
        name=f"{key} recorder",
        family="recorder",
        bore=Bore(
            segments=[
                Cylinder(length=mm(_HEAD) * s, radius=mm(_R_HEAD) * rs),
                Cone(
                    length=mm(_LENGTH - _HEAD) * s,
                    r_in=mm(_R_HEAD) * rs,
                    r_out=mm(_R_FOOT) * rs,
                ),
            ]
        ),
        holes=holes,
        excitation=Fipple(
            window_length=mm(6.0) * rs,
            window_width=mm(8.0) * rs,
            windway_height=mm(1.0) * rs,
            windway_width=mm(8.0) * rs,
            windway_length=mm(28.0) * rs,
        ),
        fingerings=recorder_chart(key, octave),
        body=Body(wall_thickness=mm(3.0) * rs, head_length=mm(35.0) * rs),
    )


def recorder_targets(key: str = "C", octave: int | None = None) -> TargetSpec:
    return targets_for(recorder_chart(key, octave), key)


def recorder_project(key: str = "C", octave: int | None = None) -> Project:
    return project_for(
        recorder(key, octave),
        recorder_targets(key, octave),
        "Rule-of-thumb baroque-style recorder preset (not optimised, not validated).",
    )
