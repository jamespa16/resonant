"""Oboe-like preset: conical bore, double reed on a staple. EXPERIMENTAL; the hardest to model.

Modelling choices (rule of thumb, NOT validated; EXPERIMENTAL):

* excitation :class:`~resonant.geometry.DoubleReed`: a 47 mm staple that continues the bore cone
  (tip radius ~1.6 mm) with a lumped reed cavity set to the volume of the missing cone tip,
  plus reed compliance. All reed numbers are the library defaults, i.e. APPROXIMATE and
  uncalibrated. The tip opening, volume and damping of a double reed are far from well
  known, and real oboes are played with a strongly variable embouchure that changes the
  pitch by tens of cents;
* bore: a single narrow cone from 4.4 mm diameter at the staple joint to 19.7 mm at the foot (no
  bell flare modelled), truncated at the apex;
* holes: an octave vent (small, near the top) plus six open finger holes in one row; a real
  oboe has about 20 keys, double holes and tuned bore contours;
* chart: the major scale from the lowest note (all holes closed), then the same fingerings
  one octave higher with the vent open (resonance 2 = second impedance peak = octave, since a
  cone with a reed supports all harmonics).

Dimensions were produced for the reference instrument with lowest note C4 by a least-squares
fit to the equal-tempered targets, rounded to 0.1 mm. Other keys scale the air column beyond
the staple with the wavelength. Build the CAD solid with ``socket="oboe_staple"``.
"""

from __future__ import annotations

import math

from resonant.geometry import (
    Body,
    Bore,
    Cone,
    DoubleReed,
    FingeringChart,
    Instrument,
    ToneHole,
)
from resonant.presets.common import (
    ChartEntry,
    project_for,
    shifted_scale,
    targets_for,
    tonic_midi,
    transposed_chart,
    wavelength_scale,
)
from resonant.project import Project
from resonant.targets import TargetSpec
from resonant.units import mm

_REF_MIDI = 60  # C4
_BASE_OCTAVE = 4
_R_JOINT = 2.2
_R_BELL = 9.83
_LENGTH = 491.6
_APEX = _R_JOINT * _LENGTH / (_R_BELL - _R_JOINT)  # mm from the virtual apex to x = 0
_STAPLE = 47.0  # mm
# the staple continues the bore cone; the reed cavity replaces the missing tip of the cone
_R_TIP = _R_JOINT * (1.0 - _STAPLE / _APEX)
_REED_VOLUME = math.pi / 3.0 * mm(_R_TIP) ** 2 * mm(_APEX - _STAPLE)

_BASE = (
    (0, "xxx|xxx"),
    (2, "xxx|xxo"),
    (4, "xxx|xoo"),
    (5, "xxx|ooo"),
    (7, "xxo|ooo"),
    (9, "xoo|ooo"),
    (11, "ooo|ooo"),
)
_ENTRIES = tuple(ChartEntry(o, f"x|{p}") for o, p in _BASE) + tuple(
    ChartEntry(o + 12, f"o|{p}", 2) for o, p in _BASE
)
_HOLE_NAMES = ("Oct", "L1", "L2", "L3", "R1", "R2", "R3")
_POS = (66.5, 132.7, 186.9, 240.6, 297.7, 323.8, 387.6)
_DIA = (1.3, 3.1, 4.5, 6.6, 7.7, 8.0, 8.0)


def oboe_tonic_midi(key: str = "C", octave: int | None = None) -> int:
    """Lowest note: C4 for the C oboe."""
    return tonic_midi(key, _BASE_OCTAVE, octave)


def oboe_chart(key: str = "C", octave: int | None = None) -> FingeringChart:
    return transposed_chart(_ENTRIES, oboe_tonic_midi(key, octave), key)


def oboe(key: str = "C", octave: int | None = None) -> Instrument:
    """Conical single-reed instrument in ``key`` (lowest note = tonic)."""
    tonic = oboe_tonic_midi(key, octave)
    s = wavelength_scale(_REF_MIDI, tonic)
    # the staple stays fixed; the cone beyond x = 0 is scaled about the virtual apex
    off = _APEX

    def xs(p: float) -> float:
        return mm(shifted_scale(p, s, off))

    holes = [
        ToneHole(
            name=n,
            position=xs(p),
            diameter=mm(d),
        )
        for n, p, d in zip(_HOLE_NAMES, _POS, _DIA, strict=True)
    ]
    total = xs(_LENGTH)
    r_bell = mm(_R_JOINT) + (mm(_R_BELL) - mm(_R_JOINT)) * total / mm(_LENGTH)
    return Instrument(
        name=f"{key} oboe (experimental)",
        family="oboe",
        bore=Bore(segments=[Cone(length=total, r_in=mm(_R_JOINT), r_out=r_bell)]),
        holes=holes,
        excitation=DoubleReed(
            staple_length=mm(_STAPLE),
            staple_tip_radius=mm(_R_TIP),
            reed_volume=_REED_VOLUME,
        ),
        fingerings=oboe_chart(key, octave),
        body=Body(wall_thickness=mm(2.0), head_length=mm(35.0)),
    )


def oboe_targets(key: str = "C", octave: int | None = None) -> TargetSpec:
    return targets_for(oboe_chart(key, octave), key)


def oboe_project(key: str = "C", octave: int | None = None) -> Project:
    return project_for(
        oboe(key, octave),
        oboe_targets(key, octave),
        "EXPERIMENTAL conical double-reed (oboe-like) preset; uncalibrated reed numbers, "
        "not validated. Export with the oboe_staple socket.",
    )
