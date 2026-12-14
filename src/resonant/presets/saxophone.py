"""Saxophone-like preset: conical bore, single reed, keyed holes. A TOY, not a saxophone.

Modelling choices (rule of thumb, NOT validated; the reed numbers are APPROXIMATE):

* bore: a single cone from 12 mm diameter at the mouthpiece joint (``x = 0``) to a 56 mm bell
  ("soprano-sax-like" proportions), truncated at the apex; the missing cone
  tip is replaced by the mouthpiece: ``mouthpiece_volume`` is set to the volume of the
  truncated apex cone, the classic saxophone design rule. The model lumps that volume as a
  cylinder of the joint radius (see :mod:`resonant.acoustics.resonances`), which is a poor
  stand-in for the real cone at high frequencies;
* holes: an octave vent (small, near the neck) plus six large keyed holes (``kind="keyed"``
  with a 4 mm ``pad_height``) in one row; a real saxophone has about 20 keys and long chimneys;
* chart: the major scale from the lowest note (all holes closed) in the first register
  (octave vent closed) and the same fingerings an octave higher with the vent open. For a
  cone with a reed the load impedance has maxima at ALL harmonics (closed-open cone behaves
  like an open pipe of the full cone length), so resonance 2 is the octave.

Dimensions were produced for the reference instrument with lowest note B-flat 3 by a
least-squares fit to the equal-tempered targets, rounded to 0.1 mm. Other keys scale the air
column beyond the mouthpiece with the wavelength. Build the CAD solid with
``socket="soprano_sax"``.
"""

from __future__ import annotations

import math

from resonant.geometry import (
    Body,
    Bore,
    Cone,
    FingeringChart,
    Instrument,
    SingleReed,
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

_REF_MIDI = 58  # Bb3
_BASE_OCTAVE = 4
_R_JOINT = 6.0
_R_BELL = 28.0
_LENGTH = 549.0
_APEX = _R_JOINT * _LENGTH / (_R_BELL - _R_JOINT)  # mm from the virtual apex to x = 0
_MOUTHPIECE_VOLUME = math.pi / 3.0 * mm(_R_JOINT) ** 2 * mm(_APEX)  # missing cone tip, m^3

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
_POS = (48.6, 163.3, 215.7, 270.0, 336.6, 365.1, 427.4)
_DIA = (3.3, 11.9, 17.1, 21.2, 23.8, 25.5, 25.9)


def sax_tonic_midi(key: str = "Bb", octave: int | None = None) -> int:
    """Lowest note: B-flat 3 for the B-flat toy."""
    return tonic_midi(key, _BASE_OCTAVE, octave)


def sax_chart(key: str = "Bb", octave: int | None = None) -> FingeringChart:
    return transposed_chart(_ENTRIES, sax_tonic_midi(key, octave), key)


def saxophone(key: str = "Bb", octave: int | None = None) -> Instrument:
    """Toy conical single-reed instrument in ``key`` (lowest note = tonic)."""
    tonic = sax_tonic_midi(key, octave)
    s = wavelength_scale(_REF_MIDI, tonic)
    # the mouthpiece (cone tip substitute) stays fixed; the cone beyond x = 0 is scaled about
    # the virtual apex so that the cone angle is preserved
    off = _APEX

    def xs(p: float) -> float:
        return mm(shifted_scale(p, s, off))

    holes = [
        ToneHole(
            name=n,
            position=xs(p),
            diameter=mm(d),
            kind="keyed",
            pad_height=mm(4.0) if n != "Oct" else mm(2.0),
        )
        for n, p, d in zip(_HOLE_NAMES, _POS, _DIA, strict=True)
    ]
    total = xs(_LENGTH)
    r_bell = mm(_R_JOINT) + (mm(_R_BELL) - mm(_R_JOINT)) * total / mm(_LENGTH)
    return Instrument(
        name=f"{key} sax (toy)",
        family="saxophone",
        bore=Bore(segments=[Cone(length=total, r_in=mm(_R_JOINT), r_out=r_bell)]),
        holes=holes,
        excitation=SingleReed(mouthpiece_volume=_MOUTHPIECE_VOLUME),
        fingerings=sax_chart(key, octave),
        body=Body(wall_thickness=mm(2.0), head_length=mm(35.0)),
    )


def sax_targets(key: str = "Bb", octave: int | None = None) -> TargetSpec:
    return targets_for(sax_chart(key, octave), key)


def sax_project(key: str = "Bb", octave: int | None = None) -> Project:
    return project_for(
        saxophone(key, octave),
        sax_targets(key, octave),
        "Toy conical single-reed preset (not a saxophone); approximate reed numbers, not "
        "validated. Export with socket='soprano_sax'.",
    )
