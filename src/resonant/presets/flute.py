"""Simple-system keyless transverse flute presets (6 finger holes, e.g. a D flute or fife).

Modelling choices (rule of thumb, not an optimised or validated design):

* excitation :class:`~resonant.geometry.AirJet`: embouchure hole with a riser and a stopper
  (cork) ``cork_distance`` upstream of the hole centre, which is ``x = 0``;
* bore: an almost cylindrical tube that tapers by about 5 % towards the foot (a "slightly
  conical" wooden-flute bore, modelled exactly as a cone);
* 6 finger holes on the front (azimuth 0), no keys;
* chart: the D major scale in the first register (D4-C#5), repeated in the second register
  with the same fingerings (resonance 2).

Dimensions were produced for the reference D flute (lowest note D4) by a least-squares fit to
the equal-tempered targets, rounded to 0.1 mm, and scale for other keys by geometric
similarity. The jet model is crude (no blowing-pressure dependence); real players adjust the
pitch by lip position by tens of cents.
"""

from __future__ import annotations

from resonant.geometry import (
    AirJet,
    Body,
    Bore,
    Cone,
    FingeringChart,
    Instrument,
    ToneHole,
)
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

_REF_MIDI = 62  # D4
_BASE_OCTAVE = 4

_ENTRIES = (
    ChartEntry(0, "xxx|xxx"),
    ChartEntry(2, "xxx|xxo"),
    ChartEntry(4, "xxx|xoo"),
    ChartEntry(5, "xxx|ooo"),
    ChartEntry(7, "xxo|ooo"),
    ChartEntry(9, "xoo|ooo"),
    ChartEntry(11, "ooo|ooo"),
    ChartEntry(12, "xxx|xxx", 2),
    ChartEntry(14, "xxx|xxo", 2),
    ChartEntry(16, "xxx|xoo", 2),
    ChartEntry(17, "xxx|ooo", 2),
    ChartEntry(19, "xxo|ooo", 2),
    ChartEntry(21, "xoo|ooo", 2),
    ChartEntry(23, "ooo|ooo", 2),
)
_HOLE_NAMES = ("L1", "L2", "L3", "R1", "R2", "R3")
_POS = (237.5, 274.6, 316.0, 367.2, 388.2, 443.5)
_DIA = (10.0, 10.0, 10.0, 10.0, 10.0, 10.0)
_LENGTH = 524.3
_R_HEAD = 9.6
_R_FOOT = 9.1


def flute_tonic_midi(key: str = "D", octave: int | None = None) -> int:
    """Lowest note: D4 for the D flute."""
    return tonic_midi(key, _BASE_OCTAVE, octave)


def flute_chart(key: str = "D", octave: int | None = None) -> FingeringChart:
    return transposed_chart(_ENTRIES, flute_tonic_midi(key, octave), key)


def flute(key: str = "D", octave: int | None = None) -> Instrument:
    """Rule-of-thumb keyless 6-hole transverse flute in ``key``."""
    tonic = flute_tonic_midi(key, octave)
    s = wavelength_scale(_REF_MIDI, tonic)
    holes = [
        ToneHole(name=n, position=mm(p) * s, diameter=mm(d) * s)
        for n, p, d in zip(_HOLE_NAMES, _POS, _DIA, strict=True)
    ]
    return Instrument(
        name=f"{key} flute",
        family="flute",
        bore=Bore(
            segments=[Cone(length=mm(_LENGTH) * s, r_in=mm(_R_HEAD) * s, r_out=mm(_R_FOOT) * s)]
        ),
        holes=holes,
        excitation=AirJet(
            hole_length=mm(12.0) * s,
            hole_width=mm(10.0) * s,
            riser_height=mm(5.0) * s,
            cork_distance=mm(17.0) * s,
            jet_length=mm(7.0) * s,
            lip_coverage=0.25,
        ),
        fingerings=flute_chart(key, octave),
        body=Body(wall_thickness=mm(3.0) * s, head_length=mm(25.0) * s),
    )


def flute_targets(key: str = "D", octave: int | None = None) -> TargetSpec:
    return targets_for(flute_chart(key, octave), key)


def flute_project(key: str = "D", octave: int | None = None) -> Project:
    return project_for(
        flute(key, octave),
        flute_targets(key, octave),
        "Rule-of-thumb keyless transverse flute preset (not optimised, not validated).",
    )
