"""Clarinet / chalumeau presets: cylindrical bore, single reed, register hole.

Modelling choices (rule of thumb, NOT validated; all reed numbers are APPROXIMATE):

* excitation :class:`~resonant.geometry.SingleReed` with a lumped mouthpiece cavity of
  ``mouthpiece_volume`` = 1.0e-5 m^3 (about 10 cm^3). That is the order of magnitude of the
  *equivalent* volume of a standard B-flat clarinet mouthpiece plus barrel (the volume that the
  missing cylinder length would have; real values depend on the mouthpiece and must be measured).
  The reed parameters are the library defaults. The 3D body carries a socket for a commercial
  mouthpiece: build it with ``resonant.cad.build_solid(inst, socket="clarinet_bb")``;
* bore: cylinder of 14.8 mm diameter with a 45 mm flare at the bell (to 24 mm);
* one small register hole on the thumb side (azimuth pi) near the upper end and 6 finger
  holes (3 + 3);
* chart: the major scale from the lowest note (all holes closed) with the register hole
  closed: resonance 1 ("chalumeau" register). With the register hole open the instrument sounds
  its *clarion* register, resonance 2.

Resonance indexing for reeds. ``playing_frequencies`` counts the upward zero crossings of the
phase of ``1/Z_load`` (maxima of the load impedance). A reed on a cylinder ("closed-open
pipe") has impedance peaks at odd harmonics only, so resonance 1 is the fundamental and
resonance 2 is the second *peak*, i.e. the third harmonic (a twelfth above): there is no
index for the missing second harmonic. The clarion chart entries therefore sit 19 semitones
above the corresponding chalumeau notes. A 6-hole instrument has no throat keys, so there is a
gap between the top chalumeau note and the bottom clarion note (as on a real clarinet without
its throat tones).

Dimensions were produced for the reference instrument with lowest note C3 by a least-squares
fit to the equal-tempered targets, rounded to 0.1 mm. For other keys the air column beyond the
mouthpiece is scaled with the wavelength while the mouthpiece (volume, bore radius at the
joint) stays fixed, since it is a commercial part.
"""

from __future__ import annotations

import math

from resonant.geometry import (
    Body,
    Bore,
    Cone,
    Cylinder,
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

_REF_MIDI = 48  # C3
_BASE_OCTAVE = 3
_MOUTHPIECE_VOLUME = 1.0e-5
_R_BORE = 7.4
_MOUTHPIECE_LENGTH = _MOUTHPIECE_VOLUME / (math.pi * mm(_R_BORE) ** 2) * 1e3  # mm, ~58

_BASE = (
    (0, "xxx|xxx"),
    (2, "xxx|xxo"),
    (4, "xxx|xoo"),
    (5, "xxx|ooo"),
    (7, "xxo|ooo"),
    (9, "xoo|ooo"),
    (11, "ooo|ooo"),
)
#: Register hole first (thumb side), then three left-hand and three right-hand finger holes.
_ENTRIES = tuple(ChartEntry(o, f"x|{p}") for o, p in _BASE) + tuple(
    ChartEntry(o + 19, f"o|{p}", 2) for o, p in _BASE
)
_HOLE_NAMES = ("Reg", "L1", "L2", "L3", "R1", "R2", "R3")
_POS = (116.3, 230.7, 269.4, 315.9, 397.4, 412.6, 481.5)
_DIA = (2.5, 5.5, 5.3, 5.5, 9.5, 7.8, 9.5)
_LENGTH = 590.0
_FLARE = 45.0
_R_BELL = 12.0


def clarinet_tonic_midi(key: str = "C", octave: int | None = None) -> int:
    """Lowest sounding note: C3 for the C instrument, B-flat 2 for B-flat."""
    return tonic_midi(key, _BASE_OCTAVE, octave)


def clarinet_chart(key: str = "C", octave: int | None = None) -> FingeringChart:
    """Major scale in the chalumeau register plus the same fingerings with the register hole
    open (clarion, resonance 2 = third harmonic)."""
    return transposed_chart(_ENTRIES, clarinet_tonic_midi(key, octave), key)


def clarinet(key: str = "C", octave: int | None = None) -> Instrument:
    """Rule-of-thumb simple clarinet / chalumeau in ``key`` (lowest note = tonic)."""
    tonic = clarinet_tonic_midi(key, octave)
    s = wavelength_scale(_REF_MIDI, tonic)

    def xs(p: float) -> float:
        return mm(shifted_scale(p, s, _MOUTHPIECE_LENGTH))

    holes = [
        ToneHole(
            name=n,
            position=xs(p),
            diameter=mm(d),
            azimuth=math.pi if n == "Reg" else 0.0,
        )
        for n, p, d in zip(_HOLE_NAMES, _POS, _DIA, strict=True)
    ]
    total = xs(_LENGTH)
    return Instrument(
        name=f"{key} clarinet",
        family="clarinet",
        bore=Bore(
            segments=[
                Cylinder(length=total - mm(_FLARE), radius=mm(_R_BORE)),
                Cone(length=mm(_FLARE), r_in=mm(_R_BORE), r_out=mm(_R_BELL)),
            ]
        ),
        holes=holes,
        excitation=SingleReed(mouthpiece_volume=_MOUTHPIECE_VOLUME),
        fingerings=clarinet_chart(key, octave),
        body=Body(wall_thickness=mm(3.5), head_length=mm(35.0)),
    )


def clarinet_targets(key: str = "C", octave: int | None = None) -> TargetSpec:
    return targets_for(clarinet_chart(key, octave), key)


def clarinet_project(key: str = "C", octave: int | None = None) -> Project:
    return project_for(
        clarinet(key, octave),
        clarinet_targets(key, octave),
        "Rule-of-thumb clarinet/chalumeau preset; approximate reed numbers, not validated. "
        "Export with socket='clarinet_bb' for a commercial mouthpiece.",
    )
