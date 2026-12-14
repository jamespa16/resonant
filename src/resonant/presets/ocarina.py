"""Ocarina-like vessel flute preset, modelled as a Helmholtz resonator.

The 1D transfer-matrix model does NOT apply to a vessel flute (the cavity is small compared to
the wavelength), so this family is evaluated with :mod:`resonant.acoustics.helmholtz`
(``f = c / 2 pi * sqrt(G_total / V)``), not with ``playing_frequencies``.

To fit the shared project / CAD pipeline the vessel is stored as an ordinary
:class:`~resonant.geometry.Instrument` PROXY:

* a cylinder (``bore``) whose volume equals the cavity volume; the real shape of an ocarina is
  an egg or a pendant, the proxy is a plain "sausage" so the CAD solid is printable but not
  pretty;
* a :class:`~resonant.geometry.Fipple` whose ``window_length x window_width`` is the sound
  window (area and wall thickness are what the model uses; the windway is not modelled);
* six finger holes of different diameters (``azimuth`` alternates so they do not overlap on the
  small cylinder).

:func:`vessel_from_instrument` extracts the lumped parameters from the proxy and
:func:`ocarina_frequencies` evaluates them. The six hole conductances are solved in closed
form so that opening the holes one after the other (from the foot upwards) plays the major
scale from the tonic; mutual hole interaction is ignored, so a real ocarina would need tuning
after printing. The key sets the tonic (default C5; the cavity volume scales as ``1/f^2`` with a
fixed window).
"""

from __future__ import annotations

import itertools
import math
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from resonant.acoustics.helmholtz import (
    Openings,
    circular_openings,
    conductance,
    diameter_for_conductance,
    vessel_frequencies,
)
from resonant.geometry import (
    Body,
    Bore,
    Cylinder,
    Fingering,
    FingeringChart,
    Fipple,
    Instrument,
    ToneHole,
    fingering_matrix,
    to_params,
)
from resonant.physics.air import AirProperties, air_properties
from resonant.pitch import SCALES, equal_frequency, midi_to_note, uses_flats
from resonant.presets.common import project_for, targets_for, tonic_midi
from resonant.project import Project
from resonant.targets import TargetSpec, target_frequencies
from resonant.units import mm

_BASE_OCTAVE = 5
_WALL = mm(3.0)
_WINDOW_LENGTH = mm(12.0)
_WINDOW_WIDTH = mm(10.0)
_BORE_RADIUS = mm(16.0)
_N_HOLES = 6


class Vessel(NamedTuple):
    """Lumped vessel-flute parameters extracted from an :class:`Instrument`."""

    volume: float
    window: Openings
    holes: Openings
    fingerings: Array


def ocarina_tonic_midi(key: str = "C", octave: int | None = None) -> int:
    """Lowest note: C5 for the C ocarina."""
    return tonic_midi(key, _BASE_OCTAVE, octave)


def ocarina_chart(key: str = "C", octave: int | None = None) -> FingeringChart:
    """Major scale (7 notes) by opening the six holes one after another from the foot."""
    tonic = ocarina_tonic_midi(key, octave)
    flats = uses_flats(key)
    out = []
    for k, step in enumerate(SCALES["major"]):
        # holes are sorted from the mouth; open the last k of them (lowest first)
        pattern = "x" * (_N_HOLES - k) + "o" * k
        out.append(
            Fingering(
                note=midi_to_note(tonic + step, flats=flats), pattern=f"{pattern[:3]}|{pattern[3:]}"
            )
        )
    return FingeringChart(fingerings=out)


def ocarina(key: str = "C", octave: int | None = None) -> Instrument:
    """Rule-of-thumb 6-hole vessel flute (proxy instrument, see the module docstring)."""
    tonic = ocarina_tonic_midi(key, octave)
    air = air_properties()
    c = float(air.c)
    window = circular_openings(
        2.0 * math.sqrt(_WINDOW_LENGTH * _WINDOW_WIDTH / math.pi), _WALL
    )  # equal-area circle
    g_w = float(conductance(window))
    f0 = equal_frequency(tonic)
    volume = g_w / (2.0 * math.pi * f0 / c) ** 2
    ratios = [2.0 ** (step / 12.0) for step in SCALES["major"]]
    g_open = [g_w * (b**2 - a**2) for a, b in itertools.pairwise(ratios)]
    diameters = [float(diameter_for_conductance(g, _WALL)) for g in g_open]
    length = volume / (math.pi * _BORE_RADIUS**2)
    # holes sorted from the mouth; the lowest-pitch step (first opened = last hole) is the
    # smallest conductance step... open order is foot-first, so hole index H-1-k is step k
    diameters_by_position = diameters[::-1]
    pos = [length * (0.2 + 0.7 * i / (_N_HOLES - 1)) for i in range(_N_HOLES)]
    holes = [
        ToneHole(
            name=f"H{i + 1}",
            position=p,
            diameter=d,
            azimuth=0.0 if i % 2 == 0 else math.pi / 3.0,
        )
        for i, (p, d) in enumerate(zip(pos, diameters_by_position, strict=True))
    ]
    return Instrument(
        name=f"{key} ocarina",
        family="ocarina",
        bore=Bore(segments=[Cylinder(length=length, radius=_BORE_RADIUS)]),
        holes=holes,
        excitation=Fipple(
            window_length=_WINDOW_LENGTH,
            window_width=_WINDOW_WIDTH,
            windway_height=mm(1.0),
            windway_width=mm(10.0),
            windway_length=mm(20.0),
        ),
        fingerings=ocarina_chart(key, octave),
        body=Body(wall_thickness=_WALL, head_length=mm(20.0)),
    )


def vessel_from_instrument(instrument: Instrument) -> Vessel:
    """Extract ``(volume, window, holes, fingerings)`` from a proxy instrument."""
    if not isinstance(instrument.excitation, Fipple):
        raise ValueError("a vessel flute proxy needs a Fipple excitation (the sound window)")
    volume = sum(
        math.pi * f.length / 3.0 * (f.r0**2 + f.r0 * f.r1 + f.r1**2)
        for f in instrument.bore.to_frusta()
    )
    exc = instrument.excitation
    d_eq = 2.0 * math.sqrt(exc.window_length * exc.window_width / math.pi)
    window = circular_openings(d_eq, instrument.body.wall_thickness)
    holes = circular_openings(
        jnp.asarray([h.diameter for h in instrument.holes]),
        jnp.asarray(instrument.chimney_heights()),
    )
    _, spec = to_params(instrument)
    return Vessel(float(volume), window, holes, jnp.asarray(fingering_matrix(spec)))


def ocarina_frequencies(instrument: Instrument, air: AirProperties | None = None) -> Array:
    """Helmholtz playing frequency of every chart fingering of a vessel-flute proxy, Hz."""
    v = vessel_from_instrument(instrument)
    return vessel_frequencies(v.volume, v.window, v.holes, v.fingerings, air or air_properties())


def ocarina_errors_cents(
    instrument: Instrument, targets: TargetSpec | None = None
) -> dict[str, float]:
    """Predicted minus target pitch in cents for each chart note (Helmholtz model)."""
    f = np.asarray(ocarina_frequencies(instrument))
    tgt = target_frequencies(targets or targets_for(instrument.fingerings, "C"))
    return {
        fg.note: float(1200.0 * np.log2(f[i] / tgt[fg.note]))
        for i, fg in enumerate(instrument.fingerings.fingerings)
    }


def ocarina_targets(key: str = "C", octave: int | None = None) -> TargetSpec:
    return targets_for(ocarina_chart(key, octave), key)


def ocarina_project(key: str = "C", octave: int | None = None) -> Project:
    project = project_for(
        ocarina(key, octave),
        ocarina_targets(key, octave),
        "Vessel flute (ocarina-like): Helmholtz lumped model, NOT the 1D TMM; the bore is a "
        "volume-equivalent proxy. Not validated.",
    )
    project.metadata.tags = ["vessel", "helmholtz"]
    return project
