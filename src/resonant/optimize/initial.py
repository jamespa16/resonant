"""Rule-of-thumb initial designs from the targets alone.

For a fipple whistle (the only family generated automatically so far):

* bore radius scales like the D-whistle reference (6.25 mm at D5) with ``sqrt`` of the
  wavelength; hole diameters are about half the bore diameter, clipped to the ergonomic range;
* bore length from the lowest note as an open-open pipe, ``L = c / (2 f0) - dw - 0.61 a``, with
  ``dw = K_WINDOW * a`` the window (fipple) end correction (``K_WINDOW`` calibrated once against
  the forward model) and ``0.61 a`` the unflanged foot correction;
* hole positions from the foot upward: opening hole ``j`` must make the effective length
  ``c / (2 f_k) - dw``; the open hole shortens the pipe to ``x + dL`` with the classic
  low-frequency shunt estimate ``dL = 1 / ((b/a)^2 / t_e + 1 / g)`` (``b`` hole radius, ``t_e``
  chimney plus ~1.5 b of end corrections, ``g`` the pipe length down to the next open hole).

The result is typically within a few tens of cents; the optimizer does the rest.
"""

from __future__ import annotations

import math

from resonant.geometry import Body, Bore, Cylinder, Fipple, Instrument, ToneHole
from resonant.geometry.fingering import FingeringChart
from resonant.optimize.fingerings import chart_for_notes, default_hole_names, open_hole_chart
from resonant.physics.air import PhysicalConditions
from resonant.pitch import equal_frequency, midi_to_note, pitch_class, uses_flats
from resonant.targets import TargetSpec, target_frequencies
from resonant.units import mm

__all__ = [
    "K_WINDOW",
    "design_project",
    "initial_design",
    "whistle_tonic",
]

#: Fipple window end correction in bore radii (calibrated against the forward model).
K_WINDOW = 3.4
_REF_FREQ = equal_frequency(74)  # D5
_REF_RADIUS = mm(6.25)
_FOOT = 0.6133


def whistle_tonic(key: str, octave: int | None = None) -> str:
    """Lowest note of a soprano whistle in ``key``: between G#4 and G5 by default."""
    pc = pitch_class(key)
    if octave is None:
        octave = 5 if pc <= 7 else 4
    return midi_to_note((octave + 1) * 12 + pc, flats=uses_flats(key))


def initial_design(
    targets: TargetSpec,
    *,
    family: str = "whistle",
    n_holes: int | None = None,
    chart: FingeringChart | None = None,
    conditions: PhysicalConditions | None = None,
    name: str | None = None,
) -> Instrument:
    """Rule-of-thumb instrument meeting ``targets`` approximately (see module docstring).

    Args:
        targets: target notes (their first-register notes define the holes) and ergonomics.
        family: only ``"whistle"`` (fipple, cylindrical bore) is supported.
        n_holes: number of finger holes (default: first-register notes - 1).
        chart: fingering chart (default :func:`chart_for_notes` of the target notes).
        conditions: air conditions (speed of sound).
        name: instrument name.
    """
    if family != "whistle":
        raise ValueError(f"no rule-of-thumb initial design for family {family!r} yet")
    freqs = target_frequencies(targets)
    if chart is None:
        chart = chart_for_notes(list(freqs), n_holes)
    n = len(chart.fingerings[0].open_fractions()) if chart.fingerings else 0
    first = sorted(
        (f for f in chart.fingerings if f.resonance == 1 and f.note in freqs),
        key=lambda f: sum(f.open_fractions()),
    )
    if not first:
        raise ValueError("the chart has no first-register note with a target")
    c = float((conditions or PhysicalConditions()).air().c)
    f0 = freqs[first[0].note]
    scale = _REF_FREQ / f0
    a = _REF_RADIUS * math.sqrt(scale)
    d_max = targets.ergonomics.resolved().max_hole_diameter
    d_min = targets.ergonomics.min_hole_diameter
    d = min(max(1.04 * a, d_min * 1.2), 0.9 * d_max)
    b = d / 2.0
    wall = mm(3.0)
    dw = K_WINDOW * a
    length = c / (2.0 * f0) - dw - _FOOT * a
    t_e = wall + 1.5 * b
    # Hole positions, from the foot upward: first-register fingerings sorted by open count.
    positions = [0.0] * n
    downstream = length + _FOOT * a  # effective position of the next open "end"
    prev_open: set[int] = set()
    for fing in first[1:]:
        fr = fing.open_fractions()
        opened = [j for j in range(n) if fr[j] > 0.5 and j not in prev_open]
        if not opened:
            continue
        target_len = c / (2.0 * freqs[fing.note]) - dw
        lo, hi = 0.05 * length, downstream - 1e-4
        for _ in range(80):
            x = 0.5 * (lo + hi)
            g = max(downstream - x, 1e-4)
            dl = 1.0 / ((b / a) ** 2 / t_e + 1.0 / g)
            if x + dl > target_len:
                hi = x
            else:
                lo = x
        x = 0.5 * (lo + hi)
        for k in opened:
            positions[k] = x
        downstream = x
        prev_open |= set(opened)
    # holes never opened by the chart: spread them evenly above the highest one
    placed = sorted(p for p in positions if p > 0)
    top = placed[0] if placed else 0.6 * length
    for k in range(n):
        if positions[k] <= 0:
            positions[k] = top * (0.5 + 0.4 * k / max(n, 1))
    positions = _enforce_order(positions, length, b)
    names = default_hole_names(n)
    holes = [ToneHole(name=names[k], position=positions[k], diameter=d) for k in range(n)]
    rs = math.sqrt(scale)
    tonic = first[0].note
    return Instrument(
        name=name or f"{tonic.rstrip('-0123456789')} whistle",
        family="whistle",
        bore=Bore(segments=[Cylinder(length=length, radius=a)]),
        holes=holes,
        excitation=Fipple(
            window_length=mm(5.0) * rs,
            window_width=mm(8.0) * rs,
            windway_height=mm(1.2) * rs,
            windway_width=mm(8.0) * rs,
            windway_length=mm(30.0) * rs,
        ),
        fingerings=chart,
        body=Body(wall_thickness=wall, head_length=mm(30.0) * rs),
    )


def _enforce_order(xs: list[float], length: float, b: float) -> list[float]:
    """Make positions strictly increasing with at least ``2 b + 1 mm`` spacing, inside the bore."""
    out = list(xs)
    gap = 2 * b + mm(1.0)
    for k in range(len(out) - 2, -1, -1):
        out[k] = min(out[k], out[k + 1] - gap)
    out = [min(max(x, 0.1 * length), length - b - mm(2.0)) for x in out]
    for k in range(1, len(out)):
        out[k] = max(out[k], out[k - 1] + 1e-4)
    return out


def design_project(
    family: str = "whistle",
    key: str = "D",
    *,
    n_holes: int = 6,
    octave: int | None = None,
    scale: str = "major",
    targets: TargetSpec | None = None,
) -> tuple[TargetSpec, Instrument]:
    """Targets and rule-of-thumb instrument for ``resonant design`` (no optimisation yet).

    Returns ``(targets, instrument)``; targets are equal temperament, A4 = 440 Hz, ±5 cents,
    covering two registers of the default open-hole chart.
    """
    if family != "whistle":
        raise ValueError(f"unsupported family {family!r} (only 'whistle')")
    tonic = whistle_tonic(key, octave)
    chart = open_hole_chart(tonic, n_holes, scale=scale)
    if targets is None:
        targets = TargetSpec(tonic=key, notes=chart.note_names)
    return targets, initial_design(targets, family=family, chart=chart)
