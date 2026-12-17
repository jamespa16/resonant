"""Fipple voicing: the proportions that make a duct flute speak, and its blowing pressure.

Tuning only needs the window's *acoustic* size (its end correction). Whether the instrument
*speaks* depends on the jet: the flue (windway exit) launches a jet of thickness ``h`` across a
window of length ``W`` onto the labium edge. This module collects the rules used by the
optimizer (:mod:`resonant.optimize`), the CAD checks and the head generator.

Jet-velocity (Strouhal) criterion
    A disturbance on the jet travels at ``c_ph ≈ 0.4 U_j`` (Coltman 1976; Fletcher & Rossing
    1998, §16.3), so it reaches the labium after ``tau = W / (0.4 U_j)``. The jet drives the
    pipe best when ``omega tau`` is about ``pi`` (half a period: the same convention as the
    time-domain model :mod:`resonant.synth.jet`). For a note at ``f`` that gives the jet
    velocity and the blowing pressure (Bernoulli)::

        U_j = 2 pi f W / (0.4 pi) = 5 f W,        p = rho U_j^2 / 2

    so ``W`` sets the blowing pressure of every note. Too long a window makes the top notes
    need more pressure than a player can give; too short makes the bottom notes need so little
    that the jet is weak and breathy. These are order-of-magnitude figures: the optimum phase
    moves with jet profile and edge offset, and the model is not calibrated against
    measurements.

Proportion rules (duct-flute making practice; Fletcher & Rossing 1998, §16.3: ``W/h ≈ 4``)
    * window length / flue height ``W/h`` in :data:`WINDOW_TO_FLUE` (jet amplification across
      the window; too short a window gives a weak, breathy sound, too long an unstable one);
    * window width / bore diameter in :data:`WINDOW_TO_BORE` (wide enough to drive the bore,
      narrow enough that the window opens into the bore over its full width);
    * the windway sits in the wall above the bore and needs a printable roof
      (:func:`windway_roof`).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from resonant.units import mm

if TYPE_CHECKING:
    from resonant.geometry.excitation import Fipple

__all__ = [
    "BLOWING_PRESSURE",
    "JET_CONVECTION",
    "WINDOW_TO_BORE",
    "WINDOW_TO_FLUE",
    "WINDWAY_FLOOR_CLEARANCE",
    "WINDWAY_INLET_FLARE",
    "blowing_pressure",
    "fipple_warnings",
    "jet_velocity",
    "windway_roof",
]

#: Convection speed of disturbances on the jet as a fraction of the jet velocity.
JET_CONVECTION = 0.4
#: Jet phase ``omega W / c_ph`` at the optimum (rad).
OPTIMAL_JET_PHASE = math.pi
#: Comfortable blowing-pressure band ``(min, max)`` of a duct flute player, Pa.
BLOWING_PRESSURE = (80.0, 2500.0)
#: Window length / flue height: ``(min, typical, max)``.
WINDOW_TO_FLUE = (3.5, 4.2, 5.0)
#: Window width / bore diameter at the window: ``(min, typical, max)``.
WINDOW_TO_BORE = (0.5, 0.65, 0.75)
#: Height of the windway floor above the top of the bore (head generator), m.
WINDWAY_FLOOR_CLEARANCE = mm(0.6)
#: Windway height at the mouth end / at the flue exit (the windway tapers towards the exit).
WINDWAY_INLET_FLARE = 1.5


def jet_velocity(frequency: Any, window_length: Any) -> Any:
    """Jet velocity (m/s) that puts a note at ``frequency`` at the optimal jet phase."""
    return 2.0 * math.pi * frequency * window_length / (JET_CONVECTION * OPTIMAL_JET_PHASE)


def blowing_pressure(frequency: Any, window_length: Any, rho: Any = 1.2) -> Any:
    """Blowing pressure (Pa) for a note at ``frequency``: ``rho U_j^2 / 2``.

    Works on floats, NumPy and JAX arrays alike.
    """
    u = jet_velocity(frequency, window_length)
    return 0.5 * rho * u * u


def windway_roof(
    bore_radius: Any, outer_radius: Any, windway_height: Any, windway_width: Any
) -> Any:
    """Thinnest wall (m) over the windway: at its outer corners, at the mouth end.

    The windway is a rectangular channel whose floor is :data:`WINDWAY_FLOOR_CLEARANCE` above
    the bore and whose height flares to ``WINDWAY_INLET_FLARE x windway_height`` at the mouth
    end (see :mod:`resonant.cad.mouthpiece`). Negative means the corners break through the
    outer surface. Works on floats, NumPy and JAX arrays alike.
    """
    mid = bore_radius + WINDWAY_FLOOR_CLEARANCE + 0.5 * windway_height
    top = mid + 0.5 * WINDWAY_INLET_FLARE * windway_height
    corner = (top * top + 0.25 * windway_width * windway_width) ** 0.5
    return outer_radius - corner


def fipple_warnings(
    fipple: Fipple, bore_radius: float, outer_radius: float, *, min_roof: float = mm(1.0)
) -> list[str]:
    """Human-readable warnings for fipple proportions outside the rules (empty if fine).

    Args:
        fipple: the head.
        bore_radius: bore radius at the window, m.
        outer_radius: outer body radius at the head, m.
        min_roof: thinnest acceptable wall over the windway, m.
    """
    out: list[str] = []
    w, h = fipple.window_length, fipple.windway_height
    q_lo, _, q_hi = WINDOW_TO_FLUE
    if not q_lo <= w / h <= q_hi:
        out.append(
            f"window length / windway height = {w / h:.2f} is outside {q_lo:g}-{q_hi:g}: "
            "the jet may not drive the labium well (weak or unstable speech)"
        )
    b_lo, _, b_hi = WINDOW_TO_BORE
    ratio = fipple.window_width / (2.0 * bore_radius)
    if not b_lo <= ratio <= b_hi:
        out.append(
            f"window width / bore diameter = {ratio:.2f} is outside {b_lo:g}-{b_hi:g}"
            + (": the window does not open fully into the bore" if ratio > 1.0 else "")
        )
    roof = windway_roof(bore_radius, outer_radius, h, fipple.windway_width)
    if roof < min_roof:
        out.append(
            f"wall over the windway is {roof * 1e3:.2f} mm at its corners (< {min_roof * 1e3:.1f}"
            " mm): thicken the wall at the head or narrow the windway"
        )
    return out
