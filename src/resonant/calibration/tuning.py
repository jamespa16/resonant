"""Post-print tuning suggestions: which holes to enlarge, and by how much.

Printed holes can only be made larger (or the pitch of a note raised) after printing, so the
useful question is: given the measured pitch error of every note, which holes should be opened
up and by how much diameter, using the *calibrated* model's sensitivities
``d cents / d hole diameter``? Solved as a bounded linear least-squares problem
(``0 <= delta_d <= max_enlarge``) over all measured notes. Notes that are sharp cannot be
fixed by enlarging; they are reported as such (fill the hole partly with putty/wax, or reprint
with a smaller hole).

If the optimizer package provides ``resonant.optimize.sensitivity`` this module still uses
its own small Jacobian-based helper so the calibration package stands alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear

from resonant.acoustics import DEFAULT_MODEL, AcousticModel
from resonant.calibration.fit import PitchObservation
from resonant.calibration.profile import IDENTITY, ModelCorrections, corrected_playing_frequencies
from resonant.geometry.flat import fingering_matrix, to_params
from resonant.geometry.instrument import Instrument
from resonant.physics.air import PhysicalConditions

__all__ = ["HoleSuggestion", "TuningAdvice", "hole_sensitivities", "suggest_tuning"]


@dataclass(frozen=True)
class HoleSuggestion:
    """Suggested diameter increase of one hole (``increase_mm`` = 0: leave alone)."""

    hole: str
    current_diameter_mm: float
    increase_mm: float


@dataclass(frozen=True)
class TuningAdvice:
    """Result of :func:`suggest_tuning`."""

    holes: list[HoleSuggestion]
    notes: list[str]  # observation notes
    error_before: NDArray[np.float64]  # measured - target, cents
    error_after: NDArray[np.float64]  # predicted after the changes, cents
    cannot_fix: list[str]  # sharp notes (enlarging only raises pitch)


def hole_sensitivities(
    instrument: Instrument,
    rows: list[int],
    corrections: ModelCorrections = IDENTITY,
    conditions: PhysicalConditions | None = None,
    *,
    model: AcousticModel = DEFAULT_MODEL,
) -> NDArray[np.float64]:
    """``(len(rows), H)`` derivative of the playing pitch in cents per mm of hole diameter."""
    params, spec = to_params(instrument)
    air = (conditions or PhysicalConditions()).air()
    fing = jnp.asarray(fingering_matrix(spec))[jnp.asarray(rows)]
    res = jnp.asarray(spec.resonances, dtype=int)[jnp.asarray(rows)]

    def f(dd: jax.Array) -> jax.Array:
        p = params._replace(
            hole_radius=params.hole_radius + 0.5e-3 * dd,
            hole_inner_radius=params.hole_inner_radius + 0.5e-3 * dd,
        )
        hz = corrected_playing_frequencies(
            p, spec, fing, air, corrections, resonances=res, model=model
        )
        return 1200.0 * jnp.log2(hz)

    jac = jax.jacfwd(f)(jnp.zeros(params.hole_x.shape[0]))
    return np.asarray(jac)


def suggest_tuning(
    instrument: Instrument,
    observations: list[PitchObservation],
    corrections: ModelCorrections = IDENTITY,
    conditions: PhysicalConditions | None = None,
    *,
    max_enlarge_mm: float = 1.5,
    ridge: float = 1e-3,
    model: AcousticModel = DEFAULT_MODEL,
) -> TuningAdvice:
    """Suggest hole enlargements that best reduce the measured pitch errors."""
    err = np.array([1200.0 * np.log2(o.measured_hz / o.target_hz) for o in observations])
    s = hole_sensitivities(
        instrument, [o.row for o in observations], corrections, conditions, model=model
    )
    n_h = s.shape[1]
    if n_h == 0:
        return TuningAdvice([], [], err, err, [])
    # minimise || s d + err ||^2 + ridge ||d||^2,  0 <= d <= max
    a = np.vstack([s, np.sqrt(ridge) * np.eye(n_h)])
    b = np.concatenate([-err, np.zeros(n_h)])
    sol = lsq_linear(a, b, bounds=(0.0, max_enlarge_mm))
    d = np.where(sol.x < 0.02, 0.0, sol.x)
    after = err + s @ d
    holes = [
        HoleSuggestion(h.name or f"hole {i + 1}", 1e3 * h.diameter, float(d[i]))
        for i, h in enumerate(instrument.holes)
    ]
    cannot = [o.note for o, e in zip(observations, after, strict=True) if e > 15.0]
    return TuningAdvice(holes, [o.note for o in observations], err, after, cannot)
