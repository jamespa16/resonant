"""The :class:`HighFidelitySolver` protocol and a synthetic stand-in for testing.

A high-fidelity solver (3D FEM / BEM / lattice Boltzmann, ...) is anything that, for an
:class:`~resonant.geometry.instrument.Instrument`, a fingering and a frequency grid, returns the
input impedance seen at the excitation plane, and/or the resonance (playing) frequencies of a
fingering chart. Real solvers are expensive (minutes per fingering), so they are run on a few
dozen designs only and used to train the correction of :mod:`resonant.hifi.surrogate`.

Conventions match :mod:`resonant.acoustics`: ``Z = p / U`` in Pa·s/m^3, ``exp(+j omega t)``,
fingering = ``(H,)`` open fractions (or a pattern string such as ``"XXXOOO"``), frequencies in Hz.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from resonant.acoustics import input_impedance, playing_frequencies
from resonant.acoustics.model import DEFAULT_MODEL, AcousticModel
from resonant.geometry.fingering import parse_pattern
from resonant.geometry.flat import InstrumentParams, InstrumentSpec, fingering_matrix, to_params
from resonant.geometry.instrument import Instrument
from resonant.physics.air import AirProperties, air_properties

__all__ = [
    "HighFidelitySolver",
    "SyntheticHiFi",
    "as_fingering",
    "perturb_hole_interaction",
]


@runtime_checkable
class HighFidelitySolver(Protocol):
    """Interface of a high-fidelity acoustic solver (see the module docstring)."""

    name: str

    def impedance(
        self,
        instrument: Instrument,
        fingering: Any,
        freqs: NDArray[np.float64],
        air: AirProperties | None = None,
    ) -> NDArray[np.complex128]:
        """Input impedance at the excitation plane for one fingering, ``(F,)`` complex."""
        ...

    def resonance_frequencies(
        self,
        instrument: Instrument,
        fingerings: Any | None = None,
        air: AirProperties | None = None,
    ) -> NDArray[np.float64]:
        """Playing frequencies, ``(N,)`` Hz (NaN if not found), for the chart rows
        ``fingerings`` ``(N, H)`` (default: the instrument's own chart)."""
        ...


def as_fingering(fingering: Any, n_holes: int) -> NDArray[np.float64]:
    """``(H,)`` open fractions from a pattern string or an array."""
    if isinstance(fingering, str):
        return np.asarray(parse_pattern(fingering), dtype=float)
    f = np.asarray(fingering, dtype=float).reshape(-1)
    if f.shape[0] != n_holes:
        raise ValueError(f"fingering has {f.shape[0]} entries, expected {n_holes}")
    return f


def perturb_hole_interaction(
    params: InstrumentParams, alpha: float = 0.35, beta: float = 1.5
) -> InstrumentParams:
    """Add a known, geometry-dependent "interaction" end correction to every hole.

    Each hole's chimney (an effective extra length in the 1D model) is lengthened by
    ``alpha r_h (1 + beta c_h)`` where ``c_h = exp(-s_h / (4 r_h))`` and ``s_h`` is the distance
    to the nearest neighbouring hole: close holes interact more, which real 3D solves show as an
    extra, spacing-dependent correction beyond the isolated-hole 1D formulae. Smooth, of order a
    few tens of cents, and known exactly, which makes it a good test of the surrogate.
    """
    x = params.hole_x
    r = params.hole_radius
    if x.shape[0] < 2:
        return params._replace(hole_chimney=params.hole_chimney + alpha * r)
    d = jnp.abs(x[:, None] - x[None, :]) + jnp.where(jnp.eye(x.shape[0], dtype=bool), 1e9, 0.0)
    s = jnp.min(d, axis=1)
    c = jnp.exp(-s / (4.0 * r))
    return params._replace(hole_chimney=params.hole_chimney + alpha * r * (1.0 + beta * c))


class SyntheticHiFi:
    """A "high-fidelity" solver for tests: the 1D model plus a deliberate, known perturbation.

    The truth differs from the 1D model by :func:`perturb_hole_interaction` (spacing-dependent
    extra hole end corrections) and, optionally, scaled tone-hole corrections
    (``hole_correction_scale``). It runs the same TMM, so it is cheap, but the surrogate can
    only learn the difference from data, exactly as with a real 3D solver.

    Args:
        alpha, beta: strength of the interaction correction (see above).
        hole_correction_scale: multiplier on the 1D hole length corrections of the "truth".
        model: sub-model selection of the 1D model used for both sides.
    """

    name = "synthetic-hifi"

    def __init__(
        self,
        alpha: float = 0.35,
        beta: float = 1.5,
        hole_correction_scale: float = 1.0,
        model: AcousticModel = DEFAULT_MODEL,
    ) -> None:
        self.alpha = alpha
        self.beta = beta
        self.hole_correction_scale = hole_correction_scale
        self.model = model

    def perturbed(self, params: InstrumentParams) -> InstrumentParams:
        """The "true" parameters seen by the 1D model."""
        return perturb_hole_interaction(params, self.alpha, self.beta)

    def impedance(
        self,
        instrument: Instrument,
        fingering: Any,
        freqs: NDArray[np.float64],
        air: AirProperties | None = None,
    ) -> NDArray[np.complex128]:
        params, spec = to_params(instrument)
        fing = as_fingering(fingering, spec.n_holes)
        z = input_impedance(
            self.perturbed(params),
            jnp.asarray(fing),
            jnp.asarray(freqs, dtype=float),
            air or air_properties(),
            model=self.model,
            hole_correction_scale=self.hole_correction_scale,
        )
        return np.asarray(z, dtype=np.complex128)

    def resonance_frequencies(
        self,
        instrument: Instrument,
        fingerings: Any | None = None,
        air: AirProperties | None = None,
    ) -> NDArray[np.float64]:
        params, spec = to_params(instrument)
        return self.resonance_frequencies_params(params, spec, fingerings, air)

    def resonance_frequencies_params(
        self,
        params: InstrumentParams,
        spec: InstrumentSpec,
        fingerings: Any | None = None,
        air: AirProperties | None = None,
    ) -> NDArray[np.float64]:
        """Same as :meth:`resonance_frequencies` but from flat parameters (faster)."""
        fm = fingering_matrix(spec) if fingerings is None else jnp.asarray(fingerings, dtype=float)
        f = playing_frequencies(
            self.perturbed(params),
            spec,
            fm,
            air or air_properties(),
            model=self.model,
            hole_correction_scale=self.hole_correction_scale,
        )
        return np.asarray(f, dtype=np.float64)
