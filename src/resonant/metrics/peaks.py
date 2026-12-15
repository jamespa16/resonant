"""Impedance peak analysis: frequency, height and Q factor of the first ``K`` resonances.

The *resonances* are those of :func:`resonant.acoustics.find_resonances`: zero crossings of the
phase of ``Z`` (flutes, ``sounds_at == "minima"``: minima of ``|Z|``, i.e. peaks of the
admittance ``|Y|``) or of ``1/Z`` (reeds: maxima of ``|Z|``). They coincide with the magnitude
extrema to within a fraction of ``1/(2Q)^2`` of the frequency. Frequencies are differentiable
(implicit function theorem), and so are heights and Q factors, evaluated at those frequencies.

Height
    ``20 log10(|Z| / Z_c)`` for maxima and ``20 log10(Z_c / |Z|)`` for minima (admittance
    peak), with ``Z_c = rho c / (pi a^2)`` of the bore at the excitation plane; 0 dB is a
    matched (non-resonant) load.

Q factor
    Lorentzian curvature estimate: if the peak function ``P`` (``|Z|`` or ``|Y|``) is
    ``H / sqrt(1 + 4 Q^2 d^2)`` with ``d = (f - f_0) / f_0`` then
    ``Q^2 = (H^2 / P(f_0 (1 + d))^2 - 1) / (4 d^2)``. It is evaluated on both sides at
    ``d = +-0.5 / Q`` (about the half-power width, found with a first pass), and equals the
    ``f_0 / (-3 dB bandwidth)`` for a Lorentzian peak. It is smooth in the parameters, unlike a
    threshold crossing on a grid.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from resonant.acoustics.model import DEFAULT_MODEL, AcousticModel
from resonant.acoustics.resonances import (
    DEFAULT_GRID,
    DEFAULT_GRID_SIZE,
    excitation_impedance,
    find_resonances,
)
from resonant.acoustics.tmm import input_impedance_batch
from resonant.geometry.flat import InstrumentParams, InstrumentSpec, bore_radius_at
from resonant.physics.air import AirProperties

__all__ = ["PeakSet", "impedance_peaks"]


class PeakSet(NamedTuple):
    """First ``K`` resonance peaks of ``N`` fingerings (NaN where a peak is not found)."""

    freq: Array  # (N, K) Hz
    height_db: Array  # (N, K) dB re the bore characteristic impedance
    q: Array  # (N, K) quality factor


def _row_impedance(
    params: InstrumentParams,
    spec: InstrumentSpec,
    fing_rows: Array,
    air: AirProperties,
    loaded: bool,
    model: AcousticModel,
) -> jax.tree_util.Partial:
    """Returns ``zfun(f (R, M)) -> (R, M)`` using the fingering of each row."""

    def one(fi: Array, fr: Array) -> Array:
        if loaded:
            return excitation_impedance(params, spec, fi[None, :], fr, air, model=model)[0]
        return input_impedance_batch(params, fi[None, :], fr, air, model=model)[0]

    def zfun(f: Array) -> Array:
        return jax.vmap(one)(fing_rows, f)

    return zfun  # type: ignore[return-value]


@partial(
    jax.jit,
    static_argnames=("spec", "n_peaks", "loaded", "model", "grid", "grid_size"),
)
def _impedance_peaks(
    params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: Array,
    air: AirProperties,
    n_peaks: int,
    loaded: bool,
    model: AcousticModel,
    grid: tuple[float, float],
    grid_size: int,
) -> PeakSet:
    n = fingerings.shape[0]
    rows = n * n_peaks
    fing_rows = jnp.repeat(fingerings, n_peaks, axis=0)
    which = jnp.tile(jnp.arange(1, n_peaks + 1), n)
    zfun = _row_impedance(params, spec, fing_rows, air, loaded, model)
    f = find_resonances(zfun, rows, which, spec.sounds_at, grid=grid, grid_size=grid_size)
    valid = jnp.isfinite(f)
    fs = jnp.where(valid, f, 1000.0)
    r0 = bore_radius_at(params, 0.0)
    zc = air.rho * air.c / (jnp.pi * r0**2)
    maxima = spec.sounds_at == "maxima"

    def peak_fn(freqs: Array) -> Array:
        mag = jnp.abs(zfun(freqs)) / zc
        return mag if maxima else 1.0 / mag

    height = peak_fn(fs[:, None])[:, 0]

    def q_estimate(d: Array) -> Array:
        p = peak_fn(fs[:, None] * jnp.stack([1.0 + d, 1.0 - d], axis=1))
        g = (height[:, None] ** 2 / p**2 - 1.0) / (4.0 * d[:, None] ** 2)
        return jnp.sqrt(jnp.maximum(jnp.mean(g, axis=1), 1e-6))

    q1 = jax.lax.stop_gradient(q_estimate(jnp.full((rows,), 0.01)))
    d2 = jnp.clip(0.5 / q1, 1e-4, 0.05)
    q = q_estimate(d2)
    height_db = 20.0 * jnp.log10(height)
    nan = jnp.nan
    return PeakSet(
        freq=jnp.where(valid, f, nan).reshape(n, n_peaks),
        height_db=jnp.where(valid, height_db, nan).reshape(n, n_peaks),
        q=jnp.where(valid, q, nan).reshape(n, n_peaks),
    )


def impedance_peaks(
    params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: ArrayLike,
    air: AirProperties,
    *,
    n_peaks: int = 5,
    loaded: bool = True,
    model: AcousticModel = DEFAULT_MODEL,
    grid: tuple[float, float] = DEFAULT_GRID,
    grid_size: int = DEFAULT_GRID_SIZE,
) -> PeakSet:
    """Frequency, height and Q of the first ``n_peaks`` impedance peaks per fingering.

    Args:
        params, spec: flat instrument (see :mod:`resonant.geometry.flat`).
        fingerings: ``(N, H)`` open fractions.
        air: air properties.
        n_peaks: ``K``.
        loaded: use the impedance seen by the source (window / reed included, the default; the
            first peak is then the playing frequency) or the bare bore input impedance.
        grid, grid_size: log-spaced search grid for the resonances (must resolve the peaks).

    Returns:
        :class:`PeakSet` of ``(N, K)`` arrays, differentiable w.r.t. ``params``; NaN for peaks
        beyond the grid or not present.
    """
    fing = jnp.atleast_2d(jnp.asarray(fingerings, dtype=float))
    out: PeakSet = _impedance_peaks(
        params, spec, fing, air, n_peaks, loaded, model, grid, grid_size
    )
    return out
