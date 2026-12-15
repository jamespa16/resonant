"""Tone hole lattice cutoff frequency (Benade 1960, 1976).

Above the cutoff frequency the open-hole lattice is acoustically transparent: sound leaks out
of the holes instead of being reflected, so impedance peaks collapse and the radiated spectrum
(brightness) is limited. Benade's expression for a lattice of identical open holes is

    f_c = 0.11 (b / a) c / sqrt(s t_e)

with hole radius ``b``, bore radius ``a`` (at the hole), half the hole spacing ``s`` (spacing
between adjacent open holes is ``2 s``) and effective open-hole length ``t_e`` (chimney
height plus the end corrections, taken here as ``t_e = t + b``).

:func:`lattice_cutoff` applies it to every pair of *adjacent open holes* of a fingering using the
local hole and bore dimensions of the pair, and averages with weights ``o_i o_j`` (the open
fractions); it is differentiable w.r.t. the instrument parameters. Fingerings with fewer than two
open holes have no lattice: the result is NaN. :func:`lattice_cutoff_numeric` instead estimates
the cutoff from the bore input impedance as the frequency above which the impedance peaks lose
their prominence (not differentiable; for validation and display).
"""

from __future__ import annotations

import itertools

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike
from numpy.typing import NDArray

from resonant.acoustics.model import DEFAULT_MODEL, AcousticModel
from resonant.acoustics.tmm import input_impedance_batch
from resonant.geometry.flat import InstrumentParams, bore_radius_at
from resonant.physics.air import AirProperties

__all__ = ["BENADE_COEFFICIENT", "lattice_cutoff", "lattice_cutoff_numeric", "pair_cutoff"]

#: Benade's lattice-cutoff coefficient.
BENADE_COEFFICIENT = 0.11


def pair_cutoff(b: ArrayLike, a: ArrayLike, s: ArrayLike, t_e: ArrayLike, c: ArrayLike) -> Array:
    """Benade's cutoff ``0.11 (b/a) c / sqrt(s t_e)`` in Hz (SI inputs)."""
    return BENADE_COEFFICIENT * (jnp.asarray(b) / a) * c / jnp.sqrt(jnp.asarray(s) * t_e)


def _adjacent_open_pairs(fingering: NDArray[np.float64]) -> list[tuple[int, int]]:
    idx = [i for i, o in enumerate(fingering) if o > 0.0]
    return list(itertools.pairwise(idx))


def lattice_cutoff(params: InstrumentParams, fingerings: ArrayLike, air: AirProperties) -> Array:
    """Analytic Benade cutoff (Hz) of each fingering, ``(N,)``; NaN without two open holes.

    ``fingerings`` must be concrete (not traced); ``params`` may be traced.
    """
    fing = np.atleast_2d(np.asarray(fingerings, dtype=float))
    a_at = bore_radius_at(params, params.hole_x)
    b = params.hole_radius
    t_e = params.hole_chimney + b
    out = []
    for row in fing:
        pairs = _adjacent_open_pairs(row)
        if not pairs:
            out.append(jnp.asarray(jnp.nan))
            continue
        i = np.array([p[0] for p in pairs])
        j = np.array([p[1] for p in pairs])
        w = jnp.asarray(row[i] * row[j])
        s = 0.5 * (params.hole_x[j] - params.hole_x[i])
        fc = pair_cutoff(
            0.5 * (b[i] + b[j]), 0.5 * (a_at[i] + a_at[j]), s, 0.5 * (t_e[i] + t_e[j]), air.c
        )
        out.append(jnp.sum(w * fc) / jnp.sum(w))
    return jnp.stack(out)


def lattice_cutoff_numeric(
    params: InstrumentParams,
    fingerings: Array,
    air: AirProperties,
    *,
    fmin: float = 150.0,
    fmax: float = 8000.0,
    n_freqs: int = 4000,
    threshold: float = 0.8,
    smooth_octaves: float = 0.5,
    model: AcousticModel = DEFAULT_MODEL,
) -> NDArray[np.float64]:
    """Numerical cutoff estimate (Hz) per fingering from the bore input impedance ``Z(f)``.

    Below the cutoff the open-hole lattice reflects almost all of the incident wave, so the
    reflection magnitude ``|R| = |(Z - Z_c) / (Z + Z_c)|`` at the excitation plane stays near 1 and
    the impedance has sharp peaks; above it the lattice leaks and the peaks collapse (``|R|``
    falls to about 0.5-0.7 and its oscillation with frequency is irregular). ``|R|`` is averaged
    over a sliding window of ``smooth_octaves`` (to average over the peaks) and the cutoff is the
    first frequency where this average falls below ``threshold`` (linear interpolation).
    Returns ``fmax`` if it never does and NaN for fingerings with fewer than two open holes
    (no lattice). Not differentiable; for validation and display.
    """
    fing_np = np.atleast_2d(np.asarray(fingerings, dtype=float))
    freqs = jnp.geomspace(fmin, fmax, n_freqs)
    z = np.asarray(input_impedance_batch(params, jnp.asarray(fing_np), freqs, air, model=model))
    f = np.asarray(freqs)
    zc = float(air.rho * air.c / (np.pi * float(bore_radius_at(params, 0.0)) ** 2))
    refl = np.abs((z - zc) / (z + zc))
    width = max(round(smooth_octaves * n_freqs / np.log2(fmax / fmin)), 1)
    kernel = np.ones(width) / width
    out = np.full(z.shape[0], np.nan)
    for r in range(z.shape[0]):
        if len(_adjacent_open_pairs(fing_np[r])) == 0:
            continue
        pad = np.pad(refl[r], (width // 2, width - 1 - width // 2), mode="edge")
        sm = np.convolve(pad, kernel, mode="valid")
        below = np.nonzero(sm < threshold)[0]
        if below.size == 0:
            out[r] = fmax
            continue
        k = int(below[0])
        if k == 0:
            out[r] = fmin
            continue
        t = (sm[k - 1] - threshold) / (sm[k - 1] - sm[k])
        out[r] = float(np.exp(np.log(f[k - 1]) + t * (np.log(f[k]) - np.log(f[k - 1]))))
    return out
