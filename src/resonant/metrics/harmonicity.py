"""Harmonicity of the impedance peaks and the odd/even balance of the peak heights.

For peak ``k`` (1-based) with frequency ``f_k`` the deviation in cents from the ideal series is
``1200 log2(f_k / (h_k f_1))`` where ``h_k = k`` (``series="all"``: open-open flutes, cones) or
``h_k = 2k - 1`` (``series="odd"``: closed-open cylinders, i.e. clarinets). Peak 1 is the
reference (0 cents). Everything is differentiable; missing peaks (NaN) are replaced in the
summary by a fixed penalty.
"""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp
from jax import Array

from resonant.geometry.instrument import Instrument

__all__ = [
    "Series",
    "default_series",
    "harmonic_numbers",
    "harmonicity_cents",
    "harmonicity_score",
    "odd_even_peak_ratio_db",
]

Series = Literal["all", "odd"]


def default_series(instrument: Instrument | None) -> Series:
    """``"odd"`` for single-reed instruments with a nearly cylindrical bore, else ``"all"``."""
    if instrument is None or instrument.excitation.kind != "single_reed":
        return "all"
    r0 = float(instrument.bore.radius(0.0))
    r1 = float(instrument.bore.radius(instrument.bore.length))
    return "odd" if abs(r1 - r0) < 0.2 * max(r0, 1e-9) else "all"


def harmonic_numbers(n_peaks: int, series: Series = "all") -> Array:
    """``(K,)`` ideal multiples of ``f_1``: ``k`` or ``2k - 1``."""
    k = jnp.arange(1, n_peaks + 1, dtype=float)
    return k if series == "all" else 2.0 * k - 1.0


def harmonicity_cents(freq: Array, series: Series = "all") -> Array:
    """``(N, K)`` deviation of each peak from ``h_k f_1`` in cents (NaN where missing)."""
    h = harmonic_numbers(freq.shape[-1], series)
    return 1200.0 * jnp.log2(freq / (h * freq[..., :1]))


def harmonicity_score(
    freq: Array,
    series: Series = "all",
    *,
    weights: Array | None = None,
    missing_cents: float = 100.0,
) -> Array:
    """Weighted RMS deviation in cents of peaks ``2..K`` from the ideal series, ``(N,)``.

    Args:
        weights: ``(K,)`` per-peak weights; default ``1 / h_k`` (low peaks matter most).
        missing_cents: deviation charged for a peak that cannot be found (keeps the objective
            finite and discourages losing peaks).

    A value of 0 is a perfectly harmonic air column; musically useful instruments sit below
    roughly 30 cents for the first few peaks.
    """
    k = freq.shape[-1]
    if k < 2:
        return jnp.zeros(freq.shape[:-1])
    valid = jnp.isfinite(freq)
    safe = jnp.where(valid, freq, 1.0)
    # reference f_1 must be valid too
    ref_ok = valid[..., :1]
    c = harmonicity_cents(jnp.where(ref_ok, safe, 1.0), series)
    c = jnp.where(valid & ref_ok, c, missing_cents)
    w = 1.0 / harmonic_numbers(k, series) if weights is None else jnp.asarray(weights)
    w = w[1:]
    return jnp.sqrt(jnp.sum(w * c[..., 1:] ** 2, axis=-1) / jnp.sum(w))


def odd_even_peak_ratio_db(height_db: Array) -> Array:
    """Energy ratio (dB) of the odd-numbered to the even-numbered peaks of the impedance.

    Peak heights are converted to a linear power and summed over peaks 1, 3, 5, ... versus
    2, 4, ... A cylinder closed at one end (clarinet) gives a large positive value; a flute or
    cone is near 0 dB. NaN peaks are ignored.
    """
    p = jnp.where(jnp.isfinite(height_db), 10.0 ** (height_db / 10.0), 0.0)
    odd = jnp.sum(p[..., 0::2], axis=-1)
    even = jnp.sum(p[..., 1::2], axis=-1)
    return 10.0 * jnp.log10(jnp.maximum(odd, 1e-30) / jnp.maximum(even, 1e-30))
