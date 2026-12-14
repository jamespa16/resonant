"""Time-domain reflection function of an air column.

With ``exp(+j omega t)`` and ``Z = p / U`` (``U`` flowing into the bore), the pressure waves at
the excitation plane are ``p = p_in + p_out`` and ``Zc U = p_in - p_out``, so the reflection
coefficient is ``R(f) = p_out / p_in = (Z - Zc) / (Z + Zc)`` and the reflection function is its
inverse Fourier transform: ``p_out(t) = (r * p_in)(t)`` (McIntyre, Schumacher & Woodhouse 1983).

Procedure: sample ``Z`` on a uniform grid ``f_k = k fs / N`` (``k >= 1``), set the DC value to the
(real) value at the first bin, taper ``R`` to zero between ``0.35 fs`` and ``0.5 fs`` so the
band-limited ``r`` has little Nyquist ringing, inverse real FFT, discard anything past the
kernel length (the wrap-around part, which would be acausal) and fade the tail with a half Hann
window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from resonant.synth.analytic import ImpedanceFn

__all__ = ["ReflectionFunction", "reflection_function"]


@dataclass(frozen=True)
class ReflectionFunction:
    """Sampled reflection function ``r[n]`` at ``sample_rate`` (``r[0]`` is the direct term)."""

    r: NDArray[np.float64]
    sample_rate: float
    zc: float

    @property
    def length(self) -> int:
        return int(self.r.shape[0])

    def peak_delay(self) -> float:
        """Time of the largest ``|r|``, seconds (the round-trip delay for a simple pipe)."""
        return float(np.argmax(np.abs(self.r))) / self.sample_rate


def reflection_function(
    impedance_fn: ImpedanceFn,
    zc: float,
    sample_rate: float = 44_100.0,
    *,
    n_fft: int = 1 << 15,
    max_length: int = 6000,
    tail_threshold: float = 2e-4,
) -> ReflectionFunction:
    """Compute ``r(t)`` from an input-impedance function.

    Args:
        impedance_fn: ``freqs (F,) -> Z (F,)`` complex, evaluated for ``0 < f <= fs / 2``.
        zc: characteristic impedance of the bore at the excitation plane, Pa s/m^3.
        sample_rate: Hz.
        n_fft: FFT length (frequency resolution ``fs / n_fft``; should resolve impedance peaks).
        max_length: hard cap on the kernel length in samples.
        tail_threshold: kernel is cut where ``|r|`` stays below this fraction of its peak.
    """
    freqs = np.arange(n_fft // 2 + 1, dtype=np.float64) * (sample_rate / n_fft)
    z = np.empty(freqs.shape, dtype=np.complex128)
    z[1:] = np.asarray(impedance_fn(freqs[1:]), dtype=np.complex128)
    z[0] = z[1]
    big = ~np.isfinite(z)
    z[big] = 1e30  # an infinite impedance (closed end) reflects with R = +1
    refl = (z - zc) / (z + zc)
    refl[0] = refl[1].real  # DC: real by symmetry
    refl[-1] = refl[-1].real
    # low-pass taper
    x = np.clip((freqs / sample_rate - 0.35) / 0.15, 0.0, 1.0)
    refl = np.asarray(refl * (0.5 * (1.0 + np.cos(np.pi * x))), dtype=np.complex128)
    r_full = np.asarray(np.fft.irfft(refl, n=n_fft), dtype=np.float64)
    peak = float(np.max(np.abs(r_full)))
    above = np.nonzero(np.abs(r_full[: n_fft // 2]) > tail_threshold * peak)[0]
    length = int(min(max_length, (above[-1] + 1) if above.size else 1))
    length = max(length + length // 8, 8)
    length = min(length, n_fft // 2)
    r = r_full[:length].copy()
    fade = max(length // 8, 4)
    r[-fade:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(1, fade + 1) / fade))
    return ReflectionFunction(r=r, sample_rate=float(sample_rate), zc=float(zc))
