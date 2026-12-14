"""Spectral analysis helpers for synthesized notes (inputs to the timbre metrics)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "attack_time",
    "estimate_f0",
    "harmonic_amplitudes",
    "odd_even_ratio",
    "spectral_centroid",
]


def estimate_f0(
    signal: NDArray[np.float64],
    sample_rate: float,
    fmin: float = 50.0,
    fmax: float = 4000.0,
    threshold: float = 0.15,
) -> float:
    """Fundamental frequency (Hz) with a YIN-style cumulative-mean-normalised difference.

    Returns ``nan`` if no periodicity is found.
    """
    x = np.asarray(signal, dtype=np.float64)
    x = x - x.mean()
    if not np.any(x):
        return float("nan")
    tau_max = min(int(sample_rate / fmin), x.size // 2 - 1)
    tau_min = max(int(sample_rate / fmax), 2)
    if tau_max <= tau_min + 2:
        return float("nan")
    n = x.size - tau_max
    # difference function d(tau) = sum (x[j] - x[j+tau])^2 via FFT autocorrelation
    nfft = 1 << int(np.ceil(np.log2(x.size + tau_max)))
    seg = x[:n]
    fx = np.fft.rfft(x, nfft)
    fs_ = np.fft.rfft(seg, nfft)
    cross = np.fft.irfft(fx * np.conj(fs_), nfft)[: tau_max + 1]
    cs = np.concatenate(([0.0], np.cumsum(x**2)))
    e0 = cs[n] - cs[0]
    taus = np.arange(tau_max + 1)
    etau = cs[n + taus] - cs[taus]
    d = e0 + etau - 2.0 * cross
    d[0] = 0.0
    cm = np.cumsum(d[1:]) / np.arange(1, tau_max + 1)
    dn = np.ones(tau_max + 1)
    dn[1:] = d[1:] / np.maximum(cm, 1e-30)
    below = np.nonzero(dn[tau_min : tau_max + 1] < threshold)[0]
    if below.size:
        t = int(below[0]) + tau_min
        while t + 1 <= tau_max and dn[t + 1] < dn[t]:
            t += 1
    else:
        t = int(np.argmin(dn[tau_min : tau_max + 1])) + tau_min
        if dn[t] > 0.5:
            return float("nan")
    if 1 <= t < tau_max:
        y0, y1, y2 = dn[t - 1], dn[t], dn[t + 1]
        den = y0 - 2.0 * y1 + y2
        shift = 0.5 * (y0 - y2) / den if den != 0.0 else 0.0
    else:
        shift = 0.0
    return float(sample_rate / (t + shift))


def harmonic_amplitudes(
    signal: NDArray[np.float64], sample_rate: float, f0: float, n_harmonics: int = 20
) -> NDArray[np.float64]:
    """Amplitudes of harmonics ``1..n_harmonics`` of ``f0`` (peak of a Hann-windowed spectrum).

    Each amplitude is the largest windowed-FFT magnitude within +-3 % of ``k f0`` (calibrated so
    that a sinusoid of amplitude A gives A; amplitude estimate error is below ~1 dB for stable
    notes). Harmonics above Nyquist are zero.
    """
    x = np.asarray(signal, dtype=np.float64)
    x = x - x.mean()
    win = np.hanning(x.size)
    nfft = 1 << int(np.ceil(np.log2(x.size * 4)))
    spec = np.abs(np.fft.rfft(x * win, nfft)) * 2.0 / win.sum()
    freqs = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    out = np.zeros(n_harmonics)
    for k in range(1, n_harmonics + 1):
        fk = k * f0
        if fk >= 0.5 * sample_rate:
            break
        m = (freqs >= fk * 0.97) & (freqs <= fk * 1.03)
        if m.any():
            out[k - 1] = float(spec[m].max())
    return out


def spectral_centroid(signal: NDArray[np.float64], sample_rate: float) -> float:
    """Amplitude-weighted mean frequency (Hz) of the magnitude spectrum."""
    x = np.asarray(signal, dtype=np.float64)
    x = x - x.mean()
    mag = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    freqs = np.fft.rfftfreq(x.size, 1.0 / sample_rate)
    tot = mag.sum()
    return float((freqs * mag).sum() / tot) if tot > 0 else 0.0


def odd_even_ratio(amplitudes: NDArray[np.float64]) -> float:
    """Energy ratio of odd harmonics (1, 3, 5, ...) to even ones (2, 4, ...); ``inf`` if no even."""
    a2 = np.asarray(amplitudes, dtype=np.float64) ** 2
    odd = float(a2[0::2].sum())
    even = float(a2[1::2].sum())
    return odd / even if even > 0 else float("inf")


def attack_time(
    signal: NDArray[np.float64], sample_rate: float, lo: float = 0.1, hi: float = 0.9
) -> float:
    """Time (s) for the RMS envelope to rise from ``lo`` to ``hi`` of its maximum.

    The envelope is a 5 ms moving RMS. Returns ``nan`` for a silent signal.
    """
    x = np.asarray(signal, dtype=np.float64)
    w = max(int(0.005 * sample_rate), 1)
    env = np.sqrt(np.convolve(x**2, np.ones(w) / w, mode="same"))
    peak = float(env.max())
    if peak <= 0.0:
        return float("nan")
    t_lo = int(np.argmax(env >= lo * peak))
    t_hi = int(np.argmax(env >= hi * peak))
    return float(max(t_hi - t_lo, 0)) / sample_rate
