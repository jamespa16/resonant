"""Spectral predictions from the time-domain synthesizer (preview / validation; not differentiable).

Each note is synthesized with :func:`resonant.synth.synthesize_note` and analysed: fundamental
frequency, spectral centroid, odd/even energy ratio and the amplitudes of the first harmonics.
These need seconds per note and depend on the blowing pressure; use them to audit a design, not
as an optimization objective.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from resonant.geometry.instrument import Instrument
from resonant.physics.air import PhysicalConditions
from resonant.synth import (
    estimate_f0,
    harmonic_amplitudes,
    odd_even_ratio,
    spectral_centroid,
    synthesize_note,
)

__all__ = ["SpectralPrediction", "predict_spectrum"]


@dataclass(frozen=True)
class SpectralPrediction:
    note: str
    f0: float
    centroid: float
    odd_even_ratio: float
    harmonics: list[float] = field(default_factory=list)  # amplitudes of harmonics 1..n, dB re h1

    @property
    def centroid_harmonic(self) -> float:
        """Spectral centroid in units of the fundamental (brightness independent of pitch)."""
        return self.centroid / self.f0 if self.f0 > 0 else float("nan")


def predict_spectrum(
    instrument: Instrument,
    note: str,
    conditions: PhysicalConditions | None = None,
    *,
    duration: float = 0.6,
    sample_rate: int = 44_100,
    blowing_pressure: float | None = None,
    n_harmonics: int = 12,
) -> SpectralPrediction:
    """Synthesize ``note`` and return its spectral descriptors (steady part of the note)."""
    x = synthesize_note(
        instrument,
        note,
        conditions,
        duration=duration,
        sample_rate=sample_rate,
        blowing_pressure=blowing_pressure,
    )
    steady: NDArray[np.float64] = x[x.size // 3 :]
    f0 = estimate_f0(steady, sample_rate)
    if not np.isfinite(f0):
        return SpectralPrediction(note, float("nan"), float("nan"), float("nan"))
    amps = harmonic_amplitudes(steady, sample_rate, f0, n_harmonics)
    ref = max(float(amps[0]), 1e-12)
    db = [float(20.0 * np.log10(max(a, 1e-12) / ref)) for a in amps]
    return SpectralPrediction(
        note=note,
        f0=f0,
        centroid=spectral_centroid(steady, sample_rate),
        odd_even_ratio=odd_even_ratio(amps),
        harmonics=db,
    )
