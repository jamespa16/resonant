"""Playability and timbre predictors (Phase 2).

* :mod:`~resonant.metrics.peaks`: frequency / height / Q of the first impedance peaks.
* :mod:`~resonant.metrics.harmonicity`: peak alignment with the ideal harmonic series.
* :mod:`~resonant.metrics.cutoff`: Benade tone hole lattice cutoff (analytic and numerical).
* :mod:`~resonant.metrics.register`: second-register tuning and register-hole placement.
* :mod:`~resonant.metrics.spectral`: spectral predictions from the time-domain synthesizer.
* :mod:`~resonant.metrics.timbre`: timbre controls -> metric targets, ``timbre_loss``
  (**research-risk heuristic**, uncalibrated).
* :mod:`~resonant.metrics.report`: :func:`metrics_report` for a whole instrument.

All metrics except the spectral predictions and the numerical cutoff are JAX functions of
:class:`resonant.geometry.InstrumentParams` and are differentiable.
"""

from __future__ import annotations

from resonant.metrics.cutoff import lattice_cutoff, lattice_cutoff_numeric, pair_cutoff
from resonant.metrics.harmonicity import (
    default_series,
    harmonicity_cents,
    harmonicity_score,
    odd_even_peak_ratio_db,
)
from resonant.metrics.peaks import PeakSet, impedance_peaks
from resonant.metrics.register import (
    RegisterHoleSuggestion,
    second_register_error,
    suggest_register_hole,
)
from resonant.metrics.report import MetricsReport, NoteMetrics, metrics_report
from resonant.metrics.spectral import SpectralPrediction, predict_spectrum
from resonant.metrics.timbre import (
    register_with_optimizer,
    timbre_features,
    timbre_loss,
    timbre_targets,
)

__all__ = [
    "MetricsReport",
    "NoteMetrics",
    "PeakSet",
    "RegisterHoleSuggestion",
    "SpectralPrediction",
    "default_series",
    "harmonicity_cents",
    "harmonicity_score",
    "impedance_peaks",
    "lattice_cutoff",
    "lattice_cutoff_numeric",
    "metrics_report",
    "odd_even_peak_ratio_db",
    "pair_cutoff",
    "predict_spectrum",
    "register_with_optimizer",
    "second_register_error",
    "suggest_register_hole",
    "timbre_features",
    "timbre_loss",
    "timbre_targets",
]
