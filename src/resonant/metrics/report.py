"""Per-note metrics summary of a whole instrument."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import jax.numpy as jnp
import numpy as np

from resonant.acoustics.resonances import playing_frequencies
from resonant.geometry.flat import fingering_matrix, to_params
from resonant.geometry.instrument import Instrument
from resonant.metrics.cutoff import lattice_cutoff, lattice_cutoff_numeric
from resonant.metrics.harmonicity import (
    default_series,
    harmonicity_cents,
    harmonicity_score,
    odd_even_peak_ratio_db,
)
from resonant.metrics.peaks import impedance_peaks
from resonant.metrics.register import (
    RegisterHoleSuggestion,
    register_ratio,
    second_register_error,
    suggest_register_hole,
)
from resonant.physics.air import PhysicalConditions
from resonant.targets import TargetSpec, target_frequencies

__all__ = ["MetricsReport", "NoteMetrics", "metrics_report"]


def _f(x: Any) -> float | None:
    v = float(x)
    return v if math.isfinite(v) else None


@dataclass
class NoteMetrics:
    """Metrics of one chart entry (``None`` = not available)."""

    note: str
    pattern: str
    resonance: int
    target_hz: float | None
    playing_hz: float | None
    pitch_cents: float | None
    peak_freq: list[float | None]
    peak_height_db: list[float | None]
    peak_q: list[float | None]
    harmonicity_cents: list[float | None]
    harmonicity_rms: float | None
    odd_even_peak_db: float | None
    cutoff_analytic: float | None
    cutoff_numeric: float | None
    register_error_cents: float | None = None
    spectral: dict[str, Any] | None = None


@dataclass
class MetricsReport:
    """Result of :func:`metrics_report`."""

    instrument: str
    series: str
    n_peaks: int
    notes: list[NoteMetrics] = field(default_factory=list)
    register_hole: RegisterHoleSuggestion | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> dict[str, float | None]:
        """Means over the first-register notes."""

        def mean(vals: list[float | None]) -> float | None:
            v = [x for x in vals if x is not None]
            return float(np.mean(v)) if v else None

        first = [n for n in self.notes if n.resonance == 1]
        return {
            "mean_abs_pitch_cents": mean(
                [abs(n.pitch_cents) for n in first if n.pitch_cents is not None]
            ),
            "mean_harmonicity_rms_cents": mean([n.harmonicity_rms for n in first]),
            "mean_peak1_height_db": mean([n.peak_height_db[0] for n in first if n.peak_height_db]),
            "mean_peak1_q": mean([n.peak_q[0] for n in first if n.peak_q]),
            "mean_cutoff_analytic_hz": mean([n.cutoff_analytic for n in first]),
            "mean_cutoff_numeric_hz": mean([n.cutoff_numeric for n in first]),
            "mean_abs_register_error_cents": mean(
                [abs(n.register_error_cents) for n in first if n.register_error_cents is not None]
            ),
        }

    def format_table(self) -> str:
        def c(v: float | None, width: int, prec: int = 1, sign: bool = False) -> str:
            if v is None:
                return f"{'-':>{width}}"
            return f"{v:{'+' if sign else ''}{width}.{prec}f}"

        lines = [
            f"{self.instrument}: harmonic series '{self.series}', "
            f"first {self.n_peaks} impedance peaks",
            f"{'note':<5}{'pattern':<10}{'res':>3}{'f play':>9}{'pitch c':>8}{'Q1':>7}"
            f"{'H1 dB':>7}{'harm rms c':>11}{'odd/even dB':>12}{'fc anal.':>9}"
            f"{'fc num.':>8}{'reg. c':>8}",
        ]
        for n in self.notes:
            q1 = n.peak_q[0] if n.peak_q else None
            h1 = n.peak_height_db[0] if n.peak_height_db else None
            lines.append(
                f"{n.note:<5}{n.pattern:<10}{n.resonance:>3}{c(n.playing_hz, 9)}"
                f"{c(n.pitch_cents, 8, sign=True)}{c(q1, 7)}{c(h1, 7)}{c(n.harmonicity_rms, 11)}"
                f"{c(n.odd_even_peak_db, 12)}{c(n.cutoff_analytic, 9, 0)}"
                f"{c(n.cutoff_numeric, 8, 0)}{c(n.register_error_cents, 8, sign=True)}"
            )
        s = self.summary()
        lines.append("summary: " + ", ".join(f"{k}={v:.1f}" for k, v in s.items() if v is not None))
        if self.register_hole is not None:
            r = self.register_hole
            lines.append(
                f"register hole suggestion (lowest note, f1={r.fundamental:.1f} Hz, "
                f"ratio {r.ratio}): {r.position * 1e3:.1f} mm from the excitation plane, "
                f"diameter {r.diameter * 1e3:.1f} mm"
            )
        return "\n".join(lines)


def metrics_report(
    instrument: Instrument,
    conditions: PhysicalConditions | None = None,
    targets: TargetSpec | None = None,
    *,
    n_peaks: int = 6,
    synth: bool = False,
) -> MetricsReport:
    """Summarize the playability / timbre metrics of every chart entry.

    Args:
        n_peaks: number of impedance peaks per fingering.
        synth: also run the time-domain synthesizer for spectral predictions (seconds per note;
            first-register notes only).
    """
    air = (conditions or PhysicalConditions()).air()
    params, spec = to_params(instrument)
    fing = fingering_matrix(spec)
    series = default_series(instrument)
    tf = target_frequencies(targets) if targets is not None else {}
    play = np.asarray(playing_frequencies(params, spec, fing, air))
    pk = impedance_peaks(params, spec, fing, air, n_peaks=n_peaks)
    cents = np.asarray(harmonicity_cents(pk.freq, series))
    hrms = np.asarray(harmonicity_score(pk.freq, series))
    oe = np.asarray(odd_even_peak_ratio_db(pk.height_db))
    fc_a = np.asarray(lattice_cutoff(params, fing, air))
    fc_n = lattice_cutoff_numeric(params, fing, air)
    first = np.array([r == 1 for r in spec.resonances])
    reg = np.full(len(first), np.nan)
    if first.any():
        ratio = register_ratio(spec, params)
        reg[first] = np.asarray(
            second_register_error(params, spec, fing[jnp.asarray(first)], air, ratio=ratio)
        )
    notes: list[NoteMetrics] = []
    pf, ph, pq = np.asarray(pk.freq), np.asarray(pk.height_db), np.asarray(pk.q)
    for i, (name, pat, res) in enumerate(
        zip(spec.note_names, spec.patterns, spec.resonances, strict=True)
    ):
        tgt = tf.get(name) if res == 1 else None
        pitch_c = (
            1200.0 * math.log2(play[i] / tgt)
            if tgt is not None and math.isfinite(play[i])
            else None
        )
        spectral = None
        if synth and res == 1:
            from resonant.metrics.spectral import predict_spectrum

            spectral = asdict(predict_spectrum(instrument, name, conditions))
        notes.append(
            NoteMetrics(
                note=name,
                pattern=pat,
                resonance=res,
                target_hz=tgt,
                playing_hz=_f(play[i]),
                pitch_cents=pitch_c,
                peak_freq=[_f(v) for v in pf[i]],
                peak_height_db=[_f(v) for v in ph[i]],
                peak_q=[_f(v) for v in pq[i]],
                harmonicity_cents=[_f(v) for v in cents[i]],
                harmonicity_rms=_f(hrms[i]),
                odd_even_peak_db=_f(oe[i]),
                cutoff_analytic=_f(fc_a[i]),
                cutoff_numeric=_f(fc_n[i]),
                register_error_cents=_f(reg[i]),
                spectral=spectral,
            )
        )
    hole: RegisterHoleSuggestion | None = None
    if first.any():
        idx = np.nonzero(first)[0]
        lowest = int(idx[np.nanargmin(play[idx])])
        hole = suggest_register_hole(params, spec, fing[lowest], air)
    return MetricsReport(
        instrument=instrument.name, series=series, n_peaks=n_peaks, notes=notes, register_hole=hole
    )
