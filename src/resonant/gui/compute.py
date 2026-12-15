"""Glue between the GUI and the headless acoustics: one call returns everything the plots need.

No physics here: every number comes from :mod:`resonant.acoustics`, :mod:`resonant.targets` and
(optionally) :mod:`resonant.metrics`.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from resonant.project import Project

#: Serializes every forward-model call made by the GUI. The live-update worker thread and the
#: compare panel (main thread) can otherwise trace/compile JAX code concurrently, which was
#: observed to deadlock.
JAX_LOCK = threading.RLock()


@dataclass
class AnalysisResult:
    """Forward-model output for the current design."""

    notes: list[str]
    patterns: list[str]
    freqs: NDArray[np.float64]  # Hz grid of the impedance curves (empty if not computed)
    z_mag: NDArray[np.float64]  # (n_notes, n_freqs), Pa s / m^3
    predicted: NDArray[np.float64]  # Hz, NaN if no resonance found
    target: NDArray[np.float64]  # Hz, NaN if the note has no target
    cents: NDArray[np.float64]  # predicted vs target, NaN where undefined
    tolerance: NDArray[np.float64]  # cents
    seconds: float = 0.0
    harmonicity: dict[str, float] | None = None
    harmonicity_message: str = ""
    extra: dict[str, float] = field(default_factory=dict)

    def cents_dict(self) -> dict[str, float]:
        return {n: float(c) for n, c in zip(self.notes, self.cents, strict=True)}


_HARM_JIT: Any = None


def _harmonicity_jit() -> Any:
    """``impedance_peaks`` + ``harmonicity_score`` as one compiled call (spec/series static)."""
    global _HARM_JIT
    if _HARM_JIT is None:
        import jax

        from resonant.metrics import harmonicity_score, impedance_peaks

        def fn(params: Any, fing: Any, air: Any, spec: Any, series: Any) -> Any:
            pk = impedance_peaks(params, spec, fing, air, n_peaks=5)
            return harmonicity_score(pk.freq, series)

        _HARM_JIT = jax.jit(fn, static_argnums=(3, 4))
    return _HARM_JIT


def compute_harmonicity(project: Project, notes: list[str]) -> tuple[dict[str, float] | None, str]:
    """Per-note harmonicity (weighted RMS cents of peaks 2..K) from :mod:`resonant.metrics`.

    Returns ``(None, reason)`` when it cannot be computed.
    """
    inst = project.instrument
    if inst is None:
        return None, "harmonicity: no instrument"
    try:
        from resonant.geometry.flat import fingering_matrix, to_params
        from resonant.metrics import default_series

        with JAX_LOCK:
            params, spec = to_params(inst)
            fing = fingering_matrix(spec)
            air = project.conditions.air()
            score = np.asarray(
                _harmonicity_jit()(params, fing, air, spec, default_series(inst)), dtype=float
            )
    except Exception as exc:  # report any failure in the plot title, never crash the GUI
        return None, f"harmonicity failed: {exc}"
    by_note = dict(zip(spec.note_names, (float(v) for v in score), strict=True))
    return {n: by_note[n] for n in notes if n in by_note}, ""


_Z_JIT: Any = None


def _impedance_jit() -> Any:
    """``impedance_batch`` under ``jax.jit`` (cuts a warm call from ~120 ms to a few ms)."""
    global _Z_JIT
    if _Z_JIT is None:
        import jax

        from resonant.acoustics import impedance_batch

        _Z_JIT = jax.jit(impedance_batch)
    return _Z_JIT


def compute_analysis(
    project: Project,
    *,
    with_impedance: bool = True,
    with_metrics: bool = True,
    fmin: float = 50.0,
    fmax: float = 5000.0,
    n_freqs: int = 500,
) -> AnalysisResult:
    """Run the forward model on ``project`` (pitch per fingering and, optionally, |Z(f)|).

    Thread-safe: holds :data:`JAX_LOCK` for the whole computation.
    """
    with JAX_LOCK:
        return _compute_analysis(
            project,
            with_impedance=with_impedance,
            with_metrics=with_metrics,
            fmin=fmin,
            fmax=fmax,
            n_freqs=n_freqs,
        )


def _compute_analysis(
    project: Project,
    *,
    with_impedance: bool,
    with_metrics: bool,
    fmin: float,
    fmax: float,
    n_freqs: int,
) -> AnalysisResult:
    import jax.numpy as jnp

    from resonant.acoustics import playing_frequencies
    from resonant.geometry.flat import fingering_matrix, to_params
    from resonant.targets import target_frequencies

    t0 = time.perf_counter()
    inst = project.instrument
    if inst is None:
        raise ValueError("project has no instrument")
    air = project.conditions.air()
    params, spec = to_params(inst)
    fing = fingering_matrix(spec)
    notes = list(spec.note_names)
    pred = np.asarray(playing_frequencies(params, spec, fing, air), dtype=float)
    try:
        tf = target_frequencies(project.targets)
    except ValueError:
        tf = {}
    target = np.array([tf.get(n, math.nan) for n in notes], dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        cents = 1200.0 * np.log2(pred / target)
    cents[~np.isfinite(cents)] = np.nan
    tol = np.array([project.targets.tolerance(n) for n in notes], dtype=float)
    if with_impedance:
        freqs = np.geomspace(fmin, fmax, n_freqs)
        z = np.abs(np.asarray(_impedance_jit()(params, fing, jnp.asarray(freqs), air)))
    else:
        freqs = np.zeros(0)
        z = np.zeros((len(notes), 0))
    harm: dict[str, float] | None = None
    msg = ""
    if with_metrics:
        harm, msg = compute_harmonicity(project, notes)
    return AnalysisResult(
        notes=notes,
        patterns=list(spec.patterns),
        freqs=freqs,
        z_mag=z,
        predicted=pred,
        target=target,
        cents=cents,
        tolerance=tol,
        seconds=time.perf_counter() - t0,
        harmonicity=harm,
        harmonicity_message=msg,
    )
