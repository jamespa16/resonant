"""Glue between the GUI and the headless acoustics: one call returns everything the plots need.

No physics here: every number comes from :mod:`resonant.acoustics`, :mod:`resonant.targets` and
(optionally) :mod:`resonant.metrics`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from resonant.project import Project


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


def compute_harmonicity(project: Project, notes: list[str]) -> tuple[dict[str, float] | None, str]:
    """Per-note harmonicity from ``resonant.metrics`` if it exists, else ``(None, reason)``."""
    try:
        import resonant.metrics as metrics
    except ImportError:
        return None, "harmonicity: resonant.metrics is not available yet"
    fn = getattr(metrics, "harmonicity", None)
    if fn is None:
        return None, "harmonicity: resonant.metrics.harmonicity is not available yet"
    try:
        try:
            out = fn(project.instrument, project.conditions)
        except TypeError:
            out = fn(project.instrument)
    except NotImplementedError:
        return None, "harmonicity: not implemented yet"
    except Exception as exc:
        return None, f"harmonicity failed: {exc}"
    if isinstance(out, dict):
        return {str(k): float(v) for k, v in out.items()}, ""
    try:
        arr = np.asarray(out, dtype=float).ravel()
    except (TypeError, ValueError):
        return None, "harmonicity: unrecognised result"
    if arr.size != len(notes):
        return None, "harmonicity: unexpected result shape"
    return dict(zip(notes, (float(a) for a in arr), strict=True)), ""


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
    """Run the forward model on ``project`` (pitch per fingering and, optionally, |Z(f)|)."""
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
