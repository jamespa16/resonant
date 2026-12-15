"""Mapping of the user-facing timbre controls onto metric targets, and the timbre loss.

.. warning::

   **Research-risk heuristic.** The mapping below is a first guess based on the standard
   woodwind-acoustics rules of thumb (Benade 1976; Fletcher & Rossing 1998; Chaigne & Kergomard
   2016). The neutral values and the span of every control (the constants ``NEUTRAL_*`` /
   ``SPAN_*``) are *uncalibrated*: they have not been validated by listening tests or against
   measured instruments, and the relation between the impedance-based features and perceived
   timbre is only qualitative. Expect to iterate on them (ROADMAP Phase 2). The tests only check
   that the loss responds in the right direction.

Controls (``TargetSpec.timbre``, each in [-1, 1]; a control that is exactly 0 is ignored):

``brightness`` (dark ... bright)
    Higher Benade lattice cutoff relative to the note range gives a brighter tone (above the
    cutoff the holes leak and the upper partials radiate), and so does a flatter spectral tilt
    of the impedance peak heights. Features: ``log2(mean cutoff / highest note frequency)`` and
    the least-squares slope (dB per octave) of the peak height versus ``log2 f``.
``reediness`` (pure ... reedy)
    A reedy sound has many strongly supported, well aligned upper partials; a pure sound
    few. Feature: the "partial support" ``mean_k exp(-(c_k / 40 cents)^2) min(1, 10^((H_k - H_1)
    / 20))`` over peaks ``k >= 2`` (``c_k``: harmonicity deviation, ``H_k``: peak height in dB).
    The odd/even balance (``odd_even_peak_ratio_db``) is reported but is a property of the bore
    family (cylindrical reeds are inherently odd) and is not targeted.
``resistance`` (free ... resistant)
    Tall, sharp peaks give a free-blowing, responsive instrument; low, broad ones a resistant
    one. Feature ("freeness"): ``0.5 (mean H - 20 dB) / 10 dB + 0.5 log2(mean Q / 30)``, targeted at
    ``-resistance``.

Each active control contributes the squared normalised distance between the feature and its
target ``neutral + control * span``. :func:`timbre_loss` returns ``timbre.weight`` times the sum.
It is differentiable w.r.t. the instrument parameters and has the signature the optimizer's
term registry expects, ``fn(params, spec, project, air) -> scalar``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from resonant.geometry.flat import InstrumentParams, InstrumentSpec, fingering_matrix, to_params
from resonant.metrics.cutoff import lattice_cutoff
from resonant.metrics.harmonicity import Series, default_series, harmonicity_cents
from resonant.metrics.peaks import impedance_peaks
from resonant.physics.air import AirProperties
from resonant.targets import Timbre, target_frequencies

__all__ = [
    "TimbreFeatures",
    "TimbreTargets",
    "register_with_optimizer",
    "timbre_features",
    "timbre_loss",
    "timbre_targets",
]

# Neutral feature values and spans (uncalibrated; see the module docstring).
NEUTRAL_CUTOFF_LOG2 = float(np.log2(1.5))  # cutoff / top note frequency = 1.5
SPAN_CUTOFF_LOG2 = 1.0  # one octave per unit of brightness
NEUTRAL_TILT = -10.0  # dB per octave
SPAN_TILT = 8.0
NEUTRAL_SUPPORT = 0.3
SPAN_SUPPORT = 0.25
NEUTRAL_HEIGHT_DB = 20.0
NEUTRAL_Q = 30.0
HEIGHT_SCALE_DB = 10.0
ALIGN_WIDTH_CENTS = 40.0
N_PEAKS = 5


class TimbreFeatures(NamedTuple):
    """Instrument-level features (scalars; NaN if they cannot be evaluated)."""

    cutoff_log2: Array  # log2(mean analytic cutoff / highest note frequency)
    tilt: Array  # dB/octave slope of the peak heights
    support: Array  # partial support in [0, 1]
    freeness: Array  # free-blowing index (higher = freer)


class TimbreTargets(NamedTuple):
    """Feature targets for a :class:`~resonant.targets.Timbre` (``None`` = control is 0)."""

    cutoff_log2: float | None
    tilt: float | None
    support: float | None
    freeness: float | None


def timbre_targets(timbre: Timbre) -> TimbreTargets:
    """Map the user controls to feature targets (see the module docstring)."""
    b, r, s = timbre.brightness, timbre.reediness, timbre.resistance
    return TimbreTargets(
        cutoff_log2=NEUTRAL_CUTOFF_LOG2 + SPAN_CUTOFF_LOG2 * b if b != 0.0 else None,
        tilt=NEUTRAL_TILT + SPAN_TILT * b if b != 0.0 else None,
        support=NEUTRAL_SUPPORT + SPAN_SUPPORT * r if r != 0.0 else None,
        freeness=-s if s != 0.0 else None,
    )


def _nanmean(x: Array) -> Array:
    ok = jnp.isfinite(x)
    return jnp.where(ok.any(), jnp.sum(jnp.where(ok, x, 0.0)) / jnp.maximum(ok.sum(), 1), jnp.nan)


def timbre_features(
    params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: ArrayLike,
    air: AirProperties,
    *,
    series: Series = "all",
    f_top: float | Array | None = None,
    n_peaks: int = N_PEAKS,
) -> TimbreFeatures:
    """Timbre features of an instrument over the given (first-register) fingerings."""
    pk = impedance_peaks(params, spec, fingerings, air, n_peaks=n_peaks)
    valid = jnp.isfinite(pk.freq) & jnp.isfinite(pk.height_db)
    freq = jnp.where(valid, pk.freq, 1.0)
    hdb = jnp.where(valid, pk.height_db, 0.0)
    # brightness: cutoff relative to note range, tilt of the peak heights
    fc = lattice_cutoff(params, fingerings, air)
    top = jnp.max(pk.freq[:, 0]) if f_top is None else jnp.asarray(f_top)
    cutoff_log2 = jnp.log2(_nanmean(fc) / top)
    x = jnp.where(valid, jnp.log2(freq / freq[:, :1]), 0.0)
    w = valid.astype(float)
    wsum = jnp.maximum(w.sum(axis=1), 1.0)
    xm = (w * x).sum(axis=1) / wsum
    ym = (w * hdb).sum(axis=1) / wsum
    sxx = (w * (x - xm[:, None]) ** 2).sum(axis=1)
    sxy = (w * (x - xm[:, None]) * (hdb - ym[:, None])).sum(axis=1)
    tilt_n = jnp.where(sxx > 1e-9, sxy / jnp.maximum(sxx, 1e-9), jnp.nan)
    # reediness: partial support
    cents = harmonicity_cents(freq, series)
    align = jnp.exp(-((cents / ALIGN_WIDTH_CENTS) ** 2))
    rel = jnp.minimum(1.0, 10.0 ** ((hdb - hdb[:, :1]) / 20.0))
    sup = align * rel
    sw = w[:, 1:]
    support_n = jnp.where(
        sw.sum(axis=1) > 0, (sw * sup[:, 1:]).sum(axis=1) / jnp.maximum(sw.sum(axis=1), 1.0), 0.0
    )
    # resistance: freeness from heights and Q
    hbar = (w * hdb).sum(axis=1) / wsum
    logq = jnp.log2(jnp.where(valid, pk.q, 1.0))
    qbar = (w * logq).sum(axis=1) / wsum
    free_n = 0.5 * (hbar - NEUTRAL_HEIGHT_DB) / HEIGHT_SCALE_DB + 0.5 * (qbar - jnp.log2(NEUTRAL_Q))
    return TimbreFeatures(
        cutoff_log2=cutoff_log2,
        tilt=_nanmean(tilt_n),
        support=jnp.mean(support_n),
        freeness=jnp.mean(free_n),
    )


def _term(feature: Array, target: float | None, scale: float) -> Array:
    if target is None:
        return jnp.zeros(())
    d = (feature - target) / scale
    return jnp.where(jnp.isfinite(d), d**2, 0.0)


def timbre_loss(params: InstrumentParams, spec: Any, project: Any, air: AirProperties) -> Array:
    """Scalar timbre loss of ``params`` for the controls in ``project.targets.timbre``.

    Differentiable; 0 when all controls are 0. ``spec`` may be the static
    :class:`~resonant.geometry.flat.InstrumentSpec` (as the optimizer passes it) or anything
    else, in which case the spec is rebuilt from ``project.instrument``. The result is multiplied
    by ``timbre.weight``. See the module docstring: this is an uncalibrated heuristic.
    """
    timbre: Timbre = project.targets.timbre
    tgt = timbre_targets(timbre)
    if all(t is None for t in tgt):
        return jnp.zeros(())
    inst = project.instrument
    if not isinstance(spec, InstrumentSpec):
        if inst is None:
            raise ValueError("timbre_loss needs project.instrument to build the spec")
        spec = to_params(inst)[1]
    series = default_series(inst)
    idx = [i for i, r in enumerate(spec.resonances) if r == 1]
    with jax.ensure_compile_time_eval():  # spec is static: keep this concrete under jit
        fing = np.asarray(fingering_matrix(spec))[idx]
    names = [spec.note_names[i] for i in idx]
    freqs = target_frequencies(project.targets)
    f_top = max((freqs[n] for n in names if n in freqs), default=None)
    feat = timbre_features(params, spec, fing, air, series=series, f_top=f_top)
    loss = (
        _term(feat.cutoff_log2, tgt.cutoff_log2, SPAN_CUTOFF_LOG2)
        + 0.5 * _term(feat.tilt, tgt.tilt, SPAN_TILT)
        + _term(feat.support, tgt.support, SPAN_SUPPORT)
        + _term(feat.freeness, tgt.freeness, 1.0)
    )
    return timbre.weight * loss


def register_with_optimizer() -> bool:
    """Register :func:`timbre_loss` as the ``"timbre"`` term of ``resonant.optimize``.

    Returns ``True`` if the optimizer exposes ``register_term(name, fn)`` and the term was
    registered, ``False`` otherwise (the optimizer is optional for this package).
    """
    try:
        from resonant import optimize

        register = getattr(optimize, "register_term", None)
        if register is None:
            return False
        register("timbre", timbre_loss, replace=True)
    except (ImportError, AttributeError):
        return False
    return True
