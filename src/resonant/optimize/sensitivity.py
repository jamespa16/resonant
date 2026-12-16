"""Sensitivity and tolerance analysis of a design, and post-print tuning advice.

Physical parameters (all in **mm**, names as in the parameterization):

* ``hole:<name>.position``, ``hole:<name>.diameter``
* ``bore.radius[k]``: a hat-shaped radius change centred on control point ``k`` (``K`` points
  spread uniformly over the bore, see :class:`~resonant.optimize.Parameterization`);
* ``bore.length``: bore length (the bore profile is stretched; for a cylinder this just moves
  the foot). Chimney heights follow the wall as everywhere in the optimizer.

:func:`sensitivity` returns the Jacobian ``d(cents) / d(parameter)`` (cents per mm, forward-mode
AD through the implicit resonance condition) and a ranking. :func:`tolerance_analysis` propagates
random print errors (default ±0.1 mm on holes, ±0.05 mm on the bore, as 1-sigma) both linearly and
by Monte Carlo through the full model. :func:`tuning_suggestions` turns measured pitch errors of
a printed instrument into safe corrections: enlarge holes and trim the foot only (both raise the
pitch, material can only be removed), solved as a bounded least-squares problem on the Jacobian.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray

from resonant.acoustics import playing_frequencies
from resonant.geometry.flat import fingering_matrix
from resonant.optimize.parameterization import (
    Layout,
    Parameterization,
    assemble,
    decode_physical,
)
from resonant.optimize.settings import OptimizerSettings
from resonant.targets import TargetSpec, target_frequencies

if TYPE_CHECKING:
    from resonant.geometry.instrument import Instrument
    from resonant.physics.air import PhysicalConditions

__all__ = [
    "DEFAULT_TOLERANCES_MM",
    "SensitivityReport",
    "ToleranceReport",
    "TuningSuggestion",
    "sensitivity",
    "tolerance_analysis",
    "tuning_suggestions",
]

_MM = 1e-3

#: Default 1-sigma print errors per parameter kind, mm.
DEFAULT_TOLERANCES_MM: dict[str, float] = {
    "position": 0.1,
    "diameter": 0.1,
    "bore.radius": 0.05,
    "bore.length": 0.1,
}


def _cents(pvec: Array, data: dict[str, Any], sdata: dict[str, Any], layout: Layout) -> Array:
    h = layout.n_holes
    k = layout.n_control
    phys = decode_physical(sdata["theta0"], data, layout)
    phys["hole_x"] = pvec[:h] * _MM
    phys["bore_off"] = pvec[2 * h : 2 * h + k] * _MM
    phys["length"] = pvec[2 * h + k] * _MM
    params = assemble(phys, data, layout, hole_d=pvec[h : 2 * h] * _MM)
    f = playing_frequencies(params, layout.spec, sdata["fingerings"], sdata["air"])
    return 1200.0 * jnp.log2(f / sdata["target"])


_cents_jit = partial(jax.jit, static_argnames=("layout",))(_cents)


@partial(jax.jit, static_argnames=("layout",))
def _jacobian(
    pvec: Array, data: dict[str, Any], sdata: dict[str, Any], layout: Layout
) -> tuple[Array, Array]:
    return _cents(pvec, data, sdata, layout), jax.jacfwd(_cents)(pvec, data, sdata, layout)


@dataclass
class _Problem:
    par: Parameterization
    sdata: dict[str, Any]
    p0: NDArray[np.float64]
    names: list[str]
    kinds: list[str]
    mask: NDArray[np.bool_]

    def cents(self, pvec: NDArray[np.float64]) -> NDArray[np.float64]:
        out = _cents_jit(jnp.asarray(pvec), self.par.data, self.sdata, self.par.layout)
        return np.asarray(out, dtype=float)


def _problem(
    instrument: Instrument,
    targets: TargetSpec | None,
    conditions: PhysicalConditions | None,
    bore_control_points: int,
) -> _Problem:
    from resonant.physics.air import PhysicalConditions

    settings = OptimizerSettings(bore_control_points=bore_control_points)
    par = Parameterization(instrument, targets, settings)
    spec = par.spec
    if targets is not None:
        tf = target_frequencies(targets)
        tgt = np.array([tf.get(n, np.nan) for n in spec.note_names])
    else:
        tgt = np.full(spec.n_notes, np.nan)
    mask = np.isfinite(tgt)
    if not mask.any():  # no targets: report cents relative to the current prediction
        from resonant.acoustics.analysis import analyze_instrument

        tgt = np.array([r.predicted for r in analyze_instrument(instrument, None, conditions)])
        mask = np.isfinite(tgt)
    sdata = {
        "theta0": jnp.asarray(par.theta0),
        "fingerings": fingering_matrix(spec),
        "air": (conditions or PhysicalConditions()).air(),
        "target": jnp.asarray(np.where(mask, tgt, 1.0)),
    }
    phys = par.physical(par.theta0)
    h, k = par.layout.n_holes, par.layout.n_control
    p0 = np.concatenate(
        [
            np.asarray(phys["hole_x"]) / _MM,
            np.asarray(phys["hole_d"]) / _MM,
            np.asarray(phys["bore_off"]) / _MM,
            [float(phys["length"]) / _MM],
        ]
    )
    labels = [par.layout.names[j].split(".")[0] for j in range(h)]
    names = [f"{lab}.position" for lab in labels] + [f"{lab}.diameter" for lab in labels]
    names += [f"bore.radius[{i}]" for i in range(k)] + ["bore.length"]
    kinds = ["position"] * h + ["diameter"] * h + ["bore.radius"] * k + ["bore.length"]
    return _Problem(par, sdata, p0, names, kinds, mask)


@dataclass
class SensitivityReport:
    """Jacobian of the pitch errors w.r.t. physical parameters.

    Attributes:
        notes: note names (rows).
        parameters: parameter names (columns), see the module docstring.
        kinds: ``"position" | "diameter" | "bore.radius" | "bore.length"`` per column.
        values_mm: current parameter values, mm (bore radii: offsets, 0).
        jacobian: ``(N, P)`` d(cents)/d(parameter), cents per mm.
        cents: ``(N,)`` current pitch errors (NaN for notes without target / resonance).
    """

    notes: list[str]
    parameters: list[str]
    kinds: list[str]
    values_mm: NDArray[np.float64]
    jacobian: NDArray[np.float64]
    cents: NDArray[np.float64]
    _problem: Any = field(default=None, repr=False)

    def ranked(self, top: int | None = None) -> list[tuple[str, float, float]]:
        """Parameters by RMS sensitivity over notes: ``(name, rms cents/mm, max |cents/mm|)``."""
        jac = np.nan_to_num(self.jacobian)
        rms = np.sqrt(np.mean(jac**2, axis=0))
        mx = np.max(np.abs(jac), axis=0)
        order = np.argsort(-rms)
        rows = [(self.parameters[i], float(rms[i]), float(mx[i])) for i in order]
        return rows[:top] if top else rows

    def table(self, top: int = 10) -> str:
        """Human-readable ranking of the most sensitive parameters."""
        lines = [f"{'parameter':<24} {'rms c/mm':>9} {'max c/mm':>9}"]
        for name, rms, mx in self.ranked(top):
            lines.append(f"{name:<24} {rms:9.2f} {mx:9.2f}")
        return "\n".join(lines)


def sensitivity(
    instrument: Instrument,
    targets: TargetSpec | None = None,
    conditions: PhysicalConditions | None = None,
    *,
    bore_control_points: int = 5,
) -> SensitivityReport:
    """Jacobian d(cents)/d(parameter in mm) of every charted note (see module docstring)."""
    prob = _problem(instrument, targets, conditions, bore_control_points)
    c, jac = _jacobian(jnp.asarray(prob.p0), prob.par.data, prob.sdata, prob.par.layout)
    cents = np.where(prob.mask, np.asarray(c), np.nan)
    return SensitivityReport(
        notes=list(prob.par.spec.note_names),
        parameters=prob.names,
        kinds=prob.kinds,
        values_mm=prob.p0,
        jacobian=np.asarray(jac, dtype=float),
        cents=cents,
        _problem=prob,
    )


@dataclass
class ToleranceReport:
    """Expected pitch spread caused by print errors.

    Attributes:
        notes: note names.
        sigmas_mm: 1-sigma error per parameter, mm.
        linear_std: ``(N,)`` std of the cents error by linear propagation.
        mc_std: ``(N,)`` std from Monte Carlo through the full model.
        mc_p95: ``(N,)`` 95th percentile of ``|cents - nominal|``.
        n_samples: Monte Carlo sample count.
        contributions: ``(N, P)`` linear variance contribution of each parameter, cents^2.
    """

    notes: list[str]
    sigmas_mm: NDArray[np.float64]
    linear_std: NDArray[np.float64]
    mc_std: NDArray[np.float64]
    mc_p95: NDArray[np.float64]
    n_samples: int
    contributions: NDArray[np.float64]

    def table(self) -> str:
        lines = [f"{'note':<5} {'lin σ':>7} {'MC σ':>7} {'MC p95':>7}  (cents)"]
        for i, n in enumerate(self.notes):
            lines.append(
                f"{n:<5} {self.linear_std[i]:7.2f} {self.mc_std[i]:7.2f} {self.mc_p95[i]:7.2f}"
            )
        return "\n".join(lines)


def tolerance_analysis(
    report: SensitivityReport,
    tolerances_mm: dict[str, float] | None = None,
    *,
    n_samples: int = 200,
    seed: int = 0,
) -> ToleranceReport:
    """Pitch spread from print errors (Gaussian, 1-sigma ``tolerances_mm`` per parameter kind).

    Args:
        report: from :func:`sensitivity` (supplies the Jacobian and the model).
        tolerances_mm: overrides of :data:`DEFAULT_TOLERANCES_MM` by kind or parameter name.
        n_samples: Monte Carlo samples through the full model (0 to skip).
        seed: RNG seed.
    """
    tol = {**DEFAULT_TOLERANCES_MM, **(tolerances_mm or {})}
    sig = np.array(
        [
            tol.get(name, tol.get(kind, 0.0))
            for name, kind in zip(report.parameters, report.kinds, strict=True)
        ],
        dtype=float,
    )
    jac = np.nan_to_num(report.jacobian)
    contrib = (jac * sig) ** 2
    lin = np.sqrt(contrib.sum(axis=1))
    prob: _Problem = report._problem
    nominal = prob.cents(prob.p0)
    rng = np.random.default_rng(seed)
    devs = []
    for _ in range(int(n_samples)):
        p = prob.p0 + sig * rng.standard_normal(len(sig))
        devs.append(prob.cents(p) - nominal)
    if devs:
        d = np.asarray(devs)
        mc_std = np.nanstd(d, axis=0)
        mc_p95 = np.nanpercentile(np.abs(d), 95, axis=0)
    else:
        mc_std = mc_p95 = np.full(len(report.notes), np.nan)
    return ToleranceReport(
        notes=report.notes,
        sigmas_mm=sig,
        linear_std=lin,
        mc_std=mc_std,
        mc_p95=mc_p95,
        n_samples=int(n_samples),
        contributions=contrib,
    )


@dataclass
class TuningSuggestion:
    """Post-print corrections (enlarge holes / trim the foot) for measured pitch errors.

    Attributes:
        enlarge_mm: ``{hole: diameter increase, mm}`` (only holes worth drilling, > 0.05 mm).
        trim_foot_mm: length to remove from the foot, mm.
        predicted_cents: ``{note: cents after the corrections}`` (linear prediction).
        measured_cents: the input.
        notes_left_flat_or_sharp: notes still outside ``tolerance`` after the correction (sharp
            notes cannot be fixed by removing material).
    """

    enlarge_mm: dict[str, float]
    trim_foot_mm: float
    predicted_cents: dict[str, float]
    measured_cents: dict[str, float]
    notes_left_flat_or_sharp: list[str]

    def summary(self) -> str:
        lines = []
        for h, v in self.enlarge_mm.items():
            lines.append(f"enlarge {h} by {v:.2f} mm (diameter)")
        if self.trim_foot_mm > 0.05:
            lines.append(f"trim the foot by {self.trim_foot_mm:.2f} mm")
        if not lines:
            lines.append("no safe correction improves the tuning")
        for n, c in self.predicted_cents.items():
            lines.append(f"  {n:<5} {self.measured_cents[n]:+7.1f} -> {c:+7.1f} cents")
        return "\n".join(lines)


def tuning_suggestions(
    instrument: Instrument,
    measured_cents: dict[str, float],
    *,
    conditions: PhysicalConditions | None = None,
    max_enlarge_mm: float = 2.0,
    max_trim_mm: float = 10.0,
    tolerance: float = 5.0,
    report: SensitivityReport | None = None,
    targets: TargetSpec | None = None,
    ridge_weight: float = 1e-2,
) -> TuningSuggestion:
    """Suggest safe corrections for measured pitch errors (measured - target, cents per note).

    Solves ``min || measured + J_d dd - J_L dt ||^2`` over the hole-diameter increases ``dd`` in
    ``[0, max_enlarge_mm]`` (capped by the ergonomic maximum) and the foot trim ``dt`` in
    ``[0, max_trim_mm]`` (``scipy.optimize.lsq_linear``), using the Jacobian at the nominal
    design, plus a small ridge ``ridge_weight * |x|^2`` (cents^2 per mm^2) that picks the smallest
    correction when several fit. Notes not in ``measured_cents`` are unconstrained.
    """
    from scipy.optimize import lsq_linear

    rep = report or sensitivity(instrument, targets, conditions)
    rows = [i for i, n in enumerate(rep.notes) if n in measured_cents]
    if not rows:
        raise ValueError("no measured note matches the fingering chart")
    cols = [i for i, k in enumerate(rep.kinds) if k == "diameter"]
    len_col = rep.kinds.index("bore.length")
    jac = np.nan_to_num(rep.jacobian[np.ix_(rows, cols)])
    jl = -np.nan_to_num(rep.jacobian[rows, len_col])[:, None]  # trimming shortens the bore
    a = np.hstack([jac, jl])
    b = -np.array([measured_cents[rep.notes[i]] for i in rows], dtype=float)
    d_now = rep.values_mm[cols]
    d_max = (targets.ergonomics if targets else _default_ergo()).resolved().max_hole_diameter
    ub_d = np.maximum(np.minimum(max_enlarge_mm, d_max / _MM - d_now), 0.0) + 1e-9
    ub = np.concatenate([ub_d, [max_trim_mm]])
    # small ridge: among equally good corrections prefer the smallest
    ridge = math.sqrt(ridge_weight) * np.eye(a.shape[1])
    sol = lsq_linear(
        np.vstack([a, ridge]),
        np.concatenate([b, np.zeros(a.shape[1])]),
        bounds=(np.zeros(len(ub)), ub),
    )
    x = np.asarray(sol.x)
    pred = -b + a @ x
    enlarge = {
        rep.parameters[c].removeprefix("hole:").removesuffix(".diameter"): float(v)
        for c, v in zip(cols, x[:-1], strict=True)
        if v > 0.05
    }
    predicted = {rep.notes[i]: float(p) for i, p in zip(rows, pred, strict=True)}
    left = [n for n, c in predicted.items() if not math.isfinite(c) or abs(c) > tolerance]
    return TuningSuggestion(
        enlarge_mm=enlarge,
        trim_foot_mm=float(x[-1]),
        predicted_cents=predicted,
        measured_cents={rep.notes[i]: float(measured_cents[rep.notes[i]]) for i in rows},
        notes_left_flat_or_sharp=left,
    )


def _default_ergo() -> Any:
    from resonant.targets import Ergonomics

    return Ergonomics()
