"""Objective function for inverse design: a weighted sum of loss terms.

Built-in terms (weights from :data:`DEFAULT_WEIGHTS`, overridden by ``settings.weights``)
    ``pitch``            mean over target notes of ``(cents / tolerance)^2`` (or a smooth hinge
                         with ``settings.extra["pitch_loss"] = "hinge"``); first and second
                         registers alike, per-note tolerances from the targets. A note whose
                         resonance is not found (NaN frequency) costs :data:`MISSING_NOTE_COST`
                         instead (finite, gradient-safe).
    ``smoothness``       squared second differences of the bore radius offsets, mm^2.
    ``hole_uniformity``  variance of the finger-hole diameters, mm^2.
    ``ergonomics``       squared excess (mm) of adjacent-hole spans (centre to centre) over
                         ``max_finger_span``, squared shortfall (mm) of adjacent-hole gaps
                         (rim to rim) under ``min_finger_gap``, and squared excess of each
                         hand's span over ``max_hand_span``. Hands are inferred from
                         hole names (``L*`` left, ``R*`` right; thumb holes ``T``/``LT``/``RT``
                         excluded); without such names the finger holes are split in halves.
    ``manufacturing``    squared deficits (mm) of: wall thickness (outer radius minus bore
                         radius, ``extra["min_wall"]``, default 0.95 ``body.wall_thickness``), web
                         between hole edges on the same side (``extra["min_web"]``, 2 mm), and
                         hole diameter over ``extra["max_hole_bore_ratio"]`` (0.8) x the local
                         bore diameter.
    ``voicing``          fipple heads (not vessel flutes) only, else 0: mean over target notes of
                         the squared excess, in octaves of pressure (``log2``), of the blowing
                         pressure that puts the note at the optimal jet phase
                         (:func:`resonant.geometry.voicing.blowing_pressure`) outside
                         ``[extra["blowing_pressure_min"], extra["blowing_pressure_max"]]``
                         (default :data:`resonant.geometry.voicing.BLOWING_PRESSURE`), plus a weak
                         pull (:data:`VOICING_PRIOR`) of window length / flue height and window
                         width / bore diameter towards their typical values, and of the notes'
                         pressure range towards the middle of the band (log scale).

Pluggable terms
    ``register_term(name, fn, *, weight=1.0)`` adds a term to every objective built afterwards
    (built-in names cannot be reused). The contract for ``fn``::

        fn(params: InstrumentParams, spec: InstrumentSpec, project: Project,
           air: AirProperties) -> jax.Array  # 0-d, float64

    * ``params`` is the decoded design (traced: ``fn`` must be pure JAX, differentiable,
      ``jit``- and ``vmap``-safe: no Python control flow on values, no NumPy on ``params``).
    * ``spec`` is static (hashable): note names, patterns, resonances, hole names.
    * ``project`` is the :class:`~resonant.project.Project` being optimised (constant; use it for
      targets such as ``project.targets.timbre``). Do not mutate it.
    * ``air`` is the :class:`~resonant.physics.AirProperties` pytree of the project conditions.
    * Return a non-negative scalar of order 1 when the goal is "about met"; the weight is
      ``settings.weights.get(name, weight)`` and a zero weight skips the term entirely.
    * NaN/inf results are replaced by :data:`MISSING_NOTE_COST` (gradient zeroed), so a term
      should still avoid producing them.
    The term appears in ``OptimizationResult.info["terms"]`` under its name. Registration is
    global and affects objectives built after the call; jitted objectives are cached per
    ``(layout, terms, weights, project)``.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from resonant.acoustics import playing_frequencies
from resonant.geometry.fingering import FingeringChart
from resonant.geometry.flat import InstrumentParams, InstrumentSpec, fingering_matrix
from resonant.geometry.voicing import (
    BLOWING_PRESSURE,
    WINDOW_TO_BORE,
    WINDOW_TO_FLUE,
    blowing_pressure,
)
from resonant.optimize.parameterization import (
    Layout,
    Parameterization,
    _bore_arrays,
    _radius_at,
    assemble,
    decode_physical,
)
from resonant.optimize.settings import OptimizerSettings
from resonant.physics.air import AirProperties
from resonant.targets import target_frequencies

if TYPE_CHECKING:
    from resonant.project import Project

__all__ = [
    "BUILTIN_TERMS",
    "DEFAULT_WEIGHTS",
    "MISSING_NOTE_COST",
    "VOICING_PRIOR",
    "Objective",
    "TermFn",
    "hand_groups",
    "pitch_loss",
    "register_term",
    "registered_terms",
    "unregister_term",
]

TermFn = Callable[[InstrumentParams, InstrumentSpec, "Project", AirProperties], Array]
"""Signature of a pluggable loss term, see the module docstring."""

#: Default weights of the built-in terms.
DEFAULT_WEIGHTS: dict[str, float] = {
    "pitch": 1.0,
    "smoothness": 0.1,
    "hole_uniformity": 1e-3,
    "ergonomics": 10.0,
    "manufacturing": 10.0,
    "voicing": 1.0,
}
BUILTIN_TERMS = tuple(DEFAULT_WEIGHTS)

#: Weight, inside the ``voicing`` term, of the pull towards typical fipple proportions: a ratio
#: at the edge of its range costs about ``VOICING_PRIOR / 4``.
VOICING_PRIOR = 0.1

#: Cost of a note whose resonance is missing (per note, before averaging), and of a NaN term.
MISSING_NOTE_COST = 1.0e3

_MM = 1e-3
_REGISTRY: dict[str, tuple[TermFn, float]] = {}


def register_term(name: str, fn: TermFn, *, weight: float = 1.0, replace: bool = False) -> None:
    """Register an extra loss term ``fn(params, spec, project, air) -> scalar``.

    Args:
        name: term name (key in ``settings.weights`` and in reports).
        fn: the term, see the module docstring for the contract.
        weight: default weight when ``settings.weights`` has no entry for ``name``.
        replace: allow overwriting an existing registration.
    """
    if name in DEFAULT_WEIGHTS:
        raise ValueError(f"{name!r} is a built-in term")
    if name in _REGISTRY and not replace:
        raise ValueError(f"term {name!r} already registered (pass replace=True)")
    _REGISTRY[name] = (fn, float(weight))


def unregister_term(name: str) -> None:
    """Remove a registered term (no error if absent)."""
    _REGISTRY.pop(name, None)


def registered_terms() -> dict[str, tuple[TermFn, float]]:
    """Copy of the registry: ``{name: (fn, default_weight)}``."""
    return dict(_REGISTRY)


_THUMB = re.compile(r"^(T|LT|RT|TH)\d*$", re.IGNORECASE)


def hand_groups(spec: InstrumentSpec) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """``(left, right)`` finger-hole indices (sorted by position) inferred from hole names.

    ``L<n>`` holes are left hand, ``R<n>`` right hand, thumb holes are excluded. Without such
    names the finger holes are split in halves (upper half = left hand).
    """
    finger = [j for j, k in enumerate(spec.hole_kinds) if k == "finger"]
    names = [spec.hole_names[j] for j in finger]
    left = tuple(j for j, n in zip(finger, names, strict=True) if re.match(r"^L\d+$", n or ""))
    right = tuple(j for j, n in zip(finger, names, strict=True) if re.match(r"^R\d+$", n or ""))
    if left or right:
        return left, right
    usable = [j for j, n in zip(finger, names, strict=True) if not _THUMB.match(n or "")]
    half = (len(usable) + 1) // 2
    return tuple(usable[:half]), tuple(usable[half:])


@dataclass(frozen=True, eq=False)
class _ProjectRef:
    """Hashable handle on a project (equality by serialised content)."""

    project: Project
    key: str = field(default="")

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ProjectRef) and other.key == self.key


@dataclass(frozen=True)
class _Config:
    weights: tuple[tuple[str, float], ...]
    extra_terms: tuple[tuple[str, TermFn, float], ...]
    project: _ProjectRef
    pitch_loss: str
    hands: tuple[tuple[int, ...], ...]
    web_pairs: tuple[tuple[int, int], ...]
    #: spec handed to pluggable terms when a chart override is active (else the layout spec)
    term_spec: InstrumentSpec | None = None
    #: resonances come from ``odata`` (chart override) instead of the static spec
    dynamic_resonances: bool = False
    #: the excitation is a fipple head (the ``voicing`` term applies)
    fipple: bool = False


def _smooth_abs(x: Array, eps: float = 1e-3) -> Array:
    return jnp.sqrt(x * x + eps * eps)


def _sq_relu(x: Array) -> Array:
    return jnp.sum(jnp.square(jnp.maximum(x, 0.0)))


def pitch_loss(
    freqs: Array, target: Array, tol: Array, mask: Array, kind: str = "squared"
) -> tuple[Array, Array]:
    """``(loss, cents)`` of the pitch term; NaN frequencies cost :data:`MISSING_NOTE_COST`.

    ``mask`` (0/1) selects the notes with a target; NaNs never reach the gradient.
    """
    found = jnp.isfinite(freqs)
    f_safe = jnp.where(found, freqs, target)
    cents = 1200.0 * jnp.log2(f_safe / target)
    r = cents / tol
    if kind == "hinge":
        s = 4.0
        per = jnp.square(jax.nn.softplus(s * (_smooth_abs(r) - 1.0)) / s) + 0.01 * r * r
    else:
        per = r * r
    per = jnp.where(found, per, MISSING_NOTE_COST)
    return jnp.sum(mask * per) / jnp.maximum(jnp.sum(mask), 1.0), cents


def _voicing(params: InstrumentParams, odata: dict[str, Any], air: AirProperties) -> Array:
    exc = params.excitation
    p = blowing_pressure(odata["target"], exc["window_length"], air.rho)
    over = jnp.log2(p / odata["blowing_pressure_max"])
    under = jnp.log2(odata["blowing_pressure_min"] / p)
    per = jnp.square(jnp.maximum(over, 0.0)) + jnp.square(jnp.maximum(under, 0.0))
    mask = odata["mask"]
    band = jnp.sum(mask * per) / jnp.maximum(jnp.sum(mask), 1.0)
    # the notes' pressure range centred in the band (log scale) leaves the most room either way
    lo = jnp.log2(odata["blowing_pressure_min"])
    hi = jnp.log2(odata["blowing_pressure_max"])
    logs = jnp.log2(p)
    on = mask > 0
    mid = 0.5 * (jnp.max(jnp.where(on, logs, -jnp.inf)) + jnp.min(jnp.where(on, logs, jnp.inf)))
    centre = jnp.where(jnp.any(on), (mid - 0.5 * (lo + hi)) / (0.5 * (hi - lo)), 0.0)
    q_lo, q_typ, q_hi = WINDOW_TO_FLUE
    b_lo, b_typ, b_hi = WINDOW_TO_BORE
    q = exc["window_length"] / exc["windway_height"]
    frac = exc["window_width"] / (2.0 * params.bore_r0[0])
    prior = jnp.square((q - q_typ) / (q_hi - q_lo)) + jnp.square((frac - b_typ) / (b_hi - b_lo))
    return band + VOICING_PRIOR * (prior + jnp.square(centre))


def _terms(
    theta: Array, data: dict[str, Any], odata: dict[str, Any], layout: Layout, cfg: _Config
) -> tuple[dict[str, Array], Array]:
    spec = layout.spec
    phys = decode_physical(theta, data, layout)
    params = assemble(phys, data, layout)
    air: AirProperties = odata["air"]
    w = dict(cfg.weights)
    out: dict[str, Array] = {}
    # --- pitch
    freqs = playing_frequencies(
        params,
        spec,
        odata["fingerings"],
        air,
        resonances=odata["resonances"] if cfg.dynamic_resonances else None,
    )
    target = odata["target"]
    mask = odata["mask"]
    out["pitch"], cents = pitch_loss(freqs, target, odata["tol"], mask, cfg.pitch_loss)
    # --- regularizers
    off = phys["bore_off"] / _MM
    out["smoothness"] = (
        jnp.sum(jnp.square(jnp.diff(off, n=2))) if off.shape[0] >= 3 else jnp.zeros(())
    )
    finger = np.asarray([k == "finger" for k in spec.hole_kinds], dtype=bool)
    d_mm = 2.0 * params.hole_radius / _MM
    if finger.sum() >= 2:
        out["hole_uniformity"] = jnp.var(d_mm[np.flatnonzero(finger)])
    else:
        out["hole_uniformity"] = jnp.zeros(())
    # --- ergonomics
    x_mm = params.hole_x / _MM
    rad_mm = params.hole_radius / _MM
    ergo = jnp.zeros(())
    for hand in cfg.hands:
        if len(hand) >= 2:
            xs = x_mm[np.asarray(hand)]
            rs = rad_mm[np.asarray(hand)]
            spans = jnp.diff(xs)
            ergo = ergo + _sq_relu(spans - odata["max_finger_span"])
            ergo = ergo + _sq_relu(odata["min_finger_gap"] - (spans - rs[:-1] - rs[1:]))
            ergo = ergo + _sq_relu(xs[-1] - xs[0] - odata["max_hand_span"])
    out["ergonomics"] = ergo
    # --- manufacturing
    bore_x, r0, r1 = _bore_arrays(phys["length"], phys["bore_off"], data, phys.get("flare"))
    r_all = jnp.concatenate([r0, r1])
    outer = params.outer_radius
    if spec.follow_bore:  # the body widens around a bell: never thinner than the wall
        outer = jnp.maximum(outer, r_all + spec.wall_thickness)
    wall = (outer - r_all) / _MM
    manu = _sq_relu(odata["min_wall"] - wall)
    for a, b in cfg.web_pairs:
        web = x_mm[b] - x_mm[a] - rad_mm[a] - rad_mm[b]
        manu = manu + _sq_relu(odata["min_web"] - web)
    if layout.n_holes:
        rb_mm = _radius_at(bore_x, r0, r1, params.hole_x) / _MM
        manu = manu + _sq_relu(d_mm - odata["max_ratio"] * 2.0 * rb_mm)
    out["manufacturing"] = manu
    # --- voicing
    if cfg.fipple:
        out["voicing"] = _voicing(params, odata, air)
    else:
        out["voicing"] = jnp.zeros(())
    # --- pluggable
    for name, fn, _ in cfg.extra_terms:
        tspec = cfg.term_spec or spec
        val = jnp.asarray(fn(params, tspec, cfg.project.project, air), dtype=float).reshape(())
        ok = jnp.isfinite(val)
        out[name] = jnp.where(ok, jnp.where(ok, val, 0.0), MISSING_NOTE_COST)
    weights = {**w, **{n: wt for n, _, wt in cfg.extra_terms}}
    total = sum(
        (weights[k] * v for k, v in out.items() if weights.get(k, 0.0) != 0.0), start=jnp.zeros(())
    )
    out["cents"] = cents
    out["freqs"] = freqs
    return out, total


def _loss_aux(
    theta: Array, data: dict[str, Any], odata: dict[str, Any], layout: Layout, cfg: _Config
) -> tuple[Array, dict[str, Array]]:
    terms, total = _terms(theta, data, odata, layout, cfg)
    return total, terms


@partial(jax.jit, static_argnames=("layout", "cfg"))
def _value_and_grad(
    theta: Array, data: dict[str, Any], odata: dict[str, Any], layout: Layout, cfg: _Config
) -> tuple[tuple[Array, dict[str, Array]], Array]:
    (val, aux), grad = jax.value_and_grad(_loss_aux, has_aux=True)(theta, data, odata, layout, cfg)
    grad = jnp.where(jnp.isfinite(grad), grad, 0.0)
    val = jnp.where(jnp.isfinite(val), val, 1e12)
    return (val, aux), grad


@partial(jax.jit, static_argnames=("layout", "cfg"))
def _batch_value(
    thetas: Array, data: dict[str, Any], odata: dict[str, Any], layout: Layout, cfg: _Config
) -> Array:
    def one(t: Array) -> Array:
        return _terms(t, data, odata, layout, cfg)[1]

    vals = jax.vmap(one)(thetas)
    return jnp.where(jnp.isfinite(vals), vals, 1e12)


@dataclass(frozen=True)
class _BatchFn:
    layout: Layout
    cfg: _Config

    def __call__(self, thetas: Array, args: Any) -> Array:
        out: Array = _batch_value(thetas, args[0], args[1], self.layout, self.cfg)
        return out


class Objective:
    """The objective of one optimisation problem (wraps cached jitted functions).

    Args:
        project: targets, conditions (and the project handed to pluggable terms).
        par: the parameterization.
        settings: weights and ``extra`` options (see the module docstring).
        chart: fingering chart overriding the instrument's, with the same notes in the same
            order (patterns and resonances may differ). Patterns and resonances are passed as
            data, so objectives that differ only by chart share one compilation (unless
            pluggable terms are active: they see the chart through their static ``spec``).
    """

    def __init__(
        self,
        project: Project,
        par: Parameterization,
        settings: OptimizerSettings | None = None,
        *,
        chart: FingeringChart | None = None,
    ) -> None:
        settings = settings or OptimizerSettings()
        self.par = par
        self.project = project
        spec = par.spec
        chart_spec = spec
        if chart is not None:
            if tuple(chart.note_names) != spec.note_names:
                raise ValueError("chart notes must match the instrument chart, in order")
            chart_spec = dataclasses.replace(
                spec,
                patterns=tuple(f.pattern for f in chart.fingerings),
                resonances=tuple(f.resonance for f in chart.fingerings),
            )
        self.chart_spec = chart_spec
        targets = target_frequencies(project.targets)
        missing = [n for n in spec.note_names if n not in targets]
        self.untargeted_notes = missing
        tgt = np.array([targets.get(n, np.nan) for n in spec.note_names], dtype=float)
        mask = np.isfinite(tgt).astype(float)
        tol = np.array([project.targets.tolerance(n) for n in spec.note_names], dtype=float)
        hand_lim = project.targets.ergonomics.resolved()
        ex = settings.extra
        self.odata: dict[str, Any] = {
            "air": project.conditions.air(),
            "fingerings": fingering_matrix(chart_spec),
            "resonances": jnp.asarray(chart_spec.resonances, dtype=int),
            "target": jnp.asarray(np.where(mask > 0, tgt, 1.0)),
            "mask": jnp.asarray(mask),
            "tol": jnp.asarray(tol),
            "max_finger_span": float(hand_lim.max_finger_span) / _MM,
            "min_finger_gap": float(hand_lim.min_finger_gap) / _MM,
            "max_hand_span": float(hand_lim.max_hand_span) / _MM,
            "min_wall": float(ex.get("min_wall", spec.wall_thickness * 0.95)) / _MM,
            "min_web": float(ex.get("min_web", 2.0e-3)) / _MM,
            "max_ratio": float(ex.get("max_hole_bore_ratio", 0.8)),
            "blowing_pressure_min": float(ex.get("blowing_pressure_min", BLOWING_PRESSURE[0])),
            "blowing_pressure_max": float(ex.get("blowing_pressure_max", BLOWING_PRESSURE[1])),
        }
        weights = {**DEFAULT_WEIGHTS, **settings.weights}
        extra_terms = tuple(
            (name, fn, float(settings.weights.get(name, wt)))
            for name, (fn, wt) in sorted(_REGISTRY.items())
            if float(settings.weights.get(name, wt)) != 0.0
        )
        az = np.asarray(par.params0.hole_azimuth, dtype=float)
        web_pairs = []
        for a in range(spec.n_holes):
            for b in range(a + 1, spec.n_holes):
                if abs(np.angle(np.exp(1j * (az[b] - az[a])))) < 0.5:
                    web_pairs.append((a, b))
                    break
        key = json.dumps(
            {
                "targets": project.targets.model_dump(mode="json"),
                "conditions": project.conditions.model_dump(mode="json"),
                "name": project.metadata.name,
            },
            sort_keys=True,
        )
        self.cfg = _Config(
            weights=tuple(sorted((k, float(v)) for k, v in weights.items())),
            extra_terms=extra_terms,
            # the project only matters to pluggable terms: without them, share compilations
            project=_ProjectRef(project, key if extra_terms else ""),
            pitch_loss=str(ex.get("pitch_loss", "squared")),
            hands=hand_groups(spec),
            web_pairs=tuple(web_pairs),
            term_spec=chart_spec if extra_terms and chart_spec != spec else None,
            dynamic_resonances=chart is not None,
            fipple=spec.excitation_kind == "fipple" and spec.family != "ocarina",
        )
        self.weights = {**dict(self.cfg.weights), **{n: w for n, _, w in extra_terms}}
        self.n_evaluations = 0

    @property
    def layout(self) -> Layout:
        return self.par.layout

    def value_and_grad(self, theta: Any) -> tuple[float, np.ndarray]:
        """``(loss, grad)`` as NumPy (for SciPy)."""
        (val, _), grad = _value_and_grad(
            jnp.asarray(theta, dtype=float), self.par.data, self.odata, self.layout, self.cfg
        )
        self.n_evaluations += 1
        return float(val), np.asarray(grad, dtype=float)

    def evaluate(self, theta: Any) -> dict[str, Any]:
        """Loss, gradient and breakdown: ``{"loss", "grad", "terms": {...}, "cents": (N,)}``."""
        (val, aux), grad = _value_and_grad(
            jnp.asarray(theta, dtype=float), self.par.data, self.odata, self.layout, self.cfg
        )
        self.n_evaluations += 1
        cents = np.asarray(aux.pop("cents"), dtype=float)
        freqs = np.asarray(aux.pop("freqs"), dtype=float)
        mask = np.asarray(self.odata["mask"]) > 0
        cents = np.where(mask & np.isfinite(freqs), cents, np.nan)
        return {
            "loss": float(val),
            "grad": np.asarray(grad),
            "terms": {k: float(v) for k, v in aux.items()},
            "cents": cents,
            "freqs": freqs,
        }

    def batch_value(self, thetas: Any) -> np.ndarray:
        """Loss of a population ``(P, n)`` (``vmap`` over designs)."""
        vals = _batch_value(
            jnp.asarray(thetas, dtype=float), self.par.data, self.odata, self.layout, self.cfg
        )
        self.n_evaluations += int(np.shape(thetas)[0])
        return np.asarray(vals, dtype=float)

    def batch_fn(self) -> tuple[Callable[[Array, Any], Array], Any]:
        """``(fn, args)`` for a *jittable* population objective: ``fn(thetas, args) -> (P,)``.

        Unlike :meth:`batch_value` it stays on the device and can be embedded in a larger jitted
        program (see :mod:`resonant.optimize.jaxpop`). ``fn`` compares equal across objectives
        with the same layout and configuration (so it is a cache-friendly static ``jit``
        argument) and ``args`` carries the arrays.
        """
        return _BatchFn(self.layout, self.cfg), (self.par.data, self.odata)

    def cents(self, theta: Any) -> dict[str, float]:
        """Per-note pitch error in cents (NaN for a missing resonance or no target)."""
        res = self.evaluate(theta)
        return {n: float(c) for n, c in zip(self.par.spec.note_names, res["cents"], strict=True)}
