"""Multi-fidelity correction: search with the 1D model, correct with a learned residual.

Workflow::

    solver = MyFEMSolver()                       # any HighFidelitySolver (or SyntheticHiFi)
    data = collect_training_data(solver, inst, n_designs=40)   # few expensive solves
    corr = MultiFidelityCorrection.train(data)  # fits the MLP surrogate (cents residual)
    corr.corrected_playing_frequencies(params, spec, fingerings, air)   # 1D x correction
    corr.register("mf_pitch")                   # optimizer term, use weights pitch=0, mf_pitch=1

The surrogate predicts ``1200 log2(f_hifi / f_1d)`` from design features
(:func:`~resonant.hifi.surrogate.design_features`), so the corrected frequency is
``f_1d 2^(r/1200)``. It is differentiable, so the gradient optimizer works on the corrected model.
Trust only within the sampled design region: :meth:`MultiFidelityCorrection.in_domain` flags
features outside the training range. A sound strategy is to optimise, re-solve the result with the
hi-fi solver, add it to the data (:meth:`MultiFidelityCorrection.update`) and repeat.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray

from resonant.acoustics import playing_frequencies
from resonant.acoustics.batch import playing_frequencies_batch, stack_params
from resonant.geometry.flat import (
    InstrumentParams,
    InstrumentSpec,
    fingering_matrix,
    from_params,
    to_params,
)
from resonant.geometry.instrument import Instrument
from resonant.hifi.solver import HighFidelitySolver
from resonant.hifi.surrogate import ResidualSurrogate, design_features
from resonant.physics.air import AirProperties, air_properties

if TYPE_CHECKING:
    from resonant.project import Project

__all__ = [
    "MultiFidelityCorrection",
    "TrainingData",
    "collect_training_data",
    "sample_designs",
]


def sample_designs(
    params: InstrumentParams,
    n: int,
    *,
    hole_x_sigma: float = 2e-3,
    hole_radius_sigma: float = 0.06,
    bore_sigma: float = 0.03,
    seed: int = 0,
) -> list[InstrumentParams]:
    """``n`` random neighbours of ``params`` (design 0 is ``params`` itself).

    Hole positions get absolute Gaussian offsets (m), hole radii and the whole bore a relative
    one; holes keep their order.
    """
    rng = np.random.default_rng(seed)
    out = [params]
    h = params.hole_x.shape[0]
    for _ in range(n - 1):
        hx = np.asarray(params.hole_x) + rng.normal(0.0, hole_x_sigma, h)
        hx = np.sort(hx)
        hr = np.asarray(params.hole_radius) * (1 + rng.normal(0.0, hole_radius_sigma, h))
        hr = np.clip(hr, 0.5e-3, None)
        k = 1 + rng.normal(0.0, bore_sigma)
        out.append(
            params._replace(
                hole_x=jnp.asarray(hx),
                hole_radius=jnp.asarray(hr),
                hole_inner_radius=jnp.maximum(
                    jnp.asarray(hr) * (params.hole_inner_radius / params.hole_radius),
                    jnp.asarray(hr),
                ),
                bore_r0=params.bore_r0 * k,
                bore_r1=params.bore_r1 * k,
            )
        )
    return out


@dataclass
class TrainingData:
    """Residuals of a hi-fi solver against the 1D model on a set of designs.

    Attributes:
        features: ``(D * N, F)``; cents: ``(D * N,)`` ``1200 log2(f_hifi / f_1d)`` (NaN if either
        resonance is missing); f_1d, f_hifi: ``(D, N)``; designs: the flat designs.
    """

    features: NDArray[np.float64]
    cents: NDArray[np.float64]
    f_1d: NDArray[np.float64]
    f_hifi: NDArray[np.float64]
    designs: list[InstrumentParams]
    spec: InstrumentSpec


def _hifi_frequencies(
    solver: HighFidelitySolver,
    params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: Array,
    air: AirProperties,
) -> NDArray[np.float64]:
    fast = getattr(solver, "resonance_frequencies_params", None)
    if fast is not None:
        return np.asarray(fast(params, spec, fingerings, air), dtype=float)
    inst = from_params(params, spec)
    return np.asarray(solver.resonance_frequencies(inst, np.asarray(fingerings), air), dtype=float)


def collect_training_data(
    solver: HighFidelitySolver,
    instrument: Instrument,
    n_designs: int = 40,
    *,
    air: AirProperties | None = None,
    designs: list[InstrumentParams] | None = None,
    seed: int = 0,
    **sample_kwargs: float,
) -> TrainingData:
    """Run the hi-fi solver on ``n_designs`` neighbours of ``instrument`` and form residuals."""
    air = air or air_properties()
    p0, spec = to_params(instrument)
    fm = fingering_matrix(spec)
    ds = (
        designs
        if designs is not None
        else sample_designs(p0, n_designs, seed=seed, **sample_kwargs)
    )
    f1 = playing_frequencies_batch(stack_params(ds), spec, fm, air)
    fh = np.stack([_hifi_frequencies(solver, p, spec, fm, air) for p in ds])
    cents = 1200.0 * np.log2(fh / f1)
    feats = np.concatenate(
        [np.asarray(design_features(p, spec, fm, jnp.asarray(f1[i]))) for i, p in enumerate(ds)]
    )
    return TrainingData(feats, cents.reshape(-1), f1, fh, ds, spec)


@dataclass
class MultiFidelityCorrection:
    """A fitted residual surrogate plus helpers to apply it (see the module docstring)."""

    surrogate: ResidualSurrogate
    feature_min: NDArray[np.float64]
    feature_max: NDArray[np.float64]
    data: TrainingData | None = None

    @classmethod
    def train(cls, data: TrainingData, **fit_kwargs: Any) -> MultiFidelityCorrection:
        """Fit the surrogate on ``data``."""
        ok = np.isfinite(data.cents)
        sur = ResidualSurrogate().fit(data.features[ok], data.cents[ok], **fit_kwargs)
        return cls(sur, data.features[ok].min(0), data.features[ok].max(0), data)

    def update(self, extra: TrainingData, **fit_kwargs: Any) -> MultiFidelityCorrection:
        """Refit on the union of the existing and ``extra`` data (active-learning loop)."""
        if self.data is None:
            return MultiFidelityCorrection.train(extra, **fit_kwargs)
        d = self.data
        merged = TrainingData(
            np.concatenate([d.features, extra.features]),
            np.concatenate([d.cents, extra.cents]),
            np.concatenate([d.f_1d, extra.f_1d]),
            np.concatenate([d.f_hifi, extra.f_hifi]),
            d.designs + extra.designs,
            d.spec,
        )
        return MultiFidelityCorrection.train(merged, **fit_kwargs)

    def residual_cents(
        self, params: InstrumentParams, spec: InstrumentSpec, fingerings: Array, f_1d: Array
    ) -> Array:
        """Predicted ``f_hifi / f_1d`` in cents for each fingering (JAX-pure)."""
        return self.surrogate.predict(design_features(params, spec, fingerings, f_1d))

    def corrected_playing_frequencies(
        self,
        params: InstrumentParams,
        spec: InstrumentSpec,
        fingerings: Array,
        air: AirProperties,
        **kwargs: Any,
    ) -> Array:
        """:func:`~resonant.acoustics.playing_frequencies` times the learned correction."""
        f1 = playing_frequencies(params, spec, fingerings, air, **kwargs)
        return f1 * 2.0 ** (
            self.residual_cents(params, spec, jnp.atleast_2d(fingerings), f1) / 1200
        )

    def in_domain(self, features: Any, margin: float = 0.1) -> NDArray[np.bool_]:
        """Per-row flag: all features within the training range (widened by ``margin``)."""
        x = np.asarray(features, dtype=float)
        span = self.feature_max - self.feature_min
        lo = self.feature_min - margin * span
        hi = self.feature_max + margin * span
        return np.asarray(np.all((x >= lo) & (x <= hi), axis=-1))

    def term(self) -> Any:
        """The pluggable optimizer term (see :func:`resonant.optimize.register_term`).

        ``mean((cents_corrected / tolerance)^2)`` over targeted notes, where ``cents_corrected``
        is the pitch error of the *corrected* model. Use it **instead of** the built-in
        ``pitch`` term (``weights={"pitch": 0, name: 1}``) to optimise the corrected model.
        """
        from resonant.optimize.objective import MISSING_NOTE_COST
        from resonant.targets import target_frequencies

        def fn(params: InstrumentParams, spec: InstrumentSpec, project: Project, air: Any) -> Array:
            tg = target_frequencies(project.targets)
            tgt = np.array([tg.get(n, np.nan) for n in spec.note_names])
            mask = np.isfinite(tgt)
            tol = np.array([project.targets.tolerance(n) for n in spec.note_names])
            f = self.corrected_playing_frequencies(params, spec, fingering_matrix(spec), air)
            found = jnp.isfinite(f)
            target = jnp.asarray(np.where(mask, tgt, 1.0))
            cents = 1200.0 * jnp.log2(jnp.where(found, f, target) / target)
            per = jnp.where(found, (cents / jnp.asarray(tol)) ** 2, MISSING_NOTE_COST)
            m = jnp.asarray(mask.astype(float))
            return jnp.sum(m * per) / jnp.maximum(jnp.sum(m), 1.0)

        return fn

    def register(self, name: str = "mf_pitch", *, weight: float = 1.0) -> None:
        """Register :meth:`term` with the optimizer (replaces an earlier registration)."""
        from resonant.optimize.objective import register_term

        register_term(name, self.term(), weight=weight, replace=True)
