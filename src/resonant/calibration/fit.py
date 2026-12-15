"""Least-squares fit of the model correction factors to pitch (and impedance) measurements.

Unknowns (``theta``): ``log(loss_scale)``, ``log(hole_correction_scale)``,
``log(excitation_scale)``, hole diameter offset (mm) and bore radius offset (mm). The
residual vector is::

    [ cents(pred) - cents(meas) ] / sigma_cents          (one per measured note)
    [ dB(|Z_model|) - dB(|Z_meas|) - mean ] / sigma_dB   (impedance curves, optional)
    [ (theta - theta_0) / sigma_prior ]                  (Gaussian priors toward the base)

solved with :func:`scipy.optimize.least_squares` using exact Jacobians from JAX forward-mode
autodiff. The parameters are whitened by their prior widths.

Identifiability: with ``J`` the Jacobian of the *data* residuals w.r.t. the whitened
parameters, the posterior covariance is ``(J^T J + I)^-1`` (prior covariance = identity in
whitened coordinates). A parameter is called *identified* when the data shrink its standard
deviation below ``IDENTIFIED_RATIO`` of the prior width. Pitch-only data constrain the
combination of the factors that shifts pitches; ``loss_scale`` in particular barely moves the
pitch (it mostly changes peak heights), so it is normally reported as unidentified unless
impedance curves are included.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from resonant.acoustics import DEFAULT_MODEL, AcousticModel
from resonant.calibration.measurements import MeasurementSet, PitchMeasurement
from resonant.calibration.profile import (
    IDENTITY,
    CalibrationProfile,
    ModelCorrections,
    corrected_input_impedance,
    corrected_playing_frequencies,
)
from resonant.geometry.flat import InstrumentParams, InstrumentSpec, fingering_matrix, to_params
from resonant.physics.air import PhysicalConditions
from resonant.project import Project
from resonant.targets import target_frequencies

__all__ = [
    "IDENTIFIED_RATIO",
    "PARAMETERS",
    "FitResult",
    "PitchObservation",
    "fit_corrections",
    "pitch_observations",
    "predict_cents",
]

#: Parameter order of ``theta`` and their prior standard deviations (natural units).
PARAMETERS: tuple[str, ...] = (
    "loss_scale",
    "hole_correction_scale",
    "excitation_scale",
    "hole_diameter_offset_mm",
    "bore_radius_offset_mm",
)
PRIOR_SIGMA = np.array([0.30, 0.30, 0.30, 0.25, 0.10])  # log, log, log, mm, mm
IDENTIFIED_RATIO = 0.7
DEFAULT_SIGMA_CENTS = 5.0
DEFAULT_SIGMA_DB = 2.0


def _theta_from_profile(p: CalibrationProfile | None) -> NDArray[np.float64]:
    if p is None:
        return np.zeros(5)
    return np.array(
        [
            np.log(p.loss_scale),
            np.log(p.hole_correction_scale),
            np.log(p.excitation_scale),
            p.hole_diameter_offset_mm,
            p.bore_radius_offset_mm,
        ]
    )


def _corrections_from_theta(theta: jax.Array) -> ModelCorrections:
    return ModelCorrections(
        loss_scale=jnp.exp(theta[0]),
        hole_correction_scale=jnp.exp(theta[1]),
        excitation_scale=jnp.exp(theta[2]),
        hole_diameter_offset=theta[3] * 1e-3,
        bore_radius_offset=theta[4] * 1e-3,
    )


@dataclass(frozen=True)
class PitchObservation:
    """A measured note matched to a chart row, with its conditions."""

    row: int
    note: str
    measured_hz: float
    target_hz: float
    sigma_cents: float
    temperature_c: float
    relative_humidity: float


def _row_index(spec: InstrumentSpec, m: PitchMeasurement) -> int:
    cands = [i for i, n in enumerate(spec.note_names) if n == m.note]
    if m.pattern is not None:
        cands = [i for i in cands if spec.patterns[i] == m.pattern]
    if m.resonance is not None:
        cands = [i for i in cands if spec.resonances[i] == m.resonance]
    if not cands:
        raise ValueError(f"measured note {m.note!r} is not in the fingering chart")
    return cands[0]


def pitch_observations(
    project: Project,
    measurements: MeasurementSet,
    *,
    default_sigma_cents: float = DEFAULT_SIGMA_CENTS,
) -> list[PitchObservation]:
    """Match the pitch measurements to chart rows; resolve cents-style entries to Hz."""
    inst = project.instrument
    if inst is None:
        raise ValueError("project has no instrument")
    _, spec = to_params(inst)
    targets = target_frequencies(project.targets)
    cond = project.conditions
    out = []
    for m in measurements.pitches:
        row = _row_index(spec, m)
        tgt = targets.get(m.note)
        if tgt is None and m.frequency_hz is None:
            raise ValueError(f"no target frequency for {m.note} to resolve cents")
        hz = m.frequency(tgt)
        out.append(
            PitchObservation(
                row=row,
                note=m.note,
                measured_hz=hz,
                target_hz=tgt if tgt is not None else hz,
                sigma_cents=m.sigma_cents or default_sigma_cents,
                temperature_c=m.temperature_c
                if m.temperature_c is not None
                else cond.temperature_celsius,
                relative_humidity=(
                    m.relative_humidity
                    if m.relative_humidity is not None
                    else cond.relative_humidity
                ),
            )
        )
    return out


def _groups(obs: Sequence[PitchObservation]) -> dict[tuple[float, float], list[int]]:
    g: dict[tuple[float, float], list[int]] = {}
    for i, o in enumerate(obs):
        g.setdefault((o.temperature_c, o.relative_humidity), []).append(i)
    return g


def _predict_hz_fn(
    params: InstrumentParams,
    spec: InstrumentSpec,
    obs: Sequence[PitchObservation],
    conditions: PhysicalConditions,
    model: AcousticModel,
) -> Any:
    """``corrections -> (len(obs),) Hz`` (differentiable)."""
    fing_all = jnp.asarray(fingering_matrix(spec))
    res_all = jnp.asarray(spec.resonances, dtype=int)
    groups = _groups(obs)
    plan = []
    for (t, rh), idxs in groups.items():
        cond = conditions.model_copy(update={"temperature_celsius": t, "relative_humidity": rh})
        rows = np.array([obs[i].row for i in idxs])
        plan.append((cond.air(), jnp.asarray(fing_all[rows]), jnp.asarray(res_all[rows]), idxs))

    def fn(c: ModelCorrections) -> jax.Array:
        out = jnp.zeros(len(obs))
        for air, fing, res, idxs in plan:
            f = corrected_playing_frequencies(
                params, spec, fing, air, c, resonances=res, model=model
            )
            out = out.at[jnp.asarray(idxs)].set(f)
        return out

    return fn


def predict_cents(
    project: Project,
    corrections: ModelCorrections = IDENTITY,
    *,
    observations: Sequence[PitchObservation],
    model: AcousticModel = DEFAULT_MODEL,
) -> NDArray[np.float64]:
    """Predicted deviation from each observation's *target*, cents."""
    assert project.instrument is not None
    params, spec = to_params(project.instrument)
    fn = _predict_hz_fn(params, spec, observations, project.conditions, model)
    hz = np.asarray(fn(corrections))
    tgt = np.array([o.target_hz for o in observations])
    return np.asarray(1200.0 * np.log2(hz / tgt), dtype=np.float64)


@dataclass
class FitResult:
    """Outcome of :func:`fit_corrections`."""

    profile: CalibrationProfile
    observations: list[PitchObservation]
    cents_before: NDArray[np.float64]  # predicted - measured, base corrections
    cents_after: NDArray[np.float64]  # predicted - measured, fitted
    theta: NDArray[np.float64]
    covariance: NDArray[np.float64]  # natural-unit parameter covariance (5, 5), posterior
    std: dict[str, float]
    prior_std: dict[str, float]
    identified: dict[str, bool]
    singular_values: NDArray[np.float64]
    warnings: list[str] = field(default_factory=list)
    success: bool = True

    @property
    def rms_before(self) -> float:
        return float(np.sqrt(np.mean(self.cents_before**2)))

    @property
    def rms_after(self) -> float:
        return float(np.sqrt(np.mean(self.cents_after**2)))


def fit_corrections(
    project: Project,
    measurements: MeasurementSet,
    *,
    name: str = "fitted",
    base: CalibrationProfile | None = None,
    freeze: Sequence[str] = (),
    use_impedance: bool = True,
    prior_scale: float = 1.0,
    sigma_db: float = DEFAULT_SIGMA_DB,
    model: AcousticModel = DEFAULT_MODEL,
) -> FitResult:
    """Fit a :class:`CalibrationProfile` named ``name`` to ``measurements``.

    Args:
        project: design (instrument, targets, conditions).
        measurements: pitch (and impedance) measurements of the printed instrument.
        name: name of the resulting profile.
        base: starting point and prior center (default: no corrections).
        freeze: parameters held at the base value (names from :data:`PARAMETERS`, or the
            short forms ``loss``, ``hole``, ``excitation``, ``holed``, ``bore``).
        use_impedance: include impedance curves in the fit if the set has any.
        prior_scale: multiplies the prior widths (larger = weaker priors).
        sigma_db: assumed scatter of impedance magnitudes, dB.
        model: static acoustic sub-model.
    """
    inst = project.instrument
    if inst is None:
        raise ValueError("project has no instrument")
    obs = pitch_observations(project, measurements)
    if not obs and not (use_impedance and measurements.impedances):
        raise ValueError("measurement set has no usable measurements")
    params, spec = to_params(inst)
    pred_hz = _predict_hz_fn(params, spec, obs, project.conditions, model) if obs else None
    tgt = jnp.asarray([o.target_hz for o in obs])
    meas_cents = jnp.asarray([1200.0 * np.log2(o.measured_hz / o.target_hz) for o in obs])
    sig = jnp.asarray([o.sigma_cents for o in obs])

    z_items = _impedance_items(project, measurements, spec) if use_impedance else []

    prior_sigma = PRIOR_SIGMA * prior_scale
    theta0 = _theta_from_profile(base)
    aliases = {"loss": 0, "hole": 1, "excitation": 2, "holed": 3, "bore": 4}
    aliases.update({n: i for i, n in enumerate(PARAMETERS)})
    frozen: set[int] = set()
    for f in freeze:
        if f not in aliases:
            raise ValueError(f"unknown parameter {f!r}; known: {sorted(aliases)}")
        frozen.add(aliases[f])
    free = np.array([i for i in range(5) if i not in frozen], dtype=int)
    th0 = jnp.asarray(theta0)
    ps = jnp.asarray(prior_sigma)

    def data_residual(z_free: jax.Array) -> jax.Array:
        theta = th0.at[free].add(z_free * ps[free])
        c = _corrections_from_theta(theta)
        parts = []
        if pred_hz is not None:
            parts.append((1200.0 * jnp.log2(pred_hz(c) / tgt) - meas_cents) / sig)
        for it in z_items:
            parts.append(it.residual(params, c, model, sigma_db))
        return jnp.concatenate(parts)

    def full_residual(z_free: jax.Array) -> jax.Array:
        r = data_residual(z_free)
        r = jnp.where(jnp.isfinite(r), r, 0.0)
        return jnp.concatenate([r, z_free])  # prior: z = (theta - theta0)/sigma

    val_jac = jax.jit(lambda z: (full_residual(z), jax.jacfwd(full_residual)(z)))
    cache: dict[bytes, tuple[Any, Any]] = {}

    def vj(z: NDArray[np.float64]) -> tuple[Any, Any]:
        k = z.tobytes()
        if k not in cache:
            r, j = val_jac(jnp.asarray(z))
            cache[k] = (np.asarray(r), np.asarray(j))
        return cache[k]

    z0 = np.zeros(free.size)
    sol = least_squares(
        lambda z: vj(z)[0], z0, jac=lambda z: vj(z)[1], method="trf", xtol=1e-10, ftol=1e-10
    )
    zf = sol.x
    n_data = vj(zf)[0].size - free.size
    jac = vj(zf)[1][:n_data]  # data part, whitened params
    jtj = jac.T @ jac
    post_w = np.linalg.inv(jtj + np.eye(free.size))
    singular_values = np.linalg.svd(jac, compute_uv=False)

    theta = theta0.copy()
    theta[free] += zf * prior_sigma[free]
    # whitened covariance -> natural parameter units (theta space), then to natural values
    cov_theta = np.zeros((5, 5))
    scale = np.diag(prior_sigma[free])
    cov_theta[np.ix_(free, free)] = scale @ post_w @ scale
    for i in frozen:
        cov_theta[i, i] = 0.0
    nat = np.array([np.exp(theta[0]), np.exp(theta[1]), np.exp(theta[2]), 1.0, 1.0])
    cov_nat = cov_theta * np.outer(nat, nat)  # delta method for the log parameters
    std = {n: float(np.sqrt(cov_nat[i, i])) for i, n in enumerate(PARAMETERS)}
    prior_std = {
        n: float(prior_sigma[i] * (nat[i] if i < 3 else 1.0)) for i, n in enumerate(PARAMETERS)
    }
    identified: dict[str, bool] = {}
    notes: list[str] = []
    post_ratio = np.sqrt(np.diag(post_w))
    for k, i in enumerate(free):
        ok = bool(post_ratio[k] < IDENTIFIED_RATIO)
        identified[PARAMETERS[i]] = ok
        if not ok:
            notes.append(
                f"{PARAMETERS[i]} is not identifiable from this data (posterior std "
                f"{post_ratio[k]:.2f} of its prior width): its value is the prior, "
                f"{'add impedance curves' if i == 0 else 'add more notes / fingerings'}"
            )
    for i in frozen:
        identified[PARAMETERS[i]] = False  # held at the prior mean, not fitted
    if obs and not z_items and 0 in free:
        pass  # message above already covers it when it applies
    if len(obs) < free.size:
        notes.append(
            f"only {len(obs)} pitch measurements for {free.size} free parameters; "
            "the fit is dominated by the priors"
        )
    # strongly correlated pairs
    sd = np.sqrt(np.maximum(np.diag(post_w), 1e-30))
    corr = post_w / np.outer(sd, sd)
    for a in range(free.size):
        for b in range(a + 1, free.size):
            if abs(corr[a, b]) > 0.95 and identified[PARAMETERS[free[a]]] is not False:
                notes.append(
                    f"{PARAMETERS[free[a]]} and {PARAMETERS[free[b]]} are strongly correlated "
                    f"(r = {corr[a, b]:+.2f}); only their combination is determined"
                )
    if not sol.success:
        notes.append(f"optimizer did not converge: {sol.message}")

    def cents_resid(th: NDArray[np.float64]) -> NDArray[np.float64]:
        if pred_hz is None:
            return np.zeros(0)
        c = _corrections_from_theta(jnp.asarray(th))
        return np.asarray(1200.0 * jnp.log2(pred_hz(c) / tgt) - meas_cents)

    before = cents_resid(theta0)
    after = cents_resid(theta)
    if np.any(~np.isfinite(after)):
        notes.append("some notes have no predicted resonance in the search range (NaN)")
        after = np.where(np.isfinite(after), after, 0.0)
        before = np.where(np.isfinite(before), before, 0.0)
    prof = CalibrationProfile(
        name=name,
        description=f"Fitted to {len(obs)} pitch and {len(z_items)} impedance measurements.",
        provenance="fitted",
        loss_scale=float(np.exp(theta[0])),
        hole_correction_scale=float(np.exp(theta[1])),
        excitation_scale=float(np.exp(theta[2])),
        hole_diameter_offset_mm=float(theta[3]),
        bore_radius_offset_mm=float(theta[4]),
        uncertainty=std,
        unidentified=[PARAMETERS[i] for i in free if not identified[PARAMETERS[i]]],
        material=measurements.print.material,
        process=measurements.print.process,
        layer_height_mm=measurements.print.layer_height_mm,
        n_measurements=len(obs) + len(z_items),
        rms_cents_before=float(np.sqrt(np.mean(before**2))) if before.size else None,
        rms_cents_after=float(np.sqrt(np.mean(after**2))) if after.size else None,
        design_hash=measurements.design_hash,
    )
    for w in notes:
        warnings.warn(w, stacklevel=2)
    return FitResult(
        profile=prof,
        observations=obs,
        cents_before=before,
        cents_after=after,
        theta=theta,
        covariance=cov_nat,
        std=std,
        prior_std=prior_std,
        identified=identified,
        singular_values=singular_values,
        warnings=notes,
        success=bool(sol.success),
    )


@dataclass
class _ImpedanceItem:
    row: int
    freqs: jax.Array
    meas_db: jax.Array
    air: Any
    fingering: jax.Array

    def residual(
        self, params: InstrumentParams, c: ModelCorrections, model: AcousticModel, sigma_db: float
    ) -> jax.Array:
        z = corrected_input_impedance(params, self.fingering, self.freqs, self.air, c, model=model)[
            0
        ]
        db = 20.0 * jnp.log10(jnp.abs(z))
        d = db - self.meas_db
        return (d - jnp.mean(d)) / sigma_db


def _impedance_items(
    project: Project, measurements: MeasurementSet, spec: InstrumentSpec
) -> list[_ImpedanceItem]:
    items = []
    fing_all = fingering_matrix(spec)
    for m in measurements.impedances:
        f, z = measurements.load_impedance(m)
        if f.size > 300:  # subsample (log-uniform) to keep the Jacobian cheap
            keep = np.unique(np.geomspace(1, f.size, 300).astype(int) - 1)
            f, z = f[keep], z[keep]
        pm = PitchMeasurement(note=m.note or spec.note_names[0], cents=0.0, pattern=m.pattern)
        row = _row_index(spec, pm)
        cond = project.conditions.model_copy(
            update={
                k: v
                for k, v in (
                    ("temperature_celsius", m.temperature_c),
                    ("relative_humidity", m.relative_humidity),
                )
                if v is not None
            }
        )
        items.append(
            _ImpedanceItem(
                row=row,
                freqs=jnp.asarray(f),
                meas_db=jnp.asarray(20.0 * np.log10(np.abs(z))),
                air=cond.air(),
                fingering=jnp.asarray(fing_all[row : row + 1]),
            )
        )
    return items
