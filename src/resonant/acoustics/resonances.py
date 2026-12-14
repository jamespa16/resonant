"""Excitation-side loads and playing-frequency extraction.

Excitation models (what the sound source "sees"; ``Z_in`` is
:func:`~resonant.acoustics.tmm.input_impedance` looking downstream from ``x = 0``):

Fipple (whistle, recorder) and air jet (transverse flute)
    The jet drives the air column through the window / embouchure opening. The total
    impedance seen by the jet is the opening's impedance in series with the bore and the
    closed upstream cavity in parallel (Fletcher & Rossing 1998, §16.3 and §17.4; Chaigne &
    Kergomard 2016, §10.3; the dizi model of Wang et al. 2025, Fig. 5)::

        Z_load = Z_open + 1 / (1/Z_in + 1/Z_cavity)

    ``Z_cavity`` is a closed lossy cylinder of the bore radius at ``x = 0`` and the length of
    the head stub (fipple: ``head_stub_length``; flute: ``cork_distance``). The opening is a
    short duct of equivalent radius ``r_e = sqrt(S_open / π)`` with an inner length correction
    (Lefebvre & Scavone 2012 polynomial at ``δ = r_e / a``), an outer radiation correction
    (hole in a thick cylinder, ``r_e [0.8216 - 0.47 (r_e / R_out)^0.8]``) and the
    corresponding radiation resistance::

        Z_open = j ω ρ (t_w + t_i + t_r) / S_open + Re Z_r(r_e)

    * fipple: ``S_open = window_length × window_width``; the effective depth ``t_w`` is half
      the wall thickness at the window (outer radius minus bore radius), since the labium
      bevel thins the wall to an edge;
    * air jet: ``S_open = (π/4) hole_length × hole_width × (1 - lip_coverage)``, depth
      ``riser_height``, and the lips add ``lip_coverage × r_e`` to the outer correction.

    The instrument sounds where ``Im Z_load`` crosses zero upward (minima of ``|Z_load|``).
    This is a **rough** model: it ignores the jet's own phase (blowing-pressure dependence),
    the windway as a parallel branch and mouth/lip impedance; it typically predicts the
    window end correction to within a few millimetres, i.e. a few tens of cents (see the
    validation report). Calibration against measured instruments is left to later phases.

Single reed (clarinet, saxophone)
    The mouthpiece cavity is a cylinder of the bore radius at ``x = 0`` with the volume
    ``mouthpiece_volume`` (a cone would be more realistic for saxophones). At the reed, the
    reed's displacement flow adds a compliance in parallel (Nederveen 1969; Chaigne &
    Kergomard 2016 §9.2.3)::

        Y_reed = j ω V_r / (ρ c²) / (1 - (ω/ω_r)² + 2 j ζ ω/ω_r),
        V_r = ρ c² S_r / K_r,   S_r = 0.6 w²

    with ``K_r = reed_stiffness`` (Pa/m), ``ω_r = 2π reed_frequency``, ``ζ = reed_damping`` and
    ``S_r`` an effective reed area estimated from the reed width ``w`` (0.6 w² ≈ 1 cm² for a
    clarinet reed, giving the commonly quoted ~10 mm equivalent length). The instrument sounds
    where ``Im(1/Z_load)`` crosses zero upward (maxima of ``|Z_load|``).

Double reed (oboe, bassoon)
    The staple is a lossy cone from ``staple_tip_radius`` to the bore radius at ``x = 0``;
    at its tip the reed cavity ``reed_volume`` and the reed compliance (as above) are added in
    parallel.

Resonance finding (:func:`find_resonances`)
    1. Evaluate ``Z_load`` on a static log-spaced grid; the phase of ``Z_load`` (minima) or of
       ``1/Z_load`` (maxima) lies in ``[-π/2, π/2]`` for a passive load, so its upward zero
       crossings bracket the resonances without phase-unwrapping ambiguity. The ``n``-th
       crossing (``n`` = requested resonance number) gives a bracket ``[f_lo, f_hi]``.
    2. Safeguarded Newton iterations on the phase ``g(f)`` (derivative by forward-mode
       ``jax.jvp``), falling back to bisection if a step leaves the bracket; run under
       ``stop_gradient``.
    3. One final Newton step *with* gradients and the derivative held fixed,
       ``f* = f_s - g(f_s; θ) / stop_gradient(∂g/∂f)``. At a converged root ``g(f_s) = 0`` so
       the value is unchanged, while its derivative is exactly the implicit-function-theorem
       result ``df*/dθ = -(∂g/∂θ) / (∂g/∂f)``. This is cheap (one extra evaluation), works
       with ``grad``/``jvp``/``vmap`` and needs no ``custom_jvp``.

    If fewer than ``n`` resonances lie on the grid the result is NaN.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

from resonant.acoustics.ducts import cylinder_matrix, frustum_matrix
from resonant.acoustics.losses import wave_parameters
from resonant.acoustics.model import DEFAULT_MODEL, AcousticModel
from resonant.acoustics.radiation import radiation_impedance
from resonant.acoustics.tmm import input_impedance_batch
from resonant.acoustics.toneholes import hole_corrections
from resonant.geometry.flat import InstrumentParams, InstrumentSpec, bore_radius_at
from resonant.physics.air import AirProperties

__all__ = [
    "REED_AREA_FACTOR",
    "excitation_impedance",
    "find_resonances",
    "playing_frequencies",
]

#: Effective reed area as a multiple of the squared reed width (see module docstring).
REED_AREA_FACTOR = 0.6

#: Default resonance-search grid (Hz) and its size.
DEFAULT_GRID = (40.0, 12000.0)
DEFAULT_GRID_SIZE = 1024
NEWTON_STEPS = 8


def _closed_cylinder_admittance(
    radius: Array, length: Array, omega: Array, air: AirProperties
) -> Array:
    """Input admittance of a closed lossy cylinder, ``tanh(ΓL) / Z_c`` (0 for ``L = 0``)."""
    wp = wave_parameters(radius, omega, air)
    return 1j * jnp.tan(wp.k * length) / wp.zc


def _opening_impedance(
    area: Array,
    depth: Array,
    extra_outer: Array,
    bore_radius: Array,
    outer_radius: Array,
    omega: Array,
    air: AirProperties,
    scale: Array | float = 1.0,
) -> Array:
    """Series impedance of a window / embouchure opening (see module docstring).

    ``scale`` multiplies the end corrections (inner + radiation) of the opening.
    """
    re = jnp.sqrt(area / jnp.pi)
    k0 = omega / air.c
    corr = hole_corrections(re, bore_radius, depth, k0 * bore_radius)
    ratio = jnp.clip(re / outer_radius, 1e-6, 1.0)
    t_r = re * (0.8216 - 0.47 * ratio**0.8) + extra_outer
    l_eff = depth + scale * (corr.inner + t_r)
    resistance = jnp.real(radiation_impedance(re, omega, air, "flanged"))
    return 1j * omega * air.rho * l_eff / area + resistance


def _reed_admittance(params: InstrumentParams, omega: Array, air: AirProperties) -> Array:
    exc = params.excitation
    area = REED_AREA_FACTOR * exc["reed_width"] ** 2
    v_r = air.rho * air.c**2 * area / exc["reed_stiffness"]
    wr = 2.0 * jnp.pi * exc["reed_frequency"]
    x = omega / wr
    return 1j * omega * v_r / (air.rho * air.c**2) / (1.0 - x**2 + 2j * exc["reed_damping"] * x)


def excitation_impedance(
    params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: Array,
    freqs: Array,
    air: AirProperties,
    *,
    model: AcousticModel = DEFAULT_MODEL,
    hole_correction_scale: Array | float = 1.0,
    excitation_scale: Array | float = 1.0,
) -> Array:
    """Impedance ``Z_load`` seen by the sound source, ``(N, H)`` x ``(F,)`` -> ``(N, F)``.

    Calibration hooks (both default to ``1.0`` = unchanged, traced and differentiable):
    ``hole_correction_scale`` multiplies the tone-hole length corrections;
    ``excitation_scale`` multiplies the window / embouchure end corrections (fipple, air jet)
    or the mouthpiece volume and reed volume (reeds).

    For flutes/fipples the playing frequencies are near minima of ``|Z_load|``; for reeds near
    maxima. See the module docstring for the models.
    """
    zin = input_impedance_batch(
        params, fingerings, freqs, air, model=model, hole_correction_scale=hole_correction_scale
    )
    omega = 2.0 * jnp.pi * jnp.asarray(freqs, dtype=float)
    exc = params.excitation
    r0 = bore_radius_at(params, 0.0)
    kind = spec.excitation_kind
    if kind in ("fipple", "air_jet"):
        if kind == "fipple":
            area = exc["window_length"] * exc["window_width"]
            depth = 0.5 * (params.outer_radius - r0)
            extra = jnp.zeros(())
            cavity = exc["head_stub_length"]
        else:
            area = 0.25 * jnp.pi * exc["hole_length"] * exc["hole_width"]
            area = area * (1.0 - exc["lip_coverage"])
            depth = exc["riser_height"]
            extra = exc["lip_coverage"] * jnp.sqrt(area / jnp.pi)
            cavity = exc["cork_distance"]
        y_cav = _closed_cylinder_admittance(r0, cavity, omega, air)
        z_open = _opening_impedance(
            area, depth, extra, r0, params.outer_radius, omega, air, excitation_scale
        )
        return z_open + 1.0 / (1.0 / zin + y_cav)
    if kind == "single_reed":
        length = excitation_scale * exc["mouthpiece_volume"] / (jnp.pi * r0**2)
        a, b, c, d = cylinder_matrix(r0, length, omega, air)
        z = (a * zin + b) / (c * zin + d)
        return 1.0 / (1.0 / z + _reed_admittance(params, omega, air))
    if kind == "double_reed":
        a, b, c, d = frustum_matrix(exc["staple_tip_radius"], r0, exc["staple_length"], omega, air)
        z = (a * zin + b) / (c * zin + d)
        y_vol = 1j * omega * excitation_scale * exc["reed_volume"] / (air.rho * air.c**2)
        return 1.0 / (1.0 / z + y_vol + _reed_admittance(params, omega, air))
    raise ValueError(f"unknown excitation kind {kind!r}")


def _phase_function(sounds_at: str, zfun: Callable[[Array], Array]) -> Callable[[Array], Array]:
    """``g(f)``: phase of Z (minima) or of 1/Z (maxima); upward zero crossings = resonances."""
    sign = 1.0 if sounds_at == "minima" else -1.0

    def g(f: Array) -> Array:
        return sign * jnp.angle(zfun(f))

    return g


def find_resonances(
    zfun: Callable[[Array], Array],
    n_rows: int,
    resonances: Array,
    sounds_at: str,
    *,
    grid: tuple[float, float] = DEFAULT_GRID,
    grid_size: int = DEFAULT_GRID_SIZE,
    newton_steps: int = NEWTON_STEPS,
) -> Array:
    """Generic differentiable resonance finder.

    Args:
        zfun: maps frequencies ``(N, M)`` (one row per fingering) to impedances ``(N, M)``.
            Must be built from traced parameters for gradients to flow.
        n_rows: ``N``.
        resonances: ``(N,)`` int, 1-based index of the wanted resonance per row.
        sounds_at: ``"minima"`` (zeros of ``Im Z``) or ``"maxima"`` (zeros of ``Im 1/Z``).
        grid: ``(f_min, f_max)`` of the log-spaced search grid, Hz.
        grid_size: number of grid points (static).
        newton_steps: safeguarded Newton iterations before the final IFT step.

    Returns:
        ``(N,)`` resonance frequencies in Hz (NaN where not found on the grid).
    """
    g = _phase_function(sounds_at, zfun)
    fgrid = jnp.geomspace(grid[0], grid[1], grid_size)
    fg = jnp.broadcast_to(fgrid, (n_rows, grid_size))
    ph = jax.lax.stop_gradient(g(fg))
    up = (ph[:, :-1] < 0.0) & (ph[:, 1:] >= 0.0)
    count = jnp.cumsum(up, axis=1)
    res = jnp.asarray(resonances).reshape(n_rows, 1)
    hit = up & (count == res)
    found = hit.any(axis=1)
    i = jnp.argmax(hit, axis=1)
    lo = fgrid[i]
    hi = fgrid[i + 1]
    g_lo = jnp.take_along_axis(ph, i[:, None], axis=1)[:, 0]
    g_hi = jnp.take_along_axis(ph, (i + 1)[:, None], axis=1)[:, 0]
    f0 = lo - g_lo * (hi - lo) / (g_hi - g_lo)

    def g_and_dg(f: Array) -> tuple[Array, Array]:
        val, der = jax.jvp(lambda x: g(x[:, None])[:, 0], (f,), (jnp.ones_like(f),))
        return val, der

    def newton(
        carry: tuple[Array, Array, Array], _: None
    ) -> tuple[tuple[Array, Array, Array], None]:
        f, a, b = carry
        val, der = g_and_dg(f)
        # Maintain the bracket [a, b] with g(a) < 0 <= g(b).
        a = jnp.where(val < 0.0, f, a)
        b = jnp.where(val >= 0.0, f, b)
        step = f - val / der
        ok = (step >= a) & (step <= b) & jnp.isfinite(step)
        f = jnp.where(ok, step, 0.5 * (a + b))
        return (f, a, b), None

    init = jax.lax.stop_gradient((f0, lo, hi))
    (fs, _, _), _ = jax.lax.scan(newton, init, None, length=newton_steps)
    fs = jax.lax.stop_gradient(fs)
    # Final step with gradients w.r.t. parameters: implicit function theorem.
    val, der = g_and_dg(fs)
    f_star = fs - val / jax.lax.stop_gradient(der)
    return jnp.where(found, f_star, jnp.nan)


@partial(jax.jit, static_argnames=("spec", "grid", "grid_size", "model"))
def _playing_frequencies(
    params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: Array,
    air: AirProperties,
    resonances: Array,
    grid: tuple[float, float],
    grid_size: int,
    model: AcousticModel,
    hole_correction_scale: Array,
    excitation_scale: Array,
) -> Array:
    n = fingerings.shape[0]

    def zfun(f: Array) -> Array:
        # f: (N, M) -> impedance per fingering at its own frequencies (vmapped per row).
        return jax.vmap(
            lambda fi, fr: excitation_impedance(
                params,
                spec,
                fi[None, :],
                fr,
                air,
                model=model,
                hole_correction_scale=hole_correction_scale,
                excitation_scale=excitation_scale,
            )[0]
        )(fingerings, f)

    return find_resonances(zfun, n, resonances, spec.sounds_at, grid=grid, grid_size=grid_size)


def playing_frequencies(
    params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: Array,
    air: AirProperties,
    *,
    resonances: Array | None = None,
    grid: tuple[float, float] = DEFAULT_GRID,
    grid_size: int = DEFAULT_GRID_SIZE,
    model: AcousticModel = DEFAULT_MODEL,
    hole_correction_scale: Array | float = 1.0,
    excitation_scale: Array | float = 1.0,
) -> Array:
    """Predicted sounding frequency of each fingering (jit-compiled, differentiable).

    Flutes/whistles (``spec.sounds_at == "minima"``) sound near minima of the excitation load
    impedance (window / embouchure correction included); reeds (``"maxima"``) near maxima
    (reed compliance and mouthpiece / staple included). See the module docstring.

    Args:
        params: flat instrument parameters.
        spec: static instrument spec.
        fingerings: ``(N, H)`` open fractions.
        air: air properties.
        resonances: ``(N,)`` int sounding resonance per fingering (1 = fundamental); defaults
            to ``spec.resonances``.
        grid: ``(f_min, f_max)`` search range, Hz.
        grid_size: number of log-spaced search points.
        model: static sub-model selection.
        hole_correction_scale: calibration hook, multiplier on the tone-hole length
            corrections (traced; ``1.0`` = unchanged).
        excitation_scale: calibration hook, multiplier on the window / embouchure end
            corrections or reed / mouthpiece volumes (traced; ``1.0`` = unchanged).

    Returns:
        ``(N,)`` float64 frequencies in Hz, differentiable w.r.t. ``params`` (NaN if the
        requested resonance is not within ``grid``).
    """
    fing = jnp.atleast_2d(jnp.asarray(fingerings, dtype=float))
    if resonances is None:
        if len(spec.resonances) != fing.shape[0]:
            raise ValueError("resonances must be given when fingerings do not match spec")
        res = jnp.asarray(spec.resonances, dtype=int)
    else:
        res = jnp.asarray(resonances, dtype=int)
    out: Array = _playing_frequencies(
        params,
        spec,
        fing,
        air,
        res,
        grid,
        grid_size,
        model,
        jnp.asarray(hole_correction_scale, dtype=float),
        jnp.asarray(excitation_scale, dtype=float),
    )
    return out
