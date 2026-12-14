"""Transfer-matrix assembly of the whole air column: :func:`input_impedance`.

The bore is ``S`` frusta (``params.bore_x``, ``bore_r0``, ``bore_r1``) with ``H`` tone holes at
``params.hole_x`` that do not, in general, coincide with frustum boundaries. We merge the two
sets of positions into ``S + H + 1`` sorted points (``jnp.argsort`` gives a piecewise-constant
permutation; positions and radii stay differentiable). Between consecutive points lies a piece
of exactly one frustum, whose radii at both ends are interpolated *within that frustum*
(so bore steps are handled correctly) and whose transfer matrix is the lossy conical matrix of
:mod:`resonant.acoustics.ducts`. At each interior point we insert the T-section of the hole
that lives there, or the identity for a plain frustum boundary (pressure and flow continuity;
the small discontinuity inertance of a bore step is neglected).

The chain is evaluated from the foot (loaded by the unflanged radiation impedance of the last
radius) towards ``x = 0`` with ``jax.lax.scan``, propagating the state vector ``(p, U)``
renormalised at every step, so closed or open terminations and very large/small impedances
never overflow. ``S`` and ``H`` are static (array shapes) and everything else is traced: the
evaluation ``jit``s and ``vmap``s over frequencies, fingerings and designs and is
differentiable w.r.t. all ``InstrumentParams`` leaves.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from resonant.acoustics.ducts import frustum_matrix_slope
from resonant.acoustics.model import DEFAULT_MODEL, AcousticModel
from resonant.acoustics.radiation import radiation_impedance
from resonant.acoustics.toneholes import hole_matrix
from resonant.geometry.flat import InstrumentParams, bore_radius_at
from resonant.physics.air import AirProperties, air_properties

__all__ = ["impedance_batch", "input_impedance", "input_impedance_batch"]


def _pieces(params: InstrumentParams) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Split the bore at hole positions.

    Returns ``(r_start, r_end, slope, length, hole_index, is_hole)`` where the first four have
    shape ``(E,)`` (``E = S + H`` pieces) and the last two ``(E,)`` describe the junction at the
    *upstream* end of each piece (piece 0 starts at ``x = 0`` and never has a hole there).
    """
    n_seg = params.bore_r0.shape[0]
    pts = jnp.concatenate([params.bore_x, params.hole_x])
    order = jnp.argsort(pts, stable=True)
    sp = pts[order]
    x0 = sp[:-1]
    x1 = sp[1:]
    mid = 0.5 * (x0 + x1)
    idx = jnp.clip(jnp.searchsorted(params.bore_x, mid, side="right") - 1, 0, n_seg - 1)
    fx0 = params.bore_x[idx]
    fx1 = params.bore_x[idx + 1]
    slope = (params.bore_r1[idx] - params.bore_r0[idx]) / (fx1 - fx0)
    r_start = params.bore_r0[idx] + slope * (x0 - fx0)
    r_end = params.bore_r0[idx] + slope * (x1 - fx0)
    length = x1 - x0
    src = order[:-1]  # point at the upstream end of each piece
    is_hole = src >= n_seg + 1
    hole_index = jnp.clip(src - (n_seg + 1), 0, None)
    return r_start, r_end, slope, length, hole_index, is_hole


def input_impedance_batch(
    params: InstrumentParams,
    fingerings: Array,
    freqs: Array,
    air: AirProperties,
    *,
    model: AcousticModel = DEFAULT_MODEL,
    hole_correction_scale: Array | float = 1.0,
) -> Array:
    """Input impedance for a batch of fingerings, ``(N, H)`` -> ``(N, F)`` complex.

    Fingering-independent work (bore pieces, chimney matrices, radiation) is shared across the
    batch. See :func:`input_impedance` for conventions. ``hole_correction_scale`` multiplies
    the tone-hole length corrections (calibration hook, default ``1.0`` = unchanged).
    """
    fing = jnp.atleast_2d(jnp.asarray(fingerings, dtype=float))
    omega = 2.0 * jnp.pi * jnp.asarray(freqs, dtype=float)
    r_start, r_end, slope, length, hole_index, is_hole = _pieces(params)
    pa, pb, pc, pd = frustum_matrix_slope(
        r_start[:, None],
        r_end[:, None],
        slope[:, None],
        length[:, None],
        omega,
        air,
        lossy=model.lossy,
    )  # (E, F)
    n_holes = params.hole_x.shape[0]
    n_fing = fing.shape[0]
    if n_holes > 0:
        a_h = bore_radius_at(params, params.hole_x)
        ha, hb, hc, hd = hole_matrix(
            bore_radius=a_h[:, None],
            hole_radius=params.hole_radius[:, None],
            inner_radius=params.hole_inner_radius[:, None],
            chimney=params.hole_chimney[:, None],
            pad_height=params.hole_pad_height[:, None],
            pad_radius=params.hole_pad_radius[:, None],
            open_fraction=fing[:, :, None],
            omega=omega,
            air=air,
            model=model,
            correction_scale=hole_correction_scale,
        )  # (N, H, F)
        # Move the hole axis first for gathering: (H, N, F).
        holes = tuple(jnp.moveaxis(m, 1, 0) for m in (ha, hb, hc, hd))
    else:
        zero = jnp.zeros((1, n_fing, omega.shape[0]), dtype=complex)
        holes = (zero + 1.0, zero, zero, zero + 1.0)

    z_load = radiation_impedance(params.bore_r1[-1], omega, air, model.foot_radiation)
    shape = (n_fing, omega.shape[0])
    p0 = jnp.broadcast_to(z_load, shape).astype(complex)
    u0 = jnp.ones(shape, dtype=complex)

    def step(carry: tuple[Array, Array], xs: tuple[Array, ...]) -> tuple[tuple[Array, Array], None]:
        p, u = carry
        ea, eb, ec, ed, k, hole = xs
        # Piece (from its upstream junction to the downstream point): v <- P v.
        p, u = ea * p + eb * u, ec * p + ed * u
        # Junction at the upstream end: hole T-section or identity.
        ja, jb, jc, jd = (m[k] for m in holes)
        ja = jnp.where(hole, ja, 1.0)
        jb = jnp.where(hole, jb, 0.0)
        jc = jnp.where(hole, jc, 0.0)
        jd = jnp.where(hole, jd, 1.0)
        p, u = ja * p + jb * u, jc * p + jd * u
        scale = jnp.abs(p) + jnp.abs(u)
        return (p / scale, u / scale), None

    (p, u), _ = jax.lax.scan(
        step,
        (p0, u0),
        (pa, pb, pc, pd, hole_index, is_hole),
        reverse=True,
    )
    return p / u


def input_impedance(
    params: InstrumentParams,
    fingering: Array,
    freqs: Array,
    air: AirProperties,
    *,
    model: AcousticModel = DEFAULT_MODEL,
    hole_correction_scale: Array | float = 1.0,
) -> Array:
    """Input impedance of the air column seen from the excitation plane ``x = 0``.

    Looks downstream into the bore with tone holes (open fraction per ``fingering``) and the
    radiating foot (unflanged, Silva et al. 2009). The excitation itself (windway, embouchure,
    reed, mouthpiece cavity) is NOT included; those corrections are applied by
    :func:`~resonant.acoustics.playing_frequencies` (see
    :func:`~resonant.acoustics.resonances.excitation_impedance`).

    Args:
        params: flat instrument parameters.
        fingering: ``(H,)`` open fractions.
        freqs: ``(F,)`` frequencies, Hz (> 0).
        air: air properties.
        model: static sub-model selection (default :data:`~resonant.acoustics.model.
            DEFAULT_MODEL`).

    Returns:
        ``(F,)`` complex128 array of acoustic impedance, Pa·s/m^3.
    """
    return input_impedance_batch(
        params,
        jnp.asarray(fingering)[None, :],
        freqs,
        air,
        model=model,
        hole_correction_scale=hole_correction_scale,
    )[0]


def impedance_batch(
    params: InstrumentParams,
    fingerings: Array,
    freqs: Array,
    air: AirProperties | None = None,
    *,
    model: AcousticModel = DEFAULT_MODEL,
) -> Array:
    """Batched input impedance ``(N, H)`` fingerings x ``(F,)`` freqs -> ``(N, F)`` complex.

    ``air`` defaults to :func:`resonant.physics.air_properties` at 20 °C, 50 % RH.
    """
    if air is None:
        air = air_properties()
    return input_impedance_batch(params, fingerings, freqs, air, model=model)
