"""Tone-hole transfer matrices (open, closed and partly covered).

Each hole is a symmetric T-section (Keefe 1982, 1990)::

    T = [[1, Za/2], [0, 1]] · [[1, 0], [1/Zs, 1]] · [[1, Za/2], [0, 1]]
      = [[1 + Za/(2Zs), Za (1 + Za/(4Zs))], [1/Zs, 1 + Za/(2Zs)]]

with the series impedance ``Za = j ω ρ t_a / (π a²)`` (``a`` = main bore radius at the hole,
``t_a < 0``) and the shunt impedance ``Zs`` of the hole. Following Dalmont et al. (2002) and
Nederveen et al. (1998) (as summarised by Wang et al. 2025, arXiv:2409.04853, Eqs. B1-B11)::

    Zs(closed) = j Zh [k t_i - cot(k (t + t_m))]
    Zs(open)   = j Zh [k t_i + tan(k (t + t_m + t_r))]

i.e. an inertance of length ``t_i`` in series with the chimney (height ``t``, extended by the
matching-volume length ``t_m``) closed by a rigid wall (closed) or by the radiation impedance
(open). We evaluate the chimney with the lossy frustum matrix of
:mod:`resonant.acoustics.ducts` (from the inner radius ``b_i`` at the bore to the outer
radius ``b`` - a conical undercut) terminated by the load admittance ``Y_L`` (0 for a closed
hole, ``1/Z_r`` for an open one, ``Z_r`` from :func:`~resonant.acoustics.radiation.
hole_radiation_impedance`), so the formulas above are recovered in the lossless cylindrical
limit, with visco-thermal losses and radiation resistance included.

Length corrections (``δ = b_i / a``):

* inner, open and closed (Lefebvre & Scavone 2012, JASA 131, Eq. 11 and its frequency
  factor)::

      t_i = b_i (0.822 - 0.095δ - 1.566δ² + 2.138δ³ - 1.640δ⁴ + 0.502δ⁵) · G
      G = 1 + (1 - 4.56δ + 6.55δ²)(0.17ka + 0.92(ka)² + 0.16(ka)³ - 0.29(ka)⁴)

  (``ka`` of the main bore, clipped to 1.5 where the quartic fit stops being meaningful)

* series (Lefebvre & Scavone 2012)::

      t_a(open)   = b_i δ² [-0.35 + 0.06 tanh(2.7 t / b_i)]
      t_a(closed) = b_i δ² [-0.12 - 0.17 tanh(2.4 t / b_i)]

Alternative corrections (Dalmont et al. 2002, Nederveen et al. 1998 matching volume, plain
flanged/unflanged hole radiation) can be selected with :class:`~resonant.acoustics.model.
AcousticModel`; they are used to cross-validate against OpenWInD.

* matching volume of a hole *drilled* through a thick wall (Lefebvre 2011 thesis; Wang et al.
  2025 Eq. 11), ``t_m = t b_i² / (8 a (a + t))``, which tends to Nederveen's
  ``b δ / 8`` for long chimneys.

Partly covered holes (open fraction ``φ`` in ``(0, 1)``, "half-holing"): the outer aperture
is modelled as an opening of area ``φ π b²``. Its radiation inertance scales as
``1/sqrt(area)``, so the chimney load admittance is ``Y_L = sqrt(φ) / Z_r(b)``; the series
correction is interpolated linearly, ``t_a = φ t_a(open) + (1 - φ) t_a(closed)``. This is
continuous and smooth in ``φ`` and exact at ``φ = 0`` (closed) and ``φ = 1`` (open). It is a
rough model (no extra constriction inertance, no dependence on which side is covered).

Hole tilt is ignored acoustically (the chimney length along the hole axis is used as is).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from resonant.acoustics.ducts import Matrix, frustum_matrix
from resonant.acoustics.model import DEFAULT_MODEL, AcousticModel
from resonant.acoustics.radiation import hole_radiation_impedance, radiation_impedance
from resonant.physics.air import AirProperties

__all__ = [
    "HoleCorrections",
    "hole_corrections",
    "hole_matrix",
    "hole_shunt_series",
    "t_matrix",
]


class HoleCorrections(NamedTuple):
    """Length corrections of a tone hole, m."""

    inner: Array
    series_open: Array
    series_closed: Array
    matching: Array


def hole_corrections(
    inner_radius: ArrayLike,
    bore_radius: ArrayLike,
    chimney: ArrayLike,
    ka: ArrayLike = 0.0,
    model: AcousticModel = DEFAULT_MODEL,
    *,
    scale: ArrayLike = 1.0,
) -> HoleCorrections:
    """Length corrections of a tone hole (see module docstring and :class:`AcousticModel`).

    Args:
        inner_radius: hole radius at the bore ``b_i``, m.
        bore_radius: main bore radius ``a`` at the hole, m.
        chimney: chimney height ``t``, m.
        ka: Helmholtz number of the main bore (``k a``) for the frequency factor of ``t_i``
            (Lefebvre & Scavone model only).
        model: sub-model selection.
        scale: multiplier on the inner and series length corrections (calibration hook;
            ``1.0`` = the published correction). Traced, so it is differentiable.
    """
    b = jnp.asarray(inner_radius)
    a = jnp.asarray(bore_radius)
    t = jnp.asarray(chimney)
    d = jnp.clip(b / a, 0.0, 1.0)
    if model.hole_corrections == "lefebvre_scavone_2012":
        # The fit is only valid at low Helmholtz numbers; it is frozen beyond ka = 1.5.
        x = jnp.clip(jnp.asarray(ka), 0.0, 1.5)
        g = 1.0 + (1.0 - 4.56 * d + 6.55 * d**2) * (
            0.17 * x + 0.92 * x**2 + 0.16 * x**3 - 0.29 * x**4
        )
        poly = 0.822 - 0.095 * d - 1.566 * d**2 + 2.138 * d**3 - 1.640 * d**4 + 0.502 * d**5
        t_i = b * poly * g
        t_ao = b * d**2 * (-0.35 + 0.06 * jnp.tanh(2.7 * t / b))
        t_ac = b * d**2 * (-0.12 - 0.17 * jnp.tanh(2.4 * t / b))
    elif model.hole_corrections == "dalmont_2002":
        t_i = b * (0.82 - 0.193 * d - 1.09 * d**2 + 1.27 * d**3 - 0.71 * d**4)
        t_ao = b * d**2 * (-0.37 + 0.087 * d)
        t_ac = t_ao
    else:
        raise ValueError(f"unknown hole_corrections {model.hole_corrections!r}")
    if model.matching_volume == "drilled":
        t_m = t * b**2 / (8.0 * a * (a + t))
    elif model.matching_volume == "nederveen":
        t_m = b * d * (1.0 + 0.207 * d**3) / 8.0
    else:
        t_m = jnp.zeros_like(t_i)
    s = jnp.asarray(scale)
    return HoleCorrections(
        inner=t_i * s, series_open=t_ao * s, series_closed=t_ac * s, matching=t_m
    )


def hole_shunt_series(
    *,
    bore_radius: ArrayLike,
    hole_radius: ArrayLike,
    inner_radius: ArrayLike,
    chimney: ArrayLike,
    pad_height: ArrayLike,
    pad_radius: ArrayLike,
    open_fraction: ArrayLike,
    omega: ArrayLike,
    air: AirProperties,
    model: AcousticModel = DEFAULT_MODEL,
    correction_scale: ArrayLike = 1.0,
) -> tuple[Array, Array]:
    """Shunt ``Zs`` and series ``Za`` impedances (Pa·s/m^3) of tone holes.

    All geometric arguments broadcast together with ``omega`` and ``open_fraction``; e.g.
    hole arrays of shape ``(H, 1)``, ``omega`` of shape ``(F,)`` and ``open_fraction`` of shape
    ``(N, H, 1)`` give ``(N, H, F)`` results.
    """
    a = jnp.asarray(bore_radius)
    b = jnp.asarray(hole_radius)
    bi = jnp.asarray(inner_radius)
    t = jnp.asarray(chimney)
    om = jnp.asarray(omega)
    phi = jnp.clip(jnp.asarray(open_fraction), 0.0, 1.0)
    k0 = om / air.c
    corr = hole_corrections(bi, a, t, k0 * a, model, scale=correction_scale)
    # Chimney (conical undercut b_i -> b), lengthened by the matching volume at the bore end.
    ch = frustum_matrix(bi, b, t + corr.matching, om, air, lossy=model.lossy)
    if model.hole_radiation == "thick_flange":
        zr = hole_radiation_impedance(b, om, air, a + t, pad_height, pad_radius)
    else:
        zr = radiation_impedance(b, om, air, model.hole_radiation)
    phi_pos = phi > 0.0
    aperture = jnp.where(phi_pos, jnp.sqrt(jnp.where(phi_pos, phi, 1.0)), 0.0)
    y_load = aperture / zr
    ca, cb, cc, cd = ch
    z_chimney = (ca + cb * y_load) / (cc + cd * y_load)
    z_inner = 1j * om * air.rho * corr.inner / (jnp.pi * bi**2)
    zs = z_inner + z_chimney
    t_a = phi * corr.series_open + (1.0 - phi) * corr.series_closed
    za = 1j * om * air.rho * t_a / (jnp.pi * a**2)
    return zs, za + 0j * zs


def t_matrix(zs: ArrayLike, za: ArrayLike) -> Matrix:
    """Symmetric T-section matrix from shunt ``Zs`` and total series ``Za`` (Keefe 1982)."""
    zs = jnp.asarray(zs)
    za = jnp.asarray(za)
    ys = 1.0 / zs
    a = 1.0 + 0.5 * za * ys
    return a, za * (1.0 + 0.25 * za * ys), ys + 0j * a, a


def hole_matrix(
    *,
    bore_radius: ArrayLike,
    hole_radius: ArrayLike,
    inner_radius: ArrayLike,
    chimney: ArrayLike,
    pad_height: ArrayLike,
    pad_radius: ArrayLike,
    open_fraction: ArrayLike,
    omega: ArrayLike,
    air: AirProperties,
    model: AcousticModel = DEFAULT_MODEL,
    correction_scale: ArrayLike = 1.0,
) -> Matrix:
    """Transfer matrix of tone holes (see :func:`hole_shunt_series` for broadcasting)."""
    zs, za = hole_shunt_series(
        bore_radius=bore_radius,
        hole_radius=hole_radius,
        inner_radius=inner_radius,
        chimney=chimney,
        pad_height=pad_height,
        pad_radius=pad_radius,
        open_fraction=open_fraction,
        omega=omega,
        air=air,
        model=model,
        correction_scale=correction_scale,
    )
    return t_matrix(zs, za)
