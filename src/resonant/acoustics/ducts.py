"""Transfer matrices of lossy cylinders and conical frusta.

A transfer matrix relates pressure and volume velocity at the input (1) and output (2) of an
element, ``[p1, U1]^T = [[A, B], [C, D]] [p2, U2]^T`` (``exp(+jωt)``; ``U`` positive towards
the output). Matrices are represented as tuples ``(A, B, C, D)`` of broadcastable complex
arrays so that they vectorise over frequencies, segments and fingerings.

Conical frustum
    Exact spherical-wave solution between two spherical/planar sections at distances ``x1``,
    ``x2 = x1 + L`` from the apex (Chaigne & Kergomard 2016, Eq. 7.92; Ernoult et al. 2020,
    Acta Acustica 106, App. A; also Wang et al. 2025, Eq. 3). With ``β_i = 1 / x_i =
    (r2 - r1) / (r_i L)`` (signed; the apex may be on either side)::

        A = (r2/r1) cos kL - β1 sin(kL) / k
        B = j ρc / (π r1 r2) sin kL
        C = j π r1 r2 / (ρc) [(1 + β1 β2 / k²) sin kL - β1 β2 L cos(kL) / k]
        D = (r1/r2) cos kL + β2 sin(kL) / k

    Written in terms of ``β`` rather than ``x1, x2`` this is a polynomial in the taper and
    reduces *exactly* to the cylinder matrix at ``β = 0``: no branch, no division by
    ``r2 - r1``, and gradients stay finite for ``r1 → r2``. ``det = AD - BC = 1``.

Losses
    Visco-thermal losses enter through the complex wavenumber ``k`` and characteristic
    impedance of :func:`resonant.acoustics.losses.wave_parameters`, evaluated at the mean
    radius of the frustum (the standard approximation of Chaigne & Kergomard 2016 §7.5.3 and
    Ernoult et al. 2020; accurate for frusta whose radius varies by a few tens of percent;
    split longer cones with ``to_params(max_segment_length=...)``). In the formulas above
    ``ρc`` is replaced by ``S_m Z_c(r_m)``.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from resonant.acoustics.losses import lossless_wave_parameters, wave_parameters
from resonant.physics.air import AirProperties

__all__ = ["Matrix", "cylinder_matrix", "frustum_matrix", "frustum_matrix_slope", "matmul"]

Matrix = tuple[Array, Array, Array, Array]
"""A 2x2 transfer matrix ``(A, B, C, D)``."""


def matmul(m1: Matrix, m2: Matrix) -> Matrix:
    """Product ``m1 @ m2`` of 2x2 matrices stored as tuples."""
    a1, b1, c1, d1 = m1
    a2, b2, c2, d2 = m2
    return (a1 * a2 + b1 * c2, a1 * b2 + b1 * d2, c1 * a2 + d1 * c2, c1 * b2 + d1 * d2)


def frustum_matrix_slope(
    r1: ArrayLike,
    r2: ArrayLike,
    slope: ArrayLike,
    length: ArrayLike,
    omega: ArrayLike,
    air: AirProperties,
    *,
    lossy: bool = True,
) -> Matrix:
    """Transfer matrix of a conical frustum given its end radii and taper ``dr/dx``.

    Passing the slope separately (rather than ``(r2 - r1) / L``) keeps zero-length pieces
    well defined, which the bore assembly relies on.

    Args:
        r1, r2: radii at input and output, m.
        slope: ``dr/dx`` of the frustum (consistent with ``r2 = r1 + slope * length``).
        length: frustum length ``L >= 0``, m.
        omega: angular frequency, rad/s.
        air: air properties.
        lossy: include visco-thermal losses (evaluated at the mean radius).
    """
    r1 = jnp.asarray(r1)
    r2 = jnp.asarray(r2)
    s = jnp.asarray(slope)
    length = jnp.asarray(length)
    rm = 0.5 * (r1 + r2)
    wp = wave_parameters(rm, omega, air) if lossy else lossless_wave_parameters(rm, omega, air)
    k = wp.k
    rhoc = jnp.pi * rm**2 * wp.zc  # S_m Z_c(r_m): complex "ρc" including losses
    b1 = s / r1
    b2 = s / r2
    kl = k * length
    cs = jnp.cos(kl)
    sn = jnp.sin(kl)
    sk = sn / k
    a = (r2 / r1) * cs - b1 * sk
    b = 1j * rhoc / (jnp.pi * r1 * r2) * sn
    c = 1j * jnp.pi * r1 * r2 / rhoc * ((1.0 + b1 * b2 / k**2) * sn - b1 * b2 * length * cs / k)
    d = (r1 / r2) * cs + b2 * sk
    return a, b, c, d


def frustum_matrix(
    r1: ArrayLike,
    r2: ArrayLike,
    length: ArrayLike,
    omega: ArrayLike,
    air: AirProperties,
    *,
    lossy: bool = True,
) -> Matrix:
    """Transfer matrix of a conical frustum of ``length > 0`` from ``r1`` to ``r2``."""
    length = jnp.asarray(length)
    slope = (jnp.asarray(r2) - jnp.asarray(r1)) / length
    return frustum_matrix_slope(r1, r2, slope, length, omega, air, lossy=lossy)


def cylinder_matrix(
    radius: ArrayLike,
    length: ArrayLike,
    omega: ArrayLike,
    air: AirProperties,
    *,
    lossy: bool = True,
) -> Matrix:
    """Transfer matrix of a cylinder: ``[[cos kL, j Z_c sin kL], [j sin kL / Z_c, cos kL]]``."""
    r = jnp.asarray(radius)
    wp = wave_parameters(r, omega, air) if lossy else lossless_wave_parameters(r, omega, air)
    kl = wp.k * jnp.asarray(length)
    cs = jnp.cos(kl)
    sn = jnp.sin(kl)
    return cs, 1j * wp.zc * sn, 1j * sn / wp.zc, cs
