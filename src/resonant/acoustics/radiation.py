"""Radiation impedance of open pipe ends and open tone holes.

Pipe ends
    Silva, Guillemain, Kergomard, Mallaroni & Norris, "Approximation formulae for the acoustic
    radiation impedance of a cylindrical pipe", J. Sound Vib. 322, 255-263 (2009), the
    non-causal (2,6) Padé fits to the Levine–Schwinger (unflanged) and Norris–Sheng
    (infinite flange) exact results (their Table 1, Eqs. 20-22)::

        |R| = (1 + a1 (ka)²) / (1 + (β + a1)(ka)² + a2 (ka)⁴ + a3 (ka)⁶)
        L/a = η (1 + b1 (ka)²) / (1 + b2 (ka)² + b3 (ka)⁴ + b4 (ka)⁶)
        R   = -|R| exp(-2 j k L)          (our exp(+jωt) convention: complex conjugate of
                                          the paper's exp(-jωt) expression)
        Z_r = Z_c (1 + R) / (1 - R)

    unflanged: β = 1/2, η = 0.6133, a = (0.800, 0.266, 0.0263),
    b = (0.0599, 0.238, -0.0153, 0.00150); infinite flange: β = 1, η = 0.8216,
    a = (0.730, 0.372, 0.0231), b = (0.244, 0.723, -0.0198, 0.00366). Accurate to about 2 %
    for ``ka < 3`` (below the first transverse mode cut-on, ka = 3.83).

Tone holes
    A hole drilled through a cylindrical wall of outer radius ``a + t`` radiates like a pipe
    with a finite cylindrical "flange". Its low-frequency length correction is (Dalmont,
    Nederveen & Joly 2001; Lefebvre & Scavone 2012; quoted e.g. by Wang et al., "Acoustic
    characterization of the resonator in the Chinese transverse flute (dizi)", arXiv:2409.04853,
    Eq. B10)::

        t_r = b [0.8216 - 0.47 (b / (a + t))^0.8]

    We use the infinite-flange Silva formula with ``η`` replaced by this value (keeping the
    flanged frequency dependence and resistance). This is an approximation: the radiation
    resistance of a hole in a cylinder lies between the flanged and unflanged values.

Keyed pads
    An open pad of radius ``R_p`` at height ``h`` above a hole of radius ``b`` lengthens the
    end correction. We use the Dalmont, Nederveen & Joly (2001) power-law fit as commonly
    quoted, ``t_pad = 0.61 b (R_p/b)^0.18 (b/h)^0.39``, combined with the unpadded correction
    by a smooth maximum ``(t_r^4 + t_pad^4)^(1/4)`` so that a pad far away (``h → ∞``) recovers
    the open-hole value. The coefficients were recalled from secondary sources and are **not
    verified** against the original paper (see validation report).
"""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from resonant.physics.air import AirProperties

__all__ = [
    "SILVA_FLANGED",
    "SILVA_UNFLANGED",
    "hole_radiation_impedance",
    "hole_radiation_length",
    "pad_length_correction",
    "radiation_impedance",
    "silva_radiation",
]

#: (beta, eta, a1, a2, a3, b1, b2, b3, b4) of Silva et al. (2009), Table 1.
SILVA_UNFLANGED = (0.5, 0.6133, 0.800, 0.266, 0.0263, 0.0599, 0.238, -0.0153, 0.00150)
SILVA_FLANGED = (1.0, 0.8216, 0.730, 0.372, 0.0231, 0.244, 0.723, -0.0198, 0.00366)


def silva_radiation(
    ka: ArrayLike,
    coeffs: tuple[float, ...],
    eta: ArrayLike | None = None,
) -> Array:
    """Normalised radiation impedance ``Z_r / Z_c`` from the Silva et al. (2009) fit.

    Args:
        ka: Helmholtz number (``k = ω/c``, ``a`` = radius of the opening).
        coeffs: :data:`SILVA_UNFLANGED` or :data:`SILVA_FLANGED`.
        eta: optional override of the low-frequency length correction ``η = L(0)/a``.
    """
    beta, eta0, a1, a2, a3, b1, b2, b3, b4 = coeffs
    x = jnp.asarray(ka)
    x2 = x * x
    mod_r = (1.0 + a1 * x2) / (1.0 + (beta + a1) * x2 + a2 * x2**2 + a3 * x2**3)
    e = eta0 if eta is None else jnp.asarray(eta)
    l_over_a = e * (1.0 + b1 * x2) / (1.0 + b2 * x2 + b3 * x2**2 + b4 * x2**3)
    r = -mod_r * jnp.exp(-2j * x * l_over_a)
    return (1.0 + r) / (1.0 - r)


def radiation_impedance(
    radius: ArrayLike,
    omega: ArrayLike,
    air: AirProperties,
    kind: Literal["unflanged", "flanged"] = "unflanged",
) -> Array:
    """Radiation impedance ``Z_r`` (Pa·s/m^3) of an open pipe end of ``radius``."""
    a = jnp.asarray(radius)
    ka = jnp.asarray(omega) / air.c * a
    coeffs = SILVA_UNFLANGED if kind == "unflanged" else SILVA_FLANGED
    zc = air.rho * air.c / (jnp.pi * a**2)
    return zc * silva_radiation(ka, coeffs)


def pad_length_correction(
    hole_radius: ArrayLike, pad_height: ArrayLike, pad_radius: ArrayLike
) -> Array:
    """Pad end correction ``0.61 b (R_p/b)^0.18 (b/h)^0.39`` (0 where ``h <= 0``), m."""
    b = jnp.asarray(hole_radius)
    h = jnp.asarray(pad_height)
    rp = jnp.asarray(pad_radius)
    has_pad = h > 0.0
    h_safe = jnp.where(has_pad, h, 1.0)
    rp_safe = jnp.where(has_pad, jnp.maximum(rp, b), b)
    t = 0.61 * b * (rp_safe / b) ** 0.18 * (b / h_safe) ** 0.39
    return jnp.where(has_pad, t, 0.0)


def hole_radiation_length(
    hole_radius: ArrayLike,
    outer_radius: ArrayLike,
    pad_height: ArrayLike = 0.0,
    pad_radius: ArrayLike = 0.0,
) -> Array:
    """Low-frequency radiation length correction of an open hole (see module docstring), m.

    Args:
        hole_radius: radius ``b`` of the hole at the outer surface, m.
        outer_radius: outer radius of the body at the hole (``a + t``), m.
        pad_height, pad_radius: open key pad geometry (0 for finger holes), m.
    """
    b = jnp.asarray(hole_radius)
    ratio = jnp.clip(b / jnp.asarray(outer_radius), 1e-6, 1.0)
    t_r = b * (0.8216 - 0.47 * ratio**0.8)
    t_pad = pad_length_correction(b, pad_height, pad_radius)
    return (t_r**4 + t_pad**4) ** 0.25


def hole_radiation_impedance(
    hole_radius: ArrayLike,
    omega: ArrayLike,
    air: AirProperties,
    outer_radius: ArrayLike,
    pad_height: ArrayLike = 0.0,
    pad_radius: ArrayLike = 0.0,
) -> Array:
    """Radiation impedance of an open tone hole, Pa·s/m^3 (flanged Silva fit, η from t_r/b)."""
    b = jnp.asarray(hole_radius)
    eta = hole_radiation_length(b, outer_radius, pad_height, pad_radius) / b
    ka = jnp.asarray(omega) / air.c * b
    zc = air.rho * air.c / (jnp.pi * b**2)
    return zc * silva_radiation(ka, SILVA_FLANGED, eta=eta)
