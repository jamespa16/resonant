"""Visco-thermal wall losses in a cylindrical duct (Zwikker–Kosten model).

For a rigid cylinder of radius ``a`` filled with air, the plane-mode transmission-line
parameters per unit length are (Zwikker & Kosten 1949; Keefe 1984, Eqs. 1-4; Chaigne &
Kergomard 2016, §5.5)::

    Z_v = j ω ρ / (S (1 - F(w_v)))                (series impedance per unit length)
    Y_t = j ω S / (ρ c²) · (1 + (γ - 1) F(w_t))   (shunt admittance per unit length)

    F(w) = 2 I_1(w) / (w I_0(w)),   w_v = a sqrt(j ω ρ / μ),   w_t = a sqrt(j ω ρ c_p / κ)

so that the propagation constant and characteristic impedance are ``Γ = sqrt(Z_v Y_t)`` and
``Z_c = sqrt(Z_v / Y_t)`` (time convention ``exp(+jωt)``; waves ``exp(∓Γx)``). The complex
wavenumber is ``k = -j Γ`` (``Re k > 0``, ``Im k < 0``).

``|w_v| = r_v = a sqrt(ω ρ / μ)`` is Keefe's "shear wave number". Keefe's widely used closed
forms (Keefe 1984, Eqs. 7-8)::

    Z_c ≈ (ρc/S) [1 + 0.369/r_v - j (0.369/r_v + 1.149/r_v² + 0.303/r_v³)]
    Γ   ≈ (ω/c) [1.045/r_v + 1.080/r_v² + 0.750/r_v³ + j (1 + 1.045/r_v)]

are the large-``r_v`` expansion of the same model for air (γ = 1.4, Pr ≈ 0.71); they are
provided in :func:`keefe_wave_parameters` for validation. The production code evaluates
``F`` with a backward-recurrence continued fraction (exact to ~1e-13 for
``|w| <= 12``) and its asymptotic series beyond, so it is accurate for narrow tone holes at
low frequency (small ``r_v``) as well as wide bores.

References
----------
* C. Zwikker & C. W. Kosten, *Sound Absorbing Materials* (Elsevier, 1949).
* D. H. Keefe, "Acoustical wave propagation in cylindrical ducts: Transmission line parameter
  approximations for isothermal and nonisothermal boundary conditions", J. Acoust. Soc. Am.
  75(1), 58-62 (1984).
* A. Chaigne & J. Kergomard, *Acoustics of Musical Instruments* (Springer, 2016), Ch. 5.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from resonant.physics.air import AirProperties

__all__ = [
    "WaveParameters",
    "bessel_ratio_i1_i0",
    "keefe_wave_parameters",
    "lossless_wave_parameters",
    "shear_wave_number",
    "wave_parameters",
    "zk_function",
]

#: Depth of the continued fraction for I1/I0 and the |w| threshold above which the asymptotic
#: series is used instead (max error of I1/I0: 2e-13 for the continued fraction on |w| <= 12,
#: 3e-8 for the series at |w| = 12, i.e. < 1e-9 relative on k and Z_c).
_CF_DEPTH = 20
_CF_SWITCH = 12.0


class WaveParameters(NamedTuple):
    """Complex wavenumber ``k = -jΓ`` (rad/m) and characteristic impedance ``Z_c`` (Pa·s/m^3)."""

    k: Array
    zc: Array


def bessel_ratio_i1_i0(w: ArrayLike) -> Array:
    """``I_1(w) / I_0(w)`` for complex ``w`` with ``Re w > 0`` (JAX, differentiable).

    Uses the continued fraction ``I_1/I_0 = 1 / (2/w + 1 / (4/w + 1 / (6/w + ...)))``
    (Abramowitz & Stegun 9.6.26 recurrence, evaluated backwards) for ``|w| <= 12`` and the
    Hankel asymptotic expansion
    ``1 - 1/(2w) - 1/(8w²) - 1/(8w³) - 25/(128w⁴) - 13/(32w⁵) - 1073/(1024w⁶)`` (A&S 9.7.1)
    beyond. Both branches are finite everywhere they are evaluated, so the
    ``jnp.where`` blend has well-defined gradients.
    """
    w = jnp.asarray(w, dtype=complex)
    # Continued fraction (backward recurrence), evaluated at a clipped argument so that it
    # stays cheap and well-conditioned where it is not selected.
    wc = jnp.where(jnp.abs(w) <= _CF_SWITCH, w, _CF_SWITCH * w / jnp.abs(w))
    t = 2.0 * (_CF_DEPTH + 1) / wc
    for n in range(_CF_DEPTH, 0, -1):  # unrolled: much faster at run time than fori_loop
        t = 2.0 * n / wc + 1.0 / t
    cf = 1.0 / t
    # Asymptotic series, evaluated at an argument kept away from 0.
    wa = jnp.where(jnp.abs(w) > _CF_SWITCH, w, _CF_SWITCH * w / jnp.abs(w))
    iw = 1.0 / wa
    asym = 1.0 - iw * (
        0.5
        + iw
        * (0.125 + iw * (0.125 + iw * (25.0 / 128.0 + iw * (13.0 / 32.0 + iw * 1073.0 / 1024.0))))
    )
    return jnp.where(jnp.abs(w) <= _CF_SWITCH, cf, asym)


def zk_function(w: ArrayLike) -> Array:
    """Zwikker–Kosten function ``F(w) = 2 I_1(w) / (w I_0(w))``."""
    w = jnp.asarray(w, dtype=complex)
    return 2.0 * bessel_ratio_i1_i0(w) / w


def shear_wave_number(radius: ArrayLike, omega: ArrayLike, air: AirProperties) -> Array:
    """Keefe's shear wave number ``r_v = a sqrt(ω ρ / μ)`` (dimensionless)."""
    return jnp.asarray(radius) * jnp.sqrt(jnp.asarray(omega) * air.rho / air.mu)


def wave_parameters(radius: ArrayLike, omega: ArrayLike, air: AirProperties) -> WaveParameters:
    """Lossy (Zwikker–Kosten) wavenumber and characteristic impedance of a cylinder.

    Args:
        radius: duct radius ``a``, m (broadcasts with ``omega``).
        omega: angular frequency ``ω > 0``, rad/s.
        air: air properties.

    Returns:
        :class:`WaveParameters` with complex ``k`` (``Re k ≈ ω/v_phase``, ``Im k = -α``) and
        complex ``Z_c`` in Pa·s/m^3.
    """
    a = jnp.asarray(radius)
    om = jnp.asarray(omega)
    s = jnp.pi * a**2
    rot = jnp.exp(0.25j * jnp.pi)  # sqrt(j)
    rv = a * jnp.sqrt(om * air.rho / air.mu)
    rt = rv * jnp.sqrt(air.prandtl)
    fv = zk_function(rv * rot)
    ft = zk_function(rt * rot)
    zv = 1j * om * air.rho / (s * (1.0 - fv))
    yt = 1j * om * s / (air.rho * air.c**2) * (1.0 + (air.gamma - 1.0) * ft)
    gamma = jnp.sqrt(zv * yt)  # principal branch: Re >= 0
    zc = jnp.sqrt(zv / yt)
    return WaveParameters(k=-1j * gamma, zc=zc)


def lossless_wave_parameters(
    radius: ArrayLike, omega: ArrayLike, air: AirProperties
) -> WaveParameters:
    """Lossless ``k = ω / c`` and ``Z_c = ρ c / (π a²)`` (as complex arrays)."""
    a = jnp.asarray(radius)
    om = jnp.asarray(omega)
    k = om / air.c + 0j * a
    zc = air.rho * air.c / (jnp.pi * a**2) + 0j * om
    return WaveParameters(k=k, zc=zc)


def keefe_wave_parameters(
    radius: ArrayLike, omega: ArrayLike, air: AirProperties
) -> WaveParameters:
    """Keefe (1984) closed-form large-``r_v`` approximation (for validation)."""
    a = jnp.asarray(radius)
    om = jnp.asarray(omega)
    rv = shear_wave_number(a, om, air)
    z0 = air.rho * air.c / (jnp.pi * a**2)
    zc = z0 * (1 + 0.369 / rv - 1j * (0.369 / rv + 1.149 / rv**2 + 0.303 / rv**3))
    gamma = (om / air.c) * (1.045 / rv + 1.080 / rv**2 + 0.750 / rv**3 + 1j * (1.0 + 1.045 / rv))
    return WaveParameters(k=-1j * gamma, zc=zc)
