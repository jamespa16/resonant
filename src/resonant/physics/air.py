"""Thermodynamic and transport properties of (humid) air.

All functions are written with :mod:`jax.numpy`, so they work on scalars or arrays and are
differentiable with respect to temperature, humidity and pressure (e.g. for sensitivity of tuning
to playing temperature).

References
----------
* O. Cramer, "The variation of the specific heat ratio and the speed of sound in air with
  temperature, pressure, humidity, and CO2 concentration", J. Acoust. Soc. Am. 93(5),
  2510-2516 (1993). Speed of sound, Eq. (15); valid 0-30 °C, 75-102 kPa, up to 6 % water vapour.
* R. S. Davis, "Equation for the determination of the density of moist air (1981/91)",
  Metrologia 29, 67-70 (1992); and A. Picard et al., "Revised formula for the density of moist
  air (CIPM-2007)", Metrologia 45, 149-155 (2008). Saturation vapour pressure, enhancement factor,
  compressibility factor and molar masses.
* W. Sutherland (1893) viscosity law, with the constants for air from F. M. White, *Viscous Fluid
  Flow*, 3rd ed., Table 1-2 / 1-3 (viscosity and thermal conductivity).
* A. Chaigne & J. Kergomard, *Acoustics of Musical Instruments* (Springer, 2016), Ch. 5:
  definitions of the viscous and thermal characteristic lengths ``l_v = mu / (rho c)`` and
  ``l_t = kappa / (rho c c_p)`` used by visco-thermal loss models.

The humidity dependence of viscosity and conductivity is neglected (< 1 % effect in the playing
range); the humidity dependence of density, speed of sound and ``gamma`` is included.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike
from pydantic import BaseModel, ConfigDict, Field

from resonant.units import GAS_CONSTANT, STANDARD_PRESSURE, ZERO_CELSIUS

#: Molar mass of water, kg/mol.
MOLAR_MASS_WATER = 18.015_28e-3
#: Molar mass of dry air with 400 ppm CO2, kg/mol (CIPM-2007).
MOLAR_MASS_DRY_AIR = 28.965_46e-3
#: Molar isobaric heat capacity of dry air near room temperature, J/(mol·K).
MOLAR_CP_DRY_AIR = 29.10
#: Molar isobaric heat capacity of water vapour near room temperature, J/(mol·K).
MOLAR_CP_WATER = 33.58
#: Default CO2 mole fraction (dry air reference composition).
DEFAULT_CO2_FRACTION = 0.0004


class AirProperties(NamedTuple):
    """Air properties at one state point (a JAX pytree; every field is an array, SI units).

    Attributes:
        temperature: absolute temperature T, K.
        pressure: static pressure p, Pa.
        c: speed of sound, m/s.
        rho: density, kg/m^3.
        mu: dynamic (shear) viscosity, Pa·s.
        kappa: thermal conductivity, W/(m·K).
        gamma: ratio of specific heats c_p / c_v (dimensionless).
        cp: specific heat at constant pressure, J/(kg·K).
        prandtl: Prandtl number mu * cp / kappa (dimensionless).
        water_fraction: mole fraction of water vapour x_w (dimensionless).
    """

    temperature: Array
    pressure: Array
    c: Array
    rho: Array
    mu: Array
    kappa: Array
    gamma: Array
    cp: Array
    prandtl: Array
    water_fraction: Array

    @property
    def rho_c(self) -> Array:
        """Specific characteristic impedance rho * c, Pa·s/m."""
        return self.rho * self.c

    @property
    def viscous_length(self) -> Array:
        """Viscous characteristic length l_v = mu / (rho c), m."""
        return self.mu / (self.rho * self.c)

    @property
    def thermal_length(self) -> Array:
        """Thermal characteristic length l_t = kappa / (rho c c_p), m."""
        return self.kappa / (self.rho * self.c * self.cp)


def saturation_vapour_pressure(temperature: ArrayLike) -> Array:
    """Saturation vapour pressure of water over a plane liquid surface, Pa (Davis 1992)."""
    t = jnp.asarray(temperature)
    return jnp.exp(1.237_884_7e-5 * t**2 - 1.912_131_6e-2 * t + 33.937_110_47 - 6.343_164_5e3 / t)


def water_mole_fraction(
    temperature: ArrayLike, relative_humidity: ArrayLike, pressure: ArrayLike
) -> Array:
    """Mole fraction of water vapour x_w from relative humidity in [0, 1] (Davis 1992)."""
    t = jnp.asarray(temperature)
    p = jnp.asarray(pressure)
    tc = t - ZERO_CELSIUS
    enhancement = 1.000_62 + 3.14e-8 * p + 5.6e-7 * tc**2
    return jnp.asarray(relative_humidity) * enhancement * saturation_vapour_pressure(t) / p


def speed_of_sound(
    temperature: ArrayLike,
    relative_humidity: ArrayLike = 0.5,
    pressure: ArrayLike = STANDARD_PRESSURE,
    co2_fraction: ArrayLike = DEFAULT_CO2_FRACTION,
) -> Array:
    """Zero-frequency speed of sound in humid air, m/s (Cramer 1993, Eq. 15)."""
    t = jnp.asarray(temperature) - ZERO_CELSIUS
    p = jnp.asarray(pressure)
    xw = water_mole_fraction(temperature, relative_humidity, pressure)
    xc = jnp.asarray(co2_fraction)
    return (
        331.5024
        + 0.603055 * t
        - 0.000528 * t**2
        + (51.471935 + 0.1495874 * t - 0.000782 * t**2) * xw
        + (-1.82e-7 + 3.73e-8 * t - 2.93e-10 * t**2) * p
        + (-85.20931 - 0.228525 * t + 5.91e-5 * t**2) * xc
        - 2.835149 * xw**2
        - 2.15e-13 * p**2
        + 29.179762 * xc**2
        + 0.000486 * xw * p * xc
    )


def density(
    temperature: ArrayLike,
    relative_humidity: ArrayLike = 0.5,
    pressure: ArrayLike = STANDARD_PRESSURE,
    co2_fraction: ArrayLike = DEFAULT_CO2_FRACTION,
) -> Array:
    """Density of humid air, kg/m^3 (CIPM-2007 equation, Picard et al. 2008)."""
    t = jnp.asarray(temperature)
    p = jnp.asarray(pressure)
    tc = t - ZERO_CELSIUS
    xw = water_mole_fraction(temperature, relative_humidity, pressure)
    ma = MOLAR_MASS_DRY_AIR + 12.011e-3 * (jnp.asarray(co2_fraction) - DEFAULT_CO2_FRACTION)
    z = (
        1.0
        - p
        / t
        * (
            1.581_23e-6
            - 2.9331e-8 * tc
            + 1.1043e-10 * tc**2
            + (5.707e-6 - 2.051e-8 * tc) * xw
            + (1.9898e-4 - 2.376e-6 * tc) * xw**2
        )
        + (p / t) ** 2 * (1.83e-11 - 0.765e-8 * xw**2)
    )
    return p * ma / (z * GAS_CONSTANT * t) * (1.0 - xw * (1.0 - MOLAR_MASS_WATER / ma))


def dynamic_viscosity(temperature: ArrayLike) -> Array:
    """Dynamic viscosity of air, Pa·s (Sutherland's law; mu0 = 1.716e-5, S = 110.4 K)."""
    t = jnp.asarray(temperature)
    t0 = ZERO_CELSIUS
    return 1.716e-5 * (t / t0) ** 1.5 * (t0 + 110.4) / (t + 110.4)


def thermal_conductivity(temperature: ArrayLike) -> Array:
    """Thermal conductivity of air, W/(m·K) (Sutherland form; k0 = 0.02414, S = 194 K)."""
    t = jnp.asarray(temperature)
    t0 = ZERO_CELSIUS
    return 0.02414 * (t / t0) ** 1.5 * (t0 + 194.0) / (t + 194.0)


def air_properties(
    temperature: ArrayLike = ZERO_CELSIUS + 20.0,
    relative_humidity: ArrayLike = 0.5,
    pressure: ArrayLike = STANDARD_PRESSURE,
    co2_fraction: ArrayLike = DEFAULT_CO2_FRACTION,
) -> AirProperties:
    """Compute all air properties for a state point.

    Args:
        temperature: absolute temperature, K.
        relative_humidity: relative humidity in [0, 1].
        pressure: static pressure, Pa.
        co2_fraction: CO2 mole fraction (0.0004 for ~400 ppm).

    Returns:
        An :class:`AirProperties` pytree. Inputs may be arrays (results broadcast) and the
        function is differentiable with ``jax.grad``.
    """
    t = jnp.asarray(temperature, dtype=float)
    p = jnp.asarray(pressure, dtype=float)
    xw = water_mole_fraction(t, relative_humidity, p)
    # Molar heat capacities of the ideal mixture -> gamma and specific c_p.
    cp_molar = (1.0 - xw) * MOLAR_CP_DRY_AIR + xw * MOLAR_CP_WATER
    gamma = cp_molar / (cp_molar - GAS_CONSTANT)
    molar_mass = (1.0 - xw) * MOLAR_MASS_DRY_AIR + xw * MOLAR_MASS_WATER
    cp = cp_molar / molar_mass
    mu = dynamic_viscosity(t)
    kappa = thermal_conductivity(t)
    return AirProperties(
        temperature=t,
        pressure=p,
        c=speed_of_sound(t, relative_humidity, p, co2_fraction),
        rho=density(t, relative_humidity, p, co2_fraction),
        mu=mu,
        kappa=kappa,
        gamma=gamma,
        cp=cp,
        prandtl=mu * cp / kappa,
        water_fraction=xw,
    )


class PhysicalConditions(BaseModel):
    """Physical conditions of the air inside the instrument (stored in project files).

    The defaults describe a room at 20 °C. Air inside a played instrument is warmer and wetter
    (breath is ~35 °C, saturated, cooling along the bore); designers commonly use 25-30 °C.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature_celsius: float = Field(20.0, ge=-20.0, le=60.0, description="Air temperature, °C")
    relative_humidity: float = Field(0.5, ge=0.0, le=1.0, description="Relative humidity, 0-1")
    pressure: float = Field(STANDARD_PRESSURE, gt=0.0, description="Static pressure, Pa")
    co2_fraction: float = Field(
        DEFAULT_CO2_FRACTION, ge=0.0, le=0.1, description="CO2 mole fraction"
    )

    @property
    def temperature(self) -> float:
        """Absolute temperature, K."""
        return self.temperature_celsius + ZERO_CELSIUS

    def air(self) -> AirProperties:
        """Evaluate :func:`air_properties` for these conditions."""
        return air_properties(
            self.temperature, self.relative_humidity, self.pressure, self.co2_fraction
        )
