"""Unit conventions and conversion helpers.

Resonant uses **SI units everywhere internally**:

==============  =================  ==========================================
Quantity        Unit               Notes
==============  =================  ==========================================
length          metre (m)          bore radii, hole positions, wall thickness
time            second (s)
frequency       hertz (Hz)
pressure        pascal (Pa)
temperature     kelvin (K)         project files use ``temperature_celsius``
angle           radian (rad)       hole azimuth/tilt
volume          cubic metre (m^3)  mouthpiece volumes
acoustic imp.   Pa·s/m^3           ``Z = p / U`` (volume velocity)
pitch interval  cents              1200 cents per octave
==============  =================  ==========================================

Millimetres and degrees are for display and user input only; convert at the boundary with
:func:`mm` / :func:`to_mm` and :func:`deg` / :func:`to_deg`. The helpers accept Python floats,
NumPy arrays and JAX arrays (they are plain arithmetic, so they trace under ``jit``/``grad``).
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

#: One millimetre in metres.
MM = 1e-3
#: One centimetre in metres.
CM = 1e-2
#: 0 °C in kelvin.
ZERO_CELSIUS = 273.15
#: Standard atmospheric pressure in pascals.
STANDARD_PRESSURE = 101_325.0
#: Molar gas constant, J/(mol·K) (CODATA 2018 exact value).
GAS_CONSTANT = 8.314_462_618
#: Cents per octave.
CENTS_PER_OCTAVE = 1200.0


def mm[T: (float, np.ndarray, Array)](value: T) -> T:
    """Convert millimetres to metres."""
    return value / 1000.0


def to_mm[T: (float, np.ndarray, Array)](value: T) -> T:
    """Convert metres to millimetres."""
    return value * 1000.0


def cm[T: (float, np.ndarray, Array)](value: T) -> T:
    """Convert centimetres to metres."""
    return value / 100.0


def deg[T: (float, np.ndarray, Array)](value: T) -> T:
    """Convert degrees to radians."""
    return value * (math.pi / 180.0)


def to_deg[T: (float, np.ndarray, Array)](value: T) -> T:
    """Convert radians to degrees."""
    return value * (180.0 / math.pi)


def celsius_to_kelvin[T: (float, np.ndarray, Array)](value: T) -> T:
    """Convert a temperature in °C to K."""
    return value + ZERO_CELSIUS


def kelvin_to_celsius[T: (float, np.ndarray, Array)](value: T) -> T:
    """Convert a temperature in K to °C."""
    return value - ZERO_CELSIUS


def cents(freq: ArrayLike, ref: ArrayLike) -> Array:
    """Interval from ``ref`` to ``freq`` in cents: ``1200 * log2(freq / ref)``.

    JAX-compatible (uses :func:`jax.numpy.log2`), so it is differentiable.
    """
    return CENTS_PER_OCTAVE * jnp.log2(jnp.asarray(freq) / jnp.asarray(ref))


def cents_to_ratio(c: ArrayLike) -> Array:
    """Frequency ratio corresponding to an interval of ``c`` cents."""
    return jnp.power(2.0, jnp.asarray(c) / CENTS_PER_OCTAVE)
