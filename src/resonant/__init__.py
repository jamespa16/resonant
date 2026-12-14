"""Resonant: inverse-design CAD for woodwind instruments.

Importing :mod:`resonant` enables 64-bit floats in JAX (``jax_enable_x64``). Acoustic
computations (phase over long bores, cents-level pitch accuracy) need double precision, and
every Resonant module assumes it.

Conventions (see :mod:`resonant.units`): all quantities are SI internally (metres, seconds,
pascals, kelvin, radians, hertz). Millimetres and degrees appear only at UI boundaries.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

__version__ = "0.1.0.dev0"

__all__ = ["__version__"]
