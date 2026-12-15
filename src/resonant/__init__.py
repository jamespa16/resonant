"""Resonant: inverse-design CAD for woodwind instruments.

Importing :mod:`resonant` enables 64-bit floats in JAX (``jax_enable_x64``). Acoustic
computations (phase over long bores, cents-level pitch accuracy) need double precision, and
every Resonant module assumes it.

Conventions (see :mod:`resonant.units`): all quantities are SI internally (metres, seconds,
pascals, kelvin, radians, hertz). Millimetres and degrees appear only at UI boundaries.

Device selection: with the optional ``gpu`` extra installed JAX uses the GPU by default. Set the
environment variable ``RESONANT_PLATFORM=cpu`` (or ``gpu``) before importing Resonant to force a
platform for everything, including the GUI (``RESONANT_PLATFORM=cpu resonant-gui``). A single
design evaluates in ~10 ms on either; batches and populations are much faster on the GPU.
"""

from __future__ import annotations

import os

import jax

jax.config.update("jax_enable_x64", True)
if _platform := os.environ.get("RESONANT_PLATFORM", "").strip().lower():
    jax.config.update("jax_platforms", "cuda" if _platform == "gpu" else _platform)

__version__ = "0.1.0.dev0"

__all__ = ["__version__"]
