"""Forward acoustic model (Phase 1): input impedance and playing frequencies.

Pure JAX functions of their array arguments (``jit``-able, ``vmap``-able over designs and
fingerings, differentiable w.r.t. ``params``), with ``spec`` passed as a static argument.

Modules:

* :mod:`~resonant.acoustics.losses`: Zwikker–Kosten visco-thermal losses (Keefe 1984).
* :mod:`~resonant.acoustics.ducts`: lossy cylinder and exact conical-frustum matrices.
* :mod:`~resonant.acoustics.radiation`: Silva et al. (2009) radiation impedances, hole and
  pad corrections.
* :mod:`~resonant.acoustics.toneholes`: Keefe T-section with Lefebvre & Scavone (2012) /
  Dalmont et al. (2002) length corrections, chimney, undercut, half-holing.
* :mod:`~resonant.acoustics.tmm`: assembly of the bore with holes, :func:`input_impedance`.
* :mod:`~resonant.acoustics.resonances`: excitation loads and :func:`playing_frequencies`.

Conventions:

* ``params``: :class:`resonant.geometry.InstrumentParams` (single design, unbatched).
* ``fingering``: ``(H,)`` open fractions (1 open, 0 closed); a chart is ``(N, H)``.
* ``freqs``: ``(F,)`` frequencies in Hz (> 0).
* ``air``: :class:`resonant.physics.AirProperties`.
* Impedance is the acoustic impedance ``Z = p / U`` in Pa·s/m^3 (``U`` = volume velocity),
  with the ``exp(+j omega t)`` time convention.
"""

from __future__ import annotations

from jax import Array
from jax.typing import ArrayLike

from resonant.acoustics.batch import (
    impedance_batch_designs,
    playing_frequencies_batch,
    stack_params,
    unstack_params,
)
from resonant.acoustics.model import DEFAULT_MODEL, AcousticModel
from resonant.acoustics.resonances import (
    excitation_impedance,
    find_resonances,
    playing_frequencies,
)
from resonant.acoustics.tmm import impedance_batch, input_impedance, input_impedance_batch
from resonant.physics.air import AirProperties

__all__ = [
    "DEFAULT_MODEL",
    "AcousticModel",
    "characteristic_impedance",
    "excitation_impedance",
    "find_resonances",
    "impedance_batch",
    "impedance_batch_designs",
    "input_impedance",
    "input_impedance_batch",
    "playing_frequencies",
    "playing_frequencies_batch",
    "stack_params",
    "unstack_params",
]


def characteristic_impedance(radius: ArrayLike, air: AirProperties) -> Array:
    """Characteristic acoustic impedance of a pipe, ``rho c / (pi r^2)``, Pa·s/m^3."""
    import jax.numpy as jnp

    return air.rho * air.c / (jnp.pi * jnp.asarray(radius) ** 2)
