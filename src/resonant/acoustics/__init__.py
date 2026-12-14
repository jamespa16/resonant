"""Forward acoustic model (Phase 1): input impedance and playing frequencies.

**Interface stub.** The signatures below are the contract between the forward model, the
optimizer, the GUI and the synthesiser. Implementations must be pure JAX functions of their
array arguments (``jit``-able, ``vmap``-able over designs/fingerings, differentiable w.r.t.
``params``), with ``spec`` passed as a static argument where present.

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

from resonant.geometry.flat import InstrumentParams, InstrumentSpec
from resonant.physics.air import AirProperties

__all__ = ["characteristic_impedance", "input_impedance", "playing_frequencies"]


def characteristic_impedance(radius: ArrayLike, air: AirProperties) -> Array:
    """Characteristic acoustic impedance of a pipe, ``rho c / (pi r^2)``, Pa·s/m^3."""
    import jax.numpy as jnp

    return air.rho * air.c / (jnp.pi * jnp.asarray(radius) ** 2)


def input_impedance(
    params: InstrumentParams,
    fingering: Array,
    freqs: Array,
    air: AirProperties,
) -> Array:
    """Input impedance of the air column seen from the excitation plane ``x = 0``.

    Looks downstream into the bore with tone holes (open fraction per ``fingering``) and the
    radiating foot. The excitation itself (windway, embouchure, reed, mouthpiece cavity) is NOT
    included; those corrections are applied by :func:`playing_frequencies` (and may later be
    exposed as separate functions).

    Args:
        params: flat instrument parameters.
        fingering: ``(H,)`` open fractions.
        freqs: ``(F,)`` frequencies, Hz.
        air: air properties.

    Returns:
        ``(F,)`` complex128 array of acoustic impedance, Pa·s/m^3.
    """
    raise NotImplementedError("forward acoustic model not implemented yet (Phase 1)")


def playing_frequencies(
    params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: Array,
    air: AirProperties,
    *,
    resonances: Array | None = None,
) -> Array:
    """Predicted sounding frequency of each fingering.

    Flutes/whistles (``spec.sounds_at == "minima"``) sound near impedance minima with jet /
    window end corrections; reeds (``"maxima"``) near maxima with reed compliance corrections.

    Args:
        params: flat instrument parameters.
        spec: static instrument spec (``jit`` static argument).
        fingerings: ``(N, H)`` open fractions.
        air: air properties.
        resonances: ``(N,)`` int sounding resonance per fingering (1 = fundamental); defaults
            to ``spec.resonances``.

    Returns:
        ``(N,)`` float64 frequencies in Hz, differentiable w.r.t. ``params``.
    """
    raise NotImplementedError("forward acoustic model not implemented yet (Phase 1)")
