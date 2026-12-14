"""Lumped Helmholtz-resonator model for vessel flutes (ocarinas, gemshorns, ...).

A vessel flute is a closed cavity of volume ``V`` with a sound window (the fipple opening
that the air jet blows across) and several finger holes. All dimensions are much smaller than
the wavelength, so the cavity is a compliance ``V / (rho c^2)`` and every opening is an
inertance ``rho L_eff / A``; the openings are acoustically in parallel and add as
conductances (``G = A / L_eff``, in m). The resonance is the Helmholtz frequency::

    f = c / (2 pi) * sqrt( G_total / V ),   G_total = G_window + sum_i s_i G_i

with ``s_i`` the open fraction of hole ``i`` (1 open, 0 closed, 0.5 half-holed).

Each opening of equivalent radius ``a = sqrt(A / pi)`` in a wall of thickness ``t`` has the
effective length ``L_eff = t + 2 * 0.85 a`` (Rayleigh's flanged end correction on both sides:
``0.85 a`` inside the cavity and ``0.85 a`` outside). A second-order correction of the
resonance frequency for the finite cavity size is not included.

Known limitations (documented in ``docs/families.md``):

* mutual interaction between neighbouring holes is ignored (the true total conductance of
  closely spaced holes is lower than the sum, so predictions for crowded holes are slightly
  sharp);
* half-holing is modelled by scaling the conductance linearly, which is only a rough guide;
* the 1D transfer-matrix model and this model are NOT coupled: the vessel flute is a separate
  instrument class. The jet and the wind-dependent pitch shift of a real ocarina (it rises with
  blowing pressure by tens of cents) are not modelled;
* there is no loss model, so only the frequency is predicted, no Q factor.

Everything is written in JAX and is differentiable with respect to the volume and the opening
dimensions.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from resonant.physics.air import AirProperties

#: Flanged end correction coefficient per side (Rayleigh), in units of the opening radius.
END_CORRECTION = 0.85


class Openings(NamedTuple):
    """Round openings through the vessel wall: ``area`` (m^2) and wall ``thickness`` (m).

    Both fields have the same shape: ``()`` for the window and ``(H,)`` for the holes.
    """

    area: Array
    thickness: Array


def circular_openings(diameter: ArrayLike, thickness: ArrayLike) -> Openings:
    """Openings from circular hole diameters (m) and wall thickness (m)."""
    d = jnp.asarray(diameter, dtype=float)
    t = jnp.broadcast_to(jnp.asarray(thickness, dtype=float), d.shape)
    return Openings(area=jnp.pi * d**2 / 4.0, thickness=t)


def effective_length(openings: Openings) -> Array:
    """Effective acoustic length ``t + 2 * 0.85 a`` of each opening, m."""
    a = jnp.sqrt(openings.area / jnp.pi)
    return openings.thickness + 2.0 * END_CORRECTION * a


def conductance(openings: Openings) -> Array:
    """Conductance ``A / L_eff`` of each opening, m."""
    return openings.area / effective_length(openings)


def diameter_for_conductance(g: ArrayLike, thickness: ArrayLike) -> Array:
    """Diameter of the circular opening with conductance ``g`` in a wall of ``thickness``.

    Solves ``pi a^2 = g (t + 1.7 a)`` for the radius ``a`` (closed form).
    """
    g = jnp.asarray(g, dtype=float)
    t = jnp.asarray(thickness, dtype=float)
    b = 2.0 * END_CORRECTION * g
    a = (b + jnp.sqrt(b**2 + 4.0 * jnp.pi * g * t)) / (2.0 * jnp.pi)
    return 2.0 * a


def vessel_frequencies(
    volume: ArrayLike,
    window: Openings,
    holes: Openings,
    fingerings: ArrayLike,
    air: AirProperties,
) -> Array:
    """Helmholtz resonance frequency of a vessel flute for each fingering.

    Args:
        volume: cavity volume, m^3 (scalar).
        window: the sound window (scalar :class:`Openings`).
        holes: the ``H`` finger holes (:class:`Openings` of shape ``(H,)``).
        fingerings: ``(N, H)`` (or ``(H,)``) open fractions, 1 = open.
        air: air properties (only the speed of sound is used).

    Returns:
        ``(N,)`` frequencies in Hz (``(1,)`` for a single fingering), differentiable with
        respect to all array arguments.
    """
    fing = jnp.atleast_2d(jnp.asarray(fingerings, dtype=float))
    g_window = conductance(window)
    g_holes = conductance(holes)
    g_total = g_window + fing @ g_holes
    f: Array = air.c / (2.0 * jnp.pi) * jnp.sqrt(g_total / jnp.asarray(volume, dtype=float))
    return f
