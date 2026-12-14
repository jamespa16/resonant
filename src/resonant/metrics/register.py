"""Register (octave / twelfth) behaviour: second-register tuning and register-hole placement.

Second-register tuning
    ``second_register_error`` compares the frequency of the 2nd resonance of a fingering with its
    target: ``ratio x`` the fundamental, ``ratio = 2`` for flutes and whistles (open-open
    series) and ``3`` for cylindrical closed-open reed instruments (clarinet: overblown to the
    twelfth, i.e. the 3rd harmonic). Positive cents = second register sharp. Differentiable.

Register hole helper
    Rules of thumb (Benade 1976, ch. 21; Nederveen 1969): the register hole is placed at a
    pressure node of the target mode so that it kills the fundamental but barely disturbs the
    second register. For a closed-open cylinder with effective length ``L_eff`` (from the
    excitation plane, ``L_eff = c / (4 f_1)``) the node of the 3rd mode is at ``L_eff / 3``
    from the closed (reed) end; for an open-open pipe (flute-like, ``L_eff = c / (2 f_1)``) the
    node of the 2nd mode is at ``L_eff / 2``. The hole is kept small (about 0.2 of the bore
    diameter, never below 1 mm) so that it vents the fundamental without strongly lowering the
    pitch of the second register; larger holes need to move towards the reed. These are
    starting-point heuristics, not an optimum: tune with :func:`second_register_error`.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array

from resonant.acoustics.model import DEFAULT_MODEL, AcousticModel
from resonant.acoustics.resonances import playing_frequencies
from resonant.geometry.flat import InstrumentParams, InstrumentSpec, bore_radius_at
from resonant.physics.air import AirProperties

__all__ = [
    "RegisterHoleSuggestion",
    "register_ratio",
    "second_register_error",
    "suggest_register_hole",
]


def register_ratio(spec: InstrumentSpec, params: InstrumentParams | None = None) -> int:
    """Target frequency ratio of the 2nd to the 1st register: 3 for cylindrical reeds, else 2."""
    if spec.excitation_kind == "single_reed":
        if params is None:
            return 3
        r0 = float(params.bore_r0[0])
        r1 = float(params.bore_r1[-1])
        return 3 if abs(r1 - r0) < 0.2 * r0 else 2
    return 2


def second_register_error(
    params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: Array,
    air: AirProperties,
    *,
    ratio: float | None = None,
    targets: Array | None = None,
    model: AcousticModel = DEFAULT_MODEL,
) -> Array:
    """``(N,)`` cents error of the 2nd resonance against its target (differentiable).

    Args:
        ratio: target ``f_2 / f_1`` (default :func:`register_ratio`).
        targets: explicit ``(N,)`` target frequencies of the second register (Hz); overrides
            ``ratio`` (which then multiplies the predicted ``f_1``).
    """
    fing = jnp.atleast_2d(jnp.asarray(fingerings, dtype=float))
    n = fing.shape[0]
    ones = jnp.ones(n, dtype=int)
    f1 = playing_frequencies(params, spec, fing, air, resonances=ones, model=model)
    f2 = playing_frequencies(params, spec, fing, air, resonances=2 * ones, model=model)
    ref = ratio_value(spec, params, ratio) * f1 if targets is None else jnp.asarray(targets)
    return 1200.0 * jnp.log2(f2 / ref)


def ratio_value(spec: InstrumentSpec, params: InstrumentParams, ratio: float | None) -> float:
    return float(register_ratio(spec, params)) if ratio is None else float(ratio)


@dataclass(frozen=True)
class RegisterHoleSuggestion:
    """Suggested register hole (SI units, position from the excitation plane)."""

    position: float
    diameter: float
    effective_length: float
    fundamental: float
    ratio: int


def suggest_register_hole(
    params: InstrumentParams,
    spec: InstrumentSpec,
    fingering: Array,
    air: AirProperties,
    *,
    diameter_fraction: float = 0.2,
    model: AcousticModel = DEFAULT_MODEL,
) -> RegisterHoleSuggestion:
    """Suggest a register-hole position and diameter for the note of ``fingering``.

    ``position = L_eff / 3`` (closed-open reed) or ``L_eff / 2`` (open-open), measured from the
    excitation plane, where ``L_eff`` follows from the predicted fundamental of the fingering.
    Typically the *lowest* note is used (the register hole serves the whole first register;
    a hole near the middle of the lowest-note pipe is a compromise for all fingerings).
    """
    fing = jnp.atleast_2d(jnp.asarray(fingering, dtype=float))[:1]
    f1 = float(
        playing_frequencies(
            params, spec, fing, air, resonances=jnp.ones(1, dtype=int), model=model
        )[0]
    )
    ratio = register_ratio(spec, params)
    c = float(air.c)
    if ratio == 3:
        l_eff = c / (4.0 * f1)
        pos = l_eff / 3.0
    else:
        l_eff = c / (2.0 * f1)
        pos = l_eff / 2.0
    a = float(bore_radius_at(params, pos))
    dia = max(2.0 * a * diameter_fraction, 1.0e-3)
    return RegisterHoleSuggestion(
        position=pos, diameter=dia, effective_length=l_eff, fundamental=f1, ratio=ratio
    )
