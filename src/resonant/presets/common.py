"""Shared helpers for the family presets: transposable charts, scaling and error checks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from resonant.acoustics import playing_frequencies
from resonant.geometry import (
    Fingering,
    FingeringChart,
    Instrument,
    fingering_matrix,
    to_params,
)
from resonant.pitch import equal_frequency, midi_to_note, pitch_class, uses_flats
from resonant.project import Metadata, Project
from resonant.targets import TargetSpec, target_frequencies


class ChartEntry(NamedTuple):
    """One note of a transposable chart: semitones above the tonic, pattern, resonance."""

    offset: int
    pattern: str
    resonance: int = 1


def tonic_midi(key: str, base_octave: int, octave: int | None = None) -> int:
    """MIDI number of the lowest note for ``key``.

    By default keys C..G (pitch class <= 7) use ``base_octave`` and higher keys (G#..B) the
    octave below, so the lowest note stays within a fifth of the family's reference range.
    """
    pc = pitch_class(key)
    if octave is None:
        octave = base_octave if pc <= 7 else base_octave - 1
    return (octave + 1) * 12 + pc


def nearest_tonic(key: str, reference_midi: int, octave: int | None = None) -> int:
    """Lowest note for ``key``: the octave closest to ``reference_midi`` unless given."""
    pc = pitch_class(key)
    if octave is not None:
        return (octave + 1) * 12 + pc
    base = reference_midi - (reference_midi % 12) + pc
    return min((base - 12, base, base + 12), key=lambda m: abs(m - reference_midi))


def wavelength_scale(reference_midi: int, midi: int) -> float:
    """Length scale ``f_ref / f`` (axial lengths scale with this, radii with its square root)."""
    return equal_frequency(reference_midi) / equal_frequency(midi)


def shifted_scale(x: float, s: float, offset: float) -> float:
    """Scale an axial position ``x`` about a fixed upstream point.

    For reed instruments the mouthpiece is a fixed (commercial) part, so only the length of
    the air column *beyond* it should scale with the wavelength: the effective acoustic length
    ``x + offset`` (``offset`` = mouthpiece equivalent length) is scaled by ``s`` and the
    offset removed again.
    """
    return s * (x + offset) - offset


def sqrt_scale(s: float) -> float:
    return math.sqrt(s)


def transposed_chart(entries: Sequence[ChartEntry], tonic: int, key: str) -> FingeringChart:
    """Fingering chart from semitone offsets above ``tonic`` (MIDI)."""
    flats = uses_flats(key)
    return FingeringChart(
        fingerings=[
            Fingering(
                note=midi_to_note(tonic + e.offset, flats=flats),
                pattern=e.pattern,
                resonance=e.resonance,
            )
            for e in entries
        ]
    )


def targets_for(chart: FingeringChart, key: str) -> TargetSpec:
    """Equal-temperament targets (A4 = 440 Hz) matching ``chart``."""
    return TargetSpec(tonic=key, notes=chart.note_names)


def project_for(instrument: Instrument, targets: TargetSpec, description: str) -> Project:
    return Project(
        metadata=Metadata(name=instrument.name, description=description),
        targets=targets,
        instrument=instrument,
    )


def pitch_errors_cents(
    instrument: Instrument, targets: TargetSpec | None = None
) -> dict[str, float]:
    """Predicted playing pitch minus target, in cents, for each chart note.

    Uses :func:`resonant.acoustics.playing_frequencies` under standard conditions (20 deg C,
    50 % RH). Chart notes are matched to targets by name; NaN if the resonance is not found.
    """
    from resonant.physics import air_properties

    params, spec = to_params(instrument)
    f = np.asarray(
        playing_frequencies(params, spec, jnp.asarray(fingering_matrix(spec)), air_properties())
    )
    tgt = target_frequencies(targets or targets_for(instrument.fingerings, "C"))
    out: dict[str, float] = {}
    for i, note in enumerate(spec.note_names):
        out[note] = float(1200.0 * np.log2(f[i] / tgt[note]))
    return out


def error_stats(errors: dict[str, float]) -> tuple[float, float]:
    """``(rms, max abs)`` of a cents-error dict."""
    v = np.asarray(list(errors.values()))
    return float(np.sqrt(np.mean(v**2))), float(np.max(np.abs(v)))
