"""Convenience analysis of a whole instrument / project (not traced; NumPy outputs)."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from resonant.acoustics.model import DEFAULT_MODEL, AcousticModel
from resonant.acoustics.resonances import excitation_impedance, playing_frequencies
from resonant.acoustics.tmm import input_impedance_batch
from resonant.geometry.flat import fingering_matrix, to_params
from resonant.geometry.instrument import Instrument
from resonant.physics.air import AirProperties, PhysicalConditions

if TYPE_CHECKING:
    from resonant.calibration.profile import CalibrationProfile

__all__ = ["NoteAnalysis", "analyze_instrument", "write_impedance_csv"]


@dataclass(frozen=True)
class NoteAnalysis:
    """Predicted pitch of one fingering."""

    note: str
    pattern: str
    resonance: int
    predicted: float
    target: float | None

    @property
    def cents(self) -> float | None:
        """Deviation from the target in cents (``None`` without a target or prediction)."""
        if self.target is None or not math.isfinite(self.predicted):
            return None
        return 1200.0 * math.log2(self.predicted / self.target)


def analyze_instrument(
    instrument: Instrument,
    targets: dict[str, float] | None = None,
    conditions: PhysicalConditions | None = None,
    *,
    model: AcousticModel = DEFAULT_MODEL,
    calibration: CalibrationProfile | None = None,
) -> list[NoteAnalysis]:
    """Predicted playing frequency of every fingering in the chart (with optional targets).

    ``calibration`` applies a :class:`~resonant.calibration.CalibrationProfile` (model
    corrections fitted to measurements); ``None`` is the uncalibrated model.
    """
    air = (conditions or PhysicalConditions()).air()
    params, spec = to_params(instrument)
    fing = fingering_matrix(spec)
    if calibration is None:
        freqs = np.asarray(playing_frequencies(params, spec, fing, air, model=model))
    else:
        from resonant.calibration.profile import corrected_playing_frequencies

        freqs = np.asarray(
            corrected_playing_frequencies(
                params, spec, fing, air, calibration.corrections(), model=model
            )
        )
    targets = targets or {}
    return [
        NoteAnalysis(note=n, pattern=p, resonance=r, predicted=float(f), target=targets.get(n))
        for n, p, r, f in zip(spec.note_names, spec.patterns, spec.resonances, freqs, strict=True)
    ]


def write_impedance_csv(
    path: str | Path,
    instrument: Instrument,
    freqs: np.ndarray,
    air: AirProperties,
    *,
    loaded: bool = False,
    model: AcousticModel = DEFAULT_MODEL,
) -> Path:
    """Write ``Z(f)`` of every fingering to CSV (columns ``f_Hz``, ``<note>_re``, ``<note>_im``).

    Args:
        path: output file.
        instrument: the instrument.
        freqs: frequencies, Hz.
        air: air properties.
        loaded: if true, write the impedance seen by the excitation (window / reed
            corrections included) instead of the bare bore input impedance.
        model: sub-model selection.
    """
    params, spec = to_params(instrument)
    fing = fingering_matrix(spec)
    f = jnp.asarray(freqs, dtype=float)
    if loaded:
        z = excitation_impedance(params, spec, fing, f, air, model=model)
    else:
        z = input_impedance_batch(params, fing, f, air, model=model)
    zn = np.asarray(z)
    out = Path(path)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        header = ["f_Hz"]
        for i, n in enumerate(spec.note_names):
            label = f"{i}_{n}"
            header += [f"{label}_re", f"{label}_im"]
        w.writerow(header)
        for j, fj in enumerate(np.asarray(freqs, dtype=float)):
            row = [f"{fj:.6g}"]
            for i in range(zn.shape[0]):
                row += [f"{zn[i, j].real:.8e}", f"{zn[i, j].imag:.8e}"]
            w.writerow(row)
    return out
