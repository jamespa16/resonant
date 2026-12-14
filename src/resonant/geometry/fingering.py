"""Fingering charts: which holes are open for each note.

A fingering is written as a compact pattern string with one character per tone hole, in the
order of :attr:`Instrument.holes` (sorted from the excitation end towards the foot):

* ``x`` (or ``X``, ``●``) - closed, open fraction 0.0
* ``o`` (or ``O``, ``○``) - open, open fraction 1.0
* ``h`` (or ``H``, ``◐``) - half-holed, open fraction 0.5

Spaces and ``|`` are ignored and can be used to group hands, e.g. ``"xxx|xxo"``.

Numerically a fingering is a vector of **open fractions** in [0, 1] (1 = fully open), which is
what the acoustic model consumes (see :func:`resonant.geometry.flat.fingering_matrix`).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator

_STATES = {
    "x": 0.0,
    "X": 0.0,
    "●": 0.0,
    "o": 1.0,
    "O": 1.0,
    "○": 1.0,
    "h": 0.5,
    "H": 0.5,
    "◐": 0.5,
}
_IGNORED = {" ", "|"}


def parse_pattern(pattern: str) -> list[float]:
    """Convert a pattern string such as ``"xxx|xoo"`` to open fractions."""
    out: list[float] = []
    for ch in pattern:
        if ch in _IGNORED:
            continue
        if ch not in _STATES:
            raise ValueError(f"invalid fingering character {ch!r} in {pattern!r}")
        out.append(_STATES[ch])
    return out


class Fingering(BaseModel):
    """One note of a fingering chart.

    Attributes:
        note: note name in scientific pitch notation (e.g. ``"F#5"``), matching the target spec.
        pattern: hole states, see module docstring.
        resonance: which resonance (register) of the air column sounds: 1 = fundamental
            (first register), 2 = second resonance (overblown octave on flutes and whistles,
            the twelfth on clarinets), ...
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    note: str
    pattern: str
    resonance: int = Field(1, ge=1, le=6)

    @field_validator("pattern")
    @classmethod
    def _check_pattern(cls, v: str) -> str:
        parse_pattern(v)
        return v

    def open_fractions(self) -> list[float]:
        return parse_pattern(self.pattern)

    @property
    def n_holes(self) -> int:
        return len(self.open_fractions())


class FingeringChart(BaseModel):
    """Ordered list of fingerings (usually from the lowest note up)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fingerings: list[Fingering] = Field(default_factory=list)

    @field_validator("fingerings")
    @classmethod
    def _check(cls, v: list[Fingering]) -> list[Fingering]:
        if len({f.n_holes for f in v}) > 1:
            raise ValueError("all fingering patterns must have the same number of holes")
        names = [f.note for f in v]
        if len(set(names)) != len(names):
            raise ValueError("duplicate note names in fingering chart")
        return v

    @property
    def note_names(self) -> list[str]:
        return [f.note for f in self.fingerings]

    def matrix(self) -> NDArray[np.float64]:
        """Open fractions, shape ``(n_notes, n_holes)``."""
        if not self.fingerings:
            return np.zeros((0, 0))
        return np.array([f.open_fractions() for f in self.fingerings], dtype=float)

    def get(self, note: str) -> Fingering:
        for f in self.fingerings:
            if f.note == note:
                return f
        raise KeyError(note)
