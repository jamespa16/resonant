"""Note names, MIDI numbers and temperaments.

Note names use scientific pitch notation: a letter ``A``-``G``, any number of accidentals
(``#``/``♯`` sharp, ``b``/``♭`` flat, ``x`` double sharp), and an octave number, with
``C4`` = middle C and ``A4`` = MIDI 69. Pitch classes are integers 0-11 with C = 0.
"""

from __future__ import annotations

import math
import re
from typing import Literal

TemperamentName = Literal["equal", "just", "pythagorean", "meantone", "custom"]

_LETTERS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_ACCIDENTALS = {"#": 1, "♯": 1, "x": 2, "b": -1, "♭": -1}
_NOTE_RE = re.compile(r"^([A-Ga-g])([#♯b♭x]*)(-?\d+)$")
_PC_RE = re.compile(r"^([A-Ga-g])([#♯b♭x]*)$")
_SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FLAT_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
#: Keys (tonic pitch classes) conventionally spelled with flats.
_FLAT_KEYS = {5, 10, 3, 8, 1, 6}  # F, Bb, Eb, Ab, Db, Gb

#: 5-limit just intonation ratios above the root, per semitone.
JUST_RATIOS = (1, 16 / 15, 9 / 8, 6 / 5, 5 / 4, 4 / 3, 45 / 32, 3 / 2, 8 / 5, 5 / 3, 9 / 5, 15 / 8)
#: Pythagorean (3-limit) ratios above the root, per semitone.
PYTHAGOREAN_RATIOS = (
    1,
    256 / 243,
    9 / 8,
    32 / 27,
    81 / 64,
    4 / 3,
    729 / 512,
    3 / 2,
    128 / 81,
    27 / 16,
    16 / 9,
    243 / 128,
)

SCALES: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "natural_minor": (0, 2, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "major_pentatonic": (0, 2, 4, 7, 9),
    "minor_pentatonic": (0, 3, 5, 7, 10),
    "chromatic": tuple(range(12)),
}


def _accidental_offset(acc: str) -> int:
    return sum(_ACCIDENTALS[a] for a in acc)


def pitch_class(name: str) -> int:
    """Pitch class (0-11) of a note name without octave, e.g. ``"F#"`` -> 6."""
    m = _PC_RE.match(name.strip())
    if not m:
        raise ValueError(f"invalid pitch class name {name!r}")
    return (_LETTERS[m.group(1).upper()] + _accidental_offset(m.group(2))) % 12


def note_to_midi(name: str) -> int:
    """MIDI note number of a note name, e.g. ``"A4"`` -> 69, ``"Cb4"`` -> 59."""
    m = _NOTE_RE.match(name.strip())
    if not m:
        raise ValueError(f"invalid note name {name!r} (expected e.g. 'C#5')")
    letter, acc, octave = m.group(1).upper(), m.group(2), int(m.group(3))
    return (octave + 1) * 12 + _LETTERS[letter] + _accidental_offset(acc)


def midi_to_note(midi: int, *, flats: bool = False) -> str:
    """Note name of a MIDI number, spelled with sharps (default) or flats."""
    names = _FLAT_NAMES if flats else _SHARP_NAMES
    return f"{names[midi % 12]}{midi // 12 - 1}"


def uses_flats(tonic: str) -> bool:
    """Whether a major key on ``tonic`` is conventionally spelled with flats."""
    return "b" in tonic[1:] or "♭" in tonic or pitch_class(tonic) in _FLAT_KEYS - {6}


def equal_frequency(midi: float, reference_pitch: float = 440.0) -> float:
    """12-TET frequency in Hz of a (possibly fractional) MIDI number, with A4 = reference."""
    return float(reference_pitch * 2.0 ** ((midi - 69) / 12.0))


def _ratio_cents(ratio: float) -> float:
    return 1200.0 * math.log2(ratio)


def temperament_offsets(
    name: TemperamentName, custom_cents: tuple[float, ...] | None = None
) -> tuple[float, ...]:
    """Deviation from equal temperament in cents for each of the 12 degrees above the root.

    * ``equal``: all zero.
    * ``just``: 5-limit just intonation (:data:`JUST_RATIOS`).
    * ``pythagorean``: 3-limit (:data:`PYTHAGOREAN_RATIOS`).
    * ``meantone``: quarter-comma meantone, fifths of ``5**(1/4)``, the chain running from the
      minor third (Eb on C) to the augmented fifth (G# on C).
    * ``custom``: ``custom_cents`` (12 values).
    """
    if name == "equal":
        return (0.0,) * 12
    if name == "just":
        return tuple(_ratio_cents(r) - 100.0 * k for k, r in enumerate(JUST_RATIOS))
    if name == "pythagorean":
        return tuple(_ratio_cents(r) - 100.0 * k for k, r in enumerate(PYTHAGOREAN_RATIOS))
    if name == "meantone":
        fifth = _ratio_cents(5.0**0.25)
        offsets = [0.0] * 12
        for n in range(-3, 9):
            k = (7 * n) % 12
            offsets[k] = (n * fifth) % 1200.0 - 100.0 * k
            if offsets[k] > 600.0:
                offsets[k] -= 1200.0
        return tuple(offsets)
    if name == "custom":
        if custom_cents is None or len(custom_cents) != 12:
            raise ValueError("custom temperament needs 12 cent offsets")
        return tuple(float(c) for c in custom_cents)
    raise ValueError(f"unknown temperament {name!r}")
