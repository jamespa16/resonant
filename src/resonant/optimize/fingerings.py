"""Fingering systems for inverse design.

Supported: simple **open-hole** systems, i.e. any chart whose patterns are expressible with
``x`` / ``o`` / ``h`` (closed / open / half-holed) per hole and a sounding resonance per note.
That includes half-holing (``h``) and cross-fingerings (e.g. ``"oxx|ooo"`` for C natural on a D
whistle): the acoustic model evaluates whatever pattern the chart gives, and the optimizer tunes
all charted notes together.

:func:`open_hole_chart` generates the default chart: the scale built on a tonic, one note per
hole opened from the foot upward (``N`` holes -> ``N + 1`` notes per register), repeated an
octave up on resonance 2 (overblown octave, as on flutes and whistles).

Not supported (documented limitation): keyed holes beyond what the geometry already expresses
(``kind="keyed"`` holes with fixed pad heights can be in a chart and are optimised like finger
holes, but no key mechanism, vent/trill keys or closed-standing key logic is designed), and
automatic invention of cross-fingerings for chromatic notes.
"""

from __future__ import annotations

from resonant.geometry.fingering import Fingering, FingeringChart
from resonant.pitch import SCALES, midi_to_note, note_to_midi, uses_flats

__all__ = ["chart_for_notes", "default_hole_names", "open_hole_chart", "open_hole_pattern"]


def default_hole_names(n_holes: int) -> list[str]:
    """``L1..Lk`` for the upper ``ceil(n/2)`` holes and ``R1..`` for the rest."""
    left = (n_holes + 1) // 2
    return [f"L{i + 1}" for i in range(left)] + [f"R{i + 1}" for i in range(n_holes - left)]


def open_hole_pattern(n_holes: int, n_open: int) -> str:
    """Pattern with the lowest ``n_open`` holes open, grouped by hand (``"xxx|xoo"``)."""
    if not 0 <= n_open <= n_holes:
        raise ValueError(f"n_open must be in [0, {n_holes}]")
    s = "x" * (n_holes - n_open) + "o" * n_open
    left = (n_holes + 1) // 2
    return f"{s[:left]}|{s[left:]}" if 0 < left < n_holes else s


def open_hole_chart(
    tonic: str,
    n_holes: int = 6,
    *,
    scale: str = "major",
    registers: int = 2,
) -> FingeringChart:
    """Default open-hole chart.

    Args:
        tonic: lowest note with octave, e.g. ``"D5"`` (all holes closed).
        n_holes: number of finger holes.
        scale: scale name from :data:`resonant.pitch.SCALES`; degrees continue into the next
            octave when ``n_holes + 1`` exceeds the scale length.
        registers: number of registers (resonances 1..registers, each an octave higher). A note
            already reachable in a lower register is not repeated.
    """
    if scale not in SCALES:
        raise ValueError(f"unknown scale {scale!r}")
    base = note_to_midi(tonic)
    steps = SCALES[scale]
    flats = uses_flats(tonic.rstrip("-0123456789"))
    fingerings: list[Fingering] = []
    seen: set[int] = set()
    for res in range(1, registers + 1):
        for k in range(n_holes + 1):
            octave, deg = divmod(k, len(steps))
            midi = base + steps[deg] + 12 * octave + 12 * (res - 1)
            if midi in seen:  # already playable in a lower register
                continue
            seen.add(midi)
            fingerings.append(
                Fingering(
                    note=midi_to_note(midi, flats=flats),
                    pattern=open_hole_pattern(n_holes, k),
                    resonance=res,
                )
            )
    return FingeringChart(fingerings=fingerings)


def chart_for_notes(notes: list[str], n_holes: int | None = None) -> FingeringChart:
    """Open-hole chart covering ``notes`` (first and second register).

    The notes below ``lowest + 12`` form the first register, fingered by opening holes from the
    foot in ascending order; a note ``m`` an octave or more above the lowest uses the fingering
    of ``m - 12`` on resonance 2 (or ``m - 24`` on resonance 3).

    Raises:
        ValueError: when a note cannot be fingered this way (too many first-register notes for
            ``n_holes``, or an upper note whose octave-below is not in the first register).
    """
    midis = sorted({note_to_midi(n): n for n in notes}.items())
    if not midis:
        raise ValueError("no notes")
    base = midis[0][0]
    first = [(m, n) for m, n in midis if m < base + 12]
    if n_holes is None:
        n_holes = len(first) - 1
    if len(first) > n_holes + 1:
        raise ValueError(
            f"{len(first)} first-register notes need at least {len(first) - 1} holes "
            f"(got {n_holes}); add cross-fingerings to the chart by hand"
        )
    pattern = {m: open_hole_pattern(n_holes, k) for k, (m, _) in enumerate(first)}
    out = [Fingering(note=n, pattern=pattern[m], resonance=1) for m, n in first]
    for m, n in midis:
        if m < base + 12:
            continue
        res = 2 + (m - base - 12) // 12
        low = m - 12 * (res - 1)
        if low not in pattern or res > 6:
            raise ValueError(f"cannot finger {n}: {midi_to_note(low)} is not in the first register")
        out.append(Fingering(note=n, pattern=pattern[low], resonance=res))
    return FingeringChart(fingerings=out)
