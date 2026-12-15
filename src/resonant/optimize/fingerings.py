"""Fingering systems for inverse design.

Supported: simple **open-hole** systems, i.e. any chart whose patterns are expressible with
``x`` / ``o`` / ``h`` (closed / open / half-holed) per hole and a sounding resonance per note.
That includes half-holing (``h``) and cross-fingerings (e.g. ``"oxx|ooo"`` for C natural on a D
whistle): the acoustic model evaluates whatever pattern the chart gives, and the optimizer tunes
all charted notes together.

:func:`open_hole_chart` generates the default chart: the scale built on a tonic, one note per
hole opened from the foot upward (``N`` holes -> ``N + 1`` notes per register), repeated an
octave up on resonance 2 (overblown octave, as on flutes and whistles).

**Fingering design** (:func:`design_chart`): instead of taking the chart as given, the optimizer
can choose it. Every candidate pattern (see :func:`candidate_fingerings`: all open/closed
patterns with at most ``max_forks`` forks, optionally one half-holed finger hole, on resonances
``1..max_resonance``) is evaluated on the current geometry, and each target note gets a distinct
candidate minimising ``(cents / tolerance)^2 + complexity_weight * complexity`` (an optimal
assignment, :func:`scipy.optimize.linear_sum_assignment`). :func:`fingering_complexity` counts
forks, half-holes and register steps, so simple open-hole fingerings win whenever they play in
tune, and cross-fingerings or half-holing appear only where they are needed (typically for
chromatic notes). :func:`resonant.optimize.optimize` alternates this with geometry optimisation
when ``OptimizerSettings.design_fingerings`` is on.

Not supported (documented limitation): keyed holes beyond what the geometry already expresses
(``kind="keyed"`` holes with fixed pad heights can be in a chart and are optimised like finger
holes, but no key mechanism, vent/trill keys or closed-standing key logic is designed). The
fingering design never changes the number of holes, and its complexity measure ignores the
ergonomics of finger transitions and how reliably a forked pattern overblows.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from resonant.geometry.fingering import Fingering, FingeringChart, parse_pattern
from resonant.pitch import SCALES, midi_to_note, note_to_midi, uses_flats

if TYPE_CHECKING:
    from resonant.geometry.instrument import Instrument
    from resonant.physics.air import PhysicalConditions
    from resonant.targets import TargetSpec

__all__ = [
    "Candidate",
    "candidate_fingerings",
    "candidate_frequencies",
    "chart_complexity",
    "chart_for_notes",
    "default_hole_names",
    "design_chart",
    "fingering_complexity",
    "open_hole_chart",
    "open_hole_pattern",
]

#: A candidate fingering: ``(pattern, resonance)``, pattern without grouping (``"xxxooo"``).
Candidate = tuple[str, int]

#: Assignment cost of a candidate whose resonance is not found.
_UNPLAYABLE = 1.0e6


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


def fingering_complexity(pattern: str, resonance: int = 1) -> float:
    """How awkward a fingering is (0 for a plain open-hole fingering in the first register).

    Holes are read from the excitation end towards the foot. The cost is the sum of:

    * one per **fork**: a closed hole below (foot side of) the highest open hole;
    * one per **half-holed** hole;
    * ``0.25`` per register above the first, so the lower register wins a tie.
    """
    fr = parse_pattern(pattern)
    first_open = next((i for i, v in enumerate(fr) if v > 0.0), len(fr))
    forks = sum(1 for v in fr[first_open:] if v == 0.0)
    halves = sum(1 for v in fr if 0.0 < v < 1.0)
    return float(forks + halves + 0.25 * (resonance - 1))


def _plain(pattern: str) -> str:
    """Canonical ``x`` / ``o`` / ``h`` pattern without grouping characters."""
    return "".join({0.0: "x", 1.0: "o"}.get(v, "h") for v in parse_pattern(pattern))


def _group(pattern: str) -> str:
    """Hand grouping as in :func:`open_hole_pattern` (``"xxxooo"`` -> ``"xxx|ooo"``)."""
    n = len(pattern)
    left = (n + 1) // 2
    return f"{pattern[:left]}|{pattern[left:]}" if 0 < left < n else pattern


def candidate_fingerings(
    n_holes: int,
    *,
    max_resonance: int = 2,
    max_forks: int = 2,
    half_holes: bool = True,
    half_hole_mask: Sequence[bool] | None = None,
    extra: Sequence[Candidate] = (),
) -> list[Candidate]:
    """Candidate ``(pattern, resonance)`` pairs for :func:`design_chart`.

    Args:
        n_holes: number of holes.
        max_resonance: resonances ``1..max_resonance`` are tried.
        max_forks: drop patterns with more forks than this (see :func:`fingering_complexity`).
        half_holes: also try patterns with exactly one half-holed hole.
        half_hole_mask: per hole, whether it may be half-holed (default: all); pass ``False``
            for keyed holes.
        extra: candidates always included (e.g. the instrument's own chart entries).
    """
    mask = list(half_hole_mask) if half_hole_mask is not None else [True] * n_holes
    pats = [
        p
        for p in ("".join(bits) for bits in itertools.product("xo", repeat=n_holes))
        if fingering_complexity(p) <= max_forks
    ]
    if half_holes:
        pats += [
            p[:i] + "h" + p[i + 1 :]
            for p in list(pats)
            for i, ch in enumerate(p)
            if ch == "o" and mask[i]
        ]
    out: list[Candidate] = []
    seen: set[Candidate] = set()
    for p, r in [*((p, r) for r in range(1, max_resonance + 1) for p in pats), *extra]:
        key = (_plain(p), int(r))
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def candidate_frequencies(
    instrument: Instrument,
    candidates: Sequence[Candidate],
    conditions: PhysicalConditions | None = None,
) -> np.ndarray:
    """Playing frequency (Hz; NaN when not found) of every candidate on ``instrument``.

    Candidates are evaluated in chunks the size of the instrument's chart, so the forward model
    compiled for that chart (e.g. by the GUI's live plots) is reused.
    """
    import jax.numpy as jnp

    from resonant.acoustics import playing_frequencies
    from resonant.geometry.flat import to_params
    from resonant.physics.air import PhysicalConditions

    params, spec = to_params(instrument)
    air = (conditions or PhysicalConditions()).air()
    mat = np.array([parse_pattern(p) for p, _ in candidates], dtype=float)
    res = np.array([r for _, r in candidates], dtype=int)
    chunk = max(len(spec.note_names), 1)
    out = np.full(len(candidates), np.nan)
    for start in range(0, len(candidates), chunk):
        m, r = mat[start : start + chunk], res[start : start + chunk]
        k = m.shape[0]
        if k < chunk:  # pad to the compiled shape
            m = np.vstack([m, np.repeat(m[-1:], chunk - k, axis=0)])
            r = np.concatenate([r, np.repeat(r[-1:], chunk - k)])
        f = np.asarray(
            playing_frequencies(params, spec, jnp.asarray(m), air, resonances=jnp.asarray(r)),
            dtype=np.float64,
        )
        out[start : start + k] = f[:k]
    return out


def design_chart(
    instrument: Instrument,
    targets: TargetSpec,
    conditions: PhysicalConditions | None = None,
    *,
    candidates: Sequence[Candidate] | None = None,
    complexity_weight: float = 1.0,
    max_resonance: int | None = None,
    max_forks: int = 2,
    half_holes: bool = True,
    keep: Sequence[str] = (),
) -> FingeringChart:
    """Best fingering for every target note on the given geometry (see the module docstring).

    Args:
        instrument: current geometry. Its chart adds its own patterns to the candidates, and
            its notes that are not targets are kept unchanged at the end of the result.
        targets: notes, temperament and tolerances.
        conditions: air conditions.
        candidates: override :func:`candidate_fingerings`.
        complexity_weight: cost of one unit of :func:`fingering_complexity`, in
            ``(cents / tolerance)^2`` (1: a fork costs as much as a note at the tolerance edge).
        max_resonance: highest resonance tried (default: 2, more if the target range spans
            more octaves or the current chart uses a higher one).
        max_forks, half_holes: see :func:`candidate_fingerings`.
        keep: notes whose current fingering (in the instrument's chart) is kept; no other
            note is given the same pattern and resonance.

    Returns:
        A chart with the target notes in target order, then the untargeted notes.

    Raises:
        ValueError: when there are more target notes than candidates.
    """
    from scipy.optimize import linear_sum_assignment

    from resonant.targets import target_frequencies

    freqs = target_frequencies(targets)
    notes = list(freqs)
    own = instrument.fingerings.fingerings
    if candidates is None:
        if max_resonance is None:
            midis = [note_to_midi(n) for n in notes] or [0]
            octaves = (max(midis) - min(midis)) // 12 + 1
            max_resonance = min(max([2, octaves, *(f.resonance for f in own)]), 6)
        candidates = candidate_fingerings(
            instrument.n_holes,
            max_resonance=max_resonance,
            max_forks=max_forks,
            half_holes=half_holes,
            half_hole_mask=[h.kind == "finger" for h in instrument.holes],
            extra=[(f.pattern, f.resonance) for f in own],
        )
    cands = [(_plain(p), int(r)) for p, r in candidates]
    if len(cands) < len(notes):
        raise ValueError(f"{len(notes)} target notes but only {len(cands)} candidate fingerings")
    kept = {f.note: (_plain(f.pattern), f.resonance) for f in own if f.note in set(keep)}
    f_cand = candidate_frequencies(instrument, cands, conditions)
    complexity = np.array([fingering_complexity(p, r) for p, r in cands])
    cost = np.empty((len(notes), len(cands)))
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, n in enumerate(notes):
            cents = 1200.0 * np.log2(f_cand / freqs[n])
            c = np.square(cents / targets.tolerance(n)) + complexity_weight * complexity
            cost[i] = np.where(np.isfinite(c), c, _UNPLAYABLE)
    taken = set(kept.values())
    for i, n in enumerate(notes):
        if n in kept:  # only its own fingering, at no cost
            cost[i] = _UNPLAYABLE
            if kept[n] not in cands:
                cands.append(kept[n])
                cost = np.hstack([cost, np.full((len(notes), 1), _UNPLAYABLE)])
            cost[i, cands.index(kept[n])] = 0.0
        else:
            for j, cand in enumerate(cands):
                if cand in taken:
                    cost[i, j] = _UNPLAYABLE
    rows, cols = linear_sum_assignment(cost)
    pick = dict(zip(rows.tolist(), cols.tolist(), strict=True))
    by_note = {f.note: f for f in own}
    out = [
        by_note[n]
        if n in kept
        else Fingering(note=n, pattern=_group(cands[pick[i]][0]), resonance=cands[pick[i]][1])
        for i, n in enumerate(notes)
    ]
    out += [f for f in own if f.note not in freqs]
    return FingeringChart(fingerings=out)


def chart_complexity(chart: FingeringChart, notes: Sequence[str] | None = None) -> float:
    """Mean :func:`fingering_complexity` over ``notes`` (default: the whole chart)."""
    fs = [f for f in chart.fingerings if notes is None or f.note in notes]
    if not fs:
        return 0.0
    return math.fsum(fingering_complexity(f.pattern, f.resonance) for f in fs) / len(fs)
