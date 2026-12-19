"""Plain-Python summaries behind the GUI's headline numbers (no Qt, no JAX).

Everything the screens state as a sentence ("3 of 14 notes within ±5¢", "R2 to R3 is 28 mm,
3 mm over the medium-hand limit") is computed here so it can be tested without a window.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from resonant.geometry.fingering import parse_pattern
from resonant.geometry.instrument import Instrument
from resonant.targets import HandLimits

_THUMB = re.compile(r"^(T|LT|RT|TH)\d*$", re.IGNORECASE)


def format_validation_error(exc: ValidationError) -> str:
    """One-line human-readable summary of a pydantic error."""
    parts = []
    for e in exc.errors():
        loc = ".".join(str(p) for p in e["loc"])
        msg = str(e["msg"]).removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def fmt_cents(c: float, unit: str = "¢") -> str:
    """``+78¢``, ``−2¢``, ``±0¢``; ``no pitch`` for NaN."""
    if not math.isfinite(c):
        return "no pitch"
    r = round(c)
    sign = "+" if r > 0 else ("−" if r < 0 else "±")
    return f"{sign}{abs(r)}{unit}"


def fmt_mm(v: float, digits: int = 1) -> str:
    """Metres to a short millimetre string: ``0.262`` -> ``262 mm``, ``0.0065`` -> ``6.5 mm``."""
    s = f"{v * 1e3:.{digits}f}".rstrip("0").rstrip(".")
    return f"{s} mm"


# -- tuning -------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TuningSummary:
    """Headline numbers for one analysis.

    Attributes:
        n_total: notes in the fingering chart.
        n_in_tune: notes whose deviation is within their tolerance.
        rms: RMS deviation over notes with a predicted pitch and a target, cents (NaN if none).
        worst: ``(note, cents)`` with the largest deviation, or ``None``.
        no_pitch: notes with a target but no predicted pitch (the model found no resonance).
        no_target: notes in the chart that are not among the targets.
        tolerance: the common tolerance in cents, or ``None`` when notes differ.
    """

    n_total: int
    n_in_tune: int
    rms: float
    worst: tuple[str, float] | None
    no_pitch: list[str] = field(default_factory=list)
    no_target: list[str] = field(default_factory=list)
    tolerance: float | None = None

    @property
    def headline(self) -> str:
        band = f"±{self.tolerance:g}¢" if self.tolerance is not None else "tolerance"
        return f"{self.n_in_tune} of {self.n_total} notes within {band}"

    @property
    def detail(self) -> str:
        parts = []
        if math.isfinite(self.rms):
            parts.append(f"RMS {self.rms:.0f}¢")
        if self.worst is not None:
            n, c = self.worst
            parts.append(f"worst {n} {fmt_cents(c)} ({'sharp' if c > 0 else 'flat'})")
        if self.no_pitch:
            parts.append(_count(self.no_pitch, "has", "have") + " no predicted pitch")
        if self.no_target:
            parts.append(_count(self.no_target, "is", "are") + " not a target")
        return " · ".join(parts)


def _count(notes: Sequence[str], one: str, many: str) -> str:
    if len(notes) == 1:
        return f"{notes[0]} {one}"
    if len(notes) <= 3:
        return ", ".join(notes) + f" {many}"
    return f"{len(notes)} notes {many}"


def in_tune_mask(cents: NDArray[np.float64], tolerance: NDArray[np.float64]) -> NDArray[np.bool_]:
    c = np.asarray(cents, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.isfinite(c) & (np.abs(c) <= np.asarray(tolerance, dtype=float))


def summarize_tuning(
    notes: Sequence[str],
    cents: NDArray[np.float64],
    tolerance: NDArray[np.float64],
    target: NDArray[np.float64] | None = None,
) -> TuningSummary:
    """Summarise a tuning result. A note without a predicted pitch never counts as in tune."""
    c = np.asarray(cents, dtype=float)
    tol = np.asarray(tolerance, dtype=float)
    tgt = np.full(len(c), 1.0) if target is None else np.asarray(target, dtype=float)
    ok = in_tune_mask(c, tol)
    fin = np.isfinite(c)
    rms = float(np.sqrt(np.mean(np.square(c[fin])))) if fin.any() else math.nan
    worst = None
    if fin.any():
        i = int(np.nanargmax(np.where(fin, np.abs(c), -1.0)))
        worst = (notes[i], float(c[i]))
    no_target = [n for n, t in zip(notes, tgt, strict=True) if not math.isfinite(t)]
    no_pitch = [
        n
        for n, cc, t in zip(notes, c, tgt, strict=True)
        if math.isfinite(t) and not math.isfinite(cc)
    ]
    targeted = np.isfinite(tgt)
    tols = {float(t) for t, has in zip(tol, targeted, strict=True) if has}
    return TuningSummary(
        n_total=int(targeted.sum()),  # notes in the chart but not targets don't count
        n_in_tune=int(ok.sum()),
        rms=rms,
        worst=worst,
        no_pitch=no_pitch,
        no_target=no_target,
        tolerance=tols.pop() if len(tols) == 1 else None,
    )


@dataclass(frozen=True)
class Comparison:
    """How version B differs from version A, note by note (cents of deviation, lower is better)."""

    better: int
    worse: int
    rms_a: float
    rms_b: float

    @property
    def text(self) -> str:
        if self.better == 0 and self.worse == 0:
            return "These two versions have the same tuning."
        return (
            f"B is better on {self.better} {'note' if self.better == 1 else 'notes'} and worse "
            f"on {self.worse}; RMS {self.rms_a:.0f}¢ to {self.rms_b:.0f}¢"
        )


def compare_tuning(
    a: NDArray[np.float64], b: NDArray[np.float64], threshold: float = 0.5
) -> Comparison:
    """Count notes where B's absolute deviation is lower (better) or higher than A's.

    A note with no pitch counts as worse than any finite deviation.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    da = np.where(np.isfinite(a), np.abs(a), np.inf)
    db = np.where(np.isfinite(b), np.abs(b), np.inf)
    both_missing = ~np.isfinite(da) & ~np.isfinite(db)
    with np.errstate(invalid="ignore"):
        diff = db - da
    better = int(np.sum((diff < -threshold) & ~both_missing))
    worse = int(np.sum((diff > threshold) & ~both_missing))
    return Comparison(better, worse, _rms(a), _rms(b))


def _rms(c: NDArray[np.float64]) -> float:
    fin = np.isfinite(c)
    return float(np.sqrt(np.mean(np.square(c[fin])))) if fin.any() else math.nan


# -- hands --------------------------------------------------------------------------------------
def hand_groups(inst: Instrument) -> tuple[list[int], list[int]]:
    """``(left, right)`` finger-hole indices, using the optimizer's rule.

    ``L<n>`` holes are left hand, ``R<n>`` right hand; thumb holes are excluded. Without such
    names the finger holes are split in halves (upper half = left hand). Mirrors
    :func:`resonant.optimize.objective.hand_groups`, which needs a JAX spec.
    """
    finger = [j for j, h in enumerate(inst.holes) if h.kind == "finger"]
    names = [inst.holes[j].name or "" for j in finger]
    left = [j for j, n in zip(finger, names, strict=True) if re.match(r"^L\d+$", n)]
    right = [j for j, n in zip(finger, names, strict=True) if re.match(r"^R\d+$", n)]
    if left or right:
        return left, right
    usable = [j for j, n in zip(finger, names, strict=True) if not _THUMB.match(n)]
    half = (len(usable) + 1) // 2
    return usable[:half], usable[half:]


def hole_label(inst: Instrument, i: int) -> str:
    return inst.holes[i].name or f"H{i + 1}"


@dataclass(frozen=True)
class Span:
    """Centre-to-centre distance between neighbouring holes of one hand."""

    a: int
    b: int
    mm: float
    limit_mm: float

    @property
    def over_mm(self) -> float:
        return self.mm - self.limit_mm

    @property
    def too_wide(self) -> bool:
        return self.over_mm > 0.05


@dataclass(frozen=True)
class HandCheck:
    """Hand-size check of the current holes against the ergonomic limits."""

    spans: list[Span]
    issues: list[str]
    widest: Span | None

    @property
    def ok(self) -> bool:
        return not self.issues


def check_hands(inst: Instrument | None, limits: HandLimits, size: str = "") -> HandCheck:
    """Spans, rim gaps, hand spans and hole sizes against ``limits`` (all reported in mm)."""
    if inst is None:
        return HandCheck([], [], None)
    who = f"{size}-hand " if size else ""
    spans: list[Span] = []
    issues: list[str] = []
    lim_span = limits.max_finger_span * 1e3
    for hand in hand_groups(inst):
        for a, b in itertools.pairwise(hand):
            ha, hb = inst.holes[a], inst.holes[b]
            d = (hb.position - ha.position) * 1e3
            sp = Span(a, b, d, lim_span)
            spans.append(sp)
            la, lb = hole_label(inst, a), hole_label(inst, b)
            if sp.too_wide:
                issues.append(
                    f"{la} to {lb} is {d:.0f} mm, {sp.over_mm:.0f} mm over the "
                    f"{lim_span:.0f} mm {who}limit"
                )
            gap = d - (ha.diameter + hb.diameter) * 1e3 / 2
            if gap < limits.min_finger_gap * 1e3 - 0.05:
                issues.append(
                    f"{la} and {lb} rims are {gap:.1f} mm apart; fingers need "
                    f"{limits.min_finger_gap * 1e3:.0f} mm"
                )
        if len(hand) >= 2:
            whole = (inst.holes[hand[-1]].position - inst.holes[hand[0]].position) * 1e3
            if whole > limits.max_hand_span * 1e3 + 0.05:
                issues.append(
                    f"{hole_label(inst, hand[0])} to {hole_label(inst, hand[-1])} spans "
                    f"{whole:.0f} mm; one {who}hand reaches {limits.max_hand_span * 1e3:.0f} mm"
                )
    for i, h in enumerate(inst.holes):
        if h.kind == "finger" and h.diameter > limits.max_hole_diameter + 1e-6:
            issues.append(
                f"{hole_label(inst, i)} is Ø {h.diameter * 1e3:.1f} mm; a fingertip seals up to "
                f"{limits.max_hole_diameter * 1e3:.1f} mm"
            )
    widest = max(spans, key=lambda s: s.mm) if spans else None
    return HandCheck(spans, issues, widest)


def hand_sentence(check: HandCheck, inst: Instrument | None) -> str:
    """One sentence for the Goals and Design screens."""
    if inst is None:
        return "No instrument yet."
    if check.issues:
        more = len(check.issues) - 1
        return f"Current design: {check.issues[0]}." + (
            f" {more} more {'issue' if more == 1 else 'issues'}." if more else " Other spans fit."
        )
    if check.widest is not None:
        w = check.widest
        return (
            f"Current design: every span fits these hands (widest is {hole_label(inst, w.a)} to "
            f"{hole_label(inst, w.b)} at {w.mm:.0f} mm)."
        )
    return "Current design: no finger holes to check."


# -- fingerings ---------------------------------------------------------------------------------
def open_fractions(pattern: str) -> list[float]:
    return parse_pattern(pattern)


def pattern_display(pattern: str) -> str:
    """``xxx|xxo`` -> ``●●● ●●○``."""
    sym = {0.0: "●", 1.0: "○", 0.5: "◐"}
    out = []
    for ch in pattern:
        if ch in " |":
            out.append(" ")
        else:
            out.append(sym.get(parse_pattern(ch)[0], "?"))
    return "".join(out)


REGISTER_NAMES = {1: "1st register", 2: "2nd register (overblown)", 3: "3rd register"}


def register_name(resonance: int) -> str:
    return REGISTER_NAMES.get(resonance, f"register {resonance}")


# -- optimizer ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamGroup:
    """One plain-language Free / Locked switch and the optimizer pattern it freezes."""

    key: str
    label: str
    pattern: str


PARAM_GROUPS: tuple[ParamGroup, ...] = (
    ParamGroup("len", "Bore length", "bore.length"),
    ParamGroup("dia", "Bore diameter", "bore.radius"),
    ParamGroup("pos", "Hole positions", "hole:*.position"),
    ParamGroup("hole", "Hole sizes", "hole:*.diameter"),
    ParamGroup("chim", "Hole depth (chimney)", "hole:*.chimney"),
)


def group_now(key: str, inst: Instrument | None) -> str:
    """The current value a switch refers to, e.g. ``Now 262 mm, window to foot``."""
    if inst is None:
        return ""
    if key == "len":
        return f"Now {inst.bore.length * 1e3:.0f} mm, window to foot"
    if key == "dia":
        x = np.linspace(0.0, inst.bore.length, 64)
        d = 2e3 * np.asarray(inst.bore.radius(x))
        lo, hi = float(d.min()), float(d.max())
        return f"Now {lo:.1f} mm" if hi - lo < 0.05 else f"Now {lo:.1f} to {hi:.1f} mm"
    if not inst.holes:
        return "No tone holes"
    if key == "pos":
        ps = [h.position * 1e3 for h in inst.holes]
        return f"Now {min(ps):.0f} to {max(ps):.0f} mm from the window"
    if key == "hole":
        ds = [h.diameter * 1e3 for h in inst.holes]
        return f"Now {min(ds):.1f} to {max(ds):.1f} mm"
    return "Chimney height of each hole"


def short_label(key: str, inst: Instrument | None) -> str:
    """Compact label for the lock chips under the instrument strip."""
    if inst is None:
        return dict((g.key, g.label) for g in PARAM_GROUPS)[key]
    if key == "len":
        return f"Bore length {inst.bore.length * 1e3:.0f} mm"
    if key == "dia":
        return "Bore Ø " + group_now("dia", inst).removeprefix("Now ")
    return dict((g.key, g.label) for g in PARAM_GROUPS)[key]


@dataclass(frozen=True)
class GeoChange:
    parameter: str
    now: str
    result: str


def geometry_changes(
    before: Instrument, after: Instrument, tol_mm: float = 0.05
) -> list[GeoChange]:
    """Rows of the review table; unchanged values are left out."""
    rows: list[GeoChange] = []

    def mm(v: float | None) -> str:
        return "—" if v is None else f"{v * 1e3:.1f}"

    def add(name: str, a: float | None, b: float | None) -> None:
        if a is None and b is None:
            return
        if a is None or b is None or abs(a - b) * 1e3 > tol_mm:
            rows.append(GeoChange(name, mm(a), mm(b)))

    add("Bore length", before.bore.length, after.bore.length)
    xs = np.linspace(0.0, 1.0, 64)
    rb = np.asarray(before.bore.radius(xs * before.bore.length))
    ra = np.asarray(after.bore.radius(xs * after.bore.length))
    if float(np.max(np.abs(rb - ra))) * 1e3 > tol_mm:
        rows.append(
            GeoChange(
                "Bore Ø (range)",
                f"{2e3 * rb.min():.1f}–{2e3 * rb.max():.1f}",
                f"{2e3 * ra.min():.1f}–{2e3 * ra.max():.1f}",
            )
        )
    if len(before.holes) == len(after.holes):
        for i, (hb, ha) in enumerate(zip(before.holes, after.holes, strict=True)):
            n = hole_label(after, i)
            add(f"{n} position", hb.position, ha.position)
            add(f"{n} Ø", hb.diameter, ha.diameter)
            add(f"{n} chimney", hb.chimney_height, ha.chimney_height)
    else:
        rows.append(GeoChange("Tone holes", str(len(before.holes)), str(len(after.holes))))
    fb = {f.note: (f.pattern, f.resonance) for f in before.fingerings.fingerings}
    for f in after.fingerings.fingerings:
        old = fb.get(f.note)
        if old is not None and (old[0].replace("|", ""), old[1]) != (
            f.pattern.replace("|", ""),
            f.resonance,
        ):
            rows.append(
                GeoChange(
                    f"{f.note} fingering", pattern_display(old[0]), pattern_display(f.pattern)
                )
            )
    return rows


# -- goals --------------------------------------------------------------------------------------
def chromatic(lo_midi: int, hi_midi: int, flats: bool = False) -> list[str]:
    from resonant.pitch import midi_to_note

    return [midi_to_note(m, flats=flats) for m in range(lo_midi, hi_midi + 1)]


def keyboard_range(notes: Sequence[str], min_keys: int = 24) -> tuple[int, int]:
    """MIDI range for the note picker: covers ``notes`` and at least ``min_keys`` keys."""
    from resonant.pitch import note_to_midi

    ms = [note_to_midi(n) for n in notes] or [74]
    lo, hi = min(ms), max(ms)
    while hi - lo + 1 < min_keys:
        hi += 1
        if hi - lo + 1 < min_keys:
            lo -= 1
    return lo, hi


def parse_note_tolerances(text: str) -> dict[str, float]:
    """``"C#7 ±10, D5 8"`` -> ``{"C#7": 10.0, "D5": 8.0}``; raises ``ValueError``."""
    from resonant.pitch import note_to_midi

    out: dict[str, float] = {}
    for part in re.split(r"[,;]", text):
        part = part.strip()
        if not part:
            continue
        m = re.match(
            r"^([A-Ga-g][#b♯♭x]*-?\d+)\s*[:=]?\s*(?:±|\+/-|\+-)?\s*([0-9.]+)\s*(?:¢|c|cents)?$",
            part,
        )
        if not m:
            raise ValueError(f"per-note tolerance {part!r}: write it like 'C#7 ±10'")
        note_to_midi(m.group(1))
        out[m.group(1)] = float(m.group(2))
    return out


def format_note_tolerances(d: dict[str, float]) -> str:
    return ", ".join(f"{n} ±{v:g}" for n, v in d.items())
