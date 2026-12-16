"""Target specification: what the instrument should play and how it should feel.

The optimizer turns a :class:`TargetSpec` into numbers with :func:`target_frequencies`, the
timbre descriptors (see :class:`Timbre`) and the ergonomic limits (see :class:`Ergonomics`).
"""

from __future__ import annotations

from typing import Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from resonant.pitch import (
    SCALES,
    TemperamentName,
    equal_frequency,
    midi_to_note,
    note_to_midi,
    pitch_class,
    temperament_offsets,
    uses_flats,
)
from resonant.units import mm

_CFG = ConfigDict(extra="forbid", frozen=True)

HandSize = Literal["small", "medium", "large"]


class HandLimits(NamedTuple):
    """Resolved hand-size limits, m (see :class:`Ergonomics`)."""

    max_finger_span: float
    max_hand_span: float
    max_hole_diameter: float
    min_finger_gap: float


#: Hand-size presets: max span between adjacent finger holes, max span of one hand's three
#: holes centre to centre, max hole diameter a fingertip seals reliably, and min gap between
#: adjacent finger holes rim to rim (room for neighbouring fingers side by side), m.
#: Rule-of-thumb values from whistle/flute making practice; to be refined with user data.
HAND_PRESETS: dict[str, HandLimits] = {
    "small": HandLimits(mm(22.0), mm(45.0), mm(9.0), mm(4.0)),
    "medium": HandLimits(mm(25.0), mm(52.0), mm(10.5), mm(5.0)),
    "large": HandLimits(mm(29.0), mm(60.0), mm(12.0), mm(7.0)),
}


class NoteRange(BaseModel):
    """All notes of ``scale`` (built on the spec's tonic) between ``lowest`` and ``highest``."""

    model_config = _CFG
    lowest: str
    highest: str
    scale: str = "major"

    @field_validator("scale")
    @classmethod
    def _check_scale(cls, v: str) -> str:
        if v not in SCALES:
            raise ValueError(f"unknown scale {v!r}; choose from {sorted(SCALES)}")
        return v

    @field_validator("lowest", "highest")
    @classmethod
    def _check_note(cls, v: str) -> str:
        note_to_midi(v)
        return v


class Temperament(BaseModel):
    """Tuning system.

    The temperament ``root`` (default: the spec's tonic) sits at its equal-tempered pitch
    relative to the reference pitch; other notes deviate by :func:`temperament_offsets`.
    """

    model_config = _CFG
    name: TemperamentName = "equal"
    root: str | None = Field(None, description="Pitch class of the temperament root")
    custom_cents: tuple[float, ...] | None = Field(
        None, description="12 offsets from equal temperament (cents), for name='custom'"
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        temperament_offsets(self.name, self.custom_cents)  # validates
        if self.root is not None:
            pitch_class(self.root)
        return self


class Timbre(BaseModel):
    """User-facing timbre goals, each in [-1, 1] with 0 = neutral / no preference.

    * ``brightness``: -1 dark ... +1 bright (proxy: tone-hole lattice cutoff, spectral centroid).
    * ``reediness``: -1 pure ... +1 reedy (proxy: odd/even harmonic balance, harmonicity).
    * ``resistance``: -1 free-blowing ... +1 resistant (proxy: impedance peak height / Q).
    * ``weight``: relative weight of timbre terms in the objective (>= 0).

    The mapping from these to acoustic metrics is a Phase 2 research item.
    """

    model_config = _CFG
    brightness: float = Field(0.0, ge=-1.0, le=1.0)
    reediness: float = Field(0.0, ge=-1.0, le=1.0)
    resistance: float = Field(0.0, ge=-1.0, le=1.0)
    weight: float = Field(1.0, ge=0.0)


class Ergonomics(BaseModel):
    """Playability limits. ``None`` fields fall back to the ``hand_size`` preset."""

    model_config = _CFG
    hand_size: HandSize = "medium"
    max_finger_span: float | None = Field(
        None, gt=0.0, description="Max centre distance between adjacent finger holes, m"
    )
    max_hand_span: float | None = Field(
        None, gt=0.0, description="Max centre distance across one hand's holes, m"
    )
    max_hole_diameter: float | None = Field(
        None, gt=0.0, description="Largest finger hole a fingertip can seal, m"
    )
    min_finger_gap: float | None = Field(
        None, gt=0.0, description="Min edge-to-edge gap between adjacent finger holes, m"
    )
    min_hole_diameter: float = Field(mm(3.0), gt=0.0, description="Smallest allowed hole, m")

    @model_validator(mode="after")
    def _check_spans(self) -> Self:
        lim = self.resolved()
        if lim.min_finger_gap >= lim.max_finger_span:
            # the rim-to-rim gap is always shorter than the centre-to-centre span
            raise ValueError(
                f"min_finger_gap ({lim.min_finger_gap * 1e3:g} mm, rim to rim) must be less "
                f"than max_finger_span ({lim.max_finger_span * 1e3:g} mm, centre to centre)"
            )
        return self

    def resolved(self) -> HandLimits:
        """The hand-size limits, ``None`` fields taken from the ``hand_size`` preset, m."""
        preset = HAND_PRESETS[self.hand_size]
        return HandLimits(
            *(
                v if (v := getattr(self, f)) is not None else getattr(preset, f)
                for f in HandLimits._fields
            )
        )


class TargetSpec(BaseModel):
    """Musical and ergonomic goals for a design.

    Exactly one of ``notes`` (explicit list) and ``range`` must be given. Note names use
    scientific pitch notation (``"F#5"``); when the instrument has a fingering chart, its note
    names should match these.
    """

    model_config = _CFG
    tonic: str = Field("D", description="Key / tonic pitch class, e.g. 'D' or 'Bb'")
    notes: list[str] | None = None
    range: NoteRange | None = None
    temperament: Temperament = Field(default_factory=Temperament)
    reference_pitch: float = Field(440.0, gt=300.0, lt=500.0, description="A4 frequency, Hz")
    tolerance_cents: float = Field(5.0, gt=0.0, description="Default pitch tolerance, cents")
    note_tolerances: dict[str, float] = Field(
        default_factory=dict, description="Per-note tolerance overrides, cents"
    )
    timbre: Timbre = Field(default_factory=Timbre)
    ergonomics: Ergonomics = Field(default_factory=Ergonomics)

    @model_validator(mode="after")
    def _check(self) -> Self:
        pitch_class(self.tonic)
        if (self.notes is None) == (self.range is None):
            raise ValueError("give exactly one of 'notes' or 'range'")
        for n in self.notes or []:
            note_to_midi(n)
        return self

    def note_list(self) -> list[str]:
        """Resolved list of note names, in the given order (or ascending for a range)."""
        if self.notes is not None:
            return list(self.notes)
        assert self.range is not None
        lo, hi = note_to_midi(self.range.lowest), note_to_midi(self.range.highest)
        tonic_pc = pitch_class(self.tonic)
        degrees = set(SCALES[self.range.scale])
        flats = uses_flats(self.tonic)
        return [
            midi_to_note(m, flats=flats)
            for m in range(lo, hi + 1)
            if (m - tonic_pc) % 12 in degrees
        ]

    def tolerance(self, note: str) -> float:
        """Pitch tolerance for ``note`` in cents."""
        return self.note_tolerances.get(note, self.tolerance_cents)


def note_frequency(note: str, spec: TargetSpec) -> float:
    """Target frequency (Hz) of a single note under the spec's temperament and reference."""
    midi = note_to_midi(note)
    root = pitch_class(spec.temperament.root or spec.tonic)
    offsets = temperament_offsets(spec.temperament.name, spec.temperament.custom_cents)
    return equal_frequency(midi + offsets[(midi - root) % 12] / 100.0, spec.reference_pitch)


def target_frequencies(spec: TargetSpec) -> dict[str, float]:
    """Map each target note name to its target frequency in Hz (ordered like ``note_list``)."""
    return {n: note_frequency(n, spec) for n in spec.note_list()}
