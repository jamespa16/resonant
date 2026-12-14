"""Result container of :func:`resonant.optimize.optimize`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from resonant.geometry.instrument import Instrument

__all__ = ["OptimizationResult"]


@dataclass
class OptimizationResult:
    """Outcome of an optimisation run.

    Attributes:
        instrument: best design found.
        loss: final objective value.
        pitch_errors_cents: per-note pitch error ``{note: cents}`` (predicted - target).
        history: objective value per iteration.
        info: optimizer-specific diagnostics.
    """

    instrument: Instrument
    loss: float
    pitch_errors_cents: dict[str, float] = field(default_factory=dict)
    history: list[float] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
