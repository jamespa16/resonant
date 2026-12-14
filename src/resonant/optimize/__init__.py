"""Inverse design (Phase 3): targets in, geometry out.

**Interface stub.** :class:`OptimizerSettings` is stored in project files and is real; the
:func:`optimize` entry point is to be implemented.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from resonant.geometry.instrument import Instrument
from resonant.optimize.settings import OptimizerSettings

if TYPE_CHECKING:
    from resonant.project import Project

__all__ = ["OptimizationResult", "OptimizerSettings", "optimize"]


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


ProgressCallback = Callable[[int, float], bool | None]
"""``callback(iteration, loss)``; returning ``True`` requests cancellation."""


def optimize(
    project: Project,
    settings: OptimizerSettings | None = None,
    callback: ProgressCallback | None = None,
) -> OptimizationResult:
    """Optimise ``project.instrument`` (or a preset initial guess) to meet ``project.targets``.

    Args:
        project: targets, conditions and the starting geometry.
        settings: overrides ``project.optimizer`` when given.
        callback: progress hook, see :data:`ProgressCallback`.
    """
    raise NotImplementedError("optimizer not implemented yet (Phase 3)")
