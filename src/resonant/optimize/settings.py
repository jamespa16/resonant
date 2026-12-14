"""Optimizer settings stored in project files."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class OptimizerSettings(BaseModel):
    """Optimizer configuration (see :mod:`resonant.optimize`).

    Attributes:
        method: ``"+"``-joined stages: global ``"cmaes"`` and/or ``"multistart"``, then local
            ``"lbfgs"`` (default) or ``"adam"``; e.g. ``"cmaes+lbfgs"``.
        max_iterations: iteration budget of the local (gradient) stage.
        n_starts: number of multi-start initialisations (> 1 implies ``"multistart"``).
        seed: RNG seed for reproducibility.
        frozen: names or glob patterns of parameters held fixed (hand-tuning mode), e.g.
            ``"hole:L1.position"``, ``"hole:*.diameter"``, ``"bore.length"``, ``"bore.radius"``.
            See :mod:`resonant.optimize.parameterization` for the naming scheme.
        weights: objective term weights overriding the defaults, e.g.
            ``{"pitch": 1.0, "smoothness": 0.01}`` (see :mod:`resonant.optimize.objective`).
        extra: free-form options (``cmaes_generations``, ``cmaes_popsize``, ``cmaes_sigma``,
            ``multistart_sigma``, ``min_wall``, ``min_web``, ``max_hole_bore_ratio``,
            ``initial_theta``, ``adam_lr``).
        optimize_chimneys: also optimise an extra chimney height per hole (default off).
        optimize_excitation: also optimise the numeric excitation fields (default off).
        bore_control_points: number of bore radius control points.
        bore_radius_range: bound of the radius offsets as a fraction of the smallest radius.
    """

    model_config = ConfigDict(extra="forbid")
    method: str = "lbfgs"
    max_iterations: int = Field(500, ge=1)
    n_starts: int = Field(1, ge=1)
    seed: int = 0
    frozen: list[str] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)
    optimize_chimneys: bool = False
    optimize_excitation: bool = False
    bore_control_points: int = Field(5, ge=2, le=64)
    bore_radius_range: float = Field(0.25, gt=0.0, lt=0.9)
