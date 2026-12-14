"""Optimizer settings stored in project files (placeholder for Phase 3)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class OptimizerSettings(BaseModel):
    """Placeholder optimizer configuration.

    Attributes:
        method: optimizer name (e.g. ``"lbfgs"``, ``"adam"``, ``"cmaes+lbfgs"``).
        max_iterations: iteration budget.
        n_starts: number of multi-start initialisations.
        seed: RNG seed for reproducibility.
        frozen: names of parameters held fixed (hand-tuning mode); naming scheme TBD.
        weights: objective term weights, e.g. ``{"pitch": 1.0, "smoothness": 0.01}``.
        extra: free-form options for experimental optimizers.
    """

    model_config = ConfigDict(extra="forbid")
    method: str = "lbfgs"
    max_iterations: int = Field(500, ge=1)
    n_starts: int = Field(1, ge=1)
    seed: int = 0
    frozen: list[str] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)
