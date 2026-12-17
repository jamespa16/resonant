"""Optimizer settings stored in project files."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class OptimizerSettings(BaseModel):
    """Optimizer configuration (see :mod:`resonant.optimize`).

    Attributes:
        method: ``"auto"`` (default) or ``"+"``-joined stages: global ``"cmaes"``, ``"de"``
            and/or ``"multistart"``, then local ``"lbfgs"`` or ``"adam"``; e.g.
            ``"cmaes+lbfgs"``. ``"auto"`` resolves at run time (see :func:`resolve_method`):
            with a GPU, a float32 CMA-ES global search on the GPU followed by float64 L-BFGS;
            on CPU, L-BFGS only (a population search there costs minutes).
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
            ``initial_theta``, ``adam_lr``, ``blowing_pressure_min``, ``blowing_pressure_max``).
        optimize_chimneys: also optimise an extra chimney height per hole (default off).
        optimize_excitation: also optimise the numeric excitation fields (default off).
        voice_fipple: design a fipple head with the bore (default on): its window length,
            window width and flue height are free, within the voicing rules of
            :mod:`resonant.geometry.voicing` (window width a fraction of the bore diameter,
            window length / flue height in the usual range), and the ``voicing`` objective term
            keeps every note's blowing pressure in a playable band. Not for vessel flutes.
        bore_control_points: number of bore radius control points.
        bore_radius_range: bound of the radius offsets as a fraction of the smallest radius.
        bore_flare: also give the bore a bell flare at the foot, a power-law widening
            ``growth * u**shape`` over its last ``length`` (``u`` from 0 at the flare start to 1
            at the foot) on top of the cone / cylinder profile of the radius control points.
            Its length, mouth growth and shape are free (``bore.flare.*``); the designed body
            follows the bell (``Body.follow_bore``). Bounds from
            ``extra`` keys: ``flare_max_length`` (0.3 of the bore length),
            ``flare_max_growth`` (0.5 of the foot radius). Default off.
        design_fingerings: let the optimizer choose the fingering chart for the target notes
            (see :func:`resonant.optimize.fingerings.design_chart`) instead of keeping the
            instrument's chart. Tuned by ``extra`` keys: ``fingering_complexity_weight`` (1.0:
            one fork or half-hole costs as much as one note at the tolerance edge),
            ``fingering_rounds`` (4), ``fingering_iterations`` (local iterations per round,
            default ``max(50, max_iterations // 2)``), ``fingering_half_holes`` (True),
            ``fingering_max_forks`` (2), ``fingering_max_resonance`` (automatic) and
            ``fixed_fingerings`` (notes whose charted fingering is kept).
    """

    model_config = ConfigDict(extra="forbid")
    method: str = "auto"
    max_iterations: int = Field(500, ge=1)
    n_starts: int = Field(1, ge=1)
    seed: int = 0
    frozen: list[str] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)
    optimize_chimneys: bool = False
    optimize_excitation: bool = False
    voice_fipple: bool = True
    bore_control_points: int = Field(5, ge=2, le=64)
    bore_radius_range: float = Field(0.25, gt=0.0, lt=0.9)
    bore_flare: bool = False
    design_fingerings: bool = True


#: Global-search defaults used by ``method="auto"`` on a GPU. Keys already present in
#: ``settings.extra`` win. Equivalent final designs to float64 in tests (D whistle, 3 seeds:
#: worst note 0.71-1.01 cents vs 0.91-1.05), at about 1/10 of the time.
GPU_GLOBAL_DEFAULTS: dict[str, Any] = {
    "cmaes_backend": "jax",
    "cmaes_precision": "float32",
    "cmaes_popsize": 1024,
    "cmaes_generations": 30,
}


def resolve_method(settings: OptimizerSettings, *, gpu: bool | None = None) -> OptimizerSettings:
    """Resolve ``method="auto"`` into concrete stages for this machine.

    Args:
        settings: settings to resolve; returned unchanged unless ``method == "auto"``.
        gpu: whether a GPU is available; ``None`` asks JAX for its default backend.
    """
    if settings.method.strip().lower() != "auto":
        return settings
    if gpu is None:
        import jax

        gpu = jax.default_backend() != "cpu"
    if not gpu:
        return settings.model_copy(update={"method": "lbfgs"})
    extra = {**GPU_GLOBAL_DEFAULTS, **settings.extra}
    return settings.model_copy(update={"method": "cmaes+lbfgs", "extra": extra})
