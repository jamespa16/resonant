"""Inverse design (Phase 3): targets in, geometry out.

Entry point :func:`optimize` ``(project, settings=None, callback=None) -> OptimizationResult``.

Modules:

* :mod:`~resonant.optimize.parameterization`: unconstrained ``theta`` <-> instrument, parameter
  names and freezing (hand-tuning mode).
* :mod:`~resonant.optimize.objective`: weighted loss terms and the :func:`register_term`
  plug-in registry (contract in that module's docstring).
* :mod:`~resonant.optimize.run`: multi-start / CMA-ES global stage, L-BFGS (Adam fallback)
  local stage, history, cancel/resume.
* :mod:`~resonant.optimize.initial`: rule-of-thumb designs from the targets alone.
* :mod:`~resonant.optimize.fingerings`: default open-hole fingering charts, and the fingering
  search the optimizer uses to choose the chart itself (``settings.design_fingerings``).
* :mod:`~resonant.optimize.sensitivity`: Jacobian in cents/mm, print-tolerance analysis,
  post-print tuning advice.
"""

from __future__ import annotations

from resonant.optimize.fingerings import (
    chart_for_notes,
    default_hole_names,
    design_chart,
    open_hole_chart,
)
from resonant.optimize.initial import design_project, initial_design, whistle_tonic
from resonant.optimize.objective import (
    DEFAULT_WEIGHTS,
    Objective,
    TermFn,
    hand_groups,
    register_term,
    registered_terms,
    unregister_term,
)
from resonant.optimize.parameterization import Parameterization, name_matches
from resonant.optimize.result import OptimizationResult
from resonant.optimize.run import ProgressCallback, optimize
from resonant.optimize.sensitivity import (
    SensitivityReport,
    ToleranceReport,
    TuningSuggestion,
    sensitivity,
    tolerance_analysis,
    tuning_suggestions,
)
from resonant.optimize.settings import GPU_GLOBAL_DEFAULTS, OptimizerSettings, resolve_method

__all__ = [
    "DEFAULT_WEIGHTS",
    "GPU_GLOBAL_DEFAULTS",
    "Objective",
    "OptimizationResult",
    "OptimizerSettings",
    "Parameterization",
    "ProgressCallback",
    "SensitivityReport",
    "TermFn",
    "ToleranceReport",
    "TuningSuggestion",
    "chart_for_notes",
    "default_hole_names",
    "design_chart",
    "design_project",
    "hand_groups",
    "initial_design",
    "name_matches",
    "open_hole_chart",
    "optimize",
    "register_term",
    "registered_terms",
    "resolve_method",
    "sensitivity",
    "tolerance_analysis",
    "tuning_suggestions",
    "unregister_term",
    "whistle_tonic",
]
