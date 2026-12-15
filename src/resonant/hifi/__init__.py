"""Higher-fidelity simulation and multi-fidelity correction (Phase 7).

* :class:`HighFidelitySolver`: the protocol real 3D solvers implement; :class:`SyntheticHiFi` is
  a test double (the 1D model with a known extra hole-interaction correction).
* :mod:`~resonant.hifi.surrogate`: JAX MLP that learns the cents residual from design features.
* :mod:`~resonant.hifi.multifidelity`: data collection, training, the corrected model and the
  optimizer term.
* :mod:`~resonant.hifi.fdtd`: a small 2D axisymmetric FDTD solver for a plain tube (validation
  seed for later 3D work).

See ``docs/hifi.md`` for the plan towards real 3D solvers.
"""

from __future__ import annotations

from resonant.hifi.fdtd import tube_resonances, tube_response
from resonant.hifi.multifidelity import (
    MultiFidelityCorrection,
    TrainingData,
    collect_training_data,
    sample_designs,
)
from resonant.hifi.solver import HighFidelitySolver, SyntheticHiFi, perturb_hole_interaction
from resonant.hifi.surrogate import FEATURE_NAMES, ResidualSurrogate, design_features

__all__ = [
    "FEATURE_NAMES",
    "HighFidelitySolver",
    "MultiFidelityCorrection",
    "ResidualSurrogate",
    "SyntheticHiFi",
    "TrainingData",
    "collect_training_data",
    "design_features",
    "perturb_hole_interaction",
    "sample_designs",
    "tube_resonances",
    "tube_response",
]
