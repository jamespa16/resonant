from __future__ import annotations

import pytest

from resonant.optimize import optimize, registered_terms
from resonant.optimize.settings import OptimizerSettings
from resonant.presets import whistle_project


@pytest.mark.slow
def test_timbre_term_included_only_when_active() -> None:
    proj = whistle_project()
    settings = OptimizerSettings(max_iterations=2)
    optimize(proj, settings)
    assert "timbre" not in registered_terms()

    timbre = proj.targets.timbre.model_copy(update={"brightness": 0.8})
    targets = proj.targets.model_copy(update={"timbre": timbre})
    bright = proj.model_copy(update={"targets": targets})
    res = optimize(bright, settings)
    assert "timbre" in registered_terms()
    assert "timbre" in res.info["terms"]
