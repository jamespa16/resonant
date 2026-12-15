from __future__ import annotations

from resonant.optimize import GPU_GLOBAL_DEFAULTS, OptimizerSettings, resolve_method


def test_auto_is_default_and_resolves_per_device() -> None:
    s = OptimizerSettings()
    assert s.method == "auto"
    cpu = resolve_method(s, gpu=False)
    assert cpu.method == "lbfgs" and cpu.extra == {}
    gpu = resolve_method(s, gpu=True)
    assert gpu.method == "cmaes+lbfgs"
    assert gpu.extra["cmaes_precision"] == "float32"
    assert gpu.extra["cmaes_backend"] == "jax"


def test_explicit_settings_win() -> None:
    s = OptimizerSettings(method="auto", extra={"cmaes_popsize": 64})
    gpu = resolve_method(s, gpu=True)
    assert gpu.extra["cmaes_popsize"] == 64
    assert gpu.extra["cmaes_generations"] == GPU_GLOBAL_DEFAULTS["cmaes_generations"]
    fixed = OptimizerSettings(method="lbfgs")
    assert resolve_method(fixed, gpu=True) is fixed
