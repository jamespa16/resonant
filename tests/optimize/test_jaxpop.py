"""Jitted population optimizers (CMA-ES / DE under lax.scan)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from resonant.acoustics.batch import default_gpu
from resonant.optimize import OptimizerSettings, optimize
from resonant.optimize.jaxpop import cmaes_blocks, de_blocks
from resonant.presets import whistle_project

TARGET = jnp.array([1.0, -2.0, 0.5, 3.0])


class _Quad:
    """Hashable static objective ``sum w (x - t)^2``."""

    def __call__(self, xs, args):
        return jnp.sum((xs - args) ** 2 * jnp.array([1.0, 10.0, 100.0, 1.0]), axis=1)


QUAD = _Quad()


def test_jax_cmaes_minimises_a_quadratic():
    hist: list[float] = []
    last = None
    for x, f, h in cmaes_blocks(QUAD, TARGET, np.zeros(4), 1.0, generations=120, block=40):
        last, hist = (x, f), hist + h
    assert last is not None
    np.testing.assert_allclose(last[0], TARGET, atol=1e-3)
    assert hist[-1] <= hist[0]


def test_jax_de_minimises_a_quadratic():
    *_, (x, f, _) = de_blocks(QUAD, TARGET, np.zeros(4), 1.0, generations=150, block=50, seed=1)
    np.testing.assert_allclose(x, TARGET, atol=5e-2)
    assert f < 1e-2


@pytest.mark.slow
@pytest.mark.parametrize("stage", ["cmaes", "de"])
def test_optimize_with_jitted_population_stage(stage):
    proj = whistle_project("G")
    st = OptimizerSettings(
        method=stage,
        max_iterations=3,
        extra={
            "cmaes_generations": 4,
            "cmaes_popsize": 16,
            "cmaes_block": 2,
            "cmaes_backend": "jax",
        },
    )
    calls: list[int] = []

    def cb(i: int, loss: float) -> bool:
        calls.append(i)
        return False

    res = optimize(proj, st, callback=cb)
    assert res.loss < res.info["initial_loss"]
    assert stage in res.info["timings"]
    assert len(calls) >= 4


@pytest.mark.slow
def test_optimize_float32_population_stage_improves_in_float64_terms():
    proj = whistle_project("G")
    st = OptimizerSettings(
        method="cmaes",
        max_iterations=3,
        extra={
            "cmaes_generations": 4,
            "cmaes_popsize": 32,
            "cmaes_backend": "jax",
            "cmaes_precision": "float32",
        },
    )
    res = optimize(proj, st)
    assert res.loss < res.info["initial_loss"]  # final loss is re-evaluated in float64
    import jax

    assert jax.config.jax_enable_x64


@pytest.mark.slow
@pytest.mark.skipif(default_gpu() is None, reason="no GPU")
def test_cmaes_on_gpu_runs_on_the_gpu_and_matches_cpu_objective():
    import jax

    from resonant.optimize import Objective, Parameterization

    proj = whistle_project("D")
    st = OptimizerSettings()
    assert proj.instrument is not None
    par = Parameterization(proj.instrument, proj.targets, st)
    obj = Objective(proj, par, st)
    fn, args = obj.batch_fn()
    thetas = par.theta0 + 0.05 * np.random.default_rng(0).standard_normal((8, par.size))
    out = fn(jnp.asarray(thetas), args)
    assert out.devices() == {jax.devices("gpu")[0]}
    np.testing.assert_allclose(np.asarray(out), obj.batch_value(thetas), rtol=1e-9)
    res = optimize(
        proj,
        OptimizerSettings(
            method="cmaes",
            max_iterations=1,
            extra={"cmaes_generations": 5, "cmaes_popsize": 64, "cmaes_backend": "auto"},
        ),
    )
    assert res.loss < res.info["initial_loss"]
