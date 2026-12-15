"""Multi-fidelity framework: protocol, synthetic hi-fi, surrogate learning, FDTD seed."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from resonant.acoustics import input_impedance
from resonant.geometry import fingering_matrix, to_params
from resonant.geometry.flat import InstrumentParams
from resonant.hifi import (
    HighFidelitySolver,
    MultiFidelityCorrection,
    ResidualSurrogate,
    SyntheticHiFi,
    collect_training_data,
    design_features,
    tube_resonances,
    tube_response,
)
from resonant.physics import air_properties
from resonant.presets import whistle, whistle_project
from resonant.targets import target_frequencies

AIR = air_properties()


@pytest.fixture(scope="module")
def solver():
    return SyntheticHiFi()


@pytest.fixture(scope="module")
def data(solver):
    train = collect_training_data(solver, whistle(), 40, seed=0)
    val = collect_training_data(solver, whistle(), 15, seed=7)
    return train, val


def test_synthetic_solver_implements_protocol_and_differs_from_1d(solver):
    assert isinstance(solver, HighFidelitySolver)
    inst = whistle()
    f = solver.resonance_frequencies(inst)
    p, spec = to_params(inst)
    assert f.shape == (spec.n_notes,)
    fm = fingering_matrix(spec)
    from resonant.acoustics import playing_frequencies

    f1 = np.asarray(playing_frequencies(p, spec, fm, AIR))
    cents = 1200 * np.log2(f / f1)
    assert np.all(cents < -5.0)  # added chimney length: lower pitch, by tens of cents
    freqs = np.linspace(500.0, 2000.0, 20)
    z_hi = solver.impedance(inst, "XXXOOO", freqs)
    z_1d = np.asarray(
        input_impedance(p, jnp.asarray([1.0, 1, 1, 0, 0, 0]), jnp.asarray(freqs), AIR)
    )
    assert z_hi.shape == (20,)
    assert not np.allclose(z_hi, z_1d, rtol=1e-3)


def test_features_are_finite_and_shaped(data):
    train, _ = data
    assert train.features.shape[1] == 9
    assert np.isfinite(train.features).all()
    assert np.isfinite(train.cents).all()
    assert train.cents.std() > 3.0  # the perturbation varies across notes and designs


def test_surrogate_learns_the_residual(data):
    train, val = data
    corr = MultiFidelityCorrection.train(train)
    baseline = float(np.sqrt(np.mean(val.cents**2)))
    err = corr.surrogate.rmse(val.features, val.cents)
    assert err < 0.2 * baseline, (err, baseline)  # held-out designs
    assert err < 6.0
    assert corr.in_domain(val.features).mean() > 0.9


def test_corrected_frequencies_move_towards_hifi(data, solver):
    train, val = data
    corr = MultiFidelityCorrection.train(train)
    d = val.designs[3]
    spec = val.spec
    fm = fingering_matrix(spec)
    f_hi = solver.resonance_frequencies_params(d, spec, fm, AIR)
    from resonant.acoustics import playing_frequencies

    f1 = np.asarray(playing_frequencies(d, spec, fm, AIR))
    fc = np.asarray(corr.corrected_playing_frequencies(d, spec, fm, AIR))
    e1 = np.abs(1200 * np.log2(f1 / f_hi))
    ec = np.abs(1200 * np.log2(fc / f_hi))
    assert ec.mean() < 0.25 * e1.mean()


def test_surrogate_save_load_and_errors(data, tmp_path):
    train, _ = data
    s = ResidualSurrogate().fit(train.features, train.cents, steps=300)
    s.save(tmp_path / "s.npz")
    s2 = ResidualSurrogate.load(tmp_path / "s.npz")
    x = jnp.asarray(train.features[:5])
    np.testing.assert_allclose(np.asarray(s2.predict(x)), np.asarray(s.predict(x)), rtol=1e-12)
    with pytest.raises(RuntimeError):
        ResidualSurrogate().predict(x)
    with pytest.raises(ValueError, match="at least"):
        ResidualSurrogate().fit(np.zeros((2, 9)), np.zeros(2))


def test_design_features_jit_and_grad(data):
    train, _ = data
    p = train.designs[0]
    spec = train.spec
    fm = fingering_matrix(spec)
    import jax

    g = jax.grad(
        lambda hx: jnp.sum(design_features(p._replace(hole_x=hx), spec, fm, jnp.full(14, 600.0)))
    )(p.hole_x)
    assert np.isfinite(np.asarray(g)).all()


@pytest.mark.slow
def test_multifidelity_optimization_reduces_hifi_error(solver):
    from resonant.optimize import OptimizerSettings, optimize, unregister_term

    proj = whistle_project("D")
    tg = target_frequencies(proj.targets)

    def hifi_rms(inst) -> float:
        p, spec = to_params(inst)
        f = solver.resonance_frequencies_params(p, spec)
        c = [1200 * np.log2(f[i] / tg[n]) for i, n in enumerate(spec.note_names) if n in tg]
        return float(np.sqrt(np.mean(np.square(c))))

    r1 = optimize(proj, OptimizerSettings(max_iterations=150))  # 1D model only
    corr = MultiFidelityCorrection.train(collect_training_data(solver, r1.instrument, 50, seed=1))
    corr.register("mf_pitch")
    try:
        r2 = optimize(
            proj,
            OptimizerSettings(max_iterations=150, weights={"pitch": 0.0, "mf_pitch": 1.0}),
            instrument=r1.instrument,
        )
    finally:
        unregister_term("mf_pitch")
    e1, e2 = hifi_rms(r1.instrument), hifi_rms(r2.instrument)
    assert e1 > 10.0  # the 1D optimum is badly off in the "hi-fi" world
    assert e2 < 0.3 * e1, (e1, e2)


@pytest.mark.slow
def test_fdtd_tube_matches_1d_open_pipe_resonances():
    length, radius = 0.30, 0.008
    res = tube_response(length, radius)
    fd = tube_resonances(res, n_max=4)
    assert len(fd) == 4

    def z0() -> jnp.ndarray:
        return jnp.zeros(0)

    p = InstrumentParams(
        bore_x=jnp.array([0.0, length]),
        bore_r0=jnp.array([radius]),
        bore_r1=jnp.array([radius]),
        hole_x=z0(),
        hole_radius=z0(),
        hole_inner_radius=z0(),
        hole_chimney=z0(),
        hole_tilt=z0(),
        hole_azimuth=z0(),
        hole_pad_height=z0(),
        hole_pad_radius=z0(),
        outer_radius=jnp.array(radius + 3e-3),
        excitation={},
    )
    from resonant.acoustics.model import AcousticModel

    f = np.linspace(100.0, 4000.0, 20000)
    z = np.abs(
        np.asarray(
            input_impedance(
                p, z0(), jnp.asarray(f), AIR, model=AcousticModel(foot_radiation="flanged")
            )
        )
    )
    pk = np.array([f[i] for i in range(1, len(f) - 1) if z[i] > z[i - 1] and z[i] >= z[i + 1]][:4])
    cents = 1200 * np.log2(fd / pk)
    assert np.all(np.abs(cents) < 30.0), cents  # measured: +20, +10, +9, +8 cents
