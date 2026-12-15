"""Batched evaluation (Phase 7): matches single-design results, chunking, precision, devices."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from resonant.acoustics import (
    impedance_batch_designs,
    input_impedance_batch,
    playing_frequencies,
    playing_frequencies_batch,
    stack_params,
    unstack_params,
)
from resonant.acoustics.batch import default_gpu, resolve_device
from resonant.geometry import fingering_matrix, to_params
from resonant.hifi import sample_designs
from resonant.physics import air_properties
from resonant.presets import whistle

AIR = air_properties()


@pytest.fixture(scope="module")
def setup():
    p, spec = to_params(whistle())
    designs = sample_designs(p, 5, seed=3)
    return designs, spec, fingering_matrix(spec)


def test_stack_roundtrip(setup):
    designs, _, _ = setup
    back = unstack_params(stack_params(designs))
    assert len(back) == len(designs)
    np.testing.assert_array_equal(back[2].hole_x, designs[2].hole_x)


def test_playing_frequencies_batch_matches_single(setup):
    designs, spec, fm = setup
    got = playing_frequencies_batch(stack_params(designs), spec, fm, AIR, device="cpu")
    ref = np.stack([np.asarray(playing_frequencies(d, spec, fm, AIR)) for d in designs])
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, rtol=1e-10)


def test_chunking_pads_the_last_chunk(setup):
    designs, spec, fm = setup
    st = stack_params(designs)
    whole = playing_frequencies_batch(st, spec, fm, AIR, chunk_size=None)
    chunked = playing_frequencies_batch(st, spec, fm, AIR, chunk_size=2)  # 2 + 2 + 1 (padded)
    np.testing.assert_allclose(chunked, whole, rtol=1e-12)
    tiny = playing_frequencies_batch(st, spec, fm, AIR, chunk_size="auto", max_bytes=1.0)
    np.testing.assert_allclose(tiny, whole, rtol=1e-12)


def test_impedance_batch_matches_single(setup):
    designs, spec, fm = setup
    freqs = np.linspace(300.0, 3000.0, 40)
    z = impedance_batch_designs(stack_params(designs), spec, fm, freqs, AIR, chunk_size=3)
    assert z.shape == (len(designs), fm.shape[0], 40)
    for i, d in enumerate(designs):
        ref = np.asarray(input_impedance_batch(d, fm, jnp.asarray(freqs), AIR))
        np.testing.assert_allclose(z[i], ref, rtol=1e-9)
    ze = impedance_batch_designs(
        stack_params(designs[:2]), spec, fm, freqs, AIR, with_excitation=True
    )
    assert ze.shape == (2, fm.shape[0], 40)
    assert not np.allclose(ze[0], z[0])


def test_float32_accuracy_in_cents(setup):
    designs, spec, fm = setup
    st = stack_params(designs)
    f64 = playing_frequencies_batch(st, spec, fm, AIR)
    f32 = playing_frequencies_batch(st, spec, fm, AIR, precision="float32")
    assert f32.dtype == np.float64
    cents = np.abs(1200 * np.log2(f32 / f64))
    assert np.isfinite(cents).all()
    assert cents.max() < 0.05  # measured ~5e-4 cents, see validation/GPU_REPORT.md
    assert jax.config.jax_enable_x64  # float32 mode must not leak the global setting
    with pytest.raises(ValueError, match="precision"):
        playing_frequencies_batch(st, spec, fm, AIR, precision="float16")  # type: ignore[arg-type]


def test_device_resolution():
    assert resolve_device(None) is None
    cpu = resolve_device("cpu")
    assert cpu is not None
    assert cpu.platform == "cpu"
    assert resolve_device("auto") is not None
    if default_gpu() is None:
        with pytest.raises(RuntimeError, match="GPU"):
            resolve_device("gpu")


@pytest.mark.skipif(default_gpu() is None, reason="no GPU")
def test_gpu_matches_cpu(setup):
    designs, spec, fm = setup
    st = stack_params(designs)
    a = playing_frequencies_batch(st, spec, fm, AIR, device="cpu")
    b = playing_frequencies_batch(st, spec, fm, AIR, device="gpu")
    np.testing.assert_allclose(a, b, rtol=1e-9)
