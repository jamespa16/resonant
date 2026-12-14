from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from resonant.geometry import (
    Bore,
    Cone,
    Cylinder,
    Fingering,
    FingeringChart,
    Instrument,
    InstrumentParams,
    SingleReed,
    Spline,
    ToneHole,
    bore_radius_at,
    fingering_matrix,
    from_params,
    to_params,
)


def test_to_params_shapes(d_whistle):
    p, spec = to_params(d_whistle)
    assert isinstance(p, InstrumentParams)
    assert p.n_segments == 1 and p.n_holes == 6
    assert p.bore_x.shape == (2,) and p.bore_r0.shape == (1,)
    for leaf in jax.tree.leaves(p):
        assert leaf.dtype == jnp.float64
    assert float(p.bore_length) == pytest.approx(0.262)
    assert set(p.excitation) == set(d_whistle.excitation.numeric_fields())
    assert spec.excitation_kind == "fipple" and spec.sounds_at == "minima"
    assert spec.n_holes == 6 and spec.n_notes == 14
    assert spec.resonances[:7] == (1,) * 7 and spec.resonances[7:] == (2,) * 7
    hash(spec)  # usable as a jit static argument
    np.testing.assert_allclose(p.hole_pad_height, 0.0)


def test_fingering_matrix(d_whistle):
    _, spec = to_params(d_whistle)
    m = fingering_matrix(d_whistle)
    assert m.shape == (14, 6)
    np.testing.assert_array_equal(m[0], np.zeros(6))
    np.testing.assert_array_equal(m[1], [0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(m[6], np.ones(6))
    np.testing.assert_array_equal(fingering_matrix(spec), m)


def test_round_trip_exact_for_params(d_whistle):
    p, spec = to_params(d_whistle)
    inst = from_params(p, spec)
    p2, spec2 = to_params(inst)
    assert spec2 == spec
    for a, b in zip(jax.tree.leaves(p), jax.tree.leaves(p2), strict=True):
        np.testing.assert_array_equal(a, b)
    # geometry preserved
    assert inst.bore.length == pytest.approx(d_whistle.bore.length)
    assert [h.position for h in inst.holes] == [h.position for h in d_whistle.holes]
    assert inst.excitation == d_whistle.excitation
    assert inst.fingerings == d_whistle.fingerings


def _complex_instrument() -> Instrument:
    return Instrument(
        name="test",
        family="clarinet",
        bore=Bore(
            segments=[
                Cylinder(length=0.2, radius=0.0075),
                Cone(length=0.1, r_in=0.0075, r_out=0.01),
                Spline(points=[(0.0, 0.01), (0.03, 0.015), (0.06, 0.03)]),
            ]
        ),
        holes=[
            ToneHole(name="A", position=0.1, diameter=0.006, undercut_diameter=0.007),
            ToneHole(position=0.25, diameter=0.008, kind="keyed", pad_height=0.004, tilt=0.1),
        ],
        excitation=SingleReed(),
        fingerings=FingeringChart(
            fingerings=[Fingering(note="D3", pattern="xx"), Fingering(note="E3", pattern="xo")]
        ),
    )


def test_round_trip_keyed_and_spline():
    inst = _complex_instrument()
    p, spec = to_params(inst, spline_resolution=8)
    assert p.n_segments == 1 + 1 + 8
    assert spec.hole_kinds == ("finger", "keyed")
    assert float(p.hole_pad_radius[1]) == pytest.approx(1.2 * 0.008 / 2)
    assert float(p.hole_inner_radius[0]) == pytest.approx(0.0035)
    back = from_params(p, spec)
    assert back.holes[1].kind == "keyed" and back.holes[0].name == "A"
    assert isinstance(back.excitation, SingleReed)
    assert back.bore.length == pytest.approx(inst.bore.length)
    x = np.linspace(0, inst.bore.length, 50)
    np.testing.assert_allclose(back.bore.radius(x), inst.bore.radius(x), atol=5e-4)
    p2, _ = to_params(back)
    for a, b in zip(jax.tree.leaves(p), jax.tree.leaves(p2), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-15)


def test_bore_radius_at_matches_numpy_and_is_differentiable():
    inst = _complex_instrument()
    p, _ = to_params(inst, spline_resolution=32)
    x = jnp.linspace(0.0, inst.bore.length, 101)
    np.testing.assert_allclose(bore_radius_at(p, x), inst.bore.radius(np.asarray(x)), atol=2e-4)
    # derivative of radius w.r.t. x inside the cone = taper
    slope = jax.grad(lambda xx: bore_radius_at(p, xx))(0.25)
    assert float(slope) == pytest.approx(0.0025 / 0.1)
    # derivative w.r.t. params
    g = jax.grad(lambda q: bore_radius_at(q, 0.1))(p)
    assert float(g.bore_r0[0]) == pytest.approx(0.5)  # x = 0.1 is mid-frustum
    assert float(g.bore_r1[0]) == pytest.approx(0.5)
    jitted = jax.jit(bore_radius_at)
    assert float(jitted(p, 0.1)) == pytest.approx(0.0075)


def test_params_batch_with_vmap(d_whistle):
    p, _ = to_params(d_whistle)
    p2 = p._replace(bore_r0=p.bore_r0 * 1.1, bore_r1=p.bore_r1 * 1.1)
    batch = jax.tree.map(lambda *a: jnp.stack(a), p, p2)
    r = jax.vmap(bore_radius_at, in_axes=(0, None))(batch, 0.1)
    np.testing.assert_allclose(r, [0.00625, 0.006875])
