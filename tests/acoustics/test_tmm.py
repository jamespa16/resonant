"""Whole-instrument input impedance: analytic limits, OpenWInD reference, batching."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from resonant.acoustics import (
    AcousticModel,
    impedance_batch,
    input_impedance,
    input_impedance_batch,
)
from resonant.acoustics.ducts import frustum_matrix
from resonant.acoustics.toneholes import hole_matrix
from resonant.geometry import InstrumentParams, fingering_matrix, to_params
from resonant.physics import air_properties
from tests.acoustics import reference as ref_mod

AIR = air_properties()


def _pipe(length=1.0, radius=2e-3, n_seg=1, holes=()):
    xs = np.linspace(0.0, length, n_seg + 1)
    h = np.asarray(holes, dtype=float).reshape(-1, 3)
    z = np.zeros(h.shape[0])
    a = jnp.asarray
    return InstrumentParams(
        bore_x=a(xs),
        bore_r0=a(np.full(n_seg, radius)),
        bore_r1=a(np.full(n_seg, radius)),
        hole_x=a(h[:, 0]),
        hole_radius=a(h[:, 1]),
        hole_inner_radius=a(h[:, 1]),
        hole_chimney=a(h[:, 2]),
        hole_tilt=a(z),
        hole_azimuth=a(z),
        hole_pad_height=a(z),
        hole_pad_radius=a(z),
        outer_radius=a(radius + 3e-3),
        excitation={},
    )


def test_lossless_open_cylinder_resonances_with_end_correction():
    length, radius = 1.0, 2e-3
    p = _pipe(length, radius)
    f = np.linspace(20.0, 800.0, 40001)
    z = np.asarray(
        input_impedance(p, jnp.zeros(0), jnp.asarray(f), AIR, model=AcousticModel(lossy=False))
    )
    mins, maxs = ref_mod.crossings(f, z)
    c = float(AIR.c)
    leff = length + 0.6133 * radius
    for n in range(1, 4):
        assert abs(ref_mod.cents(mins[n - 1], n * c / (2 * leff))) < 0.2
        assert abs(ref_mod.cents(maxs[n - 1], (2 * n - 1) * c / (4 * leff))) < 0.2


def test_lossy_cylinder_dispersion_lowers_resonances():
    p = _pipe(0.5, 4e-3)
    f = np.linspace(100.0, 1200.0, 20001)
    zl = np.asarray(input_impedance(p, jnp.zeros(0), jnp.asarray(f), AIR))
    z0 = np.asarray(
        input_impedance(p, jnp.zeros(0), jnp.asarray(f), AIR, model=AcousticModel(lossy=False))
    )
    m_lossy, _ = ref_mod.crossings(f, zl)
    m_ideal, _ = ref_mod.crossings(f, z0)
    # Keefe (1984): phase velocity v = c (1 - 1.045 / r_v) -> resonances lower by ~1.045/r_v.
    for fl, fi in zip(m_lossy[:3], m_ideal[:3], strict=True):
        rv = 4e-3 * np.sqrt(2 * np.pi * fi * float(AIR.rho) / float(AIR.mu))
        expected = 1200 * np.log2(1 - 1.045 / rv)
        assert ref_mod.cents(fl, fi) == pytest.approx(expected, rel=0.08)


def test_splitting_bore_and_hole_on_boundary_do_not_change_z():
    f = jnp.linspace(100.0, 3000.0, 50)
    holes = [(0.25, 3e-3, 3e-3)]
    z1 = input_impedance(_pipe(0.5, 6e-3, 1, holes), jnp.ones(1), f, AIR)
    z2 = input_impedance(_pipe(0.5, 6e-3, 7, holes), jnp.ones(1), f, AIR)
    z3 = input_impedance(_pipe(0.5, 6e-3, 2, holes), jnp.ones(1), f, AIR)  # hole on boundary
    np.testing.assert_allclose(np.asarray(z2), np.asarray(z1), rtol=1e-9)
    np.testing.assert_allclose(np.asarray(z3), np.asarray(z1), rtol=1e-9)


def test_tiny_closed_hole_is_transparent_and_half_holing_interpolates():
    f = jnp.linspace(100.0, 3000.0, 60)
    bare = input_impedance(_pipe(0.4, 6e-3), jnp.zeros(0), f, AIR)
    tiny = input_impedance(_pipe(0.4, 6e-3, 1, [(0.2, 1e-5, 2e-3)]), jnp.zeros(1), f, AIR)
    np.testing.assert_allclose(np.asarray(tiny), np.asarray(bare), rtol=1e-5)
    p = _pipe(0.4, 6e-3, 1, [(0.25, 3.5e-3, 3e-3)])
    ff = np.linspace(200.0, 1500.0, 4001)
    fr = []
    for phi in (0.0, 0.25, 0.5, 0.75, 1.0):
        z = np.asarray(input_impedance(p, jnp.array([phi]), jnp.asarray(ff), AIR))
        fr.append(ref_mod.crossings(ff, z)[0][0])
    assert np.all(np.diff(fr) > 0)  # opening the hole progressively raises the pitch


def test_tonehole_matrix_reciprocal():
    om = 2 * np.pi * np.array([200.0, 1500.0])
    for phi in (0.0, 0.5, 1.0):
        a, b, c, d = hole_matrix(
            bore_radius=6e-3,
            hole_radius=3e-3,
            inner_radius=3.5e-3,
            chimney=3e-3,
            pad_height=0.0,
            pad_radius=0.0,
            open_fraction=phi,
            omega=om,
            air=AIR,
        )
        np.testing.assert_allclose(np.asarray(a * d - b * c), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.asarray(a), np.asarray(d))


def test_batch_matches_single_and_vmaps_over_designs(d_whistle):
    p, spec = to_params(d_whistle)
    fm = fingering_matrix(spec)
    f = jnp.linspace(100.0, 3000.0, 64)
    zb = jax.jit(impedance_batch)(p, fm, f, AIR)
    assert zb.shape == (spec.n_notes, 64)
    for i in (0, 5, 13):
        np.testing.assert_allclose(
            np.asarray(zb[i]), np.asarray(input_impedance(p, fm[i], f, AIR)), rtol=1e-12
        )
    p2 = p._replace(hole_x=p.hole_x + 0.003)
    stacked = jax.tree.map(lambda *a: jnp.stack(a), p, p2)
    zv = jax.vmap(lambda q: input_impedance_batch(q, fm, f, AIR))(stacked)
    np.testing.assert_allclose(np.asarray(zv[0]), np.asarray(zb), rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(zv[1]), np.asarray(input_impedance_batch(p2, fm, f, AIR)), rtol=1e-12
    )


def test_cone_det_chain_consistency():
    """Product of sub-frusta equals the full frustum (lossless, exact spherical waves)."""
    om = 2 * np.pi * 900.0
    full = frustum_matrix(5e-3, 25e-3, 0.6, om, AIR, lossy=False)
    m1 = frustum_matrix(5e-3, 15e-3, 0.3, om, AIR, lossy=False)
    m2 = frustum_matrix(15e-3, 25e-3, 0.3, om, AIR, lossy=False)
    from resonant.acoustics.ducts import matmul

    prod = matmul(m1, m2)
    for x, y in zip(full, prod, strict=True):
        assert complex(x) == pytest.approx(complex(y), rel=1e-9, abs=1e-9 * abs(complex(full[1])))


# ---------------------------------------------------------------- OpenWInD reference cases


@pytest.fixture(scope="module")
def reference():
    return ref_mod.load()


@pytest.mark.parametrize("name", ref_mod.CASES)
def test_against_openwind(reference, name):
    """Same sub-models as OpenWInD (Dalmont/Nederveen holes): every resonance within 5 cents.

    The reference was produced by validation/openwind_reference.py (OpenWInD FEM, used only as
    an external reference). Observed agreement is < 2 cents (see validation/REPORT.md).
    """
    air = ref_mod.reference_air(reference)
    p, fings = ref_mod.case_params(reference, name)
    f = np.arange(40.0, 4000.0 + 0.125, 0.25)
    z = np.asarray(
        input_impedance_batch(
            p, jnp.asarray(fings), jnp.asarray(f), air, model=ref_mod.matched_model(reference, name)
        )
    )
    for i in range(fings.shape[0]):
        mins, maxs = ref_mod.crossings(f, z[i])
        rmin = reference[f"{name}/minima"][i]
        rmax = reference[f"{name}/maxima"][i]
        n = 4
        err = np.concatenate([ref_mod.cents(mins[:n], rmin[:n]), ref_mod.cents(maxs[:n], rmax[:n])])
        assert np.max(np.abs(err)) < 5.0, (name, i, err)
