"""Playing frequencies: resonance finding, excitation corrections, gradients."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from resonant.acoustics import (
    excitation_impedance,
    find_resonances,
    input_impedance_batch,
    playing_frequencies,
)
from resonant.geometry import (
    AirJet,
    Body,
    Bore,
    Cone,
    Cylinder,
    DoubleReed,
    Fingering,
    FingeringChart,
    Instrument,
    SingleReed,
    ToneHole,
    fingering_matrix,
    to_params,
)
from resonant.physics import air_properties
from resonant.targets import target_frequencies
from tests.acoustics import reference as ref_mod

AIR = air_properties()


def _reed_instrument(excitation, bore=None):
    holes = [
        ToneHole(name="a", position=0.42, diameter=7e-3),
        ToneHole(name="b", position=0.47, diameter=8e-3),
    ]
    chart = FingeringChart(
        fingerings=[
            Fingering(note="D3", pattern="xx", resonance=1),
            Fingering(note="E3", pattern="xo", resonance=1),
            Fingering(note="A4", pattern="xx", resonance=2),
        ]
    )
    return Instrument(
        name="test reed",
        family="clarinet",
        bore=bore or Bore(segments=[Cylinder(length=0.55, radius=7.5e-3)]),
        holes=holes,
        excitation=excitation,
        fingerings=chart,
        body=Body(outer_radius=12e-3),
    )


def test_find_resonances_matches_fine_grid(d_whistle):
    p, spec = to_params(d_whistle)
    fm = fingering_matrix(spec)

    def zfun(f):
        return jax.vmap(lambda fi, fr: input_impedance_batch(p, fi[None], fr, AIR)[0])(fm, f)

    res = jnp.asarray(spec.resonances)
    found = np.asarray(find_resonances(zfun, fm.shape[0], res, "minima"))
    ff = np.linspace(300.0, 3500.0, 64001)
    z = np.asarray(input_impedance_batch(p, fm, jnp.asarray(ff), AIR))
    for i in range(fm.shape[0]):
        mins, _ = ref_mod.crossings(ff, z[i])
        assert abs(ref_mod.cents(found[i], mins[spec.resonances[i] - 1])) < 0.01


def test_whistle_playing_frequencies(d_whistle):
    p, spec = to_params(d_whistle)
    fm = fingering_matrix(spec)
    fp = np.asarray(playing_frequencies(p, spec, fm, AIR))
    assert fp.shape == (14,) and np.all(np.isfinite(fp))
    assert np.all(np.diff(fp[:7]) > 0) and np.all(np.diff(fp[7:]) > 0)
    # The window correction lowers the pitch relative to the bare bore minima.
    zin = np.asarray(input_impedance_batch(p, fm[:1], jnp.linspace(400.0, 800.0, 4001), AIR))
    bare = ref_mod.crossings(np.linspace(400.0, 800.0, 4001), zin[0])[0][0]
    assert ref_mod.cents(fp[0], bare) < -50
    # The (crude) preset is within ~100 cents of its targets.
    tf = target_frequencies(__import__("resonant.presets").presets.whistle_targets())
    errs = ref_mod.cents(fp, np.array([tf[n] for n in spec.note_names]))
    assert np.max(np.abs(errs)) < 100


def test_playing_frequency_gradients_match_finite_differences(d_whistle):
    p, spec = to_params(d_whistle)
    fm = fingering_matrix(spec)
    rows = jnp.asarray([0, 4, 9])

    def fsum(q):
        f = playing_frequencies(q, spec, fm[rows], AIR, resonances=jnp.asarray([1, 1, 2]))
        return jnp.sum(f * jnp.asarray([1.0, 0.7, 0.3]))

    g = jax.grad(fsum)(p)
    checks = [
        ("hole_x", 3, 1e-6),
        ("hole_radius", 2, 1e-7),
        ("hole_chimney", 5, 1e-7),
        ("bore_r0", 0, 1e-7),
        ("bore_x", 1, 1e-6),
        ("outer_radius", None, 1e-7),
    ]
    for field, idx, h in checks:
        arr = getattr(p, field)
        e = jnp.ones_like(arr) if idx is None else jnp.zeros_like(arr).at[idx].set(1.0)
        fd = (
            float(fsum(p._replace(**{field: arr + h * e})))
            - float(fsum(p._replace(**{field: arr - h * e})))
        ) / (2 * h)
        ad = float(getattr(g, field) if idx is None else getattr(g, field)[idx])
        assert ad == pytest.approx(fd, rel=2e-4, abs=1e-3), field
    # Excitation parameters too.
    for key in ("window_length", "head_stub_length"):
        h = 1e-7
        plus = p._replace(excitation={**p.excitation, key: p.excitation[key] + h})
        minus = p._replace(excitation={**p.excitation, key: p.excitation[key] - h})
        fd = (float(fsum(plus)) - float(fsum(minus))) / (2 * h)
        assert float(g.excitation[key]) == pytest.approx(fd, rel=2e-4, abs=1e-3), key


def test_vmap_over_designs(d_whistle):
    p, spec = to_params(d_whistle)
    fm = fingering_matrix(spec)
    p2 = p._replace(bore_x=p.bore_x * 1.02)
    stacked = jax.tree.map(lambda *a: jnp.stack(a), p, p2)
    out = jax.vmap(lambda q: playing_frequencies(q, spec, fm, AIR))(stacked)
    np.testing.assert_allclose(
        np.asarray(out[1]), np.asarray(playing_frequencies(p2, spec, fm, AIR)), rtol=1e-10
    )
    assert np.all(np.asarray(out[1]) < np.asarray(out[0]))


def test_missing_resonance_is_nan(d_whistle):
    p, spec = to_params(d_whistle)
    fm = fingering_matrix(spec)
    f = playing_frequencies(p, spec, fm[:2], AIR, resonances=jnp.asarray([1, 40]))
    assert np.isfinite(float(f[0])) and np.isnan(float(f[1]))


def test_single_reed_maxima_and_corrections():
    base = _reed_instrument(SingleReed())
    p, spec = to_params(base)
    assert spec.sounds_at == "maxima"
    fm = fingering_matrix(spec)
    f = np.asarray(playing_frequencies(p, spec, fm, AIR))
    c = float(AIR.c)
    quarter = c / (4 * (0.55 + 0.6133 * 7.5e-3))
    assert f[0] < quarter  # mouthpiece volume and reed compliance flatten the pitch
    assert 0.8 * quarter < f[0]
    assert f[1] > f[0]
    assert 2.6 < f[2] / f[0] < 3.1  # second register ~ a twelfth
    stiff = p._replace(
        excitation={**p.excitation, "reed_stiffness": p.excitation["reed_stiffness"] * 10}
    )
    big_mp = p._replace(
        excitation={**p.excitation, "mouthpiece_volume": p.excitation["mouthpiece_volume"] * 1.5}
    )
    assert float(playing_frequencies(stiff, spec, fm, AIR)[0]) > f[0]
    assert float(playing_frequencies(big_mp, spec, fm, AIR)[0]) < f[0]
    g = jax.grad(lambda q: playing_frequencies(q, spec, fm, AIR)[0])(p)
    assert float(g.excitation["mouthpiece_volume"]) < 0
    assert np.isfinite(float(g.excitation["reed_frequency"]))


def test_double_reed_and_air_jet_run():
    cone = Bore(segments=[Cone(length=0.6, r_in=2.0e-3, r_out=9e-3)])
    oboe = _reed_instrument(DoubleReed(), bore=cone)
    p, spec = to_params(oboe)
    f = np.asarray(playing_frequencies(p, spec, fingering_matrix(spec), AIR))
    assert np.all(np.isfinite(f))
    assert 1.8 < f[2] / f[0] < 2.2  # conical bore: second register ~ an octave
    flute = _reed_instrument(AirJet(), bore=Bore(segments=[Cylinder(length=0.55, radius=9.5e-3)]))
    p, spec = to_params(flute)
    f = np.asarray(playing_frequencies(p, spec, fingering_matrix(spec), AIR))
    assert np.all(np.isfinite(f))
    assert 1.9 < f[2] / f[0] < 2.1
    z = excitation_impedance(p, spec, fingering_matrix(spec), jnp.array([100.0, 500.0]), AIR)
    assert z.shape == (3, 2)
