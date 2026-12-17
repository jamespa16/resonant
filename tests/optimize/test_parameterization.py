from __future__ import annotations

import numpy as np
import pytest

from resonant.geometry.excitation import Fipple
from resonant.geometry.flat import to_params
from resonant.optimize import OptimizerSettings, Parameterization, name_matches
from resonant.presets import whistle, whistle_targets


def _par(**kw):
    return Parameterization(whistle("D"), whistle_targets("D"), OptimizerSettings(**kw))


def test_theta0_reproduces_initial_design():
    inst = whistle("D")
    par = _par()
    p = par.from_theta(par.theta0)
    p0, _ = to_params(inst)
    for a, b in ((p.hole_x, p0.hole_x), (p.hole_radius, p0.hole_radius)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-12)
    np.testing.assert_allclose(np.asarray(p.hole_chimney), np.asarray(p0.hole_chimney), atol=1e-9)
    np.testing.assert_allclose(float(p.outer_radius), float(p0.outer_radius), atol=1e-9)
    back = par.instrument(par.theta0)
    assert back.bore.length == pytest.approx(inst.bore.length)
    assert len(back.bore.segments) == 1  # collinear frusta merged back into one cylinder
    np.testing.assert_allclose(par.to_theta(back), par.theta0, atol=1e-8)


def test_names():
    par = _par()
    assert par.names[0] == "hole:L1.position"
    assert "bore.length" in par.names
    assert "bore.radius[4]" in par.names
    assert not any(n.endswith(".chimney") for n in par.names)
    # the fipple is voiced by default: window length, window width and flue height only
    voiced = ["excitation.window_length", "excitation.window_width", "excitation.windway_height"]
    assert [n for n in par.names if n.startswith("excitation.")] == voiced
    plain = _par(voice_fipple=False)
    assert not any(n.startswith("excitation.") for n in plain.names)
    par2 = _par(optimize_chimneys=True, optimize_excitation=True, voice_fipple=False)
    assert "hole:R3.chimney" in par2.names
    assert "excitation.window_length" in par2.names and "excitation.labium_angle" in par2.names
    par3 = _par(optimize_excitation=True)
    assert "excitation.head_stub_length" in par3.names
    assert "excitation.labium_angle" not in par3.names  # no acoustic effect


@pytest.mark.parametrize(
    ("name", "pattern", "expected"),
    [
        ("hole:L1.position", "hole:L1.position", True),
        ("hole:L1.position", "hole:L1", True),
        ("hole:L1.diameter", "hole:*.diameter", True),
        ("hole:L1.position", "hole:*.diameter", False),
        ("bore.radius[2]", "bore.radius", True),
        ("bore.length", "bore.radius", False),
        ("bore.length", "bore", True),
        ("hole:L10.position", "hole:L1", False),
    ],
)
def test_name_matches(name, pattern, expected):
    assert name_matches(name, pattern) is expected


def test_random_theta_respects_order_and_bounds():
    par = _par()
    rng = np.random.default_rng(1)
    ergo_max = whistle_targets("D").ergonomics.resolved().max_hole_diameter
    d = par._np
    for _ in range(200):
        th = rng.normal(scale=3.0, size=par.size)
        p = par.from_theta(th)
        x = np.asarray(p.hole_x)
        length = float(p.bore_x[-1])
        assert np.all(np.diff(x) > 0)
        assert x[0] > d["x_lo"] - 1e-12
        assert x[-1] < length - d["m_end"] + 1e-12
        assert d["len_lo"] - 1e-12 <= length <= d["len_hi"] + 1e-12
        assert np.all(np.diff(np.asarray(p.bore_x)) > 0)
        r = np.concatenate([np.asarray(p.bore_r0), np.asarray(p.bore_r1)])
        assert np.all(r > 0)
        assert np.all(np.abs(r - 0.00625) <= d["off_max"] + 1e-12)
        dia = 2 * np.asarray(p.hole_radius)
        assert np.all(dia >= d["d_lo"] - 1e-12)
        assert np.all(dia <= ergo_max + 1e-12)
        assert np.all(np.asarray(p.hole_chimney) > 0)
        assert float(p.outer_radius) >= r.max()
        # inverse map (away from saturated sigmoids)
        th1 = th / 3.0
        np.testing.assert_allclose(par.to_theta(par.instrument(th1)), th1, atol=1e-6)


def test_frozen_values_unchanged():
    frozen = ["hole:L3.position", "hole:*.diameter", "hole:R1"]
    par = _par(frozen=frozen)
    inst = whistle("D")
    assert "hole:L3.position" not in par.names
    assert not any(n.endswith(".diameter") for n in par.names)
    assert "hole:R1.position" not in par.names
    rng = np.random.default_rng(2)
    for _ in range(50):
        th = rng.normal(scale=2.0, size=par.size)
        p = par.from_theta(th)
        x = np.asarray(p.hole_x)
        assert x[2] == pytest.approx(inst.holes[2].position, abs=1e-15)
        assert x[3] == pytest.approx(inst.holes[3].position, abs=1e-15)
        assert np.all(np.diff(x) > 0)
        np.testing.assert_allclose(
            2 * np.asarray(p.hole_radius), [h.diameter for h in inst.holes], atol=1e-15
        )


def test_frozen_bore():
    par = _par(frozen=["bore.length", "bore.radius"])
    assert not any(n.startswith("bore") for n in par.names)
    th = np.random.default_rng(3).normal(size=par.size)
    p = par.from_theta(th)
    assert float(p.bore_x[-1]) == pytest.approx(0.262)
    np.testing.assert_allclose(np.asarray(p.bore_r0), 0.00625, atol=1e-15)


def test_wrong_hole_count():
    par = _par()
    with pytest.raises(ValueError, match="holes"):
        par.to_theta(whistle("D").model_copy(update={"holes": whistle("D").holes[:5]}))


def test_fipple_voicing_follows_bore_within_rules():
    from resonant.geometry.voicing import WINDOW_TO_BORE, WINDOW_TO_FLUE

    par = _par()
    i_w, i_b, i_h = (par.names.index(f"excitation.{k}") for k in _VOICED)
    i_r = par.names.index("bore.radius[0]")
    rng = np.random.default_rng(1)
    for _ in range(20):
        t = par.theta0 + 3.0 * rng.standard_normal(par.size)
        inst = par.instrument(t)
        ex = inst.excitation
        frac = ex.window_width / (2.0 * inst.bore.radius(0.0))
        q = ex.window_length / ex.windway_height
        assert WINDOW_TO_BORE[0] - 1e-9 <= frac <= WINDOW_TO_BORE[2] + 1e-9
        assert WINDOW_TO_FLUE[0] - 1e-9 <= q <= WINDOW_TO_FLUE[2] + 1e-9
        assert ex.windway_width == pytest.approx(ex.window_width)
        np.testing.assert_allclose(
            par.to_theta(inst)[[i_w, i_b, i_h]], t[[i_w, i_b, i_h]], atol=1e-6
        )
    # a wider bore at the head widens the window in proportion
    t = par.theta0.copy()
    w0 = par.instrument(t).excitation.window_width
    t[i_r] += 1.0
    inst = par.instrument(t)
    assert inst.excitation.window_width / w0 == pytest.approx(
        inst.bore.radius(0.0) / whistle("D").bore.radius(0.0)
    )


def test_frozen_fipple_field_keeps_physical_value():
    par = _par(frozen=["excitation.window_width"])
    assert "excitation.window_width" not in par.names
    t = par.theta0.copy()
    t[par.names.index("bore.radius[0]")] += 1.0
    t[par.names.index("excitation.windway_height")] += 1.0
    ex, ref = par.instrument(t).excitation, whistle("D").excitation
    assert isinstance(ex, Fipple) and isinstance(ref, Fipple)
    assert ex.window_width == pytest.approx(ref.window_width)
    assert ex.windway_height != pytest.approx(ref.windway_height)


def test_voicing_bounds_include_initial_design():
    inst = whistle("D")
    odd = inst.model_copy(
        update={"excitation": inst.excitation.model_copy(update={"windway_height": 0.5e-3})}
    )
    par = Parameterization(odd, whistle_targets("D"), OptimizerSettings())  # W/h = 10
    back = par.instrument(par.theta0)
    assert isinstance(back.excitation, Fipple)
    assert back.excitation.windway_height == pytest.approx(0.5e-3)


_VOICED = ("window_length", "window_width", "windway_height")


_FLARE = ["bore.flare.length", "bore.flare.growth", "bore.flare.shape"]


def test_bore_flare_off_by_default_and_theta0_is_unflared():
    assert not any(n.startswith("bore.flare") for n in _par().names)
    inst = whistle("D")
    par = _par(bore_flare=True)
    assert [n for n in par.names if n.startswith("bore.flare")] == _FLARE
    back = par.instrument(par.theta0)
    assert len(back.bore.segments) == 1  # the extra flare nodes merge back into the cylinder
    assert back.bore.max_radius() == pytest.approx(inst.bore.max_radius(), abs=1e-12)
    np.testing.assert_allclose(par.to_theta(back), par.theta0, atol=1e-8)
    assert "bore.flare.growth" not in _par(bore_flare=True, frozen=["bore.flare"]).names
    assert "bore.flare.growth" in _par(bore_flare=True, frozen=["bore.radius"]).names


def test_bore_flare_widens_the_foot_into_a_bell():
    inst = whistle("D")
    r = inst.bore.radius(0.0)
    par = _par(bore_flare=True)
    t = par.theta0.copy()
    t[par.names.index("bore.flare.growth")] = 3.0
    phys = par.physical(t)
    fl = {k: float(v) for k, v in phys["flare"].items()}
    length = float(phys["length"])
    assert fl["growth"] == pytest.approx(0.5 * r * np.tanh(3.0))
    bell = par.instrument(t).bore
    x = np.linspace(0.0, length, 2001)
    rad = bell.radius(x)
    start = length - fl["length"]
    # untouched upstream (up to the chord of the frustum the flare starts in)
    np.testing.assert_allclose(rad[x < start], r, atol=1e-6)
    tail = rad[x >= start]
    assert np.all(np.diff(tail) >= -1e-12)  # widens monotonically to the mouth
    assert tail[-1] == pytest.approx(r + fl["growth"], rel=1e-9)
    # a bell, not a cone: halfway along the flare it has grown by 0.5**shape of the total
    mid = float(bell.radius(start + 0.5 * fl["length"])) - r
    assert mid == pytest.approx(fl["growth"] * 0.5 ** fl["shape"], rel=0.05)
    # the body keeps its radius and flares with the bell, at the wall thickness
    out = par.instrument(t)
    assert out.body.follow_bore
    assert out.outer_radius() == pytest.approx(inst.outer_radius(), abs=1e-6)
    wall = inst.body.wall_thickness
    assert float(out.outer_radius_at(length)) == pytest.approx(r + fl["growth"] + wall, rel=1e-9)
    # negative growth narrows the foot, bounded by the radius-offset range
    t[par.names.index("bore.flare.growth")] = -50.0
    foot = float(par.instrument(t).bore.radius(par.instrument(t).bore.length))
    assert foot == pytest.approx(r * (1.0 - 0.25), rel=1e-6)


def test_bore_flare_gradient_is_finite_at_theta0():
    import jax
    import jax.numpy as jnp

    par = _par(bore_flare=True)

    def foot_volume(theta):
        p = par.from_theta(theta)
        return jnp.sum((p.bore_x[1:] - p.bore_x[:-1]) * (p.bore_r0**2 + p.bore_r1**2))

    g = np.asarray(jax.grad(foot_volume)(jnp.asarray(par.theta0)))
    assert np.all(np.isfinite(g))
    assert g[par.names.index("bore.flare.growth")] > 0.0


def test_bore_flare_chimneys_follow_the_flared_body():
    """Holes inside the bell get chimneys from the flared body, as the decoded design does."""
    from resonant.geometry.flat import to_params

    par = _par(bore_flare=True, extra={"flare_max_length": 0.6, "flare_max_growth": 1.0})
    t = par.theta0.copy()
    t[par.names.index("bore.flare.length")] = 5.0  # ~60% of the bore: over the lower holes
    t[par.names.index("bore.flare.growth")] = 2.0
    t[par.names.index("bore.flare.shape")] = -5.0  # nearly conical, so the holes see it
    p = par.from_theta(t)
    inst = par.instrument(t)  # automatic chimneys: recomputed from the flared body
    wall = inst.body.wall_thickness
    x = np.asarray(p.hole_x)
    in_bell = inst.bore.radius(x) + wall > inst.outer_radius() + 1e-6
    assert in_bell.sum() >= 2
    chim = np.asarray(to_params(inst)[0].hole_chimney)
    np.testing.assert_allclose(chim, np.asarray(p.hole_chimney), atol=1e-9)
    np.testing.assert_allclose(chim[in_bell], wall, atol=1e-9)  # the wall, not the body radius


def test_bore_flare_contraction_keeps_the_foot_open():
    # offsets reach -0.6 * r_min and the flare may add to that: the foot must stay positive
    par = _par(bore_flare=True, bore_radius_range=0.6)
    t = par.theta0.copy()
    for i, n in enumerate(par.names):
        if n.startswith("bore.radius["):
            t[i] = -50.0
    t[par.names.index("bore.flare.growth")] = -50.0
    inst = par.instrument(t)
    r_min = float(whistle("D").bore.radius(0.0))
    foot = float(inst.bore.radius(inst.bore.length))
    assert foot == pytest.approx(r_min * (1.0 - 0.6), rel=1e-6)  # the offsets alone; no flare
    # a milder range leaves room: offsets and flare stack down to half the narrowest radius
    par = _par(bore_flare=True, bore_radius_range=0.4)
    t = par.theta0.copy()
    for i, n in enumerate(par.names):
        if n.startswith("bore.radius[") or n == "bore.flare.growth":
            t[i] = -50.0
    inst = par.instrument(t)
    assert float(inst.bore.radius(inst.bore.length)) >= 0.5 * r_min - 1e-9


def test_theta0_reproduces_automatic_outer_radius_with_a_bell_past_the_last_hole():
    from resonant.geometry import Body, Bore, Cone, Cylinder, Instrument, ToneHole

    bore = Bore(
        segments=[Cylinder(length=0.15, radius=0.005), Cone(length=0.05, r_in=0.005, r_out=0.01)]
    )
    holes = [ToneHole(position=0.05, diameter=0.004), ToneHole(position=0.1, diameter=0.004)]
    inst = Instrument(bore=bore, holes=holes, body=Body(follow_bore=True))
    par = Parameterization(inst, None, OptimizerSettings())
    p = par.from_theta(par.theta0)
    p0, _ = to_params(inst)
    np.testing.assert_allclose(float(p.outer_radius), float(p0.outer_radius), atol=1e-9)
    np.testing.assert_allclose(np.asarray(p.hole_chimney), np.asarray(p0.hole_chimney), atol=1e-9)
