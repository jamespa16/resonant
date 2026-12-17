from __future__ import annotations

import itertools

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from resonant.geometry import (
    AirJet,
    Body,
    Bore,
    Cone,
    Cylinder,
    DoubleReed,
    Excitation,
    Fingering,
    FingeringChart,
    Fipple,
    Instrument,
    SingleReed,
    Spline,
    ToneHole,
    parse_pattern,
)
from resonant.units import mm


def make_bore() -> Bore:
    return Bore(
        segments=[
            Cylinder(length=0.1, radius=0.008),
            Cone(length=0.1, r_in=0.008, r_out=0.012),
            Spline(points=[(0.0, 0.012), (0.05, 0.015), (0.1, 0.02)]),
        ]
    )


def test_bore_length_and_radius():
    b = make_bore()
    assert b.length == pytest.approx(0.3)
    np.testing.assert_allclose(b.segment_edges(), [0.0, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(
        b.radius([0.0, 0.05, 0.15, 0.2, 0.3]), [0.008, 0.008, 0.01, 0.012, 0.02]
    )
    assert float(b.radius(0.25)) == pytest.approx(0.015)
    assert b.max_radius() == pytest.approx(0.02)
    with pytest.raises(ValueError, match="outside"):
        b.radius(0.31)


def test_bore_step_takes_downstream_radius():
    b = Bore(segments=[Cylinder(length=0.1, radius=0.01), Cylinder(length=0.1, radius=0.005)])
    assert float(b.radius(0.1)) == pytest.approx(0.005)
    assert float(b.radius(0.0999999)) == pytest.approx(0.01)


def test_spline_monotone_no_overshoot():
    s = Spline(points=[(0.0, 0.01), (0.05, 0.01), (0.1, 0.02), (0.15, 0.02)])
    r = s.radius_at(np.linspace(0, 0.15, 301))
    assert r.min() >= 0.01 - 1e-12 and r.max() <= 0.02 + 1e-12


def test_spline_validation():
    with pytest.raises(ValidationError):
        Spline(points=[(0.01, 0.01), (0.1, 0.01)])
    with pytest.raises(ValidationError):
        Spline(points=[(0.0, 0.01), (0.0, 0.01)])
    with pytest.raises(ValidationError):
        Cylinder(length=-1.0, radius=0.01)


def test_to_frusta():
    b = make_bore()
    fr = b.to_frusta(spline_resolution=4)
    assert len(fr) == 1 + 1 + 4
    for a, c in itertools.pairwise(fr):
        assert a.x1 == pytest.approx(c.x0)
    assert fr[0].x0 == 0.0 and fr[-1].x1 == pytest.approx(0.3)
    # exact for cylinder/cone
    assert fr[1] == pytest.approx((0.1, 0.2, 0.008, 0.012))
    fine = b.to_frusta(max_length=0.01)
    assert all(f.length <= 0.01 + 1e-12 for f in fine)
    assert len(fine) == 10 + 10 + 16  # spline keeps its minimum resolution
    split = b.to_frusta(split_at=[0.05, 0.15])
    assert any(f.x1 == pytest.approx(0.05) for f in split)
    mid = next(f for f in split if f.x0 == pytest.approx(0.15))
    assert mid.r0 == pytest.approx(0.01)


def test_tone_hole():
    h = ToneHole(position=0.1, diameter=0.006)
    assert h.radius == 0.003 and h.inner_radius == 0.003
    u = ToneHole(position=0.1, diameter=0.006, undercut_diameter=0.008)
    assert u.inner_radius == 0.004
    with pytest.raises(ValidationError, match="pad_height"):
        ToneHole(position=0.1, diameter=0.006, kind="keyed")
    with pytest.raises(ValidationError):
        ToneHole(position=0.1, diameter=0.006, pad_height=0.003)
    with pytest.raises(ValidationError):
        ToneHole(position=0.1, diameter=0.006, undercut_diameter=0.005)
    k = ToneHole(position=0.1, diameter=0.006, kind="keyed", pad_height=0.003)
    assert k.kind == "keyed"


@pytest.mark.parametrize("cls", [Fipple, AirJet, SingleReed, DoubleReed])
def test_excitation_union(cls):
    exc = cls()
    adapter = TypeAdapter(Excitation)
    again = adapter.validate_python(exc.model_dump())
    assert type(again) is cls and again == exc
    fields = exc.numeric_fields()
    assert "kind" not in fields and all(isinstance(v, float) for v in fields.values())
    assert exc.sounds_at in ("minima", "maxima")


def test_sounds_at():
    assert Fipple.sounds_at == "minima" and AirJet.sounds_at == "minima"
    assert SingleReed.sounds_at == "maxima" and DoubleReed.sounds_at == "maxima"


def test_fingering_patterns():
    assert parse_pattern("xxo|h O") == [0.0, 0.0, 1.0, 0.5, 1.0]
    with pytest.raises(ValueError, match="invalid"):
        parse_pattern("xxz")
    chart = FingeringChart(
        fingerings=[Fingering(note="D5", pattern="xxx"), Fingering(note="E5", pattern="xxo")]
    )
    np.testing.assert_array_equal(chart.matrix(), [[0, 0, 0], [0, 0, 1]])
    assert chart.note_names == ["D5", "E5"]
    assert chart.get("E5").pattern == "xxo"
    with pytest.raises(ValidationError, match="same number"):
        FingeringChart(
            fingerings=[Fingering(note="D5", pattern="xxx"), Fingering(note="E5", pattern="xo")]
        )
    with pytest.raises(ValidationError, match="duplicate"):
        FingeringChart(
            fingerings=[Fingering(note="D5", pattern="xxx"), Fingering(note="D5", pattern="xxo")]
        )


def test_instrument_validation(d_whistle):
    assert d_whistle.n_holes == 6
    assert d_whistle.outer_radius() == pytest.approx(mm(6.25) + mm(3.0))
    np.testing.assert_allclose(d_whistle.chimney_heights(), mm(3.0))
    data = d_whistle.model_dump()
    data["holes"] = list(reversed(data["holes"]))
    with pytest.raises(ValidationError, match="sorted"):
        Instrument.model_validate(data)
    data = d_whistle.model_dump()
    data["fingerings"]["fingerings"][0]["pattern"] = "xxxxx"
    with pytest.raises(ValidationError):
        Instrument.model_validate(data)
    with pytest.raises(ValidationError, match="beyond"):
        Instrument(
            bore=Bore(segments=[Cylinder(length=0.1, radius=0.005)]),
            holes=[ToneHole(position=0.2, diameter=0.005)],
        )
    with pytest.raises(ValidationError, match="outer_radius"):
        Instrument(
            bore=Bore(segments=[Cylinder(length=0.1, radius=0.005)]),
            body=Body(outer_radius=0.004),
        )


def test_tilted_hole_chimney():
    inst = Instrument(
        bore=Bore(segments=[Cylinder(length=0.2, radius=0.005)]),
        holes=[
            ToneHole(position=0.1, diameter=0.005, tilt=np.pi / 3),
            ToneHole(position=0.15, diameter=0.005, chimney_height=0.01),
        ],
        body=Body(outer_radius=0.008),
    )
    np.testing.assert_allclose(inst.chimney_heights(), [0.006, 0.01])


def test_body_follows_a_flared_bore():
    from resonant.geometry.flat import from_params, to_params

    bore = Bore(
        segments=[
            Cylinder(length=0.15, radius=0.005),
            Cone(length=0.05, r_in=0.005, r_out=0.010),
        ]
    )
    holes = [ToneHole(position=0.1, diameter=0.005), ToneHole(position=0.17, diameter=0.005)]
    with pytest.raises(ValidationError):  # a cylindrical body narrower than the bell
        Instrument(bore=bore, holes=holes, body=Body(outer_radius=0.008))
    inst = Instrument(bore=bore, holes=holes, body=Body(outer_radius=0.008, follow_bore=True))
    np.testing.assert_allclose(inst.outer_radius_at([0.05, 0.17, 0.2]), [0.008, 0.010, 0.013])
    # chimney: the wall at the hole, 3 mm in the bell instead of 8 - 7 = 1 mm
    np.testing.assert_allclose(inst.chimney_heights(), [0.003, 0.003])
    # automatic: sized on the bore up to the last hole, then following the bell
    auto = Instrument(bore=bore, holes=holes, body=Body(follow_bore=True))
    assert auto.outer_radius() == pytest.approx(0.007 + 0.003)
    assert float(auto.outer_radius_at(0.2)) == pytest.approx(0.013)
    plain = Instrument(bore=bore, holes=holes)
    assert plain.outer_radius() == pytest.approx(0.013)
    back = from_params(*to_params(inst))
    assert back.body.follow_bore
    np.testing.assert_allclose(back.chimney_heights(), inst.chimney_heights())


def test_follow_bore_outer_radius_must_clear_the_bore_up_to_the_last_hole():
    # a 7 mm bore at the head: a 6 mm body has no wall there, bell or not
    wide = Bore(segments=[Cylinder(length=0.2, radius=0.007)])
    holes = [ToneHole(position=0.1, diameter=0.005)]
    with pytest.raises(ValidationError):
        Instrument(bore=wide, holes=holes, body=Body(outer_radius=0.006, follow_bore=True))
    # a bore that widens only past the last hole is fine (the body follows it)
    bell = Bore(
        segments=[Cylinder(length=0.15, radius=0.005), Cone(length=0.05, r_in=0.005, r_out=0.01)]
    )
    Instrument(bore=bell, holes=holes, body=Body(outer_radius=0.008, follow_bore=True))
    # but not when it widens before the last hole
    late = [ToneHole(position=0.19, diameter=0.005)]
    with pytest.raises(ValidationError):
        Instrument(bore=bell, holes=late, body=Body(outer_radius=0.008, follow_bore=True))
