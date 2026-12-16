from __future__ import annotations

import math
import zipfile

import pytest

from resonant.cad import (
    MATERIALS,
    Bed,
    BuildOptions,
    JointSpec,
    OuterStyle,
    advise_orientation,
    build_bore_mesh,
    build_solid,
    check_mesh,
    export_3mf,
    export_stl,
    export_svg,
    segment_instrument,
)
from resonant.cad.mesh import plan_design
from resonant.cli import main
from resonant.geometry import (
    AirJet,
    Bore,
    Cylinder,
    DoubleReed,
    Instrument,
    SingleReed,
    ToneHole,
)
from resonant.presets import whistle, whistle_project
from resonant.units import mm


def test_whistle_stl_watertight(d_whistle, tmp_path):
    path = export_stl(d_whistle, tmp_path / "w.stl")
    import trimesh

    m: trimesh.Trimesh = trimesh.load(path)  # type: ignore[assignment]
    assert m.is_watertight and m.volume > 0
    rep = check_mesh(build_solid(d_whistle), d_whistle, material="PLA")
    assert rep.ok and rep.n_bodies == 1
    assert rep.min_wall_mm is not None and rep.min_wall_mm > 2.5
    assert rep.min_hole_spacing_mm is not None and rep.min_hole_spacing_mm > 5.0
    assert "watertight=True" in rep.summary()
    # millimetres, bore along +x, head at negative x
    lo, hi = m.bounds
    assert lo[0] == pytest.approx(-32.5, abs=0.1) and hi[0] == pytest.approx(262.0, abs=0.1)
    assert hi[1] == pytest.approx(9.25, abs=0.05)


def test_bore_volume(d_whistle):
    v = build_bore_mesh(d_whistle).volume
    assert v == pytest.approx(math.pi * 6.25**2 * 262.0, rel=0.01)


def test_body_volume_matches_hand_calculation():
    inst = Instrument(
        bore=Bore(segments=[Cylinder(length=mm(100), radius=mm(5))]),
        holes=[],
        excitation=SingleReed(),
    )
    from resonant.cad.mesh import plan_design

    d = plan_design(inst)
    m = build_solid(inst)
    outer = d.outer_fn(10.0)
    sock = 24.0 / 2.0
    # head: socket void then narrow bore stub; body: bore void over 100 mm
    expected_void = (
        math.pi * 5**2 * 100 + math.pi * sock**2 * 32 + math.pi * 5**2 * (-d.z_head - 32)
    )
    expected = math.pi * outer**2 * 100 + math.pi * d.head_radius**2 * -d.z_head - expected_void
    assert m.volume == pytest.approx(expected, rel=0.01)
    assert m.is_watertight


def test_hole_shrink_compensation_enlarges_holes(d_whistle):
    plain = plan_design(d_whistle, BuildOptions())
    pla = plan_design(d_whistle, BuildOptions(material="PLA"))
    for a, b in zip(plain.holes, pla.holes, strict=True):
        assert b.radius > a.radius
    assert MATERIALS["PLA"].hole_offset_mm(6.0) > MATERIALS["RESIN"].hole_offset_mm(6.0) > 0
    assert MATERIALS["PLA"].hole_offset_mm(9.0) > MATERIALS["PLA"].hole_offset_mm(3.0)
    v0 = build_solid(d_whistle).volume
    v1 = build_solid(d_whistle, material="PETG").volume
    assert v1 < v0  # more material removed


def test_ream_allowance_shrinks_bore(d_whistle):
    a = build_bore_mesh(d_whistle).volume
    b = build_bore_mesh(d_whistle, ream_allowance_mm=1.0).volume
    assert b == pytest.approx(math.pi * 5.75**2 * 262.0, rel=0.01) and b < a


def test_undercut_and_chimney_watertight():
    inst = Instrument(
        bore=Bore(segments=[Cylinder(length=mm(150), radius=mm(8))]),
        holes=[
            ToneHole(position=mm(50), diameter=mm(8), undercut_diameter=mm(11), tilt=0.2),
            ToneHole(position=mm(100), diameter=mm(8), chimney_height=mm(9), azimuth=math.pi),
        ],
    )
    d = plan_design(inst)
    assert d.holes[1].has_boss and not d.holes[0].has_boss
    m = build_solid(inst)
    assert m.is_watertight and m.is_winding_consistent
    straight = Instrument(
        bore=inst.bore, holes=[ToneHole(position=mm(50), diameter=mm(8), tilt=0.2)]
    )
    assert (
        build_solid(straight).volume
        > build_solid(Instrument(bore=inst.bore, holes=[inst.holes[0]])).volume
    )


@pytest.mark.parametrize("style", ["taper", "beads"])
def test_outer_styles(d_whistle, style):
    m = build_solid(d_whistle, outer_style=OuterStyle(kind=style))
    assert m.is_watertight and m.volume > 0


def test_reed_and_airjet_interfaces():
    bore = Bore(segments=[Cylinder(length=mm(300), radius=mm(7.5))])
    reed = Instrument(
        bore=bore, holes=[ToneHole(position=mm(150), diameter=mm(7))], excitation=SingleReed()
    )
    m = build_solid(reed, socket="soprano_sax")
    assert m.is_watertight
    assert m.bounds[0][0] < -28.0
    assert check_mesh(m, reed).ok
    oboe = Instrument(
        bore=Bore(segments=[Cylinder(length=mm(300), radius=mm(2.0))]), excitation=DoubleReed()
    )
    assert build_solid(oboe).is_watertight
    flute = Instrument(
        bore=bore, holes=[ToneHole(position=mm(150), diameter=mm(7))], excitation=AirJet()
    )
    mf = build_solid(flute)
    assert mf.is_watertight
    with pytest.raises(ValueError, match="unknown socket"):
        build_solid(reed, socket="nope")


def test_segmentation_fits_bed(d_whistle):
    bed = Bed(220, 220, 200)
    pieces = segment_instrument(d_whistle, bed)
    assert len(pieces) == 2
    for p in pieces:
        e = p.print_mesh.extents
        assert e[2] <= bed.z and e[0] <= bed.x and e[1] <= bed.y
        assert p.mesh.is_watertight
    # cut avoids all holes by the keep-out
    cut = pieces[0].x_end
    assert all(abs(h.position * 1000 - cut) > 10 for h in d_whistle.holes)
    assert pieces[0].has_tenon and pieces[1].has_socket
    # tenon is thinner than the body
    seg3 = segment_instrument(d_whistle, bed, joint=JointSpec(kind="oring"))
    assert all(p.mesh.is_watertight for p in seg3)
    flat = segment_instrument(d_whistle, Bed(100, 230, 120), orientation="horizontal")
    assert max(flat[0].print_mesh.extents) <= 230 and flat[0].print_mesh.extents[1] > 100
    # fits as one piece on a big bed
    assert len(segment_instrument(d_whistle, Bed(400, 400, 400))) == 1
    with pytest.raises(ValueError, match="no cut position"):
        segment_instrument(d_whistle, Bed(220, 220, 150))


def test_orientation_advice(d_whistle):
    a = advise_orientation(d_whistle, Bed(220, 220, 400), "PLA")
    assert a.axis == "z" and a.fits and "standing" in a.text
    b = advise_orientation(d_whistle, Bed(100, 300, 150), "PLA")
    assert b.axis == "y" and b.fits and not b.vertical
    c = advise_orientation(d_whistle, Bed(100, 100, 150), "RESIN")
    assert not c.fits and c.notes


def test_svg_has_labels_and_chart(d_whistle, tmp_path):
    p = export_svg(d_whistle, tmp_path / "w.svg")
    text = p.read_text(encoding="utf-8")
    for h in d_whistle.holes:
        assert f">{h.name} " in text
    assert "D5" in text and "<svg" in text and "116.0" in text


def test_pdf(d_whistle, tmp_path):
    pytest.importorskip("matplotlib")
    from resonant.cad import export_pdf

    p = export_pdf(d_whistle, tmp_path / "w.pdf")
    assert p.read_bytes().startswith(b"%PDF")


def test_3mf(d_whistle, tmp_path):
    p = export_3mf(d_whistle, tmp_path / "w.3mf")
    with zipfile.ZipFile(p) as z:
        assert "3D/3dmodel.model" in z.namelist()
        assert b'unit="millimeter"' in z.read("3D/3dmodel.model")


def test_step(d_whistle, tmp_path):
    pytest.importorskip("build123d")
    from resonant.cad import export_step

    p = export_step(d_whistle, tmp_path / "w.step")
    assert p.stat().st_size > 1000 and b"ISO-10303" in p.read_bytes()[:200]


def test_cli_export(tmp_path):
    proj = whistle_project()
    path = proj.save(tmp_path / "w.toml")
    out = tmp_path / "out"
    assert (
        main(["export", str(path), "--format", "stl", "--out", str(out), "--material", "PLA"]) == 0
    )
    assert list(out.glob("*.stl"))
    assert (
        main(
            ["export", str(path), "-f", "stl", "-o", str(out), "--bed", "220x220x200", "--segment"]
        )
        == 0
    )
    assert len(list(out.glob("*_part*.stl"))) == 2
    assert main(["export", str(path), "-f", "svg", "-o", str(out)]) == 0
    assert main(["export", str(path), "-f", "stl", "-o", str(out), "--segment"]) == 1


def test_default_whistle_has_no_hole_overlap():
    rep = check_mesh(build_solid(whistle("G")), whistle("G"))
    assert rep.ok


def test_plan_print_matches_segmentation(d_whistle):
    """The fast plan cuts where segment_instrument cuts, without building a mesh."""
    from resonant.cad import plan_print

    bed = Bed(220, 220, 250)
    plan = plan_print(d_whistle, bed, material="PLA")
    assert plan.vertical
    assert not plan.error
    assert plan.length_mm > 250
    pieces = segment_instrument(d_whistle, bed, material="PLA")
    assert [p.x_end for p in plan.pieces] == pytest.approx([p.x_end for p in pieces])
    assert all(p.print_length <= 250 for p in plan.pieces)
    assert plan.pieces[-1].holes == ("L1", "L2", "L3", "R1", "R2", "R3")
    one = plan_print(d_whistle, Bed(220, 220, 400), material="PLA")
    assert len(one.pieces) == 1
    assert one.pieces[0].print_length == pytest.approx(one.length_mm)
    tiny = plan_print(d_whistle, Bed(15, 15, 15))
    assert tiny.error
    assert tiny.pieces == ()


def test_check_design_agrees_with_check_mesh(d_whistle):
    from resonant.cad import check_design

    rep = check_design(d_whistle, material="PLA")
    mesh = check_mesh(build_solid(d_whistle, material="PLA"), d_whistle, material="PLA")
    assert rep.min_wall_mm == pytest.approx(mesh.min_wall_mm)
    assert rep.min_hole_spacing_mm == pytest.approx(mesh.min_hole_spacing_mm)
    assert rep.min_hole_spacing_between == mesh.min_hole_spacing_between
    assert rep.required_wall_mm == MATERIALS["PLA"].min_wall_mm
    assert rep.warnings == mesh.warnings
