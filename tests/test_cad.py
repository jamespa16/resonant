from __future__ import annotations

import math
import zipfile

import numpy as np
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
from resonant.cad.mesh import fipple_head, plan_design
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
    # the body is 9.25 mm in radius; the head is thickened to roof over the windway
    design = plan_design(d_whistle)
    assert design.outer_fn(100.0) == pytest.approx(9.25, abs=0.05)
    assert hi[1] == pytest.approx(design.head_radius, abs=0.05) and design.head_radius > 9.25


def _section_segments(mesh, normal, origin):
    import trimesh

    return trimesh.intersections.mesh_plane(mesh, plane_normal=normal, plane_origin=origin)


def _crossings(segs, x):
    """Y values where 2-D section segments (columns 0, 1) cross the line ``X = x``."""
    out = []
    for (x0, y0, _), (x1, y1, _) in segs:
        if min(x0, x1) <= x < max(x0, x1):
            out.append(y0 + (x - x0) * (y1 - y0) / (x1 - x0))
    return out


def test_fipple_head_is_voiced(d_whistle):
    """Sharp labium, window open into the bore over its full width, roof over the windway."""
    import numpy as np

    from resonant.cad.mesh import LABIUM_UNDERCUT_ANGLE
    from resonant.geometry.voicing import windway_roof

    ex = d_whistle.excitation
    r0 = d_whistle.bore.radius(0.0) * 1e3
    wl, ww, h = ex.window_length * 1e3, ex.window_width * 1e3, ex.windway_height * 1e3
    mesh = build_solid(d_whistle)
    u_edge = r0 + 0.6 + h / 2.0
    # Axial mid-plane (front = +Y): just downstream of the edge the labium is thinner than the
    # wedge of the two bevels allows, i.e. there is no blunt step under the edge.
    dz = 0.3
    ys = [
        y
        for y in _crossings(_section_segments(mesh, (0, 0, 1), (0, 0, 0)), wl / 2 + dz)
        if r0 - 1.0 < y < u_edge + 2.0
    ]
    assert len(ys) == 2
    thickness = max(ys) - min(ys)
    wedge = dz * (math.tan(ex.labium_angle) + math.tan(LABIUM_UNDERCUT_ANGLE))
    assert thickness == pytest.approx(wedge, abs=0.05)
    # Cross-section through the window centre: the opening at the bore spans the full width.
    segs = _section_segments(mesh, (1, 0, 0), (0, 0, 0))
    inner = [s for s in segs if np.all(np.abs(s[:, 2]) < ww / 2 + 1e-3) and np.all(s[:, 1] > 0)]
    assert not any(np.all(np.abs(s[:, 1] - (r0 - 0.5)) < 1e-6) for s in inner)
    # The windway has at least the minimum wall over it.
    design = plan_design(d_whistle)
    roof = windway_roof(r0 * 1e-3, design.head_radius * 1e-3, ex.windway_height, ex.windway_width)
    assert roof * 1e3 >= BuildOptions().min_wall_mm - 1e-6
    assert check_mesh(mesh, d_whistle).printable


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


def test_beak_mouthpiece(d_whistle):
    """The default fipple head narrows to a recorder-style beak; ``cylinder`` keeps it round."""
    beak = build_solid(d_whistle)
    plain = build_solid(d_whistle, mouthpiece="cylinder")
    assert beak.is_watertight and check_mesh(beak, d_whistle).ok
    assert beak.volume < plain.volume

    def lip_extent(mesh):
        import trimesh

        segs = trimesh.intersections.mesh_plane(
            mesh, plane_normal=(1, 0, 0), plane_origin=(mesh.bounds[0][0] + 0.5, 0, 0)
        )
        pts = segs.reshape(-1, 3)
        return pts[:, 1].min(), pts[:, 1].max(), np.ptp(pts[:, 2])

    lo_b, hi_b, width_b = lip_extent(beak)
    lo_p, hi_p, width_p = lip_extent(plain)
    # the back is cut away far more than the front, and the lip is narrower
    assert lo_b - lo_p > 8.0 and 0.0 <= hi_p - hi_b < lo_b - lo_p
    assert width_b < width_p - 4.0
    # the body beyond the beak is untouched
    design = plan_design(d_whistle)
    assert beak.bounds[1][1] == pytest.approx(design.head_radius, abs=0.05)


def test_drawing_shows_fipple_head(d_whistle):
    """The side section follows the beak and cuts in the windway and window."""
    from resonant.cad.drawing import build_drawing

    def outline(**opts):
        dr = build_drawing(d_whistle, BuildOptions(**opts))
        polys = [it for it in dr.items if it[0] == "poly"]
        return dr, polys[0][1]

    dr, body = outline()
    _, plain = outline(mouthpiece="cylinder")
    n = len(body) // 2
    # top/bottom outline at the mouth end vs. along the body (y grows downwards)
    gap_lip = body[-1][1] - body[0][1]
    gap_mid = body[-n // 2][1] - body[n // 2][1]
    plain_lip = plain[-1][1] - plain[0][1]
    assert gap_lip < 0.6 * gap_mid
    # the plain head is full height (thicker than the body here: it roofs the windway)
    assert plain_lip >= gap_mid
    # windway and window are drawn as white cut-outs
    assert sum(1 for it in dr.items if it[0] == "poly" and it[2] == "#ffffff") >= 4


def test_body_flares_with_the_bell():
    from resonant.geometry import Body, Cone

    inst = Instrument(
        bore=Bore(
            segments=[
                Cylinder(length=mm(150), radius=mm(5)),
                Cone(length=mm(50), r_in=mm(5), r_out=mm(10)),
            ]
        ),
        holes=[
            ToneHole(position=mm(100), diameter=mm(5)),
            ToneHole(position=mm(170), diameter=mm(5)),
        ],
        body=Body(outer_radius=mm(8), follow_bore=True),
    )
    d = plan_design(inst)
    assert d.outer_fn(50.0) == pytest.approx(8.0)
    assert d.outer_fn(200.0) == pytest.approx(13.0)
    assert d.outer_fn(185.0) == pytest.approx(8.5 + 3.0)
    assert any("bell" in n for n in d.notes)
    hole = d.holes[1]
    assert hole.outer_r == pytest.approx(10.0) and not hole.has_boss  # chimney = local wall
    rep = check_mesh(build_solid(inst), inst)
    assert rep.n_bodies == 1 and "watertight=True" in rep.summary()
    assert rep.min_wall_mm is not None and rep.min_wall_mm > 2.9
    beads = plan_design(inst, BuildOptions(outer_style=OuterStyle(kind="beads")))
    assert beads.outer_fn(199.0) == pytest.approx(13.0 + 0.8)  # foot bead sits on the bell


def test_orientation_uses_flared_foot_diameter():
    """The bed-fit check sees the bell that ``follow_bore`` flares out, not just the body."""
    from resonant.geometry import Body, Cone

    inst = Instrument(
        bore=Bore(
            segments=[
                Cylinder(length=mm(150), radius=mm(5)),
                Cone(length=mm(50), r_in=mm(5), r_out=mm(19)),
            ]
        ),
        body=Body(outer_radius=mm(8), follow_bore=True),
    )
    d = plan_design(inst)
    assert 2.0 * d.outer_fn(d.z_end) > 40.0
    # 200 mm tall fits a 100 mm lateral limit only for the plain body, not the 44+ mm bell...
    a = advise_orientation(inst, Bed(40, 40, 400), "PLA")
    assert not a.vertical or not a.fits
    assert advise_orientation(inst, Bed(60, 60, 400), "PLA").vertical


def test_head_beads_survive_the_beak(d_whistle):
    """With a beak, the head beads move past it so they are not trimmed away."""
    style = OuterStyle(kind="beads", bead_width_mm=1.5, bead_height_mm=0.8)
    opts = BuildOptions(outer_style=style, beak_length_mm=10.0)
    d = plan_design(d_whistle, opts)
    head = fipple_head(d)
    assert head is not None and head.beak is not None
    assert d.head_bead_z is not None and d.head_bead_z >= head.beak.z1 - 1e-9
    assert d.outer_fn(d.head_bead_z + 0.5) == pytest.approx(d.head_radius + 0.8)
    plain = build_solid(d_whistle, beak_length_mm=10.0)
    beaded = build_solid(d_whistle, outer_style=style, beak_length_mm=10.0)
    assert beaded.is_watertight and beaded.volume > plain.volume
    # the bead ring is really in the mesh (head region z < 0, wider than the plain head)
    v = beaded.vertices
    r = np.hypot(v[:, 0], v[:, 1])
    assert np.any((v[:, 2] < 0.0) & (r > d.head_radius + 0.7))


def test_head_beads_dropped_with_note_when_no_room(d_whistle):
    """A long beak leaves no room before the window: the beads are dropped, with a note."""
    d = plan_design(d_whistle, BuildOptions(outer_style=OuterStyle(kind="beads")))
    assert d.head_bead_z is None
    assert any("head beads omitted" in n for n in d.notes)
