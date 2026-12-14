"""File export: STL, 3MF (own minimal writer, no lxml needed) and STEP (build123d).

All mesh formats are in millimetres. STEP is a **simplified subset**: the outer body profile
(including taper/bead/collar steps), the bore (and reed socket / stopper cavity), tone holes with
undercut cones and chimney bosses. It does **not** include the fipple windway/window/labium
(the fipple head is closed - add the duct in your CAD tool using the dimensions on the drawing),
the air-jet embouchure hole and riser, or segmentation joints.
"""

from __future__ import annotations

import itertools
import math
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from resonant.cad.mesh import BuildOptions, Design, _outer_polyline, build_solid, plan_design
from resonant.geometry.instrument import Instrument

if TYPE_CHECKING:
    import trimesh


def export_stl(instrument: Instrument, path: str | Path, **options: Any) -> Path:
    """Build the solid and write a binary STL (mm). Returns the written path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    build_solid(instrument, **options).export(p, file_type="stl")
    return p


def write_3mf(
    meshes: Sequence[trimesh.Trimesh], path: str | Path, names: Sequence[str] = ()
) -> Path:
    """Write meshes (mm) as objects of one 3MF file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    objs: list[str] = []
    items: list[str] = []
    for i, m in enumerate(meshes, start=1):
        name = names[i - 1] if i - 1 < len(names) else f"part{i}"
        v = "".join(f'<vertex x="{x:.5f}" y="{y:.5f}" z="{z:.5f}"/>' for x, y, z in m.vertices)
        t = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in m.faces)
        objs.append(
            f'<object id="{i}" type="model" name="{name}"><mesh><vertices>{v}</vertices>'
            f"<triangles>{t}</triangles></mesh></object>"
        )
        items.append(f'<item objectid="{i}"/>')
    model = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f"<resources>{''.join(objs)}</resources><build>{''.join(items)}</build></model>"
    )
    ctypes = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" '
        'ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'
    )
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ctypes)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)
    return p


def export_3mf(instrument: Instrument, path: str | Path, **options: Any) -> Path:
    """Build the solid and write a 3MF file (mm). Returns the written path."""
    return write_3mf([build_solid(instrument, **options)], path, [instrument.name])


def export_step(instrument: Instrument, path: str | Path, **options: Any) -> Path:
    """Write a simplified STEP model via build123d (see the module docstring for the subset)."""
    opts = options.pop("options", None) or BuildOptions()
    if options:
        from dataclasses import replace

        opts = replace(opts, **options)
    design = plan_design(instrument, opts)
    shape = build_step_shape(design)
    from build123d import export_step as _export_step

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    _export_step(shape, str(p))
    return p


def build_step_shape(design: Design) -> Any:
    """Construct the build123d solid (axis +X, front +Y, azimuth towards +Z; mm)."""
    from build123d import Plane, Solid

    def plane(x: float) -> Any:
        return Plane(origin=(x, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0))

    def cone(z0: float, z1: float, r0: float, r1: float) -> Any:
        if abs(r0 - r1) < 1e-9:
            return Solid.make_cylinder(r0, z1 - z0, plane(z0))
        return Solid.make_cone(r0, r1, z1 - z0, plane(z0))

    outer = None
    pts = _outer_polyline(design)
    for (za, ra), (zb, rb) in zip(pts[::2], pts[1::2], strict=True):
        c = cone(za, zb, ra, rb)
        outer = c if outer is None else outer + c

    void_parts: list[Any] = []
    vh = design.void_head
    if design.kind in ("single_reed", "double_reed"):
        void_parts.append(cone(vh[0][0], vh[1][0], vh[0][1], vh[0][1]))
        void_parts.append(cone(vh[1][0] - 0.01, 0.0, vh[-1][1], vh[-1][1]))
    else:
        void_parts.append(cone(vh[0][0], 0.0, vh[0][1], vh[0][1]))
    bp = design.bore_points
    for (za, ra), (zb, rb) in itertools.pairwise(bp):
        if zb - za > 1e-9:
            void_parts.append(cone(za, zb, ra, rb))
    void_parts.append(cone(design.z_end - 0.01, design.z_end + 1.0, bp[-1][1], bp[-1][1]))

    for h in design.holes:
        if h.has_boss:
            origin, d = _hole_axis(h)
            outer = outer + Solid.make_cylinder(h.boss_radius, h.chimney, _plane(origin, d))
    result = outer
    for v in void_parts:
        result = result - v
    for h in design.holes:
        origin, d = _hole_axis(h)
        e = 0.5 * h.bore_r
        o0 = origin - d * e
        cut_len = max(h.chimney, h.wall_len) + 2.0 + h.radius * abs(math.tan(h.tilt))
        inner = Solid.make_cylinder(h.inner_radius, e, _plane(o0, d))
        flen = max(h.chimney, 0.5)
        flare = (
            Solid.make_cylinder(h.radius, flen, _plane(origin, d))
            if abs(h.inner_radius - h.radius) < 1e-9
            else Solid.make_cone(h.inner_radius, h.radius, flen, _plane(origin, d))
        )
        tail = Solid.make_cylinder(
            h.radius, cut_len - max(h.chimney, 0.5), _plane(origin + d * max(h.chimney, 0.5), d)
        )
        result = result - inner - flare - tail
    return result


def _hole_axis(h: Any) -> tuple[np.ndarray, np.ndarray]:
    d = np.array(
        [
            math.sin(h.tilt),
            math.cos(h.azimuth) * math.cos(h.tilt),
            math.sin(h.azimuth) * math.cos(h.tilt),
        ]
    )
    origin = np.array([h.x, h.bore_r * math.cos(h.azimuth), h.bore_r * math.sin(h.azimuth)])
    return origin, d


def _plane(origin: np.ndarray, d: np.ndarray) -> Any:
    from build123d import Plane

    ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    xd = np.cross(ref, d)
    xd /= np.linalg.norm(xd)
    return Plane(
        origin=tuple(float(v) for v in origin),
        x_dir=tuple(float(v) for v in xd),
        z_dir=tuple(float(v) for v in d),
    )
