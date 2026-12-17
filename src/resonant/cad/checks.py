"""Mesh checks: watertightness, volume sign, wall thickness, hole spacing, feature size."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from resonant.cad.materials import Material, get_material
from resonant.cad.mesh import BuildOptions, Design, plan_design
from resonant.geometry.excitation import AirJet, Fipple
from resonant.geometry.instrument import Instrument
from resonant.geometry.voicing import fipple_warnings
from resonant.units import to_mm

if TYPE_CHECKING:
    import trimesh


@dataclass
class MeshReport:
    """Structured result of :func:`check_mesh` (lengths in mm).

    ``issues`` are hard failures (the mesh is not a valid solid); ``warnings`` are
    printability concerns relative to the material limits. ``ok`` means no issues.
    """

    watertight: bool
    winding_consistent: bool
    volume_mm3: float
    volume_positive: bool
    n_vertices: int
    n_faces: int
    n_bodies: int | None
    bbox_mm: tuple[float, float, float]
    min_wall_mm: float | None = None
    min_wall_at_mm: float | None = None
    min_hole_spacing_mm: float | None = None
    min_hole_spacing_between: tuple[str, str] | None = None
    min_feature_mm: float | None = None
    min_feature_name: str | None = None
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def printable(self) -> bool:
        return self.ok and not self.warnings

    def summary(self) -> str:
        lines = [
            f"watertight={self.watertight} winding_consistent={self.winding_consistent} "
            f"volume={self.volume_mm3:.0f} mm^3 bodies={self.n_bodies}",
            f"faces={self.n_faces} bbox={self.bbox_mm[0]:.1f} x {self.bbox_mm[1]:.1f} x "
            f"{self.bbox_mm[2]:.1f} mm",
        ]
        if self.min_wall_mm is not None:
            lines.append(f"min wall {self.min_wall_mm:.2f} mm at x={self.min_wall_at_mm:.1f} mm")
        if self.min_hole_spacing_mm is not None:
            a, b = self.min_hole_spacing_between or ("?", "?")
            lines.append(f"min hole-to-hole web {self.min_hole_spacing_mm:.2f} mm ({a}-{b})")
        if self.min_feature_mm is not None:
            lines.append(f"min feature {self.min_feature_mm:.2f} mm ({self.min_feature_name})")
        lines += [f"ISSUE: {m}" for m in self.issues] + [f"warning: {m}" for m in self.warnings]
        return "\n".join(lines)


def _wall_profile(design: Design) -> tuple[float, float]:
    """(min wall, position) from the radial profile (bore -> outer), main bore and head cavity."""
    zs = np.linspace(design.z_head + 1e-3, design.z_end - 1e-3, 600)
    best, at = math.inf, 0.0
    for z in zs:
        r = design.cavity_r(float(z))
        if r is None:
            continue
        w = design.outer_fn(float(z)) - r
        if w < best:
            best, at = w, float(z)
    return best, at


@dataclass
class DesignReport:
    """Printability of the resolved geometry alone (no mesh needed; lengths in mm).

    Attributes:
        min_wall_mm / min_wall_at_mm: thinnest wall (outer minus cavity radius) and where.
        min_hole_spacing_mm / min_hole_spacing_between: thinnest web between adjacent hole rims.
        min_feature_mm / min_feature_name: smallest hole, windway or embouchure dimension.
        required_wall_mm / required_feature_mm: the material's limits used for the warnings.
        warnings: limits that are not met.
    """

    min_wall_mm: float
    min_wall_at_mm: float
    min_hole_spacing_mm: float | None
    min_hole_spacing_between: tuple[str, str] | None
    min_feature_mm: float | None
    min_feature_name: str | None
    required_wall_mm: float
    required_feature_mm: float
    warnings: list[str] = field(default_factory=list)


def check_design(
    instrument: Instrument,
    *,
    material: str | Material | None = None,
    options: BuildOptions | None = None,
    design: Design | None = None,
) -> DesignReport:
    """Wall thickness, hole webs and feature sizes of the planned solid (fast: no mesh)."""
    mat = get_material(material) if material else None
    d = design or plan_design(instrument, options or BuildOptions(material=material))
    min_wall_mm, min_wall_at = _wall_profile(d)
    spacing: float | None = None
    between: tuple[str, str] | None = None
    pts = []
    for h in d.holes:
        pts.append(
            (h, np.array([h.x, h.outer_r * math.cos(h.azimuth), h.outer_r * math.sin(h.azimuth)]))
        )
    for (ha, pa), (hb, pb) in itertools.pairwise(pts):
        gap = float(np.linalg.norm(pa - pb)) - ha.radius - hb.radius
        if spacing is None or gap < spacing:
            spacing, between = gap, (ha.name, hb.name)

    feats: list[tuple[str, float]] = [(f"hole {h.name} diameter", 2 * h.radius) for h in d.holes]
    ex = instrument.excitation
    if isinstance(ex, Fipple):
        feats += [
            ("windway height", to_mm(ex.windway_height)),
            ("window length", to_mm(ex.window_length)),
        ]
    if isinstance(ex, AirJet):
        feats.append(("embouchure width", to_mm(ex.hole_width)))
    feat_name, feat = min(feats, key=lambda t: t[1]) if feats else (None, None)

    min_wall = mat.min_wall_mm if mat else 0.8
    min_feat = mat.min_feature_mm if mat else 0.4
    rep = DesignReport(
        min_wall_mm, min_wall_at, spacing, between, feat, feat_name, min_wall, min_feat
    )
    if min_wall_mm < min_wall:
        rep.warnings.append(f"wall {min_wall_mm:.2f} mm is below the {min_wall:.2f} mm minimum")
    if spacing is not None and spacing < min_wall:
        rep.warnings.append(f"web between holes {between} is {spacing:.2f} mm")
    if feat is not None and feat < min_feat:
        rep.warnings.append(
            f"{feat_name} = {feat:.2f} mm is below the {min_feat:.2f} mm minimum feature size"
        )
    if isinstance(ex, Fipple) and instrument.family != "ocarina":
        rep.warnings += [
            f"fipple: {msg}"
            for msg in fipple_warnings(
                ex, d.bore_points[0][1] * 1e-3, d.head_radius * 1e-3, min_roof=min_wall * 1e-3
            )
        ]
    return rep


def check_mesh(
    mesh: trimesh.Trimesh,
    instrument: Instrument | None = None,
    *,
    material: str | Material | None = None,
    options: BuildOptions | None = None,
    design: Design | None = None,
) -> MeshReport:
    """Check a mesh (and, if the instrument is given, its wall thickness and features).

    Wall thickness is measured on the resolved radial profile (outer minus bore, sampled every
    ~0.5 mm), not by ray casting the mesh, so it ignores local effects of chimney bosses and
    undercuts. Hole-to-hole web thickness is the 3-D surface distance between hole rims.
    """
    mat = get_material(material) if material else None
    watertight = bool(mesh.is_watertight)
    winding = bool(mesh.is_winding_consistent)
    vol = float(mesh.volume) if watertight else float(abs(mesh.volume))
    n_bodies: int | None
    try:
        n_bodies = int(mesh.body_count)
    except Exception:
        n_bodies = None
    ext = mesh.extents
    rep = MeshReport(
        watertight=watertight,
        winding_consistent=winding,
        volume_mm3=vol,
        volume_positive=bool(mesh.volume > 0.0),
        n_vertices=len(mesh.vertices),
        n_faces=len(mesh.faces),
        n_bodies=n_bodies,
        bbox_mm=(float(ext[0]), float(ext[1]), float(ext[2])),
    )
    if not watertight:
        rep.issues.append("mesh is not watertight")
    if not winding:
        rep.issues.append("face winding is inconsistent (not a manifold solid)")
    if not rep.volume_positive:
        rep.issues.append("volume is not positive (inverted normals?)")
    if instrument is None:
        return rep
    dr = check_design(
        instrument,
        material=mat,
        design=design or plan_design(instrument, options or BuildOptions(material=material)),
    )
    rep.min_wall_mm, rep.min_wall_at_mm = dr.min_wall_mm, dr.min_wall_at_mm
    rep.min_hole_spacing_mm = dr.min_hole_spacing_mm
    rep.min_hole_spacing_between = dr.min_hole_spacing_between
    rep.min_feature_mm, rep.min_feature_name = dr.min_feature_mm, dr.min_feature_name
    rep.warnings += dr.warnings
    return rep
