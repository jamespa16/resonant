"""CAD generation and export (Phase 4).

Requires the ``cad`` extra (``uv sync --extra cad``): manifold3d, trimesh, build123d (STEP),
matplotlib (PDF). Heavy imports stay inside functions so ``import resonant.cad`` is cheap.

Conventions: the geometry model is in metres, **all meshes and exports are in millimetres**.
Mesh frame: the bore axis is +X with ``x = 0`` at the excitation plane (the head/mouthpiece is at
negative x, the foot at positive x); the "front" (azimuth 0) is +Y and azimuth increases towards
+Z.
"""

from __future__ import annotations

from resonant.cad.checks import DesignReport, MeshReport, check_design, check_mesh
from resonant.cad.drawing import export_pdf, export_svg, render_svg
from resonant.cad.export import export_3mf, export_step, export_stl
from resonant.cad.materials import MATERIALS, Material, get_material
from resonant.cad.mesh import BuildOptions, OuterStyle, build_bore_mesh, build_solid
from resonant.cad.mouthpiece import SOCKET_PRESETS, SocketSpec
from resonant.cad.segment import (
    Bed,
    JointSpec,
    OrientationAdvice,
    Piece,
    PlannedPiece,
    PrintPlan,
    advise_orientation,
    plan_print,
    segment_instrument,
)

__all__ = [
    "MATERIALS",
    "SOCKET_PRESETS",
    "Bed",
    "BuildOptions",
    "DesignReport",
    "JointSpec",
    "Material",
    "MeshReport",
    "OrientationAdvice",
    "OuterStyle",
    "Piece",
    "PlannedPiece",
    "PrintPlan",
    "SocketSpec",
    "advise_orientation",
    "build_bore_mesh",
    "build_solid",
    "check_design",
    "check_mesh",
    "export_3mf",
    "export_pdf",
    "export_step",
    "export_stl",
    "export_svg",
    "get_material",
    "plan_print",
    "render_svg",
    "segment_instrument",
]
