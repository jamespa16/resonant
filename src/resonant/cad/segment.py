"""Printer-bed segmentation, joints and orientation advice.

The instrument is split along its axis into pieces that fit the print bed. Cut planes avoid tone
holes (and their chimney bosses) by a keep-out margin and never fall in the mouthpiece head.

Joints (cut at axial position ``b``; the lower piece has the tenon, the upper piece the socket):

* ``"tenon"``: the lower piece extends ``length_mm`` past the cut as a thin tube (wall
  ``tenon_wall_mm``) around the bore; the upper piece has a matching annular socket larger by
  the radial ``clearance_mm`` (default: the material's ``joint_clearance_mm``).
* ``"oring"``: as ``"tenon"`` with an O-ring groove (rectangular, sized from the O-ring
  cross-section) around the middle of the tenon.

A local outer collar is added around each joint when the plain wall would be too thin.
**Threaded joints are not implemented** (a printed helical thread needs support-free profiles
tuned per printer); use a tenon with an O-ring, or glue / a PTFE tape wrap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from resonant.cad.materials import Material, get_material
from resonant.cad.mesh import (
    BuildOptions,
    Design,
    _mf,
    _revolve,
    build_manifold,
    plan_design,
    to_trimesh,
)
from resonant.geometry.excitation import AirJet, Fipple
from resonant.geometry.instrument import Instrument
from resonant.units import to_mm

if TYPE_CHECKING:
    import trimesh


@dataclass(frozen=True)
class Bed:
    """Printer build volume in mm."""

    x: float
    y: float
    z: float

    @classmethod
    def parse(cls, text: str) -> Bed:
        """Parse ``"220x220x250"``."""
        try:
            x, y, z = (float(v) for v in text.lower().replace(",", "x").split("x"))
        except ValueError:
            raise ValueError(f"bad bed size {text!r}; expected e.g. 220x220x250") from None
        return cls(x, y, z)

    def limits(self, vertical: bool) -> tuple[float, float]:
        """(axial limit, lateral limit) for an axis-symmetric part."""
        if vertical:
            return self.z, min(self.x, self.y)
        return max(self.x, self.y), min(min(self.x, self.y), self.z)


@dataclass(frozen=True)
class JointSpec:
    """Segmentation joint parameters (mm)."""

    kind: Literal["tenon", "oring"] = "tenon"
    length_mm: float = 15.0
    clearance_mm: float | None = None
    tenon_wall_mm: float = 1.5
    oring_cross_section_mm: float = 1.5
    keepout_mm: float = 3.0
    collar_mm: float = 4.0
    min_piece_mm: float = 20.0


@dataclass
class Piece:
    """One printable piece.

    Attributes:
        index: 0 = head end.
        mesh: the piece in the instrument frame (axis +X, mm), including its tenon.
        print_mesh: the piece oriented for printing (see :func:`segment_instrument`).
        x_start / x_end: axial range of the body portion the piece owns (the tenon extends
            ``joint.length_mm`` beyond ``x_end``).
        has_tenon / has_socket: joint ends.
    """

    index: int
    mesh: trimesh.Trimesh
    print_mesh: trimesh.Trimesh
    x_start: float
    x_end: float
    has_tenon: bool
    has_socket: bool


@dataclass(frozen=True)
class OrientationAdvice:
    """Result of :func:`advise_orientation`.

    Attributes:
        axis: bed axis the instrument axis should lie along: ``"z"`` (stand it up), ``"x"`` or
            ``"y"`` (lay it flat).
        vertical: ``axis == "z"``.
        fits: whether the unsegmented instrument fits the bed in that orientation.
        text: human-readable advice.
    """

    axis: str
    vertical: bool
    fits: bool
    text: str
    notes: list[str] = field(default_factory=list)


def body_length_mm(instrument: Instrument, **options: Any) -> float:
    d = plan_design(instrument, BuildOptions(**options))
    return d.length_mm


def _max_diameter(design: Design) -> float:
    """Widest outer diameter over the whole body (mm), including a flared bell or beads."""
    zs = np.linspace(design.z_head, design.z_end, 200)
    return 2.0 * max(design.outer_fn(float(z)) for z in zs)


def advise_orientation(
    instrument: Instrument,
    bed: Bed,
    material: str | Material | None = None,
    **options: Any,
) -> OrientationAdvice:
    """Recommend a print orientation.

    FDM: standing the bore vertical keeps the bore and holes round and avoids supporting the
    bore, so it is preferred when the part (or its segments) fit the bed height. Lying flat is
    the fallback; face the tone holes upwards and print with supports off the bore. Resin:
    tilt 30-45 degrees off vertical to reduce peel force and suction cups in the bore, and
    drain the bore.
    """
    mat = get_material(material) if material else None
    length = body_length_mm(instrument, **options)
    design = plan_design(instrument, BuildOptions(**options))
    diam = max(_max_diameter(design), 2.0 * to_mm(instrument.outer_radius()))
    notes: list[str] = []
    zl, zlat = bed.limits(True)
    hl, hlat = bed.limits(False)
    fits_v = length <= zl and diam <= zlat
    fits_h = length <= hl and diam <= hlat
    longer_x = bed.x >= bed.y
    h_axis = "x" if longer_x else "y"
    if fits_v:
        axis, fits = "z", True
        text = "Print standing up (bore vertical): round bore and holes, no bore supports."
    elif fits_h:
        axis, fits = h_axis, True
        text = (
            f"Does not fit vertically ({length:.0f} mm tall); print lying along {h_axis}, "
            "tone holes facing up, supports only where overhangs exceed ~45 degrees."
        )
    else:
        # needs segmentation; vertical for FDM roundness unless the bed is very short
        axis = "z" if zl >= 100.0 else h_axis
        fits = False
        text = f"Instrument ({length:.0f} mm long) exceeds the bed: segment it; pieces printed " + (
            "standing up." if axis == "z" else f"lying along {h_axis}, holes up."
        )
    if mat is not None and mat.process == "SLA":
        notes.append("Resin: tilt 30-45 degrees, add drain holes/vents for the bore, post-cure.")
    elif mat is not None:
        notes.append("FDM: use 0.12-0.2 mm layers, 3+ perimeters; the bore is smoothest vertical.")
    return OrientationAdvice(axis, axis == "z", fits, text, notes)


def _forbidden(design: Design, joint: JointSpec, clearance: float) -> list[tuple[float, float]]:
    """Intervals of cut positions that are not allowed."""
    fwd = joint.length_mm + clearance + joint.collar_mm
    back = joint.collar_mm
    m = joint.keepout_mm
    out = [(-1e9, _head_free(design) + m + back)]
    for h in design.holes:
        out.append((h.x - h.reach - m - fwd, h.x + h.reach + m + back))
    return out


def _head_free(design: Design) -> float:
    """Axial coordinate up to which the head features extend (no cuts before this)."""
    ex = design.instrument.excitation
    if isinstance(ex, Fipple):
        wl = to_mm(ex.window_length)
        edge = design.outer_fn(0.0)
        return wl / 2.0 + (edge + 2.0) / math.tan(ex.labium_angle)
    if isinstance(ex, AirJet):
        return to_mm(ex.hole_length) / 2.0 + 3.0
    return 0.0


def plan_cuts(
    design: Design, bed: Bed, vertical: bool, joint: JointSpec, clearance: float
) -> list[float]:
    """Choose cut positions (mm along the axis); empty if the body fits as one piece."""
    axial, lateral = bed.limits(vertical)
    axial -= 1.0
    max_diam = _max_diameter(design)
    if max_diam > lateral:
        raise ValueError(
            f"body diameter {max_diam:.1f} mm exceeds the bed's lateral limit {lateral:.1f} mm"
        )
    forb = _forbidden(design, joint, clearance)
    j = joint.length_mm
    cuts: list[float] = []
    a = design.z_head
    while design.z_end - a > axial:
        n_rem = math.ceil((design.z_end - a) / (axial - j))
        ideal = a + (design.z_end - a) / n_rem
        bmax = min(a + axial - j, design.z_end - joint.min_piece_mm)
        b = min(ideal, bmax)
        found = None
        while b >= a + joint.min_piece_mm:
            if not any(lo < b < hi for lo, hi in forb):
                found = b
                break
            b -= 0.25
        if found is None:
            raise ValueError(
                "no cut position avoids the tone holes within the bed length "
                f"(piece starting at {a:.1f} mm); use a larger bed, a shorter joint or a "
                "different orientation"
            )
        cuts.append(found)
        a = found
    return cuts


@dataclass(frozen=True)
class PlannedPiece:
    """One piece of a :class:`PrintPlan` (mm along the body axis, ``x = 0`` at the window)."""

    index: int
    x_start: float
    x_end: float
    print_length: float  # height when standing (body portion plus its tenon)
    holes: tuple[str, ...]


@dataclass(frozen=True)
class PrintPlan:
    """Where the body would be cut and how the pieces stand, without building any mesh.

    Attributes:
        length_mm: whole body length (head included).
        diameter_mm: largest outer diameter.
        vertical: pieces print standing up.
        axis: bed axis along the instrument axis (``"z"`` when standing).
        axial_limit_mm: bed limit along that axis.
        pieces: head to foot; one piece when no cut is needed.
        advice: :class:`OrientationAdvice` for the unsegmented body.
        error: why no plan was found (``pieces`` is then empty).
    """

    length_mm: float
    diameter_mm: float
    vertical: bool
    axis: str
    axial_limit_mm: float
    pieces: tuple[PlannedPiece, ...]
    advice: OrientationAdvice
    error: str = ""


def plan_print(
    instrument: Instrument,
    bed: Bed,
    *,
    orientation: Literal["vertical", "horizontal", "auto"] = "auto",
    joint: JointSpec | None = None,
    **options: Any,
) -> PrintPlan:
    """The cut plan :func:`segment_instrument` would use, in milliseconds instead of seconds."""
    joint = joint or JointSpec()
    opts = BuildOptions(**options)
    mat = opts.resolved_material()
    clearance = (
        joint.clearance_mm
        if joint.clearance_mm is not None
        else (mat.joint_clearance_mm if mat else 0.2)
    )
    advice = advise_orientation(instrument, bed, **options)
    vertical = advice.vertical if orientation == "auto" else orientation == "vertical"
    axis = "z" if vertical else ("x" if bed.x >= bed.y else "y")
    if orientation == "auto" and not vertical:
        axis = advice.axis
    design = plan_design(instrument, opts)
    diam = 2.0 * max(
        design.outer_fn(float(z)) for z in np.linspace(design.z_head, design.z_end, 200)
    )
    axial = bed.limits(vertical)[0]
    try:
        cuts = plan_cuts(design, bed, vertical, joint, clearance)
    except ValueError as exc:
        return PrintPlan(design.length_mm, diam, vertical, axis, axial, (), advice, str(exc))
    bounds = [design.z_head, *cuts, design.z_end]
    pieces = []
    for i in range(len(bounds) - 1):
        za, zb = bounds[i], bounds[i + 1]
        last = i == len(bounds) - 2
        names = tuple(h.name for h in design.holes if za <= h.x < zb)
        pieces.append(
            PlannedPiece(i, za, zb, (zb - za) + (0.0 if last else joint.length_mm), names)
        )
    return PrintPlan(design.length_mm, diam, vertical, axis, axial, tuple(pieces), advice)


def segment_instrument(
    instrument: Instrument,
    bed: Bed,
    *,
    orientation: Literal["vertical", "horizontal", "auto"] = "auto",
    joint: JointSpec | None = None,
    **options: Any,
) -> list[Piece]:
    """Split the instrument into printable pieces that fit ``bed``.

    Args:
        instrument: geometry (m).
        bed: build volume (mm).
        orientation: ``"vertical"`` (axis along bed z), ``"horizontal"`` or ``"auto"`` (see
            :func:`advise_orientation`).
        joint: joint parameters (default: tenon, 15 mm).
        **options: :class:`BuildOptions` fields (``material``, ``outer_style``, ...).

    Returns:
        Pieces from the head to the foot. If the body fits the bed there is one piece without
        joints. ``Piece.print_mesh`` is oriented for the chosen orientation: vertical pieces
        stand with the socket (or the mouth end) on the bed at z = 0; horizontal pieces lie along
        the longer bed axis with their tone holes facing up, centred on x/y = 0 with min z = 0.
    """
    joint = joint or JointSpec()
    opts = BuildOptions(**options)
    mat = opts.resolved_material()
    clearance = (
        joint.clearance_mm
        if joint.clearance_mm is not None
        else (mat.joint_clearance_mm if mat else 0.2)
    )
    advice = advise_orientation(instrument, bed, **options)
    if orientation == "auto":
        vertical = advice.vertical
        horiz_axis = "x" if bed.x >= bed.y else "y"
        if not advice.fits and advice.axis != "z":
            horiz_axis = advice.axis
    else:
        vertical = orientation == "vertical"
        horiz_axis = "x" if bed.x >= bed.y else "y"
    design0 = plan_design(instrument, opts)
    cuts = plan_cuts(design0, bed, vertical, joint, clearance)

    # joint geometry (mm)
    j = joint.length_mm
    groove_depth = 0.7 * joint.oring_cross_section_mm
    t_t = (
        joint.tenon_wall_mm
        if joint.kind == "tenon"
        else max(joint.tenon_wall_mm, groove_depth + 1.0)
    )
    min_wall = mat.min_wall_mm if mat else 1.2
    joints: list[dict[str, float]] = []
    collars = list(opts.collars)
    for b in cuts:
        zs = np.linspace(b, b + j + clearance, 12)
        rb = max(design0.bore_r(float(z)) for z in zs)
        r_t = rb + t_t
        r_s = r_t + clearance
        r_col = max(max(design0.outer_fn(float(z)) for z in zs), r_s + min_wall)
        collars.append((b - joint.collar_mm, b + j + clearance + joint.collar_mm, r_col))
        joints.append({"b": b, "r_t": r_t, "r_s": r_s, "r_big": r_col + 2.0})
    design = plan_design(instrument, replace(opts, collars=tuple(collars)))
    full = build_manifold(design)
    mf = _mf()

    bounds = [design.z_head, *cuts, design.z_end]
    pieces: list[Piece] = []
    for i in range(len(bounds) - 1):
        za, zb = bounds[i], bounds[i + 1]
        last = i == len(bounds) - 2
        z_hi = zb if last else zb + j
        slab = mf.Manifold.cube((200.0, 200.0, z_hi - za + (0.0)), False).translate(
            (-100.0, -100.0, za)
        )
        if za == design.z_head:
            slab = mf.Manifold.cube((200.0, 200.0, z_hi - za + 5.0), False).translate(
                (-100.0, -100.0, za - 5.0)
            )
        piece = full ^ slab
        if not last:
            jt = joints[i]
            ring = _revolve(
                [
                    (jt["r_t"], zb),
                    (jt["r_big"], zb),
                    (jt["r_big"], zb + j + 1.0),
                    (jt["r_t"], zb + j + 1.0),
                ],
                opts.segments,
            )
            piece = piece - ring
            if joint.kind == "oring":
                w = 1.3 * joint.oring_cross_section_mm
                zc = zb + j / 2.0
                groove = _revolve(
                    [
                        (jt["r_t"] - groove_depth, zc - w / 2),
                        (jt["r_t"] + 1.0, zc - w / 2),
                        (jt["r_t"] + 1.0, zc + w / 2),
                        (jt["r_t"] - groove_depth, zc + w / 2),
                    ],
                    opts.segments,
                )
                piece = piece - groove
        if i > 0:
            jt = joints[i - 1]
            sock = _revolve(
                [
                    (0.0, za - 1.0),
                    (jt["r_s"], za - 1.0),
                    (jt["r_s"], za + j + clearance),
                    (0.0, za + j + clearance),
                ],
                opts.segments,
            )
            piece = piece - sock
        mesh = to_trimesh(piece)
        phs = [h for h in design.holes if za <= h.x < zb]
        pieces.append(
            Piece(
                index=i,
                mesh=mesh,
                print_mesh=_orient(mesh, vertical, horiz_axis, phs, socket_down=i > 0),
                x_start=za,
                x_end=zb,
                has_tenon=not last,
                has_socket=i > 0,
            )
        )
    return pieces


def _orient(
    mesh: trimesh.Trimesh,
    vertical: bool,
    horiz_axis: str,
    holes: list[Any],
    socket_down: bool,
) -> trimesh.Trimesh:
    out = mesh.copy()
    v = np.asarray(out.vertices, dtype=float)
    if vertical:
        # (x, y, z) -> (y, z, x): axis x becomes bed z (rotation, handedness preserved)
        v = v[:, [1, 2, 0]]
    else:
        if holes:
            az = math.atan2(
                sum(math.sin(h.azimuth) for h in holes), sum(math.cos(h.azimuth) for h in holes)
            )
            th = math.pi / 2.0 - az
            c, s = math.cos(th), math.sin(th)
            y, z = v[:, 1].copy(), v[:, 2].copy()
            v[:, 1] = c * y - s * z
            v[:, 2] = s * y + c * z
        if horiz_axis == "y":
            v = np.column_stack([-v[:, 1], v[:, 0], v[:, 2]])
    out.vertices = v
    lo, hi = out.bounds
    shift = np.array([-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2]])
    out.apply_translation(shift)
    return out
