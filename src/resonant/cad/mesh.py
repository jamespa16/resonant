"""Mesh generation: revolved bore and body, tone-hole booleans, mouthpiece interfaces.

Pipeline (manifold3d for the booleans, trimesh for the result):

1. :func:`plan_design` resolves everything geometric in mm into a :class:`Design` (bore profile,
   outer profile, head layout, hole list) - no mesh kernel needed. Checks, drawings and the STEP
   export reuse it.
2. :func:`build_manifold` revolves the outer profile, unions chimney bosses, subtracts the bore
   (+ head cavities) and the tone holes.
3. :func:`build_solid` converts to a ``trimesh.Trimesh`` in the instrument frame (see
   :mod:`resonant.cad`).

Internally the kernel works with the axis along +Z ("local frame": X = front, Y = side,
Z = axial) and the vertices are permuted ``(x, y, z) -> (z, x, y)`` at the end (a rotation, so
orientation is preserved).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from resonant.cad.materials import Material, get_material
from resonant.cad.mouthpiece import SocketSpec, resolve_socket
from resonant.geometry.excitation import AirJet, DoubleReed, Fipple, SingleReed
from resonant.geometry.instrument import Instrument
from resonant.geometry.voicing import (
    WINDWAY_FLOOR_CLEARANCE,
    WINDWAY_INLET_FLARE,
    windway_roof,
)
from resonant.units import to_mm

if TYPE_CHECKING:
    import trimesh

Manifold = Any

#: Bevel of the labium's underside (rad, from the bore axis); the edge's included angle is this
#: plus ``Fipple.labium_angle``.
LABIUM_UNDERCUT_ANGLE = 0.45


@dataclass(frozen=True)
class OuterStyle:
    """Outer body profile.

    Attributes:
        With ``body.follow_bore`` every style also keeps the surface at least
        ``body.wall_thickness`` outside the (nominal) bore, so the body flares with a bell.

        kind: ``"cylinder"`` (constant ``body.outer_radius``), ``"taper"`` (radius falls linearly
            from the head to ``taper_ratio`` x that at the foot, never thinner than the bore plus
            ``min_wall_mm``) or ``"beads"`` (cylinder plus decorative rings at both ends).
        taper_ratio: foot/head outer radius ratio for ``"taper"``.
        bead_height_mm: radial height of beads.
        bead_width_mm: axial width of each bead.
    """

    kind: Literal["cylinder", "taper", "beads"] = "cylinder"
    taper_ratio: float = 0.85
    bead_height_mm: float = 0.8
    bead_width_mm: float = 3.0


@dataclass(frozen=True)
class BuildOptions:
    """Options for :func:`build_solid` (all lengths mm).

    Attributes:
        segments: facets around the bore/body circle.
        hole_segments: facets around each tone hole.
        outer_style: see :class:`OuterStyle`.
        material: print material (name or :class:`Material`); enables hole / bore shrink
            compensation (holes enlarged by ``material.hole_offset_mm(d)``).
        compensate: apply the material compensation (only used when ``material`` is set).
        ream_allowance_mm: make the bore this much smaller in diameter, for reaming/drilling to
            size afterwards. Tone holes are not affected.
        min_wall_mm: floor on wall thickness for tapered styles / sockets / chimney bosses.
        boss_wall_mm: wall thickness of chimney bosses around holes.
        socket: receiver for reed mouthpieces: preset name, :class:`SocketSpec` or ``None``
            (``clarinet_bb`` for single reed, ``oboe_staple`` for double reed).
        collars: internal, extra rings ``(z0, z1, radius)`` in mm used by segmentation joints.
        mouthpiece: fipple heads only: ``"beak"`` (recorder-style: the head narrows to a thin
            rounded lip around the windway, sloping steeply on the back and gently on the
            front) or ``"cylinder"`` (the head is a plain continuation of the body).
        beak_length_mm: length of the beak taper from the mouth end (shortened to stay clear of
            the window and any head cavity).
    """

    segments: int = 96
    hole_segments: int = 48
    outer_style: OuterStyle = field(default_factory=OuterStyle)
    material: str | Material | None = None
    compensate: bool = True
    ream_allowance_mm: float = 0.0
    min_wall_mm: float = 1.5
    boss_wall_mm: float = 1.5
    socket: str | SocketSpec | None = None
    collars: tuple[tuple[float, float, float], ...] = ()
    mouthpiece: Literal["beak", "cylinder"] = "beak"
    beak_length_mm: float = 25.0

    def resolved_material(self) -> Material | None:
        return None if self.material is None else get_material(self.material)

    def hole_offset(self, diameter_mm: float) -> float:
        mat = self.resolved_material()
        return mat.hole_offset_mm(diameter_mm) if mat and self.compensate else 0.0


@dataclass(frozen=True)
class HoleDesign:
    """A tone hole resolved to mm (after compensation)."""

    name: str
    index: int
    x: float
    radius: float  # at outer surface (compensated)
    inner_radius: float  # at bore (compensated, >= radius)
    azimuth: float
    tilt: float
    bore_r: float  # bore radius at x
    outer_r: float  # outer radius at x
    chimney: float  # length along the axis from the bore wall to the hole's outer end
    wall_len: float  # axial length of the hole through the plain wall
    has_boss: bool
    boss_radius: float
    nominal_diameter: float

    @property
    def reach(self) -> float:
        """Axial half-extent of the hole + boss footprint on the body."""
        h = max(self.chimney, self.wall_len)
        return self.boss_radius / math.cos(self.tilt) + h * abs(math.sin(self.tilt))


@dataclass
class Design:
    """Everything resolved in mm; the kernel-free description of the solid."""

    instrument: Instrument
    options: BuildOptions
    z_head: float  # start of the body (negative)
    z_end: float  # end of the body
    bore_points: list[tuple[float, float]]  # (z, r) polyline of the main bore (compensated)
    void_head: list[tuple[float, float]]  # (z, r) head cavity polyline, upstream of the bore
    outer_fn: Callable[[float], float]
    base_outer_fn: Callable[[float], float]
    holes: list[HoleDesign]
    kind: str
    head_radius: float
    notes: list[str] = field(default_factory=list)
    z_head_end: float = 0.0  # end of the head (``head_radius``) section, <= 0
    head_bead_z: float | None = None  # start of the 3-bead head group (``beads`` style), or None

    def bore_r(self, z: float) -> float:
        zs = [p[0] for p in self.bore_points]
        rs = [p[1] for p in self.bore_points]
        return float(np.interp(z, zs, rs))

    def cavity_r(self, z: float) -> float | None:
        """Radius of the air cavity at ``z`` (None where the body is solid, e.g. a plug)."""
        if z >= 0.0:
            return self.bore_r(z)
        vh = self.void_head
        if self.kind in ("single_reed", "double_reed"):
            return vh[0][1] if z <= vh[1][0] else vh[-1][1]
        return vh[0][1] if z >= vh[0][0] else None

    @property
    def length_mm(self) -> float:
        return self.z_end - self.z_head

    def outer_extent(self, z: float) -> tuple[float, float, float]:
        """``(front, back, half_width)`` of the outer surface at ``z``, mm.

        ``front`` along +u (the front, azimuth 0), ``back`` along -u, ``half_width`` sideways.
        Equal to :attr:`outer_fn` except where a fipple beak narrows the head.
        """
        r = self.outer_fn(z)
        head = fipple_head(self)
        if head is None or head.beak is None or z >= head.beak.z1:
            return r, r, r
        f, b, w = head.beak.extent(z)
        return min(r, f), min(r, b), min(r, w)


def _fipple_geometry(ex: Fipple, head_length_mm: float) -> dict[str, float]:
    wl = to_mm(ex.window_length)
    lw = to_mm(ex.windway_length)
    return {
        "wl": wl,
        "ww": to_mm(ex.window_width),
        "h": to_mm(ex.windway_height),
        "w": to_mm(ex.windway_width),
        "lw": lw,
        "head": max(head_length_mm, lw + wl / 2.0),
        "void_start": max(to_mm(ex.head_stub_length), wl / 2.0),
        "ramp_angle": ex.labium_angle,
    }


def _beak_length(opts: BuildOptions, g: dict[str, float], z_head: float) -> float | None:
    """Length of the fipple beak from the mouth end, or ``None`` if there is no beak."""
    if opts.mouthpiece != "beak":
        return None
    z_end = min(-g["wl"] / 2.0, -g["void_start"]) - 3.0
    length = min(opts.beak_length_mm, z_end - z_head)
    return length if length >= 8.0 else None


def plan_design(instrument: Instrument, options: BuildOptions | None = None) -> Design:
    """Resolve the instrument into mm geometry (see :class:`Design`)."""
    opts = options or BuildOptions()
    inst = instrument
    ream = opts.ream_allowance_mm
    mat = opts.resolved_material()
    notes: list[str] = []

    def bore_r_eff(r_mm: float) -> float:
        d = 2.0 * r_mm
        comp = mat.hole_offset_mm(d) if (mat and opts.compensate) else 0.0
        return max(0.1, (d + comp - ream) / 2.0)

    frusta = inst.bore.to_frusta(spline_resolution=48)
    bore_pts: list[tuple[float, float]] = []
    for f in frusta:
        bore_pts.append((to_mm(f.x0), bore_r_eff(to_mm(f.r0))))
        bore_pts.append((to_mm(f.x1), bore_r_eff(to_mm(f.r1))))
    z_foot = to_mm(inst.bore.length)
    z_end = z_foot + to_mm(inst.body.foot_extension)
    if z_end > z_foot:
        bore_pts.append((z_end, bore_pts[-1][1]))
    r0 = bore_pts[0][1]

    ex = inst.excitation
    head_mm = to_mm(inst.body.head_length)
    outer0 = to_mm(inst.outer_radius())
    head_r = outer0
    z_head_end = 0.0  # the head radius applies upstream of this
    beak_end: float | None = None  # fipple beak: material upstream of this is trimmed away
    bead_limit = math.inf  # head beads must end before this (the fipple window)
    void_head: list[tuple[float, float]] = []
    kind = ex.kind
    if isinstance(ex, Fipple):
        g = _fipple_geometry(ex, head_mm)
        z_head = -g["head"]
        beak_len = _beak_length(opts, g, z_head)
        if beak_len is not None:
            beak_end = z_head + beak_len
            bead_limit = -g["wl"] / 2.0 - 1.0
        void_head = [(-g["void_start"], r0)]
        # the block around the windway is thickened to keep a printable roof over its corners
        roof = to_mm(windway_roof(r0 * 1e-3, outer0 * 1e-3, ex.windway_height, ex.windway_width))
        if roof < opts.min_wall_mm:
            head_r = outer0 + opts.min_wall_mm - roof
            z_head_end = -g["wl"] / 2.0
            notes.append(f"head thickened to Ø {2 * head_r:.1f} mm over the windway")
    elif isinstance(ex, AirJet):
        cork = to_mm(ex.cork_distance)
        z_head = -max(head_mm, cork + 2.0)
        void_head = [(-cork, r0)]
    else:
        spec = resolve_socket(
            opts.socket, "clarinet_bb" if isinstance(ex, SingleReed) else "oboe_staple"
        )
        rs = spec.inner_diameter_mm / 2.0
        z_head = -max(head_mm, spec.depth_mm + 3.0)
        head_r = max(outer0, rs + max(opts.min_wall_mm, to_mm(inst.body.wall_thickness)))
        if rs <= r0:
            raise ValueError(f"socket {spec.name!r} is not larger than the bore at x=0")
        void_head = [(z_head - 1.0, rs), (z_head + spec.depth_mm, rs), (z_head + spec.depth_mm, r0)]
        notes.append(f"socket {spec.name}: {spec.note}")
        if isinstance(ex, DoubleReed):
            notes.append("double reed: socket models a staple receiver only")

    # ---- outer profile
    style = opts.outer_style
    zb = np.array([p[0] for p in bore_pts])
    rb = np.array([p[1] for p in bore_pts])
    follow = inst.body.follow_bore
    # nominal bore + wall: the surface the acoustic model's chimneys assume (follow_bore)
    zn = np.array([z for f in frusta for z in (to_mm(f.x0), to_mm(f.x1))])
    rn = np.array([to_mm(r) for f in frusta for r in (f.r0, f.r1)])
    wall_mm = to_mm(inst.body.wall_thickness)

    def base_fn(z: float) -> float:
        if z < z_head_end:
            return head_r
        if z < 0.0:
            return outer0
        r = outer0
        if style.kind == "taper":
            t = z / max(z_end, 1e-9)
            r = outer0 * (1.0 - t * (1.0 - style.taper_ratio))
            r = max(r, float(np.interp(z, zb, rb)) + opts.min_wall_mm)
        if follow:
            r = max(r, float(np.interp(z, zn, rn)) + wall_mm)
        return r

    if follow:
        # (an optimised body radius can sit a few hundredths of a mm under bore + wall)
        wide = [z for z, r in zip(zn, rn, strict=True) if r + wall_mm > outer0 + 0.1]
        if wide:
            notes.append(f"body widens with the bore (bell) from x = {min(wide):.1f} mm")

    collars = list(opts.collars)
    head_bead_z: float | None = None
    if style.kind == "beads":
        bw, bh = style.bead_width_mm, style.bead_height_mm
        # a beak trims the head, so the head beads go just past it (where the full body is left)
        hb = z_head if beak_end is None else beak_end
        if hb + 3 * bw <= bead_limit:
            head_bead_z = hb
            collars += [
                (hb, hb + bw, head_r + bh),
                (hb + 2 * bw, hb + 3 * bw, head_r + bh),
            ]
        else:
            notes.append("head beads omitted: no room between the beak and the window")
        collars += [
            (z_end - bw, z_end, max(outer0, base_fn(z_end)) + bh),
            (z_end - 3 * bw, z_end - 2 * bw, max(outer0, base_fn(z_end - 2 * bw)) + bh),
        ]
    collars_t = tuple(collars)

    def outer_fn(z: float) -> float:
        r = base_fn(z)
        for a, b, rc in collars_t:
            if a - 1e-9 <= z <= b + 1e-9:
                r = max(r, rc)
        return r

    # ---- holes
    chimneys = inst.chimney_heights()
    holes: list[HoleDesign] = []
    for i, h in enumerate(inst.holes):
        x = to_mm(h.position)
        d_nom = to_mm(h.diameter)
        d = d_nom + opts.hole_offset(d_nom)
        din_nom = to_mm(2.0 * h.inner_radius)
        din = max(din_nom + opts.hole_offset(din_nom), d)
        br = float(np.interp(x, zb, rb))
        orr = outer_fn(x)
        wall_len = (orr - br) / math.cos(h.tilt)
        chim = to_mm(float(chimneys[i]))
        boss = chim > wall_len + 0.05
        holes.append(
            HoleDesign(
                name=h.name or f"H{i + 1}",
                index=i,
                x=x,
                radius=d / 2.0,
                inner_radius=din / 2.0,
                azimuth=h.azimuth,
                tilt=h.tilt,
                bore_r=br,
                outer_r=orr,
                chimney=chim if boss else wall_len,
                wall_len=wall_len,
                has_boss=boss,
                boss_radius=max(d, din) / 2.0 + opts.boss_wall_mm,
                nominal_diameter=d_nom,
            )
        )
    return Design(
        instrument=inst,
        options=opts,
        z_head=z_head,
        z_end=z_end,
        bore_points=bore_pts,
        void_head=void_head,
        outer_fn=outer_fn,
        base_outer_fn=base_fn,
        holes=holes,
        kind=kind,
        head_radius=head_r,
        notes=notes,
        z_head_end=z_head_end,
        head_bead_z=head_bead_z,
    )


# --------------------------------------------------------------------------- kernel helpers


def _mf() -> Any:
    import manifold3d

    return manifold3d


def _revolve(points: list[tuple[float, float]], segments: int) -> Manifold:
    """Revolve a polygon given as (r, z) points about the Z axis."""
    mf = _mf()
    cs = mf.CrossSection([np.asarray(points, dtype=float)])
    return mf.Manifold.revolve(cs, segments)


def _basis(d: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix whose third column is the unit vector ``d``."""
    d = d / np.linalg.norm(d)
    ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, d)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    return np.column_stack([u, v, d])


def _place(m: Manifold, origin: np.ndarray, d: np.ndarray) -> Manifold:
    mat = np.hstack([_basis(d), origin.reshape(3, 1)])
    return m.transform(mat)


def _embouchure(a: float, b: float, x0: float, x1: float, segments: int) -> Manifold:
    """Elliptic cylinder along the front (+X) direction at z = 0: axial semi-axis ``a``,
    tangential semi-axis ``b``, spanning x0..x1."""
    mf = _mf()
    cyl = mf.Manifold.cylinder(x1 - x0, 1.0, 1.0, segments).scale((a, b, 1.0))
    return cyl.transform(np.array([[0, 0, 1, x0], [0, 1, 0, 0], [-1, 0, 0, 0]], float))


def _outer_polyline(design: Design) -> list[tuple[float, float]]:
    bps = {design.z_head, design.z_end, 0.0, design.z_head_end}
    bps.update(z for z, _ in design.bore_points)
    for a, b, _ in design.options.collars:
        bps.update((a, b))
    if design.options.outer_style.kind == "beads":
        w = design.options.outer_style.bead_width_mm
        if design.head_bead_z is not None:
            h0 = design.head_bead_z
            bps.update((h0, h0 + w, h0 + 2 * w, h0 + 3 * w))
        bps.update(
            (
                design.z_end - w,
                design.z_end - 2 * w,
                design.z_end - 3 * w,
            )
        )
    if design.options.outer_style.kind == "taper":
        bps.update(np.linspace(0.0, design.z_end, 41).tolist())
    zs = sorted(z for z in bps if design.z_head <= z <= design.z_end)
    pts: list[tuple[float, float]] = []
    eps = 1e-6
    for za, zb_ in itertools.pairwise(zs):
        if zb_ - za < 1e-7:
            continue
        pts.append((za, design.outer_fn(za + eps)))
        pts.append((zb_, design.outer_fn(zb_ - eps)))
    return pts


def build_manifold(design: Design) -> Manifold:
    """Boolean-construct the instrument solid in the local frame (axis +Z)."""
    mf = _mf()
    opts = design.options
    inst = design.instrument
    seg = opts.segments
    hseg = opts.hole_segments

    outer_pts = [(0.0, design.z_head)]
    outer_pts += [(r, z) for z, r in _outer_polyline(design)]
    outer_pts.append((0.0, design.z_end))
    body = _revolve(outer_pts, seg)

    # chimney bosses, embouchure riser
    for h in design.holes:
        if h.has_boss:
            d = np.array(
                [
                    math.cos(h.azimuth) * math.cos(h.tilt),
                    math.sin(h.azimuth) * math.cos(h.tilt),
                    math.sin(h.tilt),
                ]
            )
            origin = np.array([h.bore_r * math.cos(h.azimuth), h.bore_r * math.sin(h.azimuth), h.x])
            boss = mf.Manifold.cylinder(h.chimney, h.boss_radius, h.boss_radius, hseg)
            body = body + _place(boss, origin, d)
    ex = inst.excitation
    if isinstance(ex, AirJet):
        top = design.outer_fn(0.0) + to_mm(ex.riser_height)
        body = body + _embouchure(
            to_mm(ex.hole_length) / 2.0 + opts.boss_wall_mm,
            to_mm(ex.hole_width) / 2.0 + opts.boss_wall_mm,
            0.5 * design.head_radius,
            top,
            hseg,
        )

    # bore void (+ head cavity)
    z0 = design.void_head[0][0]
    pts = (
        [(0.0, z0)]
        + [(r, z) for z, r in design.void_head]
        + [(r, z) for z, r in design.bore_points]
    )
    pts.append((design.bore_points[-1][1], design.z_end + 1.0))
    pts.append((0.0, design.z_end + 1.0))
    clean: list[tuple[float, float]] = []
    for p in pts:
        if not clean or abs(p[0] - clean[-1][0]) + abs(p[1] - clean[-1][1]) > 1e-9:
            clean.append(p)
    void = _revolve(clean, seg)
    body = body - void

    head = fipple_head(design)
    if head is not None:
        if head.beak is not None:
            body = body - _beak_trim(design, head.beak, head)
        body = body - _fipple_cuts(head)
    if isinstance(ex, AirJet):
        top = design.outer_fn(0.0) + to_mm(ex.riser_height) + 1.0
        body = body - _embouchure(
            to_mm(ex.hole_length) / 2.0, to_mm(ex.hole_width) / 2.0, 0.0, top, hseg
        )

    # tone holes
    for h in design.holes:
        d = np.array(
            [
                math.cos(h.azimuth) * math.cos(h.tilt),
                math.sin(h.azimuth) * math.cos(h.tilt),
                math.sin(h.tilt),
            ]
        )
        origin = np.array([h.bore_r * math.cos(h.azimuth), h.bore_r * math.sin(h.azimuth), h.x])
        e = 0.5 * h.bore_r
        cut_len = max(h.chimney, h.wall_len) + 2.0 + h.radius * abs(math.tan(h.tilt))
        prof = [
            (0.0, -e),
            (h.inner_radius, -e),
            (h.inner_radius, 0.0),
            (h.radius, max(h.chimney, 0.5)),
            (h.radius, cut_len),
            (0.0, cut_len),
        ]
        body = body - _place(_revolve(prof, hseg), origin, d)
    return body


def _window_floor(r0: float, ww: float) -> float:
    """Radial depth (mm) of the window cut: 0.5 mm into the bore at the window's sides."""
    half = ww / 2.0
    return (math.sqrt(r0 * r0 - half * half) if half < r0 else 0.0) - 0.5


@dataclass(frozen=True)
class Beak:
    """Recorder-style beak: the convex hull of a lip shape at ``z0`` and the head circle at ``z1``.

    The lip is a rounded rectangle around the windway inlet. Because the hull of two parallel
    convex sections has linearly interpolated extents, :meth:`extent` is exact.
    """

    z0: float  # lip plane (mm, just beyond the mouth end)
    z1: float  # end of the taper
    lip_front: float  # lip extent towards the front (+u)
    lip_back: float  # lip extent towards the back, measured along -u (negative: in front)
    lip_half_width: float
    radius: float  # head radius at z1

    def extent(self, z: float) -> tuple[float, float, float]:
        """``(front, back, half_width)`` of the kept head at ``z`` (back measured towards -u)."""
        t = min(max((z - self.z0) / (self.z1 - self.z0), 0.0), 1.0)
        r = self.radius
        return (
            (1 - t) * self.lip_front + t * r,
            (1 - t) * self.lip_back + t * r,
            (1 - t) * self.lip_half_width + t * r,
        )


@dataclass(frozen=True)
class FippleHead:
    """Resolved fipple head in mm, in the axial mid-plane ``(z, u)`` (``u`` towards the front).

    Shared by the mesh (:func:`build_manifold`) and the drawing, so both show the same head.
    """

    windway: list[tuple[float, float]]  # (z, u) outline of the tapered windway
    window: list[tuple[float, float]]  # (z, u) window + labium cut, open past the outer surface
    window_width: float
    windway_width: float
    windway_centre: float  # u of the windway centre line
    inlet_height: float  # windway height at the mouth end
    exit_height: float
    edge: tuple[float, float]  # (z, u) of the labium edge
    ramp_angle: float
    beak: Beak | None


def fipple_head(design: Design) -> FippleHead | None:
    """The fipple head of a design (``None`` unless the excitation is a :class:`Fipple`)."""
    ex = design.instrument.excitation
    if not isinstance(ex, Fipple):
        return None
    opts = design.options
    g = _fipple_geometry(ex, to_mm(design.instrument.body.head_length))
    wl, ww, h, w = g["wl"], g["ww"], g["h"], g["w"]
    r0 = design.bore_points[0][1]
    u_mid = r0 + to_mm(WINDWAY_FLOOR_CLEARANCE) + h / 2.0
    z_exit = -wl / 2.0
    z_in = design.z_head - 1.0
    hin = WINDWAY_INLET_FLARE * h
    windway = [
        (z_in, u_mid - hin / 2),
        (z_exit, u_mid - h / 2),
        (z_exit, u_mid + h / 2),
        (z_in, u_mid + hin / 2),
    ]
    # window + labium. The window reaches into the bore over its full width (the bore surface is
    # lowest at the window's sides), so the whole jet sees the air column. The labium undercut
    # is a plane from the edge down into the bore, so the edge is a wedge (ramp above, undercut
    # below) instead of a blunt step as tall as the edge's height above the bore; it runs down to
    # the window floor so that no shelf is left at the window's sides.
    u_top = design.head_radius + 2.0
    u_edge = u_mid
    zd = wl / 2.0 + (u_top - u_edge) / math.tan(g["ramp_angle"])
    u_win = _window_floor(r0, ww)
    z_low = wl / 2.0 + (u_edge - u_win) / math.tan(LABIUM_UNDERCUT_ANGLE)
    window = [(z_exit, u_win), (z_exit, u_top), (zd, u_top), (wl / 2.0, u_edge), (z_low, u_win)]
    beak = None
    if opts.mouthpiece == "beak":
        length = _beak_length(opts, g, design.z_head)
        if length is not None:
            t = opts.min_wall_mm
            beak = Beak(
                z0=design.z_head - 1.0,
                z1=design.z_head + length,
                lip_front=u_mid + hin / 2 + t,
                lip_back=-(u_mid - hin / 2 - t),
                lip_half_width=w / 2 + t,
                radius=design.head_radius,
            )
    return FippleHead(
        windway=windway,
        window=window,
        window_width=ww,
        windway_width=w,
        windway_centre=u_mid,
        inlet_height=hin,
        exit_height=h,
        edge=(wl / 2.0, u_edge),
        ramp_angle=g["ramp_angle"],
        beak=beak,
    )


def _beak_trim(design: Design, beak: Beak, head: FippleHead) -> Manifold:
    """Material removed to shape the beak: a slab around the head minus the beak hull."""
    mf = _mf()
    seg = design.options.segments
    t = beak.lip_front - head.windway_centre - head.inlet_height / 2
    lip = mf.CrossSection.square((head.inlet_height, head.windway_width), True)
    lip = lip.offset(t, mf.JoinType.Round, 2.0, 32)
    pts = [(u + head.windway_centre, v, beak.z0) for poly in lip.to_polygons() for u, v in poly]
    rad = (beak.radius + 0.05) / math.cos(math.pi / seg)  # circumscribes the faceted body
    for k in range(seg):
        a = 2.0 * math.pi * k / seg
        pts.append((rad * math.cos(a), rad * math.sin(a), beak.z1))
    keep = mf.Manifold.hull_points(np.asarray(pts, dtype=float))
    slab = mf.Manifold.cylinder(beak.z1 - beak.z0 + 1.0, rad + 5.0, rad + 5.0, seg)
    return slab.translate((0.0, 0.0, beak.z0 - 1.0)) - keep


def _fipple_cuts(head: FippleHead) -> Manifold:
    """Windway channel + window/labium cut (local frame: u = X front, tangent = Y)."""
    mf = _mf()
    (z_in, _), (z_exit, _) = head.windway[0], head.windway[1]
    hin, h, w = head.inlet_height, head.exit_height, head.windway_width
    # windway: tapered extrusion along +Z, cross-section centred on (u_mid, 0)
    cs = mf.CrossSection(
        [np.array([(-hin / 2, -w / 2), (hin / 2, -w / 2), (hin / 2, w / 2), (-hin / 2, w / 2)])]
    )
    way = mf.Manifold.extrude(cs, z_exit - z_in, 0, 0.0, (h / hin, 1.0))
    way = way.translate((head.windway_centre, 0.0, z_in))
    # window + labium: polygon in (u, z), extruded along the tangent direction
    ww = head.window_width
    poly = np.array([(u, z) for z, u in head.window])  # counter-clockwise in (u, z)
    win = mf.Manifold.extrude(mf.CrossSection([poly]), ww, 0, 0.0, (1.0, 1.0))
    # extrude axis (c) -> -Y, a -> X (u), b -> Z : proper rotation
    win = win.transform(np.array([[1, 0, 0, 0], [0, 0, -1, ww / 2.0], [0, 1, 0, 0]], float))
    return way + win


def to_trimesh(m: Manifold) -> trimesh.Trimesh:
    """Convert a manifold (local frame) to a trimesh in the instrument frame (axis +X, mm)."""
    import trimesh

    mesh = m.to_mesh()
    verts = np.asarray(mesh.vert_properties, dtype=float)[:, :3]
    verts = verts[:, [2, 0, 1]]  # (x,y,z)_local -> (z,x,y): cyclic permutation
    out = trimesh.Trimesh(verts, np.asarray(mesh.tri_verts), process=False)
    out.merge_vertices()
    return out


def build_solid(instrument: Instrument, **options: Any) -> trimesh.Trimesh:
    """Build the watertight instrument solid as a ``trimesh.Trimesh`` in millimetres.

    Args:
        instrument: the geometry (metres).
        **options: fields of :class:`BuildOptions`, or ``options=BuildOptions(...)``.

    Returns:
        Mesh with the bore along +X (see :mod:`resonant.cad` for the frame). Contains the bore,
        tone holes (with undercuts and chimney bosses) and the mouthpiece interface (generated
        fipple head, reed socket, or embouchure riser with stopper).
    """
    opts = options.pop("options", None) or BuildOptions()
    if options:
        opts = replace(opts, **options)
    design = plan_design(instrument, opts)
    return to_trimesh(build_manifold(design))


def build_bore_mesh(instrument: Instrument, **options: Any) -> trimesh.Trimesh:
    """Just the revolved bore void from x = 0 to the foot (mm); used for volume checks."""
    opts = options.pop("options", None) or BuildOptions()
    if options:
        opts = replace(opts, **options)
    design = plan_design(instrument, opts)
    pts = [(0.0, design.bore_points[0][0])] + [(r, z) for z, r in design.bore_points]
    pts.append((0.0, design.bore_points[-1][0]))
    return to_trimesh(_revolve(pts, opts.segments))
