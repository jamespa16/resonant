"""Bore profile: an ordered list of axial segments.

Coordinate convention: ``x`` is the axial position in metres, measured from the **excitation
reference plane** (``x = 0``) towards the open foot. For fipple and air-jet instruments the
reference plane is the centre of the window / embouchure hole; for reed instruments it is the
plane where the mouthpiece (or staple) joins the bore. Everything upstream of ``x = 0`` belongs
to the excitation model (:mod:`resonant.geometry.excitation`).

Segments are placed end to end: segment ``i`` spans ``[x_i, x_i + length_i]``. A segment's
entrance radius need not equal the previous segment's exit radius; a mismatch is an abrupt
step in cross-section (which the transfer-matrix model treats as a discontinuity).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy.interpolate import PchipInterpolator

_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True)


class Frustum(NamedTuple):
    """A conical frustum (truncated cone) from ``x0`` to ``x1`` with radii ``r0`` -> ``r1`` (m).

    A cylinder is a frustum with ``r0 == r1``.
    """

    x0: float
    x1: float
    r0: float
    r1: float

    @property
    def length(self) -> float:
        return self.x1 - self.x0


class Cylinder(BaseModel):
    """Cylindrical segment of constant ``radius`` (m) and axial ``length`` (m)."""

    model_config = _MODEL_CONFIG
    kind: Literal["cylinder"] = "cylinder"
    length: float = Field(gt=0.0, description="Axial length, m")
    radius: float = Field(gt=0.0, description="Radius, m")

    @property
    def r_in(self) -> float:
        return self.radius

    @property
    def r_out(self) -> float:
        return self.radius

    def radius_at(self, s: NDArray[np.float64]) -> NDArray[np.float64]:
        """Radius at local coordinate ``s`` in [0, length]."""
        return np.full_like(s, self.radius, dtype=float)

    def frusta(self, x0: float, n: int) -> list[Frustum]:
        edges = np.linspace(x0, x0 + self.length, n + 1)
        return [Frustum(float(a), float(b), self.radius, self.radius) for a, b in _pairs(edges)]


class Cone(BaseModel):
    """Conical segment whose radius varies linearly from ``r_in`` to ``r_out`` (m)."""

    model_config = _MODEL_CONFIG
    kind: Literal["cone"] = "cone"
    length: float = Field(gt=0.0, description="Axial length, m")
    r_in: float = Field(gt=0.0, description="Entrance (upstream) radius, m")
    r_out: float = Field(gt=0.0, description="Exit (downstream) radius, m")

    def radius_at(self, s: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.r_in + (self.r_out - self.r_in) * (np.asarray(s, dtype=float) / self.length)

    def frusta(self, x0: float, n: int) -> list[Frustum]:
        edges = np.linspace(0.0, self.length, n + 1)
        radii = self.radius_at(edges)
        return [
            Frustum(
                x0 + float(edges[i]), x0 + float(edges[i + 1]), float(radii[i]), float(radii[i + 1])
            )
            for i in range(n)
        ]


class Spline(BaseModel):
    """Smooth segment through control points ``(s, r)``.

    ``s`` is the local axial coordinate (m) starting at exactly 0 and strictly increasing; the
    segment length is the last ``s``. Interpolation is monotone piecewise-cubic Hermite (PCHIP),
    so the profile never overshoots the control radii.
    """

    model_config = _MODEL_CONFIG
    kind: Literal["spline"] = "spline"
    points: list[tuple[float, float]] = Field(min_length=2, description="Control points (s, r), m")

    @field_validator("points")
    @classmethod
    def _check_points(cls, pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        s = np.array([p[0] for p in pts])
        r = np.array([p[1] for p in pts])
        if s[0] != 0.0:
            raise ValueError("first spline control point must have s = 0")
        if np.any(np.diff(s) <= 0.0):
            raise ValueError("spline control points must have strictly increasing s")
        if np.any(r <= 0.0):
            raise ValueError("spline radii must be positive")
        return pts

    @property
    def length(self) -> float:
        return self.points[-1][0]

    @property
    def r_in(self) -> float:
        return self.points[0][1]

    @property
    def r_out(self) -> float:
        return self.points[-1][1]

    def radius_at(self, s: NDArray[np.float64]) -> NDArray[np.float64]:
        pts = np.asarray(self.points, dtype=float)
        if len(pts) == 2:
            return np.asarray(np.interp(s, pts[:, 0], pts[:, 1]), dtype=float)
        return np.asarray(PchipInterpolator(pts[:, 0], pts[:, 1])(s), dtype=float)

    def frusta(self, x0: float, n: int) -> list[Frustum]:
        edges = np.linspace(0.0, self.length, n + 1)
        radii = self.radius_at(edges)
        return [
            Frustum(
                x0 + float(edges[i]), x0 + float(edges[i + 1]), float(radii[i]), float(radii[i + 1])
            )
            for i in range(n)
        ]


BoreSegment = Annotated[Cylinder | Cone | Spline, Field(discriminator="kind")]


class Bore(BaseModel):
    """The main air column: ordered segments from ``x = 0`` (excitation plane) to the foot."""

    model_config = _MODEL_CONFIG
    segments: list[BoreSegment] = Field(min_length=1)

    @property
    def length(self) -> float:
        """Total axial length of the bore, m."""
        return float(sum(seg.length for seg in self.segments))

    def max_radius(self) -> float:
        """Largest bore radius anywhere along the bore, m."""
        return float(
            max(seg.radius_at(np.linspace(0.0, seg.length, 64)).max() for seg in self.segments)
        )

    def segment_edges(self) -> NDArray[np.float64]:
        """Axial positions of segment boundaries, shape ``(n_segments + 1,)``, starting at 0."""
        return np.concatenate([[0.0], np.cumsum([seg.length for seg in self.segments])])

    def radius(self, x: ArrayLike) -> NDArray[np.float64]:
        """Bore radius at axial position(s) ``x`` (m).

        At a step between segments, the downstream segment's radius is returned (except at the
        foot, ``x == length``, which belongs to the last segment). Raises ``ValueError`` for ``x``
        outside ``[0, length]`` (with a 1e-12 m tolerance).
        """
        xa = np.asarray(x, dtype=float)
        edges = self.segment_edges()
        tol = 1e-12
        if np.any(xa < -tol) or np.any(xa > edges[-1] + tol):
            raise ValueError(f"x outside bore [0, {edges[-1]}]")
        idx = np.clip(np.searchsorted(edges, xa, side="right") - 1, 0, len(self.segments) - 1)
        out = np.empty_like(xa)
        for i, seg in enumerate(self.segments):
            mask = idx == i
            if np.any(mask):
                local = np.clip(xa[mask] - edges[i], 0.0, seg.length)
                out[mask] = seg.radius_at(local)
        return out

    def to_frusta(
        self,
        max_length: float | None = None,
        spline_resolution: int = 16,
        split_at: Sequence[float] = (),
    ) -> list[Frustum]:
        """Discretise the bore into contiguous conical frusta for the transfer-matrix method.

        Args:
            max_length: if given, no frustum is longer than this (m). Splitting a cylinder or
                cone is exact; splitting a spline improves the piecewise-linear approximation.
            spline_resolution: minimum number of frusta per spline segment.
            split_at: extra axial positions (e.g. tone-hole centres) where a frustum boundary is
                forced. Positions outside ``(0, length)`` are ignored.

        Returns:
            Frusta ordered from ``x = 0`` to the foot; consecutive frusta share ``x1 == x0``.
            Cylinder and cone segments are represented exactly; splines are approximated by
            chords between sampled points.
        """
        result: list[Frustum] = []
        x0 = 0.0
        for seg in self.segments:
            n = spline_resolution if isinstance(seg, Spline) else 1
            if max_length is not None:
                n = max(n, int(np.ceil(seg.length / max_length - 1e-9)))
            result.extend(seg.frusta(x0, n))
            x0 += seg.length
        for xs in sorted(split_at):
            result = _split(result, float(xs))
        return result


def _pairs(edges: NDArray[np.float64]) -> list[tuple[float, float]]:
    return [(float(edges[i]), float(edges[i + 1])) for i in range(len(edges) - 1)]


def _split(frusta: list[Frustum], xs: float, tol: float = 1e-9) -> list[Frustum]:
    out: list[Frustum] = []
    for f in frusta:
        if f.x0 + tol < xs < f.x1 - tol:
            rs = f.r0 + (f.r1 - f.r0) * (xs - f.x0) / (f.x1 - f.x0)
            out.extend([Frustum(f.x0, xs, f.r0, rs), Frustum(xs, f.x1, rs, f.r1)])
        else:
            out.append(f)
    return out
