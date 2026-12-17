"""The complete instrument geometry."""

from __future__ import annotations

import itertools
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from resonant.geometry.bore import Bore
from resonant.geometry.excitation import Excitation, Fipple
from resonant.geometry.fingering import FingeringChart
from resonant.geometry.holes import ToneHole
from resonant.units import mm


class Body(BaseModel):
    """Outer body (the printed wall around the bore). Lengths in m.

    Attributes:
        outer_radius: constant outer radius of the body. ``None`` means
            ``max bore radius + wall_thickness`` (with ``follow_bore``: the max bore radius up
            to the last tone hole, so the body follows a bell beyond it).
        wall_thickness: minimum wall thickness (also the default chimney basis).
        head_length: length of the body upstream of ``x = 0`` (mouthpiece/head region that the
            CAD model builds around the excitation; e.g. whistle windway block).
        foot_extension: body length beyond the acoustic foot (usually 0).
        follow_bore: where the bore plus ``wall_thickness`` would come closer to the surface
            than ``outer_radius`` allows, the outer surface follows the bore at
            ``wall_thickness`` instead (e.g. a body that flares with a bell at the foot):
            the outer radius at ``x`` is ``max(outer_radius, r_bore(x) + wall_thickness)``.
            Off: the body is a cylinder of ``outer_radius``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    outer_radius: float | None = Field(None, gt=0.0, description="Outer radius, m")
    wall_thickness: float = Field(mm(3.0), gt=0.0, description="Minimum wall thickness, m")
    head_length: float = Field(mm(30.0), ge=0.0, description="Body length upstream of x=0, m")
    foot_extension: float = Field(0.0, ge=0.0, description="Body length beyond the foot, m")
    follow_bore: bool = Field(False, description="Outer surface follows a wider bore (bell)")


class Instrument(BaseModel):
    """Bore + tone holes + excitation + fingering chart + outer body.

    ``holes`` must be sorted by increasing ``position`` (from the excitation end to the foot);
    fingering pattern characters refer to holes in this order.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = "instrument"
    family: str = Field("whistle", description="Free-form family label, e.g. 'whistle'")
    bore: Bore
    holes: list[ToneHole] = Field(default_factory=list)
    excitation: Excitation = Field(default_factory=Fipple)
    fingerings: FingeringChart = Field(default_factory=FingeringChart)
    body: Body = Field(default_factory=Body)

    @model_validator(mode="after")
    def _check(self) -> Self:
        pos = [h.position for h in self.holes]
        if any(b <= a for a, b in itertools.pairwise(pos)):
            raise ValueError("holes must be sorted by strictly increasing position")
        length = self.bore.length
        if pos and pos[-1] >= length:
            raise ValueError(f"hole at {pos[-1]} m is beyond the bore length {length} m")
        for f in self.fingerings.fingerings:
            if f.n_holes != len(self.holes):
                raise ValueError(
                    f"fingering for {f.note} has {f.n_holes} holes, instrument has "
                    f"{len(self.holes)}"
                )
        outer = self.body.outer_radius
        if outer is not None:
            if not self.body.follow_bore:
                if outer <= self.bore.max_radius():
                    raise ValueError("body.outer_radius must exceed the maximum bore radius")
            elif outer <= self._bore_max_to_first_hole():
                # only a bell reaching the tone holes may be wider than the constant radius
                raise ValueError(
                    "body.outer_radius must exceed the bore radius over the head, up to the "
                    "first tone hole"
                )
        return self

    @property
    def n_holes(self) -> int:
        return len(self.holes)

    def _bore_max_to_last_hole(self, first: bool = False) -> float:
        """Maximum bore radius from the head (x = 0) up to the last (or ``first``) tone hole, m."""
        xl = (self.holes[0 if first else -1].position) if self.holes else 0.0
        edges = self.bore.segment_edges()
        x = np.concatenate([np.linspace(0.0, xl, 256), edges[edges <= xl]])
        return float(self.bore.radius(x).max())

    def _bore_max_to_first_hole(self) -> float:
        return self._bore_max_to_last_hole(first=True)

    def outer_radius(self) -> float:
        """Resolved outer radius of the body, m: constant, except where ``follow_bore`` widens
        it around a wider bore (see :meth:`outer_radius_at`)."""
        if self.body.outer_radius is not None:
            return self.body.outer_radius
        if self.body.follow_bore and self.holes:
            return self._bore_max_to_last_hole() + self.body.wall_thickness
        return self.bore.max_radius() + self.body.wall_thickness

    def outer_radius_at(self, x: ArrayLike) -> NDArray[np.float64]:
        """Outer radius of the body at axial position(s) ``x`` in ``[0, bore length]``, m."""
        xa = np.asarray(x, dtype=float)
        rout = np.full_like(xa, self.outer_radius())
        if not self.body.follow_bore:
            return rout
        return np.asarray(
            np.maximum(rout, self.bore.radius(xa) + self.body.wall_thickness), dtype=float
        )

    def chimney_heights(self) -> NDArray[np.float64]:
        """Resolved chimney height of each hole, m.

        Uses the explicit ``chimney_height`` when set, otherwise the wall thickness at the hole
        (outer radius there minus bore radius) divided by ``cos(tilt)``.
        """
        out = []
        for h in self.holes:
            if h.chimney_height is not None:
                out.append(h.chimney_height)
            else:
                wall = float(self.outer_radius_at(h.position)) - float(self.bore.radius(h.position))
                out.append(wall / float(np.cos(h.tilt)))
        return np.asarray(out, dtype=float)
