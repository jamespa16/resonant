"""The complete instrument geometry."""

from __future__ import annotations

import itertools
from typing import Self

import numpy as np
from numpy.typing import NDArray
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
            ``max bore radius + wall_thickness``.
        wall_thickness: minimum wall thickness (also the default chimney basis).
        head_length: length of the body upstream of ``x = 0`` (mouthpiece/head region that the
            CAD model builds around the excitation; e.g. whistle windway block).
        foot_extension: body length beyond the acoustic foot (usually 0).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    outer_radius: float | None = Field(None, gt=0.0, description="Outer radius, m")
    wall_thickness: float = Field(mm(3.0), gt=0.0, description="Minimum wall thickness, m")
    head_length: float = Field(mm(30.0), ge=0.0, description="Body length upstream of x=0, m")
    foot_extension: float = Field(0.0, ge=0.0, description="Body length beyond the foot, m")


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
        if outer is not None and outer <= self.bore.max_radius():
            raise ValueError("body.outer_radius must exceed the maximum bore radius")
        return self

    @property
    def n_holes(self) -> int:
        return len(self.holes)

    def outer_radius(self) -> float:
        """Resolved constant outer radius of the body, m."""
        if self.body.outer_radius is not None:
            return self.body.outer_radius
        return self.bore.max_radius() + self.body.wall_thickness

    def chimney_heights(self) -> NDArray[np.float64]:
        """Resolved chimney height of each hole, m.

        Uses the explicit ``chimney_height`` when set, otherwise the wall thickness at the hole
        (outer radius minus bore radius) divided by ``cos(tilt)``.
        """
        rout = self.outer_radius()
        out = []
        for h in self.holes:
            if h.chimney_height is not None:
                out.append(h.chimney_height)
            else:
                wall = rout - float(self.bore.radius(h.position))
                out.append(wall / float(np.cos(h.tilt)))
        return np.asarray(out, dtype=float)
