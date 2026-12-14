"""Tone holes."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ToneHole(BaseModel):
    """A side hole through the body wall (all lengths in m, angles in rad).

    Attributes:
        name: optional label (e.g. ``"L1"`` for left-hand index finger, ``"T"`` for thumb).
        position: axial position of the hole centre, measured from the excitation plane
            (``x = 0``, see :mod:`resonant.geometry.bore`).
        diameter: hole diameter at the outer surface (where the finger or pad seals).
        chimney_height: length of the hole from the bore wall to the outer surface, along the
            hole axis. ``None`` means "derive from the body": outer radius minus bore radius at
            ``position`` (see :meth:`Instrument.chimney_heights`).
        undercut_diameter: diameter where the hole meets the bore. ``None`` means no undercut
            (same as ``diameter``); larger values model a conical flare into the bore.
        azimuth: angle around the bore axis; 0 is the front (facing away from the player),
            ``pi`` is the back (thumb holes). Geometric/ergonomic only.
        tilt: inclination of the hole axis in the axial plane; 0 is perpendicular to the bore,
            positive tilts the outer end towards the foot.
        kind: ``"finger"`` (closed directly by a fingertip) or ``"keyed"`` (closed by a pad).
        pad_height: for keyed holes, the height of the open pad above the hole rim.
        pad_diameter: for keyed holes, the pad diameter (``None`` -> 1.2 x hole diameter).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str | None = None
    position: float = Field(gt=0.0, description="Axial position of hole centre, m")
    diameter: float = Field(gt=0.0, description="Hole diameter at the outer surface, m")
    chimney_height: float | None = Field(None, gt=0.0, description="Chimney height, m")
    undercut_diameter: float | None = Field(None, gt=0.0, description="Diameter at the bore, m")
    azimuth: float = Field(0.0, description="Angle around the bore axis, rad")
    tilt: float = Field(0.0, gt=-1.2, lt=1.2, description="Axial inclination of the hole, rad")
    kind: Literal["finger", "keyed"] = "finger"
    pad_height: float | None = Field(None, gt=0.0, description="Open pad height, m")
    pad_diameter: float | None = Field(None, gt=0.0, description="Pad diameter, m")

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.kind == "keyed" and self.pad_height is None:
            raise ValueError("keyed tone holes need a pad_height")
        if self.kind == "finger" and (self.pad_height is not None or self.pad_diameter is not None):
            raise ValueError("finger holes cannot have pad_height / pad_diameter")
        if self.undercut_diameter is not None and self.undercut_diameter < self.diameter:
            raise ValueError("undercut_diameter must be >= diameter")
        return self

    @property
    def radius(self) -> float:
        """Hole radius at the outer surface, m."""
        return self.diameter / 2.0

    @property
    def inner_radius(self) -> float:
        """Hole radius where it meets the bore (accounts for undercut), m."""
        return (self.undercut_diameter or self.diameter) / 2.0
