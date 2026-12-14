"""Excitation / mouthpiece models (the sound source at ``x = 0``).

The models form a pydantic discriminated union on the ``kind`` field. Every numeric field is a
float in SI units with a sensible default, so that :func:`resonant.geometry.flat.to_params` can
expose all of them as a dict of JAX scalars (``InstrumentParams.excitation``).

Default values are rule-of-thumb figures for a soprano-range instrument (D whistle, concert
flute, B♭ clarinet, oboe) and are meant as starting points, not validated data.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from resonant.units import mm

_CFG = ConfigDict(extra="forbid", frozen=True)


class _ExcitationBase(BaseModel):
    model_config = _CFG
    #: Whether the instrument sounds near impedance minima (flow-controlled, "open" input:
    #: flutes, whistles) or maxima (pressure-controlled, "closed" input: reeds).
    sounds_at: ClassVar[Literal["minima", "maxima"]]

    def numeric_fields(self) -> dict[str, float]:
        """All numeric parameters as ``{name: value}`` (excludes ``kind``)."""
        return {k: float(v) for k, v in self.model_dump().items() if k != "kind"}


class Fipple(_ExcitationBase):
    """Duct flute head (tin whistle, recorder): windway + window + labium edge.

    ``x = 0`` is the centre of the window. The window is the rectangular opening between the
    windway exit and the labium edge.
    """

    sounds_at: ClassVar[Literal["minima", "maxima"]] = "minima"
    kind: Literal["fipple"] = "fipple"
    window_length: float = Field(mm(5.0), gt=0.0, description="Windway exit to labium edge, m")
    window_width: float = Field(mm(8.0), gt=0.0, description="Window width, m")
    windway_height: float = Field(mm(1.2), gt=0.0, description="Windway height (flue gap), m")
    windway_width: float = Field(mm(8.0), gt=0.0, description="Windway width, m")
    windway_length: float = Field(mm(30.0), gt=0.0, description="Windway length, m")
    labium_angle: float = Field(0.35, gt=0.0, lt=1.5, description="Labium edge bevel angle, rad")
    head_stub_length: float = Field(
        mm(0.0), ge=0.0, description="Closed bore length upstream of the window centre, m"
    )


class AirJet(_ExcitationBase):
    """Transverse-flute embouchure: a jet from the lips across an embouchure hole.

    ``x = 0`` is the centre of the embouchure hole; the bore upstream of it up to the stopper
    (cork) is ``cork_distance``.
    """

    sounds_at: ClassVar[Literal["minima", "maxima"]] = "minima"
    kind: Literal["air_jet"] = "air_jet"
    hole_length: float = Field(mm(12.0), gt=0.0, description="Embouchure hole length (axial), m")
    hole_width: float = Field(mm(10.0), gt=0.0, description="Embouchure hole width, m")
    riser_height: float = Field(mm(5.0), gt=0.0, description="Embouchure chimney height, m")
    cork_distance: float = Field(mm(17.0), ge=0.0, description="Hole centre to stopper, m")
    jet_length: float = Field(mm(7.0), gt=0.0, description="Lip-to-edge jet length, m")
    lip_coverage: float = Field(0.25, ge=0.0, lt=1.0, description="Fraction of hole covered")


class SingleReed(_ExcitationBase):
    """Single beating reed on a mouthpiece (clarinet, saxophone).

    ``x = 0`` is where the mouthpiece bore joins the instrument bore. The mouthpiece cavity is
    lumped as ``mouthpiece_volume``; the reed is a damped mass-spring.
    """

    sounds_at: ClassVar[Literal["minima", "maxima"]] = "maxima"
    kind: Literal["single_reed"] = "single_reed"
    mouthpiece_volume: float = Field(1.1e-5, gt=0.0, description="Mouthpiece cavity volume, m^3")
    tip_opening: float = Field(mm(1.0), gt=0.0, description="Reed tip opening at rest, m")
    reed_width: float = Field(mm(13.0), gt=0.0, description="Effective reed width, m")
    reed_stiffness: float = Field(8.0e6, gt=0.0, description="Reed stiffness per area, Pa/m")
    reed_frequency: float = Field(2500.0, gt=0.0, description="Reed resonance frequency, Hz")
    reed_damping: float = Field(0.4, gt=0.0, description="Reed damping ratio (dimensionless)")


class DoubleReed(_ExcitationBase):
    """Double reed on a staple (oboe, bassoon-like).

    ``x = 0`` is where the staple joins the instrument bore. The staple is a narrow cone of
    ``staple_length`` from ``staple_tip_radius`` to the bore; the reed blades are lumped.
    """

    sounds_at: ClassVar[Literal["minima", "maxima"]] = "maxima"
    kind: Literal["double_reed"] = "double_reed"
    staple_length: float = Field(mm(47.0), gt=0.0, description="Staple length, m")
    staple_tip_radius: float = Field(mm(0.6), gt=0.0, description="Staple radius at reed end, m")
    reed_volume: float = Field(2.0e-7, gt=0.0, description="Air volume inside the reed blades, m^3")
    tip_opening: float = Field(mm(0.4), gt=0.0, description="Reed tip opening at rest, m")
    reed_width: float = Field(mm(7.0), gt=0.0, description="Reed tip width, m")
    reed_stiffness: float = Field(2.0e7, gt=0.0, description="Reed stiffness per area, Pa/m")
    reed_frequency: float = Field(1500.0, gt=0.0, description="Reed resonance frequency, Hz")
    reed_damping: float = Field(0.3, gt=0.0, description="Reed damping ratio (dimensionless)")


Excitation = Annotated[Fipple | AirJet | SingleReed | DoubleReed, Field(discriminator="kind")]
"""Discriminated union of all excitation models (``kind`` field)."""

ExcitationKind = Literal["fipple", "air_jet", "single_reed", "double_reed"]

EXCITATION_CLASSES: dict[str, type[Fipple | AirJet | SingleReed | DoubleReed]] = {
    "fipple": Fipple,
    "air_jet": AirJet,
    "single_reed": SingleReed,
    "double_reed": DoubleReed,
}
