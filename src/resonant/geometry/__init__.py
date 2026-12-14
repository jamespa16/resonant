"""Instrument geometry data model.

Pydantic models (validated, serialisable; SI units - metres and radians):

* :class:`Bore` of :class:`Cylinder` / :class:`Cone` / :class:`Spline` segments
* :class:`ToneHole`
* :data:`Excitation`: :class:`Fipple` | :class:`AirJet` | :class:`SingleReed` | :class:`DoubleReed`
* :class:`FingeringChart` of :class:`Fingering`
* :class:`Body`, :class:`Instrument`

and the flat JAX representation (:mod:`resonant.geometry.flat`): :class:`InstrumentParams`,
:class:`InstrumentSpec`, :func:`to_params`, :func:`from_params`, :func:`fingering_matrix`,
:func:`bore_radius_at`.
"""

from resonant.geometry.bore import Bore, BoreSegment, Cone, Cylinder, Frustum, Spline
from resonant.geometry.excitation import (
    AirJet,
    DoubleReed,
    Excitation,
    ExcitationKind,
    Fipple,
    SingleReed,
)
from resonant.geometry.fingering import Fingering, FingeringChart, parse_pattern
from resonant.geometry.flat import (
    InstrumentParams,
    InstrumentSpec,
    bore_radius_at,
    fingering_matrix,
    from_params,
    to_params,
)
from resonant.geometry.holes import ToneHole
from resonant.geometry.instrument import Body, Instrument

__all__ = [
    "AirJet",
    "Body",
    "Bore",
    "BoreSegment",
    "Cone",
    "Cylinder",
    "DoubleReed",
    "Excitation",
    "ExcitationKind",
    "Fingering",
    "FingeringChart",
    "Fipple",
    "Frustum",
    "Instrument",
    "InstrumentParams",
    "InstrumentSpec",
    "SingleReed",
    "Spline",
    "ToneHole",
    "bore_radius_at",
    "fingering_matrix",
    "from_params",
    "parse_pattern",
    "to_params",
]
