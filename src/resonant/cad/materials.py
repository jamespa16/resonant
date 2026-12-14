"""Printing materials and process corrections (FDM vs resin).

All numbers are **typical starting values** for a well-tuned 0.4 mm-nozzle FDM printer or a
consumer MSLA resin printer. They are not measurements of any specific machine: print a
calibration coupon (holes of several diameters) and override with :func:`custom_material`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

Process = Literal["FDM", "SLA"]


@dataclass(frozen=True)
class Material:
    """A print material / process pair.

    Attributes:
        name: e.g. ``"PLA"``.
        process: ``"FDM"`` (extruded) or ``"SLA"`` (resin).
        hole_offset_base_mm: constant diameter increase applied to holes (they print undersize).
        hole_offset_per_mm: additional increase proportional to the nominal diameter.
        hole_offset_max_mm: cap on the total offset.
        min_wall_mm: smallest reliable wall thickness.
        min_feature_mm: smallest reliable hole / slot / gap.
        joint_clearance_mm: radial clearance for sliding tenon/socket joints.
    """

    name: str
    process: Process
    hole_offset_base_mm: float
    hole_offset_per_mm: float
    hole_offset_max_mm: float
    min_wall_mm: float
    min_feature_mm: float
    joint_clearance_mm: float

    def hole_offset_mm(self, diameter_mm: float) -> float:
        """Diameter increase (mm) so that a hole of nominal ``diameter_mm`` prints to size."""
        off = self.hole_offset_base_mm + self.hole_offset_per_mm * diameter_mm
        return min(max(off, 0.0), self.hole_offset_max_mm)

    def compensated_diameter_mm(self, diameter_mm: float) -> float:
        return diameter_mm + self.hole_offset_mm(diameter_mm)


MATERIALS: dict[str, Material] = {
    m.name: m
    for m in (
        Material("PLA", "FDM", 0.15, 0.015, 0.4, 1.2, 0.8, 0.20),
        Material("PETG", "FDM", 0.20, 0.020, 0.5, 1.2, 0.8, 0.25),
        Material("ABS", "FDM", 0.25, 0.025, 0.6, 1.2, 0.8, 0.25),
        Material("RESIN", "SLA", 0.05, 0.005, 0.15, 0.8, 0.4, 0.10),
    )
}
MATERIALS["SLA"] = MATERIALS["RESIN"]


def get_material(material: str | Material) -> Material:
    """Look up a material by (case-insensitive) name, or pass a :class:`Material` through."""
    if isinstance(material, Material):
        return material
    try:
        return MATERIALS[material.upper()]
    except KeyError:
        raise ValueError(f"unknown material {material!r}; known: {sorted(MATERIALS)}") from None


def custom_material(base: str | Material, **changes: float | str) -> Material:
    """Copy of ``base`` with some fields replaced (e.g. calibrated hole offsets)."""
    return replace(get_material(base), **changes)  # type: ignore[arg-type]
