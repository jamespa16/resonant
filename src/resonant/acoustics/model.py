"""Static choices of sub-models for the forward acoustic model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = ["DEFAULT_MODEL", "AcousticModel"]


@dataclass(frozen=True)
class AcousticModel:
    """Sub-model selection (hashable; pass as a static ``jit`` argument).

    Attributes:
        hole_corrections: tone-hole length corrections. ``"lefebvre_scavone_2012"`` (default;
            FEM-fitted inner and separate open/closed series corrections, Lefebvre & Scavone
            2012) or ``"dalmont_2002"`` (inner ``b(0.82 - 0.193δ - 1.09δ² + 1.27δ³ - 0.71δ⁴)``
            and series ``bδ²(-0.37 + 0.087δ)`` for both states, Dalmont et al. 2002 / Dubos
            et al. 1999; the model used by OpenWInD's T-joint, kept for cross-validation).
        matching_volume: ``"drilled"`` (default; ``t b² / (8a(a+t))``, Lefebvre 2011),
            ``"nederveen"`` (``bδ(1 + 0.207δ³)/8``, Nederveen et al. 1998) or ``"none"``.
        hole_radiation: radiation at the outer end of open holes: ``"thick_flange"``
            (default; flanged Silva fit with the Dalmont et al. 2001 cylinder-flange length
            correction), ``"flanged"`` or ``"unflanged"`` (Silva et al. 2009).
        foot_radiation: ``"unflanged"`` (default) or ``"flanged"`` at the bore's foot.
        lossy: visco-thermal losses in all ducts (default ``True``).
    """

    hole_corrections: Literal["lefebvre_scavone_2012", "dalmont_2002"] = "lefebvre_scavone_2012"
    matching_volume: Literal["drilled", "nederveen", "none"] = "drilled"
    hole_radiation: Literal["thick_flange", "flanged", "unflanged"] = "thick_flange"
    foot_radiation: Literal["unflanged", "flanged"] = "unflanged"
    lossy: bool = True


DEFAULT_MODEL = AcousticModel()
