"""CAD generation and export (Phase 4).

**Interface stub.** Requires the ``cad`` extra (``uv sync --extra cad``): manifold3d, trimesh,
build123d. Heavy imports must stay inside functions so ``import resonant.cad`` is cheap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from resonant.geometry.instrument import Instrument

__all__ = ["build_solid", "export_stl"]


def build_solid(instrument: Instrument, **options: Any) -> Any:
    """Build a watertight solid of the instrument body (bore subtracted, holes cut).

    Args:
        instrument: the geometry (SI units; convert to mm for the mesh/CAD kernel if needed,
            and document the output unit).
        **options: implementation-defined (resolution, segmentation, ...).

    Returns:
        A solid/mesh object (expected: ``trimesh.Trimesh`` in millimetres).
    """
    raise NotImplementedError("CAD generation not implemented yet (Phase 4)")


def export_stl(instrument: Instrument, path: str | Path, **options: Any) -> Path:
    """Build the solid and write it as an STL file (millimetres). Returns the written path."""
    raise NotImplementedError("CAD export not implemented yet (Phase 4)")
