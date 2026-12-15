"""Material and process database with acoustic fields (extends :mod:`resonant.cad.materials`).

The built-in table is ``data/materials.toml``; users add or override entries in
``~/.config/resonant/materials.toml`` (``$RESONANT_CONFIG_DIR``). Every acoustic value carries
a provenance flag (``unmeasured`` / ``typical`` / ``measured``); the shipped numbers are
``unmeasured`` placeholders, not measurements.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from resonant.calibration.profile import CalibrationProfile, config_dir

__all__ = [
    "BUILTIN_DB_PATH",
    "MaterialAcoustics",
    "acoustic_material",
    "default_profile",
    "default_profile_by_name",
    "load_material_db",
    "user_db_path",
]

BUILTIN_DB_PATH = Path(__file__).parent / "data" / "materials.toml"


@dataclass(frozen=True)
class MaterialAcoustics:
    """Acoustic data of one material / process.

    Attributes:
        name: upper-case key, e.g. ``"PLA"``.
        process: ``"FDM"`` or ``"SLA"`` (free text for user entries).
        loss_multiplier: effective wall-loss multiplier (1.0 = smooth wall).
        provenance: ``"unmeasured"``, ``"typical"`` or ``"measured"``.
        roughness_note: free-text notes about the surface.
        default_profile: name of the default calibration profile.
        source: ``"builtin"`` or the path of the user file that defined it.
    """

    name: str
    process: str
    loss_multiplier: float
    provenance: str
    roughness_note: str
    default_profile: str
    source: str = "builtin"


def user_db_path() -> Path:
    return config_dir() / "materials.toml"


def _read(path: Path, source: str) -> dict[str, MaterialAcoustics]:
    data: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    out: dict[str, MaterialAcoustics] = {}
    for name, e in data.get("materials", {}).items():
        key = str(name).upper()
        out[key] = MaterialAcoustics(
            name=key,
            process=str(e.get("process", "FDM")),
            loss_multiplier=float(e.get("loss_multiplier", 1.0)),
            provenance=str(e.get("provenance", "unmeasured")),
            roughness_note=str(e.get("roughness_note", "")),
            default_profile=str(e.get("default_profile", f"{key}-default")),
            source=source,
        )
    return out


def load_material_db(user_path: Path | None = None) -> dict[str, MaterialAcoustics]:
    """Built-in entries overlaid with the user's file (``user_path`` or :func:`user_db_path`)."""
    db = _read(BUILTIN_DB_PATH, "builtin")
    up = user_path if user_path is not None else user_db_path()
    if up.exists():
        db.update(_read(up, str(up)))
    return db


def acoustic_material(name: str, user_path: Path | None = None) -> MaterialAcoustics:
    db = load_material_db(user_path)
    try:
        return db[name.upper()]
    except KeyError:
        raise ValueError(f"unknown material {name!r}; known: {sorted(db)}") from None


def default_profile(name: str, layer_height_mm: float | None = None) -> CalibrationProfile:
    """Unfitted starting profile for a material (``loss_scale`` = the DB multiplier)."""
    m = acoustic_material(name)
    return CalibrationProfile(
        name=m.default_profile,
        description=f"Default for {m.name} ({m.process}); loss multiplier is {m.provenance}.",
        provenance="fitted" if m.provenance == "measured" else "unmeasured",
        loss_scale=m.loss_multiplier,
        material=m.name,
        process=m.process,
        layer_height_mm=layer_height_mm,
    )


def default_profile_by_name(profile_name: str) -> CalibrationProfile | None:
    """The default profile whose name matches (``"PLA-default"``), or ``None``."""
    for m in load_material_db().values():
        if m.default_profile == profile_name:
            return default_profile(m.name)
    return None
