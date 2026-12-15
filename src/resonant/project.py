"""Project files: a versioned, plain-text record of a design (TOML or JSON).

A :class:`Project` holds the targets, the instrument geometry (once designed), the physical
conditions, optimizer settings and metadata. Files carry a top-level integer
``schema_version``; older files are upgraded on load by the functions in :data:`MIGRATIONS`.

File format notes:
* The format is chosen from the extension: ``.toml`` or ``.json``.
* All lengths are in metres (SI), angles in radians, as in the in-memory models.
* TOML cannot represent ``None``; unset optional fields are simply omitted.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import tomli_w
from pydantic import BaseModel, ConfigDict, Field

from resonant import __version__
from resonant.geometry.instrument import Instrument
from resonant.optimize.settings import OptimizerSettings
from resonant.physics.air import PhysicalConditions
from resonant.targets import TargetSpec

#: Current project schema version. Bump it and add a migration when the schema changes
#: incompatibly.
SCHEMA_VERSION = 3

Migration = Callable[[dict[str, Any]], dict[str, Any]]

#: ``MIGRATIONS[n]`` upgrades a raw dict from schema version ``n`` to ``n + 1``.
MIGRATIONS: dict[int, Migration] = {}


def _v1_to_v2(data: dict[str, Any]) -> dict[str, Any]:
    """v2 adds the optional ``calibration`` profile name (absent = uncalibrated model)."""
    return data


MIGRATIONS[1] = _v1_to_v2


def _v2_to_v3(data: dict[str, Any]) -> dict[str, Any]:
    """v3 adds ``optimizer.design_fingerings`` (default on: the optimizer chooses the chart).

    Older files were written with a hand-chosen chart, so they keep it: the flag is set off
    unless the file already gives it.
    """
    opt = dict(data.get("optimizer") or {})
    opt.setdefault("design_fingerings", False)
    data["optimizer"] = opt
    return data


MIGRATIONS[2] = _v2_to_v3


def _now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class Metadata(BaseModel):
    """Descriptive information about a project."""

    model_config = ConfigDict(extra="forbid")
    name: str = "untitled"
    description: str = ""
    author: str = ""
    created: str = Field(default_factory=_now, description="ISO 8601 timestamp")
    modified: str = Field(default_factory=_now, description="ISO 8601 timestamp")
    resonant_version: str = __version__
    tags: list[str] = Field(default_factory=list)


class Project(BaseModel):
    """A Resonant design project."""

    model_config = ConfigDict(extra="forbid")
    schema_version: int = SCHEMA_VERSION
    metadata: Metadata = Field(default_factory=Metadata)
    targets: TargetSpec
    instrument: Instrument | None = None
    conditions: PhysicalConditions = Field(default_factory=PhysicalConditions)
    optimizer: OptimizerSettings = Field(default_factory=OptimizerSettings)
    calibration: str | None = Field(
        None,
        description="Name of a calibration profile (resonant.calibration) applied by analyze",
    )

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible dict without ``None`` values."""
        return self.model_dump(mode="json", exclude_none=True)

    def dumps(self, fmt: str = "toml") -> str:
        """Serialise to a ``"toml"`` or ``"json"`` string."""
        data = self.to_dict()
        if fmt == "toml":
            return tomli_w.dumps(data)
        if fmt == "json":
            return json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        raise ValueError(f"unknown format {fmt!r}")

    @classmethod
    def loads(cls, text: str, fmt: str = "toml") -> Project:
        """Parse a ``"toml"`` or ``"json"`` string (migrating old schema versions)."""
        if fmt == "toml":
            data = tomllib.loads(text)
        elif fmt == "json":
            data = json.loads(text)
        else:
            raise ValueError(f"unknown format {fmt!r}")
        return cls.model_validate(migrate(data))

    def save(self, path: str | Path, *, touch: bool = True) -> Path:
        """Write the project to ``path`` (format from extension). Updates ``modified``."""
        p = Path(path)
        if touch:
            self.metadata.modified = _now()
        p.write_text(self.dumps(_format_for(p)), encoding="utf-8")
        return p


def load(path: str | Path) -> Project:
    """Load a project file (``.toml`` or ``.json``)."""
    p = Path(path)
    return Project.loads(p.read_text(encoding="utf-8"), _format_for(p))


def save(project: Project, path: str | Path) -> Path:
    """Save ``project`` to ``path``; see :meth:`Project.save`."""
    return project.save(path)


def migrate(data: dict[str, Any]) -> dict[str, Any]:
    """Upgrade a raw project dict to :data:`SCHEMA_VERSION` by chaining :data:`MIGRATIONS`.

    Files without ``schema_version`` are treated as version 1. Files from a newer Resonant
    (version > current) are rejected.
    """
    version = int(data.get("schema_version", 1))
    if version > SCHEMA_VERSION:
        raise ValueError(
            f"project schema_version {version} is newer than supported ({SCHEMA_VERSION}); "
            "upgrade Resonant"
        )
    while version < SCHEMA_VERSION:
        if version not in MIGRATIONS:
            raise ValueError(f"no migration from schema_version {version}")
        data = MIGRATIONS[version](dict(data))
        version += 1
        data["schema_version"] = version
    data.setdefault("schema_version", SCHEMA_VERSION)
    return data


def _format_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".toml":
        return "toml"
    if ext == ".json":
        return "json"
    raise ValueError(f"unsupported project file extension {ext!r} (use .toml or .json)")
