"""Measurement data model and file format for the physical validation loop.

A :class:`MeasurementSet` is a TOML (or JSON) sidecar next to a project, e.g.
``whistle.measurements.toml``. It records the print metadata, a hash of the design that was
printed, per-note pitch measurements and optional impedance curves (CSV files referenced
relatively; see ``docs/impedance-rig.md``).

Importers: :func:`import_frequency_csv` (``note,frequency_hz[,temperature_c]``) and
:func:`import_cents_csv` (tuner-app style ``note,cents``).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

import numpy as np
import tomli_w
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from resonant.geometry.instrument import Instrument

__all__ = [
    "ImpedanceMeasurement",
    "MeasurementSet",
    "PitchMeasurement",
    "PrintMetadata",
    "design_hash",
    "import_cents_csv",
    "import_frequency_csv",
    "load_impedance_csv",
    "normalize_note",
]

SCHEMA_VERSION = 1


def design_hash(instrument: Instrument) -> str:
    """Short hash of the instrument geometry (name excluded), linking measurements to a design."""
    data = instrument.model_dump(mode="json", exclude={"name"})
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


class PrintMetadata(BaseModel):
    """How the measured instrument was made."""

    model_config = ConfigDict(extra="forbid")
    printer: str = ""
    material: str = ""
    process: str = ""
    layer_height_mm: float | None = Field(None, gt=0.0)
    nozzle_mm: float | None = Field(None, gt=0.0)
    post_processing: list[str] = Field(default_factory=list)
    reamed: bool | None = None
    sealed: bool | None = None
    notes: str = ""


class PitchMeasurement(BaseModel):
    """One measured note.

    Give ``frequency_hz`` and/or ``cents`` (deviation from the design target of ``note``;
    converted with :meth:`frequency`). ``pattern`` / ``resonance`` disambiguate repeated notes
    in the fingering chart.
    """

    model_config = ConfigDict(extra="forbid")
    note: str
    frequency_hz: float | None = Field(None, gt=0.0)
    cents: float | None = None
    pattern: str | None = None
    resonance: int | None = Field(None, ge=1)
    blowing: str = "normal"
    temperature_c: float | None = Field(None, ge=-20.0, le=60.0)
    relative_humidity: float | None = Field(None, ge=0.0, le=1.0)
    player: str = ""
    sigma_cents: float | None = Field(None, gt=0.0, description="Measurement scatter, cents")
    notes: str = ""

    @model_validator(mode="after")
    def _need_value(self) -> Self:
        if self.frequency_hz is None and self.cents is None:
            raise ValueError(f"pitch measurement of {self.note} needs frequency_hz or cents")
        return self

    def frequency(self, target_hz: float | None = None) -> float:
        """Measured frequency, Hz (from ``cents`` and the note's target if no Hz were given)."""
        if self.frequency_hz is not None:
            return self.frequency_hz
        if target_hz is None or self.cents is None:
            raise ValueError(f"cannot resolve {self.note}: cents given but no target frequency")
        return float(target_hz * 2.0 ** (self.cents / 1200.0))


class ImpedanceMeasurement(BaseModel):
    """A measured Z(f) of one fingering (CSV file, relative to the measurement file)."""

    model_config = ConfigDict(extra="forbid")
    file: str
    note: str | None = None
    pattern: str | None = None
    temperature_c: float | None = Field(None, ge=-20.0, le=60.0)
    relative_humidity: float | None = Field(None, ge=0.0, le=1.0)
    notes: str = ""


class MeasurementSet(BaseModel):
    """All measurements of one printed instrument."""

    model_config = ConfigDict(extra="forbid")
    schema_version: int = SCHEMA_VERSION
    created: str = Field(
        default_factory=lambda: datetime.now(UTC).replace(microsecond=0).isoformat()
    )
    design_hash: str | None = None
    instrument_name: str = ""
    print: PrintMetadata = Field(default_factory=PrintMetadata)
    pitches: list[PitchMeasurement] = Field(default_factory=list)
    impedances: list[ImpedanceMeasurement] = Field(default_factory=list)
    _base_dir: Path = PrivateAttr(default_factory=Path)

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)

    def dumps(self, fmt: str = "toml") -> str:
        if fmt == "toml":
            return tomli_w.dumps(self.to_dict())
        if fmt == "json":
            return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
        raise ValueError(f"unknown format {fmt!r}")

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.dumps(_fmt(p)), encoding="utf-8")
        self._base_dir = p.parent
        return p

    @classmethod
    def load(cls, path: str | Path) -> MeasurementSet:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        data = tomllib.loads(text) if _fmt(p) == "toml" else json.loads(text)
        if int(data.get("schema_version", 1)) > SCHEMA_VERSION:
            raise ValueError("measurement file is newer than supported; upgrade Resonant")
        ms = cls.model_validate(data)
        ms._base_dir = p.parent
        return ms

    def load_impedance(
        self, m: ImpedanceMeasurement
    ) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
        """Read the CSV of an impedance measurement: ``(freqs_hz, Z)``."""
        return load_impedance_csv(self._base_dir / m.file)

    def check_design(self, instrument: Instrument) -> str | None:
        """Warning text if the measurements were taken on a different design, else ``None``."""
        if self.design_hash is None:
            return None
        h = design_hash(instrument)
        if h != self.design_hash:
            return (
                f"design hash mismatch: measurements are for {self.design_hash}, the project "
                f"instrument is {h} (geometry changed since printing?)"
            )
        return None


def _fmt(p: Path) -> str:
    ext = p.suffix.lower()
    if ext in (".toml", ".json"):
        return ext[1:]
    raise ValueError(f"unsupported measurement file extension {ext!r} (use .toml or .json)")


_NUM = r"[-+]?\d+(?:[.,]\d+)?"


def normalize_note(text: str) -> str:
    """Normalise a note label from a tuner app (``D♯5``, ``Db 4``, ``f#5``) to ``D#5`` style."""
    t = text.strip().replace("♯", "#").replace("♭", "b").replace(" ", "")
    m = re.fullmatch(r"([A-Ga-g])([#bx]{0,2})(-?\d+)", t)
    if not m:
        raise ValueError(f"cannot parse note name {text!r}")
    return f"{m.group(1).upper()}{m.group(2)}{m.group(3)}"


def _rows(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        sample = fh.read(2048)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = [
            [c.strip() for c in r] for r in csv.reader(fh, dialect) if any(c.strip() for c in r)
        ]
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def _number(text: str) -> float:
    m = re.search(_NUM, text)
    if not m:
        raise ValueError(f"no number in {text!r}")
    return float(m.group(0).replace(",", "."))


def _is_header(row: list[str]) -> bool:
    try:
        normalize_note(row[0])
    except ValueError:
        return True
    return False


def _import(path: str | Path, kind: str, **meta: Any) -> MeasurementSet:
    p = Path(path)
    rows = _rows(p)
    cols: dict[str, int] = {}
    if _is_header(rows[0]):
        head = [h.lower() for h in rows[0]]
        rows = rows[1:]
        for i, h in enumerate(head):
            if h.startswith("note"):
                cols["note"] = i
            elif h.startswith(("freq", "hz")):
                cols["value"] = i if kind == "frequency" else cols.get("value", -1)
            elif h.startswith("cent"):
                cols["value"] = i if kind == "cents" else cols.get("value", -1)
            elif h.startswith("temp"):
                cols["temp"] = i
    cols.setdefault("note", 0)
    if cols.get("value", -1) < 0:
        cols["value"] = 1
    if "temp" not in cols and rows and len(rows[0]) >= 3:
        cols["temp"] = 2
    out: list[PitchMeasurement] = []
    for r in rows:
        note = normalize_note(r[cols["note"]])
        val = _number(r[cols["value"]])
        temp = None
        if "temp" in cols and len(r) > cols["temp"] and r[cols["temp"]]:
            temp = _number(r[cols["temp"]])
        if kind == "frequency":
            out.append(PitchMeasurement(note=note, frequency_hz=val, temperature_c=temp))
        else:
            out.append(PitchMeasurement(note=note, cents=val, temperature_c=temp))
    pm = meta.pop("print", None)
    ms = MeasurementSet(pitches=out, **meta)
    if isinstance(pm, PrintMetadata):
        ms.print = pm
    return ms


def import_frequency_csv(path: str | Path, **meta: Any) -> MeasurementSet:
    """Import ``note,frequency_hz[,temperature_c]`` rows (header optional)."""
    return _import(path, "frequency", **meta)


def import_cents_csv(path: str | Path, **meta: Any) -> MeasurementSet:
    """Import tuner-app style ``note,cents[,temperature_c]`` rows (header optional).

    ``cents`` is the deviation from the note's *design target*; units like ``+12c`` or
    ``-7 ct`` are accepted. Frequencies are resolved later using the project's targets.
    """
    return _import(path, "cents", **meta)


def load_impedance_csv(path: str | Path) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Read ``f_hz,re,im`` or ``f_hz,mag,phase_deg`` (Z in Pa·s/m^3) from a CSV file."""
    p = Path(path)
    rows = _rows(p)
    head = [h.lower() for h in rows[0]]
    try:
        float(rows[0][0].replace(",", "."))
        head = []
    except ValueError:
        rows = rows[1:]
    data = np.array([[float(c.replace(",", ".")) for c in r[:3]] for r in rows])
    f = data[:, 0]
    if head and any("phase" in h or "deg" in h for h in head):
        z = data[:, 1] * np.exp(1j * np.deg2rad(data[:, 2]))
    else:
        z = data[:, 1] + 1j * data[:, 2]
    order = np.argsort(f)
    if not np.all(np.isfinite(z)) or np.any(f <= 0) or math.isnan(float(f.sum())):
        raise ValueError(f"{p}: non-finite or non-positive entries")
    return f[order].astype(np.float64), z[order].astype(np.complex128)
