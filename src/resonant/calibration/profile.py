"""Model-correction factors, calibration profiles and corrected forward-model wrappers.

The five correction factors (:class:`ModelCorrections`, a JAX pytree, all differentiable):

``loss_scale``
    Effective multiplier on the visco-thermal wall losses (rough printed surfaces damp more).
    Implemented as a transformation of the air properties, with no acoustics hook: the
    viscous and thermal boundary-layer thicknesses scale with ``sqrt(mu)`` and
    ``sqrt(kappa)``, so ``mu -> mu s^2`` and ``kappa -> kappa s^2`` multiplies the boundary
    layer thickness (and, in the wide-tube limit, the attenuation) by ``s``.
``hole_correction_scale``
    Multiplier on the tone-hole length corrections (``hole_correction_scale`` hook of
    :func:`resonant.acoustics.playing_frequencies`).
``excitation_scale``
    Multiplier on the window/embouchure end corrections (fipple, air jet) or on the
    mouthpiece/reed volumes (reeds) (``excitation_scale`` hook).
``hole_diameter_offset``
    Added to every hole diameter, m (negative: printed holes come out undersize). A pure
    geometry transformation of :class:`~resonant.geometry.flat.InstrumentParams`.
``bore_radius_offset``
    Added to every bore radius, m (print error / reaming). A pure geometry transformation.
"""

from __future__ import annotations

import os
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple

import jax.numpy as jnp
import tomli_w
from jax import Array
from pydantic import BaseModel, ConfigDict, Field

from resonant.acoustics import DEFAULT_MODEL, AcousticModel, playing_frequencies
from resonant.acoustics.tmm import input_impedance_batch
from resonant.geometry.flat import InstrumentParams, InstrumentSpec
from resonant.physics.air import AirProperties

__all__ = [
    "IDENTITY",
    "CalibrationProfile",
    "ModelCorrections",
    "apply_corrections",
    "config_dir",
    "corrected_input_impedance",
    "corrected_playing_frequencies",
    "list_profiles",
    "load_profile",
    "profile_search_dirs",
    "resolve_profile",
    "save_profile",
]

#: Smallest allowed hole radius after applying an offset, m.
MIN_HOLE_RADIUS = 1e-4
MIN_BORE_RADIUS = 1e-4


class ModelCorrections(NamedTuple):
    """Correction factors of the forward model (JAX pytree of 0-d arrays; SI units)."""

    loss_scale: Array | float = 1.0
    hole_correction_scale: Array | float = 1.0
    excitation_scale: Array | float = 1.0
    hole_diameter_offset: Array | float = 0.0
    bore_radius_offset: Array | float = 0.0


IDENTITY = ModelCorrections()


def scale_losses(air: AirProperties, loss_scale: Array | float) -> AirProperties:
    """Air with wall losses multiplied (see module docstring); Prandtl number unchanged."""
    s2 = jnp.asarray(loss_scale) ** 2
    return air._replace(mu=air.mu * s2, kappa=air.kappa * s2)


def apply_corrections(
    params: InstrumentParams, air: AirProperties, c: ModelCorrections
) -> tuple[InstrumentParams, AirProperties]:
    """Apply the geometric and loss corrections; returns ``(params', air')``."""
    dr = 0.5 * jnp.asarray(c.hole_diameter_offset)
    db = jnp.asarray(c.bore_radius_offset)
    p = params._replace(
        bore_r0=jnp.maximum(params.bore_r0 + db, MIN_BORE_RADIUS),
        bore_r1=jnp.maximum(params.bore_r1 + db, MIN_BORE_RADIUS),
        hole_radius=jnp.maximum(params.hole_radius + dr, MIN_HOLE_RADIUS),
        hole_inner_radius=jnp.maximum(params.hole_inner_radius + dr, MIN_HOLE_RADIUS),
    )
    return p, scale_losses(air, c.loss_scale)


def corrected_playing_frequencies(
    params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: Array,
    air: AirProperties,
    corrections: ModelCorrections = IDENTITY,
    *,
    resonances: Array | None = None,
    model: AcousticModel = DEFAULT_MODEL,
) -> Array:
    """:func:`~resonant.acoustics.playing_frequencies` with calibration corrections applied.

    Differentiable w.r.t. ``params`` and every entry of ``corrections``.
    """
    p, a = apply_corrections(params, air, corrections)
    return playing_frequencies(
        p,
        spec,
        fingerings,
        a,
        resonances=resonances,
        model=model,
        hole_correction_scale=corrections.hole_correction_scale,
        excitation_scale=corrections.excitation_scale,
    )


def corrected_input_impedance(
    params: InstrumentParams,
    fingerings: Array,
    freqs: Array,
    air: AirProperties,
    corrections: ModelCorrections = IDENTITY,
    *,
    model: AcousticModel = DEFAULT_MODEL,
) -> Array:
    """Bare-bore input impedance ``(N, F)`` with calibration corrections applied."""
    p, a = apply_corrections(params, air, corrections)
    return input_impedance_batch(
        p,
        fingerings,
        freqs,
        a,
        model=model,
        hole_correction_scale=corrections.hole_correction_scale,
    )


Provenance = Literal["fitted", "typical", "unmeasured", "manual"]


class CalibrationProfile(BaseModel):
    """A named set of model corrections for one material / process / printer combination.

    Offsets are in mm in files. ``uncertainty`` holds 1-sigma standard deviations of the fitted
    values (same keys / units as the value fields) when the profile came from a fit.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    provenance: Provenance = "manual"
    loss_scale: float = Field(1.0, gt=0.0)
    hole_correction_scale: float = Field(1.0, gt=0.0)
    excitation_scale: float = Field(1.0, gt=0.0)
    hole_diameter_offset_mm: float = 0.0
    bore_radius_offset_mm: float = 0.0
    uncertainty: dict[str, float] = Field(default_factory=dict)
    unidentified: list[str] = Field(
        default_factory=list, description="factors the fit data could not determine"
    )
    material: str = ""
    process: str = ""
    layer_height_mm: float | None = None
    n_measurements: int = 0
    rms_cents_before: float | None = None
    rms_cents_after: float | None = None
    design_hash: str | None = None
    created: str = Field(
        default_factory=lambda: datetime.now(UTC).replace(microsecond=0).isoformat()
    )

    def corrections(self) -> ModelCorrections:
        return ModelCorrections(
            loss_scale=self.loss_scale,
            hole_correction_scale=self.hole_correction_scale,
            excitation_scale=self.excitation_scale,
            hole_diameter_offset=self.hole_diameter_offset_mm * 1e-3,
            bore_radius_offset=self.bore_radius_offset_mm * 1e-3,
        )

    def dumps(self) -> str:
        return tomli_w.dumps(self.model_dump(mode="json", exclude_none=True))

    @classmethod
    def loads(cls, text: str) -> CalibrationProfile:
        return cls.model_validate(tomllib.loads(text))


def config_dir() -> Path:
    """User configuration directory (``$RESONANT_CONFIG_DIR`` or ``~/.config/resonant``)."""
    env = os.environ.get("RESONANT_CONFIG_DIR")
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_CONFIG_HOME")
    return (Path(xdg) if xdg else Path.home() / ".config") / "resonant"


def profile_search_dirs(base_dir: str | Path | None = None) -> list[Path]:
    """Directories searched for ``NAME.toml`` profiles: next to the project, then the user's."""
    dirs: list[Path] = []
    if base_dir is not None:
        b = Path(base_dir)
        dirs += [b / "calibrations", b]
    dirs.append(config_dir() / "calibrations")
    return dirs


def save_profile(profile: CalibrationProfile, directory: str | Path) -> Path:
    """Write ``<directory>/<name>.toml`` (created if needed)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{profile.name}.toml"
    out.write_text(profile.dumps(), encoding="utf-8")
    return out


def load_profile(
    name_or_path: str | Path, base_dir: str | Path | None = None
) -> CalibrationProfile:
    """Load a profile by file path, or by name from :func:`profile_search_dirs`.

    Falls back to the material database's default (unmeasured/typical) profiles, e.g.
    ``"PLA-default"``.
    """
    p = Path(name_or_path)
    if p.suffix == ".toml" and p.exists():
        return CalibrationProfile.loads(p.read_text(encoding="utf-8"))
    name = str(name_or_path)
    for d in profile_search_dirs(base_dir):
        f = d / f"{name}.toml"
        if f.exists():
            return CalibrationProfile.loads(f.read_text(encoding="utf-8"))
    from resonant.calibration.materials import default_profile_by_name

    prof = default_profile_by_name(name)
    if prof is not None:
        return prof
    raise ValueError(
        f"calibration profile {name!r} not found (searched "
        f"{[str(d) for d in profile_search_dirs(base_dir)]})"
    )


def list_profiles(base_dir: str | Path | None = None) -> dict[str, Path]:
    """All profile files found in the search path (name -> path)."""
    out: dict[str, Path] = {}
    for d in reversed(profile_search_dirs(base_dir)):
        if d.is_dir():
            for f in sorted(d.glob("*.toml")):
                try:
                    data: dict[str, Any] = tomllib.loads(f.read_text(encoding="utf-8"))
                except (OSError, tomllib.TOMLDecodeError):
                    continue
                if "loss_scale" in data and "name" in data:
                    out[str(data["name"])] = f
    return out


def resolve_profile(
    project: Any, base_dir: str | Path | None = None, override: str | None = None
) -> CalibrationProfile | None:
    """Profile referenced by ``project.calibration`` (or ``override``), or ``None``."""
    name = override if override is not None else getattr(project, "calibration", None)
    if name is None:
        return None
    return load_profile(name, base_dir)
