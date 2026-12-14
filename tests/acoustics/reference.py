"""Helpers to rebuild the OpenWInD reference cases (tests/data/openwind_reference.npz)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from resonant.acoustics import AcousticModel
from resonant.geometry.flat import InstrumentParams
from resonant.physics.air import AirProperties

DATA = Path(__file__).resolve().parents[1] / "data" / "openwind_reference.npz"
CASES = ("cylinder", "cone", "flute_like", "clarinet_like")


def load() -> Any:
    return np.load(DATA, allow_pickle=False)


def reference_air(ref: Any) -> AirProperties:
    """AirProperties with the exact constants OpenWInD used."""
    c, rho, mu, kappa, gamma, cp = (float(v) for v in ref["air"])
    a = jnp.asarray
    return AirProperties(
        temperature=a(298.15),
        pressure=a(101325.0),
        c=a(c),
        rho=a(rho),
        mu=a(mu),
        kappa=a(kappa),
        gamma=a(gamma),
        cp=a(cp),
        prandtl=a(mu * cp / kappa),
        water_fraction=a(0.0),
    )


def subdivide(bore: np.ndarray, max_length: float | None) -> np.ndarray:
    """Split frusta (rows x0, x1, r0, r1) into pieces no longer than ``max_length``."""
    if max_length is None:
        return bore
    rows = []
    for x0, x1, r0, r1 in bore:
        n = max(1, int(np.ceil((x1 - x0) / max_length)))
        xs = np.linspace(x0, x1, n + 1)
        rs = np.linspace(r0, r1, n + 1)
        rows += [(xs[i], xs[i + 1], rs[i], rs[i + 1]) for i in range(n)]
    return np.asarray(rows)


def case_params(
    ref: Any, name: str, max_length: float | None = 0.05
) -> tuple[InstrumentParams, np.ndarray]:
    """``(params, fingerings)`` of a reference case."""
    bore = subdivide(np.asarray(ref[f"{name}/bore"]), max_length)
    holes = np.asarray(ref[f"{name}/holes"]).reshape(-1, 3)
    a = jnp.asarray
    rad = holes[:, 1]
    params = InstrumentParams(
        bore_x=a(np.concatenate([bore[:, 0], bore[-1:, 1]])),
        bore_r0=a(bore[:, 2]),
        bore_r1=a(bore[:, 3]),
        hole_x=a(holes[:, 0]),
        hole_radius=a(rad),
        hole_inner_radius=a(rad),
        hole_chimney=a(holes[:, 2]),
        hole_tilt=a(np.zeros_like(rad)),
        hole_azimuth=a(np.zeros_like(rad)),
        hole_pad_height=a(np.zeros_like(rad)),
        hole_pad_radius=a(np.zeros_like(rad)),
        outer_radius=a(0.02),
        excitation={},
    )
    fings = np.asarray(ref[f"{name}/fingerings"], dtype=float)
    fings = fings.reshape(max(fings.shape[0], 1), holes.shape[0])
    return params, fings


def matched_model(ref: Any, name: str) -> AcousticModel:
    """Sub-models matching the OpenWInD options used to generate the reference."""
    hole_rad = str(ref[f"{name}/hole_radiation"])
    return AcousticModel(
        hole_corrections="dalmont_2002",
        matching_volume="nederveen",
        hole_radiation="flanged" if hole_rad.startswith("flanged") else "unflanged",
        foot_radiation="unflanged",
    )


def crossings(f: Any, z: Any) -> tuple[Any, Any]:
    """Interpolated zero crossings of arg Z: (upward = minima, downward = maxima)."""
    ph = np.angle(z)
    up = np.where((ph[:-1] < 0) & (ph[1:] >= 0))[0]
    dn = np.where((ph[:-1] > 0) & (ph[1:] <= 0))[0]

    def interp(idx: Any) -> Any:
        return f[idx] - ph[idx] * (f[idx + 1] - f[idx]) / (ph[idx + 1] - ph[idx])

    return interp(up), interp(dn)


def cents(f: Any, ref: Any) -> Any:
    return 1200.0 * np.log2(np.asarray(f) / np.asarray(ref))
