"""Generate OpenWInD reference impedances for the acoustics validation suite.

**Run this in a throwaway virtual environment, never in the project environment.** OpenWInD
(https://openwind.inria.fr) is GPL-licensed; Resonant (MIT) only uses its *results* as an
external reference. No OpenWInD code is copied or imported by the ``resonant`` package, and
OpenWInD is not a dependency. Example::

    uv venv /tmp/ow && VIRTUAL_ENV=/tmp/ow uv pip install openwind numpy
    /tmp/ow/bin/python validation/openwind_reference.py tests/data/openwind_reference.npz

The script computes the input impedance (``Z = p/U`` looking into the bore from ``x = 0``,
no excitation model) of four test instruments with OpenWInD's 1D finite-element solver and
stores, for each case and fingering, the resonance frequencies (phase zero crossings of
``Z``, upward = impedance minima, downward = maxima) extracted from a fine frequency grid,
together with a decimated copy of the curve, the geometry, the air constants used, and the
OpenWInD options, so that the Resonant side can rebuild the exact same problem.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

TEMPERATURE_C = 25.0
F_MIN, F_MAX, DF = 40.0, 4000.0, 0.25
N_COARSE = 400
OW_OPTIONS = {
    "losses": "bessel",
    "discontinuity_mass": False,
    "matching_volume": True,
    "compute_method": "FEM",
    "spherical_waves": False,
}


def cases() -> dict[str, dict[str, object]]:
    """Geometries in SI units. Bore = list of (x0, x1, r0, r1) frusta."""
    whistle_holes = [  # name, position, radius, chimney
        ("L1", 0.116, 3.25e-3, 3e-3),
        ("L2", 0.135, 3.5e-3, 3e-3),
        ("L3", 0.157, 3.0e-3, 3e-3),
        ("R1", 0.181, 3.25e-3, 3e-3),
        ("R2", 0.194, 3.5e-3, 3e-3),
        ("R3", 0.222, 3.0e-3, 3e-3),
    ]
    whistle_fing = []
    for k in range(7):
        whistle_fing.append([0.0] * (6 - k) + [1.0] * k)
    clar_holes = [
        ("h1", 0.420, 3.5e-3, 4.0e-3),
        ("h2", 0.455, 3.8e-3, 4.0e-3),
        ("h3", 0.490, 4.0e-3, 4.0e-3),
        ("h4", 0.525, 4.3e-3, 4.0e-3),
        ("reg", 0.150, 1.5e-3, 12.0e-3),  # register hole: small, long chimney
    ]
    clar_holes.sort(key=lambda h: h[1])
    clar_fing = [
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 1, 1, 1],
        [0, 1, 1, 1, 1],
        [1, 0, 0, 0, 0],  # register key open, all others closed
    ]
    return {
        "cylinder": {
            "bore": [(0.0, 0.6, 7.5e-3, 7.5e-3)],
            "holes": [],
            "fingerings": [[]],
            "hole_radiation": "unflanged_non_causal",
        },
        "cone": {
            "bore": [(0.0, 0.6, 5.0e-3, 25.0e-3)],
            "holes": [],
            "fingerings": [[]],
            "hole_radiation": "unflanged_non_causal",
        },
        "flute_like": {
            "bore": [(0.0, 0.262, 6.25e-3, 6.25e-3)],
            "holes": whistle_holes,
            "fingerings": whistle_fing,
            "hole_radiation": "flanged_non_causal",
        },
        "clarinet_like": {
            "bore": [(0.0, 0.54, 7.5e-3, 7.5e-3), (0.54, 0.60, 7.5e-3, 15.0e-3)],
            "holes": clar_holes,
            "fingerings": clar_fing,
            "hole_radiation": "flanged_non_causal",
        },
    }


def crossings(f: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear-interpolated zero crossings of arg(Z): (upward=minima, downward=maxima)."""
    ph = np.angle(z)
    up = np.where((ph[:-1] < 0) & (ph[1:] >= 0))[0]
    dn = np.where((ph[:-1] > 0) & (ph[1:] <= 0))[0]

    def interp(idx: np.ndarray) -> np.ndarray:
        return f[idx] - ph[idx] * (f[idx + 1] - f[idx]) / (ph[idx + 1] - ph[idx])

    return interp(up), interp(dn)


def main(out: str) -> None:
    import openwind
    from openwind import ImpedanceComputation
    from openwind.continuous.physics import Physics

    phys = Physics(TEMPERATURE_C)
    air = {
        k: float(np.atleast_1d(getattr(phys, k)(0.0))[0])
        for k in ("c", "rho", "mu", "kappa", "gamma", "Cp")
    }
    freqs = np.arange(F_MIN, F_MAX + DF / 2, DF)
    coarse = np.geomspace(F_MIN, F_MAX, N_COARSE)
    data: dict[str, object] = {
        "provenance": (
            f"OpenWInD {openwind.__version__} (GPL, used only as an external reference), "
            f"generated {datetime.now(UTC).isoformat(timespec='seconds')} by "
            f"validation/openwind_reference.py; options {OW_OPTIONS}, temperature "
            f"{TEMPERATURE_C} C, grid {F_MIN}-{F_MAX} Hz step {DF} Hz"
        ),
        "air": np.array([air[k] for k in ("c", "rho", "mu", "kappa", "gamma", "Cp")]),
        "coarse_freqs": coarse,
    }
    for name, case in cases().items():
        bore = [[*b, "linear"] for b in case["bore"]]  # type: ignore[attr-defined]
        holes = case["holes"]
        fings = np.asarray(case["fingerings"], dtype=float)
        hole_rows: list[list[object]] = [["label", "position", "radius", "length"]]
        hole_rows += [[h[0], h[1], h[2], h[3]] for h in holes]  # type: ignore[attr-defined]
        rad = {"bell": "unflanged_non_causal"}
        for h in holes:  # type: ignore[attr-defined]
            rad[h[0]] = case["hole_radiation"]  # type: ignore[assignment]
        mins_all, maxs_all, zc_all = [], [], []
        for row in fings:
            kwargs: dict[str, object] = {}
            if len(holes):  # type: ignore[arg-type]
                labels = [h[0] for h in holes]  # type: ignore[attr-defined]
                chart = [["label", "note"]] + [
                    [lab, "o" if o > 0.5 else "x"] for lab, o in zip(labels, row, strict=True)
                ]
                kwargs = {"holes_valves": hole_rows, "fingering_chart": chart, "note": "note"}
            ic = ImpedanceComputation(
                freqs,
                bore,
                temperature=TEMPERATURE_C,
                radiation_category=rad,
                **OW_OPTIONS,
                **kwargs,
            )
            z = np.asarray(ic.impedance) * ic.Zc  # back to Pa s / m^3
            mins, maxs = crossings(freqs, z)
            mins_all.append(mins[:8])
            maxs_all.append(maxs[:8])
            zc_all.append(np.interp(coarse, freqs, z.real) + 1j * np.interp(coarse, freqs, z.imag))
            print(name, row, "minima", np.round(mins[:4], 2), "maxima", np.round(maxs[:4], 2))

        def pad(rows: list[np.ndarray]) -> np.ndarray:
            arr = np.full((len(rows), 8), np.nan)
            for i, r in enumerate(rows):
                arr[i, : len(r)] = r
            return arr

        data[f"{name}/bore"] = np.asarray(case["bore"], dtype=float)
        data[f"{name}/holes"] = np.asarray(
            [[h[1], h[2], h[3]] for h in holes],
            dtype=float,  # type: ignore[attr-defined]
        ).reshape(-1, 3)
        data[f"{name}/hole_radiation"] = case["hole_radiation"]
        data[f"{name}/fingerings"] = fings.reshape(len(fings), -1)
        data[f"{name}/minima"] = pad(mins_all)
        data[f"{name}/maxima"] = pad(maxs_all)
        data[f"{name}/z_coarse"] = np.asarray(zc_all)
    np.savez_compressed(out, **data)  # type: ignore[arg-type]
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/data/openwind_reference.npz")
