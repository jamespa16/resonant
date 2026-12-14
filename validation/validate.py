"""Acoustic-model validation: prints the Markdown tables used in validation/REPORT.md.

Run from the repository root::

    uv run python validation/validate.py

Sections: analytic cylinder / cone resonances, comparison with the OpenWInD reference
(tests/data/openwind_reference.npz, see validation/openwind_reference.py), and the D whistle
preset against its targets (for information only: the preset is a rule-of-thumb design).
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.acoustics import reference as ref_mod

import resonant  # noqa: F401
from resonant.acoustics import AcousticModel, input_impedance, input_impedance_batch
from resonant.acoustics.analysis import analyze_instrument
from resonant.acoustics.ducts import frustum_matrix
from resonant.geometry import InstrumentParams
from resonant.physics import air_properties
from resonant.presets import whistle, whistle_targets
from resonant.targets import target_frequencies


def pipe(length: float, radius: float) -> InstrumentParams:
    a = jnp.asarray
    e = a(np.zeros(0))
    return InstrumentParams(
        bore_x=a([0.0, length]),
        bore_r0=a([radius]),
        bore_r1=a([radius]),
        hole_x=e,
        hole_radius=e,
        hole_inner_radius=e,
        hole_chimney=e,
        hole_tilt=e,
        hole_azimuth=e,
        hole_pad_height=e,
        hole_pad_radius=e,
        outer_radius=a(radius + 3e-3),
        excitation={},
    )


def analytic() -> None:
    air = air_properties()
    c = float(air.c)
    print("## Analytic checks\n")
    print("| case | resonance | analytic (Hz) | model (Hz) | error (cents) |")
    print("|---|---|---|---|---|")
    length, radius = 1.0, 2e-3
    f = np.linspace(20.0, 800.0, 40001)
    z = np.asarray(
        input_impedance(
            pipe(length, radius),
            jnp.zeros(0),
            jnp.asarray(f),
            air,
            model=AcousticModel(lossy=False),
        )
    )
    mins, maxs = ref_mod.crossings(f, z)
    leff = length + 0.6133 * radius
    for n in (1, 2, 3):
        fa = n * c / (2 * leff)
        print(
            f"| lossless cylinder L=1 m, a=2 mm, Z_in minimum | {n} | {fa:.3f} | "
            f"{mins[n - 1]:.3f} | {ref_mod.cents(mins[n - 1], fa):+.3f} |"
        )
    for n in (1, 2, 3):
        fa = (2 * n - 1) * c / (4 * leff)
        print(
            f"| same, Z_in maximum | {n} | {fa:.3f} | {maxs[n - 1]:.3f} | "
            f"{ref_mod.cents(maxs[n - 1], fa):+.3f} |"
        )
    # Lossy cylinder: dispersion vs Keefe's v = c (1 - 1.045 / r_v).
    p = pipe(0.5, 4e-3)
    f = np.linspace(100.0, 1200.0, 20001)
    zl = np.asarray(input_impedance(p, jnp.zeros(0), jnp.asarray(f), air))
    z0 = np.asarray(
        input_impedance(p, jnp.zeros(0), jnp.asarray(f), air, model=AcousticModel(lossy=False))
    )
    ml = ref_mod.crossings(f, zl)[0]
    m0 = ref_mod.crossings(f, z0)[0]
    for n in (1, 2, 3):
        rv = 4e-3 * np.sqrt(2 * np.pi * m0[n - 1] * float(air.rho) / float(air.mu))
        expected = 1200 * np.log2(1 - 1.045 / rv)
        got = ref_mod.cents(ml[n - 1], m0[n - 1])
        print(
            f"| lossy cylinder L=0.5 m, a=4 mm: loss shift of minimum (Keefe 1-1.045/r_v) | {n} "
            f"| {expected:+.3f} c | {got:+.3f} c | {got - expected:+.3f} |"
        )
    # Truncated cone closed at the narrow input, ideally open at the wide end: tan kL = -k x1.
    r1, r2, length = 4e-3, 20e-3, 0.5
    x1 = r1 * length / (r2 - r1)

    def eq(fr: float) -> float:
        k = 2 * np.pi * fr / c
        return float(np.sin(k * length) + k * x1 * np.cos(k * length))

    def d_entry(fr: float) -> float:
        return float(np.real(frustum_matrix(r1, r2, length, 2 * np.pi * fr, air, lossy=False)[3]))

    grid = np.linspace(50.0, 2500.0, 3000)
    vals = np.array([eq(x) for x in grid])
    roots = [brentq(eq, grid[i], grid[i + 1]) for i in np.where(np.diff(np.sign(vals)))[0]]
    for n, fa in enumerate(roots[:3], start=1):
        fm = brentq(d_entry, fa * 0.99, fa * 1.01)
        print(
            f"| cone 4->20 mm, L=0.5 m, tan kL = -k x1 | {n} | {fa:.3f} | {fm:.3f} | "
            f"{ref_mod.cents(fm, fa):+.2e} |"
        )
    print()


def openwind() -> None:
    ref = ref_mod.load()
    air = ref_mod.reference_air(ref)
    print("## OpenWInD comparison\n")
    print(f"Reference: {ref['provenance']}\n")
    f = np.arange(40.0, 4000.0 + 0.125, 0.25)
    print(
        "Max |error| in cents over the first 4 impedance minima and 4 maxima of each fingering.\n"
    )
    print("| case | fingerings | matched sub-models | Resonant defaults | defaults, 1st min/max |")
    print("|---|---|---|---|---|")
    for name in ref_mod.CASES:
        p, fings = ref_mod.case_params(ref, name)
        res = {}
        for label, mdl in (("matched", ref_mod.matched_model(ref, name)), ("default", None)):
            kw = {} if mdl is None else {"model": mdl}
            z = np.asarray(input_impedance_batch(p, jnp.asarray(fings), jnp.asarray(f), air, **kw))
            worst = []
            first = []
            for i in range(fings.shape[0]):
                mins, maxs = ref_mod.crossings(f, z[i])
                e = np.concatenate(
                    [
                        ref_mod.cents(mins[:4], ref[f"{name}/minima"][i][:4]),
                        ref_mod.cents(maxs[:4], ref[f"{name}/maxima"][i][:4]),
                    ]
                )
                worst.append(np.max(np.abs(e)))
                first.append(max(abs(e[0]), abs(e[min(4, len(e) - 1)])))
            res[label] = worst
            res[label + "_first"] = first
        print(
            f"| {name} | {fings.shape[0]} | {max(res['matched']):.2f} "
            f"(per fingering: {', '.join(f'{w:.2f}' for w in res['matched'])}) | "
            f"{max(res['default']):.1f} | {max(res['default_first']):.1f} |"
        )
    # Single-frustum cone (losses at the mean radius of a 5x flare) vs subdivided.
    p1, _ = ref_mod.case_params(ref, "cone", max_length=None)
    z = np.asarray(input_impedance_batch(p1, jnp.zeros((1, 0)), jnp.asarray(f), air))
    mins, maxs = ref_mod.crossings(f, z[0])
    e = np.concatenate(
        [
            ref_mod.cents(mins[:4], ref["cone/minima"][0][:4]),
            ref_mod.cents(maxs[:4], ref["cone/maxima"][0][:4]),
        ]
    )
    print(f"| cone as ONE frustum (losses at mean radius) | 1 | {np.max(np.abs(e)):.2f} | - | - |")
    print()


def whistle_report() -> None:
    print("## D whistle preset vs targets (information only)\n")
    targets = target_frequencies(whistle_targets("D"))
    rows = analyze_instrument(whistle("D"), targets)
    print("| note | fingering | register | target (Hz) | predicted (Hz) | error (cents) |")
    print("|---|---|---|---|---|---|")
    errs = []
    for r in rows:
        c = r.cents if r.cents is not None else float("nan")
        errs.append(c)
        print(
            f"| {r.note} | `{r.pattern}` | {r.resonance} | {r.target:.2f} | {r.predicted:.2f} "
            f"| {c:+.1f} |"
        )
    e = np.asarray(errs)
    print(
        f"\nmax |error| {np.max(np.abs(e)):.1f} cents, rms {np.sqrt(np.mean(e**2)):.1f} cents, "
        f"mean {np.mean(e):+.1f} cents (20 °C, 50 % RH).\n"
    )


if __name__ == "__main__":
    analytic()
    openwind()
    whistle_report()
