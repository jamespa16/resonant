"""``resonant analyze project.toml``: predicted pitch of every fingering vs the targets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p = sub.add_parser(
        "analyze", help="predict the playing frequency of every fingering (forward model)"
    )
    p.add_argument("project", type=Path, help="project .toml or .json")
    p.add_argument(
        "--impedance-csv",
        type=Path,
        default=None,
        metavar="PATH",
        help="also write Z(f) of every fingering to this CSV file",
    )
    p.add_argument(
        "--loaded",
        action="store_true",
        help="write the impedance seen by the excitation (window/reed included) to the CSV",
    )
    p.add_argument(
        "--calibration",
        default=None,
        metavar="NAME",
        help="calibration profile name or .toml path (default: the project's `calibration`)",
    )
    p.add_argument("--fmin", type=float, default=50.0, help="CSV start frequency, Hz")
    p.add_argument("--fmax", type=float, default=5000.0, help="CSV end frequency, Hz")
    p.add_argument("--points", type=int, default=2000, help="CSV number of frequencies")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    import numpy as np

    from resonant.acoustics.analysis import analyze_instrument, write_impedance_csv
    from resonant.project import load
    from resonant.targets import target_frequencies

    project = load(args.project)
    inst = project.instrument
    if inst is None:
        raise ValueError(f"{args.project} has no instrument to analyze")
    targets = target_frequencies(project.targets)
    from resonant.calibration.profile import resolve_profile

    profile = resolve_profile(project, Path(args.project).resolve().parent, args.calibration)
    rows = analyze_instrument(inst, targets, project.conditions, calibration=profile)
    air = project.conditions.air()
    temp = project.conditions.temperature_celsius
    print(f"{inst.name}: {temp:.1f} °C, c = {float(air.c):.2f} m/s")
    if profile is not None:
        print(f"calibration profile: {profile.name} ({profile.provenance})")
    head = f"{'note':<5} {'pattern':<10} {'res':>3} {'target Hz':>10} {'predicted':>10}"
    print(f"  {head} {'cents':>7}")
    errors = []
    for r in rows:
        tgt = f"{r.target:10.2f}" if r.target is not None else f"{'-':>10}"
        c = r.cents
        ctxt = f"{c:+7.1f}" if c is not None else f"{'-':>7}"
        if c is not None:
            errors.append(abs(c))
        print(f"  {r.note:<5} {r.pattern:<10} {r.resonance:>3} {tgt} {r.predicted:10.2f} {ctxt}")
    if errors:
        rms = float(np.sqrt(np.mean(np.square(errors))))
        print(f"  max |error| {max(errors):.1f} cents, rms {rms:.1f} cents")
    if args.impedance_csv is not None:
        freqs = np.geomspace(args.fmin, args.fmax, args.points)
        out = write_impedance_csv(args.impedance_csv, inst, freqs, air, loaded=args.loaded)
        print(f"wrote {out}")
    return 0
