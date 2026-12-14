"""``resonant metrics project.toml``: playability and timbre metrics per note."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p = sub.add_parser(
        "metrics",
        help="impedance peaks, harmonicity, lattice cutoff and register metrics per note",
    )
    p.add_argument("project", type=Path, help="project .toml or .json")
    p.add_argument("--peaks", type=int, default=6, help="number of impedance peaks (default 6)")
    p.add_argument("--synth", action="store_true", help="also predict spectra with the synthesizer")
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    from resonant.metrics import metrics_report
    from resonant.project import load

    project = load(args.project)
    if project.instrument is None:
        raise ValueError(f"{args.project} has no instrument to analyze")
    report = metrics_report(
        project.instrument,
        project.conditions,
        project.targets,
        n_peaks=args.peaks,
        synth=args.synth,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_table())
        if args.synth:
            for n in report.notes:
                if n.spectral:
                    s = n.spectral
                    print(
                        f"  {n.note}: synth f0 {s['f0']:.1f} Hz, centroid {s['centroid']:.0f} Hz, "
                        f"odd/even {s['odd_even_ratio']:.2f}"
                    )
    return 0
