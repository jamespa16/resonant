"""``resonant sensitivity project.toml``: tuning sensitivity, print tolerance, tuning advice."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p = sub.add_parser(
        "sensitivity", help="which parameters affect tuning most; tolerance to print errors"
    )
    p.add_argument("project", type=Path, help="project .toml or .json")
    p.add_argument("--top", type=int, default=12, help="number of parameters to list")
    p.add_argument("--samples", type=int, default=200, help="Monte Carlo samples (0: skip)")
    p.add_argument("--hole-tol", type=float, default=0.1, help="hole print error (1σ), mm")
    p.add_argument("--bore-tol", type=float, default=0.05, help="bore print error (1σ), mm")
    p.add_argument(
        "--measured",
        nargs="+",
        default=None,
        metavar="NOTE=CENTS",
        help="measured pitch errors of a print, e.g. D5=-12 E5=-8: suggests safe corrections",
    )
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    from resonant.optimize import sensitivity, tolerance_analysis, tuning_suggestions
    from resonant.project import load

    project = load(args.project)
    inst = project.instrument
    if inst is None:
        raise ValueError(f"{args.project} has no instrument")
    rep = sensitivity(inst, project.targets, project.conditions)
    print(f"{inst.name}: most sensitive parameters (cents per mm)")
    print(rep.table(args.top))
    tols = {
        "position": args.hole_tol,
        "diameter": args.hole_tol,
        "bore.radius": args.bore_tol,
        "bore.length": args.hole_tol,
    }
    tol = tolerance_analysis(rep, tols, n_samples=args.samples)
    print(
        f"\nexpected pitch spread from print errors (holes ±{args.hole_tol} mm, "
        f"bore ±{args.bore_tol} mm, 1σ; {tol.n_samples} MC samples)"
    )
    print(tol.table())
    if args.measured:
        measured = {}
        for item in args.measured:
            note, _, val = item.partition("=")
            if not val:
                raise ValueError(f"bad --measured item {item!r} (use NOTE=CENTS)")
            measured[note.strip()] = float(val)
        sug = tuning_suggestions(
            inst,
            measured,
            report=rep,
            targets=project.targets,
            tolerance=project.targets.tolerance_cents,
        )
        print("\npost-print tuning (enlarge holes / trim foot only):")
        print(sug.summary())
    return 0
