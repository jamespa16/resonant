"""``resonant optimize project.toml [--freeze PATTERN ...]``: re-optimise an existing project."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p = sub.add_parser("optimize", help="optimise a project's instrument for its targets")
    p.add_argument("project", type=Path, help="project .toml or .json")
    p.add_argument(
        "--freeze",
        action="append",
        default=[],
        metavar="PATTERN",
        help="freeze parameters (repeatable), e.g. 'hole:L1.position', 'hole:*.diameter', "
        "'bore.length', 'bore.radius'",
    )
    p.add_argument("--iterations", type=int, default=None, help="local optimizer iterations")
    p.add_argument("--method", default=None, help="optimizer stages, e.g. cmaes+lbfgs")
    p.add_argument("--starts", type=int, default=None, help="multi-start count")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--chimneys", action="store_true", help="also optimise chimney heights")
    p.add_argument("--excitation", action="store_true", help="also optimise the excitation")
    fing = p.add_mutually_exclusive_group()
    fing.add_argument(
        "--design-fingerings",
        dest="design_fingerings",
        action="store_const",
        const=True,
        help="let the optimizer choose the fingering chart for the target notes",
    )
    fing.add_argument(
        "--fixed-fingerings",
        dest="design_fingerings",
        action="store_const",
        const=False,
        help="keep the project's fingering chart as it is",
    )
    p.add_argument(
        "--voice-fipple",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="design the fipple (window, windway) with the bore (default: the project's setting)",
    )
    p.add_argument(
        "--bore-flare",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="also give the bore a bell flare at the foot (default: the project's setting)",
    )
    p.add_argument("--out", "-o", type=Path, default=None, help="output (default: in place)")
    p.add_argument("--stl", type=Path, default=None, help="also export a watertight STL here")
    p.add_argument("--quiet", "-q", action="store_true")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    from resonant.cli.design import export_and_check, print_result, progress_printer
    from resonant.optimize import optimize
    from resonant.project import load

    project = load(args.project)
    upd: dict[str, Any] = {}
    if args.freeze:
        upd["frozen"] = [*project.optimizer.frozen, *args.freeze]
    for key, val in (
        ("max_iterations", args.iterations),
        ("method", args.method),
        ("n_starts", args.starts),
        ("seed", args.seed),
    ):
        if val is not None:
            upd[key] = val
    if args.chimneys:
        upd["optimize_chimneys"] = True
    if args.excitation:
        upd["optimize_excitation"] = True
    if args.design_fingerings is not None:
        upd["design_fingerings"] = args.design_fingerings
    if args.voice_fipple is not None:
        upd["voice_fipple"] = args.voice_fipple
    if args.bore_flare is not None:
        upd["bore_flare"] = args.bore_flare
    settings = project.optimizer.model_validate({**project.optimizer.model_dump(), **upd})
    result = optimize(project, settings, progress_printer(args.quiet))
    project = project.model_copy(update={"instrument": result.instrument, "optimizer": settings})
    print_result(project, result)
    out = args.out or args.project
    project.save(out)
    print(f"wrote {out}")
    if args.stl is not None and not export_and_check(project, args.stl):
        return 1
    return 0
