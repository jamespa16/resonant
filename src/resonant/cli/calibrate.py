"""``resonant calibrate``: fit model corrections to measurements and write reports."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p = sub.add_parser("calibrate", help="calibrate the model against measurements (Phase 6)")
    cs = p.add_subparsers(dest="calibrate_command", metavar="<what>")

    f = cs.add_parser("fit", help="fit a calibration profile")
    f.add_argument("project", type=Path)
    f.add_argument("measurements", type=Path)
    f.add_argument("--profile", required=True, help="name of the profile to write")
    f.add_argument("--out-dir", type=Path, default=None, help="default: <project dir>/calibrations")
    f.add_argument("--base", default=None, help="start/prior from this profile")
    f.add_argument("--freeze", default="", help="comma-separated: loss,hole,excitation,holed,bore")
    f.add_argument("--no-impedance", action="store_true", help="ignore impedance curves")
    f.add_argument(
        "--set-project", action="store_true", help="write the profile name into the project"
    )
    f.set_defaults(func=run_fit)

    r = cs.add_parser("report", help="write a validation report (Markdown, PNG, optional HTML)")
    r.add_argument("project", type=Path)
    r.add_argument("measurements", type=Path)
    r.add_argument("--profile", default=None, help="existing profile (default: fit one now)")
    r.add_argument("--base", default=None)
    r.add_argument("-o", "--output", type=Path, default=Path("validation-report.md"))
    r.add_argument("--html", action="store_true")
    r.set_defaults(func=run_report)

    ls = cs.add_parser("profiles", help="list calibration profiles and the material database")
    ls.add_argument("--project", type=Path, default=None)
    ls.set_defaults(func=run_list)
    p.set_defaults(func=lambda a: (p.print_help(), 2)[1])


def _load(args: argparse.Namespace) -> tuple[Any, Any]:
    from resonant.calibration.measurements import MeasurementSet
    from resonant.project import load

    project = load(args.project)
    ms = MeasurementSet.load(args.measurements)
    if project.instrument is not None:
        w = ms.check_design(project.instrument)
        if w:
            print(f"warning: {w}")
    return project, ms


def _fit(args: argparse.Namespace, name: str) -> Any:
    from resonant.calibration.fit import fit_corrections
    from resonant.calibration.profile import load_profile

    project, ms = _load(args)
    base = (
        load_profile(args.base, args.project.resolve().parent)
        if getattr(args, "base", None)
        else None
    )
    freeze = [s for s in getattr(args, "freeze", "").split(",") if s]
    res = fit_corrections(
        project,
        ms,
        name=name,
        base=base,
        freeze=freeze,
        use_impedance=not getattr(args, "no_impedance", False),
    )
    return project, ms, base, res


def _print_fit(res: Any) -> None:
    p = res.profile
    print(f"rms deviation: {res.rms_before:.1f} cents before, {res.rms_after:.1f} cents after")
    for name, sd in res.std.items():
        tag = "" if res.identified.get(name) else "  (not identified)"
        print(f"  {name:<26} {getattr(p, name):10.4g} +- {sd:.3g}{tag}")


def run_fit(args: argparse.Namespace) -> int:
    from resonant.calibration.profile import save_profile
    from resonant.project import load

    _, _, _, res = _fit(args, args.profile)
    _print_fit(res)
    out_dir = args.out_dir or args.project.resolve().parent / "calibrations"
    print(f"wrote {save_profile(res.profile, out_dir)}")
    if args.set_project:
        proj = load(args.project)
        proj.calibration = args.profile
        proj.save(args.project)
        print(f"project {args.project} now uses calibration {args.profile!r}")
    return 0


def run_report(args: argparse.Namespace) -> int:
    from resonant.calibration.profile import load_profile
    from resonant.calibration.report import write_report

    if args.profile:
        project, ms = _load(args)
        profile = load_profile(args.profile, args.project.resolve().parent)
        base = load_profile(args.base, args.project.resolve().parent) if args.base else None
        res = None
    else:
        project, ms, base, res = _fit(args, "report-fit")
        profile = res.profile
    for p in write_report(
        project, ms, profile, args.output, fit=res, base=base, html_output=args.html
    ):
        print(f"wrote {p}")
    return 0


def run_list(args: argparse.Namespace) -> int:
    from resonant.calibration.materials import load_material_db
    from resonant.calibration.profile import list_profiles

    base = args.project.resolve().parent if args.project else None
    print("profiles:")
    for name, path in list_profiles(base).items():
        print(f"  {name:<24} {path}")
    print("materials (loss multiplier, provenance):")
    for m in load_material_db().values():
        print(f"  {m.name:<8} {m.process:<4} x{m.loss_multiplier:<5} {m.provenance:<11} {m.source}")
    return 0
