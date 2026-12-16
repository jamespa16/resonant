"""``resonant design whistle --key D``: targets -> optimised geometry -> project + STL (M2)."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from resonant.optimize import OptimizationResult
    from resonant.project import Project


def register(sub: Any) -> None:
    p = sub.add_parser(
        "design", help="design an instrument from targets (initial guess + optimisation)"
    )
    p.add_argument("family", choices=("whistle",), help="instrument family")
    p.add_argument("--key", default="D", help="key / lowest note pitch class (default: D)")
    p.add_argument("--holes", type=int, default=6, help="number of finger holes (default: 6)")
    p.add_argument("--octave", type=int, default=None, help="octave of the lowest note")
    p.add_argument("--scale", default="major", help="scale of the open-hole chart")
    p.add_argument("--hand", choices=("small", "medium", "large"), default="medium")
    p.add_argument("--out", "-o", type=Path, default=None, help="project file (.toml/.json)")
    p.add_argument("--stl", type=Path, default=None, help="also export a watertight STL here")
    p.add_argument("--iterations", type=int, default=300, help="local optimizer iterations")
    p.add_argument(
        "--method",
        default="auto",
        help="optimizer stages, e.g. cmaes+lbfgs (default auto: GPU float32 global search "
        "then L-BFGS when a GPU is present, else L-BFGS)",
    )
    p.add_argument("--starts", type=int, default=1, help="multi-start count")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--fixed-fingerings",
        action="store_true",
        help="keep the default open-hole chart instead of letting the optimizer choose it",
    )
    p.add_argument("--quiet", "-q", action="store_true", help="no progress output")
    p.add_argument("-f", "--force", action="store_true", help="overwrite existing files")
    p.set_defaults(func=run)


def progress_printer(quiet: bool, every: int = 25) -> Any:
    def cb(it: int, loss: float) -> None:
        if not quiet and (it == 1 or it % every == 0):
            print(f"  iteration {it:4d}  loss {loss:.6g}", file=sys.stderr, flush=True)

    return cb


def print_result(project: Project, result: OptimizationResult) -> None:
    """Per-note table: target, initial and final error in cents."""
    from resonant.targets import target_frequencies

    inst = result.instrument
    targets = target_frequencies(project.targets)
    init = result.info.get("initial_pitch_errors_cents", {})
    print(f"{inst.name}: {len(inst.holes)} holes, bore {inst.bore.length * 1e3:.1f} mm")
    print(f"  {'note':<5} {'pattern':<10} {'res':>3} {'target Hz':>10} {'initial':>8} {'final':>8}")
    for f in inst.fingerings.fingerings:
        t = targets.get(f.note)
        tt = f"{t:10.2f}" if t is not None else f"{'-':>10}"
        c0 = init.get(f.note, math.nan)
        c1 = result.pitch_errors_cents.get(f.note, math.nan)
        print(f"  {f.note:<5} {f.pattern:<10} {f.resonance:>3} {tt} {c0:+8.2f} {c1:+8.2f}")
    info = result.info
    ok = "yes" if info.get("within_tolerance") else "NO"
    print(
        f"  max |error| {info.get('max_abs_cents', math.nan):.2f} cents (within tolerance: {ok}); "
        f"loss {result.loss:.4g}; {info.get('n_iterations')} iterations, "
        f"{info.get('n_evaluations')} evaluations, {info['timings']['total']:.1f} s "
        f"(compile {info['timings']['compile']:.1f} s)"
    )
    print(
        "  holes (mm):  "
        + ", ".join(f"{h.name} @{h.position * 1e3:.1f} Ø{h.diameter * 1e3:.2f}" for h in inst.holes)
    )
    ex = inst.excitation
    if ex.kind == "fipple" and inst.family != "ocarina":
        from resonant.geometry.voicing import blowing_pressure

        rho = float(project.conditions.air().rho)
        ps = [blowing_pressure(t, ex.window_length, rho) for t in targets.values()]
        press = f"; blowing ~{min(ps):.0f}-{max(ps):.0f} Pa" if ps else ""
        print(
            f"  fipple (mm): window {ex.window_length * 1e3:.2f} x {ex.window_width * 1e3:.2f}, "
            f"windway {ex.windway_height * 1e3:.2f} x {ex.windway_width * 1e3:.2f}{press}"
        )
    changed = info.get("fingerings_changed")
    if changed:
        print(f"  fingerings chosen by the optimizer for: {', '.join(changed)}")
    if info.get("cancelled"):
        print("  (cancelled: best design so far)")


def export_and_check(project: Project, stl: Path) -> bool:
    """Write the STL with :func:`resonant.cad.export_stl` and print the mesh report."""
    import trimesh

    from resonant.cad import check_mesh, export_stl

    inst = project.instrument
    assert inst is not None
    path = export_stl(inst, stl)
    mesh = trimesh.load(path, file_type="stl", force="mesh")
    assert isinstance(mesh, trimesh.Trimesh)
    report = check_mesh(mesh, inst)
    print(report.summary())
    print(f"wrote {path}")
    return bool(report.ok)


def run(args: argparse.Namespace) -> int:
    from resonant.optimize import OptimizerSettings, design_project, optimize
    from resonant.project import Metadata, Project
    from resonant.targets import Ergonomics, TargetSpec

    for path in (args.out, args.stl):
        if path is not None and path.exists() and not args.force:
            raise ValueError(f"{path} exists (use --force to overwrite)")
    targets, inst = design_project(
        args.family, args.key, n_holes=args.holes, octave=args.octave, scale=args.scale
    )
    targets = TargetSpec(
        **{**targets.model_dump(), "ergonomics": Ergonomics(hand_size=args.hand).model_dump()}
    )
    settings = OptimizerSettings(
        method=args.method,
        max_iterations=args.iterations,
        n_starts=args.starts,
        seed=args.seed,
        design_fingerings=not args.fixed_fingerings,
    )
    project = Project(
        metadata=Metadata(
            name=inst.name,
            description=f"{args.holes}-hole {args.family} in {args.key}, designed by "
            "`resonant design` (optimised for pitch).",
        ),
        targets=targets,
        instrument=inst,
        optimizer=settings,
    )
    print(f"designing {inst.name} ({', '.join(targets.note_list())})", file=sys.stderr)
    result = optimize(project, settings, progress_printer(args.quiet))
    project = project.model_copy(update={"instrument": result.instrument})
    print_result(project, result)
    if args.out is not None:
        project.save(args.out)
        print(f"wrote {args.out}")
    ok = True
    if args.stl is not None:
        ok = export_and_check(project, args.stl)
    return 0 if ok else 1
