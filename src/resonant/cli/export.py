"""``resonant export project.toml --format stl --out DIR``: CAD / drawing export."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from resonant.project import load

FORMATS = ("stl", "3mf", "step", "svg", "pdf")


def register(sub: Any) -> None:
    p = sub.add_parser("export", help="export CAD models (STL/3MF/STEP) or drawings (SVG/PDF)")
    p.add_argument("project", type=Path, help="project .toml or .json")
    p.add_argument("--format", "-f", choices=FORMATS, default="stl")
    p.add_argument("--out", "-o", type=Path, default=Path("."), help="output directory")
    p.add_argument("--bed", default=None, help="printer bed, e.g. 220x220x250 (mm)")
    p.add_argument("--material", default=None, help="PLA, PETG, ABS or RESIN (hole compensation)")
    p.add_argument("--segment", action="store_true", help="split into pieces that fit --bed")
    p.add_argument("--orientation", choices=("auto", "vertical", "horizontal"), default="auto")
    p.add_argument("--joint", choices=("tenon", "oring"), default="tenon")
    p.add_argument("--ream", type=float, default=0.0, help="bore undersize for reaming, mm")
    p.add_argument("--style", choices=("cylinder", "taper", "beads"), default="cylinder")
    p.add_argument(
        "--mouthpiece",
        choices=("beak", "cylinder"),
        default="beak",
        help="fipple head shape: recorder-style beak or plain cylinder",
    )
    p.add_argument("--socket", default=None, help="reed-mouthpiece socket preset name")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    from resonant.cad import (
        Bed,
        JointSpec,
        OuterStyle,
        check_mesh,
        export_3mf,
        export_pdf,
        export_step,
        export_stl,
        export_svg,
        segment_instrument,
    )
    from resonant.cad.export import write_3mf

    project = load(args.project)
    inst = project.instrument
    if inst is None:
        raise ValueError("project has no instrument to export")
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", inst.name).strip("_") or "instrument"
    opts: dict[str, Any] = {
        "outer_style": OuterStyle(kind=args.style),
        "mouthpiece": args.mouthpiece,
        "ream_allowance_mm": args.ream,
        "material": args.material,
        "socket": args.socket,
    }
    fmt = args.format
    written: list[Path] = []
    if args.segment:
        if fmt not in ("stl", "3mf"):
            raise ValueError("--segment only applies to stl and 3mf output")
        if args.bed is None:
            raise ValueError("--segment needs --bed XxYxZ")
        pieces = segment_instrument(
            inst,
            Bed.parse(args.bed),
            orientation=args.orientation,
            joint=JointSpec(kind=args.joint),
            **opts,
        )
        if fmt == "stl":
            for p in pieces:
                path = out / f"{stem}_part{p.index + 1}.stl"
                p.print_mesh.export(path, file_type="stl")
                written.append(path)
        else:
            written.append(
                write_3mf(
                    [p.print_mesh for p in pieces],
                    out / f"{stem}.3mf",
                    [f"{stem}_part{p.index + 1}" for p in pieces],
                )
            )
        for p in pieces:
            rep = check_mesh(p.mesh, material=args.material)
            print(
                f"piece {p.index + 1}: x {p.x_start:.1f}..{p.x_end:.1f} mm -> "
                f"{'ok' if rep.ok else 'INVALID'}"
            )
    else:
        path = out / f"{stem}.{fmt}"
        if fmt == "stl":
            export_stl(inst, path, **opts)
        elif fmt == "3mf":
            export_3mf(inst, path, **opts)
        elif fmt == "step":
            export_step(inst, path, **opts)
        elif fmt == "svg":
            export_svg(inst, path, **opts)
        else:
            export_pdf(inst, path, **opts)
        written.append(path)
        if fmt in ("stl", "3mf"):
            from resonant.cad import build_solid

            print(check_mesh(build_solid(inst, **opts), inst, material=args.material).summary())
    for w in written:
        print(f"wrote {w}")
    return 0
