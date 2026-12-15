"""``resonant measure``: turn recordings and tuner exports into a measurement file."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p = sub.add_parser("measure", help="create measurement files from recordings / tuner CSVs")
    ms = p.add_subparsers(dest="measure_command", metavar="<what>")
    pp = ms.add_parser("pitch", help="analyze a WAV recording of a played scale")
    pp.add_argument("recording", type=Path, help="WAV file")
    pp.add_argument("--project", type=Path, required=True, help="project .toml/.json")
    pp.add_argument("-o", "--output", type=Path, required=True, help="measurements .toml/.json")
    pp.add_argument(
        "--notes",
        default=None,
        help="expected notes in playing order, comma separated (default: chart notes, ascending)",
    )
    pp.add_argument("--descending", action="store_true", help="default order is descending")
    pp.add_argument("--temperature", type=float, default=None, help="air temperature, C")
    pp.add_argument("--humidity", type=float, default=None, help="relative humidity 0-1")
    pp.add_argument("--player", default="")
    pp.add_argument("--blowing", default="normal")
    pp.add_argument("--printer", default="")
    pp.add_argument("--material", default="")
    pp.add_argument("--process", default="")
    pp.add_argument("--layer-height", type=float, default=None, help="mm")
    pp.add_argument("--nozzle", type=float, default=None, help="mm")
    pp.add_argument("--threshold-db", type=float, default=-25.0, help="note-on level re peak")
    pp.set_defaults(func=run_pitch)
    ic = ms.add_parser("import", help="import a note,frequency or note,cents CSV")
    ic.add_argument("csv", type=Path)
    ic.add_argument("--kind", choices=["frequency", "cents"], required=True)
    ic.add_argument("--project", type=Path, default=None, help="to record the design hash")
    ic.add_argument("-o", "--output", type=Path, required=True)
    ic.add_argument("--player", default="")
    ic.add_argument("--material", default="")
    ic.add_argument("--process", default="")
    ic.set_defaults(func=run_import)
    p.set_defaults(func=lambda a: (p.print_help(), 2)[1])


def _print_meta(args: argparse.Namespace) -> Any:
    from resonant.calibration.measurements import PrintMetadata

    return PrintMetadata(
        printer=getattr(args, "printer", ""),
        material=args.material,
        process=args.process,
        layer_height_mm=getattr(args, "layer_height", None),
        nozzle_mm=getattr(args, "nozzle", None),
    )


def run_pitch(args: argparse.Namespace) -> int:
    from resonant.calibration.audio import analyze_recording
    from resonant.calibration.measurements import MeasurementSet, PitchMeasurement, design_hash
    from resonant.project import load
    from resonant.targets import target_frequencies

    project = load(args.project)
    if project.instrument is None:
        raise ValueError("project has no instrument")
    targets = target_frequencies(project.targets)
    if args.notes:
        names = [n.strip() for n in args.notes.split(",") if n.strip()]
        for n in names:
            if n not in targets:
                raise ValueError(f"note {n!r} is not a target of the project")
    else:
        names = sorted(targets, key=lambda n: targets[n], reverse=args.descending)
    expected = [(n, targets[n]) for n in names]
    matches, segs = analyze_recording(args.recording, expected, threshold_db=args.threshold_db)
    temp = (
        args.temperature if args.temperature is not None else project.conditions.temperature_celsius
    )
    pitches = []
    print(f"{len(segs)} segments detected, {len(expected)} notes expected")
    for m in matches:
        if m.segment is None:
            print(f"  {m.note:<5} not found")
            continue
        print(f"  {m.note:<5} {m.segment.f0:9.2f} Hz  {m.cents:+7.1f} cents vs target")
        pitches.append(
            PitchMeasurement(
                note=m.note,
                frequency_hz=m.segment.f0,
                blowing=args.blowing,
                temperature_c=temp,
                relative_humidity=args.humidity,
                player=args.player,
                notes=f"t={m.segment.start:.2f}-{m.segment.end:.2f}s from {args.recording.name}",
            )
        )
    ms = MeasurementSet(
        design_hash=design_hash(project.instrument),
        instrument_name=project.instrument.name,
        print=_print_meta(args),
        pitches=pitches,
    )
    print(f"wrote {ms.save(args.output)}")
    return 0 if pitches else 1


def run_import(args: argparse.Namespace) -> int:
    from resonant.calibration.measurements import (
        PrintMetadata,
        design_hash,
        import_cents_csv,
        import_frequency_csv,
    )
    from resonant.project import load

    imp = import_frequency_csv if args.kind == "frequency" else import_cents_csv
    ms = imp(args.csv)
    ms.print = PrintMetadata(material=args.material, process=args.process)
    for m in ms.pitches:
        m.player = args.player
    if args.project is not None:
        proj = load(args.project)
        if proj.instrument is not None:
            ms.design_hash = design_hash(proj.instrument)
            ms.instrument_name = proj.instrument.name
    print(f"imported {len(ms.pitches)} measurements; wrote {ms.save(args.output)}")
    return 0
