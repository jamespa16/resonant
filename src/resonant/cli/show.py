"""``resonant show project.toml``: human-readable project summary."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from resonant.project import Project, load
from resonant.targets import target_frequencies
from resonant.units import to_deg, to_mm


def register(sub: Any) -> None:
    p = sub.add_parser("show", help="print a summary of a project file")
    p.add_argument("project", type=Path, help="project .toml or .json")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    print(summary(load(args.project)))
    return 0


def summary(project: Project) -> str:
    """Multi-line text summary (lengths in mm)."""
    lines: list[str] = []
    md = project.metadata
    lines.append(f"Project: {md.name}  (schema v{project.schema_version})")
    if md.description:
        lines.append(f"  {md.description}")
    c = project.conditions
    air = c.air()
    lines.append(
        f"Conditions: {c.temperature_celsius:.1f} °C, RH {c.relative_humidity:.0%}, "
        f"{c.pressure / 1000:.2f} kPa -> c = {float(air.c):.2f} m/s"
    )
    t = project.targets
    lines.append(
        f"Targets: key {t.tonic}, {t.temperament.name} temperament, "
        f"A4 = {t.reference_pitch:g} Hz, ±{t.tolerance_cents:g} cents"
    )
    freqs = target_frequencies(t)
    lines.append("  " + ", ".join(f"{n} {f:.2f}" for n, f in freqs.items()))
    inst = project.instrument
    if inst is None:
        lines.append("Instrument: (none yet)")
        return "\n".join(lines)
    lines.append(f"Instrument: {inst.name} [{inst.family}, {inst.excitation.kind}]")
    lines.append(
        f"  bore length {to_mm(inst.bore.length):.1f} mm, outer Ø "
        f"{to_mm(2 * inst.outer_radius()):.1f} mm"
    )
    x = 0.0
    for seg in inst.bore.segments:
        lines.append(
            f"    {seg.kind:<8} {to_mm(x):7.1f} -> {to_mm(x + seg.length):7.1f} mm, "
            f"Ø {to_mm(2 * seg.r_in):.2f} -> {to_mm(2 * seg.r_out):.2f} mm"
        )
        x += seg.length
    chimneys = inst.chimney_heights()
    lines.append("  holes:   name   pos(mm)  Ø(mm)  chimney(mm)  azimuth(°)  kind")
    for i, h in enumerate(inst.holes):
        lines.append(
            f"    {i + 1:>3}  {h.name or '':<5} {to_mm(h.position):8.1f} {to_mm(h.diameter):6.2f}"
            f" {to_mm(chimneys[i]):12.2f} {to_deg(h.azimuth):11.0f}  {h.kind}"
        )
    if inst.fingerings.fingerings:
        lines.append("  fingerings:")
        for f in inst.fingerings.fingerings:
            target = freqs.get(f.note)
            ftxt = f"{target:8.2f} Hz" if target is not None else "   (no target)"
            lines.append(f"    {f.note:<5} {f.pattern:<10} res {f.resonance}  {ftxt}")
    return "\n".join(lines)
