"""``resonant play project.toml NOTE [--wav out.wav] [--pressure Pa]``: audition a note."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from resonant.project import load


def register(sub: Any) -> None:
    p = sub.add_parser("play", help="synthesize a note (write a WAV or play it)")
    p.add_argument("project", type=Path, help="project .toml or .json")
    p.add_argument("note", help="note name from the fingering chart, e.g. D5")
    p.add_argument("--wav", type=Path, default=None, help="write a WAV file instead of playing")
    p.add_argument("--pressure", type=float, default=None, help="blowing pressure, Pa")
    p.add_argument("--duration", type=float, default=1.0, help="duration in seconds")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    from resonant import synth

    project = load(args.project)
    if project.instrument is None:
        raise ValueError("project has no instrument")
    sig = synth.synthesize_note(
        project.instrument,
        args.note,
        project.conditions,
        duration=args.duration,
        blowing_pressure=args.pressure,
    )
    if args.wav is not None:
        synth.render_wav(sig, synth.DEFAULT_SAMPLE_RATE, args.wav)
        print(f"wrote {args.wav}")
        return 0
    synth.play(sig, synth.DEFAULT_SAMPLE_RATE)
    return 0
