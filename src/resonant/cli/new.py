"""``resonant new <preset> --key D -o project.toml``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    from resonant.presets import PRESETS

    p = sub.add_parser("new", help="create a project from a preset")
    p.add_argument("preset", choices=sorted(PRESETS), help="instrument preset")
    p.add_argument(
        "--key", default=None, help="key / tonic, e.g. D, C, Bb (default: the family default)"
    )
    p.add_argument("--octave", type=int, default=None, help="octave of the lowest note")
    p.add_argument("-o", "--output", type=Path, required=True, help="output .toml or .json")
    p.add_argument("-f", "--force", action="store_true", help="overwrite an existing file")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    from resonant.presets import DEFAULT_KEYS, PRESETS

    out: Path = args.output
    if out.exists() and not args.force:
        raise ValueError(f"{out} exists (use --force to overwrite)")
    project = PRESETS[args.preset](args.key or DEFAULT_KEYS[args.preset], args.octave)
    project.save(out)
    print(f"wrote {out} ({project.metadata.name})")
    return 0
