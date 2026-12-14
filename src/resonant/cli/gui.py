"""``resonant gui [project]``: start the desktop GUI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p = sub.add_parser("gui", help="start the desktop GUI (needs the 'gui' extra)")
    p.add_argument("project", nargs="?", type=Path, default=None, help="project to open")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    from resonant.gui.app import run as run_gui

    return run_gui(args.project)
