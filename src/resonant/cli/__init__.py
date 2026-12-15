"""Command-line interface: ``resonant <command> ...``.

Adding a command: create ``resonant/cli/<name>.py`` exposing
``register(subparsers: argparse._SubParsersAction) -> None`` which adds a sub-parser and sets
``func=<handler>`` via ``set_defaults``; the handler takes the parsed ``argparse.Namespace``
and returns an exit code. Then append the module name to :data:`COMMAND_MODULES`.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence

from resonant import __version__

#: Modules under ``resonant.cli`` that register sub-commands (in help order).
COMMAND_MODULES: list[str] = [
    "new",
    "show",
    "analyze",
    "metrics",
    "design",
    "optimize",
    "sensitivity",
    "export",
    "play",
    "measure",
    "calibrate",
    "gui",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="resonant", description="Inverse-design CAD for woodwind instruments."
    )
    parser.add_argument("--version", action="version", version=f"resonant {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name in COMMAND_MODULES:
        importlib.import_module(f"resonant.cli.{name}").register(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    try:
        return int(args.func(args))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
