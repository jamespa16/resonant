"""GUI entry points: ``resonant-gui`` and ``resonant gui``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path


def run(project: Path | None = None) -> int:
    """Start the application (blocks until the window closes)."""
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print("the GUI needs the 'gui' extra: uv sync --extra gui", file=sys.stderr)
        return 1
    import pyqtgraph as pg

    from resonant.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    pg.setConfigOptions(background="w", foreground="k", antialias=True)
    win = MainWindow()
    if project is not None:
        win.open_path(project)
    win.show()
    return int(app.exec())


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="resonant-gui", description="Resonant desktop GUI.")
    p.add_argument("project", nargs="?", type=Path, help="project .toml or .json to open")
    args = p.parse_args(argv)
    return run(args.project)


if __name__ == "__main__":
    raise SystemExit(main())
