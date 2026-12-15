"""3D viewport (pyvistaqt) showing :func:`resonant.cad.build_solid`, built lazily."""

from __future__ import annotations

import os
import threading
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from resonant.geometry.instrument import Instrument

_LOCK = threading.Lock()


def view3d_enabled() -> bool:
    """3D can be switched off with ``RESONANT_GUI_3D=0`` (headless / broken OpenGL)."""
    return os.environ.get("RESONANT_GUI_3D", "1") not in ("0", "false", "no")


class _Signals(QObject):
    done = Signal(object, object)
    failed = Signal(str)


class _MeshTask(QRunnable):
    def __init__(self, inst: Instrument) -> None:
        super().__init__()
        self.inst = inst
        self.signals = _Signals()

    def run(self) -> None:
        try:
            from resonant.cad import build_bore_mesh, build_solid

            with _LOCK:
                solid = build_solid(self.inst)
                try:
                    bore = build_bore_mesh(self.inst)
                except Exception:
                    bore = None
        except Exception as exc:
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.signals.done.emit(solid, bore)


class View3D(QWidget):
    """Shows the instrument solid; the QtInteractor is created on first use."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.transparent = QCheckBox("Transparent (show bore)")
        self.transparent.setChecked(True)
        self.transparent.toggled.connect(self._restyle)
        self.status = QLabel("")
        top = QHBoxLayout()
        top.addWidget(self.transparent)
        top.addStretch(1)
        top.addWidget(self.status)
        self._lay = QVBoxLayout(self)
        self._lay.addLayout(top)
        self.plotter: Any = None
        self._failed = not view3d_enabled()
        if self._failed:
            self.status.setText("3D view disabled (RESONANT_GUI_3D=0)")
        self._inst: Instrument | None = None
        self._actors: list[Any] = []
        self._meshes: tuple[Any, Any] | None = None
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._tasks: list[_MeshTask] = []
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(400)
        self._timer.timeout.connect(self._start)
        self.mesh_updates = 0

    @property
    def available(self) -> bool:
        return not self._failed

    def set_instrument(self, inst: Instrument | None) -> None:
        self._inst = inst
        if inst is not None and not self._failed:
            self._timer.start()

    def _ensure_plotter(self) -> bool:
        if self.plotter is not None:
            return True
        if self._failed:
            return False
        try:
            from pyvistaqt import QtInteractor

            self.plotter = QtInteractor(self)
            self._lay.addWidget(self.plotter.interactor, 1)
            self.plotter.set_background("white")
        except Exception as exc:
            self._failed = True
            self.status.setText(f"3D unavailable: {exc}")
            self.plotter = None
            return False
        return True

    def _start(self) -> None:
        if self._inst is None or self._failed:
            return
        self.status.setText("building mesh...")
        task = _MeshTask(self._inst)
        task.signals.done.connect(self._on_mesh)
        task.signals.failed.connect(self._on_failed)
        self._tasks = [task]
        self._pool.start(task)

    def _on_failed(self, msg: str) -> None:
        self.status.setText(f"mesh failed: {msg}")

    def _on_mesh(self, solid: object, bore: object) -> None:
        self._meshes = (solid, bore)
        self.mesh_updates += 1
        self._restyle()

    def _restyle(self, *_: object) -> None:
        if self._meshes is None or not self._ensure_plotter():
            return
        import pyvista as pv

        solid, bore = self._meshes
        pl = self.plotter
        reset = not self._actors
        for a in self._actors:
            pl.remove_actor(a)
        self._actors = []
        transparent = self.transparent.isChecked()
        self._actors.append(
            pl.add_mesh(
                pv.wrap(solid),
                color="#d9c7a0",
                opacity=0.35 if transparent else 1.0,
                smooth_shading=True,
            )
        )
        if transparent and bore is not None:
            self._actors.append(pl.add_mesh(pv.wrap(bore), color="#3b7dd8", opacity=0.6))
        if reset:
            pl.reset_camera()
        pl.render()
        self.status.setText(f"{len(solid.faces)} faces")

    def close_plotter(self) -> None:
        if self.plotter is not None:
            self.plotter.close()
            self.plotter = None

    def wait(self) -> None:
        self._pool.waitForDone(60_000)
