"""Debounced background recomputation of the acoustics."""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal

from resonant.gui.compute import AnalysisResult, compute_analysis
from resonant.project import Project

_JAX_LOCK = threading.Lock()


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _Task(QRunnable):
    def __init__(self, project: Project) -> None:
        super().__init__()
        self.project = project
        self.signals = _Signals()

    def run(self) -> None:
        try:
            with _JAX_LOCK:
                result = compute_analysis(self.project)
        except Exception as exc:
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.signals.done.emit(result)


class AnalysisService(QObject):
    """Recomputes :func:`compute_analysis` in a worker thread, ~150 ms after the last request.

    ``state`` is ``"idle"``, ``"compiling"`` (until the first success: JAX compiles for several
    seconds) or ``"computing"``. Only the newest request is ever computed; a request that
    arrives while a computation runs is queued and re-run afterwards.
    """

    state_changed = Signal(str)
    result_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, debounce_ms: int = 150, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(debounce_ms)
        self._timer.timeout.connect(self._launch)
        self._latest: Project | None = None
        self._running = False
        self._dirty = False
        self.warm = False
        self.state = "idle"
        self.last: AnalysisResult | None = None
        self.n_results = 0
        self._tasks: list[_Task] = []

    def request(self, project: Project, immediate: bool = False) -> None:
        """Ask for a recomputation of ``project`` (debounced unless ``immediate``)."""
        self._latest = project
        if immediate:
            self._timer.stop()
            self._launch()
        else:
            self._timer.start()

    def _set_state(self, state: str) -> None:
        self.state = state
        self.state_changed.emit(state)

    def _launch(self) -> None:
        if self._latest is None or self._latest.instrument is None:
            return
        if self._running:
            self._dirty = True
            return
        self._running = True
        self._dirty = False
        task = _Task(self._latest)
        task.signals.done.connect(self._on_done)
        task.signals.failed.connect(self._on_failed)
        self._tasks = [task]  # keep the previous task alive until the next launch
        self._set_state("computing" if self.warm else "compiling")
        self._pool.start(task)

    def _finish(self) -> None:
        self._running = False
        if self._dirty:
            self._launch()
        else:
            self._set_state("idle")

    def _on_done(self, result: object) -> None:
        assert isinstance(result, AnalysisResult)
        self.warm = True
        self.last = result
        self.n_results += 1
        self.result_ready.emit(result)
        self._finish()

    def _on_failed(self, msg: str) -> None:
        self.failed.emit(msg)
        self._finish()

    def wait(self, timeout_ms: int = 600_000) -> bool:
        """Block until the pool is idle (used on shutdown)."""
        return self._pool.waitForDone(timeout_ms)
