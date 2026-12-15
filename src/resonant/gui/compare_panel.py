"""Version history and side-by-side comparison of design snapshots."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from resonant.gui.compute import AnalysisResult, compute_analysis
from resonant.gui.model import ProjectModel
from resonant.gui.plots import PALETTE, draw_tuning, tuning_plot
from resonant.project import Project

CURRENT = "(current design)"


class _Signals(QObject):
    done = Signal(object)  # dict[str, AnalysisResult | Exception]


class _Task(QRunnable):
    """Computes the tuning of several projects off the GUI thread (keyed by their JSON)."""

    def __init__(self, jobs: dict[str, Project]) -> None:
        super().__init__()
        self.jobs = jobs
        self.signals = _Signals()

    def run(self) -> None:
        out: dict[str, AnalysisResult | Exception] = {}
        for key, project in self.jobs.items():
            try:
                out[key] = compute_analysis(project, with_impedance=False, with_metrics=False)
            except Exception as exc:  # shown in the info label, never crash the GUI
                out[key] = exc
        self.signals.done.emit(out)


class ComparePanel(QWidget):
    """Snapshots of the project; overlays the tuning deviation of two of them."""

    def __init__(self, model: ProjectModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self._cache: dict[str, AnalysisResult | Exception] = {}
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._running = False
        self._tasks: list[_Task] = []
        #: number of overlays drawn so far (lets tests wait for the background computation)
        self.n_overlays = 0
        self.overlay_data: list[tuple[str, list[float]]] = []
        #: returns False while the JAX warm-up is still compiling (avoids blocking the GUI)
        self.ready_check: Callable[[], bool] = lambda: True
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self.update_overlay)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("snapshot name")
        self.snap_btn = QPushButton("Take snapshot")
        self.restore_btn = QPushButton("Restore selected")
        self.delete_btn = QPushButton("Delete selected")
        self.list = QListWidget()
        self.list.setMaximumHeight(120)
        self.combo_a = QComboBox()
        self.combo_b = QComboBox()
        self.info = QLabel("")
        self.plot = tuning_plot("Tuning deviation: A (blue) vs B (red)")

        row = QHBoxLayout()
        row.addWidget(self.name_edit)
        row.addWidget(self.snap_btn)
        row2 = QHBoxLayout()
        row2.addWidget(self.restore_btn)
        row2.addWidget(self.delete_btn)
        pick = QHBoxLayout()
        pick.addWidget(QLabel("A"))
        pick.addWidget(self.combo_a, 1)
        pick.addWidget(QLabel("B"))
        pick.addWidget(self.combo_b, 1)
        lay = QVBoxLayout(self)
        lay.addLayout(row)
        lay.addWidget(self.list)
        lay.addLayout(row2)
        lay.addLayout(pick)
        lay.addWidget(self.info)
        lay.addWidget(self.plot, 1)

        self.snap_btn.clicked.connect(self.take_snapshot)
        self.restore_btn.clicked.connect(self.restore_selected)
        self.delete_btn.clicked.connect(self.delete_selected)
        self.combo_a.currentIndexChanged.connect(self.update_overlay)
        self.combo_b.currentIndexChanged.connect(self.update_overlay)
        model.snapshots_changed.connect(self.refresh)
        model.changed.connect(self._current_changed)
        self.refresh()

    def take_snapshot(self) -> None:
        self.model.take_snapshot(self.name_edit.text().strip())
        self.name_edit.clear()

    def restore_selected(self) -> None:
        row = self.list.currentRow()
        if row >= 0:
            self.model.restore_snapshot(row)

    def delete_selected(self) -> None:
        row = self.list.currentRow()
        if row >= 0:
            self.model.delete_snapshot(row)

    def refresh(self) -> None:
        names = [f"{s.name}  ({s.time})" for s in self.model.snapshots]
        self.list.clear()
        self.list.addItems(names)
        for c in (self.combo_a, self.combo_b):
            sel = c.currentIndex()
            c.blockSignals(True)
            c.clear()
            c.addItems([CURRENT] + [s.name for s in self.model.snapshots])
            c.setCurrentIndex(min(max(sel, 0), c.count() - 1))
            c.blockSignals(False)
        if len(self.model.snapshots) > 0 and self.combo_b.currentIndex() == 0:
            self.combo_a.blockSignals(True)
            self.combo_a.setCurrentIndex(1)
            self.combo_a.blockSignals(False)
        self.update_overlay()

    def _current_changed(self) -> None:
        if self.combo_a.currentIndex() == 0 or self.combo_b.currentIndex() == 0:
            self._timer.start()

    def _project_for(self, index: int) -> Project | None:
        if index < 0 or index > len(self.model.snapshots):
            return None
        snaps = self.model.snapshots
        project = self.model.project if index == 0 else snaps[index - 1].to_project()
        return project if project.instrument is not None else None

    def _launch(self, jobs: dict[str, Project]) -> None:
        """Compute ``jobs`` in the worker; :meth:`update_overlay` runs again when done."""
        if self._running:
            return  # _on_done re-runs update_overlay, which picks up the newest designs
        self._running = True
        self.info.setText("computing...")
        task = _Task(jobs)
        task.signals.done.connect(self._on_done)
        self._tasks = [task]  # keep the signals object alive until it has fired
        self._pool.start(task)

    def _on_done(self, results: dict[str, AnalysisResult | Exception]) -> None:
        self._running = False
        self._cache.update(results)
        while len(self._cache) > 32:
            self._cache.pop(next(iter(self._cache)))
        self.update_overlay()

    def update_overlay(self) -> None:
        """Redraw the A/B overlay.

        The forward model never runs on the GUI thread (it can wait seconds on the JAX lock
        held by the live analysis or the optimizer): missing results are computed in a worker
        and the overlay is redrawn when they arrive.
        """
        self.overlay_data = []
        if not self.ready_check():
            self._timer.start()
            return
        pa = self._project_for(self.combo_a.currentIndex())
        pb = self._project_for(self.combo_b.currentIndex())
        if pa is None or pb is None:
            self.plot.clear()
            return
        ka, kb = pa.dumps("json"), pb.dumps("json")
        missing = {k: p for k, p in ((ka, pa), (kb, pb)) if k not in self._cache}
        if missing:
            self._launch(missing)
            return
        ra, rb = self._cache[ka], self._cache[kb]
        if isinstance(ra, Exception) or isinstance(rb, Exception):
            exc = ra if isinstance(ra, Exception) else rb
            self.plot.clear()
            self.info.setText(f"comparison failed: {type(exc).__name__}: {exc}")
            return
        notes = ra.notes
        cb = rb.cents_dict()
        import numpy as np

        b = np.array([cb.get(n, np.nan) for n in notes])
        self.overlay_data = draw_tuning(
            self.plot,
            notes,
            [
                (self.combo_a.currentText(), ra.cents, PALETTE[0]),
                (self.combo_b.currentText(), b, PALETTE[1]),
            ],
            ra.tolerance,
        )
        rms = [float(np.sqrt(np.nanmean(np.square(c)))) for c in (ra.cents, b)]
        self.info.setText(f"rms deviation: A {rms[0]:.1f} cents, B {rms[1]:.1f} cents")
        self.n_overlays += 1

    def wait(self, timeout_ms: int = 600_000) -> bool:
        """Block until the worker is idle (used on shutdown)."""
        return self._pool.waitForDone(timeout_ms)
