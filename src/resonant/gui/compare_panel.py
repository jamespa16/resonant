"""Version history and side-by-side comparison of design snapshots."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QTimer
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

CURRENT = "(current design)"


class ComparePanel(QWidget):
    """Snapshots of the project; overlays the tuning deviation of two of them."""

    def __init__(self, model: ProjectModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self._cache: dict[str, AnalysisResult] = {}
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

    def _result_for(self, index: int) -> AnalysisResult | None:
        if index < 0 or index > len(self.model.snapshots):
            return None
        snaps = self.model.snapshots
        project = self.model.project if index == 0 else snaps[index - 1].to_project()
        if project.instrument is None:
            return None
        key = project.dumps("json")
        if key not in self._cache:
            self._cache[key] = compute_analysis(project, with_impedance=False, with_metrics=False)
            if len(self._cache) > 32:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    def update_overlay(self) -> None:
        self.overlay_data = []
        if not self.ready_check():
            self._timer.start()
            return
        ra = self._result_for(self.combo_a.currentIndex())
        rb = self._result_for(self.combo_b.currentIndex())
        if ra is None or rb is None:
            self.plot.clear()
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
