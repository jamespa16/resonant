"""Optimization runner: start / cancel / resume, convergence plot, frozen parameters, accept."""

from __future__ import annotations

from typing import Any

import pyqtgraph as pg
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from resonant.geometry.instrument import Instrument
from resonant.gui.model import ProjectModel
from resonant.project import Project

#: Parameter-group names offered in the freeze list, in the optimizer's pattern syntax
#: (see :mod:`resonant.optimize.parameterization`); written verbatim to
#: ``OptimizerSettings.frozen``.
FREEZE_GROUPS = [
    "bore.length",
    "bore.radius",
    "bore.flare",
    "hole:*.position",
    "hole:*.diameter",
    "hole:*.chimney",
]


def freeze_names(inst: Instrument | None) -> list[str]:
    """Names offered for freezing: the groups plus per-hole position / diameter."""
    names = list(FREEZE_GROUPS)
    if inst is not None:
        for i, h in enumerate(inst.holes):
            label = h.name or f"H{i + 1}"
            names += [f"hole:{label}.position", f"hole:{label}.diameter"]
    return names


class OptimizeWorker(QThread):
    """Runs ``resonant.optimize.optimize`` off the GUI thread.

    The function is looked up at run time (``resonant.optimize.optimize``) so it can be replaced.
    """

    progress = Signal(int, float)
    finished_ok = Signal(object)
    unavailable = Signal(str)
    failed = Signal(str)

    def __init__(self, project: Project, settings: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.project = project
        self.settings = settings
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def _callback(self, iteration: int, loss: float) -> bool:
        self.progress.emit(int(iteration), float(loss))
        return self._cancel

    def run(self) -> None:
        try:
            import resonant.optimize as opt
            from resonant.gui.compute import JAX_LOCK

            with JAX_LOCK:
                result = opt.optimize(self.project, self.settings, self._callback)
        except NotImplementedError as exc:
            self.unavailable.emit(str(exc) or "optimizer not implemented yet")
            return
        except ImportError as exc:
            self.unavailable.emit(f"optimizer not available: {exc}")
            return
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.finished_ok.emit(result)


class OptimizePanel(QWidget):
    def __init__(self, model: ProjectModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.worker: OptimizeWorker | None = None
        self.last_result: Any = None
        self.iterations: list[int] = []
        self.losses: list[float] = []
        self._offset = 0

        self.max_iter = QSpinBox()
        self.max_iter.setRange(1, 100000)
        self.max_iter.setValue(model.project.optimizer.max_iterations)
        self.design_fingerings = QCheckBox("Optimizer chooses the fingering chart")
        self.design_fingerings.setToolTip(
            "Search fingerings (cross-fingerings, half-holes, registers) for every target note "
            "together with the geometry. Unchecked: keep the chart from the Fingerings tab."
        )
        self.design_fingerings.setChecked(model.project.optimizer.design_fingerings)
        self.voice_fipple = QCheckBox("Optimizer designs the fipple (window, flue)")
        self.voice_fipple.setToolTip(
            "Size the window and windway with the bore, within the voicing rules, and keep every "
            "note's blowing pressure playable. Unchecked: keep the fipple as it is."
        )
        self.voice_fipple.setChecked(model.project.optimizer.voice_fipple)
        self.bore_flare = QCheckBox("Bore may flare into a bell at the foot")
        self.bore_flare.setToolTip(
            "Besides cones and cylinders, let the optimizer widen the end of the bore into a "
            "bell (its length, mouth size and shape are free). The body keeps its radius and "
            "flares with the bell, at the wall thickness."
        )
        self.bore_flare.setChecked(model.project.optimizer.bore_flare)
        self.freeze = QListWidget()
        self.freeze.setMaximumHeight(110)
        self.start_btn = QPushButton("Start")
        self.cancel_btn = QPushButton("Cancel")
        self.resume_btn = QPushButton("Resume")
        self.accept_btn = QPushButton("Accept result")
        self.status = QLabel("idle")
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMaximumHeight(110)
        self.plot = pg.PlotWidget(title="Convergence")
        self.plot.setLabel("bottom", "iteration")
        self.plot.setLabel("left", "loss")
        self.curve = self.plot.plot(pen=pg.mkPen("#1f77b4", width=2))

        row = QHBoxLayout()
        for b in (self.start_btn, self.cancel_btn, self.resume_btn, self.accept_btn):
            row.addWidget(b)
        it = QHBoxLayout()
        it.addWidget(QLabel("Max iterations"))
        it.addWidget(self.max_iter)
        it.addStretch(1)
        lay = QVBoxLayout(self)
        lay.addLayout(it)
        lay.addWidget(self.design_fingerings)
        lay.addWidget(self.voice_fipple)
        lay.addWidget(self.bore_flare)
        lay.addWidget(QLabel("Frozen parameters (checked = held fixed)"))
        lay.addWidget(self.freeze)
        lay.addLayout(row)
        lay.addWidget(self.status)
        lay.addWidget(self.plot, 1)
        lay.addWidget(self.report)

        self.start_btn.clicked.connect(self.start)
        self.cancel_btn.clicked.connect(self.cancel)
        self.resume_btn.clicked.connect(self.resume)
        self.accept_btn.clicked.connect(self.accept_result)
        model.changed.connect(self._refresh_names)
        self._names: list[str] = []
        self._refresh_names(force=True)
        self._update_buttons()

    # -- freeze list ------------------------------------------------------------------------
    def _refresh_names(self, force: bool = False) -> None:
        names = freeze_names(self.model.instrument)
        if names == self._names and not force:
            return
        keep = set(self.frozen())
        keep |= set(self.model.project.optimizer.frozen) if force else set()
        self.freeze.clear()
        for n in names:
            it = QListWidgetItem(n)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if n in keep else Qt.CheckState.Unchecked)
            self.freeze.addItem(it)
        self._names = names

    def frozen(self) -> list[str]:
        return [
            self.freeze.item(i).text()
            for i in range(self.freeze.count())
            if self.freeze.item(i).checkState() == Qt.CheckState.Checked
        ]

    def set_frozen(self, names: list[str]) -> None:
        for i in range(self.freeze.count()):
            it = self.freeze.item(i)
            it.setCheckState(
                Qt.CheckState.Checked if it.text() in names else Qt.CheckState.Unchecked
            )

    # -- run control ------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _update_buttons(self) -> None:
        run = self.running
        self.start_btn.setEnabled(not run and self.model.instrument is not None)
        self.resume_btn.setEnabled(not run and self.model.instrument is not None)
        self.cancel_btn.setEnabled(run)
        self.accept_btn.setEnabled(not run and self.last_result is not None)
        self.max_iter.setEnabled(not run)
        self.freeze.setEnabled(not run)
        self.design_fingerings.setEnabled(not run)
        self.voice_fipple.setEnabled(not run)
        self.bore_flare.setEnabled(not run)

    def settings(self) -> Any:
        return self.model.project.optimizer.model_copy(
            update={
                "max_iterations": self.max_iter.value(),
                "frozen": self.frozen(),
                "design_fingerings": self.design_fingerings.isChecked(),
                "voice_fipple": self.voice_fipple.isChecked(),
                "bore_flare": self.bore_flare.isChecked(),
            }
        )

    def start(self, keep_history: bool = False) -> None:
        if self.running or self.model.instrument is None:
            return
        settings = self.settings()
        self.model.set_optimizer_quiet(settings)
        if not keep_history:
            self.iterations, self.losses, self._offset = [], [], 0
            self.curve.setData([], [])
        self.last_result = None
        self.report.clear()
        self.status.setText("running...")
        self.worker = OptimizeWorker(self.model.project, settings, self)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_result)
        self.worker.unavailable.connect(self._on_unavailable)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_thread_finished)
        self.worker.start()
        self._update_buttons()

    def cancel(self) -> None:
        if self.worker is not None and self.running:
            self.worker.cancel()
            self.status.setText("cancelling...")

    def resume(self) -> None:
        """Re-run from the current geometry (accepting the last unaccepted result first)."""
        if self.running:
            return
        if self.last_result is not None:
            self.accept_result()
        self._offset = (self.iterations[-1] + 1) if self.iterations else 0
        self.start(keep_history=True)

    def accept_result(self) -> None:
        if self.last_result is None:
            return
        self.model.set_instrument(self.last_result.instrument, "Accept optimization result")
        self.last_result = None
        self.status.setText("result accepted (Edit > Undo reverts)")
        self._update_buttons()

    def wait(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait(30_000)

    # -- worker signals ---------------------------------------------------------------------
    def _on_progress(self, iteration: int, loss: float) -> None:
        self.iterations.append(iteration + self._offset)
        self.losses.append(loss)
        self.curve.setData(self.iterations, self.losses)
        self.status.setText(f"iteration {iteration + self._offset}, loss {loss:.4g}")

    def _on_result(self, result: Any) -> None:
        self.last_result = result
        if not self.losses and getattr(result, "history", None):
            self.iterations = list(range(len(result.history)))
            self.losses = [float(v) for v in result.history]
            self.curve.setData(self.iterations, self.losses)
        lines = [f"final loss: {result.loss:.6g}"]
        errs = getattr(result, "pitch_errors_cents", {}) or {}
        if errs:
            lines.append(
                "pitch errors (cents): " + ", ".join(f"{n} {e:+.1f}" for n, e in errs.items())
            )
        info = getattr(result, "info", {}) or {}
        changed = set(info.get("fingerings_changed") or ())
        if changed:
            lines.append(
                "fingerings chosen by the optimizer: "
                + ", ".join(
                    f"{f.note} {f.pattern}" + (f" (r{f.resonance})" if f.resonance > 1 else "")
                    for f in result.instrument.fingerings.fingerings
                    if f.note in changed
                )
            )
        if info:
            lines.append("info: " + ", ".join(f"{k}={v}" for k, v in info.items()))
        self.report.setPlainText("\n".join(lines))
        self.status.setText("finished - accept the result to apply it")

    def _on_unavailable(self, msg: str) -> None:
        self.status.setText(f"Optimizer not available yet: {msg}")

    def _on_failed(self, msg: str) -> None:
        self.status.setText(f"Optimization failed: {msg}")

    def _on_thread_finished(self) -> None:
        self._update_buttons()
