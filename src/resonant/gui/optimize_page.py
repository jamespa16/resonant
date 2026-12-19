"""Optimize and review: plain Free / Locked switches, then a before/after review of the result.

A finished run never changes the design by itself: the review offers Apply (one undo step),
Discard, or Save as snapshot (to compare it in Listen & compare first).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QRunnable, Qt, QThread, QThreadPool, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from resonant.geometry.excitation import Fipple
from resonant.geometry.instrument import Instrument
from resonant.gui import style
from resonant.gui.compute import AnalysisResult, compute_analysis
from resonant.gui.model import ProjectModel
from resonant.gui.summary import (
    PARAM_GROUPS,
    check_hands,
    compare_tuning,
    fmt_cents,
    geometry_changes,
    group_now,
    hole_label,
    in_tune_mask,
    summarize_tuning,
)
from resonant.project import Project

#: Parameter-group names in the optimizer's pattern syntax (see
#: :mod:`resonant.optimize.parameterization`); written verbatim to ``OptimizerSettings.frozen``.
FREEZE_GROUPS = [g.pattern for g in PARAM_GROUPS]


def freeze_names(inst: Instrument | None) -> list[str]:
    """Every freezable name: the groups plus per-hole position / diameter."""
    names = list(FREEZE_GROUPS)
    if inst is not None:
        for i, h in enumerate(inst.holes):
            label = h.name or f"H{i + 1}"
            names += [f"hole:{label}.position", f"hole:{label}.diameter"]
    return names


class OptimizeWorker(QThread):
    """Runs ``resonant.optimize.optimize`` off the GUI thread (looked up at run time)."""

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


class _Signals(QObject):
    done = Signal(object, object, object)  # result, before analysis, after analysis


class _ReviewTask(QRunnable):
    """Tuning of the design before and after the run (no impedance curves).

    ``result`` is the optimizer result the review is for; it comes back with ``done`` so a
    review that arrives after a newer result can be told apart.
    """

    def __init__(self, result: Any, before: Project, after: Project) -> None:
        super().__init__()
        self.result, self.before, self.after = result, before, after
        self.signals = _Signals()

    def run(self) -> None:
        out: list[AnalysisResult | Exception] = []
        for p in (self.before, self.after):
            try:
                out.append(compute_analysis(p, with_impedance=False, with_metrics=False))
            except Exception as exc:
                out.append(exc)
        self.signals.done.emit(self.result, out[0], out[1])


def _table(cols: list[str]) -> QTableWidget:
    t = QTableWidget(0, len(cols))
    t.setHorizontalHeaderLabels(cols)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    t.setShowGrid(False)
    return t


class OptimizePage(QWidget):
    back_requested = Signal()
    compare_requested = Signal()

    def __init__(self, model: ProjectModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("page")
        self.model = model
        self.worker: OptimizeWorker | None = None
        #: the finished run awaiting review (``None`` once applied, discarded or saved)
        self.last_result: Any = None
        self.outcome = ""
        self.base: Project | None = None  # the design the run started from
        self.before: AnalysisResult | None = None
        self.after: AnalysisResult | None = None
        #: why the pending result's tuning could not be computed ("" when it could)
        self.review_error = ""
        self._prev: tuple[Any, AnalysisResult | None, str] | None = None
        self.iterations: list[int] = []
        self.losses: list[float] = []
        self._offset = 0
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._tasks: list[_ReviewTask] = []
        self.n_reviews = 0

        back = style.button("‹ Back to the design", "link")
        back.clicked.connect(self.back_requested.emit)
        self.title = style.label("Optimize", "h1")
        top = QVBoxLayout()
        top.setSpacing(2)
        top.addWidget(back, 0, Qt.AlignmentFlag.AlignLeft)
        top.addWidget(self.title)

        row = QHBoxLayout()
        row.setSpacing(14)
        row.addWidget(self._setup_card(), 0)
        row.addWidget(self._review_card(), 1)

        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(24, 14, 24, 18)
        lay.setSpacing(12)
        lay.addLayout(top)
        lay.addLayout(row, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(inner)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        model.changed.connect(self._model_changed)
        model.optimizer_changed.connect(self._load_settings)
        self._load_settings()
        self._model_changed()
        self._show_review()

    # -- setup ------------------------------------------------------------------------------
    def _setup_card(self) -> QWidget:
        c = style.Card("What may change?")
        c.setFixedWidth(420)
        grid = QGridLayout()
        grid.setVerticalSpacing(10)
        self.switches: dict[str, style.Switch] = {}
        self.now_labels: dict[str, Any] = {}
        for r, g in enumerate(PARAM_GROUPS):
            col = QVBoxLayout()
            col.setSpacing(0)
            col.addWidget(style.label(g.label, "h2"))
            now = style.label("", "muted")
            col.addWidget(now)
            self.now_labels[g.key] = now
            grid.addLayout(col, r, 0)
            sw = style.Switch()
            sw.setAccessibleName(f"{g.label} may change")
            sw.toggled.connect(self._switch_toggled)
            self.switches[g.key] = sw
            grid.addWidget(sw, r, 1, Qt.AlignmentFlag.AlignRight)
        c.body.addLayout(grid)
        self.extra_locks = style.label("", "muted", wrap=True)
        c.body.addWidget(self.extra_locks)
        self.design_fingerings, _ = self._option(
            c,
            "Let it choose fingerings too",
            "Searches cross-fingerings and half-holes. Off: keeps today's chart.",
        )
        self.voice_fipple, self.voice_help = self._option(
            c,
            "Let it shape the fipple",
            "Sizes the window and flue with the bore and keeps every note's blowing pressure "
            "playable. Off: keeps the fipple as it is.",
        )
        self.bore_flare, _ = self._option(
            c,
            "Let the bore flare into a bell",
            "Widens the foot into a bell (its length, mouth and shape are free); the body "
            "follows it. Off: cones and cylinders only.",
        )
        it = QHBoxLayout()
        it.addWidget(style.label("Max iterations", "muted"))
        self.max_iter = QSpinBox()
        self.max_iter.setRange(1, 100000)
        self.max_iter.valueChanged.connect(self._store_settings)
        it.addWidget(self.max_iter)
        it.addStretch(1)
        c.body.addLayout(it)
        btns = QHBoxLayout()
        self.start_btn = style.button("Run optimizer", "primary")
        self.start_btn.clicked.connect(lambda: self.start())
        self.cancel_btn = style.button("Stop")
        self.cancel_btn.clicked.connect(self.cancel)
        btns.addWidget(self.start_btn)
        btns.addWidget(self.cancel_btn)
        btns.addStretch(1)
        c.body.addLayout(btns)
        self.status = style.label("", "muted", wrap=True)
        c.body.addWidget(self.status)
        self.plot = pg.PlotWidget()
        self.plot.setBackground(style.SURFACE)
        self.plot.setLabel("bottom", "iteration")
        self.plot.setLabel("left", "loss")
        self.plot.setLogMode(x=False, y=True)
        self.plot.setMinimumHeight(140)
        self.plot.setMaximumHeight(240)
        self.plot.hideButtons()
        self.curve = self.plot.plot(pen=pg.mkPen(style.BLUE, width=2))
        c.body.addWidget(self.plot)
        c.body.addWidget(
            style.label(
                "The design stays editable while it runs; the result waits here for review and "
                "never replaces your geometry on its own.",
                "muted",
                wrap=True,
            )
        )
        c.body.addStretch(1)
        return c

    def _review_card(self) -> QWidget:
        c = style.Card()
        head = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(2)
        self.headline = style.label("", "h2")
        self.sub = style.label("", "muted", wrap=True)
        col.addWidget(self.headline)
        col.addWidget(self.sub)
        head.addLayout(col, 1)
        self.discard_btn = style.button("Discard")
        self.discard_btn.clicked.connect(self.discard)
        self.again_btn = style.button("Run again from this result")
        self.again_btn.clicked.connect(self.run_again)
        self.snap_btn = style.button("Save as snapshot")
        self.snap_btn.clicked.connect(self.save_snapshot)
        self.apply_btn = style.button("Apply to design", "primary")
        self.apply_btn.clicked.connect(self.apply)
        for b in (self.discard_btn, self.again_btn, self.snap_btn, self.apply_btn):
            head.addWidget(b, 0, Qt.AlignmentFlag.AlignTop)
        self.compare_btn = style.button("Compare in Listen & compare", "link")
        self.compare_btn.clicked.connect(self.compare_requested.emit)
        head.addWidget(self.compare_btn, 0, Qt.AlignmentFlag.AlignTop)
        c.body.addLayout(head)
        tiles = QHBoxLayout()
        self.t_before, self.before_big, self.before_small = style.stat_tile("BEFORE")
        self.t_after, self.after_big, self.after_small = style.stat_tile("AFTER")
        self.t_hands, self.hands_big, self.hands_small = style.stat_tile("HANDS")
        for t in (self.t_before, self.t_after, self.t_hands):
            tiles.addWidget(t)
        c.body.addLayout(tiles)
        tables_w = QWidget()
        tables = QHBoxLayout(tables_w)
        tables.setContentsMargins(0, 0, 0, 0)
        left = QVBoxLayout()
        left.addWidget(style.label("Tuning per note", "h2"))
        self.tuning_table = _table(["Note", "Before", "After"])
        left.addWidget(self.tuning_table)
        right = QVBoxLayout()
        right.addWidget(style.label("Geometry it would change", "h2"))
        self.geo_table = _table(["Parameter", "Now (mm)", "Result (mm)"])
        right.addWidget(self.geo_table)
        right.addWidget(
            style.label(
                "Rows with no change are hidden. After applying, Edit › Undo puts the old "
                "geometry back.",
                "muted",
                wrap=True,
            )
        )
        tables.addLayout(left, 1)
        tables.addLayout(right, 1)
        c.body.addWidget(tables_w, 1)
        c.body.addStretch(0)
        self.review_box = [self.t_before, self.t_after, self.t_hands, tables_w]
        return c

    # -- settings ---------------------------------------------------------------------------
    def frozen(self) -> list[str]:
        """Frozen patterns: the locked switches plus any per-hole names from the project."""
        groups = {g.pattern for g in PARAM_GROUPS}
        extra = [f for f in self.model.project.optimizer.frozen if f not in groups]
        return [g.pattern for g in PARAM_GROUPS if self.switches[g.key].isChecked()] + extra

    def set_frozen(self, names: list[str]) -> None:
        self.model.set_frozen(list(names))

    def _option(self, c: style.Card, text: str, help_text: str) -> tuple[QCheckBox, QLabel]:
        """A checkbox with a wrapped help line under it, stored in the optimizer settings."""
        box = QCheckBox(text)
        box.toggled.connect(self._store_settings)
        c.body.addWidget(box)
        help_label = style.label(help_text, "muted", wrap=True)
        c.body.addWidget(help_label)
        return box, help_label

    def _load_settings(self) -> None:
        o = self.model.project.optimizer
        frozen = set(o.frozen)
        for g in PARAM_GROUPS:
            self.switches[g.key].set_locked(g.pattern in frozen)
        extra = [f for f in o.frozen if f not in {g.pattern for g in PARAM_GROUPS}]
        self.extra_locks.setText(
            "Also locked by the project file: " + ", ".join(extra) if extra else ""
        )
        self.extra_locks.setVisible(bool(extra))
        for w, v in (
            (self.max_iter, o.max_iterations),
            (self.design_fingerings, o.design_fingerings),
            (self.voice_fipple, o.voice_fipple),
            (self.bore_flare, o.bore_flare),
        ):
            w.blockSignals(True)
            if isinstance(w, QSpinBox):
                w.setValue(int(v))
            else:
                w.setChecked(bool(v))
            w.blockSignals(False)

    def _switch_toggled(self, *_: object) -> None:
        self._store_settings()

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

    def _store_settings(self, *_: object) -> None:
        self.model.set_optimizer_quiet(self.settings())

    def _model_changed(self) -> None:
        inst = self.model.instrument
        self.title.setText(f"Optimize the {self.model.project.metadata.name or 'design'}")
        for key, lab in self.now_labels.items():
            lab.setText(group_now(key, inst))
        fipple = (
            inst is not None and isinstance(inst.excitation, Fipple) and (inst.family != "ocarina")
        )
        self.voice_fipple.setVisible(fipple)
        self.voice_help.setVisible(fipple)
        self._update_buttons()

    # -- run control ------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _update_buttons(self) -> None:
        run = self.running
        pending = self.last_result is not None
        self.start_btn.setEnabled(not run and self.model.instrument is not None)
        self.cancel_btn.setEnabled(run)
        for w in (
            *self.switches.values(),
            self.max_iter,
            self.design_fingerings,
            self.voice_fipple,
            self.bore_flare,
        ):
            w.setEnabled(not run)
        for b in (self.apply_btn, self.discard_btn, self.snap_btn, self.again_btn):
            b.setVisible(pending)
            b.setEnabled(not run)
        self.compare_btn.setVisible(self.outcome == "snapshot")

    def start(self, keep_history: bool = False, base: Project | None = None) -> None:
        """Run the optimizer from ``base`` (default: the current design)."""
        if self.running or self.model.instrument is None:
            return
        self._store_settings()
        settings = self.settings()
        start_from = base or self.model.project
        if base is None:
            self.base = self.model.project
        if not keep_history:
            self.iterations, self.losses, self._offset = [], [], 0
            self.curve.setData([], [])
        # A run continued from a pending result keeps it until the new run succeeds, so a
        # failed or unavailable run can hand it back for review.
        self._prev = (
            (self.last_result, self.after, self.review_error)
            if self.last_result is not None
            else None
        )
        self.review_error = ""
        self.last_result = None
        self.outcome = "running"
        self.after = None
        self.status.setText("Running...")
        self.worker = OptimizeWorker(
            start_from.model_copy(update={"optimizer": settings}), settings, self
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_result)
        self.worker.unavailable.connect(self._on_unavailable)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_thread_finished)
        self.worker.start()
        self._show_review()
        self._update_buttons()

    def cancel(self) -> None:
        if self.worker is not None and self.running:
            self.worker.cancel()
            self.status.setText("Stopping after this iteration...")

    def run_again(self) -> None:
        """Continue from the pending result without applying it to the design."""
        if self.running or self.last_result is None or self.base is None:
            return
        start = self.base.model_copy(update={"instrument": self.last_result.instrument})
        self._offset = (self.iterations[-1] + 1) if self.iterations else 0
        self.start(keep_history=True, base=start)

    def apply(self) -> None:
        if self.last_result is None:
            return
        self.model.set_instrument(self.last_result.instrument, "Apply optimization result")
        self.last_result = None
        self.outcome = "applied"
        self._show_review()
        self._update_buttons()

    def discard(self) -> None:
        if self.last_result is None:
            return
        self.last_result = None
        self.outcome = "discarded"
        self._show_review()
        self._update_buttons()

    def save_snapshot(self, name: str = "") -> None:
        if self.last_result is None:
            return
        n = sum(1 for s in self.model.snapshots if s.name.startswith("optimized")) + 1
        base = self.base or self.model.project
        snap = self.model.take_snapshot(
            name or f"optimized {n}",
            base.model_copy(update={"instrument": self.last_result.instrument}),
        )
        self.snapshot_name = snap.name
        self.last_result = None
        self.outcome = "snapshot"
        self._show_review()
        self._update_buttons()

    def wait(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait(30_000)
        self._pool.waitForDone(60_000)

    # -- worker signals ---------------------------------------------------------------------
    def _on_progress(self, iteration: int, loss: float) -> None:
        self.iterations.append(iteration + self._offset)
        self.losses.append(loss)
        self.curve.setData(self.iterations, np.maximum(self.losses, 1e-12))
        self.status.setText(f"Iteration {iteration + self._offset}, loss {loss:.4g}")

    def _on_result(self, result: Any) -> None:
        self._prev = None
        self.last_result = result
        self.outcome = "pending"
        if not self.losses and getattr(result, "history", None):
            self.iterations = list(range(len(result.history)))
            self.losses = [float(v) for v in result.history]
            self.curve.setData(self.iterations, np.maximum(self.losses, 1e-12))
        self.status.setText(f"Finished: final loss {result.loss:.4g}.")
        # The previous result's analysis no longer applies; this one's arrives in _on_review.
        self.before = self.after = None
        self.review_error = ""
        base = self.base or self.model.project
        task = _ReviewTask(result, base, base.model_copy(update={"instrument": result.instrument}))
        # Connect bound methods only: PySide holds a lambda strongly, and a lambda that
        # captures the task makes a task -> signals -> lambda -> task cycle. Python's cycle
        # collector may then destroy the signals QObject on a worker thread, which can
        # deadlock with the GUI thread (Qt lock vs GIL).
        task.signals.done.connect(self._on_review)
        self._tasks.append(task)  # kept until it reports back
        self._pool.start(task)
        self._show_review()

    def _on_review(self, result: Any, before: object, after: object) -> None:
        self._tasks = [t for t in self._tasks if t.result is not result]  # it has reported
        if result is not self.last_result:
            # A review that waited on the JAX lock behind a later run: it describes a result
            # that is no longer the one awaiting review, and showing it next to that result's
            # Apply button would be wrong.
            return
        self.before = before if isinstance(before, AnalysisResult) else None
        self.after = after if isinstance(after, AnalysisResult) else None
        err = after if isinstance(after, Exception) else None
        self.review_error = f"{type(err).__name__}: {err}" if err is not None else ""
        self.n_reviews += 1
        self._show_review()

    def _on_unavailable(self, msg: str) -> None:
        self._run_ended(f"Optimizer not available yet: {msg}")

    def _on_failed(self, msg: str) -> None:
        self._run_ended(f"Optimization failed: {msg}")

    def _run_ended(self, text: str) -> None:
        """A run ended without a result: bring back the result it continued from, if any."""
        self.outcome = ""
        if self._prev is not None:
            self.last_result, self.after, self.review_error = self._prev
            self._prev = None
            self.outcome = "pending"
            text += " The previous result is still here to review."
        self.status.setText(text)
        self._show_review()
        self._update_buttons()

    def _on_thread_finished(self) -> None:
        self._update_buttons()

    # -- review -----------------------------------------------------------------------------
    def _show_review(self) -> None:
        o = self.outcome
        heads = {
            "": ("No result yet", "Pick what may change, then run the optimizer."),
            "running": ("Running...", "The result will wait here for review."),
            "pending": (
                "Result ready to review",
                f"Finished {len(self.losses)} iterations · nothing has changed in your design yet",
            ),
            "applied": (
                "Applied to the design",
                "Edit › Undo reverts it. Design now shows the new tuning.",
            ),
            "discarded": ("Result discarded", "Your geometry is as it was."),
            "snapshot": (
                f'Saved as snapshot "{getattr(self, "snapshot_name", "")}"',
                "Compare it with the current design in Listen & compare.",
            ),
        }
        h, s = heads.get(o, ("", ""))
        if o == "pending" and self.base is not None and self.model.project != self.base:
            s += ". The design changed since this run started: applying replaces those edits."
        if o == "pending" and self.review_error:
            s += f". Could not compute the result's tuning ({self.review_error})."
        self.headline.setText(h)
        self.sub.setText(s)
        show = o in ("pending", "applied", "snapshot", "discarded") and self.before is not None
        for w in self.review_box:
            w.setVisible(show or o == "pending")
        self._fill_review()
        self._update_buttons()

    def _fill_review(self) -> None:
        b, a = self.before, self.after
        if b is not None:
            sb = summarize_tuning(b.notes, b.cents, b.tolerance, b.target)
            self.before_big.setText(f"{sb.n_in_tune} / {sb.n_total} in tune")
            self.before_small.setText(sb.detail.split(" · ")[0] + self._worst(sb.worst))
        if a is not None:
            sa = summarize_tuning(a.notes, a.cents, a.tolerance, a.target)
            self.after_big.setText(f"{sa.n_in_tune} / {sa.n_total} in tune")
            self.after_small.setText(sa.detail.split(" · ")[0] + self._worst(sa.worst))
        elif self.last_result is not None and self.review_error:
            self.after_big.setText("could not compute")
            self.after_small.setText(self.review_error)
        elif self.last_result is not None:
            self.after_big.setText("computing...")
            self.after_small.setText("")
        # hands
        res = self.last_result
        new_inst = res.instrument if res is not None else None
        base_inst = self.base.instrument if self.base is not None else self.model.instrument
        lim = self.model.project.targets.ergonomics.resolved()
        if new_inst is not None and base_inst is not None:
            cb, ca = check_hands(base_inst, lim), check_hands(new_inst, lim)
            if ca.widest is not None:
                w = ca.widest
                self.hands_big.setText(
                    f"{hole_label(new_inst, w.a)} to {hole_label(new_inst, w.b)} {w.mm:.0f} mm"
                )
                was = f", was {cb.widest.mm:.0f} mm" if cb.widest else ""
                self.hands_small.setText(
                    (f"{len(ca.issues)} hand issues" if ca.issues else "fits these hands")
                    + f" · limit {lim.max_finger_span * 1e3:.0f} mm{was}"
                )
            self._fill_geo(base_inst, new_inst)
        # tuning table
        t = self.tuning_table
        if b is None:
            t.setRowCount(0)
            return
        ac = a.cents_dict() if a is not None else {}
        t.setRowCount(len(b.notes))
        okb = in_tune_mask(b.cents, b.tolerance)
        for i, n in enumerate(b.notes):
            ca_ = ac.get(n, np.nan)
            cells = [
                n,
                fmt_cents(float(b.cents[i])),
                fmt_cents(ca_) if a is not None else ("—" if self.review_error else "…"),
            ]
            for j, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if j == 1:
                    it.setForeground(QBrush(QColor(style.BLUE if okb[i] else style.ORANGE_TEXT)))
                if j == 2 and a is not None:
                    ok = abs(ca_) <= float(b.tolerance[i]) if np.isfinite(ca_) else False
                    it.setForeground(QBrush(QColor(style.BLUE if ok else style.ORANGE_TEXT)))
                t.setItem(i, j, it)
        if a is not None:
            cmp = compare_tuning(b.cents, np.array([ac.get(n, np.nan) for n in b.notes]))
            if self.outcome == "pending":
                self.sub.setText(
                    self.sub.text() + f". {cmp.text.replace('B is', 'The result is')}."
                )

    @staticmethod
    def _worst(w: tuple[str, float] | None) -> str:
        return f" · worst {w[0]} {fmt_cents(w[1])}" if w else ""

    def _fill_geo(self, before: Instrument, after: Instrument) -> None:
        rows = geometry_changes(before, after)
        g = self.geo_table
        g.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, text in enumerate((r.parameter, r.now, r.result)):
                g.setItem(i, j, QTableWidgetItem(text))
