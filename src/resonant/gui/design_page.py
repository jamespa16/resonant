"""Step 2, Design: the tuning result first, then the instrument strip and the note inspector."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import ValidationError
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from resonant.gui import style
from resonant.gui.compute import AnalysisResult
from resonant.gui.geometry_panel import GeometryPanel
from resonant.gui.instrument_strip import InstrumentStrip
from resonant.gui.model import ProjectModel, rebuild_instrument
from resonant.gui.plots import ImpedancePlot, TuningChart, status_colors
from resonant.gui.section import BoreSectionView
from resonant.gui.summary import (
    PARAM_GROUPS,
    TuningSummary,
    check_hands,
    fmt_cents,
    format_validation_error,
    hole_label,
    pattern_display,
    register_name,
    short_label,
    summarize_tuning,
)
from resonant.gui.view3d import View3D

#: groups offered as lock chips under the strip (the chimney switch lives on the Optimize page)
STRIP_LOCKS = ("len", "dia", "pos", "hole")
_HOLE_MERGE = 5000


class DesignPage(QWidget):
    """Shows an :class:`AnalysisResult` with the tuning verdict up front."""

    play_requested = Signal(str)  # note name
    optimize_requested = Signal()

    def __init__(self, model: ProjectModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("page")
        self.model = model
        self.result: AnalysisResult | None = None
        self.summary: TuningSummary | None = None
        self.selected_note: str | None = None
        self.tuning_data: tuple[list[str], list[float]] = ([], [])
        self._loading = False

        # -- tuning card -------------------------------------------------------------------
        tuning = style.Card()
        tuning.setObjectName("card")
        head = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(2)
        self.headline = style.label("Computing the tuning...", "h1")
        self.detail = style.label("", "muted", wrap=True)
        col.addWidget(self.headline)
        col.addWidget(self.detail)
        head.addLayout(col, 1)
        legend = QHBoxLayout()
        for color, text in (
            (style.BLUE, "In tune"),
            (style.ORANGE, "Outside tolerance"),
            (style.MUTED, "× no pitch"),
        ):
            dot = QLabel("■" if "×" not in text else "")
            dot.setStyleSheet(f"color: {color};")
            legend.addWidget(dot)
            legend.addWidget(style.label(text, "muted"))
        head.addLayout(legend)
        tuning.body.addLayout(head)
        self.chart = TuningChart()
        self.chart.setMinimumHeight(240)
        self.chart.note_clicked.connect(self._chart_clicked)
        tuning.body.addWidget(self.chart, 1)
        self.error = style.label("", wrap=True)
        style.set_prop(self.error, "tone", "error")
        tuning.body.addWidget(self.error)

        # -- instrument card ---------------------------------------------------------------
        instr = style.Card()
        trow = QHBoxLayout()
        self.instr_title = style.label("Instrument", "h2")
        trow.addWidget(self.instr_title)
        trow.addStretch(1)
        trow.addWidget(
            style.label("Drag a hole to move it, or click it to edit Ø and chimney", "muted")
        )
        instr.body.addLayout(trow)
        self.strip = InstrumentStrip()
        self.strip.hole_clicked.connect(self._select_hole)
        self.strip.hole_moved.connect(self._move_hole)
        instr.body.addWidget(self.strip)
        self.hand_warning = style.label("", wrap=True)
        instr.body.addWidget(self.hand_warning)
        self.hole_editor = self._build_hole_editor()
        instr.body.addWidget(self.hole_editor)
        locks = QHBoxLayout()
        locks.addWidget(style.label("When optimizing:", "muted"))
        self.lock_buttons: dict[str, QPushButton] = {}
        for key in STRIP_LOCKS:
            b = style.button("", "chip")
            b.setCheckable(True)
            b.toggled.connect(lambda on, k=key: self._lock_toggled(k, on))
            self.lock_buttons[key] = b
            locks.addWidget(b)
        locks.addStretch(1)
        self.more_btn = style.button("Show tables, section and 3D", "link")
        self.more_btn.setCheckable(True)
        self.more_btn.toggled.connect(self._toggle_more)
        locks.addWidget(self.more_btn)
        instr.body.addLayout(locks)
        self.geometry_panel = GeometryPanel(model)
        self.section = BoreSectionView()
        self.view3d = View3D()
        self.more = QTabWidget()
        self.more.addTab(self.geometry_panel, "Tables")
        self.more.addTab(self.section, "Bore section")
        self.more.addTab(self.view3d, "3D")
        self.more.setMinimumHeight(320)
        self.more.setVisible(False)
        self.more.currentChanged.connect(self._more_tab)
        instr.body.addWidget(self.more)

        main = QVBoxLayout()
        main.setSpacing(14)
        main.setContentsMargins(0, 0, 0, 0)
        main.addWidget(tuning, 1)
        main.addWidget(instr, 0)

        # -- inspector -------------------------------------------------------------------
        self.inspector = self._build_inspector()

        row = QHBoxLayout(self)
        row.setContentsMargins(18, 16, 18, 16)
        row.setSpacing(14)
        row.addLayout(main, 1)
        row.addWidget(self.inspector, 0)

        model.changed.connect(self._model_changed)
        model.optimizer_changed.connect(self._refresh_locks)
        self._model_changed()

    # -- construction helpers -------------------------------------------------------------
    def _build_hole_editor(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        self.hole_name = style.label("", "h2")
        lay.addWidget(self.hole_name)

        def spin(suffix: str, lo: float, hi: float, special: str = "") -> QDoubleSpinBox:
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(2)
            s.setSingleStep(0.1)
            s.setSuffix(suffix)
            s.setKeyboardTracking(False)
            if special:
                s.setSpecialValueText(special)
            return s

        self.hole_pos = spin(" mm", 0.0, 5000.0)
        self.hole_dia = spin(" mm", 0.5, 50.0)
        self.hole_chim = spin(" mm", 0.0, 50.0, special="auto (wall)")
        for text, sp in (
            ("Position", self.hole_pos),
            ("Ø", self.hole_dia),
            ("Chimney", self.hole_chim),
        ):
            lay.addWidget(style.label(text, "muted"))
            lay.addWidget(sp)
            sp.valueChanged.connect(self._hole_edited)
        lay.addStretch(1)
        close = style.button("Done", "link")
        close.clicked.connect(lambda: self._select_hole(None))
        lay.addWidget(close)
        w.setVisible(False)
        return w

    def _build_inspector(self) -> QFrame:
        card = style.Card()
        card.setFixedWidth(340)
        top = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(0)
        self.ins_note = style.label("—", "h1")
        self.ins_reg = style.label("", "muted")
        col.addWidget(self.ins_note)
        col.addWidget(self.ins_reg)
        top.addLayout(col)
        top.addStretch(1)
        self.ins_pill = QLabel("")
        style.set_prop(self.ins_pill, "pill", "neutral")
        top.addWidget(self.ins_pill, 0, Qt.AlignmentFlag.AlignTop)
        card.body.addLayout(top)
        self.ins_dots = style.label("", "big")
        self.ins_dots.setStyleSheet("font-size: 22px; letter-spacing: 2px;")
        card.body.addWidget(self.ins_dots)
        grid = QGridLayout()
        self.ins_vals: dict[str, QLabel] = {}
        for r, key in enumerate(("Target", "Predicted", "Tolerance", "Fingering")):
            grid.addWidget(style.label(key, "muted"), r, 0)
            v = style.label("")
            v.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(v, r, 1)
            self.ins_vals[key] = v
        card.body.addLayout(grid)
        card.body.addWidget(style.label("Input impedance |Z(f)|", "eyebrow"))
        self.zplot = ImpedancePlot()
        self.zplot.setMinimumHeight(170)
        card.body.addWidget(self.zplot, 1)
        card.body.addWidget(style.label("dashed: target · solid: predicted", "muted"))
        btns = QHBoxLayout()
        self.play_btn = style.button("Play", "primary")
        self.play_btn.clicked.connect(self._play)
        self.overlay_btn = style.button("Overlay all notes")
        self.overlay_btn.setCheckable(True)
        self.overlay_btn.toggled.connect(lambda _o: self._draw_inspector())
        btns.addWidget(self.play_btn)
        btns.addWidget(self.overlay_btn)
        card.body.addLayout(btns)
        card.body.addStretch(0)
        card.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        return card

    def _play(self) -> None:
        if self.selected_note:
            self.play_requested.emit(self.selected_note)

    # -- results ----------------------------------------------------------------------------
    def set_error(self, msg: str) -> None:
        self.error.setText(f"The model failed: {msg}")

    def set_result(self, r: AnalysisResult) -> None:
        self.result = r
        self.error.setText("")
        self.summary = summarize_tuning(r.notes, r.cents, r.tolerance, r.target)
        self.headline.setText(self.summary.headline)
        detail = self.summary.detail
        self.detail.setText(detail + (" · click a note to inspect it" if detail else ""))
        if self.selected_note not in r.notes:
            self.selected_note = (
                self.summary.worst[0] if self.summary.worst else (r.notes[0] if r.notes else None)
            )
        self.tuning_data = (list(r.notes), [float(v) for v in r.cents])
        self._draw_chart()
        self._draw_inspector()
        self._refresh_strip()

    def _registers(self) -> list[int]:
        inst = self.model.instrument
        if inst is None or self.result is None:
            return []
        res = {f.note: f.resonance for f in inst.fingerings.fingerings}
        return [res.get(n, 1) for n in self.result.notes]

    def _draw_chart(self) -> None:
        r = self.result
        if r is None:
            return
        sel = r.notes.index(self.selected_note) if self.selected_note in r.notes else None
        self.chart.draw(
            r.notes,
            [("current", r.cents, status_colors(r.cents, r.tolerance))],
            r.tolerance,
            groups=self._registers(),
            selected=sel,
            targeted=[bool(math.isfinite(t)) for t in r.target],
        )

    def select_note(self, note: str) -> None:
        if self.result is None or note not in self.result.notes:
            return
        self.selected_note = note
        self._draw_chart()
        self._draw_inspector()
        self._refresh_strip()

    def _chart_clicked(self, i: int) -> None:
        if self.result is not None:
            self.select_note(self.result.notes[i])

    def _draw_inspector(self) -> None:
        r = self.result
        if r is None or self.selected_note not in r.notes:
            return
        i = r.notes.index(self.selected_note)
        c, tol = float(r.cents[i]), float(r.tolerance[i])
        inst = self.model.instrument
        res = {f.note: f.resonance for f in inst.fingerings.fingerings} if inst else {}
        self.ins_note.setText(self.selected_note)
        self.ins_reg.setText(register_name(res.get(self.selected_note, 1)))
        if not math.isfinite(float(r.target[i])):
            # still in the fingering chart but switched off on the Goals keyboard
            verdict, tone = ("not a target", "neutral")
        elif not math.isfinite(c):
            verdict, tone = ("no pitch found", "warn")
        elif abs(c) <= tol:
            verdict, tone = (f"{fmt_cents(c)} · in tune", "ok")
        else:
            verdict, tone = (f"{fmt_cents(c)} · {'sharp' if c > 0 else 'flat'}", "warn")
        self.ins_pill.setText(verdict)
        style.set_prop(self.ins_pill, "pill", tone)
        pat = r.patterns[i]
        self.ins_dots.setText(pattern_display(pat))
        tg, pr = float(r.target[i]), float(r.predicted[i])
        self.ins_vals["Target"].setText(f"{tg:.1f} Hz" if math.isfinite(tg) else "not a target")
        self.ins_vals["Predicted"].setText(f"{pr:.1f} Hz" if math.isfinite(pr) else "none found")
        self.ins_vals["Tolerance"].setText(f"±{tol:g}¢")
        self.ins_vals["Fingering"].setText(pat.replace("|", " "))
        self.play_btn.setText(f"Play {self.selected_note}")
        if r.freqs.size:
            others = (
                [r.z_mag[k] for k in range(len(r.notes)) if k != i]
                if self.overlay_btn.isChecked()
                else []
            )
            self.zplot.draw(r.freqs, r.z_mag[i], tg, pr, others)

    # -- instrument -------------------------------------------------------------------------
    def _model_changed(self) -> None:
        inst = self.model.instrument
        self.section.set_instrument(inst)
        if self.more.isVisible() and self.more.currentWidget() is self.view3d:
            self.view3d.set_instrument(inst)
        self._refresh_strip()
        self._refresh_locks()
        self._refresh_hole_editor()

    def _refresh_strip(self) -> None:
        inst = self.model.instrument
        targets = self.model.project.targets
        lim = targets.ergonomics.resolved()
        check = check_hands(inst, lim, targets.ergonomics.hand_size)
        pattern = ""
        if inst is not None:
            pats = {f.note: f.pattern for f in inst.fingerings.fingerings}
            pattern = pats.get(self.selected_note or "", "")
        self.strip.set_state(inst, pattern, check.spans)
        note = self.selected_note or ""
        self.instr_title.setText(f"Instrument · fingering for {note}" if pattern else "Instrument")
        if check.issues:
            more = len(check.issues) - 1
            self.hand_warning.setText(
                "⚠ "
                + check.issues[0]
                + ". The optimizer penalises this; you can also move the hole by hand."
                + (f" ({more} more: {'; '.join(check.issues[1:])})" if more else "")
            )
            style.set_prop(self.hand_warning, "tone", "warn")
            self.hand_warning.setVisible(True)
        else:
            self.hand_warning.setVisible(False)

    def _refresh_locks(self) -> None:
        inst = self.model.instrument
        frozen = set(self.model.project.optimizer.frozen)
        patterns = {g.key: g.pattern for g in PARAM_GROUPS}
        for key, b in self.lock_buttons.items():
            locked = patterns[key] in frozen
            b.blockSignals(True)
            b.setChecked(locked)
            b.blockSignals(False)
            b.setText(f"{short_label(key, inst)} · {'Locked' if locked else 'Free'}")

    def _lock_toggled(self, key: str, locked: bool) -> None:
        pattern = {g.key: g.pattern for g in PARAM_GROUPS}[key]
        frozen = [f for f in self.model.project.optimizer.frozen if f != pattern]
        if locked:
            frozen.append(pattern)
        self.model.set_frozen(frozen)
        self._refresh_locks()

    def _toggle_more(self, on: bool) -> None:
        self.more.setVisible(on)
        self.more_btn.setText(
            "Hide tables, section and 3D" if on else "Show tables, section and 3D"
        )
        self._more_tab()

    def _more_tab(self, *_: object) -> None:
        if self.more.isVisible() and self.more.currentWidget() is self.view3d:
            self.view3d.set_instrument(self.model.instrument)

    # -- hole editing -----------------------------------------------------------------------
    def _select_hole(self, i: int | None) -> None:
        self.strip.selected_hole = i
        self.strip.update()
        self._refresh_hole_editor()

    def _refresh_hole_editor(self) -> None:
        inst = self.model.instrument
        i = self.strip.selected_hole
        if inst is None or i is None or i >= inst.n_holes:
            self.hole_editor.setVisible(False)
            return
        h = inst.holes[i]
        self._loading = True
        try:
            self.hole_name.setText(hole_label(inst, i))
            self.hole_pos.setMaximum(inst.bore.length * 1e3)
            self.hole_pos.setValue(h.position * 1e3)
            self.hole_dia.setValue(h.diameter * 1e3)
            self.hole_chim.setValue((h.chimney_height or 0.0) * 1e3)
        finally:
            self._loading = False
        self.hole_editor.setVisible(True)

    def _commit_holes(self, holes: list[dict[str, Any]], text: str, merge: int = -1) -> bool:
        inst = self.model.instrument
        if inst is None:
            return False
        try:
            new = rebuild_instrument(inst, holes=holes)
        except ValidationError as exc:
            self.hand_warning.setText(format_validation_error(exc))
            style.set_prop(self.hand_warning, "tone", "warn")
            self.hand_warning.setVisible(True)
            return False
        self.model.set_instrument(new, text, merge)
        return True

    def _hole_edited(self, *_: object) -> None:
        inst = self.model.instrument
        i = self.strip.selected_hole
        if self._loading or inst is None or i is None:
            return
        holes = [h.model_dump(mode="python") for h in inst.holes]
        holes[i]["position"] = self.hole_pos.value() * 1e-3
        holes[i]["diameter"] = self.hole_dia.value() * 1e-3
        ch = self.hole_chim.value()
        holes[i]["chimney_height"] = ch * 1e-3 if ch > 0 else None
        self._commit_holes(holes, f"Edit hole {hole_label(inst, i)}", _HOLE_MERGE + i)

    def _move_hole(self, i: int, position: float) -> None:
        inst = self.model.instrument
        if inst is None:
            return
        holes = [h.model_dump(mode="python") for h in inst.holes]
        holes[i]["position"] = position
        if self._commit_holes(holes, f"Move hole {hole_label(inst, i)}"):
            self._select_hole(i)

    def cents_array(self) -> np.ndarray:
        return np.asarray(self.tuning_data[1], dtype=float)
