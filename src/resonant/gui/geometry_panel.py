"""Geometry editor: bore segments, tone holes and the fingering chart, all in millimetres."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import ValidationError
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from resonant.geometry.instrument import Instrument
from resonant.gui.model import ProjectModel, rebuild_instrument
from resonant.gui.target_panel import format_validation_error

_SEP = {" ", "|"}
_CYCLE = {"x": "o", "o": "h", "h": "x"}
_SYMBOL = {"x": "●", "o": "○", "h": "◐"}
_COLOR = {"x": "#7f8c8d", "o": "#ffffff", "h": "#f6d58e"}


def _slots(pattern: str) -> list[int]:
    return [i for i, c in enumerate(pattern) if c not in _SEP]


def pattern_get(pattern: str, hole: int) -> str:
    return pattern[_slots(pattern)[hole]].lower()


def pattern_set(pattern: str, hole: int, ch: str) -> str:
    i = _slots(pattern)[hole]
    return pattern[:i] + ch + pattern[i + 1 :]


def pattern_insert(pattern: str, hole: int, ch: str) -> str:
    plain = "".join(pattern[i] for i in _slots(pattern))
    return plain[:hole] + ch + plain[hole:]


def pattern_remove(pattern: str, hole: int) -> str:
    plain = "".join(pattern[i] for i in _slots(pattern))
    return plain[:hole] + plain[hole + 1 :]


def _fmt(v: float | None) -> str:
    return "" if v is None else f"{v * 1e3:.3f}".rstrip("0").rstrip(".")


def _item(text: str, editable: bool = True) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    flags = Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled
    if editable:
        flags |= Qt.ItemFlag.ItemIsEditable
    it.setFlags(flags)
    return it


class GeometryPanel(QWidget):
    """Tables of bore segments, tone holes and fingerings. Every cell edit is one undo step."""

    BORE_COLS = ("Kind", "Length (mm)", "Ø in (mm)", "Ø out (mm)")
    HOLE_COLS = ("Name", "Position (mm)", "Ø (mm)", "Chimney (mm)", "Undercut Ø (mm)")

    def __init__(self, model: ProjectModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self._loading = False
        self._editing = False

        self.bore_table = QTableWidget(0, len(self.BORE_COLS))
        self.bore_table.setHorizontalHeaderLabels(list(self.BORE_COLS))
        self.hole_table = QTableWidget(0, len(self.HOLE_COLS))
        self.hole_table.setHorizontalHeaderLabels(list(self.HOLE_COLS))
        self.chart_table = QTableWidget(0, 2)
        self.error = QLabel()
        self.error.setStyleSheet("color: #c0392b;")
        self.error.setWordWrap(True)

        tabs = QTabWidget()
        tabs.addTab(self._with_buttons(self.bore_table, self._bore_buttons()), "Bore")
        tabs.addTab(self._with_buttons(self.hole_table, self._hole_buttons()), "Tone holes")
        tabs.addTab(self._with_buttons(self.chart_table, self._chart_buttons()), "Fingerings")
        self.tabs = tabs
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(self.error)

        self.bore_table.itemChanged.connect(self._bore_edited)
        self.hole_table.itemChanged.connect(self._hole_edited)
        self.chart_table.itemChanged.connect(self._chart_text_edited)
        self.chart_table.cellClicked.connect(self._chart_clicked)
        model.changed.connect(self._on_model_changed)
        self.refresh()

    # -- layout helpers -------------------------------------------------------------------
    @staticmethod
    def _with_buttons(table: QTableWidget, buttons: list[QPushButton]) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(table)
        row = QHBoxLayout()
        for b in buttons:
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        return w

    def _button(self, text: str, slot: Any) -> QPushButton:
        b = QPushButton(text)
        b.clicked.connect(slot)
        return b

    def _bore_buttons(self) -> list[QPushButton]:
        return [
            self._button("Add cylinder", lambda: self.add_segment("cylinder")),
            self._button("Add cone", lambda: self.add_segment("cone")),
            self._button("Remove", self.remove_segment),
        ]

    def _hole_buttons(self) -> list[QPushButton]:
        return [
            self._button("Add hole", self.add_hole),
            self._button("Remove hole", self.remove_hole),
        ]

    def _chart_buttons(self) -> list[QPushButton]:
        return [
            self._button("Add note", self.add_fingering),
            self._button("Remove note", self.remove_fingering),
        ]

    # -- model -> tables --------------------------------------------------------------------
    def _on_model_changed(self) -> None:
        if not self._editing:
            self.refresh()

    def refresh(self) -> None:
        inst = self.model.instrument
        self._loading = True
        try:
            self._fill_bore(inst)
            self._fill_holes(inst)
            self._fill_chart(inst)
            self.error.clear()
        finally:
            self._loading = False

    def _fill_bore(self, inst: Instrument | None) -> None:
        t = self.bore_table
        segs = inst.bore.segments if inst else []
        t.setRowCount(len(segs))
        for i, s in enumerate(segs):
            if s.kind == "cylinder":
                cells = [("cylinder", False), (_fmt(s.length), True)]
                cells += [(_fmt(2 * s.radius), True), (_fmt(2 * s.radius), False)]
            elif s.kind == "cone":
                cells = [("cone", False), (_fmt(s.length), True)]
                cells += [(_fmt(2 * s.r_in), True), (_fmt(2 * s.r_out), True)]
            else:
                cells = [("spline (edit file)", False), (_fmt(s.length), False)]
                cells += [
                    (_fmt(2 * float(s.radius_at(np.array([0.0]))[0])), False),
                    (_fmt(2 * float(s.radius_at(np.array([s.length]))[0])), False),
                ]
            for j, (text, ed) in enumerate(cells):
                t.setItem(i, j, _item(text, ed))

    def _fill_holes(self, inst: Instrument | None) -> None:
        t = self.hole_table
        holes = inst.holes if inst else []
        t.setRowCount(len(holes))
        for i, h in enumerate(holes):
            vals = [
                h.name or "",
                _fmt(h.position),
                _fmt(h.diameter),
                _fmt(h.chimney_height),
                _fmt(h.undercut_diameter),
            ]
            for j, v in enumerate(vals):
                t.setItem(i, j, _item(v))

    def _fill_chart(self, inst: Instrument | None) -> None:
        t = self.chart_table
        fs = inst.fingerings.fingerings if inst else []
        holes = inst.holes if inst else []
        t.setColumnCount(2 + len(holes))
        labels = ["Note", "Res"] + [h.name or f"H{i + 1}" for i, h in enumerate(holes)]
        t.setHorizontalHeaderLabels(labels)
        t.setRowCount(len(fs))
        for i, f in enumerate(fs):
            t.setItem(i, 0, _item(f.note))
            t.setItem(i, 1, _item(str(f.resonance)))
            for k in range(len(holes)):
                ch = pattern_get(f.pattern, k)
                it = _item(_SYMBOL[ch], editable=False)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                it.setBackground(QBrush(QColor(_COLOR[ch])))
                it.setForeground(QBrush(QColor("#000000")))
                t.setItem(i, 2 + k, it)
        for k in range(2, t.columnCount()):
            t.setColumnWidth(k, 40)
        t.setColumnWidth(0, 60)
        t.setColumnWidth(1, 36)

    # -- helpers to commit ------------------------------------------------------------------
    def _commit(self, text: str, merge_id: int = -1, **changes: Any) -> bool:
        """Apply ``changes`` to the instrument; show the validation error inline on failure."""
        inst = self.model.instrument
        if inst is None:
            return False
        try:
            new = rebuild_instrument(inst, **changes)
        except ValidationError as exc:
            self.error.setText(format_validation_error(exc))
            return False
        self.error.clear()
        self._editing = True
        try:
            self.model.set_instrument(new, text, merge_id)
        finally:
            self._editing = False
        return True

    def _structural(self, text: str, **changes: Any) -> None:
        if self._commit(text, **changes):
            self.refresh()

    @staticmethod
    def _num_mm(text: str) -> float | None:
        text = text.strip()
        return float(text) * 1e-3 if text else None

    # -- bore ------------------------------------------------------------------------------
    def _bore_edited(self, item: QTableWidgetItem) -> None:
        inst = self.model.instrument
        if self._loading or inst is None:
            return
        row, col = item.row(), item.column()
        segs = [s.model_dump(mode="python") for s in inst.bore.segments]
        try:
            v = self._num_mm(item.text())
            if v is None:
                raise ValueError("value required")
        except ValueError as exc:
            self.error.setText(f"bore: {exc}")
            return
        s = segs[row]
        if col == 1:
            s["length"] = v
        elif s["kind"] == "cylinder":
            s["radius"] = v / 2
        elif col == 2:
            s["r_in"] = v / 2
        else:
            s["r_out"] = v / 2
        if self._commit("Edit bore", 2000 + row * 10 + col, bore={"segments": segs}) and (
            s["kind"] == "cylinder" and col == 2
        ):
            self._loading = True
            self.bore_table.setItem(row, 3, _item(item.text(), False))
            self._loading = False

    def add_segment(self, kind: str) -> None:
        inst = self.model.instrument
        if inst is None:
            return
        segs = [s.model_dump(mode="python") for s in inst.bore.segments]
        last = inst.bore.segments[-1]
        r = (
            last.radius
            if last.kind == "cylinder"
            else (last.r_out if last.kind == "cone" else 0.006)
        )
        new: dict[str, Any] = {"kind": kind, "length": 0.02}
        if kind == "cylinder":
            new["radius"] = r
        else:
            new.update(r_in=r, r_out=r)
        self._structural("Add bore segment", bore={"segments": [*segs, new]})

    def remove_segment(self) -> None:
        inst = self.model.instrument
        row = self.bore_table.currentRow()
        if inst is None or row < 0:
            return
        segs = [s.model_dump(mode="python") for s in inst.bore.segments]
        del segs[row]
        self._structural("Remove bore segment", bore={"segments": segs})

    # -- holes ------------------------------------------------------------------------------
    def _hole_edited(self, item: QTableWidgetItem) -> None:
        inst = self.model.instrument
        if self._loading or inst is None:
            return
        row, col = item.row(), item.column()
        holes = [h.model_dump(mode="python") for h in inst.holes]
        try:
            if col == 0:
                holes[row]["name"] = item.text().strip() or None
            else:
                v = self._num_mm(item.text())
                key = ("", "position", "diameter", "chimney_height", "undercut_diameter")[col]
                if v is None and col < 3:
                    raise ValueError("value required")
                holes[row][key] = v
        except ValueError as exc:
            self.error.setText(f"hole: {exc}")
            return
        if self._commit("Edit tone hole", 3000 + row * 10 + col, holes=holes) and col == 0:
            self._structural_labels()

    def _structural_labels(self) -> None:
        inst = self.model.instrument
        if inst is not None:
            self._loading = True
            self._fill_chart(inst)
            self._loading = False

    def add_hole(self) -> None:
        inst = self.model.instrument
        if inst is None:
            return
        holes = [h.model_dump(mode="python") for h in inst.holes]
        sel = self.hole_table.currentRow()
        idx = sel + 1 if sel >= 0 else len(holes)
        length = inst.bore.length
        lo = holes[idx - 1]["position"] if idx > 0 else 0.0
        hi = holes[idx]["position"] if idx < len(holes) else min(length, lo + 0.04)
        ref = holes[max(idx - 1, 0)]["diameter"] if holes else 0.006
        holes.insert(idx, {"position": (lo + hi) / 2, "diameter": ref})
        chart = [
            {
                "note": f.note,
                "pattern": pattern_insert(f.pattern, idx, "x"),
                "resonance": f.resonance,
            }
            for f in inst.fingerings.fingerings
        ]
        self._structural("Add tone hole", holes=holes, fingerings={"fingerings": chart})

    def remove_hole(self) -> None:
        inst = self.model.instrument
        row = self.hole_table.currentRow()
        if inst is None or row < 0:
            return
        holes = [h.model_dump(mode="python") for h in inst.holes]
        del holes[row]
        chart = [
            {"note": f.note, "pattern": pattern_remove(f.pattern, row), "resonance": f.resonance}
            for f in inst.fingerings.fingerings
        ]
        self._structural("Remove tone hole", holes=holes, fingerings={"fingerings": chart})

    # -- fingering chart --------------------------------------------------------------------
    def _chart_data(self) -> list[dict[str, Any]]:
        inst = self.model.instrument
        assert inst is not None
        return [f.model_dump(mode="python") for f in inst.fingerings.fingerings]

    def _chart_clicked(self, row: int, col: int) -> None:
        inst = self.model.instrument
        if inst is None or col < 2:
            return
        chart = self._chart_data()
        cur = pattern_get(chart[row]["pattern"], col - 2)
        chart[row]["pattern"] = pattern_set(chart[row]["pattern"], col - 2, _CYCLE[cur])
        if self._commit("Change fingering", fingerings={"fingerings": chart}):
            self._structural_labels()

    def _chart_text_edited(self, item: QTableWidgetItem) -> None:
        if self._loading or self.model.instrument is None:
            return
        row, col = item.row(), item.column()
        chart = self._chart_data()
        try:
            if col == 0:
                chart[row]["note"] = item.text().strip()
            elif col == 1:
                chart[row]["resonance"] = int(item.text())
            else:
                return
        except ValueError:
            self.error.setText("resonance must be an integer 1-6")
            return
        self._commit("Edit fingering", 4000 + row * 10 + col, fingerings={"fingerings": chart})

    def add_fingering(self) -> None:
        inst = self.model.instrument
        if inst is None:
            return
        chart = self._chart_data()
        chart.append({"note": f"C{4 + len(chart)}", "pattern": "x" * inst.n_holes, "resonance": 1})
        self._structural("Add fingering", fingerings={"fingerings": chart})

    def remove_fingering(self) -> None:
        row = self.chart_table.currentRow()
        if self.model.instrument is None or row < 0:
            return
        chart = self._chart_data()
        del chart[row]
        self._structural("Remove fingering", fingerings={"fingerings": chart})
