"""Step 4, Print: material, printer and joint; the pieces on the bed; checks that run live.

Everything except the watertight check is computed from the planned geometry in milliseconds
(:func:`resonant.cad.plan_print`, :func:`resonant.cad.check_design`), so it updates as settings
change. The mesh itself is built in a worker thread, a moment after the last change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QRectF, QRunnable, QSettings, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from resonant.geometry.instrument import Instrument
from resonant.gui import style
from resonant.gui.model import ProjectModel

MATERIALS = (
    ("PLA", "FDM filament"),
    ("PETG", "FDM filament"),
    ("ABS", "FDM filament"),
    ("RESIN", "SLA resin"),
)
FORMATS = ("3mf", "stl", "step", "pdf", "svg")
FORMAT_NOTES = {
    "3mf": "All pieces in one file, already oriented on the bed. Best for slicers.",
    "stl": "One file per piece, oriented on the bed.",
    "step": "Whole body for CAD software. Splitting only applies to 3MF and STL.",
    "pdf": "Dimensioned drawing to check by hand or with calipers.",
    "svg": "Same drawing as the PDF, for editing.",
}


def material_name(m: str) -> str:
    return "Resin" if m.upper() in ("RESIN", "SLA") else m


@dataclass
class PrintSettings:
    material: str = "PLA"
    bed: tuple[float, float, float] = (220.0, 220.0, 250.0)
    joint: str = "tenon"
    outer: str = "cylinder"
    ream: float = 0.0
    orientation: str = "auto"
    fmt: str = "3mf"

    def build_options(self) -> dict[str, Any]:
        from resonant.cad import OuterStyle

        return {
            "outer_style": OuterStyle(kind=self.outer),  # type: ignore[arg-type]
            "ream_allowance_mm": self.ream,
            "material": self.material,
        }


@dataclass
class Check:
    state: str  # "ok", "warn", "fail", "wait"
    title: str
    detail: str


def make_plan(inst: Instrument, s: PrintSettings) -> Any:
    """How the body splits for the bed (fast: no mesh); see :func:`resonant.cad.plan_print`."""
    from resonant.cad import Bed, JointSpec, plan_print

    return plan_print(
        inst,
        Bed(*s.bed),
        orientation=s.orientation,  # type: ignore[arg-type]
        joint=JointSpec(kind=s.joint),  # type: ignore[arg-type]
        **s.build_options(),
    )


def run_checks(inst: Instrument, s: PrintSettings) -> tuple[Any, Any, list[Check]]:
    """Plan and design checks (fast). Returns ``(plan, design_report, checks)``."""
    from resonant.cad import check_design

    opts = s.build_options()
    plan = make_plan(inst, s)
    from resonant.cad.mesh import BuildOptions

    rep = check_design(inst, material=s.material, options=BuildOptions(**opts))
    checks: list[Check] = []
    ok_wall = rep.min_wall_mm >= rep.required_wall_mm
    checks.append(
        Check(
            "ok" if ok_wall else "warn",
            "Walls are thick enough" if ok_wall else "A wall is too thin",
            f"Thinnest wall {rep.min_wall_mm:.1f} mm; {material_name(s.material)} needs at least "
            f"{rep.required_wall_mm:.1f} mm.",
        )
    )
    if rep.min_hole_spacing_mm is not None:
        a, b = rep.min_hole_spacing_between or ("?", "?")
        ok = rep.min_hole_spacing_mm >= rep.required_wall_mm
        checks.append(
            Check(
                "ok" if ok else "warn",
                "Holes are far enough apart" if ok else "Two holes are too close",
                f"Closest pair is {a} and {b}: {rep.min_hole_spacing_mm:.2f} mm between edges in "
                f"the file; needs {rep.required_wall_mm:.1f} mm.",
            )
        )
    if rep.min_feature_mm is not None:
        ok = rep.min_feature_mm >= rep.required_feature_mm
        checks.append(
            Check(
                "ok" if ok else "warn",
                "Small details will print" if ok else "A detail is too small to print",
                f"Smallest is the {rep.min_feature_name}, {rep.min_feature_mm:.2f} mm; "
                f"needs {rep.required_feature_mm:.1f} mm.",
            )
        )
    if plan.error:
        checks.append(Check("fail", "Pieces do not fit the bed", plan.error))
    else:
        tallest = max(p.print_length for p in plan.pieces)
        n = len(plan.pieces)
        checks.append(
            Check(
                "ok",
                "Pieces fit the bed",
                f"{n} {'piece' if n == 1 else 'pieces'}, longest {tallest:.0f} mm of "
                f"{plan.axial_limit_mm:.0f} mm.",
            )
        )
    return plan, rep, checks


class _Signals(QObject):
    done = Signal(object, object)  # key, result (list of (watertight, bodies)) or Exception
    finished = Signal()  # always last


class _MeshTask(QRunnable):
    def __init__(self, key: object, inst: Instrument, s: PrintSettings, n_pieces: int) -> None:
        super().__init__()
        self.key, self.inst, self.s, self.n = key, inst, s, n_pieces
        self.signals = _Signals()

    def run(self) -> None:
        try:
            self._run()
        finally:
            self.signals.finished.emit()

    def _run(self) -> None:
        try:
            from resonant.cad import Bed, JointSpec, build_solid, segment_instrument

            opts = self.s.build_options()
            if self.n > 1:
                pieces = segment_instrument(
                    self.inst,
                    Bed(*self.s.bed),
                    orientation=self.s.orientation,  # type: ignore[arg-type]
                    joint=JointSpec(kind=self.s.joint),  # type: ignore[arg-type]
                    **opts,
                )
                meshes = [p.mesh for p in pieces]
            else:
                meshes = [build_solid(self.inst, **opts)]
            out = []
            for m in meshes:
                try:
                    bodies = int(m.body_count)
                except Exception:
                    bodies = -1
                out.append((bool(m.is_watertight), bodies))
            self.signals.done.emit(self.key, out)
        except Exception as exc:
            self.signals.done.emit(self.key, exc)


class BedView(QWidget):
    """Side view of the bed: the whole body next to the pieces as they stand (or lie)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.plan: Any = None
        self.bed = (220.0, 220.0, 250.0)
        self.setMinimumSize(300, 320)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)

    def set_plan(self, plan: Any, bed: tuple[float, float, float]) -> None:
        self.plan, self.bed = plan, bed
        self.update()

    def paintEvent(self, _e: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        plan = self.plan
        if plan is None:
            return
        vertical = plan.vertical
        limit = plan.axial_limit_mm
        tallest = max([plan.length_mm, limit])
        top, bottom = 24.0, self.height() - 26.0
        sc = (bottom - top) / tallest
        left, right = 20.0, self.width() - 10.0
        bed_w = right - left - 70
        bx = left + 70
        p.setPen(QPen(QColor(style.CONTROL), 1))
        p.setBrush(QColor(style.HOVER))
        p.drawRect(QRectF(bx, bottom - limit * sc, bed_w, limit * sc))
        p.setPen(QPen(QColor(style.ORANGE_TEXT), 1, Qt.PenStyle.DashLine))
        y_lim = bottom - limit * sc
        p.drawLine(int(left), int(y_lim), int(right), int(y_lim))
        p.setPen(QColor(style.MUTED))
        axis = "height" if vertical else "length"
        p.drawText(
            QRectF(bx, y_lim - 18, bed_w, 16),
            Qt.AlignmentFlag.AlignRight,
            f"{limit:.0f} mm {axis} limit",
        )
        w = max(8.0, plan.diameter_mm * sc)
        # whole body
        too_long = plan.length_mm > limit
        p.setPen(QPen(QColor(style.ORANGE if too_long else style.TEXT), 1))
        p.setBrush(QColor(style.ORANGE_SOFT if too_long else "#F5F1E8"))
        p.drawRect(QRectF(left + 20, bottom - plan.length_mm * sc, w, plan.length_mm * sc))
        p.setPen(QColor(style.MUTED))
        p.drawText(QRectF(left, bottom + 4, 70, 16), Qt.AlignmentFlag.AlignCenter, "whole")
        p.drawText(
            QRectF(left, bottom - plan.length_mm * sc - 18, 70, 16),
            Qt.AlignmentFlag.AlignCenter,
            f"{plan.length_mm:.0f}",
        )
        n = max(1, len(plan.pieces))
        step = bed_w / (n + 1)
        for i, pc in enumerate(plan.pieces):
            cx = bx + step * (i + 1)
            h = pc.print_length * sc
            p.setPen(QPen(QColor(style.TEXT), 1))
            p.setBrush(QColor("#F5F1E8"))
            p.drawRoundedRect(QRectF(cx - w / 2, bottom - h, w, h), 3, 3)
            p.setPen(QColor(style.INK))
            name = (
                "head"
                if i == 0 and n > 1
                else ("foot" if i == n - 1 and n > 1 else f"piece {i + 1}")
            )
            if n == 1:
                name = "body"
            p.drawText(QRectF(cx - 40, bottom - h - 18, 80, 16), Qt.AlignmentFlag.AlignCenter, name)
            p.setPen(QColor(style.MUTED))
            p.drawText(
                QRectF(cx - 40, bottom + 4, 80, 16),
                Qt.AlignmentFlag.AlignCenter,
                f"{pc.print_length:.0f} mm",
            )


class PrintPage(QWidget):
    back_requested = Signal()

    def __init__(
        self,
        model: ProjectModel,
        settings: QSettings | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("page")
        self.model = model
        self.qsettings = settings
        self.s = PrintSettings()
        self._load_printer()
        self.plan: Any = None
        self.checks: list[Check] = []
        self.mesh_state: object = None  # None (pending), list or Exception
        self.mesh_checks_done = 0
        self.written: list[Path] = []
        self.active = False
        self._mesh_key: object = None
        self._mesh_started: object = None  # key of the last mesh check scheduled
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._tasks: list[_MeshTask] = []
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(600)
        self._timer.timeout.connect(self._start_mesh_check)

        header, _ = style.page_header("STEP 4 OF 4", "Print")
        back = style.button("Back to listen")
        back.clicked.connect(self.back_requested.emit)
        self.export_btn = style.button("Export", "primary")
        self.export_btn.clicked.connect(self._export_clicked)
        header.addWidget(back)
        header.addWidget(self.export_btn)

        body = QHBoxLayout()
        body.setSpacing(14)
        body.addWidget(self._settings_card())
        center = QVBoxLayout()
        center.setSpacing(14)
        center.addWidget(self._pieces_card())
        two = QHBoxLayout()
        two.setSpacing(14)
        two.addWidget(self._holes_card(), 1)
        two.addWidget(self._checks_card(), 1)
        center.addLayout(two)
        center.addWidget(self._export_card())
        body.addLayout(center, 1)

        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(24, 18, 24, 18)
        lay.setSpacing(14)
        lay.addLayout(header)
        lay.addLayout(body, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(inner)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        self._sync_widgets()
        model.changed.connect(self.update_checks)
        self.update_checks()

    # -- persistence ------------------------------------------------------------------------
    def _load_printer(self) -> None:
        q = self.qsettings
        if q is None:
            return
        try:
            bed = tuple(
                float(str(q.value(f"printer/{k}", d)))
                for k, d in zip("xyz", self.s.bed, strict=True)
            )
            self.s.bed = bed  # type: ignore[assignment]
            self.s.material = str(q.value("printer/material", self.s.material))
        except (TypeError, ValueError):
            pass

    def _save_printer(self) -> None:
        q = self.qsettings
        if q is None:
            return
        for k, v in zip("xyz", self.s.bed, strict=True):
            q.setValue(f"printer/{k}", v)
        q.setValue("printer/material", self.s.material)

    # -- cards ------------------------------------------------------------------------------
    def _settings_card(self) -> QWidget:
        c = style.Card("Material")
        c.setFixedWidth(330)
        self.materials = style.Segmented(
            [(m, f"{material_name(m)}\n{kind}") for m, kind in MATERIALS], kind="material"
        )
        grid = QGridLayout()
        for i, b in enumerate(self.materials.buttons.values()):
            grid.addWidget(b, i // 2, i % 2)
        c.body.addLayout(grid)
        self.materials.picked.connect(lambda m: self._set(material=m))
        self.tip = style.label("", "note", wrap=True)
        c.body.addWidget(self.tip)
        c.body.addWidget(style.label("Printer", "h2"))
        row = QHBoxLayout()
        self.bed_spins = []
        for name, v in zip(("Width", "Depth", "Height"), self.s.bed, strict=True):
            col = QVBoxLayout()
            col.addWidget(style.label(name, "eyebrow"))
            sp = QDoubleSpinBox()
            sp.setRange(10, 2000)
            sp.setDecimals(0)
            sp.setValue(v)
            sp.setKeyboardTracking(False)
            sp.setAccessibleName(f"Bed {name.lower()} in mm")
            sp.valueChanged.connect(self._bed_changed)
            col.addWidget(sp)
            self.bed_spins.append(sp)
            row.addLayout(col)
        c.body.addLayout(row)
        c.body.addWidget(
            style.label(
                "Millimetres. Saved with your printer, not with each design.", "muted", wrap=True
            )
        )
        c.body.addWidget(style.label("Joint and outside", "h2"))
        self.joints = style.Segmented([("tenon", "Tenon joint"), ("oring", "O-ring joint")])
        self.joints.picked.connect(lambda j: self._set(joint=j))
        c.body.addWidget(self.joints)
        self.outers = style.Segmented(
            [("cylinder", "Cylinder"), ("taper", "Taper"), ("beads", "Beads")]
        )
        self.outers.picked.connect(lambda o: self._set(outer=o))
        c.body.addWidget(self.outers)
        c.body.addWidget(style.label("Orientation", "eyebrow"))
        self.orients = style.Segmented(
            [("auto", "Auto"), ("vertical", "Standing"), ("horizontal", "Lying")]
        )
        self.orients.picked.connect(lambda o: self._set(orientation=o))
        c.body.addWidget(self.orients)
        rr = QHBoxLayout()
        rr.addWidget(style.label("Ream allowance", "muted"))
        self.ream = QDoubleSpinBox()
        self.ream.setRange(0.0, 5.0)
        self.ream.setDecimals(2)
        self.ream.setSingleStep(0.05)
        self.ream.setSuffix(" mm")
        self.ream.setKeyboardTracking(False)
        self.ream.valueChanged.connect(lambda v: self._set(ream=float(v)))
        rr.addWidget(self.ream)
        rr.addStretch(1)
        c.body.addLayout(rr)
        c.body.addWidget(
            style.label(
                "Prints the bore this much narrower, so you can ream it to size afterwards.",
                "muted",
                wrap=True,
            )
        )
        c.body.addStretch(1)
        return c

    def _pieces_card(self) -> QWidget:
        c = style.Card()
        row = QHBoxLayout()
        col = QVBoxLayout()
        self.pieces_title = style.label("", "h2")
        self.pieces_text = style.label("", wrap=True)
        self.pieces_text.setTextFormat(Qt.TextFormat.RichText)
        col.addWidget(self.pieces_title)
        col.addWidget(self.pieces_text)
        self.kv = QGridLayout()
        self.kv.setHorizontalSpacing(16)
        col.addLayout(self.kv)
        self.pieces_note = style.label("", "muted", wrap=True)
        col.addWidget(self.pieces_note)
        col.addStretch(1)
        row.addLayout(col, 1)
        self.bed_view = BedView()
        row.addWidget(self.bed_view)
        c.body.addLayout(row)
        return c

    def _holes_card(self) -> QWidget:
        c = style.Card("Holes print slightly larger")
        self.holes_text = style.label("", "muted", wrap=True)
        c.body.addWidget(self.holes_text)
        t = QTableWidget(0, 4)
        t.setHorizontalHeaderLabels(["Hole", "Designed", "In the file", "Added"])
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        t.setShowGrid(False)
        t.setMinimumHeight(220)
        self.hole_table = t
        c.body.addWidget(t)
        return c

    def _checks_card(self) -> QWidget:
        c = style.Card("Checks run as you change settings")
        self.checks_box = QVBoxLayout()
        self.checks_box.setSpacing(8)
        c.body.addLayout(self.checks_box)
        self.loss_note = style.label("", "note", wrap=True)
        c.body.addWidget(self.loss_note)
        c.body.addStretch(1)
        self.check_rows: list[tuple[QLabel, QLabel, QLabel]] = []
        return c

    def _export_card(self) -> QWidget:
        c = style.Card()
        row = QHBoxLayout()
        row.addWidget(style.label("File type", "h2"))
        self.formats = style.Segmented(
            [(f, "PDF drawing" if f == "pdf" else f.upper()) for f in FORMATS]
        )
        self.formats.picked.connect(lambda f: self._set(fmt=f))
        row.addWidget(self.formats, 1)
        c.body.addLayout(row)
        self.fmt_note = style.label("", "muted", wrap=True)
        c.body.addWidget(self.fmt_note)
        self.export_report = style.label("", "muted", wrap=True)
        self.export_report.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        c.body.addWidget(self.export_report)
        return c

    # -- settings -> view -------------------------------------------------------------------
    def _set(self, **changes: Any) -> None:
        for k, v in changes.items():
            setattr(self.s, k, v)
        if "material" in changes:
            self._save_printer()
        self._sync_widgets()
        self.update_checks()

    def _bed_changed(self, *_: object) -> None:
        self.s.bed = tuple(sp.value() for sp in self.bed_spins)  # type: ignore[assignment]
        self._save_printer()
        self.update_checks()

    def _sync_widgets(self) -> None:
        self.materials.set_current(self.s.material)
        self.joints.set_current(self.s.joint)
        self.outers.set_current(self.s.outer)
        self.orients.set_current(self.s.orientation)
        self.formats.set_current(self.s.fmt)
        label = "PDF drawing" if self.s.fmt == "pdf" else self.s.fmt.upper()
        self.export_btn.setText(f"Export {label}")
        self.fmt_note.setText(FORMAT_NOTES[self.s.fmt])

    def set_active(self, on: bool) -> None:
        """The page is shown: start the (slow) mesh check for the current settings."""
        self.active = on
        if on:
            self.update_checks()

    def update_checks(self) -> None:
        inst = self.model.instrument
        if inst is None:
            self.pieces_title.setText("No instrument to print")
            return
        from resonant.cad import get_material

        mat = get_material(self.s.material)
        self.tip.setText(
            "For resin: tilt 30 to 45 degrees, add drain holes or vents, then post-cure."
            if mat.process == "SLA"
            else "For FDM: use 0.12 to 0.2 mm layers and 3 or more perimeters."
        )
        try:
            plan, _rep, checks = run_checks(inst, self.s)
        except Exception as exc:
            self.pieces_title.setText("Could not plan the print")
            self.pieces_text.setText(f"{type(exc).__name__}: {exc}")
            return
        self.plan = plan
        self._fill_pieces(inst, plan)
        self._fill_holes(inst, mat)
        key = (inst.model_dump_json(), repr(self.s))
        if key != self._mesh_key:
            self._mesh_key = key
            self.mesh_state = None
            self._mesh_started = None
        if self.active and not plan.error and self._mesh_started != key:
            self._mesh_started = key
            self._timer.start()
        self.checks = checks
        self._fill_checks()
        try:
            from resonant.calibration.materials import acoustic_material

            am = acoustic_material(self.s.material)
            est = (
                "an estimate nobody has measured yet"
                if am.provenance == "unmeasured"
                else am.provenance
            )
            self.loss_note.setText(
                f"The tuning prediction assumes {material_name(self.s.material)} damps sound "
                f"{am.loss_multiplier:g}× more than a perfect bore. That figure is {est}, "
                "so expect a few cents of drift."
            )
        except Exception:
            self.loss_note.setText("")

    def _fill_pieces(self, inst: Instrument, plan: Any) -> None:
        n = len(plan.pieces)
        how = "standing up" if plan.vertical else "lying flat"
        axis = "tall" if plan.vertical else "long"
        joint = "push-fit tenon joint" if self.s.joint == "tenon" else "joint sealed with an O-ring"
        if plan.error:
            self.pieces_title.setText("Does not fit this printer")
            self.pieces_text.setText(plan.error)
        elif n == 1:
            self.pieces_title.setText(f"Prints in one piece, {how}")
            self.pieces_text.setText(
                f"The {inst.family} is about <b>{plan.length_mm:.0f} mm</b> long and your printer "
                f"takes <b>{plan.axial_limit_mm:.0f} mm</b> {axis}, so it prints whole."
            )
        else:
            self.pieces_title.setText(f"Prints as {n} pieces, {how}")
            self.pieces_text.setText(
                f"The {inst.family} is about <b>{plan.length_mm:.0f} mm</b> long and your printer "
                f"takes <b>{plan.axial_limit_mm:.0f} mm</b> {axis}, so Resonant splits it with a "
                f"{joint}. Each cut is placed between tone holes, never through one."
            )
        while self.kv.count():
            item = self.kv.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.deleteLater()
        rows: list[tuple[str, str]] = []
        for i, pc in enumerate(plan.pieces):
            name = (
                "Head piece"
                if i == 0 and n > 1
                else ("Foot piece" if i == n - 1 and n > 1 else f"Piece {i + 1}")
            )
            if n == 1:
                name = "Body"
            holes = (
                f", holes {pc.holes[0]} to {pc.holes[-1]}"
                if len(pc.holes) > 1
                else (f", hole {pc.holes[0]}" if pc.holes else "")
            )
            rows.append((name, f"{pc.print_length:.0f} mm{holes}"))
        if n > 1:
            from resonant.cad import JointSpec, get_material

            js = JointSpec(kind=self.s.joint)  # type: ignore[arg-type]
            rows.append(
                (
                    "Joint fit",
                    f"{js.length_mm:.0f} mm long, "
                    f"{get_material(self.s.material).joint_clearance_mm:.2f} mm clearance",
                )
            )
        rows.append(("Outside", f"Ø {plan.diameter_mm:.1f} mm ({self.s.outer})"))
        for r, (k, v) in enumerate(rows):
            self.kv.addWidget(style.label(k, "muted"), r, 0)
            self.kv.addWidget(style.label(v), r, 1)
        longest = plan.length_mm
        self.pieces_note.setText(
            ""
            if n == 1 or plan.error
            else f"Prefer one piece? Lay it flat: a {longest:.0f} mm part needs a bed at least "
            "that long."
        )
        self.bed_view.set_plan(plan, self.s.bed)

    def _fill_holes(self, inst: Instrument, mat: Any) -> None:
        self.holes_text.setText(
            f"{material_name(self.s.material)} prints holes undersize, so the file opens them "
            "up. You still get the designed size."
        )
        t = self.hole_table
        t.setRowCount(len(inst.holes))
        for i, h in enumerate(inst.holes):
            d = h.diameter * 1e3
            add = mat.hole_offset_mm(d)
            vals = (h.name or f"H{i + 1}", f"{d:.2f}", f"{d + add:.2f}", f"+{add:.2f}")
            for j, v in enumerate(vals):
                t.setItem(i, j, QTableWidgetItem(v))

    def _fill_checks(self) -> None:
        checks = list(self.checks)
        ms = self.mesh_state
        if isinstance(ms, list):
            bad = [i for i, (wt, b) in enumerate(ms) if not wt or b not in (1, -1)]
            checks.append(
                Check(
                    "fail" if bad else "ok",
                    "Watertight and one body each",
                    "Every piece is a closed solid."
                    if not bad
                    else f"Pieces {', '.join(str(i + 1) for i in bad)} are not single closed "
                    "solids.",
                )
            )
        elif isinstance(ms, Exception):
            checks.append(Check("fail", "Watertight and one body each", f"Mesh build failed: {ms}"))
        else:
            checks.append(
                Check(
                    "wait",
                    "Watertight and one body each",
                    "Building the mesh..." if self.active else "Checked when you open this step.",
                )
            )
        while len(self.check_rows) < len(checks):
            row = QHBoxLayout()
            icon = QLabel()
            icon.setFixedWidth(26)
            icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
            col = QVBoxLayout()
            col.setSpacing(0)
            title, detail = style.label("", "h2"), style.label("", "muted", wrap=True)
            col.addWidget(title)
            col.addWidget(detail)
            row.addWidget(icon, 0, Qt.AlignmentFlag.AlignTop)
            row.addLayout(col, 1)
            self.checks_box.addLayout(row)
            self.check_rows.append((icon, title, detail))
        colors = {
            "ok": (style.BLUE_BG, style.BLUE, "✓"),
            "warn": (style.ORANGE_BG, style.ORANGE_TEXT, "!"),
            "fail": (style.ORANGE_BG, style.ORANGE_TEXT, "✗"),
            "wait": (style.HOVER, style.MUTED, "…"),
        }
        for i, (icon, title, detail) in enumerate(self.check_rows):
            vis = i < len(checks)
            for w in (icon, title, detail):
                w.setVisible(vis)
            if not vis:
                continue
            c = checks[i]
            bg, fg, sym = colors[c.state]
            icon.setText(sym)
            icon.setStyleSheet(
                f"background: {bg}; color: {fg}; border-radius: 12px; font-weight: 700; "
                "padding: 3px;"
            )
            title.setText(c.title)
            detail.setText(c.detail)
        self.all_checks = checks

    def _start_mesh_check(self) -> None:
        inst = self.model.instrument
        if inst is None or self.plan is None or self.plan.error:
            return
        from copy import copy

        task = _MeshTask(self._mesh_key, inst, copy(self.s), len(self.plan.pieces))
        # Keep every queued or running task until it reports back: dropping one early lets
        # its signals object be collected before it emits.
        # Connect bound methods only: PySide holds a lambda strongly, and a lambda that
        # captures the task makes a task -> signals -> lambda -> task cycle. Python's cycle
        # collector may then destroy the signals QObject on a worker thread, which can
        # deadlock with the GUI thread (Qt lock vs GIL).
        task.signals.done.connect(self._on_mesh)
        task.signals.finished.connect(self._task_finished)
        self._tasks.append(task)
        self._pool.start(task)

    def _task_finished(self) -> None:
        self._tasks.pop(0)  # one worker thread runs the checks in the order they were queued

    def _on_mesh(self, key: object, result: object) -> None:
        if key != self._mesh_key:
            return  # settings changed meanwhile; a newer check is queued
        self.mesh_state = result
        self.mesh_checks_done += 1
        self._fill_checks()

    # -- export -----------------------------------------------------------------------------
    def _export_clicked(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Export to folder", str(Path.home()))
        if not d:
            return
        try:
            self.do_export(Path(d))
        except Exception as exc:
            self.export_report.setText(f"Export failed: {type(exc).__name__}: {exc}")

    def do_export(self, out: Path) -> list[Path]:
        """Write the chosen format into ``out``; 3MF / STL are split when the bed needs it."""
        from resonant.cad import (
            Bed,
            JointSpec,
            check_mesh,
            export_3mf,
            export_pdf,
            export_step,
            export_stl,
            export_svg,
            segment_instrument,
        )
        from resonant.cad.export import write_3mf

        inst = self.model.instrument
        if inst is None:
            raise ValueError("the project has no instrument")
        out.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", inst.name).strip("_") or "instrument"
        fmt = self.s.fmt
        opts = self.s.build_options()
        written: list[Path] = []
        lines: list[str] = []
        split = False
        if fmt in ("stl", "3mf"):
            plan = make_plan(inst, self.s)  # fresh: self.plan may predate a failed update
            if plan.error or not plan.pieces:
                reason = plan.error or "no pieces were planned"
                raise ValueError(f"cannot fit the body on this printer: {reason}")
            split = len(plan.pieces) > 1
        if split:
            pieces = segment_instrument(
                inst,
                Bed(*self.s.bed),
                orientation=self.s.orientation,  # type: ignore[arg-type]
                joint=JointSpec(kind=self.s.joint),  # type: ignore[arg-type]
                **opts,
            )
            if fmt == "stl":
                for p in pieces:
                    path = out / f"{stem}_part{p.index + 1}.stl"
                    p.print_mesh.export(path, file_type="stl")
                    written.append(path)
            else:
                written.append(
                    write_3mf(
                        [p.print_mesh for p in pieces],
                        out / f"{stem}.3mf",
                        [f"{stem}_part{p.index + 1}" for p in pieces],
                    )
                )
            for p in pieces:
                rep = check_mesh(p.mesh, material=self.s.material)
                lines.append(
                    f"piece {p.index + 1}: {'watertight' if rep.watertight else 'NOT watertight'}"
                )
        else:
            path = out / f"{stem}.{fmt}"
            {
                "stl": export_stl,
                "3mf": export_3mf,
                "step": export_step,
                "svg": export_svg,
                "pdf": export_pdf,
            }[fmt](inst, path, **opts)
            written.append(path)
        lines += [f"Wrote {w}" for w in written]
        self.export_report.setText("\n".join(lines))
        self.written = written
        return written

    def wait(self) -> None:
        self._timer.stop()
        self._pool.waitForDone(120_000)
