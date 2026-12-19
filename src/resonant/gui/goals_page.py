"""Step 1, Goals: what the instrument should play, one question per card."""

from __future__ import annotations

from typing import Any, get_args

from pydantic import ValidationError
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from resonant.gui import style
from resonant.gui.model import ProjectModel, rebuild_instrument
from resonant.gui.summary import (
    check_hands,
    format_note_tolerances,
    format_validation_error,
    hand_sentence,
    keyboard_range,
    parse_note_tolerances,
)
from resonant.pitch import TemperamentName, midi_to_note, note_to_midi, uses_flats
from resonant.project import Project
from resonant.targets import HAND_PRESETS, TargetSpec

KEYS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_BLACK = {1, 3, 6, 8, 10}
_TARGET_ID = 1000


class Keyboard(QWidget):
    """Piano keyboard over a MIDI range; selected keys are drawn blue. Emits clicked MIDI."""

    toggled = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.lo, self.hi = 74, 97
        self.selected: set[int] = set()
        self.names: dict[int, str] = {}
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_state(self, lo: int, hi: int, selected: set[int], names: dict[int, str]) -> None:
        self.lo, self.hi, self.selected, self.names = lo, hi, selected, names
        self.update()

    def _whites(self) -> list[int]:
        return [m for m in range(self.lo, self.hi + 1) if m % 12 not in _BLACK]

    def _rects(self) -> list[tuple[int, QRectF, bool]]:
        whites = self._whites()
        if not whites:
            return []
        w = self.width() / len(whites)
        h = self.height() - 1
        out: list[tuple[int, QRectF, bool]] = []
        for i, m in enumerate(whites):
            out.append((m, QRectF(i * w, 0, w, h), False))
        for m in range(self.lo, self.hi + 1):
            if m % 12 in _BLACK:
                left = sum(1 for x in whites if x < m)
                out.append((m, QRectF(left * w - w * 0.3, 0, w * 0.6, h * 0.62), True))
        return out

    def paintEvent(self, _e: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for m, r, black in self._rects():
            on = m in self.selected
            if black:
                fill = QColor("#1E40AF" if on else "#2A2D33")
            else:
                fill = QColor("#BFDBFE" if on else "#FFFFFF")
            p.setBrush(fill)
            p.setPen(QPen(QColor(style.CONTROL), 1))
            p.drawRoundedRect(r, 3, 3)
            if not black:
                p.setPen(QColor(style.BLUE_TEXT if on else style.TEXT))
                name = self.names.get(m) or midi_to_note(m)
                p.drawText(
                    r.adjusted(0, 0, 0, -6),
                    Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter,
                    name,
                )

    def midi_at(self, x: float, y: float) -> int | None:
        hit = None
        for m, r, black in self._rects():
            if r.contains(x, y):
                hit = m
                if black:
                    return m
        return hit

    def mousePressEvent(self, e: QMouseEvent) -> None:
        m = self.midi_at(e.position().x(), e.position().y())
        if m is not None:
            self.toggled.emit(m)


def preset_name(project: Project) -> str | None:
    """The preset a project's instrument family comes from, if any."""
    from resonant.presets import PRESETS

    inst = project.instrument
    fam = (inst.family if inst else "").lower()
    return fam if fam in PRESETS else None


def rekey(project: Project, key: str) -> Project:
    """The project with its preset instrument rebuilt in ``key``.

    Only the instrument and the target notes change: tuning, hand and sound goals, optimizer
    settings, metadata, physical conditions and the calibration profile are kept. A project
    still named after its preset (``D whistle``) is renamed to match (``C whistle``).
    """
    from resonant.presets import PRESETS

    name = preset_name(project)
    if name is None:
        raise ValueError("not a preset instrument")
    new = PRESETS[name](key, None)
    t = project.targets
    targets = new.targets.model_copy(
        update={
            "temperament": t.temperament.model_copy(update={"root": None}),
            "reference_pitch": t.reference_pitch,
            "tolerance_cents": t.tolerance_cents,
            "timbre": t.timbre,
            "ergonomics": t.ergonomics,
        }
    )
    metadata = project.metadata
    if metadata.name == PRESETS[name](t.tonic, None).metadata.name:
        metadata = metadata.model_copy(update={"name": new.metadata.name})
    return project.model_copy(
        update={"instrument": new.instrument, "targets": targets, "metadata": metadata}
    )


def _spin_value(box: QDoubleSpinBox, current: float) -> float:
    """The box's value, or ``current`` if the box only shows ``current`` rounded.

    Writing the rounded display value back would change a goal nobody edited.
    """
    shown = round(current, box.decimals())
    return current if abs(box.value() - shown) < 1e-9 else box.value()


class GoalsPage(QWidget):
    continue_requested = Signal()

    def __init__(self, model: ProjectModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("page")
        self.model = model
        self._loading = False

        header, _h1 = style.page_header("STEP 1 OF 4", "What should this instrument play?")
        cont = style.button("Continue to design", "primary")
        cont.clicked.connect(self.continue_requested.emit)
        header.addWidget(cont)

        grid = QGridLayout()
        grid.setSpacing(14)
        grid.addWidget(self._instrument_card(), 0, 0)
        grid.addWidget(self._notes_card(), 0, 1)
        grid.addWidget(self._tuning_card(), 1, 0)
        grid.addWidget(self._hands_card(), 1, 1)
        grid.addWidget(self._sound_card(), 2, 0, 1, 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self.error = style.label("", wrap=True)
        style.set_prop(self.error, "tone", "error")

        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(24, 18, 24, 18)
        lay.setSpacing(14)
        lay.addLayout(header)
        lay.addWidget(self.error)
        lay.addLayout(grid)
        lay.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(inner)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        model.changed.connect(self.refresh)
        self.refresh()

    # -- cards ------------------------------------------------------------------------------
    def _instrument_card(self) -> QWidget:
        c = style.Card("Instrument and key")
        row = QHBoxLayout()
        col = QVBoxLayout()
        self.inst_name = style.label("", "h2")
        self.inst_desc = style.label("", "muted", wrap=True)
        col.addWidget(self.inst_name)
        col.addWidget(self.inst_desc)
        row.addLayout(col, 1)
        self.family = QLineEdit()
        self.family.setPlaceholderText("instrument type")
        self.family.setMaximumWidth(140)
        self.family.setToolTip("Instrument type (family), e.g. whistle")
        self.family.editingFinished.connect(self._commit_family)
        row.addWidget(self.family)
        c.body.addLayout(row)
        c.body.addWidget(style.label("Key", "eyebrow"))
        self.keys = style.Segmented([(k, k) for k in KEYS])
        if (kl := self.keys.layout()) is not None:
            kl.setSpacing(3)
        self.keys.picked.connect(self._key_picked)
        c.body.addWidget(self.keys)
        self.key_note = style.label("", "muted", wrap=True)
        c.body.addWidget(self.key_note)
        return c

    def _notes_card(self) -> QWidget:
        c = style.Card("Notes")
        self.note_count = style.label("", "muted")
        c.title_row.addWidget(self.note_count)
        row = QHBoxLayout()
        self.preset_btn = style.button("Fingering chart notes")
        self.preset_btn.clicked.connect(self._notes_from_chart)
        self.chrom_btn = style.button("Chromatic")
        self.chrom_btn.clicked.connect(self._notes_chromatic)
        self.custom_btn = style.button("Custom")
        self.custom_btn.setCheckable(True)
        for b in (self.preset_btn, self.chrom_btn, self.custom_btn):
            row.addWidget(b)
        row.addStretch(1)
        c.body.addLayout(row)
        self.notes_edit = QLineEdit()
        self.notes_edit.setPlaceholderText("D5, E5, F#5, ...")
        self.notes_edit.editingFinished.connect(self._notes_typed)
        self.notes_edit.setVisible(False)
        self.custom_btn.toggled.connect(self.notes_edit.setVisible)
        c.body.addWidget(self.notes_edit)
        self.keyboard = Keyboard()
        self.keyboard.toggled.connect(self._toggle_note)
        c.body.addWidget(self.keyboard)
        self.notes_hint = style.label("", "muted", wrap=True)
        c.body.addWidget(self.notes_hint)
        return c

    def _tuning_card(self) -> QWidget:
        c = style.Card("Tuning")
        row = QHBoxLayout()
        self.temperament = QComboBox()
        self.temperament.addItems(list(get_args(TemperamentName)))
        self.reference = QDoubleSpinBox()
        self.reference.setRange(300.1, 499.9)
        self.reference.setDecimals(3)
        self.reference.setSuffix(" Hz")
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(0.1, 200.0)
        self.tolerance.setDecimals(2)
        self.tolerance.setPrefix("±")
        self.tolerance.setSuffix(" cents")
        for text, w in (
            ("Temperament", self.temperament),
            ("Reference A4", self.reference),
            ("In tune within", self.tolerance),
        ):
            col = QVBoxLayout()
            col.addWidget(style.label(text, "eyebrow"))
            col.addWidget(w)
            row.addLayout(col)
        c.body.addLayout(row)
        self.adv_btn = style.button(
            "Advanced tuning: root, custom cents, per-note tolerance", "link"
        )
        self.adv_btn.setCheckable(True)
        self.adv_btn.toggled.connect(self._toggle_adv)
        c.body.addWidget(self.adv_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self.adv = QWidget()
        g = QGridLayout(self.adv)
        g.setContentsMargins(0, 0, 0, 0)
        self.temp_root = QLineEdit()
        self.temp_root.setPlaceholderText("the key")
        self.custom_cents = QLineEdit()
        self.custom_cents.setPlaceholderText("12 offsets in cents (custom temperament)")
        self.note_tols = QLineEdit()
        self.note_tols.setPlaceholderText("e.g. C#7 ±10")
        for r, (text, edit) in enumerate(
            (
                ("Temperament root", self.temp_root),
                ("Custom cents", self.custom_cents),
                ("Per-note tolerance", self.note_tols),
            )
        ):
            g.addWidget(style.label(text, "muted"), r, 0)
            g.addWidget(edit, r, 1)
            edit.editingFinished.connect(self._commit)
        self.adv.setVisible(False)
        c.body.addWidget(self.adv)
        self.temperament.currentIndexChanged.connect(self._commit)
        self.reference.valueChanged.connect(self._commit)
        self.tolerance.valueChanged.connect(self._commit)
        c.body.addStretch(1)
        return c

    def _hands_card(self) -> QWidget:
        c = style.Card("Hands")
        self.hands = style.Segmented([(h, h.capitalize()) for h in HAND_PRESETS])
        self.hands.picked.connect(lambda _h: self._commit())
        c.title_row.addWidget(self.hands)
        grid = QGridLayout()
        self.limit_vals = []
        captions = (
            "between neighbouring holes, centre to centre",
            "across one hand, first to last hole",
            "largest hole a fingertip seals",
            "gap between hole rims",
        )
        for i, cap in enumerate(captions):
            v = style.label("", "big")
            grid.addWidget(v, i // 2 * 2, i % 2)
            grid.addWidget(style.label(cap, "muted", wrap=True), i // 2 * 2 + 1, i % 2)
            self.limit_vals.append(v)
        c.body.addLayout(grid)
        self.hand_check = style.label("", wrap=True)
        c.body.addWidget(self.hand_check)
        return c

    def _sound_card(self) -> QWidget:
        c = style.Card("Sound")
        badge = style.label("Experimental")
        style.set_prop(badge, "pill", "neutral")
        c.title_row.insertWidget(1, badge)
        c.body.addWidget(
            style.label(
                "Leave the sliders at the centre to optimize for tuning only. Moving one adds a "
                "timbre term to the objective.",
                "muted",
                wrap=True,
            )
        )
        row = QHBoxLayout()
        self.sliders: dict[str, QSlider] = {}
        for key, left, right, help_ in (
            (
                "brightness",
                "Dark",
                "Bright",
                "Targets the tone-hole lattice cutoff and the tilt of the impedance peaks.",
            ),
            (
                "reediness",
                "Pure",
                "Reedy",
                "How many upper resonances are strong and line up with the harmonics.",
            ),
            (
                "resistance",
                "Free",
                "Resistant",
                "Tall, sharp peaks blow freely; low, broad ones push back.",
            ),
        ):
            col = QVBoxLayout()
            ends = QHBoxLayout()
            ends.addWidget(style.label(left, "h2"))
            ends.addStretch(1)
            ends.addWidget(style.label(right, "h2"))
            col.addLayout(ends)
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(-100, 100)
            s.setAccessibleName(f"{left} to {right}")
            s.valueChanged.connect(self._commit)
            self.sliders[key] = s
            col.addWidget(s)
            col.addWidget(style.label(help_, "muted", wrap=True))
            row.addLayout(col)
        wcol = QVBoxLayout()
        wcol.addWidget(style.label("Timbre weight", "eyebrow"))
        self.weight = QDoubleSpinBox()
        self.weight.setRange(0.0, 100.0)
        self.weight.valueChanged.connect(self._commit)
        wcol.addWidget(self.weight)
        wcol.addStretch(1)
        row.addLayout(wcol)
        c.body.addLayout(row)
        return c

    # -- model -> widgets -------------------------------------------------------------------
    def _chart_names(self) -> dict[int, str]:
        inst = self.model.instrument
        if inst is None:
            return {}
        out: dict[int, str] = {}
        for f in inst.fingerings.fingerings:
            try:
                out.setdefault(note_to_midi(f.note), f.note)
            except ValueError:
                continue
        return out

    def refresh(self) -> None:
        p = self.model.project
        t = p.targets
        inst = p.instrument
        self._loading = True
        try:
            self.inst_name.setText(
                f"{inst.n_holes}-hole {inst.family}" if inst else "No instrument"
            )
            self.inst_desc.setText(p.metadata.description or (inst.name if inst else ""))
            self.family.setText(inst.family if inst else "")
            self.keys.set_current(t.tonic)
            notes = t.note_list()
            midis = sorted(note_to_midi(n) for n in notes)
            low = midi_to_note(midis[0], flats=uses_flats(t.tonic)) if midis else "—"
            pre = preset_name(p)
            self.key_note.setText(
                f"Lowest note {low}. Changing the key rebuilds the {pre} preset in that key "
                "(one undo step)."
                if pre
                else f"Lowest note {low}. Changing the key only moves the targets; the geometry "
                "stays as it is."
            )
            # notes
            chart = self._chart_names()
            names = dict(chart)
            for n in notes:
                names.setdefault(note_to_midi(n), n)
            lo, hi = keyboard_range([*notes, *chart.values()])
            self.keyboard.set_state(lo, hi, set(midis), names)
            span = f", {notes[0]} to {notes[-1]}" if notes else ""
            self.note_count.setText(f"{len(notes)} notes{span}")
            self.notes_edit.setText(", ".join(notes))
            missing = [n for n in notes if note_to_midi(n) not in chart]
            unused = [n for m, n in chart.items() if m not in set(midis)]
            hint = "Click a key to add or remove it. Blue keys are targets."
            if missing:
                hint += (
                    f" No fingering yet for {', '.join(missing)}: let the optimizer choose "
                    "fingerings, or add them in Design › tables."
                )
            if unused:
                hint += f" Off: {', '.join(unused)} (still in the chart, not a target)."
            if t.range is not None:
                hint += f" Defined as a {t.range.scale} range; editing makes it a note list."
            self.notes_hint.setText(hint)
            # tuning
            self.temperament.setCurrentText(t.temperament.name)
            self.reference.setValue(t.reference_pitch)
            self.tolerance.setValue(t.tolerance_cents)
            self.temp_root.setText(t.temperament.root or "")
            cc = t.temperament.custom_cents
            self.custom_cents.setText(", ".join(f"{c:g}" for c in cc) if cc else "")
            self.custom_cents.setEnabled(t.temperament.name == "custom")
            self.note_tols.setText(format_note_tolerances(t.note_tolerances))
            # hands
            self.hands.set_current(t.ergonomics.hand_size)
            lim = t.ergonomics.resolved()
            vals = (
                f"≤ {lim.max_finger_span * 1e3:.0f} mm",
                f"≤ {lim.max_hand_span * 1e3:.0f} mm",
                f"≤ {lim.max_hole_diameter * 1e3:.1f} mm",
                f"≥ {lim.min_finger_gap * 1e3:.0f} mm",
            )
            for v, text in zip(self.limit_vals, vals, strict=True):
                v.setText(text)
            chk = check_hands(inst, lim, t.ergonomics.hand_size)
            self.hand_check.setText(hand_sentence(chk, inst))
            style.set_prop(self.hand_check, "tone", "warn" if chk.issues else "ok")
            # sound
            for k, s in self.sliders.items():
                s.setValue(round(getattr(t.timbre, k) * 100))
            self.weight.setValue(t.timbre.weight)
            self.error.clear()
        finally:
            self._loading = False

    # -- widgets -> model -------------------------------------------------------------------
    def _toggle_adv(self, on: bool) -> None:
        self.adv.setVisible(on)
        self.adv_btn.setText(
            "Hide advanced tuning"
            if on
            else "Advanced tuning: root, custom cents, per-note tolerance"
        )

    def collect(self) -> dict[str, Any]:
        """Widget state merged into the current targets (not validated)."""
        cur = self.model.project.targets
        d = cur.model_dump(mode="python")
        temp: dict[str, Any] = {"name": self.temperament.currentText()}
        if self.temp_root.text().strip():
            temp["root"] = self.temp_root.text().strip()
        if self.custom_cents.text().strip() and temp["name"] == "custom":
            temp["custom_cents"] = [
                float(x) for x in self.custom_cents.text().replace(",", " ").split()
            ]
        timbre = cur.timbre.model_dump(mode="python")
        d.update(
            temperament=temp,
            reference_pitch=_spin_value(self.reference, cur.reference_pitch),
            tolerance_cents=_spin_value(self.tolerance, cur.tolerance_cents),
            note_tolerances=parse_note_tolerances(self.note_tols.text()),
            timbre={
                **{
                    k: timbre[k] if s.value() == round(100 * timbre[k]) else s.value() / 100.0
                    for k, s in self.sliders.items()
                },
                "weight": _spin_value(self.weight, cur.timbre.weight),
            },
        )
        d["ergonomics"]["hand_size"] = self.hands.current() or cur.ergonomics.hand_size
        return d

    def _apply_targets(self, d: dict[str, Any], text: str, merge: int = -1) -> bool:
        try:
            spec = TargetSpec.model_validate(d)
        except ValidationError as exc:
            self.error.setText(format_validation_error(exc))
            return False
        except ValueError as exc:
            self.error.setText(str(exc))
            return False
        self.error.clear()
        if spec != self.model.project.targets:
            self.model.set_targets(spec, text, merge)
        return True

    def _commit(self, *_: object) -> None:
        if self._loading:
            return
        self.custom_cents.setEnabled(self.temperament.currentText() == "custom")
        try:
            d = self.collect()
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        s = self.sender()
        merge = _TARGET_ID + (hash(s.objectName() or id(s)) % 1000 if s is not None else 0)
        self._apply_targets(d, "Edit goals", merge)

    def set_notes(self, notes: list[str], text: str = "Edit target notes") -> bool:
        d = self.model.project.targets.model_dump(mode="python")
        d["notes"] = notes
        d["range"] = None
        return self._apply_targets(d, text)

    def _toggle_note(self, midi: int) -> None:
        t = self.model.project.targets
        cur = {note_to_midi(n): n for n in t.note_list()}
        if midi in cur:
            if len(cur) == 1:
                self.error.setText("Keep at least one target note.")
                return
            del cur[midi]
        else:
            name = self._chart_names().get(midi) or midi_to_note(midi, flats=uses_flats(t.tonic))
            cur[midi] = name
        self.set_notes([cur[m] for m in sorted(cur)])

    def _notes_from_chart(self) -> None:
        chart = self._chart_names()
        if chart:
            self.set_notes([chart[m] for m in sorted(chart)], "Target the fingering chart notes")

    def _notes_chromatic(self) -> None:
        t = self.model.project.targets
        ms = [note_to_midi(n) for n in t.note_list()] or [74]
        chart = self._chart_names()
        flats = uses_flats(t.tonic)
        self.set_notes(
            [chart.get(m) or midi_to_note(m, flats=flats) for m in range(min(ms), max(ms) + 1)],
            "Target all chromatic notes",
        )

    def _notes_typed(self) -> None:
        if self._loading:
            return
        notes = [n.strip() for n in self.notes_edit.text().split(",") if n.strip()]
        if notes and notes != self.model.project.targets.note_list():
            self.set_notes(notes)

    def _key_picked(self, key: str) -> None:
        p = self.model.project
        if key == p.targets.tonic:
            return
        if preset_name(p) is not None:
            try:
                self.model.apply(rekey(p, key), f"Change key to {key}")
            except Exception as exc:
                self.error.setText(f"Could not rebuild the preset in {key}: {exc}")
                self.keys.set_current(p.targets.tonic)
            return
        d = p.targets.model_dump(mode="python")
        d["tonic"] = key
        if not self._apply_targets(d, f"Change key to {key}"):
            self.keys.set_current(p.targets.tonic)

    def _commit_family(self) -> None:
        inst = self.model.instrument
        if self._loading or inst is None or self.family.text().strip() == inst.family:
            return
        try:
            self.model.set_instrument(
                rebuild_instrument(inst, family=self.family.text().strip() or "instrument"),
                "Edit instrument type",
            )
        except ValidationError as exc:
            self.error.setText(format_validation_error(exc))
