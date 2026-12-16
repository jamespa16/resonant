"""Target editor: edits :class:`resonant.targets.TargetSpec` with inline validation errors."""

from __future__ import annotations

from typing import Any, get_args

from pydantic import ValidationError
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QRadioButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from resonant.gui.model import ProjectModel
from resonant.pitch import SCALES, TemperamentName
from resonant.targets import HAND_PRESETS, TargetSpec

_TONICS = ["C", "C#", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_TARGET_ID = 1000


def format_validation_error(exc: ValidationError) -> str:
    """One-line human-readable summary of a pydantic error."""
    parts = []
    for e in exc.errors():
        loc = ".".join(str(p) for p in e["loc"])
        msg = str(e["msg"]).removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


class TargetPanel(QWidget):
    """Form for the project's targets; invalid input is reported inline and not applied."""

    def __init__(self, model: ProjectModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self._loading = False

        self.family = QLineEdit()
        self.family.setPlaceholderText("instrument type, e.g. whistle")
        self.tonic = QComboBox()
        self.tonic.setEditable(True)
        self.tonic.addItems(_TONICS)
        self.mode_range = QRadioButton("Range")
        self.mode_list = QRadioButton("Note list")
        grp = QButtonGroup(self)
        grp.addButton(self.mode_range)
        grp.addButton(self.mode_list)
        self.lowest = QLineEdit()
        self.highest = QLineEdit()
        self.scale = QComboBox()
        self.scale.addItems(sorted(SCALES))
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("D5, E5, F#5, ...")
        self.temperament = QComboBox()
        self.temperament.addItems(list(get_args(TemperamentName)))
        self.temp_root = QLineEdit()
        self.temp_root.setPlaceholderText("root (default: key)")
        self.custom_cents = QLineEdit()
        self.custom_cents.setPlaceholderText("12 offsets in cents (custom only)")
        self.reference = QDoubleSpinBox()
        self.reference.setRange(300.1, 499.9)
        self.reference.setDecimals(2)
        self.reference.setSuffix(" Hz")
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(0.1, 200.0)
        self.tolerance.setSuffix(" cents")
        self.brightness = self._slider()
        self.reediness = self._slider()
        self.resistance = self._slider()
        self.weight = QDoubleSpinBox()
        self.weight.setRange(0.0, 100.0)
        self.hand = QComboBox()
        self.hand.addItems(list(HAND_PRESETS))
        self.hand_info = QLabel()
        self.error = QLabel()
        self.error.setStyleSheet("color: #c0392b;")
        self.error.setWordWrap(True)

        form = QFormLayout()
        form.addRow("Instrument type", self.family)
        form.addRow("Key (tonic)", self.tonic)
        modes = QHBoxLayout()
        modes.addWidget(self.mode_range)
        modes.addWidget(self.mode_list)
        form.addRow("Notes by", modes)
        rng = QHBoxLayout()
        rng.addWidget(self.lowest)
        rng.addWidget(QLabel("to"))
        rng.addWidget(self.highest)
        form.addRow("Range", rng)
        form.addRow("Scale", self.scale)
        form.addRow("Notes", self.notes)
        form.addRow("Temperament", self.temperament)
        form.addRow("Temperament root", self.temp_root)
        form.addRow("Custom cents", self.custom_cents)
        form.addRow("Reference A4", self.reference)
        form.addRow("Tolerance", self.tolerance)
        form.addRow("Dark ↔ bright", self.brightness)
        form.addRow("Pure ↔ reedy", self.reediness)
        form.addRow("Free ↔ resistant", self.resistance)
        form.addRow("Timbre weight", self.weight)
        form.addRow("Hand size", self.hand)
        form.addRow("", self.hand_info)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.error)
        lay.addStretch(1)

        for w in (self.lowest, self.highest, self.notes, self.temp_root, self.custom_cents):
            w.editingFinished.connect(self._commit)
        self.family.editingFinished.connect(self._commit_family)
        self.tonic.currentTextChanged.connect(self._commit)
        for c in (self.scale, self.temperament, self.hand):
            c.currentIndexChanged.connect(self._commit)
        for sp in (self.reference, self.tolerance, self.weight):
            sp.valueChanged.connect(self._commit)
        for sl in (self.brightness, self.reediness, self.resistance):
            sl.valueChanged.connect(self._commit)
        self.mode_range.toggled.connect(self._commit)
        model.changed.connect(self.refresh)
        self.refresh()

    @staticmethod
    def _slider() -> QSlider:
        s = QSlider(Qt.Orientation.Horizontal)
        s.setRange(-100, 100)
        s.setTickPosition(QSlider.TickPosition.TicksBelow)
        s.setTickInterval(50)
        return s

    # -- model -> widgets --------------------------------------------------------------
    def refresh(self) -> None:
        t = self.model.project.targets
        self._loading = True
        try:
            inst = self.model.instrument
            self.family.setText(inst.family if inst else "")
            self.tonic.setCurrentText(t.tonic)
            if t.range is not None:
                self.mode_range.setChecked(True)
                self.lowest.setText(t.range.lowest)
                self.highest.setText(t.range.highest)
                self.scale.setCurrentText(t.range.scale)
            else:
                self.mode_list.setChecked(True)
            self.notes.setText(", ".join(t.notes or t.note_list()))
            self.temperament.setCurrentText(t.temperament.name)
            self.temp_root.setText(t.temperament.root or "")
            cc = t.temperament.custom_cents
            self.custom_cents.setText(", ".join(f"{c:g}" for c in cc) if cc else "")
            self.reference.setValue(t.reference_pitch)
            self.tolerance.setValue(t.tolerance_cents)
            self.brightness.setValue(round(t.timbre.brightness * 100))
            self.reediness.setValue(round(t.timbre.reediness * 100))
            self.resistance.setValue(round(t.timbre.resistance * 100))
            self.weight.setValue(t.timbre.weight)
            self.hand.setCurrentText(t.ergonomics.hand_size)
            lim = t.ergonomics.resolved()
            self.hand_info.setText(
                f"finger span {lim.max_finger_span * 1e3:.0f} mm, "
                f"hand span {lim.max_hand_span * 1e3:.0f} mm, "
                f"min gap {lim.min_finger_gap * 1e3:.0f} mm rim to rim, "
                f"max hole Ø {lim.max_hole_diameter * 1e3:.1f} mm"
            )
            self._update_enabled()
            self.error.clear()
        finally:
            self._loading = False

    def _update_enabled(self) -> None:
        rng = self.mode_range.isChecked()
        for w in (self.lowest, self.highest, self.scale):
            w.setEnabled(rng)
        self.notes.setEnabled(not rng)
        self.custom_cents.setEnabled(self.temperament.currentText() == "custom")

    # -- widgets -> model ---------------------------------------------------------------
    def collect(self) -> dict[str, Any]:
        """The widget state as a TargetSpec dict (not validated)."""
        cur = self.model.project.targets
        d: dict[str, Any] = {
            "tonic": self.tonic.currentText().strip(),
            "temperament": {"name": self.temperament.currentText()},
            "reference_pitch": self.reference.value(),
            "tolerance_cents": self.tolerance.value(),
            "note_tolerances": dict(cur.note_tolerances),
            "timbre": {
                "brightness": self.brightness.value() / 100.0,
                "reediness": self.reediness.value() / 100.0,
                "resistance": self.resistance.value() / 100.0,
                "weight": self.weight.value(),
            },
            "ergonomics": {
                **cur.ergonomics.model_dump(mode="python"),
                "hand_size": self.hand.currentText(),
            },
        }
        if self.temp_root.text().strip():
            d["temperament"]["root"] = self.temp_root.text().strip()
        if self.custom_cents.text().strip():
            d["temperament"]["custom_cents"] = [
                float(x) for x in self.custom_cents.text().replace(",", " ").split()
            ]
        if self.mode_range.isChecked():
            d["range"] = {
                "lowest": self.lowest.text().strip(),
                "highest": self.highest.text().strip(),
                "scale": self.scale.currentText(),
            }
        else:
            d["notes"] = [n.strip() for n in self.notes.text().split(",") if n.strip()]
        return d

    def _commit(self, *_: object) -> None:
        if self._loading:
            return
        self._update_enabled()
        try:
            spec = TargetSpec.model_validate(self.collect())
        except ValidationError as exc:
            self.error.setText(format_validation_error(exc))
            return
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self.error.clear()
        if spec != self.model.project.targets:
            self.model.set_targets(spec, "Edit targets", _TARGET_ID + self._sender_id())

    def _sender_id(self) -> int:
        s = self.sender()
        return hash(s.objectName() or id(s)) % 1000 if s is not None else 0

    def _commit_family(self) -> None:
        inst = self.model.instrument
        if self._loading or inst is None or self.family.text() == inst.family:
            return
        try:
            from resonant.gui.model import rebuild_instrument

            self.model.set_instrument(
                rebuild_instrument(inst, family=self.family.text().strip() or "instrument"),
                "Edit instrument type",
            )
        except ValidationError as exc:
            self.error.setText(format_validation_error(exc))
