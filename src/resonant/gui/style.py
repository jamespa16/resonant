"""Shared look of the four-step GUI: palette, stylesheet and small reusable widgets."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

INK = "#17191C"
TEXT = "#3E434B"
MUTED = "#5B616B"
CANVAS = "#FAFAF8"
SURFACE = "#FFFFFF"
LINE = "#E2E2DC"
CONTROL = "#C9C9C2"
HOVER = "#F1F1EC"
BLUE = "#1D4ED8"
BLUE_TEXT = "#1E3A8A"
BLUE_BG = "#DBEAFE"
BLUE_SOFT = "#EFF6FF"
ORANGE = "#C2410C"
ORANGE_TEXT = "#9A3412"
ORANGE_BG = "#FFEDD5"
ORANGE_SOFT = "#FFF4ED"
GREY_BAR = "#9CA3AF"
#: series colours for A/B overlays (orange A, blue B, as in the comparison mockup)
SERIES_A = ORANGE_TEXT
SERIES_B = BLUE

STYLESHEET = f"""
QMainWindow, QStackedWidget > QWidget#page {{ background: {CANVAS}; }}
QWidget#page {{ background: {CANVAS}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QLabel {{ color: {INK}; }}
QLabel[role="h1"] {{ font-size: 22px; font-weight: 600; }}
QLabel[role="h2"] {{ font-size: 15px; font-weight: 600; }}
QLabel[role="eyebrow"] {{ color: {MUTED}; font-size: 11px; font-weight: 600; }}
QLabel[role="muted"] {{ color: {MUTED}; }}
QLabel[role="big"] {{ font-size: 20px; font-weight: 600; }}
QLabel[role="note"] {{ color: {MUTED}; background: {HOVER}; border-radius: 6px; padding: 8px; }}
QLabel[tone="warn"] {{ color: #7C2D12; background: {ORANGE_SOFT}; border-radius: 6px;
    padding: 8px; }}
QLabel[tone="ok"] {{ color: {BLUE_TEXT}; background: {BLUE_SOFT}; border-radius: 6px;
    padding: 8px; }}
QLabel[tone="error"] {{ color: #B91C1C; }}
QLabel[pill="ok"] {{ color: {BLUE}; background: {BLUE_BG}; border-radius: 10px;
    padding: 3px 10px; font-weight: 600; }}
QLabel[pill="warn"] {{ color: {ORANGE_TEXT}; background: {ORANGE_BG}; border-radius: 10px;
    padding: 3px 10px; font-weight: 600; }}
QLabel[pill="neutral"] {{ color: {MUTED}; background: {HOVER}; border-radius: 10px;
    padding: 3px 10px; font-weight: 600; }}
QFrame#card {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 10px; }}
QFrame#header {{ background: {SURFACE}; border-bottom: 1px solid {LINE}; }}
QPushButton {{ background: {SURFACE}; color: {INK}; border: 1px solid {CONTROL};
    border-radius: 6px; padding: 6px 12px; min-height: 20px; }}
QPushButton:hover {{ background: {HOVER}; }}
QPushButton:disabled {{ color: #9CA3AF; border-color: {LINE}; }}
QPushButton:checked {{ background: {INK}; color: white; border-color: {INK}; }}
QPushButton[kind="primary"] {{ background: {BLUE}; color: white; border-color: {BLUE};
    font-weight: 600; }}
QPushButton[kind="primary"]:hover {{ background: #1E40AF; }}
QPushButton[kind="primary"]:disabled {{ background: #93C5FD; border-color: #93C5FD; }}
QPushButton[kind="link"] {{ border: none; background: transparent; color: {BLUE};
    padding: 4px 6px; }}
QPushButton[kind="step"] {{ border: none; background: transparent; color: {MUTED};
    padding: 6px 12px; font-weight: 600; }}
QPushButton[kind="step"]:checked {{ background: {HOVER}; color: {INK}; border-radius: 6px; }}
QPushButton[kind="switch"] {{ background: {BLUE_SOFT}; color: {BLUE_TEXT};
    border-color: #93C5FD; border-radius: 12px; font-weight: 600; min-width: 64px; }}
QPushButton[kind="switch"]:checked {{ background: {INK}; color: white; border-color: {INK}; }}
QPushButton[kind="chip"] {{ border-radius: 14px; padding: 4px 10px; }}
QPushButton[kind="chip"]:checked {{ background: {INK}; color: white; }}
QPushButton[kind="material"] {{ text-align: left; padding: 10px; border-radius: 8px; }}
QPushButton[kind="material"]:checked {{ background: {BLUE_SOFT}; color: {INK};
    border: 2px solid {BLUE}; }}
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {{ background: {SURFACE};
    border: 1px solid {CONTROL}; border-radius: 6px; padding: 4px 6px; min-height: 20px; }}
QTabWidget::pane {{ border: 1px solid {LINE}; border-radius: 6px; background: {SURFACE}; }}
QTableWidget {{ background: {SURFACE}; gridline-color: {LINE}; }}
"""


def label(text: str = "", role: str | None = None, wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if role:
        lab.setProperty("role", role)
    lab.setWordWrap(wrap)
    return lab


def set_prop(w: QWidget, name: str, value: str) -> None:
    """Set a dynamic property and re-apply the stylesheet rules that depend on it."""
    if w.property(name) == value:
        return
    w.setProperty(name, value)
    w.style().unpolish(w)
    w.style().polish(w)


def button(text: str, kind: str | None = None) -> QPushButton:
    b = QPushButton(text)
    if kind:
        b.setProperty("kind", kind)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


class Card(QFrame):
    """White rounded panel with an optional title row."""

    def __init__(self, title: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 16, 18, 16)
        self.body.setSpacing(10)
        self.title_row = QHBoxLayout()
        self.title = label(title, "h2")
        if title:
            self.title_row.addWidget(self.title)
            self.title_row.addStretch(1)
            self.body.addLayout(self.title_row)


class Segmented(QWidget):
    """Exclusive row of checkable buttons; emits the key of the picked option."""

    picked = Signal(str)

    def __init__(
        self,
        options: Sequence[tuple[str, str]],
        kind: str = "chip",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: dict[str, QPushButton] = {}
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        for key, text in options:
            b = button(text, kind)
            b.setCheckable(True)
            self.group.addButton(b)
            self.buttons[key] = b
            lay.addWidget(b)
            b.clicked.connect(lambda _c=False, k=key: self.picked.emit(k))
        lay.addStretch(1)

    def set_current(self, key: str) -> None:
        b = self.buttons.get(key)
        if b is not None:
            b.setChecked(True)
        else:
            self.group.setExclusive(False)
            for x in self.buttons.values():
                x.setChecked(False)
            self.group.setExclusive(True)

    def current(self) -> str:
        for k, b in self.buttons.items():
            if b.isChecked():
                return k
        return ""


class Switch(QPushButton):
    """Free / Locked switch (checked = locked)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("kind", "switch")
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggled.connect(self._text)
        self._text(False)

    def _text(self, locked: bool) -> None:
        self.setText("Locked" if locked else "Free")

    def set_locked(self, locked: bool) -> None:
        """Set the state without emitting toggled (keeps the label in step)."""
        self.blockSignals(True)
        self.setChecked(locked)
        self.blockSignals(False)
        self._text(locked)


def stat_tile(eyebrow: str) -> tuple[QFrame, QLabel, QLabel]:
    """A small card with an eyebrow, a big value and a detail line."""
    f = QFrame()
    f.setObjectName("card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(14, 10, 14, 10)
    lay.setSpacing(2)
    lay.addWidget(label(eyebrow, "eyebrow"))
    big = label("", "big")
    small = label("", "muted", wrap=True)
    lay.addWidget(big)
    lay.addWidget(small)
    f.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
    return f, big, small


def page_header(eyebrow: str, title: str) -> tuple[QHBoxLayout, QLabel]:
    row = QHBoxLayout()
    col = QVBoxLayout()
    col.setSpacing(2)
    col.addWidget(label(eyebrow, "eyebrow"))
    h1 = label(title, "h1")
    col.addWidget(h1)
    row.addLayout(col)
    row.addStretch(1)
    return row, h1
