"""The instrument strip: the body seen from the front, holes shown for the selected fingering.

Holes can be dragged along the body (one undo step on release) or clicked to edit them. Spans
between neighbouring holes of one hand are drawn below the body and turn orange when they are
wider than the hand-size limit.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from resonant.geometry.instrument import Instrument
from resonant.gui import style
from resonant.gui.summary import Span, hole_label, open_fractions


class InstrumentStrip(QWidget):
    hole_clicked = Signal(int)
    hole_moved = Signal(int, float)  # index, new position (m)

    MARGIN = 44

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.inst: Instrument | None = None
        self.pattern: str = ""
        self.spans: list[Span] = []
        self.selected_hole: int | None = None
        self._drag: int | None = None
        self._drag_x: float | None = None
        self._press_x = 0.0
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)

    def set_state(self, inst: Instrument | None, pattern: str, spans: list[Span]) -> None:
        self.inst = inst
        self.pattern = pattern
        self.spans = spans
        if inst is None or (self.selected_hole is not None and self.selected_hole >= inst.n_holes):
            self.selected_hole = None
        self.update()

    # -- geometry ---------------------------------------------------------------------------
    def _x0(self) -> float:
        return float(self.MARGIN)

    def _scale(self) -> float:
        """Pixels per metre along the body."""
        if self.inst is None:
            return 1.0
        return (self.width() - 2 * self.MARGIN) / self.inst.bore.length

    def _px(self, pos: float) -> float:
        return self._x0() + pos * self._scale()

    def _pos(self, px: float) -> float:
        assert self.inst is not None
        return min(max((px - self._x0()) / self._scale(), 0.0), self.inst.bore.length)

    def _hole_r(self, i: int) -> float:
        assert self.inst is not None
        return max(4.0, self.inst.holes[i].diameter * 1e3 * 1.35)

    def hole_at(self, p: QPointF) -> int | None:
        if self.inst is None:
            return None
        cy = self._cy()
        best = None
        for i, h in enumerate(self.inst.holes):
            dx = p.x() - self._px(h.position)
            if abs(dx) <= self._hole_r(i) + 4 and abs(p.y() - cy) <= self._hole_r(i) + 8:
                best = i
        return best

    def _cy(self) -> float:
        return 70.0

    # -- painting ---------------------------------------------------------------------------
    def paintEvent(self, _e: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        inst = self.inst
        if inst is None:
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No instrument")
            return
        small = QFont(self.font())
        small.setPointSizeF(max(7.5, small.pointSizeF() - 1.5))
        p.setFont(small)
        cy = self._cy()
        half = 18.0
        x0, x1 = self._px(0.0), self._px(inst.bore.length)
        # head (upstream of the window), lighter
        head = QRectF(x0 - 34, cy - half, 34, 2 * half)
        p.setPen(QPen(QColor(style.CONTROL), 1))
        p.setBrush(QColor(style.HOVER))
        p.drawRoundedRect(head, 6, 6)
        body = QRectF(x0, cy - half, x1 - x0, 2 * half)
        p.setBrush(QColor("#F5F1E8"))
        p.setPen(QPen(QColor(style.TEXT), 1.2))
        p.drawRoundedRect(body, 4, 4)
        # window
        p.setBrush(QColor(style.INK))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRect(QRectF(x0 - 3, cy - 6, 8, 12))
        fr = open_fractions(self.pattern) if self.pattern else []
        for i, h in enumerate(inst.holes):
            pos = h.position
            if self._drag == i and self._drag_x is not None:
                pos = self._pos(self._drag_x)
            cx, r = self._px(pos), self._hole_r(i)
            open_f = fr[i] if i < len(fr) else 1.0
            ring = QColor(style.BLUE) if i == self.selected_hole else QColor(style.INK)
            p.setPen(QPen(ring, 2.0 if i == self.selected_hole else 1.2))
            p.setBrush(QColor("white"))
            p.drawEllipse(QPointF(cx, cy), r, r)
            if open_f < 0.99:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(style.TEXT))
                if open_f <= 0.01:
                    p.drawEllipse(QPointF(cx, cy), r - 1.5, r - 1.5)
                else:  # half hole: lower half covered
                    path = QPainterPath()
                    rr = QRectF(cx - r + 1.5, cy - r + 1.5, 2 * r - 3, 2 * r - 3)
                    path.moveTo(cx - r + 1.5, cy)
                    path.arcTo(rr, 180.0, 180.0)
                    path.closeSubpath()
                    p.drawPath(path)
            p.setPen(QColor(style.INK))
            name_rect = QRectF(cx - 30, 4, 60, 16)
            f = QFont(small)
            f.setBold(True)
            p.setFont(f)
            p.drawText(name_rect, Qt.AlignmentFlag.AlignCenter, hole_label(inst, i))
            p.setFont(small)
            p.setPen(QColor(style.MUTED))
            p.drawText(
                QRectF(cx - 30, 20, 60, 14), Qt.AlignmentFlag.AlignCenter, f"{pos * 1e3:.0f} mm"
            )
        # spans
        sy = cy + half + 14
        for s in self.spans:
            a, b = self._px(inst.holes[s.a].position), self._px(inst.holes[s.b].position)
            col = QColor(style.ORANGE if s.too_wide else style.MUTED)
            p.setPen(QPen(col, 2.0 if s.too_wide else 1.0))
            p.drawLine(QPointF(a, sy), QPointF(b, sy))
            p.drawLine(QPointF(a, sy - 4), QPointF(a, sy + 4))
            p.drawLine(QPointF(b, sy - 4), QPointF(b, sy + 4))
            f = QFont(small)
            f.setBold(s.too_wide)
            p.setFont(f)
            p.drawText(QRectF(a, sy + 2, b - a, 16), Qt.AlignmentFlag.AlignCenter, f"{s.mm:.0f} mm")
        p.setFont(small)
        # axis
        ay = self.height() - 12
        p.setPen(QColor(style.MUTED))
        L = inst.bore.length * 1e3
        p.drawText(QRectF(x0 - 40, ay - 8, 80, 16), Qt.AlignmentFlag.AlignCenter, "0 window")
        p.drawText(
            QRectF((x0 + x1) / 2 - 40, ay - 8, 80, 16),
            Qt.AlignmentFlag.AlignCenter,
            f"{L / 2:.0f} mm",
        )
        p.drawText(QRectF(x1 - 70, ay - 8, 80, 16), Qt.AlignmentFlag.AlignRight, f"{L:.0f} mm foot")

    # -- interaction ------------------------------------------------------------------------
    def mousePressEvent(self, e: QMouseEvent) -> None:
        i = self.hole_at(e.position())
        if i is not None and e.button() == Qt.MouseButton.LeftButton:
            self._drag = i
            self._press_x = e.position().x()
            self._drag_x = None
            self.selected_hole = i
            self.update()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if self._drag is not None and abs(e.position().x() - self._press_x) > 3:
            self._drag_x = e.position().x()
            self.update()
        else:
            over = self.hole_at(e.position()) is not None
            self.setCursor(Qt.CursorShape.SizeHorCursor if over else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        i, dx = self._drag, self._drag_x
        self._drag, self._drag_x = None, None
        if i is None:
            return
        if dx is not None and self.inst is not None:
            self.hole_moved.emit(i, round(self._pos(dx) * 1e4) / 1e4)  # 0.1 mm steps
        else:
            self.hole_clicked.emit(i)
        self.update()
