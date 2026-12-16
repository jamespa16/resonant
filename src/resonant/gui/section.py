"""2D bore cross-section: profile r(x) mirrored about the axis, with the tone holes drawn."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QVBoxLayout, QWidget

from resonant.geometry.instrument import Instrument


class BoreSectionView(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.plot = pg.PlotWidget(title="Bore cross-section")
        self.plot.setAspectLocked(True)
        self.plot.setLabel("bottom", "x", units="mm")
        self.plot.setLabel("left", "r", units="mm")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.plot)
        self.profile: tuple[np.ndarray, np.ndarray] | None = None

    def set_instrument(self, inst: Instrument | None) -> None:
        self.plot.clear()
        if inst is None:
            self.profile = None
            return
        length = inst.bore.length
        x = np.linspace(0.0, length, 400)
        r = inst.bore.radius(x)
        self.profile = (x * 1e3, r * 1e3)
        rout_x = inst.outer_radius_at(x) * 1e3  # widens with a bell (``body.follow_bore``)
        wall = pg.mkPen("#555555", width=1)
        bore = pg.mkPen("#1f77b4", width=2)
        xs = x * 1e3
        for sign in (1.0, -1.0):
            self.plot.plot(xs, sign * r * 1e3, pen=bore)
            self.plot.plot(xs, sign * rout_x, pen=wall)
        self.plot.plot([0, 0], [-rout_x[0], rout_x[0]], pen=wall)
        self.plot.plot([length * 1e3] * 2, [-rout_x[-1], rout_x[-1]], pen=wall)
        for edge in inst.bore.segment_edges()[1:-1]:
            ri = float(inst.bore.radius(min(edge, length)))
            self.plot.plot([edge * 1e3] * 2, [-ri * 1e3, ri * 1e3], pen=pg.mkPen("#bbbbbb"))
        for h in inst.holes:
            xc = h.position * 1e3
            rb = float(inst.bore.radius(h.position)) * 1e3
            ri = h.inner_radius * 1e3
            ro = h.radius * 1e3
            rout = float(inst.outer_radius_at(h.position)) * 1e3
            pen = pg.mkPen("#d62728", width=2)
            for sign in (1.0, -1.0):
                for side in (-1.0, 1.0):
                    self.plot.plot(
                        [xc + side * ri, xc + side * ro], [sign * rb, sign * rout], pen=pen
                    )
            label = pg.TextItem(h.name or "", color="#d62728", anchor=(0.5, 1.0))
            label.setPos(xc, rout + 1.5)
            self.plot.addItem(label)
