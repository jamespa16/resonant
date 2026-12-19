"""Plot widgets: the tuning chart (per-note deviation) and the |Z(f)| curve of one fingering."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QWidget

from resonant.gui import style
from resonant.gui.summary import fmt_cents, in_tune_mask

#: Tuning series: (label, cents per note, colour or one colour per note)
Series = tuple[str, NDArray[np.float64], str | Sequence[str]]


def tuning_plot(title: str = "") -> pg.PlotWidget:
    p = pg.PlotWidget(title=title or None)
    p.setBackground(style.SURFACE)
    p.setLabel("left", "deviation", units="¢")
    p.getAxis("left").enableAutoSIPrefix(False)
    p.showGrid(x=False, y=True, alpha=0.15)
    p.setMenuEnabled(False)
    p.setMouseEnabled(x=False, y=False)
    p.hideButtons()
    return p


def status_colors(cents: NDArray[np.float64], tolerance: NDArray[np.float64]) -> list[str]:
    """Blue inside the tolerance band, orange outside (NaN notes are drawn separately)."""
    ok = in_tune_mask(cents, tolerance)
    return [style.BLUE if o else style.ORANGE for o in ok]


def draw_tuning(
    plot: pg.PlotWidget,
    notes: Sequence[str],
    series: Sequence[Series],
    tolerance: NDArray[np.float64],
    clear: bool = True,
    labels: bool = False,
    groups: Sequence[int] | None = None,
    selected: int | None = None,
    targeted: Sequence[bool] | None = None,
) -> list[tuple[str, list[float]]]:
    """Draw grouped bars (one group per note, one bar per series) and the tolerance band.

    A note with no predicted pitch (NaN) gets **no bar**: a grey "no pitch" marker is drawn at
    the axis instead, so a failed note never looks perfectly in tune. A note that is in the
    chart but not a target (``targeted[i]`` false) has no deviation either; it is labelled
    "not a target" without the marker. ``groups`` (e.g. the
    register of each note) draws a separator wherever it changes; ``selected`` highlights a note.

    Returns the plotted data ``[(label, cents), ...]`` with NaN kept as NaN.
    """
    if clear:
        plot.clear()
    n = len(notes)
    x = np.arange(n, dtype=float)
    tol = np.asarray(tolerance, dtype=float)
    if selected is not None and 0 <= selected < n:
        sel = pg.LinearRegionItem(
            (selected - 0.48, selected + 0.48),
            movable=False,
            brush=pg.mkBrush(style.HOVER),
            pen=pg.mkPen(None),
        )
        sel.setZValue(-10)
        plot.addItem(sel)
    if n:
        band = pg.BarGraphItem(
            x=x, y0=-tol, height=2 * tol, width=1.0, brush=pg.mkBrush(29, 78, 216, 28), pen=None
        )
        band.setZValue(-5)
        plot.addItem(band)
    if groups is not None:
        for i in range(1, n):
            if groups[i] != groups[i - 1]:
                plot.addItem(
                    pg.InfiniteLine(
                        pos=i - 0.5,
                        angle=90,
                        pen=pg.mkPen(style.CONTROL, style=Qt.PenStyle.DashLine),
                    )
                )
    k = max(len(series), 1)
    width = 0.78 / k
    out = []
    missing_marked: set[int] = set()
    is_target = [True] * n if targeted is None else [bool(t) for t in targeted]
    font = QFont()
    font.setPointSize(8)
    for si, (name, cents, color) in enumerate(series):
        vals = np.asarray(cents, dtype=float)
        fin = np.isfinite(vals)
        xs = x - 0.39 + width * (si + 0.5)
        colors = [color] * n if isinstance(color, str) else list(color)
        if fin.any():
            brushes = [pg.mkBrush(c) for c, f in zip(colors, fin, strict=True) if f]
            bars = pg.BarGraphItem(
                x=xs[fin], height=vals[fin], width=width * 0.9, brushes=brushes, pen=None
            )
            plot.addItem(bars)
        for i in (int(j) for j in np.flatnonzero(~fin)):
            missing_marked.add(i)
            if not is_target[i]:
                continue
            mark = pg.ScatterPlotItem(
                [xs[i]],
                [0.0],
                symbol="x",
                size=11,
                pen=pg.mkPen(style.MUTED, width=2),
                brush=None,
            )
            plot.addItem(mark)
        if labels:
            for i, v in enumerate(vals):
                if not math.isfinite(v):
                    continue
                t = pg.TextItem(
                    fmt_cents(v, ""), color=QColor(colors[i]), anchor=(0.5, 1.0 if v >= 0 else 0.0)
                )
                t.setFont(font)
                t.setPos(QPointF(float(xs[i]), float(v)))
                plot.addItem(t)
        out.append((name, [float(v) for v in vals]))
    for i in sorted(missing_marked):
        text = "no pitch" if is_target[i] else "not a target"
        t = pg.TextItem(text, color=QColor(style.MUTED), anchor=(0.5, 0.0))
        t.setFont(font)
        t.setPos(QPointF(float(i), 0.0))
        plot.addItem(t)
    plot.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen(style.INK, width=1)))
    ax = plot.getAxis("bottom")
    ax.setTicks([[(float(i), str(nm)) for i, nm in enumerate(notes)]])
    if n:
        plot.setXRange(-0.6, n - 0.4, padding=0)
        allv = np.concatenate([np.asarray(s[1], dtype=float) for s in series] + [tol, -tol])
        allv = allv[np.isfinite(allv)]
        lo, hi = (float(allv.min()), float(allv.max())) if allv.size else (-10.0, 10.0)
        pad = max(4.0, 0.18 * (hi - lo))
        plot.setYRange(min(lo, -5.0) - pad, max(hi, 5.0) + pad, padding=0)
    return out


class TuningChart(pg.PlotWidget):  # type: ignore[misc]
    """Tuning chart whose notes can be clicked; emits the index of the clicked note."""

    note_clicked = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setBackground(style.SURFACE)
        self.setLabel("left", "deviation", units="¢")
        self.getAxis("left").enableAutoSIPrefix(False)
        self.showGrid(x=False, y=True, alpha=0.15)
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.n_notes = 0
        self.data: list[tuple[str, list[float]]] = []
        self.scene().sigMouseClicked.connect(self._clicked)

    def draw(
        self,
        notes: Sequence[str],
        series: Sequence[Series],
        tolerance: NDArray[np.float64],
        groups: Sequence[int] | None = None,
        selected: int | None = None,
        labels: bool = True,
        targeted: Sequence[bool] | None = None,
    ) -> list[tuple[str, list[float]]]:
        self.n_notes = len(notes)
        self.data = draw_tuning(
            self,
            notes,
            series,
            tolerance,
            labels=labels,
            groups=groups,
            selected=selected,
            targeted=targeted,
        )
        return self.data

    def _clicked(self, ev: object) -> None:
        pos = ev.scenePos()  # type: ignore[attr-defined]
        if not self.plotItem.vb.sceneBoundingRect().contains(pos):
            return
        x = self.plotItem.vb.mapSceneToView(pos).x()
        i = round(x)
        if 0 <= i < self.n_notes:
            self.note_clicked.emit(int(i))


class ImpedancePlot(pg.PlotWidget):  # type: ignore[misc]
    """|Z(f)| of one fingering with dashed target and solid predicted lines."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setBackground(style.SURFACE)
        self.setLabel("bottom", "frequency", units="Hz")
        self.getAxis("bottom").enableAutoSIPrefix(False)
        self.getAxis("left").setStyle(showValues=False)
        self.setLogMode(x=False, y=True)
        self.showGrid(x=True, y=False, alpha=0.15)
        self.setMenuEnabled(False)
        self.hideButtons()

    def draw(
        self,
        freqs: NDArray[np.float64],
        z: NDArray[np.float64],
        target: float,
        predicted: float,
        others: Sequence[NDArray[np.float64]] = (),
    ) -> None:
        self.clear()
        if freqs.size == 0:
            return
        for o in others:
            self.plot(freqs, o, pen=pg.mkPen(style.CONTROL, width=1))
        self.plot(freqs, z, pen=pg.mkPen(style.INK, width=1.6))
        if math.isfinite(target):
            self.addItem(
                pg.InfiniteLine(
                    pos=target,
                    angle=90,
                    pen=pg.mkPen(style.BLUE, width=1.5, style=Qt.PenStyle.DashLine),
                )
            )
        if math.isfinite(predicted):
            self.addItem(
                pg.InfiniteLine(pos=predicted, angle=90, pen=pg.mkPen(style.ORANGE, width=1.5))
            )
        self.setXRange(float(freqs[0]), float(freqs[-1]), padding=0)
