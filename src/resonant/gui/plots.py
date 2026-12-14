"""Live plots: |Z(f)| per fingering, tuning deviation per note, harmonicity."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from resonant.gui.compute import AnalysisResult

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]


def tuning_plot(title: str = "Tuning deviation (cents)") -> pg.PlotWidget:
    p = pg.PlotWidget(title=title)
    p.setLabel("left", "deviation", units="cents")
    p.showGrid(x=False, y=True, alpha=0.3)
    return p


def draw_tuning(
    plot: pg.PlotWidget,
    notes: Sequence[str],
    series: Sequence[tuple[str, NDArray[np.float64], str]],
    tolerance: NDArray[np.float64],
    clear: bool = True,
) -> list[tuple[str, list[float]]]:
    """Draw grouped bars (one group per note, one bar per series) and tolerance bands.

    Returns the plotted data ``[(label, cents), ...]`` (NaN drawn as zero-height bars).
    """
    if clear:
        plot.clear()
    n = len(notes)
    x = np.arange(n, dtype=float)
    for xi, tol in zip(x, tolerance, strict=True):
        band = pg.BarGraphItem(
            x=[xi], y0=[-tol], height=[2 * tol], width=0.9, brush=pg.mkBrush(120, 200, 120, 60)
        )
        band.setZValue(-5)
        plot.addItem(band)
    k = max(len(series), 1)
    width = 0.8 / k
    out = []
    for si, (label, cents, color) in enumerate(series):
        vals = np.nan_to_num(np.asarray(cents, dtype=float), nan=0.0)
        xs = x - 0.4 + width * (si + 0.5)
        bars = pg.BarGraphItem(x=xs, height=vals, width=width * 0.95, brush=pg.mkBrush(color))
        plot.addItem(bars)
        out.append((label, [float(v) for v in vals]))
    plot.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("k", width=1)))
    ax = plot.getAxis("bottom")
    ax.setTicks([[(float(i), str(nm)) for i, nm in enumerate(notes)]])
    return out


class PlotsPanel(QWidget):
    """Shows an :class:`AnalysisResult`; the note list selects which Z(f) curves are drawn."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.result: AnalysisResult | None = None
        self.tuning_data: tuple[list[str], list[float]] = ([], [])
        self.status = QLabel("starting...")
        self.timing = QLabel("")

        self.note_list = QListWidget()
        self.note_list.setMaximumWidth(90)
        self.note_list.itemChanged.connect(lambda _i: self._draw_z())
        self.z_plot = pg.PlotWidget(title="Input impedance |Z(f)|")
        self.z_plot.setLabel("bottom", "frequency (Hz)")
        self.z_plot.setLabel("left", "|Z| (Pa s/m^3)")
        for ax in ("bottom", "left"):
            self.z_plot.getAxis(ax).enableAutoSIPrefix(False)
        self.z_plot.setLogMode(x=False, y=True)
        self.z_plot.showGrid(x=True, y=True, alpha=0.3)
        self.z_plot.addLegend(offset=(-5, 5))
        self.tuning = tuning_plot()
        self.harm = pg.PlotWidget(title="Harmonicity")
        self.harm.showGrid(x=False, y=True, alpha=0.3)

        z_row = QWidget()
        zl = QHBoxLayout(z_row)
        zl.setContentsMargins(0, 0, 0, 0)
        zl.addWidget(self.note_list)
        zl.addWidget(self.z_plot, 1)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(z_row)
        split.addWidget(self.tuning)
        split.addWidget(self.harm)
        split.setSizes([300, 250, 150])
        top = QHBoxLayout()
        top.addWidget(self.status)
        top.addStretch(1)
        top.addWidget(self.timing)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(split, 1)

    # -- state ------------------------------------------------------------------------------
    def set_state(self, state: str) -> None:
        text = {
            "compiling": "compiling (first JAX call, takes several seconds)...",
            "computing": "computing...",
            "idle": "up to date",
        }.get(state, state)
        self.status.setText(text)

    def set_error(self, msg: str) -> None:
        self.status.setText(f"error: {msg}")

    def set_result(self, r: AnalysisResult) -> None:
        self.result = r
        self.timing.setText(f"computed in {r.seconds * 1e3:.0f} ms")
        self._fill_note_list(r.notes)
        self._draw_z()
        self._draw_tuning()
        self._draw_harmonicity()

    def _fill_note_list(self, notes: list[str]) -> None:
        current = {
            self.note_list.item(i).text(): self.note_list.item(i).checkState()
            for i in range(self.note_list.count())
        }
        if [self.note_list.item(i).text() for i in range(self.note_list.count())] == notes:
            return
        self.note_list.blockSignals(True)
        self.note_list.clear()
        for i, n in enumerate(notes):
            it = QListWidgetItem(n)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            default = Qt.CheckState.Checked if i < 3 and not current else Qt.CheckState.Unchecked
            it.setCheckState(current.get(n, default))
            self.note_list.addItem(it)
        self.note_list.blockSignals(False)

    def selected_notes(self) -> list[str]:
        return [
            self.note_list.item(i).text()
            for i in range(self.note_list.count())
            if self.note_list.item(i).checkState() == Qt.CheckState.Checked
        ]

    # -- drawing ----------------------------------------------------------------------------
    def _draw_z(self) -> None:
        r = self.result
        self.z_plot.clear()
        if r is None or r.freqs.size == 0:
            return
        sel = self.selected_notes()
        for k, (n, pat, z) in enumerate(zip(r.notes, r.patterns, r.z_mag, strict=True)):
            if n in sel:
                self.z_plot.plot(
                    r.freqs,
                    z,
                    pen=pg.mkPen(PALETTE[k % len(PALETTE)], width=1.5),
                    name=f"{n} {pat}",
                )
        for k, (n, f) in enumerate(zip(r.notes, r.predicted, strict=True)):
            if n in sel and math.isfinite(f):
                self.z_plot.addItem(
                    pg.InfiniteLine(
                        pos=f,
                        angle=90,
                        pen=pg.mkPen(PALETTE[k % len(PALETTE)], style=Qt.PenStyle.DotLine),
                    )
                )

    def _draw_tuning(self) -> None:
        r = self.result
        if r is None:
            return
        draw_tuning(self.tuning, r.notes, [("current", r.cents, PALETTE[0])], r.tolerance)
        self.tuning_data = (list(r.notes), [float(v) for v in np.nan_to_num(r.cents, nan=0.0)])

    def _draw_harmonicity(self) -> None:
        r = self.result
        self.harm.clear()
        if r is None:
            return
        if r.harmonicity is None:
            msg = r.harmonicity_message or "not available yet"
            self.harm.setTitle(f"Harmonicity ({msg})")
            return
        self.harm.setTitle("Harmonicity")
        vals = [r.harmonicity.get(n, 0.0) for n in r.notes]
        self.harm.addItem(
            pg.BarGraphItem(x=np.arange(len(vals)), height=vals, width=0.7, brush=PALETTE[2])
        )
        self.harm.getAxis("bottom").setTicks([[(float(i), n) for i, n in enumerate(r.notes)]])
