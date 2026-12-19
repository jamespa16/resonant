"""Step 3, Listen and compare: pick A and B from saved versions, see and hear the difference."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from resonant.gui import style
from resonant.gui.audio import AudioPlayer, Part
from resonant.gui.compute import AnalysisResult, compute_analysis
from resonant.gui.model import ProjectModel
from resonant.gui.plots import TuningChart
from resonant.gui.summary import compare_tuning, fmt_cents, summarize_tuning
from resonant.project import Project

CURRENT = "Current design"


class _Signals(QObject):
    done = Signal(object)  # dict[str, AnalysisResult | Exception]


class _Task(QRunnable):
    """Computes the tuning of several projects off the GUI thread (keyed by their JSON)."""

    def __init__(self, jobs: dict[str, Project]) -> None:
        super().__init__()
        self.jobs = jobs
        self.signals = _Signals()

    def run(self) -> None:
        out: dict[str, AnalysisResult | Exception] = {}
        for key, project in self.jobs.items():
            try:
                out[key] = compute_analysis(project, with_impedance=False, with_metrics=False)
            except Exception as exc:  # shown on the card, never crash the GUI
                out[key] = exc
        self.signals.done.emit(out)


class VersionCard(QFrame):
    """One version: name, when, in-tune count and RMS, and the A / B buttons."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(4)
        top = QHBoxLayout()
        self.name = style.label("", "h2")
        self.when = style.label("", "muted")
        top.addWidget(self.name)
        top.addStretch(1)
        top.addWidget(self.when)
        lay.addLayout(top)
        self.stats = style.label("computing...", "muted")
        lay.addWidget(self.stats)
        row = QHBoxLayout()
        self.a_btn = style.button("Compare as A", "chip")
        self.b_btn = style.button("Compare as B", "chip")
        self.a_btn.setCheckable(True)
        self.b_btn.setCheckable(True)
        self.a_btn.setStyleSheet(
            f"QPushButton:checked {{ background: {style.SERIES_A}; "
            f"border-color: {style.SERIES_A}; }}"
        )
        self.b_btn.setStyleSheet(
            f"QPushButton:checked {{ background: {style.SERIES_B}; "
            f"border-color: {style.SERIES_B}; }}"
        )
        row.addWidget(self.a_btn)
        row.addWidget(self.b_btn)
        row.addStretch(1)
        self.restore_btn = style.button("Restore", "link")
        self.delete_btn = style.button("Delete", "link")
        row.addWidget(self.restore_btn)
        row.addWidget(self.delete_btn)
        lay.addLayout(row)


class ListenPage(QWidget):
    back_requested = Signal()
    continue_requested = Signal()

    def __init__(
        self,
        model: ProjectModel,
        player: AudioPlayer,
        parent: QWidget | None = None,
        ready_check: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("page")
        self.model = model
        self.player = player
        self.a = 0
        self.b = 0
        self.selected_note: str | None = None
        self._cache: dict[str, AnalysisResult | Exception] = {}
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._running = False
        self._tasks: list[_Task] = []
        #: number of overlays drawn so far (lets tests wait for the background computation)
        self.n_overlays = 0
        self.overlay_data: list[tuple[str, list[float]]] = []
        #: returns False while the JAX warm-up is still compiling (avoids blocking the GUI)
        self.ready_check: Callable[[], bool] = ready_check or (lambda: True)
        #: the page is shown; while hidden it computes nothing (the analyses would compete
        #: for the JAX lock with the live Design analysis and the optimizer)
        self.active = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self.update_overlay)

        header, _ = style.page_header("STEP 3 OF 4", "Listen and compare")
        back = style.button("Back to design")
        back.clicked.connect(self.back_requested.emit)
        cont = style.button("Continue to print", "primary")
        cont.clicked.connect(self.continue_requested.emit)
        header.addWidget(back)
        header.addWidget(cont)

        # versions column
        vcard = style.Card("Versions")
        vcard.setFixedWidth(340)
        self.cards_box = QVBoxLayout()
        self.cards_box.setSpacing(8)
        vcard.body.addLayout(self.cards_box)
        self.cards: list[VersionCard] = []
        snap = QHBoxLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Snapshot name")
        self.snap_btn = style.button("Save snapshot")
        self.snap_btn.clicked.connect(self.take_snapshot)
        snap.addWidget(self.name_edit, 1)
        snap.addWidget(self.snap_btn)
        vcard.body.addLayout(snap)
        vcard.body.addWidget(
            style.label(
                "Ctrl+Shift+S saves a snapshot from any step. Restoring a version is one undo "
                "step.",
                "muted",
                wrap=True,
            )
        )
        vcard.body.addStretch(1)

        # comparison
        ccard = style.Card()
        chead = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(2)
        self.vs_title = style.label("", "h2")
        self.info = style.label("", "muted", wrap=True)
        col.addWidget(self.vs_title)
        col.addWidget(self.info)
        chead.addLayout(col, 1)
        for color, text in ((style.SERIES_A, "A"), (style.SERIES_B, "B")):
            dot = style.label("■")
            dot.setStyleSheet(f"color: {color};")
            chead.addWidget(dot)
            chead.addWidget(style.label(text, "muted"))
        ccard.body.addLayout(chead)
        self.plot = TuningChart()
        self.plot.setMinimumHeight(260)
        self.plot.note_clicked.connect(self._note_clicked)
        ccard.body.addWidget(self.plot, 1)

        # listen
        lcard = style.Card()
        lhead = QHBoxLayout()
        self.listen_title = style.label("Listen", "h2")
        self.listen_info = style.label("", "muted")
        lhead.addWidget(self.listen_title)
        lhead.addStretch(1)
        lhead.addWidget(self.listen_info)
        lcard.body.addLayout(lhead)
        row = QHBoxLayout()
        self.play_a = style.button("▶ Play A", "primary")
        self.play_b = style.button("▶ Play B", "primary")
        self.play_ab = style.button("A then B")
        self.play_tone = style.button("Play target tone")
        self.duration = QDoubleSpinBox()
        self.duration.setRange(0.1, 10.0)
        self.duration.setValue(1.0)
        self.duration.setPrefix("Length ")
        self.duration.setSuffix(" s")
        self.save_btn = style.button("Save WAV...")
        for w in (self.play_a, self.play_b, self.play_ab, self.play_tone):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(self.duration)
        row.addWidget(self.save_btn)
        lcard.body.addLayout(row)
        row2 = QHBoxLayout()
        row2.addWidget(style.label("Whole scale:", "muted"))
        self.scale_a = style.button("Play A, all notes")
        self.scale_b = style.button("Play B, all notes")
        row2.addWidget(self.scale_a)
        row2.addWidget(self.scale_b)
        row2.addStretch(1)
        lcard.body.addLayout(row2)
        self.audio_status = style.label(
            "Click a note in the chart to change it. If no audio device is found, the sound is "
            "saved as a WAV.",
            "muted",
            wrap=True,
        )
        lcard.body.addWidget(self.audio_status)
        self.play_a.clicked.connect(lambda: self.play("a"))
        self.play_b.clicked.connect(lambda: self.play("b"))
        self.play_ab.clicked.connect(lambda: self.play("ab"))
        self.play_tone.clicked.connect(lambda: self.play("tone"))
        self.save_btn.clicked.connect(lambda: self.play("ab", save=True))
        self.scale_a.clicked.connect(lambda: self.play("scale_a"))
        self.scale_b.clicked.connect(lambda: self.play("scale_b"))
        player.status.connect(self.audio_status.setText)

        right = QVBoxLayout()
        right.setSpacing(14)
        right.addWidget(ccard, 1)
        right.addWidget(lcard)
        body = QHBoxLayout()
        body.setSpacing(14)
        body.addWidget(vcard)
        body.addLayout(right, 1)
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

        model.snapshots_changed.connect(self.refresh)
        model.changed.connect(self._current_changed)
        self.refresh()

    # -- versions ---------------------------------------------------------------------------
    def n_versions(self) -> int:
        return 1 + len(self.model.snapshots)

    def version_name(self, i: int) -> str:
        return CURRENT if i == 0 else self.model.snapshots[i - 1].name

    def project_for(self, i: int) -> Project | None:
        if i < 0 or i >= self.n_versions():
            return None
        p = self.model.project if i == 0 else self.model.snapshots[i - 1].to_project()
        return p if p.instrument is not None else None

    def take_snapshot(self) -> None:
        self.model.take_snapshot(self.name_edit.text().strip())
        self.name_edit.clear()

    def restore(self, i: int) -> None:
        if i >= 1:
            self.model.restore_snapshot(i - 1)

    def delete(self, i: int) -> None:
        if i >= 1:
            self.model.delete_snapshot(i - 1)

    def set_ab(self, a: int, b: int) -> None:
        n = self.n_versions()
        self.a, self.b = min(max(a, 0), n - 1), min(max(b, 0), n - 1)
        self._sync_cards()
        self.update_overlay()

    def refresh(self) -> None:
        n = self.n_versions()
        while len(self.cards) < n:
            card = VersionCard()
            i = len(self.cards)
            card.a_btn.clicked.connect(lambda _c=False, k=i: self.set_ab(k, self.b))
            card.b_btn.clicked.connect(lambda _c=False, k=i: self.set_ab(self.a, k))
            card.restore_btn.clicked.connect(lambda _c=False, k=i: self.restore(k))
            card.delete_btn.clicked.connect(lambda _c=False, k=i: self.delete(k))
            self.cards.append(card)
            self.cards_box.addWidget(card)
        while len(self.cards) > n:
            self.cards.pop().deleteLater()
        if self.a >= n or self.b >= n or (n > 1 and self.a == self.b == 0):
            # default: A = the newest snapshot, B = the current design
            self.a, self.b = (n - 1, 0) if n > 1 else (0, 0)
        for i, card in enumerate(self.cards):
            card.name.setText(self.version_name(i))
            card.when.setText(
                "now" if i == 0 else self.model.snapshots[i - 1].time.replace("T", " ")[:16]
            )
            card.restore_btn.setVisible(i > 0)
            card.delete_btn.setVisible(i > 0)
        self._sync_cards()
        self.update_overlay()

    def _sync_cards(self) -> None:
        for i, card in enumerate(self.cards):
            card.a_btn.setChecked(i == self.a)
            card.b_btn.setChecked(i == self.b)
            p = self.project_for(i)
            r = self._cache.get(p.dumps("json")) if p is not None else None
            if isinstance(r, AnalysisResult):
                s = summarize_tuning(r.notes, r.cents, r.tolerance, r.target)
                card.stats.setText(
                    f"{s.n_in_tune} / {s.n_total} in tune · RMS "
                    + (f"{s.rms:.0f}¢" if math.isfinite(s.rms) else "—")
                )
            elif isinstance(r, Exception):
                card.stats.setText(f"failed: {r}")
            elif p is None:
                card.stats.setText("no instrument")
            else:
                card.stats.setText("computing...")

    def _current_changed(self) -> None:
        if self.active:
            self._timer.start()

    def set_active(self, on: bool) -> None:
        """The page is shown (or hidden); showing it brings the comparison up to date."""
        self.active = on
        if on:
            self.update_overlay()
        else:
            self._timer.stop()

    # -- computation ------------------------------------------------------------------------
    def _launch(self, jobs: dict[str, Project]) -> None:
        if self._running:
            return  # _on_done re-runs update_overlay, which picks up the newest designs
        self._running = True
        self.info.setText("computing...")
        task = _Task(jobs)
        task.signals.done.connect(self._on_done)
        self._tasks = [task]  # keep the signals object alive until it has fired
        self._pool.start(task)

    def _on_done(self, results: dict[str, AnalysisResult | Exception]) -> None:
        self._running = False
        self._cache.update(results)
        while len(self._cache) > 64:
            self._cache.pop(next(iter(self._cache)))
        self.update_overlay()

    def update_overlay(self) -> None:
        """Redraw the A/B overlay and the version cards.

        The forward model never runs on the GUI thread (it can wait seconds on the JAX lock
        held by the live analysis or the optimizer): missing results are computed in a worker
        and the overlay is redrawn when they arrive.
        """
        if not self.active:
            return  # set_active(True) brings it up to date
        if not self.ready_check():
            self._timer.start()
            return
        projects = {i: self.project_for(i) for i in range(self.n_versions())}
        keys = {i: (p.dumps("json") if p is not None else None) for i, p in projects.items()}
        # A and B first, so the chart appears before the other cards are filled in
        order = [self.a, self.b] + [i for i in projects if i not in (self.a, self.b)]
        missing = {
            keys[i]: projects[i]
            for i in order
            if keys[i] is not None and keys[i] not in self._cache and projects[i] is not None
        }
        if missing:
            self._launch(missing)  # type: ignore[arg-type]
        self._sync_cards()
        ka, kb = keys.get(self.a), keys.get(self.b)
        if ka is None or kb is None or ka not in self._cache or kb not in self._cache:
            if ka is None or kb is None:
                self.plot.clear()
                self.info.setText("Pick two versions that have an instrument.")
            return
        ra, rb = self._cache[ka], self._cache[kb]
        self.vs_title.setText(f"{self.version_name(self.a)} vs {self.version_name(self.b)}")
        if isinstance(ra, Exception) or isinstance(rb, Exception):
            exc = ra if isinstance(ra, Exception) else rb
            self.plot.clear()
            self.info.setText(f"Comparison failed: {type(exc).__name__}: {exc}")
            return
        notes = ra.notes + [n for n in rb.notes if n not in ra.notes]
        ca, cb = ra.cents_dict(), rb.cents_dict()
        va = np.array([ca.get(n, np.nan) for n in notes])
        vb = np.array([cb.get(n, np.nan) for n in notes])
        tol = np.array([self.model.project.targets.tolerance(n) for n in notes])
        if self.selected_note not in notes:
            self.selected_note = notes[0] if notes else None
        sel = notes.index(self.selected_note) if self.selected_note in notes else None
        self._targets = {
            **dict(zip(rb.notes, rb.target, strict=True)),
            **dict(zip(ra.notes, ra.target, strict=True)),
        }
        self.overlay_data = self.plot.draw(
            notes,
            [
                (self.version_name(self.a), va, style.SERIES_A),
                (self.version_name(self.b), vb, style.SERIES_B),
            ],
            tol,
            selected=sel,
            labels=False,
            targeted=[bool(np.isfinite(self._targets.get(n, np.nan))) for n in notes],
        )
        self._notes, self._va, self._vb = notes, va, vb
        self.info.setText(
            "Both sides are the same version." if self.a == self.b else compare_tuning(va, vb).text
        )
        self._update_listen()
        self.n_overlays += 1

    def _note_clicked(self, i: int) -> None:
        notes = getattr(self, "_notes", [])
        if 0 <= i < len(notes):
            self.selected_note = notes[i]
            self.update_overlay()

    def _update_listen(self) -> None:
        n = self.selected_note
        if n is None:
            return
        i = self._notes.index(n)
        hz = float(self._targets.get(n, math.nan))
        self.listen_title.setText(f"Listen to {n}")
        self.listen_info.setText(
            f"A {fmt_cents(float(self._va[i]))} · B {fmt_cents(float(self._vb[i]))}"
            + (f" · target {hz:.1f} Hz" if math.isfinite(hz) else "")
        )
        self.play_tone.setEnabled(math.isfinite(hz))

    # -- audio ------------------------------------------------------------------------------
    def parts(self, what: str) -> list[Part]:
        pa, pb = self.project_for(self.a), self.project_for(self.b)
        n = self.selected_note
        out: list[Part] = []
        if what in ("a", "ab") and pa is not None and n:
            out.append((pa, n))
        if what in ("b", "ab") and pb is not None and n:
            out.append((pb, n))
        if what == "tone" and n:
            hz = float(getattr(self, "_targets", {}).get(n, math.nan))
            if math.isfinite(hz):
                out.append(("tone", hz))
        if what in ("scale_a", "scale_b"):
            p = pa if what == "scale_a" else pb
            if p is not None and p.instrument is not None:
                out += [(p, f.note) for f in p.instrument.fingerings.fingerings]
        return out

    def play(self, what: str, save: bool = False) -> None:
        parts = self.parts(what)
        if save:
            self.player.save(parts, self.duration.value())
        else:
            self.player.play(parts, self.duration.value(), label=self.selected_note or "")

    def wait(self, timeout_ms: int = 600_000) -> bool:
        """Block until the worker is idle (used on shutdown)."""
        return self._pool.waitForDone(timeout_ms)


__all__ = ["CURRENT", "ListenPage"]
