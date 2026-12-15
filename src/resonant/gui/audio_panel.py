"""Audio preview: synthesize a note, play it or save it as WAV."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from resonant.gui.model import ProjectModel
from resonant.project import Project


class _Signals(QObject):
    synthesized = Signal(object, bool)
    failed = Signal(str)
    audio_unavailable = Signal(str, object)


class _Task(QRunnable):
    def __init__(self, project: Project, note: str, duration: float, play: bool) -> None:
        super().__init__()
        self.project, self.note, self.duration, self.play = project, note, duration, play
        self.signals = _Signals()

    def run(self) -> None:
        from resonant import synth
        from resonant.gui.compute import JAX_LOCK

        try:
            assert self.project.instrument is not None
            with JAX_LOCK:
                sig = synth.synthesize_note(
                    self.project.instrument,
                    self.note,
                    self.project.conditions,
                    duration=self.duration,
                )
        except Exception as exc:
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        if self.play:
            try:
                synth.play(sig, synth.DEFAULT_SAMPLE_RATE)
            except synth.AudioUnavailableError as exc:
                self.signals.audio_unavailable.emit(str(exc), sig)
                return
            except Exception as exc:
                self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
                return
        self.signals.synthesized.emit(sig, self.play)


class AudioPanel(QWidget):
    """Play-note button plus 'save WAV'. Without PortAudio, playing falls back to a WAV file."""

    def __init__(self, model: ProjectModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        #: asks where to save when playback is unavailable (returns ``None`` to skip); tests inject
        self.path_provider: Callable[[], Path | None] = self._ask_path
        self.last_signal: NDArray[np.float64] | None = None
        self.note = QComboBox()
        self.duration = QDoubleSpinBox()
        self.duration.setRange(0.1, 10.0)
        self.duration.setValue(1.0)
        self.duration.setSuffix(" s")
        self.play_btn = QPushButton("Play note")
        self.save_btn = QPushButton("Save WAV...")
        self.status = QLabel("")
        self.status.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.note)
        row.addWidget(self.duration)
        row.addWidget(self.play_btn)
        row.addWidget(self.save_btn)
        lay = QVBoxLayout(self)
        lay.addLayout(row)
        lay.addWidget(self.status)
        lay.addStretch(1)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._tasks: list[_Task] = []
        self._pending_save: Path | None = None
        self.play_btn.clicked.connect(lambda: self.synthesize(play=True))
        self.save_btn.clicked.connect(self.save_wav_dialog)
        model.changed.connect(self._refresh_notes)
        self._refresh_notes()

    def _refresh_notes(self) -> None:
        inst = self.model.instrument
        notes = inst.fingerings.note_names if inst else []
        if notes == [self.note.itemText(i) for i in range(self.note.count())]:
            return
        cur = self.note.currentText()
        self.note.clear()
        self.note.addItems(notes)
        if cur in notes:
            self.note.setCurrentText(cur)

    @staticmethod
    def _ask_path() -> Path | None:
        p, _ = QFileDialog.getSaveFileName(None, "Save WAV", "note.wav", "WAV (*.wav)")
        return Path(p) if p else None

    def synthesize(self, play: bool, save_to: Path | None = None) -> None:
        if self.model.instrument is None or not self.note.currentText():
            self.status.setText("no note to play")
            return
        self._pending_save = save_to
        self.status.setText("synthesizing...")
        task = _Task(self.model.project, self.note.currentText(), self.duration.value(), play)
        task.signals.synthesized.connect(self._on_done)
        task.signals.failed.connect(lambda m: self.status.setText(f"synthesis failed: {m}"))
        task.signals.audio_unavailable.connect(self._on_unavailable)
        self._tasks = [task]
        self._pool.start(task)

    def save_wav_dialog(self) -> None:
        path = self.path_provider()
        if path is not None:
            self.synthesize(play=False, save_to=path)

    def _write(self, sig: NDArray[np.float64], path: Path) -> None:
        from resonant import synth

        synth.render_wav(sig, synth.DEFAULT_SAMPLE_RATE, path)
        self.status.setText(f"wrote {path}")

    def _on_done(self, sig: NDArray[np.float64], played: bool) -> None:
        self.last_signal = sig
        if self._pending_save is not None:
            self._write(sig, self._pending_save)
        else:
            self.status.setText("played" if played else "synthesized")

    def _on_unavailable(self, msg: str, sig: NDArray[np.float64]) -> None:
        self.last_signal = sig
        self.status.setText(f"Audio playback unavailable ({msg}). Saving a WAV instead.")
        path = self.path_provider()
        if path is not None:
            self._write(sig, path)
            self.status.setText(f"Audio playback unavailable; saved WAV to {path}")

    def wait(self) -> None:
        self._pool.waitForDone(60_000)
