"""Background synthesis and playback shared by the Design and Listen screens.

A *clip* is a list of parts played one after another: ``(project, note)`` synthesizes that note
of the project's instrument, ``("tone", hz)`` is a plain sine at ``hz`` (the target pitch).
Without PortAudio (or a system player) the sound is saved as a WAV instead.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtWidgets import QFileDialog

from resonant.project import Project

Part = tuple[Project, str] | tuple[str, float]
GAP_S = 0.25


def sine(hz: float, duration: float, rate: int) -> NDArray[np.float64]:
    t = np.arange(int(duration * rate)) / rate
    env = np.minimum(1.0, np.minimum(t / 0.02, (duration - t) / 0.05))
    return 0.4 * np.sin(2 * np.pi * hz * t) * np.clip(env, 0.0, 1.0)


def render_clip(parts: Sequence[Part], duration: float) -> NDArray[np.float64]:
    """Synthesize ``parts`` (with a short gap between them) into one signal."""
    from resonant import synth
    from resonant.gui.compute import JAX_LOCK

    rate = synth.DEFAULT_SAMPLE_RATE
    gap = np.zeros(int(GAP_S * rate))
    out: list[NDArray[np.float64]] = []
    for part in parts:
        if isinstance(part[0], str):
            sig = sine(float(part[1]), duration, rate)
        else:
            project, note = part
            assert isinstance(project, Project)
            assert isinstance(note, str)
            if project.instrument is None:
                raise ValueError("version has no instrument")
            with JAX_LOCK:
                sig = np.asarray(
                    synth.synthesize_note(
                        project.instrument, note, project.conditions, duration=duration
                    ),
                    dtype=float,
                )
        if out:
            out.append(gap)
        out.append(sig)
    return np.concatenate(out) if out else np.zeros(0)


class _Signals(QObject):
    done = Signal(object, bool, object)  # signal, played, path to save to (or None)
    failed = Signal(str)
    unavailable = Signal(str, object)
    finished = Signal()  # always last, whatever happened


class _Task(QRunnable):
    def __init__(
        self, parts: Sequence[Part], duration: float, play: bool, save_to: Path | None
    ) -> None:
        super().__init__()
        self.parts, self.duration, self.play = list(parts), duration, play
        self.save_to = save_to
        self.signals = _Signals()

    def run(self) -> None:
        try:
            self._run()
        finally:
            self.signals.finished.emit()

    def _run(self) -> None:
        from resonant import synth

        try:
            sig = render_clip(self.parts, self.duration)
        except Exception as exc:
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        if self.play:
            try:
                synth.play(sig, synth.DEFAULT_SAMPLE_RATE)
            except synth.AudioUnavailableError as exc:
                self.signals.unavailable.emit(str(exc), sig)
                return
            except Exception as exc:
                self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
                return
        self.signals.done.emit(sig, self.play, self.save_to)


class AudioPlayer(QObject):
    """Plays or saves clips in a worker thread; ``status`` reports what happened."""

    status = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        #: asks where to save a WAV (returns ``None`` to skip); tests replace it
        self.path_provider: Callable[[], Path | None] = self._ask_path
        self.last_signal: NDArray[np.float64] | None = None
        self.last_status = ""
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        #: tasks queued or running; each is kept until it reports back, so its signals
        #: object is not collected before it emits
        self._tasks: list[_Task] = []
        self.status.connect(self._remember)

    def _remember(self, s: str) -> None:
        self.last_status = s

    @staticmethod
    def _ask_path() -> Path | None:
        p, _ = QFileDialog.getSaveFileName(None, "Save WAV", "note.wav", "WAV (*.wav)")
        return Path(p) if p else None

    def play(self, parts: Sequence[Part], duration: float = 1.0, label: str = "") -> None:
        self._start(parts, duration, play=True, label=label)

    def save(self, parts: Sequence[Part], duration: float = 1.0, path: Path | None = None) -> None:
        path = path or self.path_provider()
        if path is None:
            return
        self._start(parts, duration, play=False, save_to=path)

    def _start(
        self,
        parts: Sequence[Part],
        duration: float,
        play: bool,
        save_to: Path | None = None,
        label: str = "",
    ) -> None:
        if not parts:
            self.status.emit("Nothing to play.")
            return
        self.status.emit(f"Synthesizing {label}..." if label else "Synthesizing...")
        task = _Task(parts, duration, play, save_to)
        # Connect bound methods only: PySide holds a lambda strongly, and a lambda that
        # captures the task makes a task -> signals -> lambda -> task cycle. Python's cycle
        # collector may then destroy the signals QObject on a worker thread, which can
        # deadlock with the GUI thread (Qt lock vs GIL).
        task.signals.done.connect(self._on_done)
        task.signals.failed.connect(self._on_failed)
        task.signals.unavailable.connect(self._on_unavailable)
        task.signals.finished.connect(self._task_finished)
        self._tasks.append(task)
        self._pool.start(task)

    def _task_finished(self) -> None:
        # one worker thread runs the tasks in the order they were started
        self._tasks.pop(0)

    def _on_failed(self, msg: str) -> None:
        self.status.emit(f"Synthesis failed: {msg}")

    def _write(self, sig: NDArray[np.float64], path: Path) -> None:
        from resonant import synth

        synth.render_wav(sig, synth.DEFAULT_SAMPLE_RATE, path)

    def _on_done(self, sig: NDArray[np.float64], played: bool, save_to: Path | None) -> None:
        self.last_signal = sig
        if save_to is not None:
            self._write(sig, save_to)
            self.status.emit(f"Saved {save_to}")
        else:
            self.status.emit("Played." if played else "Synthesized.")

    def _on_unavailable(self, msg: str, sig: NDArray[np.float64]) -> None:
        self.last_signal = sig
        self.status.emit(f"No audio device ({msg}); saving a WAV instead.")
        path = self.path_provider()
        if path is not None:
            self._write(sig, path)
            self.status.emit(f"No audio device; saved the sound to {path}")

    def wait(self) -> None:
        self._pool.waitForDone(60_000)
