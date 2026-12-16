"""Project state shared by all panels: the current project, undo stack and snapshots."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack

from resonant.geometry.instrument import Instrument
from resonant.project import Project, load
from resonant.project import save as save_project
from resonant.targets import TargetSpec


def rebuild_instrument(inst: Instrument, **changes: Any) -> Instrument:
    """Return a validated copy of ``inst`` with the given top-level fields replaced.

    Raises ``pydantic.ValidationError`` when the result is not a valid instrument.
    """
    data = inst.model_dump(mode="python")
    data.update(changes)
    return Instrument.model_validate(data)


def history_path(project_path: Path) -> Path:
    """Sidecar file holding the snapshot history of ``project_path``."""
    return project_path.with_name(project_path.name + ".history.json")


@dataclass
class Snapshot:
    """A named copy of a project's state (JSON-compatible dict)."""

    name: str
    time: str
    project: dict[str, Any]

    def to_project(self) -> Project:
        return Project.model_validate(self.project)


class _SetProject(QUndoCommand):
    def __init__(
        self, model: ProjectModel, old: Project, new: Project, text: str, merge_id: int
    ) -> None:
        super().__init__(text)
        self._model = model
        self._old = old
        self._new = new
        self._merge_id = merge_id

    def id(self) -> int:
        return self._merge_id

    def mergeWith(self, other: QUndoCommand) -> bool:
        if self._merge_id < 0 or not isinstance(other, _SetProject):
            return False
        self._new = other._new
        return True

    def redo(self) -> None:
        self._model._set(self._new)

    def undo(self) -> None:
        self._model._set(self._old)


class ProjectModel(QObject):
    """The project being edited. All edits go through :meth:`apply` so they are undoable."""

    changed = Signal()
    path_changed = Signal()
    snapshots_changed = Signal()
    #: optimizer settings changed (Free / Locked switches); not an undo step
    optimizer_changed = Signal()

    def __init__(self, project: Project, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._project = project
        self.path: Path | None = None
        self.undo_stack = QUndoStack(self)
        self.snapshots: list[Snapshot] = []

    # -- access -------------------------------------------------------------------------
    @property
    def project(self) -> Project:
        return self._project

    @property
    def instrument(self) -> Instrument | None:
        return self._project.instrument

    @property
    def dirty(self) -> bool:
        try:
            return not self.undo_stack.isClean()
        except RuntimeError:  # C++ object already deleted during shutdown
            return False

    # -- editing ------------------------------------------------------------------------
    def _set(self, project: Project) -> None:
        opt_changed = project.optimizer != self._project.optimizer
        self._project = project
        self.changed.emit()
        if opt_changed:
            self.optimizer_changed.emit()

    def apply(self, new: Project, text: str, merge_id: int = -1) -> None:
        """Replace the project with ``new`` as one undoable step."""
        self.undo_stack.push(_SetProject(self, self._project, new, text, merge_id))

    def set_instrument(self, inst: Instrument, text: str, merge_id: int = -1) -> None:
        self.apply(self._project.model_copy(update={"instrument": inst}), text, merge_id)

    def set_targets(self, targets: TargetSpec, text: str, merge_id: int = -1) -> None:
        self.apply(self._project.model_copy(update={"targets": targets}), text, merge_id)

    def set_optimizer_quiet(self, settings: Any) -> None:
        """Store optimizer settings without an undo step (they are run configuration)."""
        if settings == self._project.optimizer:
            return
        self._project = self._project.model_copy(update={"optimizer": settings})
        self.optimizer_changed.emit()

    def set_frozen(self, frozen: list[str]) -> None:
        """Replace the optimizer's frozen parameter patterns (quietly, see above)."""
        self.set_optimizer_quiet(self._project.optimizer.model_copy(update={"frozen": frozen}))

    # -- files --------------------------------------------------------------------------
    def reset(self, project: Project, path: Path | None = None) -> None:
        """Load ``project`` as a fresh document (clears undo history and snapshots)."""
        self.undo_stack.clear()
        self.undo_stack.setClean()
        self.path = path
        self.snapshots = []
        if path is not None:
            self.snapshots = self._read_history(path)
        self._set(project)
        self.path_changed.emit()
        self.snapshots_changed.emit()

    def open(self, path: Path) -> None:
        self.reset(load(path), path)

    def save(self, path: Path | None = None) -> Path:
        target = path or self.path
        if target is None:
            raise ValueError("no file name; use save as")
        save_project(self._project, target)
        self.path = target
        if self.snapshots:
            self._write_history(target)
        self.undo_stack.setClean()
        self.path_changed.emit()
        return target

    # -- history ------------------------------------------------------------------------
    def take_snapshot(self, name: str = "", project: Project | None = None) -> Snapshot:
        """Save ``project`` (default: the current design) as a named version."""
        n = len(self.snapshots) + 1
        snap = Snapshot(
            name=name or f"snapshot {n}",
            time=datetime.now(UTC).replace(microsecond=0).isoformat(),
            project=(project or self._project).to_dict(),
        )
        self.snapshots.append(snap)
        self.snapshots_changed.emit()
        return snap

    def delete_snapshot(self, index: int) -> None:
        del self.snapshots[index]
        self.snapshots_changed.emit()

    def restore_snapshot(self, index: int) -> None:
        self.apply(self.snapshots[index].to_project(), f"Restore {self.snapshots[index].name}")

    def _write_history(self, project_path: Path) -> None:
        data = {"history": [vars(s) for s in self.snapshots]}
        history_path(project_path).write_text(json.dumps(data, indent=1), encoding="utf-8")

    @staticmethod
    def _read_history(project_path: Path) -> list[Snapshot]:
        p = history_path(project_path)
        if not p.exists():
            return []
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            return [Snapshot(**s) for s in raw.get("history", [])]
        except (OSError, ValueError, TypeError):
            return []
