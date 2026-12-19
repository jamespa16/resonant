"""The main window: a four-step flow (Goals, Design, Listen & compare, Print) plus Optimize.

The header shows the steps, whether the analysis is up to date, and the Optimize button. Each
step is one page of a stack; the model, undo stack and background analysis are shared.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from resonant.gui import style
from resonant.gui.audio import AudioPlayer
from resonant.gui.compute import AnalysisResult
from resonant.gui.design_page import DesignPage
from resonant.gui.goals_page import GoalsPage
from resonant.gui.listen_page import ListenPage
from resonant.gui.model import ProjectModel
from resonant.gui.optimize_page import OptimizePage
from resonant.gui.print_page import PrintPage
from resonant.gui.service import AnalysisService
from resonant.project import Project

MAX_RECENT = 8
FILTER = "Resonant projects (*.toml *.json)"
#: (key, label) of the workflow steps shown in the header
STEPS = (
    ("goals", "Goals"),
    ("design", "Design"),
    ("listen", "Listen && compare"),
    ("print", "Print"),
)


class MainWindow(QMainWindow):
    def __init__(
        self,
        project: Project | None = None,
        settings: QSettings | None = None,
        confirm_close: bool = True,
    ) -> None:
        super().__init__()
        from resonant.presets import whistle_project

        self.settings = settings or QSettings("resonant", "resonant-gui")
        self.confirm_close = confirm_close
        self.model = ProjectModel(project or whistle_project(), self)
        self.service = AnalysisService(parent=self)
        self.player = AudioPlayer(self)
        self.setStyleSheet(style.STYLESHEET)

        self.goals_page = GoalsPage(self.model)
        self.design_page = DesignPage(self.model)
        self.optimize_page = OptimizePage(self.model)
        self.listen_page = ListenPage(
            self.model, self.player, ready_check=lambda: self.service.warm
        )
        self.print_page = PrintPage(self.model, self.settings)
        # convenient handles on parts of the design page
        self.geometry_panel = self.design_page.geometry_panel
        self.section = self.design_page.section
        self.view3d = self.design_page.view3d

        self.pages: dict[str, QWidget] = {
            "goals": self.goals_page,
            "design": self.design_page,
            "optimize": self.optimize_page,
            "listen": self.listen_page,
            "print": self.print_page,
        }
        self.stack = QStackedWidget()
        for w in self.pages.values():
            self.stack.addWidget(w)

        central = QWidget()
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._build_header())
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self.path_label = QLabel()
        self.statusBar().addPermanentWidget(self.path_label)
        self._build_menus()

        self.goals_page.continue_requested.connect(lambda: self.go("design"))
        self.design_page.play_requested.connect(self._play_note)
        self.optimize_page.back_requested.connect(lambda: self.go("design"))
        self.optimize_page.compare_requested.connect(self._compare_snapshot)
        self.listen_page.back_requested.connect(lambda: self.go("design"))
        self.listen_page.continue_requested.connect(lambda: self.go("print"))
        self.print_page.back_requested.connect(lambda: self.go("listen"))
        self.player.status.connect(lambda s: self.statusBar().showMessage(s, 8000))

        self.model.changed.connect(self._on_changed)
        self.model.path_changed.connect(self._update_title)
        self.model.undo_stack.cleanChanged.connect(self._update_title)
        self._last_failed = False  # the newest analysis failed (kept until one succeeds)
        self.service.state_changed.connect(self._state_changed)
        self.service.result_ready.connect(self._result)
        self.service.failed.connect(self._failed)
        self._update_title()
        self._on_changed(immediate=True)
        self.go("design")
        self.resize(1440, 920)

    # -- construction -----------------------------------------------------------------------
    def _build_header(self) -> QWidget:
        h = QFrame()
        h.setObjectName("header")
        row = QHBoxLayout(h)
        row.setContentsMargins(18, 8, 18, 8)
        brand = style.label("Resonant")
        brand.setStyleSheet("font-weight: 700; font-size: 15px;")
        self.project_label = style.label("")
        self.project_label.setStyleSheet("font-weight: 600;")
        self.file_label = style.label("", "muted")
        row.addWidget(brand)
        row.addSpacing(10)
        row.addWidget(self.project_label)
        row.addWidget(self.file_label)
        row.addStretch(1)
        self.step_group = QButtonGroup(self)
        self.step_buttons: dict[str, QWidget] = {}
        for i, (key, text) in enumerate(STEPS):
            b = style.button(f"{i + 1}  {text}", "step")
            b.setCheckable(True)
            b.setToolTip(f"{text.replace('&&', '&')} (Ctrl+{i + 1})")
            b.clicked.connect(lambda _c=False, k=key: self.go(k))
            self.step_group.addButton(b)
            self.step_buttons[key] = b
            row.addWidget(b)
        row.addStretch(1)
        self.state_label = QLabel("")
        style.set_prop(self.state_label, "pill", "neutral")
        row.addWidget(self.state_label)
        self.optimize_btn = style.button("Optimize to goals", "primary")
        self.optimize_btn.clicked.connect(lambda: self.go("optimize"))
        row.addWidget(self.optimize_btn)
        return h

    def _build_menus(self) -> None:
        from resonant.presets import PRESETS

        mb = self.menuBar()
        fm = mb.addMenu("&File")
        new_menu = fm.addMenu("New from &preset")
        for name in sorted(PRESETS):
            a = new_menu.addAction(name)
            a.triggered.connect(lambda _c=False, n=name: self.new_from_preset(n))
        self.act_open = self._action(
            fm, "&Open...", QKeySequence.StandardKey.Open, self.open_dialog
        )
        self.recent_menu = fm.addMenu("Open &recent")
        self.act_save = self._action(fm, "&Save", QKeySequence.StandardKey.Save, self.save)
        self.act_save_as = self._action(
            fm, "Save &as...", QKeySequence.StandardKey.SaveAs, self.save_as
        )
        fm.addSeparator()
        self._action(fm, "&Export...", "Ctrl+E", self.export_dialog)
        fm.addSeparator()
        self._action(fm, "&Quit", QKeySequence.StandardKey.Quit, self.close)
        em = mb.addMenu("&Edit")
        self.act_undo = self.model.undo_stack.createUndoAction(self, "&Undo")
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.act_redo = self.model.undo_stack.createRedoAction(self, "&Redo")
        self.act_redo.setShortcut(QKeySequence.StandardKey.Redo)
        em.addAction(self.act_undo)
        em.addAction(self.act_redo)
        em.addSeparator()
        self._action(em, "Take &snapshot", "Ctrl+Shift+S", self.take_snapshot)
        gm = mb.addMenu("&Go")
        for i, (key, text) in enumerate(STEPS):
            self._action(gm, f"&{i + 1} {text}", f"Ctrl+{i + 1}", self._goer(key))
        gm.addSeparator()
        self._action(gm, "&Optimize to goals", "Ctrl+R", lambda: self.go("optimize"))
        self._refresh_recent()

    def _action(
        self,
        menu: QMenu,
        text: str,
        shortcut: QKeySequence.StandardKey | str,
        slot: Callable[[], object],
    ) -> QAction:
        a = QAction(text, self)
        a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(lambda _c=False: slot())
        menu.addAction(a)
        return a

    def _goer(self, step: str) -> Callable[[], None]:
        return lambda: self.go(step)

    # -- navigation -------------------------------------------------------------------------
    @property
    def current_step(self) -> str:
        w = self.stack.currentWidget()
        return next(k for k, p in self.pages.items() if p is w)

    def go(self, step: str) -> None:
        self.stack.setCurrentWidget(self.pages[step])
        nav = "design" if step == "optimize" else step
        b = self.step_buttons[nav]
        b.setChecked(True)  # type: ignore[attr-defined]
        self.optimize_btn.setVisible(step != "optimize")
        self.print_page.set_active(step == "print")
        self.listen_page.set_active(step == "listen")

    def take_snapshot(self) -> None:
        self.listen_page.take_snapshot()
        self.statusBar().showMessage(f'Saved snapshot "{self.model.snapshots[-1].name}"', 5000)

    def _compare_snapshot(self) -> None:
        n = len(self.model.snapshots)
        self.listen_page.set_ab(0, n)
        self.go("listen")

    def _play_note(self, note: str) -> None:
        self.player.play([(self.model.project, note)], 1.0, label=note)

    # -- model events -----------------------------------------------------------------------
    def _on_changed(self, immediate: bool = False) -> None:
        self.service.request(self.model.project, immediate=bool(immediate))
        self._update_title()

    def _state_changed(self, state: str) -> None:
        if state == "compiling":
            self.state_label.setText("Compiling (first run takes a while)...")
        elif state == "computing":
            self.state_label.setText("Computing...")
        elif self._last_failed:
            # the newest edit could not be analysed: the chart still shows an older design
            self.state_label.setText("Model failed")
            style.set_prop(self.state_label, "pill", "warn")
            return
        else:
            last = self.service.last
            self.state_label.setText(
                f"Up to date · {last.seconds:.1f} s" if last is not None else "Up to date"
            )
        style.set_prop(self.state_label, "pill", "ok" if state == "idle" else "neutral")

    def _result(self, r: AnalysisResult) -> None:
        self._last_failed = False
        self.design_page.set_result(r)
        if self.service.state == "idle":
            self._state_changed("idle")

    def _failed(self, msg: str) -> None:
        self._last_failed = True
        self.design_page.set_error(msg)
        self.state_label.setText("Model failed")
        style.set_prop(self.state_label, "pill", "warn")

    def _update_title(self, *_: object) -> None:
        name = self.model.path.name if self.model.path else "untitled"
        star = "*" if self.model.dirty else ""
        self.setWindowTitle(f"{self.model.project.metadata.name} [{name}{star}] - Resonant")
        self.project_label.setText(self.model.project.metadata.name)
        self.file_label.setText(f"{name}{star}")
        self.path_label.setText(str(self.model.path or ""))

    # -- files ------------------------------------------------------------------------------
    def new_from_preset(self, name: str = "whistle", key: str = "D") -> None:
        from resonant.presets import PRESETS

        self.model.reset(PRESETS[name](key, None))

    def open_path(self, path: str | Path) -> bool:
        p = Path(path)
        try:
            self.model.open(p)
        except Exception as exc:
            QMessageBox.warning(self, "Open failed", f"{p}: {exc}")
            return False
        self._add_recent(p)
        return True

    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open project", "", FILTER)
        if path:
            self.open_path(path)

    def save(self) -> bool:
        if self.model.path is None:
            return self.save_as()
        return self._save_to(self.model.path)

    def save_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(self, "Save project", "project.toml", FILTER)
        return bool(path) and self._save_to(Path(path))

    def _save_to(self, path: Path) -> bool:
        try:
            self.model.save(path)
        except Exception as exc:
            QMessageBox.warning(self, "Save failed", f"{path}: {exc}")
            return False
        self._add_recent(path)
        return True

    def recent_files(self) -> list[str]:
        v = self.settings.value("recent", [])
        if isinstance(v, str):
            return [v]
        return [str(x) for x in v] if isinstance(v, list) else []

    def _add_recent(self, path: Path) -> None:
        items = [str(path.resolve())] + [p for p in self.recent_files() if p != str(path.resolve())]
        self.settings.setValue("recent", items[:MAX_RECENT])
        self._refresh_recent()

    def _refresh_recent(self) -> None:
        self.recent_menu.clear()
        for p in self.recent_files():
            a = self.recent_menu.addAction(p)
            a.triggered.connect(lambda _c=False, q=p: self.open_path(q))
        self.recent_menu.setEnabled(bool(self.recent_files()))

    def export_dialog(self) -> None:
        """File › Export goes to the Print step, where the export lives."""
        if self.model.instrument is None:
            QMessageBox.information(self, "Export", "The project has no instrument.")
            return
        self.go("print")

    # -- shutdown ---------------------------------------------------------------------------
    def shutdown(self) -> None:
        self.optimize_page.wait()
        self.service.wait()
        self.player.wait()
        self.listen_page.wait()
        self.print_page.wait()
        self.view3d.wait()
        self.view3d.close_plotter()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.confirm_close and self.model.dirty:
            r = QMessageBox.question(
                self,
                "Unsaved changes",
                "Save changes before closing?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
            )
            if r == QMessageBox.StandardButton.Cancel or (
                r == QMessageBox.StandardButton.Save and not self.save()
            ):
                event.ignore()
                return
        self.shutdown()
        event.accept()


__all__ = ["STEPS", "MainWindow"]
