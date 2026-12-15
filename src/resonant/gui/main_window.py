"""The main window: menus, dockable panels and wiring between the model and the views."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QTabWidget,
    QWidget,
)

from resonant.gui.audio_panel import AudioPanel
from resonant.gui.compare_panel import ComparePanel
from resonant.gui.export_dialog import ExportDialog
from resonant.gui.geometry_panel import GeometryPanel
from resonant.gui.model import ProjectModel
from resonant.gui.optimize_panel import OptimizePanel
from resonant.gui.plots import PlotsPanel
from resonant.gui.section import BoreSectionView
from resonant.gui.service import AnalysisService
from resonant.gui.target_panel import TargetPanel
from resonant.gui.view3d import View3D
from resonant.project import Project

MAX_RECENT = 8
FILTER = "Resonant projects (*.toml *.json)"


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

        self.target_panel = TargetPanel(self.model)
        self.geometry_panel = GeometryPanel(self.model)
        self.plots = PlotsPanel()
        self.section = BoreSectionView()
        self.view3d = View3D()
        self.optimize_panel = OptimizePanel(self.model)
        self.compare_panel = ComparePanel(self.model)
        self.audio_panel = AudioPanel(self.model)
        self.compare_panel.ready_check = lambda: self.service.warm

        self.setCentralWidget(self.plots)
        self._docks: dict[str, QDockWidget] = {}
        self._add_dock("Targets", self.target_panel, Qt.DockWidgetArea.LeftDockWidgetArea)
        self._add_dock("Geometry", self.geometry_panel, Qt.DockWidgetArea.LeftDockWidgetArea)
        views = QTabWidget()
        views.addTab(self.section, "Bore section")
        views.addTab(self.view3d, "3D")
        self.views = views
        self._add_dock("Views", views, Qt.DockWidgetArea.RightDockWidgetArea)
        self._add_dock("Optimize", self.optimize_panel, Qt.DockWidgetArea.RightDockWidgetArea)
        self._add_dock("Compare", self.compare_panel, Qt.DockWidgetArea.BottomDockWidgetArea)
        self._add_dock("Audio", self.audio_panel, Qt.DockWidgetArea.BottomDockWidgetArea)
        self.tabifyDockWidget(self._docks["Optimize"], self._docks["Compare"])
        self.tabifyDockWidget(self._docks["Compare"], self._docks["Audio"])
        self._docks["Optimize"].raise_()
        self.splitDockWidget(
            self._docks["Targets"], self._docks["Geometry"], Qt.Orientation.Vertical
        )
        self.resizeDocks(
            [self._docks["Targets"], self._docks["Geometry"]], [520, 400], Qt.Orientation.Vertical
        )

        self.path_label = QLabel()
        self.statusBar().addPermanentWidget(self.path_label)
        self._build_menus()

        self.model.changed.connect(self._on_changed)
        self.model.path_changed.connect(self._update_title)
        self.model.undo_stack.cleanChanged.connect(self._update_title)
        self.service.state_changed.connect(self.plots.set_state)
        self.service.result_ready.connect(self.plots.set_result)
        self.service.failed.connect(self.plots.set_error)
        self.views.currentChanged.connect(self._tab_changed)
        self._update_title()
        self._on_changed(immediate=True)
        self.resize(1700, 1000)

    # -- construction -----------------------------------------------------------------------
    def _add_dock(self, title: str, widget: QWidget, area: Qt.DockWidgetArea) -> None:
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        self.addDockWidget(area, dock)
        self._docks[title] = dock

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
        self._action(em, "Take &snapshot", "Ctrl+Shift+S", self.compare_panel.take_snapshot)
        vm = mb.addMenu("&View")
        for dock in self._docks.values():
            vm.addAction(dock.toggleViewAction())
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
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    # -- model events -----------------------------------------------------------------------
    def _on_changed(self, immediate: bool = False) -> None:
        inst = self.model.instrument
        self.section.set_instrument(inst)
        if self.views.currentWidget() is self.view3d:
            self.view3d.set_instrument(inst)
        self.service.request(self.model.project, immediate=bool(immediate))
        self._update_title()

    def _tab_changed(self, _i: int) -> None:
        if self.views.currentWidget() is self.view3d:
            self.view3d.set_instrument(self.model.instrument)

    def _update_title(self, *_: object) -> None:
        name = self.model.path.name if self.model.path else "untitled"
        star = "*" if self.model.dirty else ""
        self.setWindowTitle(f"{self.model.project.metadata.name} [{name}{star}] - Resonant")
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

    # -- dialogs ----------------------------------------------------------------------------
    def export_dialog(self) -> None:
        inst = self.model.instrument
        if inst is None:
            QMessageBox.information(self, "Export", "The project has no instrument.")
            return
        ExportDialog(inst, self).exec()

    # -- shutdown ---------------------------------------------------------------------------
    def shutdown(self) -> None:
        self.optimize_panel.wait()
        self.service.wait()
        self.audio_panel.wait()
        self.compare_panel.wait()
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
