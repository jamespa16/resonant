from __future__ import annotations

import gc
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("RESONANT_GUI_3D", "0")

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6.QtCore import QSettings

from resonant.gui.main_window import MainWindow


@pytest.fixture(autouse=True)
def _collect_on_main_thread():
    """Collect each test's garbage (its closed window) on the GUI thread.

    Left to the cyclic collector, a window's Qt objects can be destroyed on whichever thread
    happens to trigger a collection, such as the next test's JAX worker, which can deadlock
    with the GUI thread (a Qt lock against the GIL). This fixture is set up before qtbot, so
    its teardown runs after qtbot has closed and released the test's widgets.
    """
    yield
    gc.collect()


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    w = MainWindow(settings=settings, confirm_close=False)
    qtbot.addWidget(w)
    yield w
    w.shutdown()


@pytest.fixture
def ready(window, qtbot):
    """A window whose first (compiling) analysis has finished."""
    qtbot.waitUntil(lambda: window.service.n_results >= 1, timeout=400_000)
    return window
