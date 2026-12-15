from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt

from resonant.cad import MeshReport
from resonant.gui.export_dialog import ExportDialog
from resonant.gui.model import history_path
from resonant.presets import whistle_project


def test_window_constructs(window):
    assert window.windowTitle().endswith("Resonant")
    assert set(window._docks) >= {"Targets", "Geometry", "Optimize", "Compare", "Audio"}


def test_preset_fills_tables(window):
    window.new_from_preset("whistle", "G")
    g = window.geometry_panel
    assert g.hole_table.rowCount() == 6
    assert g.bore_table.rowCount() == 1
    assert g.chart_table.rowCount() == 14
    assert g.chart_table.columnCount() == 2 + 6
    assert window.target_panel.tonic.currentText() == "G"
    assert window.target_panel.notes.text().startswith("G5")


def test_target_validation_error_inline(window):
    tp = window.target_panel
    tp.notes.setText("D5, banana")
    tp.mode_list.setChecked(True)
    tp.notes.editingFinished.emit()
    assert tp.error.text()
    assert "banana" in tp.error.text() or "note" in tp.error.text().lower()
    tp.notes.setText("D5, E5")
    tp.notes.editingFinished.emit()
    assert tp.error.text() == ""
    assert window.model.project.targets.notes == ["D5", "E5"]
    window.model.undo_stack.undo()
    assert window.model.project.targets.notes != ["D5", "E5"]


def test_edit_hole_recomputes_and_updates_plot(ready, qtbot):
    w = ready
    before_n = w.service.n_results
    before = list(w.plots.tuning_data[1])
    assert len(before) == 14 and w.plots.timing.text().startswith("computed in")
    table = w.geometry_panel.hole_table
    table.item(0, 2).setText("7.5")  # diameter of the first hole, mm
    assert w.model.instrument.holes[0].diameter == pytest.approx(7.5e-3)
    qtbot.waitUntil(lambda: w.service.n_results > before_n, timeout=60_000)
    after = w.plots.tuning_data[1]
    assert after != before
    assert not np.allclose(after, before)
    # undo restores the diameter and the table
    w.model.undo_stack.undo()
    assert table.item(0, 2).text() != "7.5"


def test_invalid_hole_edit_shows_error(window):
    t = window.geometry_panel.hole_table
    t.item(0, 1).setText("5000")  # beyond the bore
    assert window.geometry_panel.error.text()
    assert window.model.instrument.holes[0].position < 0.5


def test_fingering_click_cycles(window):
    g = window.geometry_panel
    first = window.model.instrument.fingerings.fingerings[0].pattern
    g._chart_clicked(0, 2)
    new = window.model.instrument.fingerings.fingerings[0].pattern
    assert new != first and new[0] == "o"
    g._chart_clicked(0, 2)
    assert window.model.instrument.fingerings.fingerings[0].pattern[0] == "h"
    g._chart_clicked(0, 2)
    assert window.model.instrument.fingerings.fingerings[0].pattern == first


def test_add_remove_hole_updates_chart(window):
    g = window.geometry_panel
    g.add_hole()
    inst = window.model.instrument
    assert inst.n_holes == 7
    assert all(f.n_holes == 7 for f in inst.fingerings.fingerings)
    g.hole_table.setCurrentCell(0, 0)
    g.remove_hole()
    assert window.model.instrument.n_holes == 6


def test_save_open_recent_and_history(window, tmp_path):
    p = tmp_path / "w.toml"
    window.compare_panel.name_edit.setText("first")
    window.compare_panel.take_snapshot()
    assert window._save_to(p)
    assert history_path(p).exists()
    assert str(p.resolve()) in window.recent_files()
    window.new_from_preset("whistle", "A")
    assert window.model.snapshots == []
    assert window.open_path(p)
    assert [s.name for s in window.model.snapshots] == ["first"]
    assert not window.model.dirty


def test_compare_overlay(ready, qtbot):
    w = ready
    cp = w.compare_panel
    cp.take_snapshot()
    w.geometry_panel.hole_table.item(2, 2).setText("4.0")
    cp.combo_a.setCurrentIndex(1)
    cp.combo_b.setCurrentIndex(0)
    before = cp.n_overlays
    cp.update_overlay()  # returns at once; the comparison is computed in a worker thread
    qtbot.waitUntil(lambda: cp.n_overlays > before, timeout=120_000)
    assert len(cp.overlay_data) == 2
    assert cp.overlay_data[0][1] != cp.overlay_data[1][1]
    cp.list.setCurrentRow(0)
    cp.restore_selected()


def test_export_dialog_writes_stl(window, tmp_path):
    pytest.importorskip("manifold3d")
    dlg = ExportDialog(window.model.instrument)
    dlg.format.setCurrentText("STL")
    dlg.material.setCurrentText("PLA")
    out = dlg.do_export(tmp_path)
    assert len(out) == 1 and out[0].suffix == ".stl" and out[0].stat().st_size > 1000
    assert "watertight" in dlg.report.toPlainText()
    assert isinstance(MeshReport, type)


def test_export_dialog_segmented(window, tmp_path):
    pytest.importorskip("manifold3d")
    dlg = ExportDialog(window.model.instrument)
    dlg.segment.setChecked(True)
    dlg.bed_x.setValue(190)
    dlg.bed_y.setValue(190)
    dlg.bed_z.setValue(190)
    out = dlg.do_export(tmp_path)
    assert len(out) >= 2


def test_bore_section_profile(window):
    prof = window.section.profile
    assert prof is not None and prof[1].max() == pytest.approx(6.25, rel=1e-3)


def test_view3d_lazy_and_disabled(window):
    assert not window.view3d.available or window.view3d.plotter is None
    assert window.view3d.plotter is None  # nothing is created until it is shown


# -- optimization ---------------------------------------------------------------------------
def test_optimize_stub_graceful(window, qtbot, monkeypatch):
    import resonant.optimize as opt

    def stub(*_a, **_k):
        raise NotImplementedError("optimizer not implemented yet (Phase 3)")

    monkeypatch.setattr(opt, "optimize", stub)
    op = window.optimize_panel
    op.start()
    qtbot.waitUntil(lambda: not op.running and "not available" in op.status.text(), timeout=10_000)
    assert op.start_btn.isEnabled()
    assert not op.accept_btn.isEnabled()


def _fake_optimize(n=5):
    def fake(project, settings=None, callback=None):
        from resonant.optimize import OptimizationResult

        hist = []
        for i in range(n):
            loss = 10.0 / (i + 1)
            hist.append(loss)
            if callback and callback(i, loss):
                break
        inst = project.instrument
        holes = [h.model_dump() for h in inst.holes]
        holes[0]["diameter"] *= 0.9
        from resonant.gui.model import rebuild_instrument

        return OptimizationResult(
            instrument=rebuild_instrument(inst, holes=holes),
            loss=hist[-1],
            pitch_errors_cents={"D5": 1.0},
            history=hist,
            info={"seen_frozen": list(settings.frozen), "max": settings.max_iterations},
        )

    return fake


def test_optimize_with_fake(window, qtbot, monkeypatch):
    import resonant.optimize as opt

    monkeypatch.setattr(opt, "optimize", _fake_optimize())
    op = window.optimize_panel
    op.set_frozen(["hole:*.position"])
    op.max_iter.setValue(7)
    d0 = window.model.instrument.holes[0].diameter
    got: list[tuple[int, float]] = []
    op.start()
    assert op.cancel_btn.isEnabled()
    qtbot.waitUntil(lambda: op.last_result is not None, timeout=10_000)
    qtbot.waitUntil(lambda: not op.running, timeout=10_000)
    assert op.losses == pytest.approx([10 / (i + 1) for i in range(5)])
    assert op.last_result.info == {"seen_frozen": ["hole:*.position"], "max": 7}
    assert window.model.project.optimizer.frozen == ["hole:*.position"]
    assert "final loss" in op.report.toPlainText()
    del got
    op.accept_result()
    assert window.model.instrument.holes[0].diameter == pytest.approx(0.9 * d0)
    window.model.undo_stack.undo()
    assert window.model.instrument.holes[0].diameter == pytest.approx(d0)


def test_optimize_cancel(window, qtbot, monkeypatch):
    import resonant.optimize as opt

    monkeypatch.setattr(opt, "optimize", _fake_optimize(n=100000))
    # make each iteration slow enough to cancel
    import time

    inner = opt.optimize

    def slow(project, settings=None, callback=None):
        def cb(i, loss):
            time.sleep(0.01)
            return callback(i, loss)

        return inner(project, settings, cb)

    monkeypatch.setattr(opt, "optimize", slow)
    op = window.optimize_panel
    op.start()
    qtbot.waitUntil(lambda: len(op.losses) > 3, timeout=10_000)
    op.cancel()
    qtbot.waitUntil(lambda: not op.running, timeout=10_000)
    assert op.last_result is not None
    n = len(op.losses)
    assert n < 100000
    op.resume()  # accepts the partial result, starts again with continuing iteration numbers
    qtbot.waitUntil(lambda: len(op.losses) > n + 3, timeout=10_000)
    assert op.iterations[n] > op.iterations[n - 1]
    op.cancel()
    qtbot.waitUntil(lambda: not op.running, timeout=10_000)


# -- audio ----------------------------------------------------------------------------------
def test_audio_unavailable_falls_back_to_wav(window, qtbot, monkeypatch, tmp_path):
    from resonant import synth

    monkeypatch.setattr(synth, "synthesize_note", lambda *a, **k: np.sin(np.linspace(0, 100, 4410)))

    def no_audio(*_a, **_k):
        raise synth.AudioUnavailableError("PortAudio missing")

    monkeypatch.setattr(synth, "play", no_audio)
    out = tmp_path / "n.wav"
    ap = window.audio_panel
    ap.path_provider = lambda: out
    ap.synthesize(play=True)
    qtbot.waitUntil(lambda: out.exists(), timeout=10_000)
    assert "unavailable" in ap.status.text().lower()


def test_audio_save_wav(window, qtbot, monkeypatch, tmp_path):
    from resonant import synth

    monkeypatch.setattr(synth, "synthesize_note", lambda *a, **k: np.zeros(4410))
    out = tmp_path / "s.wav"
    ap = window.audio_panel
    ap.path_provider = lambda: out
    ap.save_wav_dialog()
    qtbot.waitUntil(lambda: out.exists(), timeout=10_000)


def test_harmonicity_computed(ready):
    r = ready.plots.result
    assert r is not None
    assert r.harmonicity is not None, r.harmonicity_message
    assert all(v >= 0 for v in r.harmonicity.values())


def test_freeze_names_follow_optimizer_syntax():
    from resonant.gui.optimize_panel import freeze_names
    from resonant.optimize.parameterization import Parameterization

    proj = whistle_project()
    assert proj.instrument is not None
    names = freeze_names(proj.instrument)
    assert "hole:L1.diameter" in names
    settings = proj.optimizer.model_copy(update={"frozen": ["hole:L1.diameter", "bore.length"]})
    par = Parameterization(proj.instrument, proj.targets, settings)
    assert "hole:L1.diameter" not in par.names and "bore.length" not in par.names


def test_view3d_builds_mesh(window, qtbot, monkeypatch):
    pytest.importorskip("manifold3d")
    monkeypatch.setenv("RESONANT_GUI_3D", "1")
    from resonant.gui.view3d import View3D

    v = View3D()
    qtbot.addWidget(v)
    v.set_instrument(whistle_project().instrument)
    qtbot.waitUntil(lambda: v.mesh_updates >= 1 or not v.available, timeout=60_000)
    if v.plotter is None:
        pytest.skip(f"3D interactor unavailable offscreen: {v.status.text()}")
    v.close_plotter()
    assert Qt is not None


def test_compare_never_blocks_gui_thread(ready, qtbot):
    """Regression: an edit while the JAX lock is busy (live analysis, optimizer) used to freeze
    the window because the compare panel ran the forward model on the GUI thread."""
    import threading
    import time

    from resonant.gui.compute import JAX_LOCK

    w = ready
    cp = w.compare_panel
    cp.combo_a.setCurrentIndex(0)
    cp.combo_b.setCurrentIndex(0)
    release = threading.Event()
    held = threading.Event()

    def hog() -> None:
        with JAX_LOCK:
            held.set()
            release.wait(30)

    t = threading.Thread(target=hog)
    t.start()
    held.wait(5)
    try:
        w.geometry_panel.hole_table.item(1, 2).setText("5.5")
        before = cp.n_overlays
        t0 = time.perf_counter()
        cp.update_overlay()
        assert time.perf_counter() - t0 < 0.5
        assert cp.n_overlays == before  # still waiting for the lock, in the worker
    finally:
        release.set()
        t.join()
    qtbot.waitUntil(lambda: cp.n_overlays > before, timeout=120_000)
