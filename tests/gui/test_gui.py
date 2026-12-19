from __future__ import annotations

import math

import numpy as np
import pytest

from resonant.gui.compute import AnalysisResult
from resonant.gui.model import history_path
from resonant.presets import whistle_project


def _fake_result(cents: list[float], notes: list[str] | None = None) -> AnalysisResult:
    inst = whistle_project().instrument
    assert inst is not None
    notes = notes or [f.note for f in inst.fingerings.fingerings][: len(cents)]
    target = np.full(len(cents), 600.0)
    c = np.asarray(cents, dtype=float)
    return AnalysisResult(
        notes=notes,
        patterns=["xxx|xxx"] * len(notes),
        freqs=np.geomspace(50, 5000, 20),
        z_mag=np.ones((len(notes), 20)),
        predicted=target * 2 ** (c / 1200),
        target=target,
        cents=c,
        tolerance=np.full(len(notes), 5.0),
    )


# -- window and navigation ------------------------------------------------------------------
def test_window_constructs_on_design_step(window):
    assert window.windowTitle().endswith("Resonant")
    assert window.current_step == "design"
    for step in ("goals", "listen", "print", "optimize", "design"):
        window.go(step)
        assert window.current_step == step
    window.go("optimize")
    assert window.step_buttons["design"].isChecked()  # optimize belongs to the design step
    assert not window.optimize_btn.isVisible()


def test_export_menu_goes_to_print(window):
    window.export_dialog()
    assert window.current_step == "print"


# -- design ---------------------------------------------------------------------------------
def test_design_headline_and_nan_note(window):
    """A note without a predicted pitch is not in tune, is named, and gets no 0-cent bar."""
    d = window.design_page
    r = _fake_result([27, -2, math.nan, 3])
    d.set_result(r)
    assert d.headline.text() == "2 of 4 notes within ±5¢"
    assert "F#5 has no predicted pitch" in d.detail.text()
    assert "worst D5 +27¢ (sharp)" in d.detail.text()
    assert d.selected_note == "D5"  # the worst note is inspected first
    assert math.isnan(d.chart.data[0][1][2])
    d.select_note("E5")
    assert d.ins_note.text() == "E5"
    assert "in tune" in d.ins_pill.text()
    assert d.ins_vals["Tolerance"].text() == "±5¢"
    d.select_note("F#5")
    assert d.ins_pill.text() == "no pitch found"
    assert d.ins_vals["Predicted"].text() == "none found"


def test_draw_tuning_keeps_nan(qtbot):
    from resonant.gui.plots import draw_tuning, tuning_plot

    p = tuning_plot()
    qtbot.addWidget(p)
    out = draw_tuning(p, ["A", "B"], [("x", np.array([3.0, np.nan]), "#000")], np.array([5, 5]))
    assert out[0][1][0] == 3.0
    assert math.isnan(out[0][1][1])
    from pyqtgraph import BarGraphItem

    bars = [i for i in p.getPlotItem().items if isinstance(i, BarGraphItem)]
    heights = [list(b.opts["height"]) for b in bars if b.opts.get("brushes")]
    assert heights == [[3.0]]  # no zero-height bar for the NaN note


def test_strip_shows_hand_span_warning(window):
    d = window.design_page
    d.set_result(_fake_result([0.0] * 14))
    assert d.hand_warning.isVisibleTo(d)
    assert "R2 to R3 is 28 mm, 3 mm over the 25 mm medium-hand limit" in d.hand_warning.text()
    spans = {(s.a, s.b): s for s in d.strip.spans}
    assert spans[(4, 5)].too_wide
    assert not spans[(0, 1)].too_wide


def test_strip_drag_moves_hole_one_undo_step(window):
    d = window.design_page
    d.strip.hole_moved.emit(5, 0.218)
    assert window.model.instrument.holes[5].position == pytest.approx(0.218)
    assert d.hole_editor.isVisibleTo(d)
    assert d.hole_pos.value() == pytest.approx(218.0)
    d.hole_dia.setValue(6.4)
    assert window.model.instrument.holes[5].diameter == pytest.approx(6.4e-3)
    window.model.undo_stack.undo()
    window.model.undo_stack.undo()
    assert window.model.instrument.holes[5].position == pytest.approx(0.222)
    # after the drag (222 -> 218) R2-R3 fits; the check follows the model
    d.strip.hole_moved.emit(5, 0.218)
    assert not d.hand_warning.isVisibleTo(d)


def test_lock_chips_share_state_with_optimize(window):
    d, op = window.design_page, window.optimize_page
    d.lock_buttons["dia"].setChecked(True)
    assert "bore.radius" in window.model.project.optimizer.frozen
    assert op.switches["dia"].isChecked()
    assert op.switches["dia"].text() == "Locked"
    op.switches["dia"].setChecked(False)
    assert "bore.radius" not in window.model.project.optimizer.frozen
    assert not d.lock_buttons["dia"].isChecked()
    assert "Free" in d.lock_buttons["dia"].text()


def test_edit_hole_recomputes_and_updates_design(ready, qtbot):
    w = ready
    before_n = w.service.n_results
    before = list(w.design_page.tuning_data[1])
    assert len(before) == 14
    assert " of 14 notes within ±5¢" in w.design_page.headline.text()
    assert "Up to date" in w.state_label.text()
    table = w.geometry_panel.hole_table
    table.item(0, 2).setText("7.5")  # diameter of the first hole, mm
    assert w.model.instrument.holes[0].diameter == pytest.approx(7.5e-3)
    qtbot.waitUntil(lambda: w.service.n_results > before_n, timeout=60_000)
    after = w.design_page.tuning_data[1]
    assert not np.allclose(after, before)
    w.model.undo_stack.undo()
    assert table.item(0, 2).text() != "7.5"


# -- geometry tables (now under Design › tables) ----------------------------------------------
def test_preset_fills_tables_and_goals(window):
    window.new_from_preset("whistle", "G")
    g = window.geometry_panel
    assert g.hole_table.rowCount() == 6
    assert g.bore_table.rowCount() == 1
    assert g.chart_table.rowCount() == 14
    assert g.chart_table.columnCount() == 2 + 6
    gp = window.goals_page
    assert gp.keys.current() == "G"
    assert gp.note_count.text().startswith("14 notes, G5")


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
    assert new != first
    assert new[0] == "o"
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


def test_bore_section_profile(window):
    prof = window.section.profile
    assert prof is not None
    assert prof[1].max() == pytest.approx(6.25, rel=1e-3)


def test_view3d_lazy_and_disabled(window):
    assert window.view3d.plotter is None  # nothing is created until it is shown


# -- goals ----------------------------------------------------------------------------------
def test_goals_keyboard_toggles_notes(window):
    gp = window.goals_page
    from resonant.pitch import note_to_midi

    gp.keyboard.toggled.emit(note_to_midi("C#7"))
    notes = window.model.project.targets.notes
    assert "C#7" not in notes
    assert len(notes) == 13
    gp.keyboard.toggled.emit(note_to_midi("C6"))
    notes = window.model.project.targets.notes
    assert "C6" in notes
    assert notes == sorted(notes, key=note_to_midi)
    assert "No fingering yet for C6" in gp.notes_hint.text()
    window.model.undo_stack.undo()
    window.model.undo_stack.undo()
    assert window.model.project.targets.notes == whistle_project().targets.notes


def test_goals_chromatic_and_chart_notes(window):
    gp = window.goals_page
    gp._notes_chromatic()
    assert len(window.model.project.targets.notes) == 24  # D5..C#7
    gp._notes_from_chart()
    assert window.model.project.targets.notes == whistle_project().targets.notes


def test_goals_per_note_tolerance_and_errors(window):
    gp = window.goals_page
    gp.adv_btn.setChecked(True)
    gp.note_tols.setText("C#7 ±10, D5 8")
    gp.note_tols.editingFinished.emit()
    assert window.model.project.targets.note_tolerances == {"C#7": 10.0, "D5": 8.0}
    gp.note_tols.setText("banana")
    gp.note_tols.editingFinished.emit()
    assert "write it like" in gp.error.text()
    assert window.model.project.targets.note_tolerances == {"C#7": 10.0, "D5": 8.0}


def test_goals_key_change_rebuilds_preset_undoably(window):
    gp = window.goals_page
    length = window.model.instrument.bore.length
    window.model.set_frozen(["bore.radius"])
    gp.hands.buttons["large"].click()
    gp._key_picked("G")
    p = window.model.project
    assert p.targets.tonic == "G"
    assert p.targets.notes[0] == "G5"
    assert p.instrument.bore.length < length  # G whistle is shorter
    assert p.targets.ergonomics.hand_size == "large"  # goals carried over
    assert p.optimizer.frozen == ["bore.radius"]
    window.model.undo_stack.undo()
    assert window.model.project.targets.tonic == "D"


def test_goals_hand_size_updates_limits_and_check(window):
    gp = window.goals_page
    assert "28 mm, 3 mm over" in gp.hand_check.text()
    gp.hands.buttons["large"].click()
    assert window.model.project.targets.ergonomics.hand_size == "large"
    assert gp.limit_vals[0].text() == "≤ 29 mm"
    assert "R1 and R2 rims are 6.3 mm apart" in gp.hand_check.text()
    gp.hands.buttons["small"].click()
    assert gp.limit_vals[3].text() == "≥ 4 mm"


# -- snapshots, compare and listen ------------------------------------------------------------
def test_save_open_recent_and_history(window, tmp_path):
    p = tmp_path / "w.toml"
    window.listen_page.name_edit.setText("first")
    window.listen_page.take_snapshot()
    assert window._save_to(p)
    assert history_path(p).exists()
    assert str(p.resolve()) in window.recent_files()
    window.new_from_preset("whistle", "A")
    assert window.model.snapshots == []
    assert window.open_path(p)
    assert [s.name for s in window.model.snapshots] == ["first"]
    assert not window.model.dirty
    assert window.listen_page.cards[1].name.text() == "first"


def test_compare_overlay(ready, qtbot):
    w = ready
    lp = w.listen_page
    w.go("listen")
    lp.take_snapshot()
    w.geometry_panel.hole_table.item(2, 2).setText("4.0")
    lp.set_ab(1, 0)
    before = lp.n_overlays
    lp.update_overlay()  # returns at once; the comparison is computed in a worker thread
    qtbot.waitUntil(lambda: lp.n_overlays > before, timeout=120_000)
    assert len(lp.overlay_data) == 2
    assert lp.overlay_data[0][1] != lp.overlay_data[1][1]
    assert lp.vs_title.text() == "snapshot 1 vs Current design"
    assert "in tune · RMS" in lp.cards[0].stats.text()
    assert "B is better" in lp.info.text() or "worse" in lp.info.text()
    lp._note_clicked(3)
    assert lp.listen_title.text() == "Listen to G5"
    assert "target 784.0 Hz" in lp.listen_info.text()
    lp.restore(1)


def test_listen_parts(window):
    lp = window.listen_page
    window.model.take_snapshot("old")
    lp.set_ab(1, 0)
    lp.selected_note = "E5"
    lp._targets = {"E5": 659.26}
    ab = lp.parts("ab")
    assert [n for _p, n in ab] == ["E5", "E5"]
    assert ab[1][0] is window.model.project
    assert lp.parts("tone") == [("tone", 659.26)]
    assert len(lp.parts("scale_a")) == 14


def test_audio_unavailable_falls_back_to_wav(window, qtbot, monkeypatch, tmp_path):
    from resonant import synth

    monkeypatch.setattr(synth, "synthesize_note", lambda *a, **k: np.sin(np.linspace(0, 100, 4410)))

    def no_audio(*_a, **_k):
        raise synth.AudioUnavailableError("PortAudio missing")

    monkeypatch.setattr(synth, "play", no_audio)
    out = tmp_path / "n.wav"
    window.player.path_provider = lambda: out
    window.design_page.selected_note = "E5"
    window.design_page.play_btn.click()
    qtbot.waitUntil(lambda: out.exists(), timeout=10_000)
    assert "no audio device" in window.player.last_status.lower()


def test_audio_save_wav_a_then_b_and_tone(window, qtbot, monkeypatch, tmp_path):
    from resonant import synth

    monkeypatch.setattr(synth, "synthesize_note", lambda *a, **k: np.zeros(4410))
    out = tmp_path / "s.wav"
    window.player.path_provider = lambda: out
    window.player.save([(window.model.project, "D5"), ("tone", 440.0)], duration=0.1)
    qtbot.waitUntil(lambda: out.exists(), timeout=10_000)
    sig = window.player.last_signal
    assert sig is not None
    assert len(sig) == 4410 + int(0.25 * 44100) + int(0.1 * 44100)


# -- print ----------------------------------------------------------------------------------
def test_print_plan_checks_and_holes(window):
    pp = window.print_page
    assert pp.pieces_title.text() == "Prints as 2 pieces, standing up"
    assert "294 mm" in pp.pieces_text.text()
    titles = [c.title for c in pp.checks]
    assert "Walls are thick enough" in titles
    assert "Pieces fit the bed" in titles
    assert any("R1 and R2" in c.detail for c in pp.checks)
    assert pp.hole_table.item(0, 1).text() == "6.50"
    assert pp.hole_table.item(0, 3).text() == "+0.25"  # PLA: 0.15 + 0.015 * 6.5
    pp.materials.buttons["RESIN"].click()
    assert pp.hole_table.item(0, 3).text() == "+0.08"
    assert "Resin damps sound 1.05×" in pp.loss_note.text()
    pp.bed_spins[2].setValue(320)
    assert pp.pieces_title.text() == "Prints in one piece, standing up"
    assert window.settings.value("printer/z") in (320, 320.0, "320", "320.0")


def test_print_export_split_stl_and_pdf(window, qtbot, tmp_path):
    pytest.importorskip("manifold3d")
    pp = window.print_page
    pp.formats.buttons["stl"].click()
    out = pp.do_export(tmp_path)
    assert [p.name for p in out] == ["D_whistle_part1.stl", "D_whistle_part2.stl"]
    assert all(p.stat().st_size > 1000 for p in out)
    assert "watertight" in pp.export_report.text()
    pytest.importorskip("matplotlib")
    pp.formats.buttons["pdf"].click()
    assert pp.export_btn.text() == "Export PDF drawing"
    out = pp.do_export(tmp_path)
    assert out[0].suffix == ".pdf"


def test_print_mesh_check_runs_when_shown(window, qtbot):
    pytest.importorskip("manifold3d")
    window.go("print")
    qtbot.waitUntil(lambda: window.print_page.mesh_checks_done >= 1, timeout=120_000)
    last = window.print_page.all_checks[-1]
    assert last.title == "Watertight and one body each"
    assert last.state == "ok", last.detail


# -- optimization ---------------------------------------------------------------------------
def test_optimize_stub_graceful(window, qtbot, monkeypatch):
    import resonant.optimize as opt

    def stub(*_a, **_k):
        raise NotImplementedError("optimizer not implemented yet (Phase 3)")

    monkeypatch.setattr(opt, "optimize", stub)
    op = window.optimize_page
    op.start()
    qtbot.waitUntil(lambda: not op.running and "not available" in op.status.text(), timeout=10_000)
    assert op.start_btn.isEnabled()
    assert not op.apply_btn.isVisibleTo(op)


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


def _run(op, qtbot):
    op.start()
    qtbot.waitUntil(lambda: op.last_result is not None, timeout=10_000)
    qtbot.waitUntil(lambda: not op.running, timeout=10_000)


def test_optimize_review_then_apply(window, qtbot, monkeypatch):
    import resonant.optimize as opt

    monkeypatch.setattr(opt, "optimize", _fake_optimize())
    op = window.optimize_page
    op.switches["pos"].setChecked(True)
    op.max_iter.setValue(7)
    d0 = window.model.instrument.holes[0].diameter
    _run(op, qtbot)
    assert op.losses == pytest.approx([10 / (i + 1) for i in range(5)])
    assert op.last_result.info == {"seen_frozen": ["hole:*.position"], "max": 7}
    assert window.model.project.optimizer.frozen == ["hole:*.position"]
    # nothing is applied until the user says so
    assert window.model.instrument.holes[0].diameter == pytest.approx(d0)
    assert op.headline.text() == "Result ready to review"
    assert op.apply_btn.isVisibleTo(op)
    rows = [op.geo_table.item(i, 0).text() for i in range(op.geo_table.rowCount())]
    assert rows == ["L1 Ø"]
    assert op.geo_table.item(0, 1).text() == "6.5"
    assert op.geo_table.item(0, 2).text() == "5.9"
    op.apply()
    assert window.model.instrument.holes[0].diameter == pytest.approx(0.9 * d0)
    assert op.headline.text() == "Applied to the design"
    window.model.undo_stack.undo()
    assert window.model.instrument.holes[0].diameter == pytest.approx(d0)


def test_optimize_discard_and_snapshot(window, qtbot, monkeypatch):
    import resonant.optimize as opt

    monkeypatch.setattr(opt, "optimize", _fake_optimize())
    op = window.optimize_page
    d0 = window.model.instrument.holes[0].diameter
    _run(op, qtbot)
    op.discard()
    assert op.last_result is None
    assert window.model.instrument.holes[0].diameter == pytest.approx(d0)
    assert op.headline.text() == "Result discarded"
    _run(op, qtbot)
    op.save_snapshot()
    assert [s.name for s in window.model.snapshots] == ["optimized 1"]
    snap = window.model.snapshots[0].to_project()
    assert snap.instrument.holes[0].diameter == pytest.approx(0.9 * d0)
    assert window.model.instrument.holes[0].diameter == pytest.approx(d0)
    assert op.compare_btn.isVisibleTo(op)
    op.compare_btn.click()
    assert window.current_step == "listen"
    assert (window.listen_page.a, window.listen_page.b) == (0, 1)


def test_optimize_cancel_and_run_again(window, qtbot, monkeypatch):
    import time

    import resonant.optimize as opt

    inner = _fake_optimize(n=100000)

    def slow(project, settings=None, callback=None):
        def cb(i, loss):
            time.sleep(0.01)
            return callback(i, loss)

        return inner(project, settings, cb)

    monkeypatch.setattr(opt, "optimize", slow)
    op = window.optimize_page
    d0 = window.model.instrument.holes[0].diameter
    op.start()
    qtbot.waitUntil(lambda: len(op.losses) > 3, timeout=10_000)
    op.cancel()
    qtbot.waitUntil(lambda: not op.running, timeout=10_000)
    assert op.last_result is not None
    n = len(op.losses)
    op.run_again()  # continues from the result without applying it
    assert window.model.instrument.holes[0].diameter == pytest.approx(d0)
    qtbot.waitUntil(lambda: len(op.losses) > n + 3, timeout=10_000)
    assert op.iterations[n] > op.iterations[n - 1]
    op.cancel()
    qtbot.waitUntil(lambda: not op.running and op.last_result is not None, timeout=10_000)
    # the second run started from the first result: L1 shrank twice
    assert op.last_result.instrument.holes[0].diameter == pytest.approx(0.81 * d0)


def test_freeze_names_follow_optimizer_syntax():
    from resonant.gui.optimize_page import freeze_names
    from resonant.optimize.parameterization import Parameterization

    proj = whistle_project()
    assert proj.instrument is not None
    names = freeze_names(proj.instrument)
    assert "hole:L1.diameter" in names
    settings = proj.optimizer.model_copy(update={"frozen": ["hole:L1.diameter", "bore.length"]})
    par = Parameterization(proj.instrument, proj.targets, settings)
    assert "hole:L1.diameter" not in par.names
    assert "bore.length" not in par.names


def test_harmonicity_computed(ready):
    r = ready.service.last
    assert r is not None
    assert r.harmonicity is not None, r.harmonicity_message
    assert all(v >= 0 for v in r.harmonicity.values())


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


def test_compare_never_blocks_gui_thread(ready, qtbot):
    """Regression: an edit while the JAX lock is busy (live analysis, optimizer) used to freeze
    the window because the compare view ran the forward model on the GUI thread."""
    import threading
    import time

    from resonant.gui.compute import JAX_LOCK

    w = ready
    lp = w.listen_page
    w.go("listen")
    lp.set_ab(0, 0)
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
        before = lp.n_overlays
        t0 = time.perf_counter()
        lp.update_overlay()
        assert time.perf_counter() - t0 < 0.5
        assert lp.n_overlays == before  # still waiting for the lock, in the worker
    finally:
        release.set()
        t.join()
    qtbot.waitUntil(lambda: lp.n_overlays > before, timeout=120_000)


def test_optimize_voicing_and_flare_options(window):
    op = window.optimize_page
    o = window.model.project.optimizer
    assert op.voice_fipple.isChecked() == o.voice_fipple
    assert not op.voice_fipple.isHidden()  # the D whistle has a fipple
    op.bore_flare.setChecked(True)
    op.voice_fipple.setChecked(False)
    o = window.model.project.optimizer
    assert o.bore_flare and not o.voice_fipple
    assert op.settings().bore_flare


# -- review fixes ---------------------------------------------------------------------------
def test_goals_key_change_keeps_project_settings(window):
    from resonant.gui.goals_page import rekey

    p = window.model.project
    p = p.model_copy(
        update={
            "conditions": p.conditions.model_copy(update={"temperature_celsius": 30.0}),
            "calibration": "my-profile",
            "metadata": p.metadata.model_copy(update={"author": "someone"}),
        }
    )
    c = rekey(p, "C")
    assert c.targets.tonic == "C"
    assert c.conditions.temperature_celsius == 30.0
    assert c.calibration == "my-profile"
    assert c.metadata.author == "someone"
    assert c.metadata.name == "C whistle"  # still named after the preset: follows the key
    named = rekey(
        p.model_copy(update={"metadata": p.metadata.model_copy(update={"name": "Mine"})}), "C"
    )
    assert named.metadata.name == "Mine"


def test_goals_edit_keeps_unrounded_reference(window):
    g = window.goals_page
    t = window.model.project.targets
    window.model.set_targets(t.model_copy(update={"reference_pitch": 415.2547}), "ref")
    g.hands.buttons["large"].click()
    t = window.model.project.targets
    assert t.ergonomics.hand_size == "large"
    assert t.reference_pitch == 415.2547


def test_audio_overlapping_save_and_play(window, qtbot, monkeypatch, tmp_path):
    import time

    from resonant import synth

    def slow_note(*_a, **_k):
        time.sleep(0.3)
        return np.zeros(4410)

    monkeypatch.setattr(synth, "synthesize_note", slow_note)
    monkeypatch.setattr(synth, "play", lambda *a, **k: None)
    saved = tmp_path / "saved.wav"
    window.player.save([(window.model.project, "D5")], duration=0.1, path=saved)
    window.player.play([("tone", 440.0)], duration=0.1)
    window.player.wait()
    qtbot.waitUntil(lambda: window.player.last_status == "Played.", timeout=10_000)
    assert saved.exists()
    assert not window.player._tasks


def test_print_export_refuses_body_that_does_not_fit(window, tmp_path):
    pp = window.print_page
    pp.s.bed = (15.0, 15.0, 15.0)
    pp.s.fmt = "stl"
    with pytest.raises(ValueError, match="cannot fit"):
        pp.do_export(tmp_path)
    assert not list(tmp_path.iterdir())


def test_listen_page_idle_while_hidden(window):
    lp = window.listen_page
    assert not lp.active
    n = lp.n_overlays
    window.model.take_snapshot("x")
    lp.update_overlay()
    assert lp.n_overlays == n and not lp._running and not lp._timer.isActive()


def test_optimize_failed_continuation_keeps_result(window, qtbot, monkeypatch):
    import resonant.optimize as opt

    monkeypatch.setattr(opt, "optimize", _fake_optimize())
    op = window.optimize_page
    _run(op, qtbot)
    first = op.last_result

    def boom(*_a, **_k):
        raise FloatingPointError("loss is NaN")

    monkeypatch.setattr(opt, "optimize", boom)
    op.run_again()
    qtbot.waitUntil(lambda: not op.running and op.outcome != "running", timeout=10_000)
    assert op.last_result is first
    assert op.outcome == "pending"
    assert "previous result" in op.status.text()
    assert op.apply_btn.isVisibleTo(op)


def test_optimize_ignores_review_of_an_older_result(window, qtbot, monkeypatch):
    """Regression: a review that waited on the JAX lock behind a later run used to fill the
    After column with the older result's tuning, next to the newer result's Apply button."""
    import copy

    import resonant.optimize as opt

    monkeypatch.setattr(opt, "optimize", _fake_optimize())
    op = window.optimize_page
    _run(op, qtbot)
    qtbot.waitUntil(lambda: op.n_reviews >= 1, timeout=120_000)
    first, before1, after1 = op.last_result, op.before, op.after
    assert after1 is not None
    second = copy.copy(first)
    n = op.n_reviews

    def shown():  # read through a call: the asserts below see op.after change
        return op.after

    op._on_result(second)
    assert shown() is None  # the old analysis is cleared with the new result
    op._on_review(first, before1, after1)  # run 1's review arrives late
    assert shown() is None
    assert op.n_reviews == n
    qtbot.waitUntil(lambda: op.n_reviews > n, timeout=120_000)  # run 2's own review
    assert shown() is not None
    assert op.last_result is second


def test_design_note_that_is_not_a_target(window):
    """A chart note switched off on the Goals keyboard is "not a target", not "no pitch"."""
    from pyqtgraph import ScatterPlotItem, TextItem

    d = window.design_page
    r = _fake_result([27, -2, 3])
    r.target[1] = np.nan  # compute_analysis: no target -> NaN target and NaN cents
    r.cents[1] = np.nan
    d.set_result(r)
    assert d.headline.text() == "1 of 2 notes within ±5¢"
    d.select_note("E5")
    assert d.ins_pill.text() == "not a target"
    items = d.chart.getPlotItem().items
    assert not [i for i in items if isinstance(i, ScatterPlotItem)]  # no "no pitch" marker
    assert "not a target" in [i.textItem.toPlainText() for i in items if isinstance(i, TextItem)]


def test_header_keeps_model_failed_until_a_result(window):
    window._failed("ValueError: bad bore")
    window._state_changed("idle")  # the service finishes the failed request
    assert window.state_label.text() == "Model failed"
    window._result(_fake_result([1, 2]))
    window._state_changed("idle")
    assert window.state_label.text().startswith("Up to date")


def test_optimize_review_shows_why_tuning_failed(window, qtbot, monkeypatch):
    import resonant.optimize as opt

    monkeypatch.setattr(opt, "optimize", _fake_optimize())
    op = window.optimize_page
    _run(op, qtbot)
    qtbot.waitUntil(lambda: op.n_reviews >= 1, timeout=120_000)
    op._on_review(op.last_result, op.before, RuntimeError("no resonance"))
    assert op.after_big.text() == "could not compute"
    assert "no resonance" in op.after_small.text()
    assert "Could not compute the result's tuning" in op.sub.text()
    assert op.tuning_table.item(0, 2).text() == "—"
