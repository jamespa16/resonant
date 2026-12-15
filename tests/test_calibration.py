"""Tests for the physical validation loop (resonant.calibration)."""

from __future__ import annotations

import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.io import wavfile

from resonant.acoustics import playing_frequencies
from resonant.calibration import (
    CalibrationProfile,
    MeasurementSet,
    ModelCorrections,
    PitchMeasurement,
    corrected_playing_frequencies,
    design_hash,
    fit_corrections,
    import_cents_csv,
    import_frequency_csv,
    load_profile,
    save_profile,
)
from resonant.calibration.audio import analyze_recording, match_notes, segment_notes
from resonant.calibration.materials import acoustic_material, default_profile, load_material_db
from resonant.calibration.measurements import ImpedanceMeasurement, normalize_note
from resonant.calibration.profile import corrected_input_impedance
from resonant.cli import main as cli_main
from resonant.geometry.flat import fingering_matrix, to_params
from resonant.presets import whistle_project
from resonant.project import SCHEMA_VERSION, Project, load, migrate
from resonant.targets import target_frequencies

TRUE = ModelCorrections(
    loss_scale=1.3,
    hole_correction_scale=1.0,
    excitation_scale=1.2,
    hole_diameter_offset=-0.15e-3,
    bore_radius_offset=0.0,
)


@pytest.fixture(scope="module")
def proj() -> Project:
    return whistle_project("D")


@pytest.fixture(scope="module")
def truth(proj: Project):
    """Noisy synthetic pitches from the model with known factors."""
    assert proj.instrument is not None
    params, spec = to_params(proj.instrument)
    fing = jnp.asarray(fingering_matrix(spec))
    air = proj.conditions.air()
    hz = np.asarray(corrected_playing_frequencies(params, spec, fing, air, TRUE))
    rng = np.random.default_rng(3)
    noisy = hz * 2.0 ** (rng.normal(0.0, 2.0, hz.size) / 1200.0)
    pitches = [
        PitchMeasurement(note=n, frequency_hz=float(f))
        for n, f in zip(spec.note_names, noisy, strict=True)
    ]
    return params, spec, air, fing, pitches


# --- acoustics hooks ---------------------------------------------------------------------


def test_hooks_default_is_unchanged(proj, truth):
    params, spec, air, fing, _ = truth
    base = np.asarray(playing_frequencies(params, spec, fing, air))
    same = np.asarray(
        playing_frequencies(
            params, spec, fing, air, hole_correction_scale=1.0, excitation_scale=1.0
        )
    )
    np.testing.assert_array_equal(base, same)
    ident = np.asarray(corrected_playing_frequencies(params, spec, fing, air))
    np.testing.assert_allclose(ident, base, rtol=1e-12)


def test_hooks_change_predictions(truth):
    params, spec, air, fing, _ = truth
    base = np.asarray(playing_frequencies(params, spec, fing, air))
    exc = np.asarray(playing_frequencies(params, spec, fing, air, excitation_scale=1.5))
    hole = np.asarray(playing_frequencies(params, spec, fing, air, hole_correction_scale=1.5))
    assert np.all(exc < base)  # longer window correction -> flatter
    assert np.max(np.abs(hole / base - 1.0)) > 1e-3


def test_loss_scale_damps_peaks(truth):
    params, _, air, fing, _ = truth
    f = jnp.linspace(500.0, 2500.0, 600)
    z1 = np.abs(np.asarray(corrected_input_impedance(params, fing[:1], f, air)))
    z2 = np.abs(
        np.asarray(
            corrected_input_impedance(params, fing[:1], f, air, ModelCorrections(loss_scale=1.5))
        )
    )
    assert z2.max() < z1.max()


def test_geometry_offsets(truth):
    params, spec, air, fing, _ = truth
    base = np.asarray(playing_frequencies(params, spec, fing, air))
    smaller = np.asarray(
        corrected_playing_frequencies(
            params, spec, fing, air, ModelCorrections(hole_diameter_offset=-0.3e-3)
        )
    )
    assert np.mean(np.log(smaller / base)) < 0.0  # smaller holes flatten on average
    # identical to editing the geometry by hand
    manual = np.asarray(
        playing_frequencies(
            params._replace(
                hole_radius=params.hole_radius - 0.15e-3,
                hole_inner_radius=params.hole_inner_radius - 0.15e-3,
            ),
            spec,
            fing,
            air,
        )
    )
    np.testing.assert_allclose(smaller, manual, rtol=1e-12)


# --- measurements and importers ----------------------------------------------------------


def test_normalize_note():
    assert normalize_note("D♯5") == "D#5"
    assert normalize_note("e b4".replace(" ", "")) == "Eb4"
    with pytest.raises(ValueError, match="note name"):
        normalize_note("H3")


def test_import_frequency_csv(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text("note,frequency_hz,temperature_c\nD5,590.2,21.5\nE5,661.0,21.5\n")
    ms = import_frequency_csv(p)
    assert [m.note for m in ms.pitches] == ["D5", "E5"]
    assert ms.pitches[0].frequency_hz == 590.2 and ms.pitches[0].temperature_c == 21.5
    q = tmp_path / "g.csv"
    q.write_text("D5;590,2\nF♯5;740.0\n")  # no header, semicolon, decimal comma
    ms2 = import_frequency_csv(q)
    assert ms2.pitches[0].frequency_hz == 590.2 and ms2.pitches[1].note == "F#5"


def test_import_cents_csv_and_resolution(proj, tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("Note, Cents\nD5, +12c\nE5, -7 ct\n")
    ms = import_cents_csv(p)
    assert ms.pitches[0].cents == 12.0 and ms.pitches[1].cents == -7.0
    tgt = target_frequencies(proj.targets)
    assert ms.pitches[0].frequency(tgt["D5"]) == pytest.approx(tgt["D5"] * 2 ** (12 / 1200))
    with pytest.raises(ValueError, match="no target"):
        ms.pitches[0].frequency(None)


def test_measurement_file_roundtrip(proj, tmp_path):
    assert proj.instrument is not None
    ms = MeasurementSet(
        design_hash=design_hash(proj.instrument),
        pitches=[PitchMeasurement(note="D5", frequency_hz=590.0, player="me", blowing="soft")],
        impedances=[ImpedanceMeasurement(file="z.csv", note="D5")],
    )
    ms.print.material = "PLA"
    ms.print.layer_height_mm = 0.2
    for ext in (".toml", ".json"):
        path = ms.save(tmp_path / f"m{ext}")
        back = MeasurementSet.load(path)
        assert back.pitches == ms.pitches and back.print.material == "PLA"
        assert back.impedances[0].file == "z.csv"
        assert back.check_design(proj.instrument) is None
    other = proj.instrument.model_copy(
        update={
            "holes": proj.instrument.holes[:-1],
            "fingerings": proj.instrument.fingerings.__class__(),
        }
    )
    assert back.check_design(other) is not None
    with pytest.raises(ValueError, match="frequency_hz or cents"):
        PitchMeasurement(note="D5")


# --- audio --------------------------------------------------------------------------------


def _scale_wav(path: Path, freqs: list[float], *, gap: float = 0.08, dur: float = 0.5, sr=44100):
    t = np.arange(int(dur * sr)) / sr
    env = np.minimum(1.0, np.minimum(t, dur - t) / 0.03)
    parts = []
    for f in freqs:
        s = sum(a * np.sin(2 * np.pi * f * k * t) for k, a in ((1, 1.0), (2, 0.3), (3, 0.1)))
        parts += [0.4 * s * env / 1.4, np.zeros(int(gap * sr))]
    x = np.concatenate([np.zeros(int(0.1 * sr)), *parts])
    x += np.random.default_rng(0).normal(0, 1e-3, x.size)
    wavfile.write(str(path), sr, (x * 32000).astype(np.int16))


def test_segmentation_and_f0(proj, tmp_path):
    tgt = target_frequencies(proj.targets)
    notes = sorted(tgt, key=lambda n: tgt[n])[:7]
    detune = [-20.0, -10.0, 0.0, 5.0, 15.0, 25.0, 40.0]
    freqs = [tgt[n] * 2 ** (c / 1200) for n, c in zip(notes, detune, strict=True)]
    wav = tmp_path / "scale.wav"
    _scale_wav(wav, freqs)
    matches, segs = analyze_recording(wav, [(n, tgt[n]) for n in notes])
    assert len(segs) == 7
    for m, c in zip(matches, detune, strict=True):
        assert m.segment is not None
        assert m.cents == pytest.approx(c, abs=1.0)


def test_legato_notes_split_by_pitch(tmp_path):
    sr = 44100
    t = np.arange(int(0.4 * sr)) / sr
    x = np.concatenate([np.sin(2 * np.pi * f * t) for f in (587.0, 659.0, 740.0)]) * 0.5
    segs = segment_notes(x, sr)
    assert [round(s.f0) for s in segs] == [587, 659, 740]


def test_match_notes_handles_missing_and_spurious():
    from resonant.calibration.audio import Segment

    exp = [("A", 440.0), ("B", 494.0), ("C", 523.0)]
    segs = [Segment(0, 1, 441.0), Segment(1, 2, 1000.0), Segment(2, 3, 524.0)]
    out = match_notes(segs, exp)
    assert out[0].segment is segs[0] and out[1].segment is None and out[2].segment is segs[2]


def test_cli_measure_pitch(proj, tmp_path):
    tgt = target_frequencies(proj.targets)
    notes = sorted(tgt, key=lambda n: tgt[n])[:4]
    wav = tmp_path / "s.wav"
    _scale_wav(wav, [tgt[n] * 2 ** (10 / 1200) for n in notes])
    pfile = tmp_path / "proj.toml"
    proj.save(pfile)
    out = tmp_path / "meas.toml"
    rc = cli_main(
        [
            "measure",
            "pitch",
            str(wav),
            "--project",
            str(pfile),
            "-o",
            str(out),
            "--notes",
            ",".join(notes),
            "--material",
            "PLA",
        ]
    )
    assert rc == 0
    ms = MeasurementSet.load(out)
    assert len(ms.pitches) == 4 and ms.print.material == "PLA" and ms.design_hash
    assert ms.pitches[0].frequency_hz == pytest.approx(tgt[notes[0]] * 2 ** (10 / 1200), rel=5e-4)


# --- fit: synthetic round trip -------------------------------------------------------------


def test_fit_recovers_identifiable_factors(proj, truth):
    _, _, _, _, pitches = truth
    ms = MeasurementSet(pitches=pitches)
    # loss is known from the impedance rig (1.3) and held there; pitch data then pin the rest
    base = CalibrationProfile(name="base", loss_scale=1.3)
    res = fit_corrections(proj, ms, name="rt", base=base, freeze=["loss", "hole", "bore"])
    p = res.profile
    assert p.excitation_scale == pytest.approx(1.2, abs=0.03)
    assert p.hole_diameter_offset_mm == pytest.approx(-0.15, abs=0.05)
    # loss is invisible to pitch, and it is *frozen* here, so the fit is still good:
    assert res.rms_after < 3.0 < res.rms_before
    assert res.std["excitation_scale"] > 0


def test_fit_all_factors_pitch_only_flags_unidentified(proj, truth):
    _, _, _, _, pitches = truth
    ms = MeasurementSet(pitches=pitches)
    with pytest.warns(UserWarning, match="not identifiable"):
        res = fit_corrections(proj, ms, name="all")
    assert "loss_scale" in res.profile.unidentified
    assert not res.identified["loss_scale"]
    assert res.rms_after < 3.0  # pitches are reproduced even though factors are confounded
    assert abs(res.profile.loss_scale - 1.0) < 0.2  # stays near its prior


def test_fit_with_impedance_recovers_loss(proj, truth, tmp_path):
    params, spec, air, fing, pitches = truth
    rng = np.random.default_rng(5)
    f = np.linspace(300.0, 2500.0, 300)
    imps = []
    for row in (0, 5, 9):
        z = np.asarray(
            corrected_input_impedance(params, fing[row : row + 1], jnp.asarray(f), air, TRUE)
        )[0]
        z = z * 10 ** (rng.normal(0.0, 0.1, z.size) / 20.0) * 2.5  # unknown rig gain
        path = tmp_path / f"z{row}.csv"
        np.savetxt(path, np.c_[f, z.real, z.imag], delimiter=",", header="f_hz,re,im", comments="")
        imps.append(ImpedanceMeasurement(file=path.name, note=spec.note_names[row]))
    ms = MeasurementSet(pitches=pitches, impedances=imps)
    ms.save(tmp_path / "m.toml")
    ms = MeasurementSet.load(tmp_path / "m.toml")
    res = fit_corrections(proj, ms, name="imp", freeze=["hole", "bore"])
    p = res.profile
    assert p.loss_scale == pytest.approx(1.3, abs=0.06)
    assert p.excitation_scale == pytest.approx(1.2, abs=0.05)
    assert p.hole_diameter_offset_mm == pytest.approx(-0.15, abs=0.05)
    assert res.identified["loss_scale"]


# --- profiles, project schema, analyze ---------------------------------------------------------


def test_profile_roundtrip_and_lookup(tmp_path, monkeypatch):
    monkeypatch.setenv("RESONANT_CONFIG_DIR", str(tmp_path / "cfg"))
    prof = CalibrationProfile(name="PLA-0.2mm-FDM", loss_scale=1.25, hole_diameter_offset_mm=-0.1)
    save_profile(prof, tmp_path / "proj" / "calibrations")
    got = load_profile("PLA-0.2mm-FDM", tmp_path / "proj")
    assert got == prof
    save_profile(prof.model_copy(update={"name": "user"}), tmp_path / "cfg" / "calibrations")
    assert load_profile("user").name == "user"
    assert load_profile("PLA-default").provenance == "unmeasured"
    with pytest.raises(ValueError, match="not found"):
        load_profile("nope")
    c = prof.corrections()
    assert float(c.hole_diameter_offset) == pytest.approx(-0.1e-3)


def test_project_calibration_field_and_migration(proj, tmp_path):
    d = proj.to_dict()
    assert "calibration" not in d  # None is omitted
    d["schema_version"] = 1
    out = migrate(d)
    assert out["schema_version"] == SCHEMA_VERSION == 3
    assert Project.model_validate(out).calibration is None
    p2 = proj.model_copy(update={"calibration": "PLA-default"})
    path = tmp_path / "p.toml"
    p2.save(path)
    assert load(path).calibration == "PLA-default"


def test_analyze_applies_calibration(proj, monkeypatch, tmp_path, capsys):
    from resonant.acoustics.analysis import analyze_instrument

    monkeypatch.setenv("RESONANT_CONFIG_DIR", str(tmp_path / "cfg"))
    assert proj.instrument is not None
    prof = CalibrationProfile(name="x", excitation_scale=1.3)
    plain = analyze_instrument(proj.instrument, conditions=proj.conditions)
    cal = analyze_instrument(proj.instrument, conditions=proj.conditions, calibration=prof)
    assert all(c.predicted < p.predicted for c, p in zip(cal, plain, strict=True))
    save_profile(prof, tmp_path / "calibrations")
    pfile = tmp_path / "p.toml"
    proj.save(pfile)
    assert cli_main(["analyze", str(pfile), "--calibration", "x"]) == 0
    assert "calibration profile: x" in capsys.readouterr().out


# --- materials -------------------------------------------------------------------------------


def test_material_db_and_user_override(tmp_path, monkeypatch):
    monkeypatch.setenv("RESONANT_CONFIG_DIR", str(tmp_path))
    db = load_material_db()
    assert {"PLA", "PETG", "ABS", "RESIN"} <= set(db)
    assert db["PLA"].provenance == "unmeasured"
    (tmp_path / "materials.toml").write_text(
        '[materials.PLA]\nloss_multiplier = 1.4\nprovenance = "measured"\n'
        '[materials.NYLON]\nprocess = "SLS"\nloss_multiplier = 1.1\n'
    )
    assert acoustic_material("pla").loss_multiplier == 1.4
    assert acoustic_material("NYLON").process == "SLS"
    assert default_profile("PLA").loss_scale == 1.4
    with pytest.raises(ValueError, match="unknown material"):
        acoustic_material("wood")


# --- tuning and report --------------------------------------------------------------------------


def test_tuning_suggests_enlarging_flat_holes(proj, truth):
    from resonant.calibration.fit import pitch_observations
    from resonant.calibration.tuning import suggest_tuning

    assert proj.instrument is not None
    _, _, _, _, pitches = truth
    obs = pitch_observations(proj, MeasurementSet(pitches=pitches))
    # make everything flat by 20 cents
    flat = [
        o.__class__(**{**o.__dict__, "measured_hz": o.target_hz * 2 ** (-20 / 1200)}) for o in obs
    ]
    adv = suggest_tuning(proj.instrument, flat)
    assert any(h.increase_mm > 0 for h in adv.holes)
    assert np.sqrt(np.mean(adv.error_after**2)) < np.sqrt(np.mean(adv.error_before**2))
    assert all(math.isfinite(h.increase_mm) for h in adv.holes)


def test_report_and_cli(proj, truth, tmp_path, monkeypatch):
    from resonant.calibration.fit import fit_corrections as fc
    from resonant.calibration.report import write_report

    assert proj.instrument is not None
    _, _, _, _, pitches = truth
    ms = MeasurementSet(design_hash=design_hash(proj.instrument), pitches=pitches)
    ms.print.material = "PLA"
    res = fc(proj, ms, name="rep", freeze=["loss", "hole", "bore"])
    outs = write_report(
        proj, ms, res.profile, tmp_path / "r" / "report.md", fit=res, html_output=True
    )
    text = (tmp_path / "r" / "report.md").read_text()
    assert "cents before" in text and "excitation_scale" in text and "Post-print tuning" in text
    assert all(o.exists() and o.stat().st_size > 0 for o in outs)
    assert (tmp_path / "r" / "report.png").read_bytes()[:4] == b"\x89PNG"
    assert "<table>" in (tmp_path / "r" / "report.html").read_text()
    # CLI: fit then report from the stored profile
    pfile = tmp_path / "proj.toml"
    proj.save(pfile)
    mfile = ms.save(tmp_path / "meas.toml")
    rc = cli_main(
        [
            "calibrate",
            "fit",
            str(pfile),
            str(mfile),
            "--profile",
            "T-1",
            "--freeze",
            "loss,hole,bore",
            "--set-project",
        ]
    )
    assert rc == 0 and load(pfile).calibration == "T-1"
    assert (tmp_path / "calibrations" / "T-1.toml").exists()
    rc = cli_main(
        [
            "calibrate",
            "report",
            str(pfile),
            str(mfile),
            "--profile",
            "T-1",
            "-o",
            str(tmp_path / "out.md"),
        ]
    )
    assert rc == 0 and (tmp_path / "out.md").exists()
    assert cli_main(["calibrate", "profiles", "--project", str(pfile)]) == 0
