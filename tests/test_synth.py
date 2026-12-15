from __future__ import annotations

import warnings
import wave

import numpy as np
import pytest

from resonant import synth
from resonant.cli import main
from resonant.geometry import Bore, Cylinder, Instrument
from resonant.geometry.excitation import SingleReed
from resonant.geometry.fingering import Fingering, FingeringChart
from resonant.presets import whistle, whistle_project
from resonant.synth import (
    JetParams,
    ReedParams,
    cylinder_impedance_fn,
    estimate_f0,
    harmonic_amplitudes,
    odd_even_ratio,
    reflection_function,
    simulate_jet,
    simulate_reed,
    spectral_centroid,
)

SR = 44_100
C = 343.0
RHO = 1.2


def _zc(a: float) -> float:
    return RHO * C / (np.pi * a**2)


def test_reflection_round_trip_delay() -> None:
    length, a = 0.5, 0.01
    fn = cylinder_impedance_fn(length, a, c=C, rho=RHO, loss_scale=1e-3, end_correction=False)
    refl = reflection_function(fn, _zc(a), SR)
    expected = 2 * length / C
    assert refl.peak_delay() == pytest.approx(expected, abs=1.5 / SR)
    assert refl.r[0] == pytest.approx(0.0, abs=0.02)
    assert np.all(np.isfinite(refl.r))
    # open end -> negative reflection (pressure inversion)
    assert refl.r[np.argmax(np.abs(refl.r))] < 0


def test_reed_cylinder_quarter_wave() -> None:
    length, a = 0.6, 0.0075
    refl = reflection_function(cylinder_impedance_fn(length, a, c=C, rho=RHO), _zc(a), SR)
    x = simulate_reed(refl, ReedParams(), 3600.0, 1.0, rho=RHO)
    s = x[SR // 2 :]
    f0 = estimate_f0(s, SR)
    expected = C / (4 * (length + 0.6 * a))
    assert f0 == pytest.approx(expected, rel=0.03)
    amps = harmonic_amplitudes(s, SR, f0, 10)
    assert odd_even_ratio(amps) > 1.0
    assert amps[2] > amps[1]  # 3rd harmonic stronger than 2nd
    assert np.all(np.isfinite(x))


def test_reed_quasi_static_oscillates() -> None:
    length, a = 0.6, 0.0075
    refl = reflection_function(cylinder_impedance_fn(length, a, c=C, rho=RHO), _zc(a), SR)
    x = simulate_reed(refl, ReedParams(dynamic=False), 3600.0, 0.6, rho=RHO)
    assert estimate_f0(x[SR // 4 :], SR) == pytest.approx(C / (4 * (length + 0.6 * a)), rel=0.03)


def _jet_f0(pressure: float) -> float:
    length, a = 0.262, 0.00625
    refl = reflection_function(cylinder_impedance_fn(length, a, c=C, rho=RHO), _zc(a), SR)
    x = simulate_jet(refl, JetParams(), pressure, 1.0, rho=RHO, c=C)
    return estimate_f0(x[SR // 2 :], SR)


def test_jet_open_open_fundamental_and_overblow() -> None:
    expected = C / (2 * (0.262 + 2 * 0.6 * 0.00625))
    f1 = _jet_f0(250.0)
    assert f1 == pytest.approx(expected, rel=0.04)
    f2 = _jet_f0(800.0)
    assert f2 == pytest.approx(2 * expected, rel=0.04)


def _clarinet_like() -> Instrument:
    return Instrument(
        name="cyl clarinet",
        family="clarinet",
        bore=Bore(segments=[Cylinder(length=0.6, radius=0.0075)]),
        excitation=SingleReed(),
        fingerings=FingeringChart(fingerings=[Fingering(note="D3", pattern="")]),
    )


def test_synthesize_note_real_model_is_bounded() -> None:
    inst = _clarinet_like()
    x = synth.synthesize_note(inst, "D3", duration=0.5)
    assert x.dtype == np.float64 and x.shape == (SR // 2,)
    assert np.all(np.isfinite(x)) and np.max(np.abs(x)) <= 1.0
    assert np.max(np.abs(x)) > 0.5


def test_synthesize_note_injected_impedance_whistle() -> None:
    w = whistle("D")
    fn = cylinder_impedance_fn(0.262, 0.00625, c=C, rho=RHO)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = synth.synthesize_note(w, "D5", duration=0.5, blowing_pressure=250.0, impedance_fn=fn)
    assert np.all(np.isfinite(x)) and np.max(np.abs(x)) <= 1.0
    assert x[0] == 0.0 and abs(x[-1]) < 1e-3
    with pytest.raises(ValueError, match="not in fingering chart"):
        synth.synthesize_note(w, "C1", impedance_fn=fn)


def test_spectral_helpers_on_sinusoids() -> None:
    t = np.arange(SR) / SR
    f0 = 440.0
    x = (
        np.sin(2 * np.pi * f0 * t)
        + 0.5 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.25 * np.sin(2 * np.pi * 3 * f0 * t)
    )
    assert estimate_f0(x, SR) == pytest.approx(f0, rel=1e-3)
    assert np.isnan(estimate_f0(np.zeros(SR), SR))
    amps = harmonic_amplitudes(x, SR, f0, 4)
    assert amps[:3] == pytest.approx([1.0, 0.5, 0.25], rel=0.03)
    assert amps[3] < 0.02
    assert odd_even_ratio(amps) == pytest.approx((1 + 0.0625) / 0.25, rel=0.05)
    single = np.sin(2 * np.pi * 1000.0 * t)
    assert spectral_centroid(single, SR) == pytest.approx(1000.0, rel=0.01)
    env = np.minimum(t / 0.1, 1.0) * single
    assert synth.attack_time(env, SR) == pytest.approx(0.08, abs=0.015)


def test_render_wav_and_cli(tmp_path, capsys) -> None:
    sig = np.sin(2 * np.pi * 440 * np.arange(SR // 10) / SR)
    p = synth.render_wav(sig, SR, tmp_path / "a.wav")
    with wave.open(str(p)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getnframes() == SR // 10

    proj = tmp_path / "w.toml"
    whistle_project().save(proj)
    out = tmp_path / "n.wav"
    rc = main(["play", str(proj), "D5", "--wav", str(out), "--duration", "0.3"])
    assert rc == 0 and out.exists()
    capsys.readouterr()


def test_play_falls_back_to_system_player(monkeypatch) -> None:
    import builtins
    import shutil
    import subprocess

    real_import = builtins.__import__

    def no_sounddevice(name, *args, **kwargs):
        if name == "sounddevice":
            raise OSError("PortAudio library not found")
        return real_import(name, *args, **kwargs)

    calls: list[list[str]] = []
    monkeypatch.setattr(builtins, "__import__", no_sounddevice)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    synth.play(np.zeros(10))
    assert calls and calls[0][0] == "pw-play" and calls[0][-1].endswith(".wav")


def test_play_with_no_backend_raises_clear_error(monkeypatch) -> None:
    import builtins
    import shutil

    real_import = builtins.__import__

    def no_sounddevice(name, *args, **kwargs):
        if name == "sounddevice":
            raise OSError("PortAudio library not found")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sounddevice)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(synth.AudioUnavailableError, match="PortAudio"):
        synth.play(np.zeros(10))
