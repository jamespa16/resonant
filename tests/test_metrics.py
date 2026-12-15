from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import resonant  # noqa: F401
from resonant import synth
from resonant.acoustics import playing_frequencies
from resonant.cli import main
from resonant.geometry import Bore, Cylinder, Instrument, fingering_matrix, to_params
from resonant.geometry.excitation import Fipple, SingleReed
from resonant.geometry.fingering import Fingering, FingeringChart
from resonant.metrics import (
    harmonicity_cents,
    harmonicity_score,
    impedance_peaks,
    lattice_cutoff,
    lattice_cutoff_numeric,
    metrics_report,
    pair_cutoff,
    register_with_optimizer,
    second_register_error,
    suggest_register_hole,
    timbre_loss,
)
from resonant.physics import PhysicalConditions
from resonant.presets import whistle, whistle_project
from resonant.targets import Timbre

AIR = PhysicalConditions().air()


def _cylinder(excitation: Fipple | SingleReed) -> Instrument:
    return Instrument(
        name="cylinder",
        family="test",
        bore=Bore(segments=[Cylinder(length=0.4, radius=0.008)]),
        excitation=excitation,
        fingerings=FingeringChart(fingerings=[Fingering(note="X", pattern="")]),
    )


@pytest.fixture(scope="module")
def whistle_params():
    inst = whistle("D")
    params, spec = to_params(inst)
    return params, spec, fingering_matrix(spec)


def test_harmonicity_open_open_cylinder_is_integer() -> None:
    params, spec = to_params(_cylinder(Fipple()))
    pk = impedance_peaks(params, spec, jnp.zeros((1, 0)), AIR, n_peaks=5, loaded=False)
    ratios = np.asarray(pk.freq[0] / pk.freq[0, 0])
    np.testing.assert_allclose(ratios, np.arange(1, 6), rtol=0.01)
    cents = np.asarray(harmonicity_cents(pk.freq, "all"))[0]
    assert np.max(np.abs(cents)) < 25.0
    assert float(harmonicity_score(pk.freq, "all")[0]) < 20.0
    assert float(harmonicity_score(pk.freq, "odd")[0]) > 300.0


def test_harmonicity_closed_open_cylinder_is_odd() -> None:
    params, spec = to_params(_cylinder(SingleReed()))
    pk = impedance_peaks(params, spec, jnp.zeros((1, 0)), AIR, n_peaks=4, loaded=False)
    ratios = np.asarray(pk.freq[0] / pk.freq[0, 0])
    np.testing.assert_allclose(ratios, [1, 3, 5, 7], rtol=0.01)
    assert float(harmonicity_score(pk.freq, "odd")[0]) < 20.0
    assert float(harmonicity_score(pk.freq, "all")[0]) > 300.0


def test_cutoff_matches_hand_calculation(whistle_params) -> None:
    params, _, _ = whistle_params
    a, b, t, spacing = 0.008, 0.004, 0.005, 0.030
    h = params.hole_x.shape[0]
    p = params._replace(
        bore_r0=jnp.full_like(params.bore_r0, a),
        bore_r1=jnp.full_like(params.bore_r1, a),
        hole_x=0.1 + spacing * jnp.arange(h),
        hole_radius=jnp.full((h,), b),
        hole_chimney=jnp.full((h,), t),
    )
    fc = float(lattice_cutoff(p, jnp.ones((1, h)), AIR)[0])
    expected = 0.11 * (b / a) * float(AIR.c) / np.sqrt(0.5 * spacing * (t + b))
    assert fc == pytest.approx(expected, rel=1e-9)
    assert float(pair_cutoff(b, a, 0.5 * spacing, t + b, AIR.c)) == pytest.approx(expected)
    # fewer than two open holes: no lattice
    assert np.isnan(float(lattice_cutoff(p, jnp.zeros((1, h)), AIR)[0]))


def test_analytic_cutoff_tracks_numerical(whistle_params) -> None:
    params, _, fing = whistle_params
    ana = np.asarray(lattice_cutoff(params, fing, AIR))
    num = lattice_cutoff_numeric(params, fing, AIR)
    ok = np.isfinite(ana)
    assert ok.sum() >= 5
    ratio = num[ok] / ana[ok]
    assert np.all(np.abs(ratio - 1.0) < 0.3), ratio
    assert np.all(np.isnan(num[~ok]))


def _fd(f, x0: float, h: float) -> float:
    return (float(f(x0 + h)) - float(f(x0 - h))) / (2.0 * h)


def test_peak_gradients_match_finite_differences(whistle_params) -> None:
    params, spec, fing = whistle_params
    fing = fing[2:3]  # F#5

    def build(rad: float, x: float):
        return params._replace(
            hole_radius=params.hole_radius.at[4].set(rad),
            hole_x=params.hole_x.at[3].set(x),
        )

    def freq2(p):
        return impedance_peaks(p, spec, fing, AIR, n_peaks=3).freq[0, 1]

    def height1(p):
        return impedance_peaks(p, spec, fing, AIR, n_peaks=2).height_db[0, 0]

    def q1(p):
        return impedance_peaks(p, spec, fing, AIR, n_peaks=2).q[0, 0]

    def hscore(p):
        return harmonicity_score(impedance_peaks(p, spec, fing, AIR, n_peaks=4).freq)[0]

    def cutoff(p):
        return lattice_cutoff(p, fing, AIR)[0]

    r0, x0 = float(params.hole_radius[4]), float(params.hole_x[3])
    for fn, tol in ((freq2, 2e-3), (height1, 5e-3), (q1, 2e-2), (hscore, 5e-3), (cutoff, 1e-6)):
        g = jax.grad(lambda r, fn=fn: fn(build(r, x0)))(r0)
        fd = _fd(lambda r, fn=fn: fn(build(r, x0)), r0, 1e-6)
        assert float(g) == pytest.approx(fd, rel=tol, abs=1e-6), fn.__name__
        gx = jax.grad(lambda x, fn=fn: fn(build(r0, x)))(x0)
        fdx = _fd(lambda x, fn=fn: fn(build(r0, x)), x0, 1e-6)
        assert float(gx) == pytest.approx(fdx, rel=tol, abs=1e-6), fn.__name__


def test_second_register_error_and_gradient(whistle_params) -> None:
    params, spec, fing = whistle_params
    err = np.asarray(second_register_error(params, spec, fing[:7], AIR))
    assert err.shape == (7,) and np.all(np.abs(err) < 150.0)
    # explicit target = 2 x predicted f1 reproduces the default
    f1 = playing_frequencies(params, spec, fing[:7], AIR, resonances=jnp.ones(7, dtype=int))
    err2 = np.asarray(second_register_error(params, spec, fing[:7], AIR, targets=2.0 * f1))
    np.testing.assert_allclose(err, err2, atol=1e-6)

    def loss(r):
        p = params._replace(hole_radius=params.hole_radius.at[5].set(r))
        return second_register_error(p, spec, fing[6:7], AIR)[0]

    r0 = float(params.hole_radius[5])
    assert float(jax.grad(loss)(r0)) == pytest.approx(_fd(loss, r0, 1e-6), rel=2e-3)


def test_register_hole_suggestion_clarinet_like() -> None:
    params, spec = to_params(_cylinder(SingleReed()))
    fing = jnp.zeros((1, 0))
    sug = suggest_register_hole(params, spec, fing, AIR)
    assert sug.ratio == 3
    assert 0.4 < sug.effective_length < 0.5  # bore + end correction + reed volume
    assert sug.position == pytest.approx(sug.effective_length / 3.0)
    assert 1e-3 <= sug.diameter <= 0.4 * 2 * 0.008
    err = float(second_register_error(params, spec, fing, AIR)[0])
    assert abs(err) < 60.0


def _with_timbre(**kw: float):
    pr = whistle_project()
    return pr.model_copy(update={"targets": pr.targets.model_copy(update={"timbre": Timbre(**kw)})})


def test_timbre_loss_brightness_monotone(whistle_params) -> None:
    params, spec, _ = whistle_params
    air = whistle_project().conditions.air()

    def loss(p, b: float) -> float:
        return float(timbre_loss(p, spec, _with_timbre(brightness=b), air))

    # a darker-than-target design is closer to a dark target and farther from a bright one
    bs = [-1.0, -0.5, -0.25, 0.25]
    vals = [loss(params, b) for b in bs]
    assert all(x > y for x, y in itertools.pairwise(vals)), vals
    dark = params._replace(hole_radius=params.hole_radius * 0.7)
    bright = params._replace(hole_radius=params.hole_radius * 1.4)
    assert loss(dark, -1.0) < loss(bright, -1.0)
    assert loss(dark, 1.0) > loss(bright, 1.0)
    assert float(timbre_loss(params, spec, _with_timbre(), air)) == 0.0
    # gradient is finite and the other controls respond
    g = jax.grad(lambda p: timbre_loss(p, spec, _with_timbre(brightness=0.5, resistance=0.5), air))(
        params
    )
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g))
    assert loss(params, 0.0) == 0.0
    assert float(timbre_loss(params, spec, _with_timbre(reediness=1.0), air)) > float(
        timbre_loss(params, spec, _with_timbre(reediness=-1.0), air)
    )


def test_register_with_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    from resonant import optimize

    monkeypatch.delattr(optimize, "register_term", raising=False)
    assert register_with_optimizer() is False
    seen: dict[str, object] = {}
    monkeypatch.setattr(
        optimize, "register_term", lambda n, f, **kw: seen.update({n: f}), raising=False
    )
    assert register_with_optimizer() is True
    assert seen["timbre"] is timbre_loss


def test_metrics_report_and_cli(tmp_path, capsys) -> None:
    pr = whistle_project()
    assert pr.instrument is not None
    rep = metrics_report(pr.instrument, pr.conditions, pr.targets, n_peaks=4)
    assert len(rep.notes) == 14 and rep.register_hole is not None
    d5 = rep.notes[0]
    assert d5.note == "D5" and d5.playing_hz == pytest.approx(596.4, abs=1.0)
    assert d5.pitch_cents is not None and abs(d5.pitch_cents) < 60
    assert len(d5.peak_freq) == 4 and d5.peak_q[0] is not None
    assert rep.to_dict()["instrument"] == pr.instrument.name
    path = tmp_path / "p.toml"
    pr.save(path)
    assert main(["metrics", str(path), "--peaks", "4"]) == 0
    out = capsys.readouterr().out
    assert "F#5" in out and "register hole suggestion" in out and "summary:" in out
    assert main(["metrics", str(path), "--peaks", "3", "--json"]) == 0
    assert '"cutoff_analytic"' in capsys.readouterr().out


def test_jet_synth_pitch_matches_forward_model() -> None:
    inst = whistle("D")
    params, spec = to_params(inst)
    fing = fingering_matrix(spec)
    pred = np.asarray(playing_frequencies(params, spec, fing, AIR))
    for note in ("D5", "F#5", "A5", "C#6"):
        i = spec.note_names.index(note)
        x = synth.synthesize_note(inst, note, duration=0.5)
        f0 = synth.estimate_f0(x[x.size // 3 :], 44100)
        cents = 1200 * np.log2(f0 / pred[i])
        assert abs(cents) < 30.0, (note, cents)
