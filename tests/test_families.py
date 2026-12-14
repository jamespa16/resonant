"""Instrument family presets: validity, round trip, tuning error thresholds, CAD."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

import resonant  # noqa: F401  (enables jax x64)
from resonant.acoustics import playing_frequencies
from resonant.acoustics.helmholtz import (
    circular_openings,
    conductance,
    diameter_for_conductance,
    vessel_frequencies,
)
from resonant.cad import build_solid, check_mesh
from resonant.cli import main
from resonant.geometry import Instrument, fingering_matrix, from_params, to_params
from resonant.physics import air_properties
from resonant.presets import DEFAULT_KEYS, PRESETS, whistle_project
from resonant.presets.common import error_stats, pitch_errors_cents
from resonant.presets.ocarina import (
    ocarina,
    ocarina_errors_cents,
    ocarina_frequencies,
    vessel_from_instrument,
)
from resonant.project import Project, load
from resonant.targets import target_frequencies
from resonant.units import mm

TMM_FAMILIES = ["whistle", "recorder", "flute", "clarinet", "saxophone", "oboe"]

#: (rms, max abs) cents thresholds of the default-key preset against its equal-tempered targets
#: (documented in docs/families.md). They are rule-of-thumb limits, with margin over the
#: values measured at the time of writing.
THRESHOLDS = {
    "whistle": (60.0, 120.0),
    "recorder": (45.0, 100.0),
    "flute": (10.0, 20.0),
    "clarinet": (5.0, 10.0),
    "saxophone": (30.0, 60.0),
    "oboe": (35.0, 70.0),
}
#: Socket used for the CAD build of the reed instruments.
SOCKETS = {"clarinet": "clarinet_bb", "saxophone": "soprano_sax", "oboe": "oboe_staple"}


def _project(name: str, key: str | None = None) -> Project:
    return PRESETS[name](key or DEFAULT_KEYS[name], None)


def test_registry_complete():
    assert set(PRESETS) == set(TMM_FAMILIES) | {"ocarina"}
    assert set(DEFAULT_KEYS) == set(PRESETS)


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_validates_and_round_trips(name, tmp_path):
    project = _project(name)
    inst = project.instrument
    assert inst is not None
    assert inst.family == name
    assert project.targets.note_list() == inst.fingerings.note_names
    for fmt in ("toml", "json"):
        path = project.save(tmp_path / f"{name}.{fmt}")
        again = load(path)
        assert again.instrument == inst
        assert again.targets == project.targets
    params, spec = to_params(inst)
    back = from_params(params, spec)
    assert back.n_holes == inst.n_holes
    assert fingering_matrix(spec).shape == (len(inst.fingerings.fingerings), inst.n_holes)


@pytest.mark.parametrize("name", sorted(PRESETS))
@pytest.mark.parametrize("key", [None, "G"])
def test_other_keys_build(name, key):
    project = _project(name, key)
    assert project.instrument is not None
    assert project.instrument.holes == sorted(project.instrument.holes, key=lambda h: h.position)


@pytest.mark.parametrize("name", TMM_FAMILIES)
def test_playing_frequencies_finite_and_accurate(name):
    inst = _project(name).instrument
    assert inst is not None
    params, spec = to_params(inst)
    f = np.asarray(
        playing_frequencies(params, spec, jnp.asarray(fingering_matrix(spec)), air_properties())
    )
    assert np.all(np.isfinite(f))
    errors = pitch_errors_cents(inst, _project(name).targets)
    rms, worst = error_stats(errors)
    rms_max, worst_max = THRESHOLDS[name]
    assert rms < rms_max, errors
    assert worst < worst_max, errors


def test_recorder_uses_thumb_half_hole():
    inst = _project("recorder").instrument
    assert inst is not None
    assert inst.holes[0].name == "T" and inst.holes[0].azimuth == pytest.approx(math.pi)
    assert inst.n_holes == 8
    second = [f for f in inst.fingerings.fingerings if f.resonance == 2]
    assert second and all(f.open_fractions()[0] == 0.5 for f in second)


def test_clarinet_register_is_third_harmonic():
    inst = _project("clarinet").instrument
    assert inst is not None
    assert inst.holes[0].name == "Reg" and inst.holes[0].diameter < mm(4.0)
    freqs = target_frequencies(_project("clarinet").targets)
    chal = inst.fingerings.fingerings[0]
    clar = next(f for f in inst.fingerings.fingerings if f.resonance == 2)
    assert freqs[clar.note] / freqs[chal.note] == pytest.approx(3.0, rel=0.01)
    params, spec = to_params(inst)
    fing = jnp.asarray(fingering_matrix(spec))[:1]
    air = air_properties()
    f1 = float(playing_frequencies(params, spec, fing, air, resonances=jnp.asarray([1]))[0])
    f2 = float(playing_frequencies(params, spec, fing, air, resonances=jnp.asarray([2]))[0])
    # odd harmonics only: the second impedance peak is near (a bit below) the third harmonic
    assert 2.7 < f2 / f1 < 3.1


def test_sax_keyed_holes_and_truncated_apex():
    inst = _project("saxophone").instrument
    assert inst is not None
    assert all(h.kind == "keyed" and h.pad_height for h in inst.holes)
    assert inst.bore.segments[0].r_in > 0


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(PRESETS))
def test_builds_watertight_mesh(name):
    inst = _project(name).instrument
    assert isinstance(inst, Instrument)
    kwargs = {"socket": SOCKETS[name]} if name in SOCKETS else {}
    mesh = build_solid(inst, **kwargs)
    assert mesh.is_watertight and mesh.volume > 0
    assert check_mesh(mesh, inst).ok


def test_cli_new_every_family(tmp_path):
    for name in PRESETS:
        out = tmp_path / f"{name}.toml"
        assert main(["new", name, "-o", str(out)]) == 0
        assert load(out).instrument is not None
    assert load(tmp_path / "clarinet.toml").instrument.name == "C clarinet"  # type: ignore[union-attr]


def test_whistle_unchanged():
    assert whistle_project().instrument.name == "D whistle"  # type: ignore[union-attr]


# ---- Helmholtz vessel model ------------------------------------------------------------


def test_helmholtz_matches_formula():
    air = air_properties()
    volume = 1.2e-4
    window = circular_openings(mm(11.0), mm(3.0))
    holes = circular_openings(jnp.asarray([mm(6.0), mm(8.0)]), mm(3.0))
    fing = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.5]])
    f = np.asarray(vessel_frequencies(volume, window, holes, fing, air))

    def g(d: float, t: float = 0.003) -> float:
        a = d / 2.0
        return math.pi * a**2 / (t + 1.7 * a)

    c = float(air.c)
    for row, fr in zip(np.asarray(fing), f, strict=True):
        total = g(0.011) + row[0] * g(0.006) + row[1] * g(0.008)
        assert fr == pytest.approx(c / (2 * math.pi) * math.sqrt(total / volume), rel=1e-12)
    assert np.all(np.diff(f[:3]) > 0)  # opening holes raises the pitch


def test_helmholtz_scaling_and_gradient():
    import jax

    air = air_properties()
    window = circular_openings(mm(10.0), mm(3.0))
    holes = circular_openings(jnp.asarray([mm(5.0)]), mm(3.0))
    f1 = vessel_frequencies(1e-4, window, holes, jnp.asarray([[1.0]]), air)
    f2 = vessel_frequencies(4e-4, window, holes, jnp.asarray([[1.0]]), air)
    assert float(f1[0] / f2[0]) == pytest.approx(2.0)  # f ~ V^-1/2
    grad = jax.grad(lambda v: vessel_frequencies(v, window, holes, jnp.asarray([[1.0]]), air)[0])(
        1e-4
    )
    assert float(grad) == pytest.approx(-0.5 * float(f1[0]) / 1e-4, rel=1e-9)
    d = diameter_for_conductance(conductance(circular_openings(mm(7.0), mm(3.0))), mm(3.0))
    assert float(d) == pytest.approx(mm(7.0))


def test_ocarina_tuned_by_construction():
    inst = ocarina("C")
    errors = ocarina_errors_cents(inst)
    assert max(abs(v) for v in errors.values()) < 0.01
    f = np.asarray(ocarina_frequencies(inst))
    assert f[0] == pytest.approx(523.25, abs=0.01)
    v = vessel_from_instrument(inst)
    assert v.volume == pytest.approx(inst.bore.length * math.pi * mm(16.0) ** 2)
    assert inst.n_holes == 6
