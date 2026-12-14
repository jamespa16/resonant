from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from resonant import acoustics, cad, optimize, synth
from resonant.cli import main
from resonant.geometry import fingering_matrix, to_params
from resonant.physics import PhysicalConditions
from resonant.presets import whistle, whistle_project


def test_stubs_raise():
    w = whistle()
    p, spec = to_params(w)
    air = PhysicalConditions().air()
    with pytest.raises(NotImplementedError):
        acoustics.input_impedance(p, fingering_matrix(w)[0], jnp.array([100.0]), air)
    with pytest.raises(NotImplementedError):
        acoustics.playing_frequencies(p, spec, fingering_matrix(w), air)
    with pytest.raises(NotImplementedError):
        cad.build_solid(w)
    with pytest.raises(NotImplementedError):
        cad.export_stl(w, "x.stl")
    with pytest.raises(NotImplementedError):
        optimize.optimize(whistle_project())
    with pytest.raises(NotImplementedError):
        synth.synthesize_note(w, "D5")
    zc = acoustics.characteristic_impedance(0.00625, air)
    assert float(zc) == pytest.approx(float(air.rho_c) / (np.pi * 0.00625**2))


def test_cli_new_and_show(tmp_path, capsys):
    out = tmp_path / "proj.toml"
    assert main(["new", "whistle", "--key", "D", "-o", str(out)]) == 0
    assert out.exists()
    assert main(["new", "whistle", "-o", str(out)]) == 1  # refuses to overwrite
    assert main(["new", "whistle", "--key", "G", "-o", str(out), "--force"]) == 0
    capsys.readouterr()
    assert main(["show", str(out)]) == 0
    text = capsys.readouterr().out
    assert "G whistle" in text and "G5" in text and "783.99" in text
    assert main([]) == 2
