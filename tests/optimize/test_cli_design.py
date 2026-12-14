from __future__ import annotations

import pytest

from resonant.cli import main
from resonant.project import load


@pytest.mark.slow
def test_design_cli_end_to_end(tmp_path, capsys):
    import trimesh

    proj = tmp_path / "g.toml"
    stl = tmp_path / "g.stl"
    args = ["design", "whistle", "--key", "G", "--iterations", "40", "-q"]
    assert main([*args, "--out", str(proj), "--stl", str(stl)]) == 0
    out = capsys.readouterr().out
    assert "G whistle" in out and "C#7" not in out and "F#7" in out
    assert "watertight=True" in out
    mesh = trimesh.load(stl, file_type="stl", force="mesh")
    assert isinstance(mesh, trimesh.Trimesh)
    assert mesh.is_watertight and mesh.is_winding_consistent
    project = load(proj)
    assert project.instrument is not None and project.instrument.n_holes == 6
    assert main([*args, "--out", str(proj)]) == 1  # refuses to overwrite

    # re-optimise the saved project with frozen holes, then analyse sensitivity
    assert main(["optimize", str(proj), "--freeze", "hole:*", "--iterations", "5", "-q"]) == 0
    again = load(proj)
    assert again.instrument is not None
    assert again.optimizer.frozen == ["hole:*"]
    assert [h.position for h in again.instrument.holes] == pytest.approx(
        [h.position for h in project.instrument.holes], abs=1e-12
    )
    capsys.readouterr()
    assert main(["sensitivity", str(proj), "--samples", "5", "--measured", "G5=-10"]) == 0
    out = capsys.readouterr().out
    assert "rms c/mm" in out and "post-print tuning" in out
