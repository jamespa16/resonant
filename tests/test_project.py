from __future__ import annotations

import json

import pytest

from resonant import project as project_mod
from resonant.presets import whistle_project
from resonant.project import SCHEMA_VERSION, Project, load, migrate
from resonant.targets import NoteRange, TargetSpec


@pytest.mark.parametrize("ext", [".toml", ".json"])
def test_round_trip(tmp_path, ext):
    proj = whistle_project("D")
    path = proj.save(tmp_path / f"p{ext}")
    again = load(path)
    assert again == proj
    assert again.instrument is not None and again.instrument.n_holes == 6


def test_text_formats_contain_version():
    proj = whistle_project("C")
    assert proj.dumps("toml").startswith(f"schema_version = {SCHEMA_VERSION}")
    assert json.loads(proj.dumps("json"))["schema_version"] == SCHEMA_VERSION
    assert Project.loads(proj.dumps("json"), "json") == proj
    with pytest.raises(ValueError, match="format"):
        proj.dumps("yaml")


def test_minimal_project_without_instrument(tmp_path):
    proj = Project(targets=TargetSpec(tonic="G", range=NoteRange(lowest="G4", highest="G5")))
    p = proj.save(tmp_path / "m.toml")
    assert load(p) == proj
    assert load(p).instrument is None


def test_bad_extension(tmp_path):
    with pytest.raises(ValueError, match="extension"):
        whistle_project().save(tmp_path / "p.yaml")


def test_migration_hook(monkeypatch):
    data = whistle_project().to_dict()
    data["schema_version"] = 0
    data["metadata"]["title"] = data["metadata"].pop("name")

    def v0_to_v1(d):
        d["metadata"]["name"] = d["metadata"].pop("title")
        return d

    monkeypatch.setitem(project_mod.MIGRATIONS, 0, v0_to_v1)
    out = migrate(data)
    assert out["schema_version"] == SCHEMA_VERSION
    assert Project.model_validate(out).metadata.name == "D whistle"


def test_migration_errors():
    with pytest.raises(ValueError, match="newer"):
        migrate({"schema_version": SCHEMA_VERSION + 1})
    with pytest.raises(ValueError, match="no migration"):
        migrate({"schema_version": -5})
    assert migrate({})["schema_version"] == SCHEMA_VERSION
