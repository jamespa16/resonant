from __future__ import annotations

import csv

from resonant.cli import main


def test_cli_analyze(tmp_path, capsys):
    proj = tmp_path / "w.toml"
    assert main(["new", "whistle", "-o", str(proj)]) == 0
    out = tmp_path / "z.csv"
    args = ["analyze", str(proj), "--impedance-csv", str(out), "--points", "50", "--loaded"]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "D5" in text and "C#7" in text and "cents" in text and "rms" in text
    rows = list(csv.reader(out.open()))
    assert len(rows) == 51
    assert rows[0][0] == "f_Hz" and len(rows[0]) == 1 + 2 * 14
