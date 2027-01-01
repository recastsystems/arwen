# SPDX-License-Identifier: Apache-2.0
"""tools/release/history_fields.py names a history field a version no longer writes, or writes one way and not another."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
#: Names a file has and the writer's own list says elsewhere: the lake's, known once the geography is read, and the two
#: accumulations of cloud water on the ground.
SAID_ELSEWHERE = {"H2OSNO2D", "LAKEDEPTH2D", "LAKE_ICEFRAC", "LAKE_ICE_THICKNESS", "SNOWDP2D", "T_GRND2D", "T_LAKE_SFC",
                  "CLOUDNC", "CLOUDNCV"}


@pytest.fixture
def tool():
    path = ROOT / "tools/release/history_fields.py"
    if not path.is_file():
        pytest.skip("needs the source tree")
    spec = importlib.util.spec_from_file_location("history_fields", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(folder, **files):
    from netCDF4 import Dataset
    folder.mkdir()
    for name, fields in files.items():
        with Dataset(folder / f"wrfout_{name}", "w") as nc:
            nc.createDimension("x", 1)
            for field in fields:
                nc.createVariable(field, "f4", ("x",))
    return folder


def test_a_field_that_is_gone_or_lacks_one_way_stops_the_release(tool, tmp_path, monkeypatch, capsys):
    dropped = tmp_path / "dropped.tsv"
    dropped.write_text("# way\tfield\treason\n*\tEXCH_H\ta scheme's own\n")
    monkeypatch.setattr(tool, "reasons", lambda path=dropped, real=tool.reasons: real(path))
    old = _run(tmp_path / "old", d01_1=("T2", "U10", "EXCH_H"), d01_2=("T2", "U10", "EXCH_H"))
    new = _run(tmp_path / "new", d01_1=("T2", "U10", "RAIN"), d02_1=("T2", "RAIN"))
    tool.main(["read", "--version", "1", "--out", str(tmp_path / "1.json"), f"plain={old}"])
    tool.main(["read", "--version", "2", "--out", str(tmp_path / "2.json"), f"plain={new}", f"nest={new}"])
    assert json.loads((tmp_path / "1.json").read_text())["fields"] == {"plain": {"d01": ["EXCH_H", "T2", "U10"]}}
    assert tool.main(["compare", str(tmp_path / "1.json"), str(tmp_path / "2.json")]) == 1
    text = capsys.readouterr().out
    assert "note: plain d01: EXCH_H is gone since 1: a scheme's own" in text and "new since 1: RAIN" in text
    assert text.count("STOP:") == 1 and "STOP: nest d02: U10 is in the plain run and not here" in text
    dropped.write_text(dropped.read_text() + "nest\tU10\tits own reason\n")
    assert tool.main(["compare", str(tmp_path / "1.json"), str(tmp_path / "2.json")]) == 0


def test_a_run_whose_files_differ_and_a_folder_without_files_are_refused(tool, tmp_path):
    with pytest.raises(SystemExit, match="do not hold the same fields: U10"):
        tool.names_of_run(_run(tmp_path / "one", d01_1=("T2", "U10"), d01_2=("T2",)))
    (tmp_path / "none").mkdir()
    with pytest.raises(SystemExit, match="no history file"):
        tool.names_of_run(tmp_path / "none")


def test_every_way_of_the_last_public_version_has_the_plain_run_s_fields(tool):
    kept = json.loads((ROOT / "tools/release/history_fields.json").read_text(encoding="utf-8"))
    assert set(kept["fields"]) == {"plain", "tiles", "nest", "member"} and set(kept["fields"]["nest"]) == {"d01", "d02"}
    assert tool.compare(kept, kept, tool.reasons())[0] == []


def test_the_writer_still_names_the_fields_of_the_last_public_version(tool, tmp_path):
    """Without a card: what the writer says it writes for the suite of ``gpuwm domain``, against the recorded files."""
    from gpuwm.cli import main
    from gpuwm.experiment import load_experiment
    from gpuwm.io.history_layout import produced_history_shapes
    path = tmp_path / "plain.toml"
    assert main(["domain", "--point", "35.4,-97.6", "--source", "gfs", "--cycle", "2026-12-31T00", "--hours", "1",
                 "--root-dx", "3", "--grid", "60x60", "--vram-gib", "24", "--out", str(path)]) == 0
    exp = load_experiment(path)
    said = set(exp.output.select(produced_history_shapes(exp.domains[0].run)))
    kept = json.loads((ROOT / "tools/release/history_fields.json").read_text(encoding="utf-8"))
    assert set(kept["fields"]["plain"]["d01"]) - said - SAID_ELSEWHERE == set()
