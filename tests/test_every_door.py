"""The release's door test names every road from the command line to a forecast of one main domain."""
from __future__ import annotations

import json
import re
import sys
from types import SimpleNamespace

import pytest

from tools.battery import every_door


def test_a_namelist_and_a_toml_take_the_keys_they_lack():
    text = "&time_control\n run_hours = 6,\n/\n&physics\n mp_physics = 6,\n/\n"
    out = every_door.set_namelist(every_door.set_namelist(text, "time_control", run_hours=0, run_seconds=45),
                                  "physics", mp_physics=8, sf_surface_physics=3)
    assert re.findall(r"(\w+)\s*=\s*(\d+)", out) == [
        ("run_hours", "0"), ("run_seconds", "45"), ("mp_physics", "8"), ("sf_surface_physics", "3")]
    toml = every_door.set_toml('[shared]\ntime_step = 15\n', time_step=20, ra_rrtmg_variant="rte-rrtmgp")
    assert toml == '[shared]\nra_rrtmg_variant = "rte-rrtmgp"\ntime_step = 20\n'


def test_every_start_of_a_forecast_has_a_door(capsys):
    """``gpuwm run`` starts from met_em files, from wrfinput files and from a configuration; ``gpuwm go`` prepares, or
    takes a preparation.  A new way in is a new row of DOORS."""
    from gpuwm import metem_forecast, runtime, wrfinput_forecast  # noqa: F401  (the modules behind ``gpuwm run``)
    assert set(every_door.DOORS) == {"met-em", "wrfinput", "case", "go", "prepared", "nest"}
    assert every_door.main(["--list"]) == 0
    cells = capsys.readouterr().out.split("\n")[:-1]
    assert len(cells) == len(set(cells)) == 6 * 2 * 2


def test_a_form_is_told_from_the_log():
    assert every_door.IN_TILES.search("this domain runs as 6 windows of 245x195")
    assert every_door.IN_TILES.search("d01/d02 integrate(s) out of a pinned host store, tile by tile")
    assert not every_door.IN_TILES.search("the domain is held whole on the card")


def test_a_folder_that_names_its_cycle_is_asked_for_what_it_holds(tmp_path):
    asked = []

    def call(command, log):
        asked.append([str(word) for word in command])
        (tmp_path / "go-rrtmg_legacy.toml").write_text(
            '[fetch]\nhours = 1\narea = "1,2,3,4"\n[shared]\ntime_step = 15.0\n')
        return 0

    args = SimpleNamespace(gfs=tmp_path, geog=tmp_path, call=call)
    row = every_door.Doors(args, tmp_path).go("rrtmg_legacy", "whole", None)[0]
    assert asked[0][asked[0].index("--cycle") + 1] == every_door.CYCLE and row[3] == tmp_path / "go"
    (tmp_path / "case.json").write_text(json.dumps(
        {"cycle": "2026-01-02T12", "lead": 11, "hours": 2, "point": "42.5,-83", "area": "25,-110,69,-54"}))
    (tmp_path / "go-rrtmg_legacy.toml").unlink()
    row = every_door.Doors(args, tmp_path).go("rrtmg_legacy", "whole", None)[0]
    assert row[3] == tmp_path
    for key, value in {"--cycle": "2026-01-02T12", "--forecast-start-hour": "11", "--point": "42.5,-83"}.items():
        assert asked[1][asked[1].index(key) + 1] == value
    text = (tmp_path / "go-rrtmg_legacy.toml").read_text()
    assert 'hours = 2\narea = "25,-110,69,-54"\n' in text and "run_seconds = 45.0" in text


PROGRAM = """#!{python}
import sys, json, netCDF4, numpy
from pathlib import Path
words = sys.argv[1:]
if words[0] == "domain":
    Path(words[words.index("--out") + 1]).write_text("[shared]\\ntime_step = 15.0\\n"); sys.exit(0)
out, again = Path(words[words.index("--outdir") + 1]), "--prepared-root" in words
tiles = not again and words[words.index("--tiles") + 1] == "on"
if again: assert "--tiles" not in words and Path(words[1]).read_text().endswith('[tiles]\\nmode = "off"\\n')
if again: assert Path(words[words.index("--prepared-root") + 1]).parent.parent.name == "nest-rte-rrtmgp-tiles"
else:
    for name in ("gfs-root-prep", "gfs-hierarchy"):
        (out / "chain" / name).mkdir(parents=True); (out / "chain" / name / "experiment.toml").write_text("")
run = out / "chain/run"; run.mkdir(parents=True)
for domain in ("d01", "d02"):
    with netCDF4.Dataset(run / f"wrfout_{{domain}}_2024-05-21_18_00_45", "w") as f:
        f.createDimension("x", 3)
        for name in ("T", "CLOUDNC"):
            if not (tiles and domain == "d01" and name == "{lost}"): f.createVariable(name, "f4", ("x",))[:] = 1 + (not tiles and not again)
    numpy.savez(run / f"gpuwmrst_{{domain}}_2024-05-21_18_00_45__ab.npz", u=numpy.arange(3.0))
print("this domain runs as 6 windows of 245x195" if tiles else "whole")
"""


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is a script with a first line")
@pytest.mark.parametrize("lost", ["", "CLOUDNC"])
def test_tiles_that_prepare_their_own_files_meet_a_whole_domain_from_the_same(tmp_path, capsys, lost):
    """The first whole run starts from files of its own, equal to rounding only: the judge starts from the tiles' files."""
    program = tmp_path / "gpuwm"
    program.write_text(PROGRAM.format(python=sys.executable, lost=lost))
    program.chmod(0o755)
    call = ["--gpuwm", str(program), "--door", "nest", "--radiation", "rte-rrtmgp", "--out", str(tmp_path / "out")]
    for name in ("wrf", "case", "gfs", "geog"):
        call += [f"--{name}", str(tmp_path)]
    assert every_door.main(call) == bool(lost)
    said = capsys.readouterr().out
    assert ("1 of 6 arrays differ, the first wrfout_d01_2024-05-21_18_00_45/CLOUDNC" in said) == bool(lost), said
    assert ("GREEN: 2 of 2" in said) == (not lost)


def test_the_files_of_one_domain_and_of_nests_are_found_where_each_run_leaves_them(tmp_path):
    """Red before: a single domain in tiles was called unproven, its files lie beside the run and not under ``chain``."""
    doors = every_door.Doors(SimpleNamespace(gfs=tmp_path, geog=tmp_path), tmp_path)
    with pytest.raises(RuntimeError, match="no prepared files"):
        doors.again(tmp_path)
    for name, words, files in (("one", "authority", "prepared"), ("nests", "chain/gfs-hierarchy", "chain/gfs-hierarchy")):
        (tmp_path / name / words).mkdir(parents=True)
        (tmp_path / name / words / "experiment.toml").write_text('[shared]\nnz = 49\n[tiles]\nmode = "on"\n\n[[domain]]\nnx = 9\n')
        call = doors.again(tmp_path / name)
        assert call[1].read_text() == '[shared]\nnz = 49\n[[domain]]\nnx = 9\n\n[tiles]\nmode = "off"\n'
        assert call[call.index("--prepared-root") + 1] == tmp_path / name / files
        assert call[call.index("--wps-namelist") + 1] == tmp_path / name / words / "namelist.wps"
