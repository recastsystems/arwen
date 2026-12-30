"""tools/battery/frontend_commands.py: the commands of a front end get the times and files of a short case, and a run that is carried on is compared."""
import json
from pathlib import Path
import sys

import pytest

netCDF4 = pytest.importorskip("netCDF4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "battery"))
import frontend_commands as tool  # noqa: E402

GRID = " e_we = 11,\n e_sn = 9,\n dx = 3000,\n ref_lat = 35.0,\n ref_lon = -97.0,\n"
WPS = "&share\n start_date = '2026-12-27_00:00:00',\n end_date = '2026-12-27_06:00:00',\n interval_seconds = 10800,\n/\n&geogrid\n" + GRID + "/\n"
INPUT = "&time_control\n run_hours = 6,\n history_interval = 60,\n restart_interval = 180,\n/\n&domains\n num_metgrid_levels = 34,\n num_metgrid_soil_levels = 9,\n/\n"
#: A program that leaves what a forecast leaves: a frame every three minutes, a checkpoint in the middle and one at the end.
PROGRAM = '''
import json, os, sys, netCDF4, numpy
from pathlib import Path
words = sys.argv[1:]
with open(os.environ["SEEN"], "a") as f: f.write(json.dumps(words) + "\\n")
if words[0] == "run":
    text = (Path(words[words.index("--met-em") + 1]) / "namelist.input").read_text()
    assert "run_minutes = 12" in text and "num_metgrid_levels = 5" in text and "num_metgrid_soil_levels = 2" in text, text
    out = Path(words[words.index("--outdir") + 1]); (out / "wrfout").mkdir(parents=True)
    carried = "--restart" in words
    if carried: assert "_18_06_00_" in words[words.index("--restart") + 1], words
    for minute in range(9 if carried else 0, 13, 3):
        with netCDF4.Dataset(out / f"wrfout/wrfout_d01_2024-05-21_18_{minute:02d}_00", "w") as f:
            f.createDimension("x", 2); f.createVariable("T", "f4", ("x",))[:] = minute + (OTHER if carried and minute == 12 else 0)
    for minute in (6, 12)[:None if os.environ.get("GPUWM_KEEP_CHECKPOINTS") == "9" else 0]:
        if minute == 12 or not carried: numpy.savez(out / f"gpuwmrst_d01_2024-05-21_18_{minute:02d}_00__ab.npz", u=numpy.arange(3.0))
    (out / "progress.jsonl").write_text('{"status": "SUCCESS"}')
    print("Timing for main: time")
'''


def command(case: Path, name: str, line: str, **files):
    (case / name).mkdir(parents=True)
    heads = "".join(f"# {place}: the file {f} in this folder\n" for f, (place, _) in files.items())
    (case / name / "command.sh").write_text(f"#!/bin/sh\n{heads}cd /data/run/model_run\ngpuwm {line}\n")
    for f, (_, text) in files.items():
        (case / name / f).write_text(text)


@pytest.mark.parametrize("other", [0, 1])
def test_a_run_and_its_restart_take_the_short_times_and_are_compared(tmp_path, monkeypatch, capsys, other):
    case, met = tmp_path / "commands/main-3km", tmp_path / "met/one"
    given = {"namelist.input": ("/data/run/model_run/met_em/namelist.input", INPUT), "check.namelist.wps": ("/data/run/check.namelist.wps", WPS)}
    run = "run \\\n  --met-em /data/run/model_run/met_em \\\n  --outdir /data/run/model_run/"
    command(case, "01-run", run + "seg001", **given)
    command(case, "02-run-restart", run + "seg002 \\\n  --restart /data/run/model_run/seg001/gpuwmrst_d01_2026-12-27_03_00_00__01.npz", **given)
    command(case, "03-fetch-prefetch", "fetch --prefetch /data/run/x.toml")
    met.mkdir(parents=True)
    (met / "namelist.wps").write_text(WPS)
    with netCDF4.Dataset(met / "met_em.d01.2024-05-21_18:00:00.nc", "w") as f:
        f.createDimension("num_metgrid_levels", 5); f.createDimension("x", 1)
        for name in ("ST000010", "ST010040"):
            f.createVariable(name, "f4", ("x",))
    program, seen = tmp_path / "program.py", tmp_path / "seen.txt"
    program.write_text(PROGRAM.replace("OTHER", str(other)))
    monkeypatch.setenv("SEEN", str(seen))
    words = [str(tmp_path / "commands"), "--met-em", str(tmp_path / "met"), "--geog", str(tmp_path), "--out", str(tmp_path / "out"), "--gpuwm", f"{sys.executable} {program}"]
    assert tool.main(words) == other
    said = capsys.readouterr().out
    state = json.loads((tmp_path / "out/state.json").read_text())
    assert state["main-3km/01-run"]["red"] == "" and bool(state["main-3km/02-run-restart"]["red"]) == bool(other), said
    assert ("every field, file and time: 1 of 3 arrays differ" if other else "every field, file and time: 3 arrays, 0 differ") in said, said
    assert state["main-3km/03-fetch-prefetch"]["said"].startswith("not run"), said
    assert len(seen.read_text().splitlines()) == 2                      # nothing that downloads was started
    tool.main(words)                                                    # a second call has nothing left to do
    assert len(seen.read_text().splitlines()) == 2


def test_the_commands_that_download_take_a_small_area():
    assert "nx = 60\nny = 60" in tool.smaller("x.toml", "nx = 291\nny = 150\n")
    assert "e_we = 61" in tool.smaller("x.wps", " e_we = 291,\n")
    box = json.dumps({"geometry": {"coordinates": [[[-103, 30], [-93, 30], [-93, 40], [-103, 40], [-103, 30]]]}})
    assert json.loads(tool.smaller("box.geojson", box))["geometry"]["coordinates"][0][0] == [-99.0, 34.0]
