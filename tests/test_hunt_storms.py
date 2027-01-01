"""The door to the storm finder (gpuwm/hunt_storms.py), with a program that stands in for it."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from gpuwm import hunt_storms
from gpuwm.hunt_plan import HuntStop

STAND_IN = r'''
import json, os, sys, time
from pathlib import Path
here = Path(__file__).parent
if sys.argv[1:] == ["--storms", "--abi"]:
    print((here / "abi").read_text())
    sys.exit(0 if (here / "abi").read_text().startswith("gpuwm") else 2)
request = json.loads(Path(sys.argv[2]).read_text())
said = json.loads((here / "says.json").read_text())
(here / "asked.json").write_text(json.dumps({**request, "nice": os.nice(0) if os.name == "posix" else 19, "pid": os.getpid()}))
print("PROGRESS 1 of 2", file=sys.stderr, flush=True)
time.sleep(said.get("waits", 0))
print(said.get("stderr", ""), file=sys.stderr)
print(json.dumps(said["answer"]) if "answer" in said else said.get("stdout", ""))
sys.exit(said.get("code", 0))
'''

STORM = {
    "id": "S1", "score": 94.2, "turns": "cyclonic", "sign": 1, "asked": None, "by_hand": False, "fit": None, "covered_by": None,
    "first": "2024-05-25T22:40:00Z", "last": "2024-05-26T02:55:00Z",
    "peak": {"time": "2024-05-26T01:20:00Z", "lat": 33.7123, "lon": -97.2412, "words": "14 km NW of Gainesville, Texas"},
    "most": {"uh_2_5km_m2s2": 412.3, "uh_0_3km_m2s2": 268.0, "updraft_ms": 48.2},
    "motion": {"towards": "E", "speed_ms": 11.2}}
STORMS = {
    "schema": "gpuwm.hunt-storms.v1", "unreadable": [], "storms": [STORM], "settings": {"min_uh": 75, "points": {"strength": 70.0, "lifetime": 30.0}},
    "forecast": {"name": "supercell1km", "dx_m": 1000.0, "first": "2024-05-25T21:00:00Z", "last": "2024-05-26T03:00:00Z", "interval_s": 300}}


@pytest.fixture
def program(tmp_path, monkeypatch):
    """A program in a folder with a space in its name; the function says what it answers."""
    folder = tmp_path / "a program"
    folder.mkdir()
    (folder / "stand-in.py").write_text(STAND_IN)
    (folder / "abi").write_text("gpuwm.storms.v1 find again look sum")
    monkeypatch.setenv("GPUWM_RW_STORMS", f'"{sys.executable}" "{folder / "stand-in.py"}"')
    hunt_storms._answers.cache_clear()

    def says(**what):
        (folder / "says.json").write_text(json.dumps(what))
        return folder

    return says


def test_the_storms_are_written_whole_with_the_forecasts_name(program, tmp_path):
    answer = {**STORMS, "forecast": {key: value for key, value in STORMS["forecast"].items() if key != "name"}}
    folder = program(answer=answer)
    files = [tmp_path / "supercell1km-go" / "run-20240525" / "wrfout" / f"wrfout_d01_2024-05-25_21_0{n}_00" for n in range(3)]
    found = hunt_storms.find(files, 1, [{"time": "2024-05-25T23:00:00Z", "lat": 33.0, "lon": -97.0}], tmp_path / "hunt" / "storms.json", edge_km=34.5)
    assert found["forecast"]["name"] == "supercell1km" and found["forecast"]["folder"] == str(files[0].parent)
    assert json.loads((tmp_path / "hunt" / "storms.json").read_text()) == found
    assert [path.name for path in (tmp_path / "hunt").iterdir()] == ["storms.json"]
    asked = json.loads((folder / "asked.json").read_text())
    assert (asked["do"], asked["files"], asked["edge_km"], asked["domain"]) == ("find", [str(path) for path in files], 34.5, 1)
    assert asked["at"][0]["lat"] == 33.0


def test_the_model_goes_before_the_quick_look(program):
    folder = program(answer={"looks": []})
    before = os.nice(0) if os.name == "posix" else 0
    assert hunt_storms.look({"files": []}) == {"looks": []}
    # 19 is the lowest there is: a suite that is started with nice 19 cannot go lower.
    assert json.loads((folder / "asked.json").read_text())["nice"] > before or before == 19
    hunt_storms.again({"files": []})
    asked = json.loads((folder / "asked.json").read_text())
    assert asked["do"] == "again" and (os.name != "posix" or asked["nice"] == before)


def test_what_the_program_cannot_do_is_one_sentence(program):
    program(answer={"error": "the forecast has 2 output files; at least 3 are needed to follow a storm"}, code=3)
    with pytest.raises(HuntStop) as stop:
        hunt_storms.find([], 1)
    assert str(stop.value) == "The forecast has 2 output files; at least 3 are needed to follow a storm." and stop.value.code == 2
    program(stdout="", stderr="--storms: the settings are wrong", code=2)
    with pytest.raises(HuntStop, match="The storm finder failed: --storms: the settings are wrong") as stop:
        hunt_storms.find([], 1)
    assert stop.value.code == 1
    program(stdout='{"storms": [', code=0)
    with pytest.raises(HuntStop, match="ended with code 0 and said nothing"):
        hunt_storms.find([], 1)


def test_an_older_program_and_none_at_all(program, tmp_path, monkeypatch, capsys):
    folder = program(answer={})
    (folder / "abi").write_text("usage: rw_wrfbatch STORE")
    hunt_storms._answers.cache_clear()
    with pytest.raises(HuntStop) as stop:
        hunt_storms.find([], 1)
    assert str(stop.value) == "The map program of this installation is older than this gpuwm: gpuwm fetch-bridges" and stop.value.code == 2
    monkeypatch.delenv("GPUWM_RW_STORMS")
    from gpuwm import rustwx

    monkeypatch.setattr(rustwx, "find_renderer", lambda: print("renderer: selected x\nwarning: y", file=sys.stderr))
    with pytest.raises(HuntStop, match="is not there: gpuwm fetch-bridges"):
        hunt_storms.find([], 1)
    assert capsys.readouterr().err == "warning: y\n"
    monkeypatch.undo()
    monkeypatch.delenv("GPUWM_RW_STORMS", raising=False)
    monkeypatch.setenv("GPUWM_RW_WRFBATCH", str(tmp_path / "nowhere"))
    with pytest.raises(HuntStop) as stop:
        hunt_storms.find([], 1)
    assert "names a missing file" in str(stop.value) and "\n" not in str(stop.value) and "matplotlib" not in str(stop.value)


@pytest.mark.skipif(os.name != "posix", reason="signals")
def test_a_stop_takes_the_program_with_it(program):
    folder = program(answer={}, waits=60)
    code = "from gpuwm import hunt_storms; hunt_storms.find([], 1)"
    # A suite that runs in the background of a shell has SIGINT ignored, and what it starts inherits that
    asks = subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.DEVNULL, start_new_session=True,
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler))
    asked, until = folder / "asked.json", time.monotonic() + 30
    while not asked.is_file() and time.monotonic() < until:
        time.sleep(0.05)
    time.sleep(0.2)
    pid = json.loads(asked.read_text())["pid"]
    asks.send_signal(signal.SIGINT)
    asks.wait(20)
    until = time.monotonic() + 10
    while time.monotonic() < until:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    pytest.fail("the program goes on alone")


def test_the_list():
    text = hunt_storms.say_list(STORMS, None)
    assert text.splitlines() == [
        "supercell1km, 1 km, 25 May 21:00 to 26 May 03:00 UTC, output every 5 min",
        "1 storm with a rotating updraft that a nest can follow, the best first.",
        "Score: 70 for strength, 30 for a long life, compared with the strongest one here.",
        "",
        " S1  score 94   14 km NW of Gainesville, Texas (33.71N 97.24W)",
        "     22:40 to 02:55 UTC (4 h 15 min), strongest 01:20, moving E at 11 m/s",
        "     rotation 412 m2/s2 (2-5 km up), 268 (0-3 km), updraft 48 m/s"]


def test_the_list_says_what_is_special_about_a_storm():
    south = {"time": "2024-05-26T01:20:00Z", "lat": -33.9, "lon": 151.2, "words": None}
    others = [
        {**STORM, "id": "S2", "score": 61.0, "turns": "other", "sign": -1, "covered_by": "S1", "peak": south},
        {**STORM, "id": "S3", "score": 12.0, "fit": "its rotation is weak: 61 m2/s2, at least 75"},
        *({**STORM, "id": f"S{n}", "score": 5.0} for n in range(4, 30)),
        {**STORM, "id": "P1", "score": 0.0, "by_hand": True, "asked": 1}]
    text = hunt_storms.say_list({**STORMS, "storms": [STORM, *others], "unreadable": ["wrfout_d01_a", "wrfout_d01_b"]}, None)
    assert "28 storms with a rotating updraft that a nest can follow (2 more are too weak, too short or too near an edge), the best first." in text
    assert "2 of its files cannot be read and were left out: wrfout_d01_a, wrfout_d01_b" in text
    assert " S2  score 61   33.90S 151.20E\n" in text and "turns the other way round" in text and "the nest of S1 has it too" in text
    assert " S3  score 12   no nest: its rotation is weak: 61 m2/s2, at least 75\n" in text
    assert " P1  score 0    the place you gave: 14 km NW of" in text
    assert " S9 " not in text and "and 21 with a lower score" in text


def test_the_list_says_what_would_be_run():
    stage = {"dx_m": 333.33, "box_km": 114.0, "nz": 64, "start": "2024-05-25T22:40:00Z", "end": "2024-05-26T02:55:00Z", "needs_gib": 5.9,
             "history_bytes": 21e9, "seconds": 840, "tiles": False}
    fine = {**stage, "stage": "fine", "dx_m": 111.11, "box_km": 45.0, "start": "2024-05-25T23:25:00Z", "needs_gib": 12.8, "history_bytes": 64e9,
            "seconds": 3480}
    nest = {"storm": "S1", "stages": [{**stage, "stage": "outer"}, fine], "why_grid": "111 m because your 16 GB card holds the whole 45 km box at it",
            "ends": "when S1 has had no rotating updraft for 45 min, at the latest 02:55 UTC", "seconds": 5100, "disk_bytes": 92e9}
    plan = {"nests": [nest], "card": {"assumed": False, "total_gib": 16.0}, "asked": {"minutes": None}, "disk_free_bytes": 412e9}
    lines = hunt_storms.say_list(STORMS, plan).splitlines()
    assert lines[8] == "It would run S1:"
    assert lines[9].split() == "outer nest 333 m, 114 x 114 km, 64 levels, 22:40 to 02:55 UTC 5.9 GB on the card 21 GB of files about 14 min".split()
    assert lines[10].index("GB on") == lines[9].index("GB on")
    assert lines[11] == "  111 m because your 16 GB card holds the whole 45 km box at it."
    assert lines[12] == "  With the maps in all about 1 h 25 min and 92 GB; 412 GB are free on this disk. (--minutes 60: at most 44 min and 46 GB)"
    alone = hunt_storms.say_list(STORMS, {**plan, "card": {"assumed": True, "total_gib": 16.0}, "asked": {"minutes": 60}})
    assert "This machine has no NVIDIA card; these numbers are for one with 16 GB." in alone and "--minutes" not in alone


@pytest.mark.parametrize("folder, name", [
    ("/data/supercell1km-go/run-20240525T210000Z/chain/run/wrfout", "supercell1km"), ("/cases/plains/run/forecast/chain/run/wrfout", "plains"),
    ("/x/my run/out", "my run"), ("/x/2024-05-25_21/wrfout", "x"), ("/x/hunt-storms/forecast/chain/run/wrfout", "storms"),
    ("/cases/plains-go/hunt-run-20240525T210000Z/forecast/chain/run/wrfout", "plains")])
def test_a_forecast_is_called_by_the_folder_that_says_something(folder, name):
    from pathlib import Path

    assert hunt_storms.name_of(Path(folder)) == name
