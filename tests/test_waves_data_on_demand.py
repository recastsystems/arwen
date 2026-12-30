"""The wave data bridge is staged on demand from the release bundle.

Breakage this prevents (3.0.0 lakes cut, 2026-11-10): from the README's pip install, `gpuwm go --waves on` stopped
with "rw_waves_data is required" because this door looked for the bridge and never asked for the on-demand fetch
that the coupled-preparation door beside it already used. CPU only: the ladder and the fetch are stubbed.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from gpuwm import bridges
from gpuwm.ocean.waves import data as waves_data


def test_absent_bridge_is_fetched_on_demand_then_found(monkeypatch, tmp_path):
    staged = tmp_path / bridges.executable_name("rw_waves_data")
    asked = []

    def find_artifact(env_var, filename, **_):
        assert env_var == "GPUWM_RW_WAVES_DATA"
        return staged if asked else None

    monkeypatch.setattr(bridges, "find_artifact", find_artifact)
    monkeypatch.setattr(bridges, "fetch_on_demand", lambda artifact: asked.append(artifact) or True)
    assert waves_data.native_binary() == staged
    assert asked == ["rw_waves_data"]


def test_found_bridge_is_not_fetched(monkeypatch, tmp_path):
    staged = tmp_path / "rw_waves_data"
    monkeypatch.setattr(bridges, "find_artifact", lambda *a, **k: staged)
    monkeypatch.setattr(bridges, "fetch_on_demand", lambda artifact: pytest.fail("fetched a bridge that was found"))
    assert waves_data.native_binary() == staged


def test_failed_fetch_names_fetch_bridges(monkeypatch):
    monkeypatch.setattr(bridges, "find_artifact", lambda *a, **k: None)
    monkeypatch.setattr(bridges, "fetch_on_demand", lambda artifact: False)
    with pytest.raises(FileNotFoundError, match="gpuwm fetch-bridges"):
        waves_data.native_binary()


# ---------------------------------------------------------------------------------------------------------------------
# The files the wave preparation fetches, from servers that answer badly.  Breakage these prevent (30 Dec 2026): NOAA's
# server for the sea floor file took connections and sent nothing, and a forecast with waves on sat over half an hour at
# "initializing domains".  No network: a program named curl, first on the path, plays the servers.

FAKE_CURL = '''#!{python}
import json, os, re, sys, time
place = os.environ["FAKE_SERVERS"]
args = sys.argv[1:]
url, out = args[-1], args[args.index("--output") + 1]
begin = end = None
if "--range" in args:
    begin, end = (int(v) if v else None for v in args[args.index("--range") + 1].split("-"))
host = url.split("/")[2]
server = json.load(open(place + "/servers.json"))[host]
def note(what):
    with open(place + "/calls.txt", "a") as f:
        f.write(json.dumps([host, what, os.getpid(), time.time(), url]) + "\\n")
note("open")
try:
    if server["how"] == "silent":
        time.sleep(600)
    if server["how"] == "code":
        print(server["code"], end=""); sys.stderr.write("curl: (22) The requested URL returned error\\n"); sys.exit(22)
    time.sleep(0.05)
    if server["how"] == "cells":
        import netCDF4, numpy as np
        s, n, w, e = map(int, re.search(r"z%5B(\\d+):(\\d+)%5D%5B(\\d+):(\\d+)%5D", url).groups())
        with netCDF4.Dataset(out, "w", format="NETCDF3_CLASSIC") as d:
            y, x = np.arange(s, n + 1), np.arange(w, e + 1)
            d.createDimension("latitude", len(y)); d.createDimension("longitude", len(x))
            d.createVariable("latitude", "f8", ("latitude",))[:] = -90 + (y + .5) / 60
            d.createVariable("longitude", "f8", ("longitude",))[:] = (x + .5) / 60
            d.createVariable("z", "f4", ("latitude", "longitude"))[:] = -(y[:, None] % 977) - (x[None, :] % 991) / 1024 - 1
    else:
        data = open(server["file"], "rb").read()
        if begin is not None:
            data = data[begin:end + 1]
            short = place + "/short"
            if begin and os.path.exists(short):
                os.unlink(short); data = data[:-7]
        open(out, "wb").write(data)
    print(206, end="")
finally:
    note("close")
'''


@pytest.fixture
def servers(monkeypatch, tmp_path):
    """Play the servers: ``play(host={"how": ...})``; ``calls()``: the connections made; the programs come from the build."""
    if os.name == "nt":
        pytest.skip("the program that plays the servers is a script")
    pytest.importorskip("netCDF4")
    place = tmp_path / "servers"; (place / "bin").mkdir(parents=True)
    script = place / "bin" / "curl"; script.write_text(FAKE_CURL.replace("{python}", sys.executable)); script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{place / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SERVERS", str(place))

    class Servers:
        folder = place

        def play(self, **hosts):
            (place / "servers.json").write_text(json.dumps({NAMES[k]: v for k, v in hosts.items()}))
            (place / "calls.txt").write_text("")

        def calls(self, host=None):
            rows = [json.loads(line) for line in (place / "calls.txt").read_text().splitlines()]
            return [row for row in rows if host is None or row[0] == NAMES[host]]

        def most_at_once(self, host):
            now = most = 0
            for _, what, *_ in sorted(self.calls(host), key=lambda row: row[3]):
                now += 1 if what == "open" else -1
                most = max(most, now)
            return most

    return Servers()


NAMES = {"noaa": "www.ngdc.noaa.gov", "second": "oceanwatch.pifsc.noaa.gov", "ndbc": "www.ndbc.noaa.gov",
         "forecast": "noaa-gfs-bdp-pds.s3.amazonaws.com"}
STATIONS = "# id|owner|type|hull|name|payload|location|tz|f|n\n42001|N|b||Mid Gulf||25.926 N 89.662 W (x)|C| |\n"


def _program(name, variable):
    found = bridges.find_artifact(variable, bridges.executable_name(name), crate_relative="tools/waves_data")
    if found is None:
        pytest.skip(f"{name} is not built")
    return Path(found)


def _catalog(tmp_path, **bathymetry):
    from gpuwm.ocean import automatic
    catalog = json.loads(Path(automatic.__file__).with_name("coupled_sources.v1.json").read_text())
    row = catalog["bathymetry"]
    row.update({"silent_seconds": 2, "range_chunk_bytes": 1024, **bathymetry}); row["region"]["silent_seconds"] = 2
    path = tmp_path / "catalog.json"; path.write_text(json.dumps(catalog))
    return path


def _prepare(tmp_path, catalog, bounds, **more):
    """The coupled preparation on a plain grid: (exit code, its lines, seconds)."""
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"output": str(tmp_path / "out"), "input_cache": str(tmp_path / "cache"), "source_catalog": str(catalog),
                                   "start": "2026-12-30T00:00:00+00:00", "end": "2026-12-30T03:00:00+00:00", "stations": "auto", "threads": 16,
                                   "grid": {"kind": "latlon", "bounds": bounds, "resolution_degrees": 0.1}, **more}))
    began = time.monotonic()
    done = subprocess.run([str(_program("rw_waves_coupled_prepare", "GPUWM_RW_WAVES_COUPLED_PREPARE")), str(request)],
                          capture_output=True, text=True, timeout=120)
    return done.returncode, done.stderr.splitlines(), time.monotonic() - began


def test_a_silent_server_is_given_up_and_the_second_gives_the_box(servers, tmp_path):
    import netCDF4
    import numpy as np
    stations = servers.folder / "stations.txt"; stations.write_text(STATIONS)
    servers.play(noaa={"how": "silent"}, second={"how": "cells"}, ndbc={"how": "file", "file": str(stations)}, forecast={"how": "code", "code": 404})
    catalog = _catalog(tmp_path)
    # Across Greenwich, where the second server's row of cells ends.
    code, lines, seconds = _prepare(tmp_path, catalog, [-3.0, 50.0, 6.0, 57.0])
    assert code == 1 and seconds < 40
    assert len([c for c in servers.calls("noaa") if c[1] == "open"]) == 1, "a server that sends nothing is asked once"
    assert servers.most_at_once("second") <= 4
    assert any("fetching the sea floor from www.ngdc.noaa.gov" in line for line in lines)
    assert any("trying oceanwatch.pifsc.noaa.gov" in line for line in lines)
    kept = tmp_path / "cache" / "bathymetry" / "etopo2022-60s_-4_7_49_58.nc"
    with netCDF4.Dataset(kept) as d:
        d.set_auto_mask(False)
        lat, lon, z = d["lat"][:], d["lon"][:], d["z"][:]
    assert z.shape == (9 * 60, 11 * 60) and np.all(np.diff(lon) > 0)
    assert abs(lon[0] - (-4 + .5 / 60)) < 1e-9 and abs(lat[0] - (49 + .5 / 60)) < 1e-9
    y, x = np.arange(139 * 60, 148 * 60), np.arange(-4 * 60, 7 * 60) % 21600
    assert np.array_equal(z, (-(y[:, None] % 977) - (x[None, :] % 991) / 1024 - 1).astype("f4"))
    # The forecast's own files are not there: the first of them is named.
    assert "wave and wind forecast" in lines[-1] and "answered 404" in lines[-1]
    # What is kept is not asked for again: neither the box nor the station table.
    before = [len(servers.calls(h)) for h in ("noaa", "second", "ndbc")]
    _prepare(tmp_path, catalog, [-3.0, 50.0, 6.0, 57.0])
    assert [len(servers.calls(h)) for h in ("noaa", "second", "ndbc")] == before


def test_when_no_server_answers_one_sentence_says_what_to_do(servers, tmp_path):
    servers.play(noaa={"how": "silent"}, second={"how": "code", "code": 503})
    code, lines, seconds = _prepare(tmp_path, _catalog(tmp_path), [-95.0, 22.0, -85.0, 29.0])
    assert code == 1 and seconds < 60
    last = lines[-1]
    for words in ("the sea floor", "ETOPO_2022_v1_60s_N90W180_bed.nc", "https://www.ngdc.noaa.gov/", "sent nothing for 2 s",
                  "oceanwatch.pifsc.noaa.gov", "GPUWM_WAVES_BATHYMETRY=FILE", "GPUWM_WAVES_STATIONS=FILE"):
        assert words in last, words
    assert servers.most_at_once("second") <= 4


def test_the_second_server_is_not_asked_where_its_field_is_the_ice(servers, tmp_path):
    servers.play(noaa={"how": "code", "code": 503}, second={"how": "cells"})
    code, lines, _ = _prepare(tmp_path, _catalog(tmp_path, silent_seconds=30), [-60.0, 62.0, -50.0, 66.0])
    assert code == 1 and "ice surface" in lines[-1] and "answered 503" in lines[-1]
    assert not servers.calls("second") and len(servers.calls("noaa")) == 8, "four tries, one after the other"


def test_the_whole_file_comes_in_parts_and_is_asked_for_once(servers, tmp_path):
    data = bytes(range(256)) * 80 + b"end"
    whole = servers.folder / "whole.nc"; whole.write_bytes(data)
    servers.play(noaa={"how": "file", "file": str(whole)})
    (servers.folder / "short").write_text("")  # one part ends early
    row = json.loads(_catalog(tmp_path, expected_bytes=len(data), sha256=hashlib.sha256(data).hexdigest()).read_text())["bathymetry"]
    program = _program("rw_waves_data", "GPUWM_RW_WAVES_DATA")

    def stage(folder, row=row):
        request = tmp_path / "stage.json"
        request.write_text(json.dumps({"operation": "stage", "output": str(folder), "start": "2026-12-30T00:00:00+00:00",
                                       "end": "2026-12-30T00:00:00+00:00", "stations": [], "sources": [row], "threads": 16}))
        subprocess.run([str(program), str(request)], capture_output=True, text=True, timeout=120)
        return json.loads((folder / "ACQUIRED.json").read_text())["files"][0]

    assert stage(tmp_path / "a")["sha256"] == row["sha256"]
    assert (tmp_path / "a" / row["path"]).read_bytes() == data
    assert servers.most_at_once("noaa") <= 4 and len(servers.calls("noaa")) == 2 * (21 + 1)
    # There already, fetched or laid by hand: not asked for.
    servers.play(noaa={"how": "code", "code": 503})
    assert stage(tmp_path / "a")["reused"]
    (tmp_path / "b").mkdir(); (tmp_path / "b" / row["path"]).write_bytes(data)
    assert stage(tmp_path / "b")["laid_by_hand"] and not servers.calls()
    # Another file in its place is named, and left alone.
    (tmp_path / "b" / row["path"]).write_bytes(b"x" * len(data))
    assert "remove it" in stage(tmp_path / "b")["error"] and not servers.calls()
    # The parts an earlier try has left are not asked for either.
    servers.play(noaa={"how": "file", "file": str(whole)})
    (tmp_path / "d").mkdir()
    for k in range(20):
        (tmp_path / "d" / f"etopo2022-bed-60s.part-{k * 1024}-{k * 1024 + 1023}").write_bytes(data[k * 1024:(k + 1) * 1024])
    assert stage(tmp_path / "d")["sha256"] == row["sha256"]
    assert len(servers.calls("noaa")) == 2 and not list((tmp_path / "d").glob("*part-*"))
    # Another file from the server is not kept.
    servers.play(noaa={"how": "file", "file": str(whole)})
    assert "another checksum" in stage(tmp_path / "c", {**row, "sha256": "0" * 64})["error"]
    assert not (tmp_path / "c" / row["path"]).exists()


def test_the_start_shows_what_is_fetched_and_fails_with_the_sentence(monkeypatch, tmp_path, capfd):
    from gpuwm import progress
    from gpuwm.ocean import automatic
    program = tmp_path / "program.py"
    program.write_text("import sys\nprint('report')\nprint('waves: fetching the sea floor from a.b: 8 of 491 MB', file=sys.stderr)\n"
                       "print('the sea floor could not be fetched', file=sys.stderr)\nsys.exit(1)\n")
    shown = []
    monkeypatch.setattr(progress, "_STAGE", None)
    progress.at_stage(shown.append, "build-domain-tree")
    with pytest.raises(RuntimeError, match="^waves: the sea floor could not be fetched"):
        automatic.run_preparation(sys.executable, program, tmp_path / "prepare.log")
    assert shown == ["fetching the sea floor from a.b: 8 of 491 MB", "build-domain-tree"]
    assert "8 of 491 MB" in capfd.readouterr().err
    assert (tmp_path / "prepare.log").read_text().count("\n") == 3


def test_the_terminal_and_the_run_page_get_the_words(monkeypatch, tmp_path):
    """The forecast runs behind a supervisor and its own output goes to a file: the heartbeat's stage is what is shown."""
    import io
    from gpuwm import progress, runtime, supervisor
    monkeypatch.setattr(progress, "_STAGE", None)
    beat = supervisor.RuntimeHeartbeat(tmp_path / "run-progress.json", run_id="a", config_sha256="b" * 64,
                                       started_at_utc="2026-12-30T09:00:00+00:00")
    terminal = io.StringIO()
    show = progress.ForecastProgress(stream=terminal)
    runtime._preparation_progress(beat, "build-domain-tree")
    for words in ("fetching the sea floor from www.ngdc.noaa.gov: 76 of 491 MB", None):
        progress.inside_stage(words)
        deadline = time.monotonic() + 10
        want = "preparing:" + ("build-domain-tree" if words is None else "fetching-the-sea-floor-from-www.ngdc.noaa.gov-76-of-491-MB")
        while (seen := supervisor.read_heartbeat(tmp_path / "run-progress.json")) is None or seen.status != want:
            assert time.monotonic() < deadline, seen
            time.sleep(0.02)
        show(seen)
    lines = terminal.getvalue().splitlines()
    assert lines[0].startswith("Preparing: fetching the sea floor from www.ngdc.noaa.gov 76 of 491 MB")
    assert lines[1].startswith("Preparing: initializing domains")
