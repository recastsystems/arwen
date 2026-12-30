"""With ``GPUWM_OFFLINE=1`` nothing is asked for on another computer, and what is missing is said with its own command."""
import ast
import http.client
import inspect
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import numerics, offline, preparation_assets, rustwx_fetch, table_assets, tables

STAGE = preparation_assets.stage_tables_for_run      # the suite replaces both for every other test
RUN_PROCESS = rustwx_fetch._run_process


@pytest.fixture
def bare(tmp_path, monkeypatch):
    """An empty home, no network allowed, and a socket that would tell."""
    for name in list(os.environ):
        if name.startswith("GPUWM_") and ("TABLE" in name or "SOURCE" in name):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("GPUWM_OFFLINE", "1")

    def asked(self, address):
        raise AssertionError(f"the network was asked: {address}")
    monkeypatch.setattr(socket.socket, "connect", asked)
    return tmp_path


def _families() -> list[str]:
    """Every family gpuwm/tables.py knows, read from it, so that a new one is tested without a line here."""
    known = set(tables.DOWNLOADED_FAMILIES) | {row["family"] for row in tables._manifest()}
    for function in (tables._families, tables._files):
        for node in ast.walk(ast.parse(inspect.getsource(function))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value not in known:
                try:
                    if tables._files(node.value, {}):
                        known.add(node.value)
                except Exception:  # noqa: BLE001 - a word of that function that is no family
                    continue
    return sorted(known)


def test_the_families_are_found():
    assert {"tempo", "ishmael", "rcon", "thompson", "thompson28", "thompson38", "thompson-fork"} <= set(_families())


@pytest.mark.parametrize("family", _families())
def test_a_missing_set_names_its_own_scheme(family, bare):
    try:
        tables.ensure([family])
    except (table_assets.TableAssetError, OSError, ValueError, RuntimeError) as error:
        said = " ".join(str(error).split())
        commands = re.findall(r"`(gpuwm fetch-tables[^`]*)`", said) or re.findall(
            r"gpuwm fetch-tables(?: --[a-z]+ \S+)*", said)
        assert commands, said
        for command in commands:
            named = re.search(r"--(?:schemes )?([\w,-]+)", command)
            assert named and family in named.group(1).split(","), f"{family}: {command!r} in {said}"
    else:   # in the package, or (satmedmf's) worked out where it is loaded
        assert family == "satmedmf" or all(item.path.is_file() for item in tables._files(family, {}))


def test_a_connection_to_another_computer_is_not_opened(bare, monkeypatch):
    monkeypatch.setattr(http.client.HTTPConnection, "connect", http.client.HTTPConnection.connect)
    offline.install()
    from urllib.error import URLError
    from urllib.request import urlopen

    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    for url in ("http://example.invalid/x", "https://example.invalid/x"):
        with pytest.raises(URLError, match="GPUWM_OFFLINE is set, so example.invalid is not asked"):
            urlopen(url)
    with pytest.raises(AssertionError, match="the network was asked"):   # this computer's own server is
        urlopen("http://127.0.0.1:9/x")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")   # a proxy here leads to the others
    with pytest.raises(URLError, match="GPUWM_OFFLINE is set"):
        urlopen("http://example.invalid/x")


def test_the_package_sets_it_for_every_process():
    code = "import gpuwm, http.client; print(getattr(http.client.HTTPConnection.connect, '_gpuwm_offline', False))"
    for value, expected in (("1", "True"), ("", "False")):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                             cwd=Path(__file__).resolve().parents[1], env={**os.environ, "GPUWM_OFFLINE": value})
        assert out.stdout.strip() == expected


def test_the_transfer_program_is_not_started_and_nothing_waits(bare, monkeypatch):
    from gpuwm import fetch_endpoints

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("started"))
    for command in (["rw_fetch", "fetch"], ["rw_fetch", "asset", "--url", "https://example.invalid/x"]):
        with pytest.raises(rustwx_fetch.RwFetchError, match="GPUWM_OFFLINE is set") as refused:
            RUN_PROCESS(command, what=command[1])
        assert not refused.value.transient
    assert fetch_endpoints.retry_delay(ConnectionResetError(), 1, wait_limit_s=30) is None
    monkeypatch.setattr(fetch_endpoints, "object_answer", lambda url, **k: None)
    assert fetch_endpoints.settled_object_answer("https://example.invalid/x", sleep=lambda s: pytest.fail("waited")) is None
    said = fetch_endpoints.ladder_refusal("GFS: gfs.t00z", [])
    assert said.startswith("GFS: gfs.t00z is not on this computer and GPUWM_OFFLINE is set") and "--prefetch" in said


def _tempo_run(monkeypatch):
    items = [tables.TableFile("tempo", Path.home() / ".gpuwm/tables/tempo-v3/a.dat", 900_000_000, "0" * 64)]
    monkeypatch.setattr(tables, "not_yet_here", lambda experiment: tuple(items))
    return items


def test_without_a_connection_the_refusal_comes_before_the_weather(bare, monkeypatch):
    _tempo_run(monkeypatch)
    said = []
    dry = SimpleNamespace(start_time=None, root=SimpleNamespace(run=SimpleNamespace()))     # no ocean and no waves
    refusal = STAGE(dry, say=said.append, beside=True)
    assert "gpuwm fetch-tables --schemes tempo" in refusal and "GPUWM_OFFLINE" in refusal


def test_a_full_disk_is_said_before_anything_is_fetched(tmp_path, monkeypatch):
    import shutil

    monkeypatch.setenv("HOME", str(tmp_path))
    _tempo_run(monkeypatch)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(total=1, used=1, free=5_000_000))
    monkeypatch.setattr(preparation_assets, "_stage_families", lambda families: pytest.fail("fetched"))
    refusal = STAGE(SimpleNamespace(), say=lambda line: None, beside=True)
    assert "a.dat" in refusal and "900 MB" in refusal and "5 MB left" in refusal


def test_a_downloaded_set_loads_beside_the_weather_and_a_made_one_before(tmp_path, monkeypatch):
    import threading

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("GPUWM_OFFLINE", raising=False)
    made = tables.TableFile("thompson", tmp_path / "b.dat", 1, "0" * 64)
    items = (*_tempo_run(monkeypatch), made)
    monkeypatch.setattr(tables, "not_yet_here", lambda experiment: items)
    go, asked, said = threading.Event(), [], []

    def stage(families):
        if "tempo" in families:
            assert go.wait(20)
        asked.append(families)
    monkeypatch.setattr(preparation_assets, "_stage_families", stage)
    assert STAGE(SimpleNamespace(), say=said.append, beside=True) is None
    assert asked == [("thompson",)] and "beside the weather" in said[1] and "900 MB" in said[1]
    assert STAGE(SimpleNamespace(), say=said.append, beside=True) is None
    go.set()
    for thread in threading.enumerate():
        if thread.name == "gpuwm-tables":
            thread.join(20)
    assert asked.count(("tempo",)) == 1   # a second door of the same run does not load it again


def test_the_corrected_table_counts_as_missing(tmp_path, monkeypatch):
    from gpuwm import tempo_assets

    monkeypatch.setenv("GPUWM_TEMPO_TABLE_ROOT", str(tmp_path))
    monkeypatch.delenv("GPUWM_TEMPO_SNOW_MOMENTS", raising=False)
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    assert tempo_assets.corrected_missing() is None
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    path, asset = tempo_assets.corrected_missing()
    assert path == tmp_path / tempo_assets.TEMPO_SNOW_MOMENTS_DIR / asset.filename
    path.parent.mkdir()
    path.write_bytes(b"x")
    assert tempo_assets.corrected_missing() is None
    path.unlink()
    monkeypatch.setenv("GPUWM_TEMPO_SNOW_MOMENTS", "upstream")
    assert tempo_assets.corrected_missing() is None


def test_prefetch_asks_for_the_tables_of_the_configuration(tmp_path, monkeypatch):
    from gpuwm import experiment as loader, prefetch

    experiment, asked = SimpleNamespace(), []
    monkeypatch.setattr(loader, "load_experiment", lambda path: experiment)
    monkeypatch.setattr(preparation_assets, "stage_tables_for_run", lambda exp, say: asked.append(exp))
    job = prefetch._tables_job(tmp_path / "c.toml", ["gpuwm"], roots=[], skip=[])
    job.run()
    assert asked == [experiment] and job.label == "lookup tables (fetch-tables)"


def test_the_cam_set_and_the_ocean_month_belong_to_the_start(bare, monkeypatch):
    from datetime import datetime

    from gpuwm import start_beside

    monkeypatch.setattr(http.client.HTTPConnection, "connect", http.client.HTTPConnection.connect)
    offline.install()
    monkeypatch.setenv("GPUWM_OCEAN_CACHE", str(bare / "ocean"))
    assert {item.scheme for item in tables.not_yet_here({"ra_lw_physics": 3})} == {"cam3"}
    assert not tables.not_yet_here({"ra_lw_physics": 1})

    def experiment(**run):
        return SimpleNamespace(root=SimpleNamespace(run=SimpleNamespace(**{
            "sf_ocean_physics": 2, "ocean_analysis": "", "ocean_z": (), "ocean_mld_climatology": "woa18", **run})))
    start = datetime(2026, 9, 1)
    name, fetch = start_beside._ocean_month(experiment(), start)
    assert "month 09" in name
    with pytest.raises(RuntimeError, match="GPUWM_OFFLINE is set|gpuwm fetch-tables --ocean"):
        fetch()
    for other in ({"sf_ocean_physics": 0}, {"sf_ocean_physics": 1}, {"ocean_analysis": "x.nc"}, {"ocean_mld_climatology": "configured_uniform_mld"}):
        assert start_beside._ocean_month(experiment(**other), start) is None


def _geography(folder):
    from gpuwm import geog_area
    from urllib.request import urlopen
    geog_area._get("https://example.invalid/x.tar", 0, 9, urlopen)


def _data_store_index(folder):
    from gpuwm import data_store_fetch
    data_store_fetch._http_get("https://example.invalid/x.idx")


def _hugging_face(folder):
    from gpuwm import hf_fetch
    hf_fetch._download_range(hf_fetch._Transport("somebody/something", 1), "https://example.invalid/x", folder / "x.part", 0, 9, 10)


def _rivers(folder):
    from gpuwm.hydro import acquire
    acquire._download("https://example.invalid/x.zip", folder / "x.zip")


def _href_member(folder):
    from gpuwm.ncep_suite import href_members
    href_members.get("https://example.invalid/x.grib2", href_members.Governor(0), rng=(0, 9))


def _verification(folder):
    from gpuwm.verify.ensemble import grib
    grib.get("https://example.invalid/x.grib2")


def _twentieth_century(folder):
    """No service is asked, and none is written down as down: the next start with a connection asks it."""
    from gpuwm import cf_archive_fetch
    url = "https://example.invalid/thredds/ncss/grid/x/air.1925.nc?var=air"
    try:
        cf_archive_fetch._obtain(url, folder / "air.nc", {}, variable="air")
    finally:
        assert cf_archive_fetch.service_down_left(url) <= 0


def _copernicus(folder):
    from gpuwm import era5_acquisition
    era5_acquisition._client(print)


def _soil_copy(folder):
    from gpuwm.static import highres_fetch
    highres_fetch._s3_urlopen("s3://somebody/x.tif", 0)


@pytest.mark.parametrize("ask", [_geography, _data_store_index, _hugging_face, _rivers, _href_member, _verification,
                                 _twentieth_century, _copernicus, _soil_copy])
def test_no_fetch_waits_for_an_answer_nobody_was_asked_for(ask, bare, monkeypatch):
    import time

    monkeypatch.setattr(http.client.HTTPConnection, "connect", http.client.HTTPConnection.connect)
    offline.install()
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setattr(time, "sleep", lambda seconds: pytest.fail(f"waited {seconds} s"))
    with pytest.raises((OSError, RuntimeError, ValueError), match="GPUWM_OFFLINE"):
        ask(bare)


def test_a_connection_that_was_not_opened_is_known_inside_what_was_made_of_it():
    from urllib.error import URLError

    from gpuwm import fetch_endpoints

    plain, wrapped = offline.NotAsked("not asked"), URLError(offline.NotAsked("not asked"))
    try:
        raise RuntimeError("the file could not be fetched") from wrapped
    except RuntimeError as error:
        made = error
    for error in (plain, wrapped, made):
        assert offline.refused(error) and fetch_endpoints.retry_delay(error, 1, wait_limit_s=60.0) is None
    for error in (None, ConnectionResetError("reset"), URLError("no route"), URLError(TimeoutError())):
        assert not offline.refused(error)
    assert fetch_endpoints.retry_delay(ConnectionResetError("reset"), 1, wait_limit_s=60.0) == 2.0
