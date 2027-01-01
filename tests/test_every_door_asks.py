"""Every place that can open a connection to another computer asks ``GPUWM_OFFLINE`` first (:mod:`gpuwm.offline`).

Two written lists stand beside this file, ``data/program-starts.txt`` and the one below of the libraries that can open a
connection.  The tests read the package's source and hold it against them: a new start of a program, or a new use of such a
library, fails here until it goes through :func:`gpuwm.offline.run` or is written down with the reason why it need not.
Nothing in this file opens a connection.
"""
import ast
import io
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import offline
from gpuwm.preparation_assets import stage_tables_for_run      # the suite puts a stand-in there

ROOT = Path(offline.__file__).resolve().parent.parent
LIST = Path(__file__).with_name("data") / "program-starts.txt"
AWAY = "https://archive.example/store"

_PROCESS = {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"}
_SYSTEM = re.compile(r"system|popen|startfile|posix_spawnp?|exec[lv]p?e?|spawn[lv]p?e?")
_ASYNC = {"create_subprocess_exec", "create_subprocess_shell"}
#: Programs whose business is another computer, whatever they are asked.
_FETCHERS = re.compile(r"curl|wget|pip|uv|uvx|conda|mamba|micromamba|aws|gsutil|gcloud|rclone|ssh|scp|sftp|rsync|apt|apt-get|hf|"
                       r"huggingface-cli|lftp|ftp|aria2c")
#: Libraries that can open a connection.  Those that go through ``http.client`` or a Python socket meet the question there;
#: they are listed all the same, since a client may wait and ask again in a way of its own.
_LIBRARIES = {
    "aiohttp", "asyncio", "boto3", "botocore", "cdsapi", "curl_cffi", "earth2studio", "earthaccess", "ecmwf",
    "ftplib", "fsspec", "gcsfs", "google", "grpc", "herbie", "httpx", "huggingface_hub", "intake", "nntplib", "obstore",
    "paramiko", "poplib", "pycurl", "pydap", "requests", "s3fs", "siphon", "smtplib", "socket", "ssl", "telnetlib",
    "tornado", "urllib3", "uvicorn", "websocket", "websockets", "xmlrpc", "zmq",
}
#: ``FILE: libraries  # why it is right``.
CONNECTIONS = """
gpuwm/cf_archive_fetch.py: boto3                  # offline.on() before the client is made
gpuwm/data_store_fetch.py: cdsapi                 # offline.refuse before the client is made
gpuwm/era5_acquisition.py: cdsapi                 # offline.refuse before the client is made
gpuwm/static/highres_fetch.py: boto3              # offline.refuse before the client is made
gpuwm/offline.py: socket                          # the question itself
gpuwm/core/multihost.py: socket                   # the user's own computers, which run one forecast together
gpuwm/earth2_diagnose_runner.py: earth2studio     # the question is put in at its start (_ask_no_other_computer)
gpuwm/earth2_diagnostic_runner.py: earth2studio   # the question is put in at its start
gpuwm/earth2_runner.py: earth2studio huggingface_hub  # the question is put in at its start
gpuwm/earth2_io.py: earth2studio                  # reads an array in memory
gpuwm/tc_tracks_gpu.py: earth2studio              # a tracker, no weights
gpuwm/fetch_endpoints.py: socket                  # the classes of its errors
gpuwm/gui/api.py: socket                          # this computer's name
gpuwm/gui/assistant/local.py: socket              # a free port of this computer
gpuwm/gui/auth.py: socket                         # the addresses this computer listens on
gpuwm/gui/server.py: socket                       # listens
gpuwm/ingest/boundary_stream.py: socket           # this computer's name
gpuwm/ingest/lake_state.py: socket                # http.client's connection, opened within a time
gpuwm/ingest/stream_resume.py: socket             # this computer's name
gpuwm/live/link.py: socket                        # the game's bridge at the address the user names, this computer when none
gpuwm/nwpsuite/hardware.py: socket                # this computer's name
gpuwm/ownership.py: socket                        # this computer's name
gpuwm/probe_connections.py: ssl                   # http.client's connection
gpuwm/report_bundle.py: socket                    # this computer's name
gpuwm/speedrun_cli.py: socket                     # this computer's name
gpuwm/start_files.py: socket ssl                  # the classes of its errors
gpuwm/static/kept_connections.py: socket          # closes http.client's connection
gpuwm/static/soilgrids_service.py: ssl            # the classes of its errors
gpuwm/timeline/ledger.py: socket                  # this computer's name
"""


class _Reader(ast.NodeVisitor):
    """The starts of programs in one file, by the function they stand in; ``asked`` are those of :mod:`gpuwm.offline`."""

    def __init__(self, source: str):
        self.source, self.place, self.starts, self.asked, self.words = source, [], Counter(), Counter(), {}
        self.libraries, self.names = set(), {}
        tree = ast.parse(source)
        for node in ast.walk(tree):     # the names first: a function may stand above the import it uses
            if isinstance(node, ast.Import):
                for name in node.names:
                    top = name.name.partition(".")[0]
                    self.names[name.asname or top] = name.name if name.asname else top
                    self.libraries |= {top} & _LIBRARIES
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                top = node.module.partition(".")[0]
                self.libraries |= {top} & _LIBRARIES
                for name in node.names:
                    self.names[name.asname or name.name] = f"{node.module}.{name.name}"
        self.visit(tree)

    def _scope(self, node):
        self.place.append(node.name)
        self.generic_visit(node)
        self.place.pop()

    def generic_visit(self, node):
        for field, value in ast.iter_fields(node):
            if field not in ("annotation", "returns"):      # a type starts nothing
                for child in value if isinstance(value, list) else [value]:
                    if isinstance(child, ast.AST):
                        self.visit(child)

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scope

    def _found(self, node, module, name):
        where = ".".join(self.place)
        if module == "gpuwm.offline" and name in ("run", "popen"):
            self.asked[where] += 1
        elif (module == "subprocess" and name in _PROCESS or module == "os" and _SYSTEM.fullmatch(name)
              or module == "asyncio" and name in _ASYNC or module == "pty" and name == "spawn"):
            self.starts[where] += 1
            self.words.setdefault(where, []).append(node)

    def visit_Attribute(self, node):
        # Every mention counts, not the calls alone: a start is handed on as a function too (runner=subprocess.run).
        if isinstance(node.value, ast.Name):
            self._found(node, self.names.get(node.value.id, ""), node.attr)
        self.generic_visit(node)

    def visit_Name(self, node):
        module, _, name = self.names.get(node.id, "").rpartition(".")
        if module and isinstance(node.ctx, ast.Load):
            self._found(node, module, name)


def _files():
    for folder in ("gpuwm", "tilestream"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            yield path.relative_to(ROOT).as_posix(), path


@pytest.fixture(scope="module")
def read():
    return {name: _Reader(path.read_text(encoding="utf-8")) for name, path in _files()}


def _listed() -> dict[str, tuple[str, int]]:
    out, reason = {}, None
    for line in LIST.read_text(encoding="utf-8").splitlines():
        if line.startswith("["):
            reason = line.strip("[]")
        elif line and not line.startswith("#"):
            place, _, count = line.partition(" ")
            assert reason and place not in out, line
            out[place] = (reason, int(count or 1))
    return out


def test_every_start_of_a_program_is_asked_about_or_written_down(read):
    """A new start fails here by itself: nobody has to remember this file."""
    found = {f"{name}::{where}": count for name, reader in read.items() if name != "gpuwm/offline.py"
             for where, count in reader.starts.items()}
    listed = {place: count for place, (_reason, count) in _listed().items()}
    new = sorted(place for place, count in found.items() if count > listed.get(place, 0))
    assert not new, ("these places start a program and nobody has asked GPUWM_OFFLINE: start it with gpuwm.offline.run or "
                     f"popen, or write it into {LIST.name} under the reason why it asks no other computer: {new}")
    gone = sorted(place for place, count in listed.items() if found.get(place, 0) < count)
    assert not gone, f"{LIST.name} names starts that are not there any more: {gone}"


def _constants(tree) -> set[str]:
    return {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}


def _function(name: str, where: str) -> ast.AST:
    node = ast.parse((ROOT / name).read_text(encoding="utf-8"))
    for part in filter(None, where.split(".")):
        node = next(child for child in ast.walk(node) if getattr(child, "name", None) == part
                    and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))
    return node


#: The programs of this package that can open a connection.
NETWORK = {*offline._WORKS_HERE, "rw_waves_data", "rw_waves_coupled_prepare", "public-aerosol-build", "rw_compare",
           "rw_icechunk"}
_MAY = ("asks before", "the user's own computers", "a look at the program itself", "works here")
#: The functions of this package that find a program which can open a connection.
_FINDS = {"find_nexrad_bin", "resolve_zarr_bin", "_rw_zarr", "find_fetch_bin", "require_compare_reference_bin", "native_track_binary"}


def _names(tree) -> set[str]:
    return ({node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            | {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)})


def test_a_start_written_down_as_local_names_no_program_that_fetches():
    """The reason beside a start is held against what stands in its function."""
    for place, (reason, _count) in _listed().items():
        if reason.startswith(_MAY):
            continue
        name, _, where = place.partition("::")
        node = _function(name, where)
        assert not _names(node) & _FINDS, f"{place} is written down as '{reason}' and starts {sorted(_names(node) & _FINDS)}"
        words = {Path(word).name for word in _constants(node) if len(word) < 60}
        fetchers = sorted(word for word in words if _FETCHERS.fullmatch(word))
        assert not fetchers, f"{place} is written down as '{reason}' and names {fetchers}"
        away = sorted(words & {"extract", "fetch", "probe", "latest", "live-fetch"} if words & NETWORK else ())
        assert not away, f"{place} is written down as '{reason}' and names {away} beside {sorted(words & NETWORK)}"


def test_a_start_that_asks_before_does_ask():
    """``[asks before: NAME]``: NAME stands in the function, or in one that is named with it."""
    seen = 0
    for place, (reason, _count) in _listed().items():
        if not reason.startswith("asks before"):
            continue
        name, _, where = place.partition("::")
        _, _, question = reason.partition(": ")
        call, _, elsewhere = question.partition(" in ")
        node = _function(name, elsewhere or where)
        calls = {ast.unparse(child.func) for child in ast.walk(node) if isinstance(child, ast.Call)}
        assert call in calls, f"{place}: {call} is not called in {elsewhere or where}"
        seen += 1
    assert seen


def test_a_start_that_works_here_names_such_a_word():
    seen = 0
    for place, (reason, _count) in _listed().items():
        if reason.startswith("works here"):
            name, _, where = place.partition("::")
            program, word = reason.partition(": ")[2].split()
            assert word in offline._WORKS_HERE[program].split() and word in _constants(_function(name, where)), place
            seen += 1
    assert seen


def test_every_library_that_can_open_a_connection_is_written_down(read):
    listed = {}
    for line in CONNECTIONS.strip().splitlines():
        entry, _, why = line.partition("#")
        name, _, libraries = entry.partition(":")
        assert why.strip(), line
        listed[name] = set(libraries.split())
    found = {name: reader.libraries for name, reader in read.items() if reader.libraries}
    new = {name: sorted(libraries - listed.get(name, set())) for name, libraries in found.items()
           if libraries - listed.get(name, set())}
    assert not new, f"new places that can open a connection; ask GPUWM_OFFLINE there and write them down: {new}"
    assert not {name for name, libraries in listed.items() if libraries - found.get(name, set())}


# ---- the programs of the source checkout

TOOLS = ROOT / "tools"
source_checkout = pytest.mark.skipif(not (TOOLS / "rustwx" / "crates").is_dir(), reason="needs the native sources")

#: ``PROGRAM: the file its first word is read in``.
SOURCES = {
    "rw_fetch": "rustwx/crates/rw-fetch/src/main.rs", "rw_nexrad": "rustwx/crates/rw-nexrad/src/main.rs",
    "rw_goes": "rustwx/crates/rw-goes/src/main.rs", "rw_odim": "rustwx/crates/rw-odim/src/bin/rw_odim.rs",
    "rw_radar_feeds": "rustwx/crates/rw-radar-feeds/src/bin/rw_radar_feeds.rs", "rw_zarr": "zarr_bridge/src/main.rs",
    "rw_nextgen_verify": "nextgen_verify/src/main.rs", "tc-verify": "tc-verify/src/main.rs",
    **{f"rw_{name}": f"rustwx/crates/rw-obs/src/bin/{name}.rs" for name in (
        "mrms", "stage4", "asos", "amv", "igra2", "ndbc", "gnssro", "wis2", "prepbufr", "madis", "airnow", "opera", "hail")},
}


@source_checkout
def test_the_words_that_work_here_are_words_of_the_program():
    assert set(SOURCES) == set(offline._WORKS_HERE)
    for program, words in offline._WORKS_HERE.items():
        text = (TOOLS / SOURCES[program]).read_text(encoding="utf-8")
        for word in words.split():
            assert f'"{word}"' in text or re.search(rf"^\s*{word.title()} \{{", text, re.MULTILINE), f"{program} {word}"


@source_checkout
def test_every_native_crate_that_can_open_a_connection_is_known():
    """A new crate with a network library, or one that starts curl, is a new door."""
    library = re.compile(r"^(ureq|reqwest|rw-http|hyper|attohttpc|curl|minreq|isahc|surf|tungstenite|tokio-tungstenite|suppaftp|"
                         r"ssh2|object_store|icechunk|opendal|aws-[a-z0-9-]+|rumqttc|quinn)(\.workspace)?\s*=", re.MULTILINE)
    starts = re.compile(r'Command::new\("(curl|wget|aws|gsutil|ssh|scp)"\)|TcpStream::connect|UdpSocket::bind')
    found = {path.parent.relative_to(TOOLS).as_posix() for path in TOOLS.rglob("Cargo.toml")
             if "vendor" not in path.parts and "target" not in path.parts
             and library.search(path.read_text(encoding="utf-8"))}
    found |= {re.sub(r"/src/.*", "", path.relative_to(TOOLS).as_posix()) for path in TOOLS.rglob("*.rs")
              if "vendor" not in path.parts and "target" not in path.parts
              and starts.search(path.read_text(encoding="utf-8", errors="replace"))}
    assert found == {
        "rustwx", "rustwx/crates/rw-http", "rustwx/crates/rustwx-models",       # the libraries themselves
        "rustwx/crates/rw-fetch", "rustwx/crates/rw-goes", "rustwx/crates/rw-nexrad", "rustwx/crates/rw-obs",
        "nextgen_verify", "tc-verify", "zarr_bridge",                           # offline._WORKS_HERE
        "rustwx/crates/rw-wrfbatch",                                            # rw_compare alone: --offline
        "rw_icechunk",                                                          # an s3:// store: output_formats
        "waves_data",                                                           # ocean.wave_inputs
        "aerosol_grid",                                                         # public_cumulus_aerosol
        "rustwx/crates/rw-sat", "nextgen_terrain",                              # started by nothing in the package
        "nextgen_hydrofabric",                                                  # its source-archive program alone: the same
        "rustwx/crates/netcdf-writer",                                          # its reader is given one address, on this computer (cf_archive_fetch)
        "rustwx/crates/rw-simradar",                                            # its own test asks its own server
    }


def test_no_file_of_the_package_names_the_programs_that_have_no_question():
    for name, path in _files():
        words = _constants(ast.parse(path.read_text(encoding="utf-8")))
        assert not words & {"rw_terrain", "rw_hydrofabric_source_archive", "rw_sat"}, name


# ---- the question at work

@pytest.fixture
def started(monkeypatch):
    """Every program that would have been started; none is."""
    commands = []

    class _Ended:
        returncode, stdout, stderr = 0, "{}", ""

        def __init__(self, command=(), **options):
            commands.append(([str(word) for word in command], options))
            self.stdout, self.stderr = (io.StringIO() if options.get("text") else io.BufferedReader(io.BytesIO())
                                        for _stream in range(2))

        def communicate(self, timeout=None):
            return "", ""

        def poll(self):
            return 0

        wait = poll

    def run(command, **options):
        commands.append(([str(word) for word in command], options))
        return subprocess.CompletedProcess(command, 0, "{}", "")
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", _Ended)
    return commands


_ZARR = {"access": {"protocol": "zarr-http", "reader": "rw_zarr", "store": AWAY}}


def _front_door(folder, monkeypatch):
    from gpuwm.obs.frontdoor import MRMS
    return lambda: MRMS.run("fetch", ["--cache", str(folder)], schema="any", binary=folder / "rw_mrms")


def _front_door_hail(folder, monkeypatch):
    from gpuwm.obs.frontdoor import FRONT_DOORS
    return lambda: FRONT_DOORS["hail"].run("spc", ["--day", "20230331"], schema="any", binary=folder / "rw_hail")


def _radar(folder, monkeypatch):
    from gpuwm.obs import nexrad
    return lambda: nexrad.run_list(folder / "rw_nexrad", site="KTLX", start="a", end="b")


def _typed(module, door, arguments):
    def ask():
        out = getattr(module, door)(arguments)
        if out == 2:
            raise offline.NotAsked("said on the error stream")
        return out
    return ask


def _obs_command(folder, monkeypatch):
    from gpuwm.obs import cli, frontdoor
    monkeypatch.setattr(frontdoor.FrontDoor, "require", lambda self: folder / self.name)
    return _typed(cli, "_instrument_main", SimpleNamespace(obs_command="stage4", argv=["fetch", "--start", "a"]))


def _lightning(folder, monkeypatch):
    from gpuwm.obs import cli, frontdoor
    monkeypatch.setattr(frontdoor.FrontDoor, "require", lambda self: folder / self.name)
    return _typed(cli, "_glm_main", SimpleNamespace(argv=["--time", "a"]))


def _stream(folder, monkeypatch):
    from gpuwm.obs import frontdoor, streams
    monkeypatch.setattr(frontdoor.FrontDoor, "require", lambda self: folder / self.name)
    return lambda: streams._run_door("rw_igra2", ["fetch", "--stations", "x"])


def _verification(folder, monkeypatch):
    from gpuwm import verification_visuals
    from gpuwm.obs import frontdoor
    monkeypatch.setattr(frontdoor.FrontDoor, "require", lambda self: folder / self.name)
    return lambda: verification_visuals._door(frontdoor.ASOS, "fetch", [], None, timeout=5)


def _era5_store(folder, monkeypatch):
    from gpuwm import zarr_bridge
    monkeypatch.setattr(zarr_bridge, "resolve_zarr_bin", lambda: folder / "rw_zarr")
    return lambda: zarr_bridge.extract_regular_zarr({"store": AWAY}, request_path=folder / "r.json", output=folder / "o.nc")


def _river_days(folder, monkeypatch):
    from gpuwm.hydro import initial_state
    monkeypatch.setattr(initial_state, "_rw_zarr", lambda: folder / "rw_zarr")
    monkeypatch.setattr(initial_state, "_zarr_request", lambda *a, **k: {"times": ["a"], "fields": ["b"]})
    monkeypatch.setattr(initial_state, "_forcing_variables", lambda row: [])
    return lambda: initial_state.forcing_days(_ZARR, [0, 0, 1, 1], {"2023-03-30": ["a"]}, folder)


def _river_start(folder, monkeypatch):
    from gpuwm.hydro import initial_state
    monkeypatch.setattr(initial_state, "_rw_zarr", lambda: folder / "rw_zarr")
    monkeypatch.setattr(initial_state, "_fetch_jobs", lambda *a: [("state", {"times": ["a"], "fields": ["b"]})])
    return lambda: initial_state.fetch(_ZARR, area=[0, 0, 1, 1], state_times=["a"], forcing_times=[], out=folder / "new")


def _gauges(folder, monkeypatch):
    from gpuwm.hydro import verify_usgs
    monkeypatch.setattr(verify_usgs, "_binary", lambda: str(folder / "rw_nextgen_verify"))
    return _typed(verify_usgs, "_execute", SimpleNamespace(verify_command="fetch", table="t", source="s", start="a", end="b",
                                                           out="o"))


def _storm_track(folder, monkeypatch):
    from gpuwm import cyclone_tracks
    monkeypatch.setattr(cyclone_tracks, "native_track_binary", lambda command: str(folder / "rw_fetch"))
    return lambda: cyclone_tracks.acquire_tracks(storm="AL092024", start=datetime(2024, 9, 26, tzinfo=timezone.utc),
                                                 cache=folder)


def _storm_scores(folder, monkeypatch):
    from gpuwm import bridges, tc_verify
    monkeypatch.setattr(bridges, "find_artifact", lambda *a, **k: folder / "tc-verify")
    return _typed(tc_verify, "run", SimpleNamespace(tc_verify_help=False, tc_verify_version=False,
                                                    tc_verify_args=["fetch", "--catalog", "c"]))


def _aerosol(folder, monkeypatch):
    from gpuwm import public_cumulus_aerosol as door
    monkeypatch.setenv("GPUWM_PUBLIC_AEROSOL_CACHE", str(folder))
    monkeypatch.delenv("GPUWM_PUBLIC_AEROSOL", raising=False)
    monkeypatch.setattr(door, "binary", lambda *a: folder / "public-aerosol-build")
    return lambda: door.public_asset(folder)


def _transfer(folder, monkeypatch):
    from gpuwm import rustwx_fetch
    return lambda: rustwx_fetch._run([str(folder / "rw_fetch"), "object", "--url", AWAY + "/a.grib2"], what="a file")


def _waves(folder, monkeypatch):
    from gpuwm.ocean import automatic
    request = folder / "prepare.json"
    request.write_text(json.dumps({"output": str(folder), "input_cache": str(folder / "inputs"),
                                   "start": "2024-09-26T07:00:00+00:00", "end": "2024-09-26T09:30:00+00:00"}))
    return lambda: automatic.run_preparation(folder / "rw_waves_coupled_prepare", request, folder / "log")


def _sea_floor(folder, monkeypatch):
    from gpuwm.ocean.waves import data
    monkeypatch.setattr(data, "native_binary", lambda: folder / "rw_waves_data")
    request = folder / "stage.json"
    request.write_text(json.dumps({"operation": "stage", "output": str(folder), "start": "2000-01-01T00:00:00Z",
                                   "end": "2000-01-01T00:00:00Z", "stations": [],
                                   "sources": [{"cadence": "static", "path": "sea-floor.nc", "url": AWAY}]}))
    return lambda: data.invoke(request, operation="stage")


DOORS = [_front_door, _front_door_hail, _radar, _obs_command, _lightning, _stream, _verification, _era5_store, _river_days,
         _river_start, _gauges, _storm_track, _storm_scores, _aerosol, _transfer, _waves, _sea_floor]
_named = pytest.mark.parametrize("door", DOORS, ids=lambda door: door.__name__.strip("_"))


@_named
def test_no_door_starts_a_program_that_would_ask_another_computer(door, tmp_path, monkeypatch, started, capsys):
    monkeypatch.setenv(offline.ENV, "1")
    with pytest.raises((OSError, RuntimeError, ValueError)) as refusal:
        door(tmp_path, monkeypatch)()
    said = f"{refusal.value}{capsys.readouterr().err}"
    assert offline.ENV in said and "is not on this computer" in said and "\n" not in str(refusal.value), said
    assert not started


@_named
def test_without_the_variable_every_door_starts_its_program_as_before(door, tmp_path, monkeypatch, started):
    monkeypatch.delenv(offline.ENV, raising=False)
    try:
        door(tmp_path, monkeypatch)()
    except Exception:  # noqa: BLE001 - the program that was not there left no answer
        pass
    assert started
    command, options = started[0]
    assert Path(command[0]).parent == tmp_path
    assert not {"what", "bring", "program", "at", "error"} & set(options)
    if "env" in options:            # the transfer program is told whose child it is, as before
        assert "127.0.0.1:9" not in options["env"].values()


@pytest.mark.parametrize("program, arguments, away", [
    ("rw_nexrad", ["decode", "--file", "a"], False),
    ("rw_nexrad", ["live-fetch", "--site", "a"], True),
    ("rw_nexrad", ["a-new-word"], True),
    ("a-new-program", ["decode"], True),
    ("rw_mrms", ["frames", "--issue", "a"], True),
    ("rw_mrms", ["frames", "--issue", "a", "--files", "folder"], False),
    ("rw_mrms", ["fetch", "--bucket", "http://127.0.0.1:8000"], False),
    ("rw_fetch", ["object", "--url", "http://127.0.0.1:8000/a"], False),
    ("rw_fetch", ["fetch", "--url", "http://127.0.0.1:8000/a"], True),
    ("rw_fetch", ["object", "--url", AWAY], True),
    ("rw_hail", ["spc", "--day", "a"], True),
    ("rw_hail", ["spc", "--day", "a", "--file", "b"], False),
    ("rw_zarr", ["--version"], False),
    ("rw_goes", ["fetch", "--help"], False),
    ("rw_compare", ["--reference", "hrrr", "--offline"], False),
])
def test_what_asks_another_computer(program, arguments, away):
    """A word or a program that nobody has written down asks."""
    assert offline.asks(program, arguments) is away


def test_a_store_on_this_computer_is_asked(tmp_path, monkeypatch, started):
    from gpuwm.hydro import initial_state
    monkeypatch.setenv(offline.ENV, "1")
    door = _river_days(tmp_path, monkeypatch)
    monkeypatch.setitem(_ZARR["access"], "store", "http://127.0.0.1:8000/store")
    monkeypatch.setattr(initial_state.os, "replace", lambda part, path: None)
    door()
    command, options = started[0]
    assert command[1] == "extract"
    # Whatever the program asks beyond it ends at once, at a port of this computer that nobody listens on.
    assert options["env"]["https_proxy"] == "http://127.0.0.1:9" and "127.0.0.1" in options["env"]["no_proxy"]


def test_what_is_here_and_whole_is_used_in_silence(tmp_path, monkeypatch, started, capsys):
    from gpuwm.hydro import initial_state
    monkeypatch.setenv(offline.ENV, "1")
    door = _river_days(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError) as refusal:
        door()
    name = re.search(r"2023-03-30-[0-9a-f]+\.nc", str(refusal.value)).group()      # the file it wants is named
    (tmp_path / name).write_bytes(b"CDF")
    files, _receipt = initial_state.forcing_days(_ZARR, [0, 0, 1, 1], {"2023-03-30": ["a"]}, tmp_path, progress=lambda line: None)
    assert files == [str(tmp_path / name)] and not started and not capsys.readouterr().err


def _wave_files(folder):
    from gpuwm.ocean import wave_inputs
    request = {"output": str(folder), "input_cache": str(folder), "start": "2024-09-26T07:00:00+00:00",
               "end": "2024-09-26T08:30:00+00:00",
               "source_catalog": str(ROOT / "gpuwm" / "ocean" / "coupled_sources.v1.json")}
    return request, wave_inputs.missing(request)


def test_the_files_of_the_waves_are_the_ones_the_program_keeps(tmp_path):
    _request, missing = _wave_files(tmp_path)
    assert [path.relative_to(tmp_path).as_posix() for path in missing] == [
        "bathymetry/etopo2022-bed-60s.nc", "stations/stations.txt",
        "forecast/gfs-wave/20240926-06-f001.grib2", "forecast/gfs-wave/20240926-06-f002.grib2",
        "forecast/gfs-wave/20240926-06-f003.grib2",
        "forecast/gfs-wind/20240926-06-f001.grib2", "forecast/gfs-wind/20240926-06-f002.grib2",
        "forecast/gfs-wind/20240926-06-f003.grib2"]


def test_waves_with_every_file_here_are_prepared(tmp_path, monkeypatch, started):
    from gpuwm.ocean import automatic, wave_inputs
    monkeypatch.setenv(offline.ENV, "1")
    request, missing = _wave_files(tmp_path)
    for path in missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"GRIB")
    assert not wave_inputs.missing(request)
    wanted = tmp_path / "prepare.json"
    wanted.write_text(json.dumps(request))
    automatic.run_preparation(tmp_path / "rw_waves_coupled_prepare", wanted, tmp_path / "log")
    assert len(started) == 1


def test_a_forecast_with_waves_stops_before_its_weather(tmp_path, monkeypatch):
    from gpuwm import tables
    monkeypatch.setenv(offline.ENV, "1")
    monkeypatch.setenv("GPUWM_WAVES_CACHE", str(tmp_path))
    monkeypatch.setattr(tables, "not_yet_here", lambda experiment: ())
    run = SimpleNamespace(waves="on", waves_options="", run_seconds=7200.0, sf_ocean_physics=0)
    experiment = SimpleNamespace(root=SimpleNamespace(run=run), start_time=datetime(2024, 9, 26, 6))
    refusal = stage_tables_for_run(experiment, beside=True)
    assert "etopo2022-bed-60s.nc" in refusal and str(tmp_path) in refusal and offline.ENV in refusal
    assert stage_tables_for_run(experiment) is None      # fetch-tables asks for tables alone
    run.waves = "off"
    assert stage_tables_for_run(experiment, beside=True) is None
    run.waves = "on"
    monkeypatch.delenv(offline.ENV)
    assert stage_tables_for_run(experiment, beside=True) is None


def test_the_comparison_reads_what_is_here(tmp_path, monkeypatch, started):
    from gpuwm import rustwx, rustwx_lanes
    monkeypatch.setattr(rustwx_lanes, "require_compare_reference_bin", lambda: tmp_path / "rw_compare")
    for value, there in (("1", True), ("", False)):
        monkeypatch.setenv(offline.ENV, value)
        with pytest.raises((KeyError, RuntimeError)):       # the program that was not there left no answer
            rustwx.verification_reference(cache=tmp_path, reference="hrrr", cycle=datetime(2023, 3, 31, 18), hour=1)
        assert ("--offline" in started.pop()[0]) is there


def test_history_is_not_written_to_another_computer(tmp_path, monkeypatch):
    from gpuwm import output_formats
    asked = SimpleNamespace(output_format="netcdf,icechunk", icechunk_store="s3://bucket/run", output_config=None, config=None)
    for name in ("AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(offline.ENV, raising=False)
    assert output_formats.options(asked)[1] == "s3://bucket/run"
    monkeypatch.setenv(offline.ENV, "1")
    with pytest.raises(ValueError, match="s3://bucket/run is on another computer"):
        output_formats.options(asked)
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://127.0.0.1:9000")
    assert output_formats.options(asked)[1] == "s3://bucket/run"


def test_a_table_made_from_downloaded_source_is_refused_before_the_preparation(monkeypatch):
    from gpuwm import rcon_tables, thompson_density_tables
    monkeypatch.setattr(thompson_density_tables, "linux_build_gap", lambda: None)
    monkeypatch.delenv(offline.ENV, raising=False)
    assert rcon_tables.why_not_here() is None
    monkeypatch.setenv(offline.ENV, "1")
    assert offline.ENV in rcon_tables.why_not_here()


def test_a_preparation_alone_asks_for_its_tables_before_it_takes_a_folder():
    """`gpuwm go --prepare-only` passes by run-plan's question: it had 98 s of preparation behind it when the table lacked."""
    text = (ROOT / "gpuwm" / "go_cli.py").read_text(encoding="utf-8")
    body = next(ast.get_source_segment(text, node) for node in ast.parse(text).body
                if isinstance(node, ast.FunctionDef) and node.name == "_prepare_only_launch")
    asked = body.index("unmet = experiment_preparation_refusals(launch_exp)")
    assert body.index("if offline.on():") < asked < body.index("claimed = run_stamp_module.resolve(")


def test_the_rivers_are_built_before_the_weather_where_nothing_is_fetched(monkeypatch):
    from gpuwm.hydro import runtime
    built = []
    monkeypatch.setattr(runtime._door, "decide", lambda **k: {"reason": "fabric_covered"})
    monkeypatch.setattr(runtime._Beside, "start", classmethod(lambda cls, *a, **k: built.append("beside")))
    monkeypatch.setattr(runtime._door, "resolve_launch", lambda *a, **k: built.append("now") or ({}, None, {}))
    monkeypatch.delenv(offline.ENV, raising=False)
    runtime._launch_settings(None, None, beside=True)
    monkeypatch.setenv(offline.ENV, "1")
    runtime._launch_settings(None, None, beside=True)
    assert built == ["beside", "now"]


def test_the_earth2_environment_is_not_installed(tmp_path, monkeypatch, started):
    from gpuwm import earth2_env
    monkeypatch.setenv(offline.ENV, "1")
    monkeypatch.setattr(earth2_env, "provision_supported", lambda: True)
    monkeypatch.setattr(earth2_env, "root", lambda: tmp_path)
    with pytest.raises(ValueError, match="is not on this computer and GPUWM_OFFLINE is set"):
        earth2_env.ensure()
    assert not started


@pytest.mark.parametrize("runner", ["earth2_runner.py", "earth2_diagnose_runner.py", "earth2_diagnostic_runner.py"])
def test_the_earth2_programs_ask_before_they_begin(runner):
    """They run in an interpreter without gpuwm, so they load the question by its path."""
    tree = ast.parse((ROOT / "gpuwm" / runner).read_text(encoding="utf-8"))
    begin = next(node for node in tree.body if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test))
    assert ast.unparse(begin.body[0]) == "_ask_no_other_computer()"


# ---- sockets of their own

def test_a_socket_to_another_computer_is_not_opened():
    """In a process of its own: the question stays in the interpreter that put it in."""
    script = """
import socket, sys, time
from gpuwm import offline
tries = []
begin = time.monotonic()
for ask in (lambda: socket.create_connection(("archive.example", 443), timeout=5),
            lambda: socket.getaddrinfo("archive.example", 443),
            lambda: socket.socket().connect(("192.0.2.1", 80)),
            lambda: socket.socket().connect_ex(("192.0.2.1", 80))):
    try:
        ask()
    except offline.NotAsked:
        tries.append("not asked")
assert tries == ["not asked"] * 4 and time.monotonic() - begin < 2, tries
server = socket.create_server(("127.0.0.1", 0))
socket.create_connection(server.getsockname(), timeout=5).close()
assert socket.getaddrinfo("localhost", 80)
offline.own_computer("192.0.2.1")
own = socket.socket(); own.settimeout(0.2)
try:
    own.connect(("192.0.2.1", 80))
except offline.NotAsked:
    raise SystemExit("one of the user's own computers was not asked")
except OSError:
    pass
print("done")
"""
    import os
    ended = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, cwd=ROOT,
                           env={**os.environ, offline.ENV: "1", "PYTHONPATH": os.pathsep.join(
                               filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))})
    assert ended.stdout.strip() == "done", ended.stderr[-2000:]
