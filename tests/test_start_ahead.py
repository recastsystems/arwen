"""Work a start does beside other work: the card probe, table reading and coefficient building (gpuwm.start_ahead)."""
import hashlib
import os
import struct
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import doctor, file_digest, start_ahead
from gpuwm.io import files_ahead


# -- the probe -------------------------------------------------------------------------------------------------------

@pytest.fixture
def probe(monkeypatch):
    """The bound probe with a program of the test's own; ``run`` counts the probes started the ordinary way."""
    monkeypatch.setattr(doctor, "_probe_ahead", None)
    monkeypatch.setattr(doctor, "no_local_gpu", lambda: False)
    monkeypatch.setattr(doctor, "find_spec", lambda name: object())
    ordinary = []

    def run(*args, **kwargs):
        ordinary.append(kwargs["env"])
        return subprocess.CompletedProcess([], 0, '{"self_contained": "ok", "toolkit_headers": "ok", "by": "run"}', "")
    monkeypatch.setattr(doctor.subprocess, "run", run)

    def program(text):
        monkeypatch.setattr(doctor, "_BOUND_PROBE", text)
    program('import json; print(json.dumps(dict(self_contained="ok", toolkit_headers="ok", by="ahead")))')
    yield SimpleNamespace(program=program, ordinary=ordinary)
    if doctor._probe_ahead is not None:
        doctor._probe_ahead.end()


def test_the_launch_takes_the_probe_it_started(probe):
    doctor.start_header_probe()
    child, cache = doctor._probe_ahead.child, doctor._probe_ahead.cache.name
    assert doctor._cuda_headers_check(reuse_bound=True).status == "verified"
    assert probe.ordinary == [] and child.returncode == 0 and not os.path.exists(cache)
    # Once: the next question starts a probe of its own.
    assert doctor._nvrtc_header_probe(reuse_bound=True)["by"] == "run"


@pytest.mark.parametrize("answer, status, brief", [
    ('import json; print(json.dumps(dict(self_contained="ok", '
     'toolkit_headers="CompileException: cannot open source file cuda_runtime.h")))', "missing", "toolkit headers missing"),
    ('import sys; sys.exit("the driver is gone")', "missing", doctor.CUDA_PROBE_UNAVAILABLE),
    ('import json; print(json.dumps(dict(devices=0)))', "info", "no device"),
])
def test_a_broken_machine_is_found_by_the_probe_started_ahead(probe, answer, status, brief):
    probe.program(answer)
    doctor.start_header_probe()
    check = doctor._cuda_headers_check(reuse_bound=True)
    assert (check.status, check.brief) == (status, brief) and probe.ordinary == []


def test_a_probe_started_for_another_card_is_not_believed(probe, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    doctor.start_header_probe()
    child = doctor._probe_ahead.child
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert doctor._nvrtc_header_probe(reuse_bound=True)["by"] == "run"
    assert child.poll() is not None and probe.ordinary[0]["CUDA_VISIBLE_DEVICES"] == "1"


def test_a_probe_that_hangs_is_given_up_after_the_same_time(probe, monkeypatch):
    monkeypatch.setattr(doctor, "_PROBE_TIMEOUT_S", 0.1)
    probe.program("import time; time.sleep(60)")
    doctor.start_header_probe()
    child, began = doctor._probe_ahead.child, time.monotonic()
    assert doctor._cuda_headers_check(reuse_bound=True).brief == doctor.COMPILE_TIMED_OUT
    assert time.monotonic() - began < 20 and child.poll() is not None


def test_doctor_itself_never_takes_the_probe_of_a_launch(probe):
    doctor.start_header_probe()
    assert doctor._nvrtc_header_probe()["by"] == "run"
    assert doctor._probe_ahead is not None


def test_a_refused_launch_leaves_no_probe_running():
    done = subprocess.run([sys.executable, "-c", """
import os
from gpuwm import doctor
doctor.no_local_gpu = lambda: False
doctor.find_spec = lambda name: object()
doctor._BOUND_PROBE = "import time; time.sleep(300)"
doctor.start_header_probe()
print(doctor._probe_ahead.child.pid, doctor._probe_ahead.cache.name)
raise SystemExit(2)
"""], capture_output=True, text=True, timeout=120)
    assert done.returncode == 2, done.stderr
    pid, cache = done.stdout.split()
    from gpuwm.hydro.retention import _alive
    assert not _alive(int(pid))
    assert not os.path.exists(cache)


@pytest.mark.parametrize("option", ["dry_run", "readiness", "no_probe", "prepare_only"])
def test_a_command_that_runs_no_forecast_starts_no_probe(monkeypatch, option):
    from gpuwm import cli, go_cli
    started = []
    monkeypatch.setattr(doctor, "start_header_probe", lambda: started.append(1))
    monkeypatch.setattr(cli, "COMMAND_LINE", True)
    go_cli._probe_the_card_beside_the_reading(SimpleNamespace(**{option: True}))
    assert started == []
    go_cli._probe_the_card_beside_the_reading(SimpleNamespace())
    assert started == [1]
    monkeypatch.setattr(cli, "COMMAND_LINE", False)
    go_cli._probe_the_card_beside_the_reading(SimpleNamespace())
    assert started == [1]


# -- the Thompson tables ---------------------------------------------------------------------------------------------

@pytest.fixture(params=["library", "without the library"])
def reader(request, monkeypatch):
    """The project's library reads the files, or Python where it is not installed."""
    if request.param == "library":
        if files_ahead._library() is None:
            pytest.skip("the netcdf_writer library is not built here")
    else:
        monkeypatch.setattr(files_ahead, "_library", lambda: None)


@pytest.fixture
def tables(tmp_path, monkeypatch, reader):
    """A table folder in the real form with small records, pinned to the bytes it is made with; ``read`` names the
    files read by the call that needs them."""
    from gpuwm.core import thompson_contract as contract, thompson_runtime as runtime
    root = tmp_path.resolve()
    record = contract.TableRecord
    files = {"one.dat": (record("a", (3, 2)), record("b", (4,))), contract.AUXILIARY_TABLE_FILE: (record("c", (2, 2)),)}
    arrays, assets = {}, []
    for number, (name, records) in enumerate(files.items()):
        data = b""
        for one in records:
            arrays[one.name] = np.arange(one.values, dtype="<f8") + 10 * number
            data += struct.pack("<i", one.payload_bytes) + arrays[one.name].tobytes() + struct.pack("<i", one.payload_bytes)
        (root / name).write_bytes(data)
        assets.append(contract.TableAsset(name, len(data), hashlib.sha256(data).hexdigest()))
    generated = {"one.dat": files["one.dat"]}
    monkeypatch.setattr(contract, "AUXILIARY_TABLE_RECORDS", files[contract.AUXILIARY_TABLE_FILE])
    sets = {"wrf_461": (generated, tuple(assets), "small")}
    monkeypatch.setattr(contract, "TABLE_SETS_BY_VERSION", sets)
    monkeypatch.setattr(runtime, "TABLE_SETS_BY_VERSION", sets)
    monkeypatch.setattr(runtime, "_READ_AHEAD", {})
    file_digest.forget()
    read, inner = [], contract.read_validated_table_asset

    def reading(path, asset, **kwargs):
        read.append(asset.filename)
        return inner(path, asset, **kwargs)
    monkeypatch.setattr(contract, "read_validated_table_asset", reading)
    return SimpleNamespace(root=root, names=list(files), read=read, runtime=runtime, arrays=arrays, contract=contract)


def same(tables, held):
    return (held.arrays.keys() == tables.arrays.keys()
            and all(held.arrays[name].tobytes(order="F") == want.tobytes() and not held.arrays[name].flags.writeable
                    for name, want in tables.arrays.items()))


def test_the_first_call_takes_the_tables_read_ahead_once(tables, monkeypatch):
    tables.runtime.read_ahead(tables.root)
    held = tables.runtime._host_tables(tables.root, "wrf_461")
    assert same(tables, held) and tables.read == []
    assert held.array_sha256 == {name: hashlib.sha256(want).hexdigest() for name, want in tables.arrays.items()}
    # The physics set-up asks for the same digests: they are the ones of that reading.
    monkeypatch.setattr(file_digest, "_hash", lambda *args: pytest.fail("hashed again"))
    for name in tables.names:
        assert file_digest.sha256_file(tables.root / name) == hashlib.sha256((tables.root / name).read_bytes()).hexdigest()


def test_the_next_call_reads_for_itself_the_same_tables(tables):
    tables.runtime.read_ahead(tables.root)
    first = tables.runtime._host_tables(tables.root, "wrf_461")
    again = tables.runtime._host_tables(tables.root, "wrf_461")
    assert same(tables, first) and same(tables, again)
    if files_ahead._library() is None:
        assert sorted(tables.read) == sorted(tables.names)
        assert dict(again.array_sha256) == {}
    else:
        assert tables.read == []
        assert again.array_sha256 == first.array_sha256
    assert all(again.arrays[name] is not first.arrays[name] for name in tables.arrays)
    damage(tables.root / tables.names[0], 5)
    with pytest.raises(ValueError, match=tables.names[0]):
        tables.runtime._host_tables(tables.root, "wrf_461")


def damage(path, at, byte=0x55):
    data = bytearray(path.read_bytes())
    data[at] ^= byte
    path.write_bytes(data)
    # The digests know a file by its times, and those move with the clock's tick (4 ms): a file written and damaged
    # within one tick kept them, and one run in five of these cases found the damage unnoticed.
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10_000_000))


@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("breakage", ["a bit", "cut off", "gone"])
def test_a_table_damaged_before_or_after_it_was_read_ahead_is_refused_by_name(tables, before, breakage):
    def breaks():
        path = tables.root / tables.names[-1]
        if breakage == "a bit":
            damage(path, 9)
        elif breakage == "cut off":
            path.write_bytes(path.read_bytes()[:-9])
        else:
            path.unlink()
    if before:
        breaks()
    tables.runtime.read_ahead(tables.root)
    if not before:
        try:
            breaks()
        except PermissionError:      # Windows lets nobody take a file away that is being read
            assert breakage == "gone" and os.name == "nt"
            return
    with pytest.raises((ValueError, FileNotFoundError), match=tables.names[-1]):
        tables.runtime._host_tables(tables.root, "wrf_461")


def test_a_number_that_is_not_finite_is_refused_though_its_pin_fits(tables):
    path, sets = tables.root / "one.dat", tables.contract.TABLE_SETS_BY_VERSION
    data = bytearray(path.read_bytes())
    data[12:20] = struct.pack("<d", float("nan"))
    path.write_bytes(data)
    generated, assets, name = sets["wrf_461"]
    pinned = tables.contract.TableAsset("one.dat", len(data), hashlib.sha256(data).hexdigest())
    sets["wrf_461"] = (generated, (pinned, *assets[1:]), name)
    tables.runtime.read_ahead(tables.root)
    with pytest.raises(ValueError, match="table a contains non-finite"):
        tables.runtime._host_tables(tables.root, "wrf_461")


# -- the rain-snow table ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("ahead", [False, True])
def test_the_kept_rain_snow_table_is_taken_by_its_pin_alone(tmp_path, monkeypatch, reader, ahead):
    from gpuwm import table_kernels
    monkeypatch.setenv("GPUWM_KERNEL_CACHE", str(tmp_path))
    table = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    digest = hashlib.sha256(table).hexdigest()
    monkeypatch.setitem(table_kernels.SNOW_MOMENT_SETS, 37, ("", digest))
    monkeypatch.setattr(table_kernels, "_KEPT_AHEAD", {})

    def begin():
        if ahead:
            table_kernels.begin_kept_rain_snow(37)
            assert set(table_kernels._KEPT_AHEAD) == {digest}
    table_kernels.begin_kept_rain_snow(37)
    assert table_kernels._KEPT_AHEAD == {}
    assert table_kernels._kept_rain_snow(digest, table.shape) is None
    table_kernels._keep_rain_snow(digest, table)
    begin()
    kept = table_kernels._kept_rain_snow(digest, table.shape)
    assert kept.tobytes() == table.tobytes() and kept.shape == table.shape
    path = table_kernels._rain_snow_file(digest)
    data = bytearray(path.read_bytes())
    data[17] ^= 1
    path.write_bytes(data)
    begin()
    assert table_kernels._kept_rain_snow(digest, table.shape) is None
    path.write_bytes(data[:-8])
    begin()
    assert table_kernels._kept_rain_snow(digest, table.shape) is None


# -- digests and threads ---------------------------------------------------------------------------------------------

def test_files_asked_for_ahead_are_not_hashed_again(tmp_path, monkeypatch, reader):
    paths = [tmp_path / str(number) for number in range(40)]
    for path in paths:
        path.write_bytes(path.name.encode() * 5000)
    file_digest.forget()
    inner, hashed = file_digest._hash, []
    monkeypatch.setattr(file_digest, "_hash", lambda path, *rest: hashed.append(os.path.basename(path)) or inner(path, *rest))
    file_digest.prefetch(*paths, tmp_path / "absent")
    paths[3].write_bytes(b"changed since")
    paths[5].unlink()
    for path in paths:
        if path != paths[5]:
            assert file_digest.sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(FileNotFoundError):
        file_digest.sha256_file(paths[5])
    assert hashed == ["3"]
    file_digest.forget()
    assert file_digest._PENDING == {}


def test_two_threads_asking_for_one_file_hash_it_once(tmp_path, monkeypatch):
    path = tmp_path / "table"
    path.write_bytes(b"x" * 1000)
    file_digest.forget()
    hashed, inner, gate = [], file_digest._hash, threading.Event()

    def slow(*args):
        hashed.append(threading.current_thread().name)
        gate.wait(5)
        return inner(*args)
    monkeypatch.setattr(file_digest, "_hash", slow)
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(file_digest.sha256_file(path))) for _ in range(3)]
    for thread in threads:
        thread.start()
    time.sleep(0.2)
    gate.set()
    for thread in threads:
        thread.join()
    assert len(hashed) == 1 and len(set(answers)) == 1 and file_digest._PENDING == {}


def test_a_failure_ahead_is_the_runs_to_meet(monkeypatch):
    monkeypatch.setattr(start_ahead, "_begun", False)
    calls = []

    def fails(experiment):
        calls.append(experiment)
        raise RuntimeError("no such table")
    for name in ("_digests", "_thompson", "_longwave"):
        monkeypatch.setattr(start_ahead, name, fails)
    experiment = SimpleNamespace(domains=(1,))
    for thread in start_ahead.begin(experiment):
        thread.join()
    assert calls == [experiment] * 3 and start_ahead.begin(experiment) == []


def test_the_census_of_a_kernel_cache_is_the_same_read_here_or_on_a_pool(tmp_path, monkeypatch):
    from gpuwm import kernel_compile_notice as notice
    for index in range(1500):
        (tmp_path / f"{index}.cubin").write_bytes(b"entry")
    monkeypatch.setattr(notice, "_entry_architecture",
                        lambda path: None if path.endswith("7.cubin") else str(80 + int(path[-7:-6]) % 3))
    monkeypatch.setattr(notice, "SERIAL_PROBE_S", 3600.0)
    here = notice.scan_kernel_cache(tmp_path)
    monkeypatch.setattr(notice, "SERIAL_PROBE_S", 0.0)
    assert notice.scan_kernel_cache(tmp_path) == here and here[0] == 1500
    assert list(notice.scan_kernel_cache(tmp_path)[2]) == list(here[2])


# -- git -------------------------------------------------------------------------------------------------------------

def test_the_banner_takes_the_git_answer_asked_for_ahead_once(monkeypatch):
    from pathlib import Path

    from gpuwm import provenance
    root = Path(provenance.__file__).resolve().parents[1]
    if not (root / ".git").exists():
        pytest.skip("not a checkout")
    asked = []
    monkeypatch.setattr(provenance, "_git_ahead", {})
    monkeypatch.setattr(provenance, "_git_identity",
                        lambda path: asked.append(threading.current_thread().name) or {"commit": str(len(asked))})
    provenance.start_git_identity()
    assert provenance.git_identity(root) == {"commit": "1"} and asked == ["git-identity"]
    assert provenance.git_identity(root) == {"commit": "2"} and asked[1] == "MainThread"
