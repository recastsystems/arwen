"""One verified static digest for identity and artifacts, checked again at exit."""
from pathlib import Path
import os

import pytest
from gpuwm import native_wrf_contract as contract
from gpuwm import prepared_single_domain_forecast as runner
from test_prepared_single_domain_forecast import (
    _bind_synthetic_preflight_geometry, _preflight_fixture, _prepared_fixture)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    fixture = _prepared_fixture(tmp_path, "gfs")
    _bind_synthetic_preflight_geometry(monkeypatch, hierarchy=False)
    # The fixture supplies a one-key grid. Keep the real receipt reader,
    # including its archive digest and its basename and size checks.
    monkeypatch.setattr(contract, "native_geometry_contract", lambda *args: {"test": "gfs"})
    monkeypatch.setattr(contract, "native_geometry_drift",
                        lambda observed, expected, grid: observed != expected)
    monkeypatch.setattr(runner, "verify_native_static_receipt",
                        contract.verify_native_static_receipt)
    return fixture, fixture.prepared / "native-static.npz"


def test_preflight_hashes_static_at_entry_and_exit(prepared, monkeypatch):
    fixture, path = prepared
    calls = []

    def count(module, tag):
        original = module._sha256

        def sha(filename):
            if Path(filename) == path:
                calls.append(tag)
            return original(filename)

        monkeypatch.setattr(module, "_sha256", sha)

    count(contract, "receipt")
    count(runner, "runner")
    inputs = _preflight_fixture(fixture)
    assert calls == ["receipt", "runner"]
    assert inputs.file_sha256["static"] == inputs.cache_identity["static_cache_sha256"]
    runner._verify_inputs_unchanged(inputs)
    assert calls == ["receipt", "runner", "runner"]


@pytest.mark.parametrize("change", ["in_place", "replacement", "final_digest"])
def test_static_change_stops_preflight(prepared, monkeypatch, change):
    fixture, path = prepared
    load = runner.load_native_static_cache
    sha = runner._sha256

    def replace_during_decode(*args):
        stat = path.stat()
        if change == "replacement":
            replacement = path.with_suffix(".other")
            replacement.write_bytes(b"X" + path.read_bytes()[1:])
            replacement.replace(path)
        else:
            with path.open("r+b") as stream:
                stream.write(b"X")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        return load(*args)

    if change == "final_digest":
        monkeypatch.setattr(runner, "_sha256",
                            lambda filename: "0" * 64 if Path(filename) == path else sha(filename))
    else:
        monkeypatch.setattr(runner, "load_native_static_cache", replace_during_decode)
    with pytest.raises(RuntimeError, match="native static cache changed"):
        _preflight_fixture(fixture)


@pytest.mark.parametrize("when", ["decode", "final_hash"])
@pytest.mark.parametrize("change", [
    pytest.param("link", marks=pytest.mark.skipif(os.name == "nt", reason="Windows reports the creation time as the status time")),
    "equal_copy"])
def test_a_touched_or_replaced_static_file_with_the_same_bytes_goes_on(prepared, monkeypatch, capsys, change, when):
    """A backup that links the file, or a tool that puts an equal copy there, does not end the preflight."""
    fixture, path = prepared
    name = "load_native_static_cache" if when == "decode" else "_sha256"
    original, touched, loads = getattr(runner, name), [], []
    load = runner.load_native_static_cache

    def touch():
        import time
        time.sleep(0.05)
        other = path.with_suffix(".other")
        if change == "link":
            os.link(path, other)
        else:
            other.write_bytes(path.read_bytes())
            other.replace(path)
        touched.append(change)

    def once(*args):
        if not touched and (when == "decode" or Path(args[0]) == path):
            touch()
        return original(*args)

    def counted(*args):
        loads.append(args[0])
        return (once if when == "decode" else load)(*args)

    monkeypatch.setattr(runner, name, once)
    monkeypatch.setattr(runner, "load_native_static_cache", counted)
    inputs = _preflight_fixture(fixture)
    assert touched == [change]
    assert inputs.file_sha256["static"] == inputs.cache_identity["static_cache_sha256"]
    assert len(loads) == (2 if when == "decode" else 1)         # what was read while the file moved is read again
    said = [line for line in capsys.readouterr().out.splitlines() if "the run goes on" in line]
    assert len(said) == 1 and path.name in said[0]


def test_checked_digest_must_match_the_static_artifact(prepared):
    _, path = prepared
    artifact = {"bytes": path.stat().st_size, "path": path.name, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="static cache artifact record differs"):
        runner._validate_artifact_record(
            artifact, expected_path=path.name, actual=path, label="static cache",
            verified_sha256=contract._sha256(path))
