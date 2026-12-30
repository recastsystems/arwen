"""A cached high-resolution payload is read for its digest once per process.

Breakage it prevents (WOOF gate t2rect-gate1, 2026-11-11): every build of a
sub-km grid's land cover read the 2.28 GB CGLC-MODIS-LCZ GeoTIFF in full three
times to check it against its sidecar and pins (4.2 s of a 5.1 s build on
an RTX 4090 test host), and a domain tree builds each grid twice.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

from gpuwm.static import highres_fetch as hf


def _cached(tmp_path, body: bytes):
    path = tmp_path / "raster.tif"
    path.write_bytes(body)
    hf._sidecar(path).write_text(json.dumps({
        "url": "https://example.invalid/raster.tif",
        "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body),
        "fetched_utc": "2026-11-11T00:00:00+00:00"}), encoding="utf-8")
    return path


def test_a_cached_payload_is_hashed_once_per_process(tmp_path, monkeypatch):
    calls = []
    real = hf.sha256_file
    monkeypatch.setattr(hf, "sha256_file",
                        lambda p: calls.append(p) or real(p))
    monkeypatch.setattr(hf, "_VERIFIED_DIGESTS", {})
    body = b"x" * 4096
    path = _cached(tmp_path, body)
    md5 = hashlib.md5(body, usedforsecurity=False).hexdigest()
    for _ in range(3):
        assert hf._read_sidecar(path) is not None
        assert hf._md5_file(path) == md5
    assert len(calls) == 1


def test_a_changed_payload_is_read_again_and_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(hf, "_VERIFIED_DIGESTS", {})
    path = _cached(tmp_path, b"a" * 4096)
    assert hf._read_sidecar(path) is not None
    stat = path.stat()
    path.write_bytes(b"b" * 4096)  # same size, new content
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert hf._read_sidecar(path) is None


def _land_cover(tmp_path, monkeypatch, *, later=True):
    """The whole land-cover file in a cache; the configuration that reads it. ``later``: the clock says it is settled."""
    from types import SimpleNamespace

    source = hf.landcover_source("auto")
    folder = tmp_path / source.cache_dir
    folder.mkdir(parents=True)
    body = b"land" * 4096
    path = folder / source.file_name
    path.write_bytes(body)
    hf._sidecar(path).write_text(json.dumps({
        "url": source.url, "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body),
        "fetched_utc": "2026-11-11T00:00:00+00:00"}), encoding="utf-8")
    if later:
        late = hf.time.time_ns
        monkeypatch.setattr(hf.time, "time_ns", lambda: late() + 10 * 10**9)
    monkeypatch.setattr(hf, "_VERIFIED_DIGESTS", {})
    monkeypatch.setattr(hf, "_DIGESTS_BEGUN", {})
    return path, body, SimpleNamespace(enabled=True, fields="auto", cache_root=tmp_path, landcover_source="auto")


def test_digests_begun_with_the_command_are_the_ones_the_check_takes(tmp_path, monkeypatch):
    # Cost: every start of a storm nest stood still for 1.9 s while the 2.28 GB file was read.
    path, body, config = _land_cover(tmp_path, monkeypatch)
    hf.begin_landcover_digests(config, 167.0)
    assert len(hf._DIGESTS_BEGUN) == 2
    monkeypatch.setattr(hf, "sha256_file", lambda p: (_ for _ in ()).throw(AssertionError("read again")))
    monkeypatch.setattr(hf, "_md5_stream", lambda p: (_ for _ in ()).throw(AssertionError("read again")))
    assert hf._read_sidecar(path) is not None
    assert hf._md5_file(path) == hashlib.md5(body, usedforsecurity=False).hexdigest()
    assert hf._DIGESTS_BEGUN == {}


def test_the_plan_review_begins_no_second_reading(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gpuwm import child_inputs

    _path, _body, config = _land_cover(tmp_path, monkeypatch)
    started = []
    monkeypatch.setattr(child_inputs, "start_digest", lambda *a, **k: started.append(a))
    hf.begin_landcover_digests(config, 167.0)
    hf.prefetch_landcover_digests(config, SimpleNamespace(dx=167.0))
    assert started == []


def test_a_file_broken_before_or_after_its_digest_began_is_refused(tmp_path, monkeypatch):
    path, body, config = _land_cover(tmp_path, monkeypatch, later=False)
    settled = 2.1                                           # s, a real age: two writes in one tick carry one stamp
    good = hashlib.md5(body, usedforsecurity=False).hexdigest()
    path.write_bytes(b"x" + body[1:])                       # broken before: read ahead, and refused
    time.sleep(settled)
    hf.begin_landcover_digests(config, 167.0)
    assert hf._read_sidecar(path) is None and hf._md5_file(path) != good
    path.write_bytes(body)
    time.sleep(settled)
    hf.begin_landcover_digests(config, 167.0)
    assert len(hf._DIGESTS_BEGUN) == 2
    for thread, _answer in list(hf._DIGESTS_BEGUN.values()):
        thread.join()
    path.write_bytes(b"y" + body[1:])                       # broken after: the answer is another file's
    assert hf._read_sidecar(path) is None and hf._md5_file(path) != good


def test_nothing_is_read_ahead_that_the_domain_does_not_read(tmp_path, monkeypatch):
    path, _body, config = _land_cover(tmp_path, monkeypatch)
    config.fields = "terrain"
    hf.begin_landcover_digests(config, 167.0)
    config.fields = "auto"
    hf._sidecar(path).unlink()
    hf.begin_landcover_digests(config, 167.0)
    hf.begin_landcover_digests(None, 5000.0)
    assert hf._DIGESTS_BEGUN == {}


def test_a_file_written_just_now_is_read_where_it_is_checked(tmp_path, monkeypatch):
    path, _body, config = _land_cover(tmp_path, monkeypatch)
    monkeypatch.setattr(hf.time, "time_ns", lambda: path.stat().st_mtime_ns + 1)
    hf.begin_landcover_digests(config, 167.0)
    assert hf._DIGESTS_BEGUN == {}


def test_a_following_child_begins_the_land_cover_of_its_own_spacing(tmp_path, monkeypatch):
    from gpuwm.offline_child_geography import begin_ground_digests

    path, _body, _config = _land_cover(tmp_path, monkeypatch)
    begin_ground_digests(900.0, highres_cache=tmp_path)     # terrain only at this spacing
    assert hf._DIGESTS_BEGUN == {}
    begin_ground_digests(1000.0 / 6, highres_cache=tmp_path)
    assert {key[0] for key in hf._DIGESTS_BEGUN} == {str(path.resolve())}
