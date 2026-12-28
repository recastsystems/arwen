"""Network-free first-run pack selection, including a stalled transfer."""
from hashlib import sha256
from threading import Event

import pytest

from gpuwm import bridge_assets, kernel_images as images
from gpuwm.kernel_pack import binding_digest


_IDENTITY = {"nvrtc": [13, 4]}
_PAYLOAD = b"test kernel bytes"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.delenv(images.OFFLINE_ENV, raising=False)
    monkeypatch.delenv(images.FETCH_ENV, raising=False)
    monkeypatch.setenv(images.RETRY_SECONDS_ENV, "3600")
    monkeypatch.setattr(images, "_RESOLVED", {})
    monkeypatch.setattr(images, "_SAID", set())
    monkeypatch.setattr(images, "cache_directory", lambda: tmp_path)
    monkeypatch.setattr(images, "_source", lambda pin, release: (None, "test asset"))
    key = binding_digest(_IDENTITY)
    pin = {"filename": "first.xz", "bytes": len(_PAYLOAD), "sha256": sha256(_PAYLOAD).hexdigest()}
    pins = {"release": "test", "bundles": {key: pin}}
    monkeypatch.setattr(images, "load_pins", lambda: pins)
    return tmp_path / pin["filename"]


def test_fast_download_uses_verified_pack_immediately(cache, monkeypatch):
    def download(url, path, *, expected_bytes, progress):
        path.write_bytes(_PAYLOAD)

    monkeypatch.setattr(bridge_assets, "download_bundle", download)
    assert images.bundle_path(_IDENTITY) == cache
    assert images.on_this_machine(_IDENTITY) == cache
    assert cache.read_bytes() == _PAYLOAD


@pytest.mark.parametrize("valid", [True, False])
def test_late_download_never_changes_the_running_pack(cache, monkeypatch, valid):
    # Shorten only the clock. Hold the last bytes until the simulated
    # forecast has already returned to the shipped images.
    assert images._PROGRESS_SECONDS == 10
    assert images._FOREGROUND_SECONDS == 20
    monkeypatch.setattr(images, "_PROGRESS_SECONDS", 0.01)
    monkeypatch.setattr(images, "_FOREGROUND_SECONDS", 0.08)
    release, finished, reported = Event(), Event(), Event()
    messages, calls = [], []

    def download(url, path, *, expected_bytes, progress):
        calls.append(path)
        path.write_bytes(_PAYLOAD[:3])
        if not release.wait(timeout=5):
            raise TimeoutError("the forecast never started")
        path.write_bytes(_PAYLOAD if valid else b"x" * expected_bytes)

    def observe(text):
        messages.append(text)
        if text.startswith("downloading kernel images"):
            reported.set()
        if text.startswith("fetched kernel images") or "could not be fetched" in text:
            finished.set()

    monkeypatch.setattr(images, "_notice", observe)
    monkeypatch.setattr(bridge_assets, "download_bundle", download)
    try:
        assert images.bundle_path(_IDENTITY) is None
        assert reported.wait(timeout=2)
        assert any("shipped images" in message for message in messages)
        assert not cache.exists()
        assert images.bundle_path(_IDENTITY) is None
    finally:
        release.set()
    assert finished.wait(timeout=5)
    assert images.bundle_path(_IDENTITY) is None
    assert not calls[0].exists()
    # A new run either finds the fully verified file or remembers its
    # pin mismatch. A transient slowness alone is never negative cached.
    images._RESOLVED.clear()
    assert images.bundle_path(_IDENTITY) == (cache if valid else None)
    assert cache.exists() == valid
    assert len(calls) == 1


def test_offline_keeps_fetch_disabled(cache, monkeypatch):
    monkeypatch.setenv(images.OFFLINE_ENV, "1")
    calls = []
    monkeypatch.setattr(bridge_assets, "download_bundle", lambda *a, **kw: calls.append(a))
    assert images.bundle_path(_IDENTITY) is None
    assert not cache.exists()
    assert not calls
