"""Network-free first-run pack selection, including a stalled transfer."""
from hashlib import sha256
import subprocess
import sys
from threading import Event
from time import monotonic, sleep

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
    monkeypatch.setattr(images, "_COMING", [])
    monkeypatch.setattr(images, "_CAME", [])
    monkeypatch.setattr(images, "cache_directory", lambda: tmp_path)
    monkeypatch.setattr(images, "_source", lambda pin, release: (None, "test asset"))
    key = binding_digest(_IDENTITY)
    pin = {"filename": "first.xz", "bytes": len(_PAYLOAD), "sha256": sha256(_PAYLOAD).hexdigest()}
    pins = {"release": "test", "bundles": {key: pin}}
    monkeypatch.setattr(images, "load_pins", lambda: pins)
    return tmp_path / pin["filename"]


def _over(seconds=5):
    """Wait for the downloads of this process to end."""
    until = monotonic() + seconds
    while images._COMING and monotonic() < until:
        sleep(0.01)
    assert not images._COMING


def test_a_start_goes_on_while_the_file_comes(cache, monkeypatch):
    """The breakage: every first start stood still for the 91 MB file, up to 20 s, whatever its wheel held."""
    release, taken, messages, calls = Event(), [], [], []

    def download(url, path, *, expected_bytes, progress):
        calls.append(path)
        assert release.wait(timeout=10)
        path.write_bytes(_PAYLOAD)

    monkeypatch.setattr(images, "_notice", messages.append)
    monkeypatch.setattr(bridge_assets, "download_bundle", download)
    began = monotonic()
    assert images.bundle_path(_IDENTITY) is None
    assert images.when_here(taken.append)
    assert images.bundle_path(_IDENTITY) is None
    assert monotonic() - began < 1.0 and not cache.exists()
    release.set()
    _over()
    assert taken == [cache] and cache.read_bytes() == _PAYLOAD
    assert images.bundle_path(_IDENTITY) == cache == images.on_this_machine(_IDENTITY)
    assert len(calls) == 1 and not calls[0].exists()
    assert [text.split(" the ready-made")[0] for text in messages[:1]] == ["fetching"]
    assert "0 MB, once, beside this start" in messages[0]
    assert len(messages) == 2 and messages[1].startswith("fetched kernel images")


def test_a_file_that_does_not_match_its_pin_is_never_handed_over(cache, monkeypatch):
    taken, calls = [], []

    def download(url, path, *, expected_bytes, progress):
        calls.append(path)
        path.write_bytes(b"x" * expected_bytes)

    monkeypatch.setattr(bridge_assets, "download_bundle", download)
    assert images.bundle_path(_IDENTITY) is None
    images.when_here(taken.append)
    _over()
    assert not taken and not cache.exists() and not calls[0].exists()
    images._RESOLVED.clear()                                 # the next run of the hour does not ask again
    assert images.bundle_path(_IDENTITY) is None
    _over()
    assert len(calls) == 1


@pytest.mark.parametrize("bytes_a_step, least, most", [
    (None, 0.15, 1.0),                                       # no byte: the time for the first one
    (0, 0.4, 1.2),                                           # it stands still: until its speed is known
    (1, 0.4, 1.2),                                           # 200 seconds for the file: the same
    (100, 1.4, 4.0)])                                        # 2 seconds: the kernel waits for it
def test_a_missing_kernel_waits_only_for_a_file_that_comes_in_time(cache, monkeypatch, bytes_a_step, least, most):
    payload = b"k" * 10_000
    pin = {"filename": "first.xz", "bytes": len(payload), "sha256": sha256(payload).hexdigest()}
    monkeypatch.setattr(images, "load_pins", lambda: {"release": "test", "bundles": {binding_digest(_IDENTITY): pin}})
    monkeypatch.setattr(images, "_FIRST_BYTE_SECONDS", 0.3)
    monkeypatch.setattr(images, "_SPEED_SECONDS", 0.5)
    monkeypatch.setattr(images, "_WAIT_SECONDS", 10.0)
    stop = Event()

    def download(url, path, *, expected_bytes, progress):
        if bytes_a_step is None:
            stop.wait(timeout=20)
        with path.open("wb", buffering=0) as stream:
            stream.write(payload[:100])
            while bytes_a_step is not None and stream.tell() < len(payload) and not stop.is_set():
                stream.write(payload[:min(bytes_a_step, len(payload) - stream.tell())])
                sleep(0.02)
            stream.write(payload[stream.tell():])

    monkeypatch.setattr(bridge_assets, "download_bundle", download)
    assert not images.settle()                               # nothing on its way: no wait
    began = monotonic()
    assert images.bundle_path(_IDENTITY) is None and images.settle()
    assert least <= monotonic() - began < most
    assert cache.exists() is (bytes_a_step == 100)
    began = monotonic()
    images.settle()                                          # the next one compiles at once
    assert monotonic() - began < 0.2
    stop.set()
    _over()
    assert cache.read_bytes() == payload


def test_a_download_cut_short_is_resumed_by_the_next_run(cache, monkeypatch):
    sizes = []

    def download(url, path, *, expected_bytes, progress):
        sizes.append(path.stat().st_size if path.exists() else 0)
        if len(sizes) == 1:
            path.write_bytes(_PAYLOAD[:5])
            raise bridge_assets.BridgeAssetError("download failed")
        with path.open("ab") as stream:
            stream.write(_PAYLOAD[5:])

    monkeypatch.setattr(bridge_assets, "download_bundle", download)
    for _ in range(2):
        images._RESOLVED.clear()
        images.bundle_path(_IDENTITY)
        _over()
    assert sizes == [0, 5] and cache.read_bytes() == _PAYLOAD


def test_kernels_that_cannot_be_downloaded_do_not_name_the_command_for_the_bridges(cache, monkeypatch):
    """The two share one download; gpuwm fetch-bridges takes no kernel file."""
    from urllib.error import URLError

    messages = []
    whole = bridge_assets.download_bundle

    def no_network(request):
        raise URLError("Temporary failure in name resolution")

    monkeypatch.setattr(images, "_notice", messages.append)
    monkeypatch.setattr(images, "_source", lambda pin, release: (None, "https://example.invalid/first.xz"))
    monkeypatch.setattr(bridge_assets, "download_bundle",
                        lambda *args, **kwargs: whole(*args, **kwargs, urlopen_fn=no_network))
    assert images.bundle_path(_IDENTITY) is None
    _over()
    said = " ".join(messages)
    assert "could not be fetched" in said and "download failed from" in said
    assert "fetch-bridges" not in said


def test_offline_keeps_fetch_disabled(cache, monkeypatch):
    monkeypatch.setenv(images.OFFLINE_ENV, "1")
    calls = []
    monkeypatch.setattr(bridge_assets, "download_bundle", lambda *a, **kw: calls.append(a))
    assert images.bundle_path(_IDENTITY) is None
    assert not cache.exists()
    assert not calls


_ONE_OF_A_RUN = """
import json, sys, threading
from pathlib import Path
from gpuwm import kernel_images as images
images.cache_directory = lambda: Path(sys.argv[1])
pin, key = json.loads(sys.argv[2]), sys.argv[3]
images.load_pins = lambda: {"release": "test", "bundles": {key: pin}, "cards": {}}
came = threading.Event()
path = images.bundle_path({"nvrtc": [13, 4]})
if path is None and images.when_here(lambda path: came.set()):
    assert came.wait(30)
"""


def test_the_processes_of_one_run_share_one_download(tmp_path):
    """The preparation and the forecast are processes of their own: each finds the file missing."""
    import http.server
    import json
    import os
    import subprocess
    import sys
    import threading
    import time
    asked, payload = [], _PAYLOAD * 4000

    class Page(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            asked.append(self.path)
            time.sleep(1.5)                                  # both processes are waiting by then
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    pin = {"filename": "first.xz", "bytes": len(payload), "sha256": sha256(payload).hexdigest()}
    env = {k: v for k, v in os.environ.items() if k not in (images.OFFLINE_ENV, images.FETCH_ENV)}
    env[images.IMAGE_URL_BASE_ENV] = f"http://127.0.0.1:{server.server_port}"
    try:
        runs = [subprocess.Popen([sys.executable, "-c", _ONE_OF_A_RUN, str(tmp_path), json.dumps(pin),
                                  binding_digest(_IDENTITY)], env=env, stderr=subprocess.PIPE, text=True) for _ in range(2)]
        said = [run.communicate(timeout=60)[1] for run in runs]
    finally:
        server.shutdown()
        server.server_close()
    assert [run.returncode for run in runs] == [0, 0], said
    assert len(asked) == 1
    assert "".join(said).count("fetching the ready-made GPU kernels") == 1
    assert (tmp_path / "first.xz").read_bytes() == payload
    assert not list(tmp_path.glob("*.part")) and not list(tmp_path.glob(".*.part"))


def test_go_says_what_its_prewarm_downloads(tmp_path, capfd):
    """The pre-warm of ``gpuwm go`` writes to a log: its download is said on the run's output, the rest is not."""
    program = "\n".join((
        "import sys, time",
        "print('gpuwm: fetching the ready-made GPU kernels for NVRTC, 91 MB', file=sys.stderr, flush=True)",
        "print('gpuwm: a line of the pre-warm', flush=True)",
        "sys.stdin.read()",
        "print('gpuwm: fetched kernel images for NVRTC (91.1 MB)', file=sys.stderr, flush=True)"))
    with open(tmp_path / "kernel-prewarm.log", "w", encoding="utf-8") as log:
        child = subprocess.Popen([sys.executable, "-c", program], stdin=subprocess.PIPE, stdout=log,
                                 stderr=subprocess.STDOUT)
        images.relay_download(child, log.name)
        said, end = "", monotonic() + 30
        while "fetching" not in said and monotonic() < end:
            sleep(0.05)
            said += capfd.readouterr().err
        assert said == "gpuwm: fetching the ready-made GPU kernels for NVRTC, 91 MB\n"  # while the child still runs
        child.communicate()
        said = ""
        while "fetched" not in said and monotonic() < end:
            sleep(0.05)
            said += capfd.readouterr().err
        assert said == "gpuwm: fetched kernel images for NVRTC (91.1 MB)\n"
