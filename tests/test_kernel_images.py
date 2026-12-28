"""The whole first-run kernel pack of a compiler is staged on demand under its pin (gpuwm.kernel_images).

The breakage this prevents (3.0.8): the wheels hold a trimmed first-run pack
per compiler (PyPI's 100 MB file limit), so a fresh install's PyTorch check
still compiled for 44 to 51 s in its first backward.  The whole pack is a
release asset beside the bridges bundle, read from the same base
(``GPUWM_BRIDGE_ASSET_URL_BASE``: a URL, or a local folder); missing or not
matching its pin, the run keeps the shipped images and says so once.
"""
from __future__ import annotations

import base64
import hashlib
import json

import pytest

IDENTITY = {"nvrtc": [13, 2], "nvrtc_package": "nvidia-cuda-nvrtc==13.2.86", "build": "kernel-images-test"}


def _row(key, blob=b"\x7fELFimage"):
    from gpuwm.kernel_aot import source_hash
    return {"module_key": key, "source": "source", "arch": "sm_120", "source_sha256": source_hash("source"),
            "options": ["--fmad=false"], "cubin_base64": base64.b64encode(blob).decode(),
            "cubin_sha256": hashlib.sha256(blob).hexdigest()}


@pytest.fixture
def staged(tmp_path, monkeypatch):
    from gpuwm import kernel_aot, kernel_images
    from gpuwm.kernel_pack import digest, write
    monkeypatch.setattr(kernel_images, "_RESOLVED", {})
    monkeypatch.setattr(kernel_images, "_SAID", set())
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cupy"))
    monkeypatch.delenv("GPUWM_BRIDGE_ASSET_URL_BASE", raising=False)
    monkeypatch.delenv("GPUWM_AOT", raising=False)
    monkeypatch.delenv("GPUWM_AOT_PACK", raising=False)
    monkeypatch.delenv(kernel_images.FETCH_ENV, raising=False)
    # The images here are sm_120's, whatever card runs the test: an older card reads files of its own.
    monkeypatch.setattr("gpuwm.cards.installed_architectures", lambda: ("sm_120",))
    release = tmp_path / "release"
    name = "gpuwm-kernel-images-v0-test.json.xz"
    write(release / name, IDENTITY, [_row("cupy.cache.shipped"), _row("cupy.cache.whole")])
    data = (release / name).read_bytes()
    pins = tmp_path / "kernel-image-pins.json"
    pins.write_text(json.dumps({"schema": kernel_images.PINS_SCHEMA, "release": "v0", "bundles": [
        {"identity_sha256": digest(IDENTITY), "filename": name, "bytes": len(data),
         "sha256": hashlib.sha256(data).hexdigest()}]}))
    monkeypatch.setattr(kernel_images, "pins_path", lambda: pins)
    primary = tmp_path / "companion" / "kernel-pack.json"
    monkeypatch.setattr(kernel_aot, "DEFAULT_PACK", primary)
    write(kernel_aot.unit_pack_path("firstrun", IDENTITY), IDENTITY, [_row("cupy.cache.shipped")])
    monkeypatch.setattr(kernel_aot, "compiler_identity", lambda: dict(IDENTITY))
    return release / name


def test_a_local_folder_serves_the_whole_pack_in_place_of_the_trimmed_one(staged, monkeypatch, capsys):
    from gpuwm.kernel_aot import Pack
    monkeypatch.setenv("GPUWM_BRIDGE_ASSET_URL_BASE", str(staged.parent))
    held = Pack()
    assert held.reason is None
    assert held.select("cupy.cache.whole", "source", ["--fmad=false"], "sm_120")[1] is None
    # One line says which images the run uses (3.0.8 round 4: a run used them and said nothing).
    err = capsys.readouterr().err
    assert err.count("using the whole first-run pack in " + str(staged.parent)) == 1


def test_a_download_is_verified_cached_and_read_from_the_cache_after(staged, monkeypatch, capsys):
    from gpuwm import bridge_assets, kernel_images
    from gpuwm.kernel_aot import Pack
    seen = []

    def download(url, dest, *, expected_bytes, progress, urlopen_fn=None):
        seen.append(url)
        dest.write_bytes(staged.read_bytes())

    monkeypatch.setattr(bridge_assets, "download_bundle", download)
    assert Pack().select("cupy.cache.whole", "source", ["--fmad=false"], "sm_120")[1] is None
    assert seen == ["https://github.com/recastsystems/arwen/releases/download/v0/" + staged.name]
    assert "fetched kernel images" in capsys.readouterr().err
    monkeypatch.setattr(kernel_images, "_RESOLVED", {})
    seen.clear()
    assert Pack().select("cupy.cache.whole", "source", ["--fmad=false"], "sm_120")[1] is None
    assert seen == []
    assert "using the whole first-run pack in" in capsys.readouterr().err


def test_a_slow_download_says_how_far_it_is(staged, monkeypatch, capsys):
    """The download names its file, then says size, share and speed while the bytes arrive."""
    import time
    from gpuwm import bridge_assets, progress
    from gpuwm.kernel_aot import Pack
    data = staged.read_bytes()

    def slow(url, dest, *, expected_bytes, progress, urlopen_fn=None):
        dest.write_bytes(data[:len(data) // 2])
        time.sleep(0.5)
        dest.write_bytes(data)

    monkeypatch.setattr(bridge_assets, "download_bundle", slow)
    monkeypatch.setattr(progress, "TRANSFER_LOG_INTERVAL_S", 0.1)
    assert Pack().select("cupy.cache.whole", "source", ["--fmad=false"], "sm_120")[1] is None
    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith("gpuwm: ready-made GPU kernels: ")]
    assert staged.name in lines[0]
    half, whole = progress._size(len(data) // 2), progress._size(len(data))
    assert any(f"{half} of {whole}" in line and "MiB/s" in line for line in lines[1:])


def test_offline_or_unmatched_keeps_the_shipped_images_and_says_so_once(staged, monkeypatch, capsys):
    from gpuwm import bridge_assets
    from gpuwm.kernel_aot import Pack

    def offline(url, dest, *, expected_bytes, progress, urlopen_fn=None):
        raise bridge_assets.BridgeAssetError(f"HTTP 404 from {url}")

    monkeypatch.setattr(bridge_assets, "download_bundle", offline)
    for _ in range(2):
        held = Pack()
        assert held.select("cupy.cache.shipped", "source", ["--fmad=false"], "sm_120")[1] is None
        assert held.select("cupy.cache.whole", "source", ["--fmad=false"], "sm_120")[1] == "module_missing"
    err = capsys.readouterr().err
    assert err.count("could not be fetched (HTTP 404") == 1 and "GPUWM_BRIDGE_ASSET_URL_BASE" in err
    # A local file that is not the pinned bytes is refused, never read.
    folder = staged.parent / "tampered"
    folder.mkdir()
    (folder / staged.name).write_bytes(staged.read_bytes() + b" ")
    from gpuwm import kernel_images
    monkeypatch.setattr(kernel_images, "_RESOLVED", {})
    monkeypatch.setenv("GPUWM_BRIDGE_ASSET_URL_BASE", str(folder))
    assert Pack().select("cupy.cache.whole", "source", ["--fmad=false"], "sm_120")[1] == "module_missing"
    assert "do not match their pin" in capsys.readouterr().err


def test_a_compiler_with_no_pinned_pack_says_so_once(staged, monkeypatch, capsys):
    from gpuwm import kernel_aot
    from gpuwm.kernel_aot import Pack
    monkeypatch.setattr(kernel_aot, "compiler_identity", lambda: dict(IDENTITY, build="unpinned"))
    Pack(), Pack()
    assert capsys.readouterr().err.count("no whole first-run kernel pack is pinned for nvidia-cuda-nvrtc==13.2.86") == 1


def test_aot_off_and_an_explicit_pack_fetch_nothing(staged, monkeypatch):
    from gpuwm import bridge_assets
    from gpuwm.kernel_aot import Pack
    monkeypatch.setattr(bridge_assets, "download_bundle", lambda *a, **k: pytest.fail("fetched"))
    monkeypatch.setenv("GPUWM_AOT", "off")
    assert Pack().reason == "aot_disabled"
    monkeypatch.delenv("GPUWM_AOT")
    monkeypatch.setenv("GPUWM_AOT_PACK", str(staged))
    assert Pack().reason is None


def test_the_first_run_notice_says_the_kernels_load_from_the_whole_pack(staged, monkeypatch):
    """3.0.8 round 4: a fresh install with the whole pack in place printed "first run on this machine -- compiling GPU
    kernels" while it compiled none; asking does not fetch, print or change what the run then loads."""
    from gpuwm import kernel_compile_notice as notice, kernel_images
    state = notice.KernelCacheState(reason=notice.COLD_CACHE, compute_capability="120", entries=0,
                                    entries_for_capability=0, undecodable=0, architectures={})
    assert "compiling GPU kernels" in state.notice and state.compiling
    monkeypatch.setenv("GPUWM_BRIDGE_ASSET_URL_BASE", str(staged.parent))
    assert "load from the prebuilt images (" + staged.name + ")" in state.notice
    # ... and the run is not flipped to COMPILING_GPU_KERNELS for it.
    assert not state.compiling
    assert kernel_images._RESOLVED == {} and kernel_images._SAID == set()


def test_http_404_is_negatively_cached_across_processes_and_offline_env_skips_fetch(staged, monkeypatch, capsys):
    from gpuwm import bridge_assets, kernel_images
    from gpuwm.kernel_aot import Pack

    calls = []

    def not_found(url, dest, *, expected_bytes, progress, urlopen_fn=None):
        calls.append(url)
        raise bridge_assets.BridgeAssetError(f"HTTP 404 from {url}")

    monkeypatch.setattr(bridge_assets, "download_bundle", not_found)
    monkeypatch.delenv(kernel_images.FETCH_ENV, raising=False)
    monkeypatch.delenv(kernel_images.OFFLINE_ENV, raising=False)
    monkeypatch.delenv(kernel_images.IMAGE_URL_BASE_ENV, raising=False)

    assert Pack().select("cupy.cache.shipped", "source", ["--fmad=false"], "sm_120")[1] is None
    assert len(calls) == 1

    monkeypatch.setattr(kernel_images, "_RESOLVED", {})
    monkeypatch.setattr(kernel_images, "_SAID", set())
    assert Pack().select("cupy.cache.shipped", "source", ["--fmad=false"], "sm_120")[1] is None
    assert len(calls) == 1
    assert "not published" in capsys.readouterr().err

    monkeypatch.setattr(kernel_images, "_RESOLVED", {})
    monkeypatch.setattr(kernel_images, "_SAID", set())
    monkeypatch.setenv(kernel_images.IMAGE_URL_BASE_ENV, str(staged.parent))
    assert Pack().select("cupy.cache.whole", "source", ["--fmad=false"], "sm_120")[1] is None

    monkeypatch.delenv(kernel_images.IMAGE_URL_BASE_ENV)
    monkeypatch.setattr(kernel_images, "_RESOLVED", {})
    monkeypatch.setattr(kernel_images, "_SAID", set())
    monkeypatch.setenv(kernel_images.RETRY_SECONDS_ENV, "0")
    monkeypatch.setenv(kernel_images.FETCH_ENV, "0")
    assert Pack().select("cupy.cache.shipped", "source", ["--fmad=false"], "sm_120")[1] is None
    assert len(calls) == 1


def test_another_build_under_the_pinned_name_is_neither_downloaded_nor_asked_for_by_every_process(staged, monkeypatch, capsys, tmp_path):
    """A page that holds a different file under the pinned name: no byte of it is moved, and the next processes of the hour do not ask."""
    import functools
    import http.server
    import threading
    from gpuwm import kernel_images
    from gpuwm.kernel_aot import Pack
    folder, asked, sent = tmp_path / "page", [], []
    folder.mkdir()
    (folder / staged.name).write_bytes(staged.read_bytes() + b"x" * 4_000_000)

    class Page(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            asked.append(self.path)
            super().do_GET()

        def copyfile(self, source, outputfile):
            try:
                while block := source.read(65536):
                    outputfile.write(block)
                    sent.append(len(block))
            except OSError:
                pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Page, directory=str(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv(kernel_images.IMAGE_URL_BASE_ENV, f"http://127.0.0.1:{server.server_port}")
    try:
        for process in range(3):
            monkeypatch.setattr(kernel_images, "_RESOLVED", {})
            monkeypatch.setattr(kernel_images, "_SAID", set())
            assert Pack().select("cupy.cache.shipped", "source", ["--fmad=false"], "sm_120")[1] is None
            assert "another build of this file" in capsys.readouterr().err
    finally:
        server.shutdown()
        server.server_close()
    assert len(asked) == 1
    assert not list((tmp_path / "cupy" / "gpuwm-kernel-images").glob("*.xz*"))
