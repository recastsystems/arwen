"""A named suite's kernels are a page file of their own, which only a run that asks for one of them fetches.

The breakage this prevents (3.1.5): ``physics_suite = "hrrr_next"`` has kernels no package has room for.  Without the
file a first run of the suite compiles them; in the files every run fetches they would be paid for by every install.
"""
from __future__ import annotations

import base64
import hashlib
import json
import threading
import time

import pytest

from conftest import requires_cupy

IDENTITY = {"nvrtc": [13, 4], "nvrtc_package": "nvidia-cuda-nvrtc==13.4.92", "build": "suite-images-test"}
OPTIONS = ["--fmad=false"]
NAME = "gpuwm-kernel-images-v0-hrrr_next-test.json.xz"


def _row(source, blob=b"\x7fELFimage"):
    from gpuwm.kernel_aot import source_hash
    return {"module_key": "nvrtc.raw." + source_hash(source), "source": source, "arch": "sm_120", "options": OPTIONS,
            "source_sha256": source_hash(source), "cubin_base64": base64.b64encode(blob).decode(),
            "cubin_sha256": hashlib.sha256(blob).hexdigest()}


def _ask(pack, source):
    from gpuwm.kernel_aot import source_hash
    return pack.select("nvrtc.raw." + source_hash(source), source, OPTIONS, "sm_120")[1]


@pytest.fixture
def suite(tmp_path, monkeypatch):
    """An install with one shipped kernel, and a release that has the suite's file."""
    from gpuwm import kernel_aot, kernel_images
    from gpuwm.kernel_pack import digest, write
    for name, value in (("_RESOLVED", {}), ("_SAID", set()), ("_COMING", []), ("_CAME", [])):
        monkeypatch.setattr(kernel_images, name, value)
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cupy"))
    for name in ("GPUWM_BRIDGE_ASSET_URL_BASE", kernel_images.IMAGE_URL_BASE_ENV, kernel_images.FETCH_ENV,
                 kernel_images.OFFLINE_ENV, "GPUWM_AOT", "GPUWM_AOT_PACK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("gpuwm.cards.installed_architectures", lambda: ("sm_120",))
    write(tmp_path / "release" / NAME, IDENTITY, [_row("suite one"), _row("suite two"), _row("shared text")])
    data = (tmp_path / "release" / NAME).read_bytes()
    pins = tmp_path / "kernel-image-pins.json"
    pins.write_text(json.dumps({"schema": kernel_images.PINS_SCHEMA, "release": "v0", "bundles": [], "suites": [
        {"suite": "hrrr_next", "label": "HRRR-Next", "identity_sha256": digest(IDENTITY), "filename": NAME,
         "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
         "sources": [kernel_aot.source_hash(text)[:kernel_images.SOURCE_DIGITS] for text in ("suite one", "suite two")]}]}))
    monkeypatch.setattr(kernel_images, "pins_path", lambda: pins)
    monkeypatch.setattr(kernel_aot, "DEFAULT_PACK", tmp_path / "companion" / "kernel-pack.json")
    write(kernel_aot.unit_pack_path("firstrun", IDENTITY), IDENTITY, [_row("shipped")])
    monkeypatch.setattr(kernel_aot, "compiler_identity", lambda: dict(IDENTITY))
    return tmp_path / "release" / NAME


def _downloads(monkeypatch, suite, seconds=0.0):
    from gpuwm import bridge_assets
    seen = []

    def download(url, dest, *, expected_bytes, progress, urlopen_fn=None):
        seen.append(url.rsplit("/", 1)[1])
        dest.write_bytes(suite.read_bytes()[:100])
        time.sleep(seconds)
        dest.write_bytes(suite.read_bytes())

    monkeypatch.setattr(bridge_assets, "download_bundle", download)
    return seen


def _pack():
    """The Pack of a run, as gpuwm.kernel_aot.install makes it."""
    from gpuwm import kernel_images
    from gpuwm.kernel_aot import Pack
    held = Pack()
    held.awaits = kernel_images.when_here(held.take)
    held.suites = kernel_images.suite_sources(held._measured)
    return held


def test_a_run_without_the_suite_never_asks_for_its_file(suite, monkeypatch):
    seen = _downloads(monkeypatch, suite)
    held = _pack()
    assert _ask(held, "shipped") is None
    assert _ask(held, "a kernel of nobody") == "module_missing"
    assert _ask(held, "shared text") == "module_missing"      # in the file, but not what the file is for
    assert seen == [] and not held.awaits


def test_the_first_kernel_of_the_suite_fetches_its_file_once_and_waits_for_it(suite, monkeypatch, capsys):
    seen = _downloads(monkeypatch, suite, seconds=0.5)
    held, answers = _pack(), {}
    threads = [threading.Thread(target=lambda text=text: answers.update({text: _ask(held, text)}))
               for text in ("suite one", "suite two", "suite one ", "shipped")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert answers == {"suite one": None, "suite two": None, "suite one ": "module_missing", "shipped": None}
    assert _ask(held, "shared text") is None                  # the whole file is read
    assert seen == [NAME]
    err = capsys.readouterr().err
    assert err.count("fetching the ready-made GPU kernels of HRRR-Next") == 1 and err.count("fetched kernel images for HRRR-Next") == 1
    # The next run reads it from the cache.
    from gpuwm import kernel_images
    monkeypatch.setattr(kernel_images, "_RESOLVED", {})
    assert _ask(_pack(), "suite two") is None and seen == [NAME]


@pytest.mark.parametrize("how", ["refused", "offline", "folder"])
def test_a_file_that_does_not_come_is_one_plain_sentence(suite, monkeypatch, capsys, tmp_path, how):
    from gpuwm import bridge_assets, kernel_images
    if how == "refused":
        def download(url, dest, **_):
            raise bridge_assets.BridgeAssetError(f"HTTP 404 from {url}")
        monkeypatch.setattr(bridge_assets, "download_bundle", download)
    elif how == "offline":
        monkeypatch.setenv(kernel_images.OFFLINE_ENV, "1")
    else:
        monkeypatch.setenv(kernel_images.IMAGE_URL_BASE_ENV, str(tmp_path / "empty"))
    held = _pack()
    assert [_ask(held, text) for text in ("suite one", "suite two", "shipped")] == ["module_missing", "module_missing", None]
    lines = [line for line in capsys.readouterr().err.splitlines() if NAME in line]
    assert len(lines) == 1
    assert lines[0].startswith(f"gpuwm: the ready-made GPU kernels of HRRR-Next ({NAME}) could not be fetched (")
    assert lines[0].endswith("), so this run compiles them once and goes on")


@pytest.mark.parametrize("name, value", [("GPUWM_AOT", "off"), ("GPUWM_AOT_PACK", "own.json")])
def test_no_suite_file_is_read_where_the_packs_are_off_or_named(suite, monkeypatch, name, value):
    from gpuwm import kernel_images
    assert set(kernel_images.suite_sources(IDENTITY).values()) == {"hrrr_next"}
    monkeypatch.setenv(name, value)
    assert kernel_images.suite_sources(IDENTITY) == {}


def test_the_early_compile_leaves_the_suites_kernels_to_their_file(suite):
    """Breakage: kernels begun before the forecast start were compiled there although their file was about to come."""
    from gpuwm import early_compile
    texts = early_compile._suite_texts(IDENTITY)
    assert early_compile._in_a_suite_file({"source": "suite one"}, texts)
    assert not early_compile._in_a_suite_file({"source": "shared text"}, texts)
    assert not early_compile._in_a_suite_file({"source": "suite one"}, {})


@requires_cupy
def test_every_text_the_pins_name_is_composed_by_this_tree():
    """THE BREAKAGE: a pin names a suite's kernel texts by their digest.  After an edit of one of them its runs ask for a
    text no pin names, fetch nothing and compile, and no line says so.  The edit builds the files again in the same change:

        python tools/build_suite_packs.py --suite hrrr_next --page DIR --out DIR --recordings REC --python ...
    """
    from tools import build_suite_packs
    assert build_suite_packs.changed() == []


@requires_cupy
def test_a_text_that_moved_and_a_text_without_a_call_are_named():
    from tools import build_suite_packs as tool
    call, made = ["file", "winter_pbl"], "0" * 64
    ledger = {"suites": {"hrrr_next": {made: {"call": call, "mode": "door"}, "1" * 64: {"cupy": "cupy_add"}}}}
    pins = {"suites": [{"suite": "hrrr_next", "filename": "one.json.xz", "sources": ["0" * 16, "1" * 16, "2" * 16]}]}
    moved, unknown = tool.changed(ledger, pins)
    assert json.dumps(call) in moved and "now composes" in moved and unknown == "one.json.xz: the text 2222222222222222 has no call"


def test_each_compiler_of_the_release_has_the_suites_file():
    """The pins of a release with a suite's files name one for each compiler that has a whole first-run pack, and no text
    twice; a pin file without them is one made before tools/build_suite_packs.py ran."""
    from gpuwm.kernel_images import SOURCE_DIGITS, load_pins
    pins = load_pins()
    for suite in {name for _key, name in pins["suites"]}:
        rows = {key: pin for (key, name), pin in pins["suites"].items() if name == suite}
        assert set(rows) == set(pins["bundles"])
        for key, pin in rows.items():
            assert pin["filename"] == f"gpuwm-kernel-images-{pins['release']}-{suite}-{key[:16]}.json.xz"
            assert pin["sources"] and pin["sources"] == sorted(set(pin["sources"])) and {len(s) for s in pin["sources"]} == {SOURCE_DIGITS}


def test_what_a_card_or_compiler_cannot_build_is_left_to_the_engine():
    from tools.build_suite_packs import refused
    barrier = {"source": "__reduce_max_sync(x)", "options": []}
    twice = {"source": "", "options": ["--ftz=true", "-ftz=true"]}
    assert refused(barrier, "13.4.92", "sm_75") and not refused(barrier, "13.4.92", "sm_80")
    assert refused(twice, "12.8.93", "sm_120") and not refused(twice, "12.9.86", "sm_120")
    assert not refused({**twice, "options": [*twice["options"], "-DRETAIN_SUBNORMALS_KEY=1"]}, "12.8.93", "sm_120")
