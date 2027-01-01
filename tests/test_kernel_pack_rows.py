"""A start reads a pack's rows alone and a group of images where one is used (gpuwm.kernel_pack)."""
from __future__ import annotations

import base64
import hashlib
import json
import lzma

import pytest

from gpuwm import kernel_pack

COMPILER = {"cupy": "x"}


@pytest.fixture
def pack(tmp_path, monkeypatch):
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("_GROUPS", "_UNPACKED", "_GROUP_LOCKS"):
        monkeypatch.setattr(kernel_pack, name, type(getattr(kernel_pack, name))())
    images = [bytes([65 + i]) * (400 + i) for i in range(3)]
    packed = [lzma.compress(blob) for blob in images]
    names = [hashlib.sha256(blob).hexdigest() for blob in packed]
    rows = [{"module_key": f"unit{i}", "cubin_sha256": hashlib.sha256(blob).hexdigest(), "note": "\u00b5 \"quoted\"",
             "cubin_group": {"sha256": name, "offset": 0, "bytes": len(blob)}}
            for i, (blob, name) in enumerate(zip(images, names))]
    document = {"schema": kernel_pack.GROUPED_SCHEMA, "compiler": COMPILER,
                "entries": [{"arguments": row, "sha256": kernel_pack.digest(row)} for row in rows],
                "groups": {name: base64.b64encode(blob).decode() for name, blob in zip(names, packed)}}
    path = tmp_path / "pack.json.xz"
    path.write_bytes(lzma.compress(json.dumps(document).encode()))
    return path, rows, images


def _another_process():
    kernel_pack._GROUPS.clear(), kernel_pack._UNPACKED.clear(), kernel_pack._GROUP_LOCKS.clear()


def _files(tmp_path):
    folder = tmp_path / "cache" / kernel_pack.DECODED_SUBDIR
    (copy,), (kept,) = folder.glob("*.json"), folder.glob("*.rows")
    return copy, kept


def test_the_second_process_parses_the_rows_alone(pack, tmp_path, monkeypatch):
    path, rows, images = pack
    assert kernel_pack.read(path, COMPILER) == rows
    _another_process()
    monkeypatch.setattr(kernel_pack, "_load", lambda path: pytest.fail("the whole pack was parsed again"))
    again = kernel_pack.read(path, COMPILER)
    assert again == rows and [list(row) for row in again] == [list(row) for row in rows]
    assert all(isinstance(place, tuple) for place in kernel_pack._GROUPS.values()) and len(kernel_pack._GROUPS) == 3
    assert [kernel_pack.image(row) for row in again] == images


def test_damaged_rows_or_a_changed_copy_are_read_from_the_whole_pack(pack, tmp_path):
    path, rows, images = pack
    kernel_pack.read(path, COMPILER)
    copy, kept = _files(tmp_path)
    whole = kept.read_bytes()
    for damage in (b"", whole[:-3], whole.replace(b"unit1", b"unit9"), b"0" * 64 + b"\n{}"):
        kept.write_bytes(damage)
        _another_process()
        assert kernel_pack.read(path, COMPILER) == rows and kept.read_bytes() == whole
    copy.write_bytes(copy.read_bytes() + b" ")
    _another_process()
    assert kernel_pack.read(path, COMPILER) == rows
    assert [kernel_pack.image(row) for row in rows] == images


def test_a_copy_damaged_or_gone_after_the_start_costs_no_image(pack, tmp_path):
    path, rows, images = pack
    kernel_pack.read(path, COMPILER)
    copy, _ = _files(tmp_path)
    for harm in (lambda: copy.write_bytes(b"x" * copy.stat().st_size), copy.unlink):
        _another_process()
        kernel_pack.read(path, COMPILER)
        harm()
        assert [kernel_pack.image(row) for row in rows] == images
        _another_process()
        assert kernel_pack.read(path, COMPILER) == rows


def test_another_compiler_is_refused_as_before(pack):
    path, rows, _ = pack
    kernel_pack.read(path, COMPILER)
    _another_process()
    with pytest.raises(ValueError, match="built for compiler"):
        kernel_pack.read(path, {"cupy": "y"})
    assert kernel_pack.read(path, COMPILER) == rows
