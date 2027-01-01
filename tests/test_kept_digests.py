"""Answers read from installed files are used again only while every file is untouched (gpuwm.kept_digests)."""
import json
import os
from pathlib import Path

import pytest

from gpuwm import file_digest, kept_digests
from gpuwm.kernel_dependencies import include_tree_dependencies

pytestmark = pytest.mark.skipif(os.name != "posix", reason="nothing is kept where the change time is not to be had")


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUWM_KERNEL_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv(kept_digests.ENVIRONMENT, raising=False)
    monkeypatch.setattr(kept_digests, "SETTLED_S", 0.0)
    file_digest.forget()
    return tmp_path / "cache" / "digests"


@pytest.fixture(params=["library", "without the library"], autouse=True)
def reader(request, monkeypatch):
    """The project's library reads the files, or Python where it is not installed."""
    from gpuwm.io import files_ahead
    if request.param == "library":
        if files_ahead._library() is None:
            pytest.skip("the netcdf_writer library is not built here")
    else:
        monkeypatch.setattr(files_ahead, "_library", lambda: None)


@pytest.fixture
def reads(monkeypatch):
    """Every header read, by name: in a request to the library or through Path.read_bytes (the store's own records left
    out)."""
    from gpuwm.io import files_ahead
    seen, read, begin = [], Path.read_bytes, files_ahead.begin

    def begun(paths, **kwargs):
        paths = list(paths)
        seen.extend(Path(path).name for path in paths)
        return begin(paths, **kwargs)
    monkeypatch.setattr(files_ahead, "begin", begun)

    def counted(self):
        if self.suffix != ".json":
            seen.append(self.name)
        return read(self)
    monkeypatch.setattr(Path, "read_bytes", counted)
    return seen


def headers(tmp_path):
    root = tmp_path / "include"
    (root / "sub").mkdir(parents=True)
    (root / "a.h").write_text('#include "sub/b.h"\n')
    (root / "sub" / "b.h").write_text("int b = 1;\n", newline="\n")
    (root / "sub" / "plain").write_text('#include "../../outside.h"\n')
    (tmp_path / "outside.h").write_text("int o = 1;\n", newline="\n")
    return root


def bound(root):
    """The binding as a new process makes it."""
    return include_tree_dependencies([f"-I{root}"], {})[0]["tree_sha256"]


def rewrite(path, text):
    """Other bytes of the same length with the old modification time put back."""
    before = path.stat()
    assert len(text) == before.st_size
    path.write_text(text, newline="\n")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_mtime_ns == before.st_mtime_ns


def test_a_second_run_reads_no_header(tmp_path, store, reads):
    root = headers(tmp_path)
    first = bound(root)
    assert {"a.h", "b.h", "plain", "outside.h"} <= set(reads)
    reads.clear()
    assert bound(root) == first and reads == []


def test_the_kept_answer_is_the_one_the_bytes_give(tmp_path, store, monkeypatch):
    root = headers(tmp_path)
    bound(root)
    kept = bound(root)
    monkeypatch.setenv(kept_digests.ENVIRONMENT, "off")
    assert bound(root) == kept


@pytest.mark.parametrize("breakage", ["changed", "changed with its time put back", "added", "removed", "outside",
                                      "replaced by an older file"])
def test_a_header_that_moved_is_read_again(tmp_path, store, breakage):
    root = headers(tmp_path)
    first = bound(root)
    assert bound(root) == first
    if breakage == "changed":
        (root / "sub" / "b.h").write_text("int b = 22;\n")
    elif breakage == "changed with its time put back":
        rewrite(root / "sub" / "b.h", "int b = 2;\n")
    elif breakage == "added":
        (root / "sub" / "c.h").write_text("")
    elif breakage == "removed":
        (root / "sub" / "b.h").unlink()
    elif breakage == "outside":
        rewrite(tmp_path / "outside.h", "int o = 2;\n")
    else:
        other = tmp_path / "older.h"
        other.write_text("int b = 9;\n")
        os.utime(other, ns=(1, 1))
        os.replace(other, root / "sub" / "b.h")
    assert bound(root) != first


def test_a_refused_tree_is_refused_again_and_taken_once_it_is_right(tmp_path, store, reads):
    root = headers(tmp_path)
    (root / "a.h").write_text("#include </etc/other.h>\n")
    for _ in range(2):
        with pytest.raises(ValueError, match="escape include roots"):
            bound(root)
        reads.clear()
    with pytest.raises(ValueError, match="escape include roots"):
        bound(root)
    assert reads == []
    (root / "a.h").write_text("int a;\n")
    assert bound(root)


def test_files_written_just_now_are_not_kept(tmp_path, store, reads, monkeypatch):
    monkeypatch.setattr(kept_digests, "SETTLED_S", 60.0)
    root = headers(tmp_path)
    bound(root)
    reads.clear()
    bound(root)
    assert "b.h" in reads and not store.exists()


def test_a_damaged_record_is_no_record(tmp_path, store, reads):
    root = headers(tmp_path)
    first = bound(root)
    records = list(store.glob("*.json"))
    assert records
    for record in records:
        row = json.loads(record.read_text())
        if isinstance(row["value"], dict):
            row["value"]["sha256"][0] = "0" * 64
            record.write_text(json.dumps(row))
    assert bound(root) == first
    for record in records:
        record.write_text("{")
    assert bound(root) == first


def test_the_compiler_library_is_hashed_once_and_again_when_it_is_replaced(tmp_path, store, monkeypatch):
    library = tmp_path / "libnvrtc.so.13"
    library.write_bytes(b"\x7fELF one")
    from gpuwm.certify import compile_platform
    monkeypatch.setattr(compile_platform, "_loaded_library_path", lambda: str(library))
    hashed, inner = [], file_digest._hash
    monkeypatch.setattr(file_digest, "_hash", lambda path, *rest: hashed.append(path) or inner(path, *rest))
    first = compile_platform.nvrtc_library()
    assert first["status"] == "resolved" and len(hashed) == 1
    file_digest.forget()        # another process
    assert compile_platform.nvrtc_library() == first and len(hashed) == 1
    rewrite(library, "\x7fELF two")
    assert compile_platform.nvrtc_library()["sha256"] != first["sha256"] and len(hashed) == 2


def test_library_headers_a_source_names_are_found_without_reading_the_tree_again(tmp_path, store, reads, monkeypatch):
    from gpuwm import kernel_dependencies
    root = headers(tmp_path)
    (root / "blas.h").write_text('#include "blas_types.h"\n')
    (root / "blas_types.h").write_text("typedef int t;\n")
    library = frozenset({(root / "blas.h").resolve(), (root / "blas_types.h").resolve()})
    monkeypatch.setattr(kernel_dependencies, "_LIBRARY_FILES", library)

    def rows(source):
        return include_tree_dependencies([f"-I{root}"], {}, source=source)[0]["tree_sha256"]
    named, unnamed = rows("#include <blas.h>"), rows("int x;")
    assert named != unnamed
    reads.clear()
    assert (rows("#include <blas.h>"), rows("int x;")) == (named, unnamed) and reads == []
    rewrite(root / "blas_types.h", "typedef int u;\n")
    assert rows("#include <blas.h>") != named and rows("int x;") == unnamed


def test_readiness_header_binding_reads_changed_bytes_only(tmp_path, store, reads):
    from gpuwm.forecast_readiness import _files
    root = headers(tmp_path)
    first = _files(root)
    reads.clear()
    assert _files(root) == first and reads == []
    rewrite(root / "sub" / "b.h", "int b = 3;\n")
    assert _files(root) != first
    (root / "linked").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="linked header directory"):
        _files(root)


def test_a_table_read_on_demand_uses_the_same_reader_as_prefetch(tmp_path, store, monkeypatch):
    import hashlib
    from gpuwm.io import files_ahead

    path = tmp_path / "table.bin"
    body = bytes(range(256)) * 8193
    path.write_bytes(body)
    begin = files_ahead.begin
    requested = []

    def observed(paths, **options):
        requested.extend(paths)
        return begin(paths, **options)

    monkeypatch.setattr(files_ahead, "begin", observed)
    for _ in range(2):
        assert file_digest.sha256_file(path) == hashlib.sha256(body).hexdigest()
    assert requested == ([str(path)] if files_ahead._library() is not None else [])
    other = tmp_path / "replacement"
    other.write_bytes(body[::-1])
    other.replace(path)
    assert file_digest.sha256_file(path) == hashlib.sha256(body[::-1]).hexdigest()
