"""Files read and digested beside the caller (gpuwm.io.files_ahead, crates/netcdf-writer/src/ahead.rs)."""
import gc
import hashlib
import os
import signal
import threading
import time

import numpy as np
import pytest

from gpuwm.io import files_ahead


@pytest.fixture(params=["library", "without the library"], autouse=True)
def reader(request, monkeypatch):
    if request.param == "library":
        if files_ahead._library() is None:
            pytest.skip("the netcdf_writer library is not built here")
    else:
        monkeypatch.setattr(files_ahead, "_library", lambda: None)
    return request.param


def test_every_file_of_a_list_is_told_apart(tmp_path):
    contents = {f"{number}.h": os.urandom(37 * number) for number in range(200)}
    contents["include.h"] = b'#include "../above.h"\n'
    contents["bracket"] = b"x" * (1 << 20) + b"</"
    contents["seam.h"] = b"." * ((1 << 20) - 1) + b'"/' + b"." * 9
    contents["a name with \xc3\xa9"] = b""
    paths = []
    for name, data in contents.items():
        paths.append(tmp_path / name)
        paths[-1].write_bytes(data)
    marks = (b'"/', b'"../', b"</")
    sums, found = files_ahead.begin(paths, marks=marks).sums()
    assert sums == [hashlib.sha256(data).hexdigest() for data in contents.values()]
    assert found == [sum(1 << k for k, mark in enumerate(marks) if mark in data) for data in contents.values()]
    assert found[200:203] == [2, 4, 1]
    request = files_ahead.begin(paths, threads=2)
    held = request[201]
    assert (held.sha256, held.size, held.data, held.parts, held.marks) == (sums[201], (1 << 20) + 2, None, (), 0)


def test_the_bytes_and_the_parts_of_a_table(tmp_path):
    numbers = np.arange(300000, dtype="<f8")
    numbers[70000] = np.inf
    path = tmp_path / "table"
    path.write_bytes(b"head" + numbers.tobytes() + b"tail")
    parts = [(4, 8 * 70000), (4, 8 * 70001), (4 + 8 * 70001, 8 * 229999), (0, 0)]
    held = files_ahead.begin([path], keep=True, parts=[parts])[0]
    data = path.read_bytes()
    assert held.data == data and held.data.readonly
    assert [sha for sha, _finite in held.parts] == [hashlib.sha256(data[at:at + size]).hexdigest() for at, size in parts]
    assert [finite for _sha, finite in held.parts] == [True, False, True, True]
    # The bytes stay for as long as an array looks at them, though the request is gone.
    seen = np.frombuffer(held.data, dtype="<f8", offset=4, count=70000)
    del held
    gc.collect()
    others = [files_ahead.begin([path], keep=True)[0].size for _ in range(8)]
    assert np.array_equal(seen, np.arange(70000)) and not seen.flags.writeable and set(others) == {len(data)}


def test_what_is_wrong_with_a_file_is_said_by_the_one_who_asks_each_time(tmp_path):
    good, absent, short = tmp_path / "good", tmp_path / "absent", tmp_path / "short"
    good.write_bytes(b"1")
    short.write_bytes(b"12345678")
    request = files_ahead.begin([good, absent, short], keep=True, parts=[[], [], [(4, 8)]])
    assert request[0].sha256 == hashlib.sha256(b"1").hexdigest()
    for _ in range(2):
        with pytest.raises(FileNotFoundError):
            request[1]
        with pytest.raises(OSError, match="cut off at 8 bytes"):
            request[2]
    with pytest.raises(FileNotFoundError):
        files_ahead.begin([good, absent]).sums()
    assert files_ahead.begin([]).sums() == ([], [])


def test_python_goes_on_while_the_library_reads(tmp_path, reader):
    if reader != "library":
        pytest.skip("Python's own threads take turns with the caller")
    path = tmp_path / "large"
    path.write_bytes(bytes(400_000_000))
    begun = time.perf_counter()
    request = files_ahead.begin([path])
    asked = time.perf_counter() - begun
    threads = threading.active_count()
    digest = request[0].sha256
    whole = time.perf_counter() - begun
    assert digest == hashlib.sha256(bytes(400_000_000)).hexdigest()
    assert threads == threading.active_count() and asked < whole / 4


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
def test_a_forked_process_is_told_that_the_reading_is_not_its_own(tmp_path, reader):
    if reader != "library":
        pytest.skip("only the library's threads are asked about here")
    path = tmp_path / "file"
    path.write_bytes(b"1")
    request = files_ahead.begin([path])
    child = os.fork()
    if child == 0:
        signal.alarm(20)    # it would wait for threads it does not have
        try:
            request[0]
        except OSError:
            os._exit(7)
        os._exit(0)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 7
    assert request[0].size == 1
