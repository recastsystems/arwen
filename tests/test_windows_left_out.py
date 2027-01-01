# SPDX-License-Identifier: Apache-2.0
"""On Windows a test is left out for what it asks of Linux itself; a line of the program that asks for it stays a failure."""
import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import _what_windows_lacks

REPO = Path(__file__).resolve().parents[1]


def _error(call):
    with pytest.raises(BaseException) as caught:
        call()
    return caught.value


def _of(name, text):
    """The error of ``text`` as a file of this name raises it."""
    return _error(lambda: exec(compile(text, str(REPO / name), "exec"), {}))


ABSENT = """raise AttributeError("module 'os' has no attribute 'geteuid'")"""


def test_a_call_of_posix_counts_where_a_test_makes_it():
    assert _what_windows_lacks(_of("tests/test_x.py", ABSENT)) == "calls os.geteuid"
    assert _what_windows_lacks(_of("tests/helpers.py", ABSENT)) == "calls os.geteuid"
    assert _what_windows_lacks(_of("gpuwm/x.py", ABSENT)) is None
    assert _what_windows_lacks(_of("tests/test_x.py", ABSENT.replace("geteuid", "get_uid"))) is None
    assert _what_windows_lacks(_of("tests/test_x.py", "raise ModuleNotFoundError(name='fcntl')")) == "imports fcntl"
    assert _what_windows_lacks(_of("tests/test_x.py", "raise ModuleNotFoundError(name='xarray')")) is None


def test_a_monkeypatch_of_what_is_not_there_counts(monkeypatch):
    monkeypatch.delattr(os, "geteuid", raising=False)
    assert _what_windows_lacks(_error(lambda: monkeypatch.setattr(os, "geteuid", int))) == "calls os.geteuid"


def test_a_name_with_a_colon_counts_where_a_test_writes_it():
    told = f"raise OSError({errno.EINVAL}, 'Invalid argument', NAME)"
    colon, plain = repr(r"C:\run\met_em.d01.2024-05-21_18:00:00.nc"), repr(r"C:\run\met_em.nc")
    assert _what_windows_lacks(_of("tests/test_x.py", told.replace("NAME", colon))) == "writes a file name with a colon"
    assert _what_windows_lacks(_of("gpuwm/x.py", told.replace("NAME", colon))) is None
    assert _what_windows_lacks(_of("tests/test_x.py", told.replace("NAME", plain))) is None


@pytest.mark.parametrize("first", [b"#!/bin/sh\n", b"MZ"])
def test_a_script_in_the_place_of_a_program_counts(tmp_path, first):
    (tmp_path / "tool").write_bytes(first)         # not executable here, no program on Windows: an OSError on both
    error = _error(lambda: subprocess.run([str(tmp_path / "tool"), "--version"]))
    assert isinstance(error, OSError)
    assert _what_windows_lacks(error) == ("stands a script in for a program" if first.startswith(b"#!") else None)


def test_what_passes_on_linux_is_never_left_out_there():
    import conftest
    assert conftest._ON_WINDOWS is (sys.platform == "win32")
