"""End a test that stands still and name it (a pytest plugin, loaded with -p tools.battery.time_limit).

THE BREAKAGE THIS PREVENTS.  From 28 to 31 Dec 2026 the third Windows shard of every public ci run was cancelled at the
job's 300-minute limit.  The last of them had reported 98 percent of its tests after 38 minutes and then stood still: no
summary, and no name.

A test that runs longer than GPUWM_TEST_LIMIT_SECONDS (45 minutes) has the stack of every thread written to the log and
its worker ended.  xdist reports the test as the one its worker died in and starts another worker, which would run the
same test again, and so on for sixteen workers; so each test leaves a mark while it runs, and one that finds its mark
fails at once instead.
"""
from __future__ import annotations

import faulthandler
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

import pytest

LIMIT_VARIABLE = "GPUWM_TEST_LIMIT_SECONDS"
FOLDER_VARIABLE = "GPUWM_TEST_LIMIT_FOLDER"
LIMIT_SECONDS = 2700.0

# The log, before pytest takes standard error for itself.
_LOG = os.dup(2)
_again = pytest.StashKey[bool]()


def pytest_configure(config):
    if hasattr(config, "workerinput"):
        return
    os.environ[FOLDER_VARIABLE] = config.running_tests = tempfile.mkdtemp(prefix="tests-running-")


def pytest_unconfigure(config):
    folder = getattr(config, "running_tests", None)
    if folder is not None:
        shutil.rmtree(folder, ignore_errors=True)
        os.environ.pop(FOLDER_VARIABLE, None)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_protocol(item):
    mark = Path(os.environ[FOLDER_VARIABLE]) / hashlib.sha256(item.nodeid.encode()).hexdigest()
    item.stash[_again] = mark.exists()
    mark.touch()
    limit = float(os.environ.get(LIMIT_VARIABLE) or LIMIT_SECONDS)
    faulthandler.dump_traceback_later(limit, exit=True, file=_LOG)
    try:
        return (yield)
    finally:
        faulthandler.cancel_dump_traceback_later()
        mark.unlink(missing_ok=True)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    if item.stash.get(_again, False):
        pytest.fail("an earlier worker ended inside this test; its stack is in the log above", pytrace=False)
