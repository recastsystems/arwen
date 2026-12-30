"""Pytest plugin: walk the named folders once and collect only the files a list names.

    GPUWM_ONLY_LISTED=FILE python -m pytest -p tools.battery.only_listed tests tilestream

THE BREAKAGE THIS PREVENTS.  Given files, pytest walks the folder of each one again: the 3,300 files of
stage1_files.txt cost 3,300 walks over 3,300 entries, five to six minutes of a core before the first test runs.
Given the folder it walks once.  The files collected are the same, and so are their tests and marks.
"""
from __future__ import annotations

import os
from pathlib import Path


def pytest_configure(config):
    listed = Path(os.environ["GPUWM_ONLY_LISTED"]).read_text(encoding="utf-8").split()
    files = {config.rootpath / name for name in listed}
    missing = sorted(str(path) for path in files if not path.is_file())
    if missing:
        raise RuntimeError(f"the list names files this tree does not have: {missing[:5]}")
    config.only_listed = files | {folder for path in files for folder in path.parents}


def pytest_ignore_collect(collection_path, config):
    return None if collection_path in config.only_listed else True
