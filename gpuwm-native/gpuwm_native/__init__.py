"""Prebuilt native programs for gpuwm, read by ``gpuwm.native_package``."""

from pathlib import Path


def bridges_path():
    """The directory of this platform's programs; it may not exist."""

    return Path(__file__).resolve().parent / "bridges"
