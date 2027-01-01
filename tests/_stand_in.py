# SPDX-License-Identifier: Apache-2.0
"""A small program a test starts in place of one of ours, on every system.

A file that begins with ``#!`` is a program on Linux and macOS only: Windows answers it with "not a valid Win32
application".  There the stand-in is a ``.cmd`` file beside its Python text.
"""
import os
import stat
import sys
from pathlib import Path


def program(path, body, *, holds=""):
    """Write the Python text ``body`` as a program at ``path`` and return the file to start; ``holds`` stands in that file."""
    path = Path(path)
    if os.name == "nt":
        script = path.with_name(path.name + ".py")
        script.write_text(body, encoding="utf-8", newline="\n")
        path = path.with_name(path.name + ".cmd")
        path.write_text(f'@rem {holds}\r\n@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8", newline="")
        return path
    path.write_text(f"#!{sys.executable}\n# stand-in program {holds}\n{body}", encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path
