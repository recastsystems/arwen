"""Border folders for tests: every shapefile the renderer reads, with bytes behind its header, and no geography."""

from __future__ import annotations

from pathlib import Path

from gpuwm import rustwx


def stage_map_files(folder: Path, *, without=()) -> Path:
    """Write :data:`gpuwm.rustwx.BASEMAP_FILES` under ``folder``, all but ``without``."""

    for name in rustwx.BASEMAP_FILES:
        if name not in without:
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"\0" * 200)
            path.with_suffix(".shx").write_bytes(b"\0" * 108)
    return folder
