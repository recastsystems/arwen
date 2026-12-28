"""Verified GEOG baselines for independent ERA5 and GFS preparations.

Only the sampler's fields live here. Land-use metadata, high-resolution
overlays and the blend toward the driving terrain are resolved again by
the adapter. A finished run's native-static.npz is not a valid baseline.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from gpuwm.io import npfiles
from . import build, rust_bridge
from .geog import _TILE_RE
from .sampling_contract import PORTABLE_SAMPLING_CONTRACT, current_sampling_contract


def _encode(value):
    return json.dumps(value, default=str, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_encode(value)).hexdigest()


def _cache_dir():
    from .highres_production import default_highres_cache_root
    return default_highres_cache_root().parent / "direct-geog-v1"


def _supported(grid, selection):
    # Ancestor grids, external products and optional layers have further
    # inputs outside the nine standard GEOG coverage records.
    return (selection.static_source is None and not selection.orographic
            and not selection.gwdo_480 and not selection.lake_depth
            and grid._translation_reference is None and grid._nest_placement is None
            and current_sampling_contract() == PORTABLE_SAMPLING_CONTRACT)


def _key(grid, selection):
    from gpuwm import numerics, wrf_exact

    here = Path(__file__).parent
    code = [npfiles.sha256_file(here / name) for name in (
        "direct_cache.py", "build.py", "geog.py", "projection.py", "lambert.py",
        "terrain_smoothing.py", "rust_bridge.py")]
    return _digest((grid._rust_spec(), asdict(selection), build.HALO, code,
                    PORTABLE_SAMPLING_CONTRACT, numerics.peek(), wrf_exact.ENABLED,
                    npfiles.sha256_file(rust_bridge.load()._name)))


def _inventory(selection):
    # The set of filenames participates in inferred dataset geometry. Stat
    # signatures guard against concurrent replacement while sampling. They
    # never substitute for the content checks on the actual donors.
    result = {}
    for role in build._DEFAULT_GEOG_DIRS:
        directory = selection.path(role)
        entries = {}
        for path in directory.iterdir():
            if _TILE_RE.fullmatch(path.name):
                info = path.stat()
                entries[path.name] = (info.st_dev, info.st_ino, info.st_size,
                                      info.st_mtime_ns, info.st_ctime_ns)
        result[role] = (npfiles.sha256_file(directory / "index"), entries)
    return result


def _binding(key, selection, inventory, donors):
    # Resolve names only inside the live selection, never from cached paths.
    if set(donors) != set(inventory):
        raise ValueError("incomplete cached GEOG coverage")
    evidence = {}
    for role, (index, files) in inventory.items():
        if not donors[role] or any(name not in files for name in donors[role]):
            raise ValueError("missing GEOG tile")
        hashes = {name: npfiles.sha256_file(selection.path(role) / name)
                  for name in donors[role]}
        evidence[role] = (index, sorted(files), hashes)
    return _digest((key, evidence))


def _donors(selection, report):
    if set(report) != set(build._DEFAULT_GEOG_DIRS):
        raise ValueError("static sampler did not report the complete baseline")
    result = {}
    for role, item in report.items():
        if (item["status"] != "PASS" or item["field"] != role
                or Path(item["dataset"]).resolve() != selection.path(role).resolve()
                or len(item["required_tiles"]) != item["required_tile_count"]):
            raise ValueError("unverified GEOG coverage")
        result[role] = [tile["relative_path"] for tile in item["required_tiles"]]
    return result


def _words(fields):
    return _digest({name: (value.dtype.str, value.shape, npfiles.sha256(np.ascontiguousarray(value)))
                    for name, value in fields.items()})


def _read(path, key, selection, inventory):
    with npfiles.load(path, allow_pickle=False) as archive:
        donors, source, expected = json.loads(archive["_binding"].tobytes())
        if source != _binding(key, selection, inventory, donors):
            return None
        fields = archive.read_many([name for name in archive.files if name != "_binding"],
                                   workers=1)
    return fields if _words(fields) == expected and inventory == _inventory(selection) else None


def _write(path, key, selection, inventory, report, fields):
    donors = _donors(selection, report)
    source = _binding(key, selection, inventory, donors)
    if inventory != _inventory(selection):
        return
    record = np.frombuffer(_encode([donors, source, _words(fields)]), dtype=np.uint8)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    os.close(fd)
    try:
        npfiles.write_archive(name, {"_binding": record, **fields}, workers=1)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


_CACHE_ERRORS = (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError,
                 OverflowError, UnicodeError)


def root_fields(grid, selection, *, timing_report=None):
    """Read a matching raw field set, or run the ordinary build on a miss."""
    started = time.perf_counter()
    path = None
    if _supported(grid, selection):
        try:
            actual = build._seam_repaired_selection(selection, selection.root, grid=grid)
            key = _key(grid, actual)
            inventory = _inventory(actual)
            path = _cache_dir() / (key + ".npz")
            fields = _read(path, key, actual, inventory)
            if fields is not None:
                if timing_report is not None:
                    timing_report.update(cached=True, seconds=time.perf_counter() - started)
                return fields
        except _CACHE_ERRORS:
            pass  # An unavailable or damaged cache must not prevent a fresh build.

    report = {} if path is not None else None
    fields = build.build_static(grid, selection.root, selection=selection,
                               source_coverage_report=report, timing_report=timing_report)
    if path is not None:
        try:
            _write(path, key, actual, inventory, report, fields)
        except _CACHE_ERRORS:
            pass
    return fields
