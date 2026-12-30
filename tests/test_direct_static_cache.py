"""Direct preparation may reuse only the exact unblended GEOG fields."""
from dataclasses import replace
import os
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.io import npfiles
from gpuwm.static import build, direct_cache
from gpuwm.static.lambert import LambertGrid


@pytest.fixture
def root(tmp_path, monkeypatch):
    selection = build.GeogSelection.fallback(tmp_path / "source")
    grid = LambertGrid(40., -92., 30., 60., -90., 3000., 3000., 4, 3)
    cache = tmp_path / "cache"
    filename = "00001-00003.00001-00002"
    for role in build._DEFAULT_GEOG_DIRS:
        folder = selection.path(role)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "index").write_bytes(b"version-a")
        (folder / filename).write_bytes(b"123456")

    calls = []
    def sample(grid, root, *, selection, source_coverage_report, timing_report):
        calls.append(grid.known_x)
        if source_coverage_report is not None:
            for name in build._DEFAULT_GEOG_DIRS:
                source_coverage_report[name] = {
                    "status": "PASS", "field": name, "dataset": str(selection.path(name)),
                    "required_tiles": [{"relative_path": filename}], "required_tile_count": 1}
        raw = (selection.path("terrain") / filename).read_bytes()
        return {"HGT_M": np.frombuffer(raw, np.uint8).astype(float).reshape(2, 3)}

    monkeypatch.setattr(build, "build_static", sample)
    monkeypatch.setattr(build, "_seam_repaired_selection", lambda selected, *a, **kw: selected)
    monkeypatch.setattr(direct_cache, "_cache_dir", lambda: cache)
    monkeypatch.setattr(direct_cache, "current_sampling_contract",
                        lambda: direct_cache.PORTABLE_SAMPLING_CONTRACT)
    monkeypatch.setattr(direct_cache.rust_bridge, "load", lambda: SimpleNamespace(_name=__file__))
    return SimpleNamespace(grid=grid, selection=selection, calls=calls, cache=cache,
                           tile=selection.path("terrain") / filename)


def test_direct_baseline_keeps_original_before_any_blend(root):
    original = direct_cache.root_fields(root.grid, root.selection)
    expected = original["HGT_M"].tobytes()
    original["HGT_M"][:] = -1.
    timing = {}
    second = direct_cache.root_fields(root.grid, root.selection, timing_report=timing)
    assert len(root.calls) == 1
    assert timing["cached"]
    assert second["HGT_M"].tobytes() == expected


def test_geog_tile_same_size_and_timestamp_still_invalidates(root):
    def read():
        return direct_cache.root_fields(root.grid, root.selection)["HGT_M"].tobytes()
    first = read()
    info = root.tile.stat()
    root.tile.write_bytes(b"654321")
    os.utime(root.tile, ns=(info.st_atime_ns, info.st_mtime_ns))
    assert first != read()
    root.tile.with_name("index").write_bytes(b"version-b")
    read()
    assert len(root.calls) == 3
    root.tile.unlink()
    with pytest.raises(FileNotFoundError):
        read()


def test_cache_corruption_is_a_miss(root):
    expected = direct_cache.root_fields(root.grid, root.selection)["HGT_M"].tobytes()
    path, = root.cache.glob("*.npz")
    with npfiles.load(path) as archive:
        fields = archive.read_many(workers=1)
    fields["HGT_M"][0, 1] = -91.
    npfiles.savez(path, **fields)
    assert direct_cache.root_fields(root.grid, root.selection)["HGT_M"].tobytes() == expected
    path.write_bytes(b"incomplete")
    assert direct_cache.root_fields(root.grid, root.selection)["HGT_M"].tobytes() == expected
    assert len(root.calls) == 3


def test_changed_root_geometry_cache_miss(root):
    direct_cache.root_fields(root.grid, root.selection)
    moved = LambertGrid(40., -92., 30., 60., -90., 3000., 3000., 4, 3, known_x=1.25)
    direct_cache.root_fields(moved, root.selection)
    assert len(root.calls) == 2


@pytest.mark.parametrize("extra", [{"orographic": ("VAR",)}, {"lake_depth": True},
                                   {"gwdo_480": True}, {"static_source": object()}])
def test_additional_geography_always_uses_its_own_builder(root, extra):
    selection = replace(root.selection, **extra)
    direct_cache.root_fields(root.grid, selection)
    direct_cache.root_fields(root.grid, selection)
    assert len(root.calls) == 2
    assert not root.cache.exists()


def test_cache_storage_failure_does_not_block_preparation(root):
    root.cache.write_bytes(b"file")
    direct_cache.root_fields(root.grid, root.selection)
    direct_cache.root_fields(root.grid, root.selection)
    assert len(root.calls) == 2
