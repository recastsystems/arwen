"""The numbers of a grid reach the static library with every bit, and its arrays are those of the Python route.

THE BREAKAGE THIS PREVENTS (29 Dec 2026): a grid goes to the library as JSON, and serde_json reads a number exactly only
with its feature ``float_roundtrip``.  A build of the whole workspace had it through other crates; a build of the library
alone did not.  ``ref_lon = -96.98943818117971`` was read one unit in the last place off, and 131,799 of 441,000 longitudes
of a 701 x 631 Lambert grid moved.  The older comparison used round numbers, which every reader gets right.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

RUSTWX = Path(__file__).resolve().parents[1] / "tools" / "rustwx"
KINDS = ("latitude", "longitude", "map factor", "Coriolis F", "Coriolis E", "sine", "cosine")

#: Working sizes; none of the numbers is round.
GRIDS = {
    "lambert": dict(ref_lat=39.99634929395696, ref_lon=-96.98943818117971, truelat1=38.5, truelat2=38.5,
                    stand_lon=-97.5, dx=3000.0, dy=3000.0, e_we=701, e_sn=631),
    "polar": dict(ref_lat=66.13717353112317, ref_lon=-148.71946283910467, truelat1=60.123456789012344, truelat2=0.0,
                  stand_lon=-150.31415926535898, dx=3000.0, dy=3000.0, e_we=601, e_sn=501),
    "mercator": dict(ref_lat=13.746138713917362, ref_lon=144.91827364554638, truelat1=11.987654321098765, truelat2=0.0,
                     stand_lon=144.91827364554638, dx=2718.2818284590453, dy=2718.2818284590453, e_we=601, e_sn=501),
}


def _grid(kind, numbers):
    from gpuwm.static.lambert import LambertGrid
    from gpuwm.static.projection import MercatorGrid, PolarStereoGrid

    make = {"lambert": LambertGrid, "polar": PolarStereoGrid, "mercator": MercatorGrid}[kind]
    return make(**numbers)


def _arrays(grid):
    return (*grid.latlon_mass(), grid.mapfac_m(), *grid.coriolis_m(), *grid.rotation_m())


def _both(kind, numbers, monkeypatch):
    from gpuwm.static import rust_bridge

    reason = rust_bridge.unavailable_reason()
    if reason is not None:
        pytest.fail(f"the static library is not here: {reason}")
    monkeypatch.setenv(rust_bridge.STATIC_PYTHON_ENV, "1")
    python = _arrays(_grid(kind, numbers))
    monkeypatch.delenv(rust_bridge.STATIC_PYTHON_ENV)
    return python, _arrays(_grid(kind, numbers))


@pytest.mark.parametrize("kind", GRIDS)
def test_every_array_of_a_working_size_is_the_python_routes(kind, monkeypatch):
    python, native = _both(kind, GRIDS[kind], monkeypatch)
    wrong = {name: f"{int((a != b).sum())} of {a.size}" for name, a, b in zip(KINDS, python, native)
             if a.tobytes() != b.tobytes()}
    assert not wrong, f"{kind}: {wrong}"


def test_many_grids_with_numbers_of_seventeen_digits(monkeypatch):
    chosen = np.random.default_rng(20261229)
    for _ in range(150):
        numbers = dict(ref_lat=float(chosen.uniform(25, 55)), ref_lon=float(chosen.uniform(-179, 179)),
                       truelat1=float(chosen.uniform(25, 40)), truelat2=float(chosen.uniform(41, 60)),
                       stand_lon=float(chosen.uniform(-179, 179)), dx=float(chosen.uniform(500, 12000)),
                       dy=3000.0, e_we=9, e_sn=9)
        numbers["dy"] = numbers["dx"]
        python, native = _both("lambert", numbers, monkeypatch)
        assert all(a.tobytes() == b.tobytes() for a, b in zip(python, native)), numbers


def test_every_crate_of_the_workspace_reads_numbers_exactly():
    """In either way of building: the feature is on the workspace's own line, and every crate takes that line."""
    line = tomllib.loads((RUSTWX / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["dependencies"]["serde_json"]
    assert "float_roundtrip" in line["features"]
    left = []
    for manifest in sorted((RUSTWX / "crates").glob("*/Cargo.toml")):
        document = tomllib.loads(manifest.read_text(encoding="utf-8"))
        for table in ("dependencies", "build-dependencies"):
            row = document.get(table, {}).get("serde_json")
            if row is not None and not (isinstance(row, dict)
                                        and (row.get("workspace") or "float_roundtrip" in row.get("features", ()))):
                left.append(manifest.parent.name)
    assert not left, f"these read JSON numbers approximately when they are built alone: {left}"
