"""The chem preparation-time arrays reach the state on every preparation route.

The breakage this prevents: the dust statics and the sulfur latitude and
longitude were written only by gpuwm.runtime.prepare_real_case, so a chem
forecast prepared on the mapped (hrrr-prs), ERA5 or GFS route reached the dust
process with no erodible cell and was refused at init.  CPU-only: the routes
may build their state on the host, so the writer must not assume the card.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.chem_table import chem_names, load_sets
from gpuwm.core import chem_dust, chem_sulfur
from gpuwm.core.chem_state import process_attr
from gpuwm.core.chem_statics import attach_chem_statics, put_plane

ROUTES = ("gpuwm/runtime.py", "gpuwm/mapped_direct.py",
          "gpuwm/era5_direct.py", "gpuwm/gfs_direct.py")


def _state(table, ny=3, nx=4):
    state = SimpleNamespace(chem=SimpleNamespace(table=table))
    for module in (chem_dust, chem_sulfur):
        for alloc in module.ALLOCATES:
            shape = {"2d": (ny, nx), "rows_2d": (5, ny, nx)}.get(alloc.shape)
            if shape is not None:
                setattr(state, process_attr(alloc),
                        np.zeros(shape, dtype=alloc.dtype))
    return state


class _Grid:
    def latlon_mass(self):
        lat = np.linspace(30.0, 32.0, 12, dtype=np.float64).reshape(3, 4)
        return lat, -lat - 80.0


def test_host_state_takes_lat_lon_without_geography_and_dust_waits():
    table = load_sets(chem_names("gocart_simple"), ())
    state = _state(table)
    attach_chem_statics(state, _Grid(), None)
    by_name = {a.name: a for a in chem_sulfur.ALLOCATES}
    lat = getattr(state, process_attr(by_name["sulfur_xlat"]))
    np.testing.assert_array_equal(
        lat, _Grid().latlon_mass()[0].astype(np.float32))
    ready = {a.name: a for a in chem_dust.ALLOCATES}["dust_statics_ready"]
    # No geography: the dust statics stay unwritten, and the dust process's
    # init refuses by name rather than emitting from no erodible cell.
    assert not getattr(state, process_attr(ready)).any()


def test_chem_off_state_is_untouched():
    attach_chem_statics(SimpleNamespace(), object(), None)


def test_put_plane_writes_host_arrays_in_float32():
    state = SimpleNamespace(a=np.zeros((2, 2), np.float32))
    put_plane(state, "a", [[1.0, 2.0], [3.0, 1.0 / 3.0]])
    assert state.a.dtype == np.float32
    assert state.a[1, 1] == np.float32(1.0 / 3.0)


@pytest.mark.parametrize("route", ROUTES)
def test_every_real_preparation_route_attaches_the_chem_statics(route):
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / route).read_text(
        encoding="utf-8")
    call = source[source.index("attach_chem_statics(initial_result.state, grid,"):]
    # Without dust_opt a run that emits no dust stops for want of its geography.
    assert "dust_opt=int(cfg.dust_opt))" in call[:160], route


def test_a_prepared_nest_carries_its_own_chem_statics(monkeypatch):
    """GFS, ERA5, HRRR and mapped trees prepare their nests in one place."""
    from gpuwm import native_hierarchy
    from gpuwm.static import build, extra_fields

    table = load_sets(chem_names("gocart_simple"), ())
    grid = _Grid()
    child = SimpleNamespace(state=_state(table), grid=grid, static_fields={},
                            domain=SimpleNamespace(
                                grid_id=2, run=SimpleNamespace(dust_opt=1)))
    chem_off = SimpleNamespace(state=SimpleNamespace(chem=None))
    monkeypatch.setattr(native_hierarchy, "initialize_child_chain_parallel",
                        lambda *args, **kwargs: (child, chem_off))
    monkeypatch.setattr(
        build, "geog_selection_from_catalog",
        lambda _catalog, grid_id: SimpleNamespace(
            root="geog", landuse=f"landuse_d{grid_id:02d}"))

    def sample(on, root, specs):
        assert on is grid and root == "geog"
        masks = {row["water_mask"]["dataset_path"] for row in specs
                 if "water_mask" in row}
        assert masks <= {"landuse_d02"}
        return {"EROD": np.full((3, 3, 4), 0.25),
                "CLAYFRAC": np.full((3, 4), 0.2),
                "SANDFRAC": np.full((3, 4), 0.5)}

    monkeypatch.setattr(extra_fields, "build_extra_fields", sample)
    initial = SimpleNamespace(state=object())
    root = SimpleNamespace(state=initial.state,
                           cfg=SimpleNamespace(grid_id=1))
    exp = SimpleNamespace(domains=(SimpleNamespace(grid_id=1),) * 3)
    native_hierarchy.initialize_native_hierarchy_children(
        exp=exp, root_node=root, catalog=SimpleNamespace(),
        root_initial_result=initial)

    dust = {a.name: a for a in chem_dust.ALLOCATES}
    assert np.all(getattr(child.state,
                          process_attr(dust["dust_statics_ready"])) == 1)
    assert np.all(getattr(child.state, process_attr(dust["dust_erod_3"])) == 0.25)
    sulfur = {a.name: a for a in chem_sulfur.ALLOCATES}
    np.testing.assert_array_equal(
        getattr(child.state, process_attr(sulfur["sulfur_xlat"])),
        grid.latlon_mass()[0].astype(np.float32))


def test_a_run_that_emits_no_dust_needs_no_dust_geography(tmp_path):
    """dust_opt = 0 with dust rows filled by CAMS: HRRR forecasts ran without erod."""
    state = _state(load_sets(chem_names("gocart_simple"), ()))
    with pytest.raises(FileNotFoundError, match="fetch-geog --datasets"):
        attach_chem_statics(state, _Grid(), tmp_path, dust_opt=1)
    attach_chem_statics(state, _Grid(), tmp_path, dust_opt=0)
    sulfur = {a.name: a for a in chem_sulfur.ALLOCATES}
    assert np.all(getattr(state, process_attr(sulfur["sulfur_xlat"])) > 0)


def test_the_hrrr_root_carries_its_chem_statics(monkeypatch, tmp_path):
    """The native HRRR route samples from the folders its static receipt names."""
    import json
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1]
              / "tools/hrrr_single_domain_benchmark.py").read_text(encoding="utf-8")
    assert "root_result.state, grid, args.static_receipt," in source
    from gpuwm.hrrr_native_static import attach_receipt_chem_statics
    from gpuwm.static import extra_fields

    receipt = tmp_path / "static.json"
    receipt.write_text(json.dumps({
        "geog_root": str(tmp_path),
        "geog_selection": {"landuse": str(tmp_path / "landuse_30s")}}))

    def sample(_grid, root, specs):
        assert root == tmp_path
        assert {row["water_mask"]["dataset_path"] for row in specs
                if "water_mask" in row} <= {"landuse_30s"}
        return {"EROD": np.full((3, 3, 4), 0.25),
                "CLAYFRAC": np.full((3, 4), 0.2),
                "SANDFRAC": np.full((3, 4), 0.5)}

    monkeypatch.setattr(extra_fields, "build_extra_fields", sample)
    state = _state(load_sets(chem_names("gocart_simple"), ()))
    attach_receipt_chem_statics(state, _Grid(), receipt)
    dust = {a.name: a for a in chem_dust.ALLOCATES}
    sulfur = {a.name: a for a in chem_sulfur.ALLOCATES}
    assert np.all(getattr(state, process_attr(dust["dust_statics_ready"])) == 1)
    assert np.all(getattr(state, process_attr(sulfur["sulfur_xlat"])) > 0)
