"""What a combined ensemble file says of itself (item 30, 23 December 2026; no CUDA, no native reducer).

WHAT BREAKAGE THIS PREVENTS: 302 variables without a word on what they are, which hours a rain amount covers or that
updraft helicity is a largest value; latitudes and longitudes that common programs did not find; corner words that turned
a line upside down on a map; limits that were gone from one hour to the next without a word.
"""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ensemble import batch_product_output as output
from gpuwm.ensemble import batch_products as bp
from test_ensemble_reducer_repairs import VALID, frame, written
from gpuwm.io import nc_writer_bridge

#: Skipped where no writer is found; one that is there and does not load still fails.
needs_writer = pytest.mark.skipif("was not found" in (nc_writer_bridge.unavailable_reason() or ""),
                                  reason="needs netcdf-writer, which is not built here")


@needs_writer
def test_the_file_names_its_fields_their_times_and_what_it_leaves_out(tmp_path):
    left = ({"field": "qpf_3h", "product": "probability", "status": "not drawn", "thresholds": [101.6, 152.4],
             "reason": "no member reaches these amounts at this time"},
            {"field": "snow_depth", "product": "all", "status": "not drawn", "reason": "no winter weather"})
    said = written(tmp_path / "a.nc", frame(left_out=left), totals_since="2026-12-22_21:00:00")
    assert said["XLAT"]["units"] == "degrees_north" and said["XLONG"]["units"] == "degrees_east"
    assert said["XLAT"]["standard_name"] == "latitude" and said["XLONG"]["standard_name"] == "longitude"
    for name, attributes in said.items():
        if name is not None:
            assert attributes.get("long_name"), name
    mean = said["qpf_3h_mean"]
    assert mean["long_name"] == "ensemble mean: 3 h precipitation, from 2026-12-22_21:00:00 to 2026-12-23_00:00:00"
    assert mean["valid_period"] == "from 2026-12-22_21:00:00 to 2026-12-23_00:00:00"
    assert mean["coordinates"] == "XLAT XLONG" and mean["units"] == "mm"
    assert said["qpf_3h_probability"]["long_name"].startswith("share of the members at or above each limit in qpf_3h_thresholds")
    np.testing.assert_allclose(said["qpf_3h_thresholds"]["not_reached"], [101.6, 152.4], rtol=1e-6)
    assert "no member reaches" in said["qpf_3h_thresholds"]["not_reached_reason"]
    assert said[None]["forecast_start"] == "2026-12-22_21:00:00" and float(said[None]["forecast_hour"]) == 3.0
    assert float(said[None]["grid_spacing_m"]) == pytest.approx(3000, rel=0.02)
    assert [row["field"] for row in json.loads(said[None]["ensemble_left_out"])] == ["qpf_3h", "snow_depth"]
    # The first corner is the south-west one of a grid whose rows run north; the words follow the rows.
    assert said["qpf_3h_spaghetti"]["corner_order"].startswith("bits 0,1,2,3: south-west (y,x), south-east (y,x+1), north-east")
    said = written(tmp_path / "b.nc", frame(), north_first=True)
    assert said["qpf_3h_spaghetti"]["corner_order"].startswith("bits 0,1,2,3: north-west (y,x), north-east (y,x+1), south-east")
    assert "ensemble_left_out" not in said[None] and "forecast_hour" not in said[None]


@pytest.mark.parametrize("field,period", [("rain_total", "from the start of the run to"), ("refl", "at"),
                                          ("uh", "from the last start of the running maximum to")])
def test_each_kind_of_time_is_named(field, period):
    words, said = bp.field_description(field, VALID)
    assert said == f"{period} {VALID}" and words


def test_a_running_maximum_names_its_start_where_the_run_records_it():
    since = "2026-12-22_23:00:00"
    assert bp.field_description("uh", VALID, None, since) == ("largest 2-5 km updraft helicity", f"from {since} to {VALID}")


def test_a_member_started_on_an_earlier_day_says_so():
    """Start 22 Dec 00Z, valid 23 Dec 01Z: "Init 00Z" beside "Valid Wed 23 Dec 01Z" read as one hour, not 25."""
    def lines(cycles, valid):
        rows = tuple({"member_id": n, "source": "rrfs-ens", "cycle": cycle} for n, cycle in enumerate(cycles))
        return bp._member_stamp_metadata(SimpleNamespace(members=len(rows), member_metadata=rows), valid)[1]
    assert lines(["2026-12-22T00", "2026-12-22T21"], "2026-12-23_01:00:00") == ["Init 22 Dec 00Z", "Init 22 Dec 21Z"]
    assert lines(["2026-12-22T00", "2026-12-22T21"], "2026-12-22_22:00:00") == ["Init 00Z", "Init 21Z"]
    assert lines(["2026-12-22T21", "2026-12-23T00"], "2026-12-23_01:00:00") == ["Init 22 Dec 21Z", "Init 23 Dec 00Z"]


LAMBERT = {"MAP_PROJ": 1, "MAP_PROJ_CHAR": "Lambert Conformal", "TRUELAT1": 30.0, "TRUELAT2": 60.0,
           "STAND_LON": -97.5, "MOAD_CEN_LAT": 35.0, "DX": 3000.0, "DY": 3000.0}


def test_the_projection_is_the_members_own():
    grid = SimpleNamespace(wrf_map_proj=1, map_proj_char="Lambert Conformal", truelat1=30.0, truelat2=60.0,
                           stand_lon=-97.5, moad_cen_lat=35.0)
    run = SimpleNamespace(dx=3000.0, dy=3000.0)
    assert output.domain_map_attributes(grid, run) == LAMBERT
    # A plane without a map, and a rotated latitude-longitude grid, name none: the drawer reads their coordinates.
    assert output.domain_map_attributes(SimpleNamespace(wrf_map_proj=0), None) == {}
    assert output.domain_map_attributes(SimpleNamespace(**{**vars(grid), "wrf_map_proj": 6}), run) == {}
    assert output.domain_map_attributes(None, None) == {}
    # Every domain's own, for the files that are open and those still to come; a model without domains names none.
    spool = SimpleNamespace(map_attributes={})
    collector = SimpleNamespace(spools={("d01", 0): spool}, _lock=threading.RLock())
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=1, run=run), grid=grid)
    take = output.HeadlineDiagnosticCollector._take_map_attributes
    # The grid spacing is kept for every domain, also one whose projection is not named.
    nest = SimpleNamespace(cfg=SimpleNamespace(grid_id=2, run=SimpleNamespace(dx=333.0, dy=333.0)), grid=SimpleNamespace(wrf_map_proj=6))
    take(collector, SimpleNamespace(walk_parent_first=lambda: [node, nest]))
    assert collector.map_attributes == {1: LAMBERT} and spool.map_attributes == LAMBERT
    assert collector.grid_spacings == {1: 3000.0, 2: 333.0}
    take(collector, object())


@needs_writer
def test_a_pool_hands_the_projection_on(tmp_path):
    from gpuwm.ensemble import pool
    latitude, longitude = np.meshgrid(np.linspace(35, 35.1, 4), np.linspace(-98, -97.9, 5), indexing="ij")
    (request,), _ = bp.default_product_requests(("uh",), postage_stamp=False)
    pool.write_member_frames(tmp_path, {"uh": np.ones((1, 4, 5), np.float32)}, member_ids=(0,), valid_time=VALID,
                             requests=(request,), latitude=latitude, longitude=longitude, map_attributes=LAMBERT)
    assert json.loads((tmp_path / "000" / "pool.json").read_text())["map_attributes"] == LAMBERT
    members = [SimpleNamespace(index={"map_attributes": LAMBERT}), SimpleNamespace(index={})]
    assert pool._shared_map_attributes(members) == LAMBERT                   # a hex member names no projection
    assert pool._shared_map_attributes([*members, SimpleNamespace(index={"map_attributes": {"MAP_PROJ": 3}})]) is None


def test_every_field_of_the_table_has_words():
    assert set(bp.FIELD_WORDS) == set(bp.PRODUCT_THRESHOLDS)


def test_the_file_opens_with_its_coordinates_in_xarray(tmp_path):
    xarray = pytest.importorskip("xarray")
    path = tmp_path / "x.nc"
    written(path, frame())
    with xarray.open_dataset(path, engine="netcdf4") as data:
        assert {"XLAT", "XLONG"} <= set(data["qpf_3h_mean"].coords)
        assert data["qpf_3h_mean"].attrs["long_name"].startswith("ensemble mean: 3 h precipitation")


def _lambert(nx, ny):
    from gpuwm.static.projection import projection_class
    return projection_class("lambert")(ref_lat=35.0, ref_lon=-98.0, truelat1=30.0, truelat2=60.0, stand_lon=-97.5,
                                       dx=3000.0, dy=3000.0, e_we=nx + 1, e_sn=ny + 1)


def _model():
    grid = SimpleNamespace(wrf_map_proj=1, map_proj_char="Lambert Conformal", truelat1=30.0, truelat2=60.0, stand_lon=-97.5,
                           ref_lat=34.0, moad_cen_lat=35.0)
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=1, run=SimpleNamespace(dx=3000.0, dy=3000.0)), grid=grid)
    return SimpleNamespace(walk_parent_first=lambda: iter((node,)))


def test_the_projection_reads_as_in_the_members_wrfout():
    from datetime import datetime
    from gpuwm.io.wrfout import wrf_global_attrs
    grid = _lambert(12, 10)
    said = output.domain_map_attributes(grid, SimpleNamespace(dx=3000.0, dy=3000.0))
    assert said == LAMBERT
    wrfout = wrf_global_attrs(grid, datetime(2026, 12, 22, 21))
    assert {name: wrfout[name] for name in said if name not in ("DX", "DY")} == {
        name: value for name, value in said.items() if name not in ("DX", "DY")}


@needs_writer
def test_the_file_gives_its_forecast_hour(tmp_path):
    assert float(written(tmp_path / "a.nc", frame(), totals_since="2026-12-22_21:00:00")[None]["forecast_hour"]) == 3.0
    assert float(written(tmp_path / "b.nc", frame(), totals_since="2026-12-22_23:45:00")[None]["forecast_hour"]) == 0.25
    # No start named, no hour; nor one before the start.
    assert "forecast_hour" not in written(tmp_path / "c.nc", frame())[None]
    assert "forecast_hour" not in written(tmp_path / "d.nc", frame(), totals_since="2026-12-24_00:00:00")[None]


def test_a_run_and_its_restart_give_every_combined_file_the_projection(tmp_path, monkeypatch):
    from test_ensemble_collector_resume_async import _ensemble, _hours
    owner = _ensemble(tmp_path, monkeypatch)
    owner.observe_initial_state(model=_model())
    _hours(owner, range(2))
    assert [made.map_attributes for made in owner.spools.values()] == [LAMBERT]
    owner.save_resume()
    # The hours filed before the stop are drawn at the restart, before a member's model is seen again.
    resumed = _ensemble(tmp_path, monkeypatch, resume=True)
    assert [made.map_attributes for made in resumed.spools.values()] == [LAMBERT]
    # A record made before this change names none: the first member's model does.
    record = tmp_path / ".ensemble-resume" / "collector.json"
    document = json.loads(record.read_text())
    for row in document["spools"]:
        del row["map_attributes"]
    record.write_text(json.dumps(document))
    older = _ensemble(tmp_path, monkeypatch, resume=True)
    assert [made.map_attributes for made in older.spools.values()] == [{}]
    older.observe_initial_state(model=_model())
    assert [made.map_attributes for made in older.spools.values()] == [LAMBERT]


@needs_writer
@pytest.mark.parametrize("isolated", [False, True], ids=["in the run", "in the product process"])
def test_the_file_and_its_maps_are_made_with_the_projection(tmp_path, isolated):
    """With the renderer of this source, else skipped: the maps are drawn on the projection the file names."""
    from gpuwm.ensemble.batch_product_output import NativeDiagnosticSpool
    from gpuwm.ensemble.product_consumer import DiagnosticProductConsumer
    from gpuwm.netcdf_bridge import open_dataset
    from test_roster_pool import _renderer
    renderer = _renderer()
    if renderer is None:
        pytest.skip("needs the Rust renderer with the ensemble diagnostic reducer")
    latitude, longitude = (np.asarray(plane, np.float32) for plane in _lambert(60, 50).latlon_mass())
    y, x = np.mgrid[0:50, 0:60]
    stack = np.stack([280 + 0.1 * (x + member * y) for member in range(3)]).astype(np.float32)
    spool = NativeDiagnosticSpool(tmp_path, members=3, requests=(bp.FieldProducts("temperature2", "K", (283.0,)),),
                                  latitude=latitude, longitude=longitude, renderer=renderer,
                                  totals_since="2026-12-22_21:00:00", map_attributes=LAMBERT, export_coordinates=True)
    spool.submit({"temperature2": stack}, member_ids=(0, 1, 2), valid_time=VALID, array_module=np)
    if isolated:
        row = spool.finish_in_subprocess(VALID, available_bytes=0, consumer=DiagnosticProductConsumer(np),
                                         render_products=("mean",))
    else:
        row = spool.finish(VALID, available_bytes=0, render_products=("mean",))
    with open_dataset(tmp_path / row["products"][0]) as data:
        said = {name: getattr(data, name) for name in (*LAMBERT, "forecast_hour")}
    assert said.pop("forecast_hour") == 3.0 and said == LAMBERT
    assert row["maps"]
