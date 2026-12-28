"""What a combined ensemble file says of itself (item 30, 23 December 2026; no CUDA, no native reducer).

WHAT BREAKAGE THIS PREVENTS: 302 variables without a word on what they are, which hours a rain amount covers or that
updraft helicity is a largest value; latitudes and longitudes that common programs did not find; corner words that turned
a line upside down on a map; limits that were gone from one hour to the next without a word.
"""
from __future__ import annotations

import json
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
    collector = SimpleNamespace(spools={("d01", 0): spool})
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=1, run=run), grid=grid)
    take = output.HeadlineDiagnosticCollector._take_map_attributes
    take(collector, SimpleNamespace(walk_parent_first=lambda: [node]))
    assert collector.map_attributes == {1: LAMBERT} and spool.map_attributes == LAMBERT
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
