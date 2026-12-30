"""A nest that moves or is born during the run has the vegetation the run started from.

HRRR analyzes the vegetation fraction, and every domain starts from it.  A move rebuilt the whole nest's from the
GREENFRAC climatology of its statics, so vegetation jumped everywhere in the nest at its first move, and a nest born
later had another vegetation than the parent it is born in.
"""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import runtime

ATTRS = {"MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "ISWATER": 17, "ISLAKE": 21, "ISICE": 15}
GRASS, SEA, LAKE = 10, 17, 21
RATIO, NY, NX, PNY, PNX = 3, 30, 33, 40, 42
FROM, TO = (12, 14), (15, 13)                       # (i, j) of the nest in its parent, 1-based
CLIMATE, NOW = 30.0, datetime(2026, 5, 15)
CLOCK = SimpleNamespace(elapsed_seconds=0.0)


class Handed(Exception):
    pass


def statics(shape):
    category = np.full(shape, GRASS, np.float32)
    category[-6:, -6:] = SEA
    return {"LU_INDEX": category, "LANDMASK": (category != SEA).astype(np.float32), "HGT_M": np.zeros(shape, np.float32),
            "SCT_DOM": np.full(shape, 6, np.float32), "GREENFRAC": np.full((12, *shape), CLIMATE / 100.0, np.float32),
            "LAI12M": np.ones((12, *shape), np.float32), "TMN": np.full(shape, 285.0, np.float32)}


def domain(place):
    return SimpleNamespace(grid_id=2, i_parent_start=place[0], j_parent_start=place[1], parent_grid_ratio=RATIO,
                           run=SimpleNamespace(nx=NX, ny=NY, nz=5, sf_surface_physics=3, sf_lake_physics=0))


def state(fields, **driver):
    from gpuwm.core.radiation_carriers import CarrierContract
    out = SimpleNamespace(existing_scratch=lambda slot: None, elapsed_seconds=0.0, chem=None, ht=None, _scratch={})
    out.physics = SimpleNamespace(fields=fields, cumulus_callable=None, radiation_callable=None,
                                  carriers=CarrierContract(), call_counts={}, ysu_nan_guard_fires=0,
                                  microphysics_updates=0, **driver)
    return out


@pytest.fixture
def forecast(monkeypatch):
    """The outer domain, its nest, and the vegetation a rebuilt nest hands its physics."""
    import gpuwm.core.cam_ozone as cam_ozone
    import gpuwm.core.physics as physics
    import gpuwm.ingest.lake_physics as lake_physics
    import gpuwm.ingest.ruc_mosaic as ruc_mosaic

    def hand(_state, _cfg, *, vegfra, landuse, sst, **_):
        raise Handed(np.asarray(vegfra), landuse, sst)
    monkeypatch.setattr(physics, "initialize_physics", hand)
    monkeypatch.setattr(cam_ozone, "cam_ozone_setup", lambda **k: None)
    monkeypatch.setattr(lake_physics, "lake_physics_inputs", lambda *a: {})
    monkeypatch.setattr(ruc_mosaic, "ruc_mosaic_physics_inputs", lambda *a, **k: {})
    monkeypatch.setattr(runtime, "_child_radiation_adapter", lambda *a, **k: None)
    monkeypatch.setattr(runtime, "declared_constant_glw", lambda exp: None)
    monkeypatch.setattr(runtime.GeogSelection, "from_case_data", classmethod(
        lambda cls, data, domain_id=None: SimpleNamespace(landuse_global_attrs=lambda: dict(ATTRS))))

    def build(analyzed):
        x = np.broadcast_to(np.arange(PNX, dtype=np.float32), (PNY, PNX))
        parent_fields = {"vegfra": np.where(statics((PNY, PNX))["LANDMASK"] > 0, 40.0 + x, 0.0).astype(np.float32),
                         "tsk": np.full((PNY, PNX), 290.0, np.float32)}
        root = SimpleNamespace(cfg=SimpleNamespace(grid_id=1), parent=None, clock=CLOCK,
                               state=state(parent_fields, vegetation_analyzed=analyzed))
        y, x = np.mgrid[0:NY, 0:NX]
        mine = (60.0 + 0.3 * x + 0.2 * y).astype(np.float32)
        nest = SimpleNamespace(cfg=domain(FROM), parent=root, clock=CLOCK,
                               state=state({"vegfra": mine, "tsk": np.full((NY, NX), 290.0, np.float32)}))
        model = SimpleNamespace(_activation_context={}, _prepared_by_grid_id={
            1: SimpleNamespace(static_fields=statics((PNY, PNX))), 2: SimpleNamespace(static_fields=statics((NY, NX)))})
        return root, nest, mine, dict(exp=SimpleNamespace(start_time=NOW), data=SimpleNamespace(geog_root=None), model=model)
    return build


def rebuilt():
    grid = SimpleNamespace(latlon_mass=lambda: (np.full((NY, NX), 40.0), np.full((NY, NX), -100.0)), cen_lat=40.0, ref_lat=40.0)
    return SimpleNamespace(static_fields=statics((NY, NX)), grid=grid, state=state({}))


def moved(forecast, monkeypatch, analyzed):
    import gpuwm.ingest.relocation_init as init
    monkeypatch.setattr(init, "overlap_statics_mismatches", lambda *_: {"pass": True, "mismatched_fields": {}})
    root, nest, mine, route = forecast(analyzed)
    preparer = runtime.RealRelocationChildPreparer(**route)
    preparer.capture_outgoing(nest)
    with pytest.raises(Handed) as handed:
        preparer(rebuilt(), domain(TO), root)
    return handed.value.args[0], mine


def test_a_move_keeps_the_analyzed_vegetation_and_takes_the_parents_on_new_ground(forecast, monkeypatch):
    from gpuwm.core.nest_interp import mask_donor_index
    got, mine = moved(forecast, monkeypatch, True)
    di, dj = (TO[0] - FROM[0]) * RATIO, (FROM[1] - TO[1]) * RATIO       # east and south
    assert np.array_equal(got[dj:, :-di], mine[:NY - dj, di:])
    ci, dx = mask_donor_index(NX, RATIO, TO[0])
    east = np.arange(NX) >= NX - di
    assert np.abs(got[dj:-6, east] - (40.0 + ci + dx)[east]).max() < 1e-4


def test_a_nest_born_later_has_its_parents_analyzed_vegetation(forecast):
    from gpuwm.core.nest_interp import mask_donor_index
    root, _, _, route = forecast(True)
    with pytest.raises(Handed) as handed:
        runtime.RealSpawnChildPreparer(**route)(rebuilt(), domain(TO), root)
    ci, dx = mask_donor_index(NX, RATIO, TO[0])
    assert np.abs(handed.value.args[0][:-6] - (40.0 + ci + dx)).max() < 1e-4


def test_without_an_analyzed_vegetation_the_new_grounds_climatology_stays(forecast, monkeypatch):
    assert np.allclose(moved(forecast, monkeypatch, False)[0], CLIMATE)
    root, _, _, route = forecast(False)
    with pytest.raises(Handed) as handed:
        runtime.RealSpawnChildPreparer(**route)(rebuilt(), domain(TO), root)
    assert np.allclose(handed.value.args[0], CLIMATE)


def test_freezing_sea_the_start_made_ice_stays_ice_when_the_nest_moves(forecast, monkeypatch):
    """The HRRR suite's seaice_threshold gives freezing water the ice's classes and leaves its XICE at 0."""
    import gpuwm.ingest.relocation_init as init
    monkeypatch.setattr(init, "overlap_statics_mismatches", lambda *_: {"pass": True, "mismatched_fields": {}})
    root, nest, _, route = forecast(False)
    for node, shape in ((root, (PNY, PNX)), (nest, (NY, NX))):
        sea = statics(shape)["LANDMASK"] == 0
        node.state.physics.fields.update(
            xice=np.zeros(shape, np.float32), isltyp=np.where(sea, 16, 6), xland=np.ones(shape, np.float32))
    place, sea = domain(TO), statics((NY, NX))["LANDMASK"] == 0
    for dc in (nest.cfg, place):
        dc.run.seaice_threshold, dc.run.fractional_seaice = 271.4, 1
    preparer = runtime.RealRelocationChildPreparer(**route)
    preparer.capture_outgoing(nest)
    # The nest reaches no sea of the parent on its new ground, so there its own nearest ice stands in.
    with pytest.raises(Handed) as handed:
        preparer(rebuilt(), place, root)
    landuse = handed.value.args[1]
    assert (landuse.isltyp[sea] == 16).all() and (landuse.xland == 1).all()


def test_a_newborn_takes_its_parents_water_beside_the_ice(forecast):
    root, _, _, route = forecast(False)
    sea, theirs = statics((NY, NX))["LANDMASK"] == 0, statics((PNY, PNX))["LANDMASK"] == 0
    root.state.physics.fields.update(xice=np.where(theirs, 0.3, 0.0).astype(np.float32),
                                     tsk=np.where(theirs, 262.0, 280.0).astype(np.float32),
                                     tsk_sea=np.where(theirs, 273.0, 280.0).astype(np.float32))
    with pytest.raises(Handed) as handed:
        runtime.RealSpawnChildPreparer(**route)(rebuilt(), domain((30, 29)), root)
    sst = np.asarray(handed.value.args[2])
    assert np.allclose(sst[sea], 273.0) and np.allclose(sst[:12], 280.0)


@pytest.mark.parametrize("analyzed", (True, False))
def test_a_start_marks_whether_its_vegetation_was_analyzed(monkeypatch, analyzed):
    import gpuwm.core.diagnostics as diagnostics
    import gpuwm.core.landuse as landuse
    import gpuwm.core.physics as physics
    import gpuwm.core.radiation_composition as radiation
    import gpuwm.ingest.hrrr_physics as prepared
    import gpuwm.ingest.lake_physics as lake_physics
    import gpuwm.ingest.ruc_mosaic as ruc_mosaic
    shape = (NY, NX)
    met = SimpleNamespace(fields={"VEGFRA": np.full(shape, 70.0, np.float32)} if analyzed else {})
    driver = SimpleNamespace(fields={"snoalb": None}, noah_params=None)
    seen = []

    def stop(*_a, **_k):
        raise Handed
    monkeypatch.setattr(prepared, "_validate_prepared_surface", lambda *a: dict.fromkeys(
        ("SNOW", "SEAICE", "TSLB", "TSK", "SMOIS", "SH2O", "TMN", "SNOWH", "LANDMASK"), np.zeros(shape, np.float32)))
    monkeypatch.setattr(prepared, "_validate_prepared_near_surface", lambda *a: {"SKINTEMP": None})
    monkeypatch.setattr(prepared, "_seeded_initial_pblh", lambda landuse, met: landuse)
    monkeypatch.setattr(diagnostics, "update_diagnostics", lambda *a: None)
    monkeypatch.setattr(landuse, "initialize_landuse", lambda *a, **k: None)
    monkeypatch.setattr(radiation, "make_radiation", lambda *a, **k: None)
    monkeypatch.setattr(lake_physics, "lake_physics_inputs", lambda *a: {})
    monkeypatch.setattr(ruc_mosaic, "ruc_mosaic_physics_inputs", lambda *a, **k: {})
    monkeypatch.setattr(physics, "initialize_physics", lambda *a, **k: seen.append(k["vegfra"]) or driver)
    monkeypatch.setattr(landuse, "surface_snow_albedo", stop)
    cfg = SimpleNamespace(hypsometric_opt=1, sf_surface_physics=3)
    with pytest.raises(Handed):
        prepared.initialize_prepared_physics(
            SimpleNamespace(state=SimpleNamespace(_scratch={})), cfg, met, None, statics(shape), ATTRS,
            rebuilt().grid, NOW)
    assert driver.vegetation_analyzed is analyzed
    assert np.allclose(seen[0], 70.0 if analyzed else CLIMATE)


def over_a_nest_inside(monkeypatch, forecast, inner):
    """The staged move FROM -> TO over grass, a lake and a sea, and the cells of it a nest inside held as other ground."""
    import gpuwm.ingest.relocation_continuation as continuation
    import gpuwm.ingest.relocation_init as init
    monkeypatch.setattr(init, "overlap_statics_mismatches", lambda *_: {"pass": True, "mismatched_fields": {}})
    ground = np.full((RATIO * PNY, RATIO * PNX), GRASS)
    ground[42:54, 45:60], ground[57:, 54:] = LAKE, SEA

    def map_at(place):
        i, j = (RATIO * (start - 1) for start in place)
        out, use = statics((NY, NX)), ground[j:j + NY, i:i + NX]
        return {**out, "LU_INDEX": use.astype(np.float32), "LANDMASK": (use == GRASS).astype(np.float32)}

    use = ground[1::RATIO, 1::RATIO]
    outer = {**statics((PNY, PNX)), "LU_INDEX": use.astype(np.float32), "LANDMASK": (use == GRASS).astype(np.float32)}
    own = map_at(FROM)["LU_INDEX"].astype(int)
    rng = np.random.default_rng(2)
    others = {GRASS: (LAKE, SEA), LAKE: (GRASS, SEA), SEA: (GRASS, LAKE)}
    brought = np.where(rng.random((NY, NX)) < 0.1, np.vectorize(lambda kind: others[kind][rng.integers(2)])(own), own)
    root, nest, _, route = forecast(False)
    route["exp"] = SimpleNamespace(start_time=NOW, feedback=1, domains=(
        SimpleNamespace(grid_id=1, parent_id=0), SimpleNamespace(grid_id=2, parent_id=1),
        *((SimpleNamespace(grid_id=3, parent_id=2),) if inner else ())))
    for node, static, use, more in ((root, outer, use, 0.5), (nest, map_at(FROM), brought, 0.0)):
        route["model"]._prepared_by_grid_id[node.cfg.grid_id].static_fields = static
        node.state.physics.fields.update(
            # A running lake is water of the sea's category with LAKEMASK set.
            ivgtyp=np.where(use == LAKE, SEA, use).astype(np.int32), lakemask=(use == LAKE).astype(np.float32),
            xland=np.where(use == GRASS, 1, 2).astype(np.float32),
            tsk=(np.select([use == LAKE, use == SEA], [293.0, 283.0], 303.0) + more).astype(np.float32),
            xice=np.zeros(use.shape, np.float32), lake_columns=np.where(use == LAKE, 293, 0).astype(np.float32)[None])
    staged, stage = [], continuation.stage_relocation_continuation
    monkeypatch.setattr(continuation, "stage_relocation_continuation",
                        lambda *a, **k: staged.append(stage(*a, **k)) or staged[0])
    preparer, new = runtime.RealRelocationChildPreparer(**route), rebuilt()
    preparer.capture_outgoing(nest)
    new.static_fields = map_at(TO)
    with pytest.raises(Handed):
        preparer(new, domain(TO), root)
    (dst_j, src_j), (dst_i, src_i) = staged[0].plan.window((NY, NX))
    kept, fed = np.zeros((2, NY, NX), bool)
    kept[dst_j, dst_i], fed[dst_j, dst_i] = True, (brought != own)[src_j, src_i]
    assert fed.sum() > 40
    return staged[0], kept, fed, new.static_fields["LU_INDEX"]


def test_ground_a_nest_inside_the_mover_brought_is_new_ground_at_the_next_move(forecast, monkeypatch):
    """The mover's own map is its ground again after a move.  A cell the nest inside had as land and the map as a lake
    kept the land's empty lake column, 0 K: the lake model stopped the run after the second move."""
    out, kept, fed, use = over_a_nest_inside(monkeypatch, forecast, True)
    assert np.array_equal(out.columns.new, ~kept | fed)
    assert np.array_equal(out.columns.known["lake_columns"], kept & ~fed)
    # Such a cell has the skin of the parent's ground of its kind, every other kept cell its own.
    ours = np.select([use == LAKE, use == SEA], [293.0, 283.0], 303.0)
    assert np.abs(out.land["tsk"] - np.where(kept & ~fed, ours, ours + 0.5)).max() < 1e-4


def test_a_mover_without_a_nest_inside_keeps_all_its_ground(forecast, monkeypatch):
    out, kept, _, _ = over_a_nest_inside(monkeypatch, forecast, False)
    assert np.array_equal(out.columns.new, ~kept)
