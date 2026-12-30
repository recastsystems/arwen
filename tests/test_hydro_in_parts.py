"""[hydro] on a domain stepped in parts: windows ([tiles]) or slabs on several cards ([devices]).

A window used to prepare rivers of its own, on a map that was not its map, and the forecast stopped with "prepared hydro
weights differ from the actual forecast parent grid". Now each part gives its own columns to the one hydrology of the
domain, which runs once a step on the numbers the whole run has. No card needed: arrays of the processor stand in.
"""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core.wind_windows import Place
from gpuwm.hydro import runtime, windows
from gpuwm.hydro.driver import ResidentHydroDriver, Stage

NY, NX = 12, 10
SETTINGS = {"enabled": True, "driver_factory": "gpuwm.hydro.assembly:prepare", "interval_seconds": 15.0,
            "stages": [{"name": "exchange", "factory": "gpuwm.hydro.noahowp.factory:prepare_accumulated_exchange"}]}


class Plane(np.ndarray):
    """An array that says which card it is on."""
    card = 0

    def __array_finalize__(self, other):
        self.card = getattr(other, "card", 0)

    @property
    def device(self):
        return SimpleNamespace(id=self.card)

    @property
    def data(self):
        return SimpleNamespace(ptr=self.__array_interface__["data"][0])

    @property
    def __cuda_array_interface__(self):
        return {"data": (self.data.ptr, False)}


def plane(value, card=0):
    out = np.array(value, np.float32).view(Plane)
    out.card = card
    return out


@pytest.fixture
def processor(monkeypatch):
    """``cupy`` on the processor, with the copies between two cards counted."""
    import ctypes
    import sys
    sent = []

    class Stream:
        ptr = 0

        def __init__(self, **_):
            self.waits, self.synced = 0, 0

        __enter__ = lambda self: self
        __exit__ = lambda self, *_: None

        def record(self):
            return "event"

        def wait_event(self, event):
            self.waits += 1

        def synchronize(self):
            self.synced += 1

    def peer(dst, dst_card, src, src_card, nbytes, stream):
        ctypes.memmove(dst, src, nbytes)
        sent.append((src_card, dst_card, nbytes))

    stream = Stream()
    fake = SimpleNamespace(
        ndarray=Plane, float32=np.float32, asnumpy=np.array, asarray=lambda a: np.asarray(a).view(Plane),
        ascontiguousarray=lambda a: np.ascontiguousarray(a).view(Plane),
        empty=lambda shape, dtype: np.empty(shape, dtype).view(Plane),
        zeros=lambda shape, dtype: np.zeros(shape, dtype).view(Plane),
        cuda=SimpleNamespace(Device=lambda card: nullcontext(), Stream=Stream, get_current_stream=lambda: stream,
                             runtime=SimpleNamespace(memcpyPeerAsync=peer)))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    return sent


class Exchange:
    """Takes the parent's running total like the exchange of a land surface that accumulates runoff."""
    parent_fields = {"sfcrunoff": "physics.fields.sfcrunoff", "smois": "physics.fields.smois"}
    parent_reads = ("sfcrunoff",)

    def __init__(self, fields):
        self.arrays = {"sfcrunoff": fields["sfcrunoff"], "smois": fields["smois"],
                       "previous": fields["sfcrunoff"].copy(), "step": plane(np.array(3, np.int64))}
        self.restart_identity, self.reads, self.seen = {}, fields["sfcrunoff"], []

    def read_parent_from(self, planes):
        self.reads = planes["sfcrunoff"]

    def advance(self, dt, *, stream=None):
        self.seen.append(np.array(self.reads - self.arrays["previous"]))
        self.arrays["previous"][...] = self.reads


def rivers(fields, **more):
    exchange = Exchange(fields)
    hydro = ResidentHydroDriver(device_id=0, interval_seconds=15.0, identity={},
                                after=[Stage("exchange", exchange, exchange.advance)], **more)
    hydro.meter, hydro.stage_rows = None, ()
    return hydro, exchange


def domain(store_on_card=False):
    """A whole domain with rivers, its store, and a field no window can guess."""
    whole = {"sfcrunoff": plane(np.zeros((NY, NX))), "smois": plane(np.ones((4, NY, NX)))}
    hydro, exchange = rivers(whole)
    store = {"fields/" + name: value if store_on_card else np.array(value) for name, value in whole.items()}
    physics = SimpleNamespace(fields=whole, hydro=hydro, hydro_cost=None)
    return SimpleNamespace(physics=physics), store, hydro, exchange


def windows_of(ny, nx, halo, tiles):
    """Windows with their surroundings, as the plan of tiles lays them."""
    rows, cols = tiles
    for j in range(rows):
        for i in range(cols):
            j0, j1, i0, i1 = ny * j // rows, ny * (j + 1) // rows, nx * i // cols, nx * (i + 1) // cols
            cj0, ci0 = max(j0 - halo, 0), max(i0 - halo, 0)
            yield SimpleNamespace(i0=i0, i1=i1, j0=j0, j1=j1, ci0=ci0, cj0=cj0,
                                  cnx=min(i1 + halo, nx) - ci0, cny=min(j1 + halo, ny) - cj0)


def part_with(owner, held, spec, total, card=0):
    """One window's driver after its land surface: right on its own columns, nonsense around them."""
    here = np.full((spec.cny, spec.cnx), -999.0, np.float32)
    own = (slice(spec.j0 - spec.cj0, spec.j1 - spec.cj0), slice(spec.i0 - spec.ci0, spec.i1 - spec.ci0))
    here[own] = total[spec.j0:spec.j1, spec.i0:spec.i1]
    physics = SimpleNamespace(fields={"sfcrunoff": plane(here, card)})
    part = windows.HydroPart(physics, None, owner=owner)
    part.domain = held
    part.stand(Place.window(spec))
    return part


@pytest.mark.parametrize("cards", [(0,), (0, 1)])
@pytest.mark.parametrize("store_on_card", [False, True])
def test_the_rivers_get_every_column_of_the_step_once(processor, cards, store_on_card):
    state, store, hydro, exchange = domain(store_on_card)
    held = windows.of_domain(state.physics, SimpleNamespace(ny=NY, nx=NX), store, state=state)
    assert windows.of_domain(state.physics, SimpleNamespace(ny=NY, nx=NX), store, state=state) is held
    total = np.zeros((NY, NX), np.float32)
    rng = np.random.default_rng(3)
    for _ in range(3):
        fell = rng.random((NY, NX), np.float32)
        before, total = total, total + fell
        for k, spec in enumerate(windows_of(NY, NX, 2, (3, 2))):
            part_with(hydro, held, spec, total, cards[k % len(cards)]).advance(15.0)
            if store_on_card:       # the neighbour still gathers the last step's runoff
                np.testing.assert_array_equal(store["fields/sfcrunoff"], np.zeros((NY, NX)))
        held.step()
        np.testing.assert_array_equal(exchange.seen[-1], total - before)
    assert len(exchange.seen) == hydro.steps == 3
    assert len(processor) == (9 if len(cards) == 2 else 0)
    held.step()                     # a step without a call of the land surface
    assert hydro.steps == 3


def test_a_column_that_gives_nothing_stops_the_run(processor):
    state, store, hydro, _ = domain()
    held = windows.of_domain(state.physics, SimpleNamespace(ny=NY, nx=NX), store, state=state)
    parts = [part_with(hydro, held, spec, np.zeros((NY, NX))) for spec in windows_of(NY, NX, 2, (3, 2))]
    for part in parts[1:]:
        part.advance(15.0)
    with pytest.raises(RuntimeError, match=r"100 of 120 columns gave their runoff"):
        held.step()
    lost = part_with(hydro, held, next(windows_of(NY, NX, 2, (3, 2))), np.zeros((NY, NX)))
    lost.place = None
    with pytest.raises(RuntimeError, match="before it was told which part it is"):
        lost.advance(15.0)


def test_a_checkpoint_in_parts_holds_the_rivers_like_the_whole_one(processor):
    state, store, hydro, exchange = domain()
    held = windows.of_domain(state.physics, SimpleNamespace(ny=NY, nx=NX), store, state=state)
    exchange.arrays["previous"][...] = 7.0
    store["fields/sfcrunoff"][...] = 8.0        # the land surface's own field comes from the store, not the plane
    members = held.members(store)
    assert set(members) == {"hydro/" + key for key in hydro.arrays} == set(held.slots())
    assert (members["hydro/exchange/sfcrunoff"] == 8.0).all() and (members["hydro/exchange/previous"] == 7.0).all()
    assert {key: value.shape for key, value in members.items()} == {key: shape for key, (shape, _) in held.slots().items()}
    header = {"driver": {"hydro": held.metadata()}}
    exchange.arrays["previous"][...] = 0.0
    held.validate(header, members)
    held.restore(header, members)
    assert (exchange.arrays["previous"] == 7.0).all()
    with pytest.raises((KeyError, ValueError)):
        held.validate({"driver": {}}, {})


def test_the_last_partial_interval_is_read_from_the_store(processor):
    state, store, hydro, _ = domain()
    held = windows.of_domain(state.physics, SimpleNamespace(ny=NY, nx=NX), store, state=state)
    held.owner = SimpleNamespace(complete_store=lambda reader: store)
    store["fields/sfcrunoff"][...] = 5.0
    hydro.refresh_parent()
    assert (hydro.arrays["exchange/sfcrunoff"] == 5.0).all()
    store["fields/landmask"] = np.arange(NY * NX).reshape(NY, NX)
    slab = SimpleNamespace(hydro=hydro, fields={"landmask": store["fields/landmask"][-1:]})
    assert windows.whole_field(slab, "landmask").shape == (NY, NX)
    assert windows.whole_field(SimpleNamespace(hydro=None, fields={"landmask": 1}), "landmask") == 1


@pytest.mark.parametrize("module", ["output", "module_history"])
def test_the_files_at_the_end_take_the_land_surface_from_the_store(processor, monkeypatch, tmp_path, module):
    """THE BREAKAGE: hydro/restart.nc of a run in tiles held the soil moisture and soil water of no time at all."""
    import importlib
    from gpuwm.hydro import output

    state, store, hydro, exchange = domain()
    assert windows.arrays_of(hydro) is hydro.arrays
    held = windows.of_domain(state.physics, SimpleNamespace(ny=NY, nx=NX), store, state=state)
    held.owner = SimpleNamespace(complete_store=lambda reader: store)
    store["fields/smois"][...] = 3.0

    class Enough(Exception):
        pass

    def snapshot(arrays, stream):
        assert set(arrays) == set(hydro.arrays) and arrays["exchange/previous"] is exchange.arrays["previous"]
        assert (arrays["exchange/smois"] == 3.0).all()
        raise Enough
    monkeypatch.setattr(output, "_snapshot", snapshot)
    writer = object.__new__(importlib.import_module("gpuwm.hydro." + module).Writer)
    writer.histories, writer.outdir, writer.requested_outdir = [], tmp_path / "hydro", tmp_path / "hydro"
    with pytest.raises(Enough):
        writer.finish(hydro, {})


def test_the_slabs_are_let_go_after_the_rivers_took_what_their_files_need(processor):
    """THE BREAKAGE: a run over two cards released its slabs first and ended without hydro/restart.nc and the discharge."""
    from gpuwm.prepared_single_domain_forecast import _release_forecast_cards

    state, store, hydro, _ = domain()
    held = windows.of_domain(state.physics, SimpleNamespace(ny=NY, nx=NX), store, state=state)
    store["fields/smois"][...] = 3.0
    store["fields/landmask"] = np.arange(NY * NX).reshape(NY, NX)
    run = SimpleNamespace(devices=(), closed=False)

    def complete_store(reader):
        assert not run.closed, "the slabs are gone"
        return store
    run.close = lambda: setattr(run, "closed", True)
    held.owner = SimpleNamespace(complete_store=complete_store, tiled_run=run, _rivers=held)
    _release_forecast_cards(held.owner)
    assert run.closed
    store["fields/smois"][...] = 0.0
    assert (windows.arrays_of(hydro)["exchange/smois"] == 3.0).all()
    assert windows.whole_field(SimpleNamespace(hydro=hydro, fields={}), "landmask").shape == (NY, NX)


class Rain:
    """Takes the running total of the rain like gpuwm.hydro.forcing, beside a bucket that is emptied."""
    parent_fields = {"parent/rain_a": "state.rain"}
    parent_reads = ("parent/rain_a",)
    parent_buckets = {"parent/rain_a": "rainnc"}

    def __init__(self):
        self.arrays = {"parent/rain_a": plane(np.zeros((NY, NX)))}
        self.restart_identity, self.seen, self.own_totals = {}, [], True

    def totals_from_parts(self):
        self.own_totals = False

    def advance(self, dt, *, stream=None):
        self.seen.append(np.array(self.arrays["parent/rain_a"]))


def test_rain_beside_emptied_buckets_reaches_the_rivers_as_what_fell(processor, monkeypatch):
    rain = Rain()
    hydro = ResidentHydroDriver(device_id=0, interval_seconds=15.0, identity={}, after=[Stage("rain", rain, rain.advance)])
    hydro.meter, hydro.stage_rows = None, ()
    amount, times = np.arange(NY * NX, dtype=np.float32).reshape(NY, NX), np.arange(NY * NX).reshape(NY, NX) % 3
    fell = amount + times * np.float32(10.0)
    live = plane(amount)
    state = SimpleNamespace(rain=live, physics=SimpleNamespace(fields={}, hydro=hydro, hydro_cost=None))
    monkeypatch.setattr("tilestream.physics_inventory.carrier_manifest", lambda state: {"scratch/mp_rainnc": live})
    store = {"scratch/mp_rainnc": amount}
    cfg = SimpleNamespace(ny=NY, nx=NX, bucket_mm=10.0)
    with pytest.raises(ValueError, match="the counter of the emptied buckets of state.rain"):
        windows.of_domain(state.physics, cfg, store, state=state)
    store["scratch/i_rainnc"] = times
    held = windows.of_domain(state.physics, cfg, store, state=state)
    assert not rain.own_totals and "rain/parent/rain_a" not in held.kept
    for spec in windows_of(NY, NX, 2, (2, 2)):
        part = windows.HydroPart(SimpleNamespace(fields={}), None, owner=hydro)
        part.domain = held
        rows, columns = slice(spec.cj0, spec.cj0 + spec.cny), slice(spec.ci0, spec.ci0 + spec.cnx)
        counts = plane(times[rows, columns])
        part.state = SimpleNamespace(rain=plane(amount[rows, columns]), _bucket_mm=10.0,
                                     existing_scratch=lambda slot, counts=counts: counts)
        part.stand(Place.window(spec))
        part.advance(15.0)
    held.step()
    assert (rain.seen[0] == fell).all()
    held.owner = SimpleNamespace(complete_store=lambda reader: store)
    rain.arrays["parent/rain_a"][...] = 0.0
    hydro.refresh_parent()
    assert (rain.arrays["parent/rain_a"] == fell).all()


def test_a_stage_that_reads_rain_moves_every_field_each_step(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: a list leaves the rain behind on steps without a cumulus call, and a window would
    give the rivers the rain of another place."""
    from tilestream.whole_values import without_lists
    monkeypatch.setattr(windows, "resolved", lambda settings: settings)
    cfg = SimpleNamespace(grid_id=1, lightning_option=0, traj_opt=0, cloud_shadow_3d=0)
    rows = [{"name": "rain", "factory": "gpuwm.hydro.forcing:prepare_parent", "options": {"parent_fields": {}}}]
    monkeypatch.setattr("tilestream.whole_values.wanted", lambda cfg: ())
    with runtime.settings_scope(SETTINGS):
        assert without_lists(cfg) is None
    with runtime.settings_scope({**SETTINGS, "stages": rows}):
        assert "reads rain and weather" in without_lists(cfg)
        assert windows.reads_beyond_the_land_surface(SimpleNamespace(grid_id=2)) is None


def test_a_stage_finds_the_whole_fields_of_a_domain_loaded_in_rows(processor):
    """THE BREAKAGE: only physics.fields were there; the rain of physics.microphysics ended the start with a traceback."""
    from gpuwm.hydro.forcing import _parent_field
    slab_rain, stray = plane(np.zeros((2, NX))), plane(np.zeros((2, NX)))
    slab = SimpleNamespace(physics=SimpleNamespace(
        fields={}, rainc=None, microphysics=SimpleNamespace(rainnc=slab_rain), held={"stray": stray, "steps": 3}))
    store = {"scratch/mp_rainnc": np.arange(NY * NX, dtype=np.float32).reshape(NY, NX)}
    fields = windows._WholeFields(store)
    physics = windows._Whole(slab.physics, fields, {"scratch/mp_rainnc": slab_rain}, fields=fields)
    find = lambda path: _parent_field(path, state=None, physics=physics, components={})
    rain = find("physics.microphysics.rainnc")
    assert rain.shape == (NY, NX) and rain is find("physics.microphysics.rainnc")
    assert physics.rainc is None and find("physics.held.steps") == 3 and getattr(physics, "absent", None) is None
    with pytest.raises(AttributeError, match=r"reads stray, which a domain in parts does not keep"):
        find("physics.held.stray")


def test_what_the_parts_cannot_give_is_refused_with_what_to_set(processor):
    state, store, hydro, exchange = domain()
    cfg = SimpleNamespace(ny=NY, nx=NX)
    with pytest.raises(ValueError, match=r"\[devices\] hosts.*cards of one machine"):
        windows.of_domain(state.physics, cfg, store, state=state, hosts=True)
    del store["fields/smois"]
    with pytest.raises(ValueError, match=r"reads physics\.fields\.smois.*\[tiles\] mode = \"off\""):
        windows.of_domain(state.physics, cfg, store, state=state)
    hydro.before_stages = (SimpleNamespace(name="terrain"),)
    with pytest.raises(ValueError, match=r"'terrain' writes to the land surface ahead of its call"):
        windows.of_domain(state.physics, cfg, store, state=state)
    assert windows.of_domain(SimpleNamespace(hydro=None), cfg, store) is None


def test_only_the_whole_domain_prepares_rivers(monkeypatch):
    prepared = []

    def bind(physics, state, cfg, settings, **_):
        prepared.append(cfg)
        physics.hydro = hydro = SimpleNamespace(stage_rows=SETTINGS["stages"])
        return hydro

    monkeypatch.setattr(runtime, "bind_parent", bind)
    cfg = SimpleNamespace(grid_id=1, ny=NY, nx=NX)

    def attach():
        physics = SimpleNamespace(hydro=None, fields={})
        got = runtime.attach_parent(physics, SimpleNamespace(), cfg)
        assert physics.hydro is got
        return physics

    with runtime.settings_scope(SETTINGS):
        whole = attach()
        assert prepared == [cfg]
        with windows.part_of(whole), windows.made_up():
            window = attach()
        assert isinstance(window.hydro, windows.HydroPart) and window.hydro.owner is whole.hydro
        with windows.rows_of("the map"):
            slab = attach()
        assert slab.hydro.grid == "the map" and slab.hydro.owner is None
        with windows.part_of(slab):
            assert attach().hydro.grid == "the map"
        with windows.made_up():
            assert attach().hydro is None
        with windows.part_of(SimpleNamespace(hydro=None)):
            assert attach().hydro is None
        assert prepared == [cfg]
    with runtime.settings_scope({"enabled": False}):
        assert attach().hydro is None
        with windows.rows_of("the map"):
            assert attach().hydro is None


def test_a_slab_declares_the_fields_the_rivers_add_to_noah_mp(processor, monkeypatch):
    monkeypatch.setattr("gpuwm.core.noahmp_runtime._slab_path_selected", lambda: True)
    monkeypatch.setitem(__import__("sys").modules, "cupy",
                        SimpleNamespace(zeros_like=lambda a: np.zeros_like(a), **vars(__import__("cupy"))))
    rows = [{"name": "exchange", "factory": "gpuwm.hydro.noahowp.factory:prepare_exchange"}]
    physics = SimpleNamespace(hydro=None, noahmp_params=object(), fields={"runsfxy": plane(np.ones((2, NX)))})
    with runtime.settings_scope(dict(SETTINGS, stages=rows)), windows.rows_of("the map"):
        runtime.attach_parent(physics, SimpleNamespace(), SimpleNamespace(grid_id=1))
    assert {"infxsrt", "sfcheadrt", "soldrain"} <= set(physics.fields)


def test_the_windows_carry_no_rivers(monkeypatch):
    from gpuwm.io import restart
    from tilestream import physics_inventory
    monkeypatch.setattr(restart, "state_manifest", lambda state: {})
    monkeypatch.setattr(restart, "_scratch_manifest", lambda state: {})
    monkeypatch.setattr(restart, "carried_scratch_manifest", lambda state: {}, raising=False)
    monkeypatch.setattr(restart, "_driver_manifest",
                        lambda driver, **_: {"fields/t2": np.zeros(3), "hydro/exchange/previous": np.zeros(3)})
    state = SimpleNamespace(physics=SimpleNamespace(), p=np.zeros((2, 3, 4)))
    names = set(physics_inventory.carrier_manifest(state))
    assert "fields/t2" in names and not any(name.startswith("hydro/") for name in names)


@pytest.mark.parametrize("accumulated", [True, False])
def test_the_clock_says_beforehand_when_it_reads_the_land_surface(accumulated):
    launches = []

    class Component:
        arrays, restart_identity = {}, {}

        def __init__(self, name):
            self.name = name

        def advance(self, *_, **__):
            launches.append(self.name)

    parts = [Component(name) for name in ("exchange", "runoff", "routing", "history")]
    driver = ResidentHydroDriver(
        device_id=0, interval_seconds=40.0, identity={}, after=[Stage(p.name, p, p.advance) for p in parts],
        routing_clock={"period_seconds": 300.0, "duration_seconds": 1000.0, "accumulated_parent": accumulated})
    for _ in range(25):
        expected, before = driver.reads_parent(40.0), launches.count("exchange")
        driver.before_lsm()
        driver.advance(40.0)
        assert (launches.count("exchange") > before) is expected
    assert launches.count("exchange") == (4 if accumulated else 25)


def test_the_plan_of_the_card_knows_the_rivers(monkeypatch):
    from gpuwm.config import RunConfig
    from gpuwm.hydro import memory
    from tilestream import whole_values
    cfg = RunConfig(nx=400, ny=300, nz=49, dx=3000.0, dy=3000.0, ztop=16000.0, dt=12.0, run_seconds=60.0)
    windows._PRICED.clear()
    monkeypatch.setattr(windows, "resolved", lambda settings: dict(settings, numerics="fast"))
    monkeypatch.setattr(memory, "plan", lambda settings, context: SimpleNamespace(
        inventory=lambda: {"required_bytes": 5_000_000}))
    plain = whole_values.card_bytes(cfg)
    with runtime.settings_scope(SETTINGS):
        assert whole_values.card_bytes(cfg) >= plain + 5_000_000 + 3 * 4 * 400 * 300
        assert whole_values.card_bytes(RunConfig(**{**vars(cfg), "grid_id": 2})) == plain


def test_over_several_cards_the_rivers_are_priced_once_on_the_first(monkeypatch):
    """THE BREAKAGE: every slab was charged the whole network, and a tree over two cards once more for every grid."""
    from dataclasses import replace
    from pathlib import Path
    from gpuwm.core.devices import DeviceOptions
    from gpuwm.core.preflight import _load_experiment_any, estimate_devices
    from gpuwm.hydro import memory

    size = 70_000_000
    exp = _load_experiment_any(Path(__file__).parent / "fixtures" / "devices_hrrr_grid_admission.toml")
    split = replace(exp, devices=DeviceOptions(count=2))
    price = lambda: [row["minimum_bytes"] for row in estimate_devices(split, vram_gib=96)["cards"]]
    without = price()
    monkeypatch.setattr(memory, "forecast_plan", lambda exp: SimpleNamespace(inventory=lambda: {
        "required_bytes": size, "resident_bytes": size, "transient_bytes": 0, "non_pool_bytes": 0, "gaps": ()}))
    monkeypatch.setattr(windows, "card_bytes", lambda cfg: size)
    first, second = price()
    assert (first - without[0], second - without[1]) == (size, 0)


def test_a_grid_priced_by_itself_carries_no_rivers_of_another(monkeypatch):
    from gpuwm.hydro import memory
    monkeypatch.setattr(runtime, "resolve_settings", lambda settings: dict(settings, numerics="fast"))
    monkeypatch.setattr(memory, "plan", lambda settings, context: memory.HydroMemoryPlan(context, (), (), ""))
    grids = [SimpleNamespace(grid_id=n, run=SimpleNamespace(dt=9.0, bldt=0.0, nz=40, ny=10 * n, nx=20 * n)) for n in (1, 2)]
    alone = lambda grid: SimpleNamespace(domains=[grid], root=grid, run_seconds=60.0)
    with runtime.settings_scope(SETTINGS):
        assert memory.forecast_plan(alone(grids[0])).context.parent_shape == (40, 10, 20)
        assert memory.forecast_plan(alone(grids[1])) is None


def test_the_config_door_ends_the_rivers_of_a_domain_in_tiles(processor, monkeypatch, tmp_path):
    """THE BREAKAGE: ``gpuwm run CONFIG.toml`` with rivers in tiles ran to its end and stopped there ("resident methods
    cannot execute on a canonical host state"), without hydro/restart.nc and the discharge."""
    from gpuwm import runtime as door
    from gpuwm.core.streamed_state import CanonicalStoreState
    from gpuwm.hydro import forecast_products
    state, store, hydro, _ = domain()
    hydro.check_health = lambda: {}
    ended = []
    state.physics.hydro_cost = SimpleNamespace(finish=lambda: ended.append("meter"), calls=0, sampled=0, total_ms=0.0,
                                               unsampled=0, max_ms=0.0, before_ms=0.0, advance_ms=0.0, boundary_flush_calls=0)
    held = windows.of_domain(state.physics, SimpleNamespace(ny=NY, nx=NX), store, state=state)

    def publish(physics, settings, *, outdir, dx_m, begin):
        assert physics is state.physics and windows.arrays_of(physics.hydro).keys() == hydro.arrays.keys()
        ended.append((outdir, dx_m, begin))
        return {"required_streamflow_complete": True}
    monkeypatch.setattr(forecast_products, "publish", publish)
    held.owner = SimpleNamespace(complete_store=lambda reader: store)
    run = SimpleNamespace(ny=NY, nx=NX, nz=1, dx=3000.0, dt=15.0)
    view = CanonicalStoreState(state, run, store=store, geography={}, scalars={"elapsed_seconds": 600.0},
                               inventory={"fields/" + name: value for name, value in state.physics.fields.items()},
                               geography_inventory={})
    view.domain_start_offset = 300.0        # a digital filter began the forecast there
    node = SimpleNamespace(state=view, cfg=SimpleNamespace(run=run), clock=SimpleNamespace(elapsed_seconds=600.0))
    receipt = door._finish_rivers(node, outdir=tmp_path, forecast_seconds=60.0, start_seconds=0.0)
    assert ended == ["meter", (tmp_path, 3000.0, 300.0)] and receipt["hydro_products"]["required_streamflow_complete"]
    assert (tmp_path / "hydro-receipt.json").is_file()
