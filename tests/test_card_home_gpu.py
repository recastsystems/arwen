"""A tiled domain whose busiest carriers live on the card writes the words of the whole domain.

More windows than buffers, one buffer and two, the store read between the steps, written from outside, and only a
part of the carriers on the card.
"""

import time

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

pytestmark = pytest.mark.gpu

MYNN = dict(mp_physics=18, bl_pbl_physics=5, sf_sfclay_physics=5, sf_surface_physics=3, num_soil_layers=9,
            ra_physics=4, ra_sw_physics=-1, ra_lw_physics=-1, ra_rrtmg_variant="rte-rrtmgp", radt_minutes=0.3)
THOMPSON = dict(mp_physics=8, radt_minutes=0.3)


@pytest.fixture
def front_door(monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.delenv("GPUWM_NUMERICS", raising=False)


def _domains(settings, buffers, keep, monkeypatch, room=True, sparse=()):
    """The whole domain, and its tiles with the carriers ``keep`` chooses on the card."""
    from gpuwm.core import streaming
    from gpuwm.ingest.lateral_bc import attach_lateral_boundaries
    from tilestream import card_home, driver, harness, test_join as join

    cfg = join.join_cfg(rung="+YSU PBL", **{**dict(nx=96, ny=88, nz=29, dt=6.0, run_seconds=600.0), **settings})

    def domain(seed=join.SEED, edges=None):
        geography = harness.make_geography(cfg, terrain=True, periodic_faces=False)
        state, _ = harness.make_physics_state(cfg, seed, geography=geography)
        if edges is not None:
            attach_lateral_boundaries(state, edges)
        return state

    edges = join.domain_boundaries(cfg, domain(), domain(join.SEED + 1), seconds=3600.0)
    whole, cut = domain(edges=edges), domain(edges=edges)
    tiled_run = driver.TiledRun

    def on_card(store, *args, **kwargs):
        names = [name for name in store if name not in card_home.STAYS_IN_THE_STORE
                 and name not in (kwargs.get("global_keys") or ())]
        return tiled_run(store, *args, card_home=(*keep(names), card_home.GEOGRAPHY), sparse_home=sparse, **kwargs)

    monkeypatch.setattr(driver, "TiledRun", on_card)
    options = streaming.StreamingOptions(mode="on", tile_nx=24, tile_ny=32, nbuffers=buffers, store="host",
                                         max_redundancy=False)
    tiles = streaming.make_stepper(cut, cfg, options, build=streaming.standalone_domain_builder(grid_id=1))
    assert len(tiles.tiled_run.specs) > len(tiles.tiled_run.tiles) == buffers
    assert (tiles.tiled_run._card is not None) == room
    return cfg, whole, cut, tiles


def _other_words(whole, tiles):
    from tilestream import physics_inventory
    cp.cuda.get_current_stream().synchronize()
    store = tiles.read_store()
    return [name for name, value in physics_inventory.carrier_inventory(whole).items()
            if cp.asnumpy(value).tobytes() != np.asarray(store[name]).tobytes()]


@pytest.mark.parametrize("settings", [MYNN, THOMPSON], ids=["mynn-short-lists", "thompson"])
@pytest.mark.parametrize("buffers", [1, 2])
@pytest.mark.parametrize("keep", [lambda names: names, lambda names: names[::2]], ids=["all", "every-other"])
def test_tiles_with_a_home_on_the_card_are_the_whole_domain(front_door, monkeypatch, settings, buffers, keep):
    from gpuwm.core.dycore import step
    cfg, whole, cut, tiles = _domains(settings, buffers, keep, monkeypatch)
    card = tiles.tiled_run._card
    for done in range(1, 11):
        step(whole, cfg, refl_10cm_due=False)
        tiles(cut, cfg, refl_10cm_due=False)
        if done in (1, 4, 10):
            assert _other_words(whole, tiles) == [], f"after step {done}"
        if done == 5:
            # Somebody writes to the store between two steps, as a reset or a nest does.
            whole.qv[3] *= cp.float32(1.01)
            store = tiles.store["state/qv"]
            store[3] = store[3] * np.float32(1.01)
    assert card.loads == 2 and card.writes_back == 4
    assert bool(cp.isfinite(whole.mup).all())


#: Settings whose host does not wait for the card inside a sweep: with MYNN it does, and no clock ever meets a busy buffer.
AHEAD = dict(THOMPSON, ra_physics=4, ra_sw_physics=-1, ra_lw_physics=-1, ra_rrtmg_variant="rte-rrtmgp")


@pytest.mark.parametrize("settings", [THOMPSON, dict(AHEAD, cloud_shadow_3d=1)], ids=["sweep", "first-pass"])
def test_the_clock_reaches_a_buffer_behind_its_own_work(front_door, monkeypatch, settings):
    """What a clock writes on the card (CAM radiation: the time and the count of its absorption tables) waits its turn.

    From the caller's queue the fill overtook the copy-out of the window before it in the same buffer: a part of the
    domain kept the old clock, and the checkpoint of such a run was refused.  Here every window's step is held on the
    card for far longer than the host needs to reach the next clock, and each clock has to find it done.
    """
    from tilestream import card_home, physics_inventory

    def full(self, *args, **kwargs):
        raise cp.cuda.memory.OutOfMemoryError(1, 1, 1)

    # With the carriers in main memory: a window's copy-out is what a clock can overtake.
    monkeypatch.setattr(card_home.CardHome, "__init__", full)
    cfg, _whole, cut, tiles = _domains(settings, 2, lambda names: names, monkeypatch, room=False)
    run, real = tiles.tiled_run, physics_inventory.set_carrier_scalars
    marks, number, found, wanted = [cp.zeros(1 << 20, cp.float32) for _ in run.tiles], [0] * len(run.tiles), [], []
    held = cp.ElementwiseKernel("float32 number, int32 turns", "float32 out",
                                "float a = number; for (int k = 0; k < turns; ++k) a = a * 0.5f + number * 0.5f; out = a;",
                                "hold_the_queue")

    def of(tile):
        return next((i for i, other in enumerate(run.tiles) if other is tile), None)

    def clock(state, values):
        real(state, values)
        if of(state) is not None:
            found.append(marks[of(state)][-1:].copy())      # in the queue that is current here, as a fill would be
            wanted.append(float(number[of(state)]))

    def after(tile, _spec, _plan, _stream):
        number[of(tile)] += 1
        held(cp.float32(number[of(tile)]), turns, marks[of(tile)])

    # A third of a second on this card, whatever card it is.
    held(cp.float32(0), 1000, marks[0])
    cp.cuda.get_current_stream().synchronize()
    began = time.perf_counter()
    held(cp.float32(0), 1000000, marks[0])
    cp.cuda.get_current_stream().synchronize()
    turns = min(2000000000, int(1000000 * 0.33 / (time.perf_counter() - began)))
    tiles(cut, cfg, refl_10cm_due=False)            # the kernels are made
    monkeypatch.setattr(physics_inventory, "set_carrier_scalars", clock)
    run.post_step_hook = after
    for _ in range(2):
        tiles(cut, cfg, refl_10cm_due=False)
    cp.cuda.Device().synchronize()
    assert len(wanted) >= 2 * len(run.specs) and max(wanted) >= 2
    assert [float(value[0]) for value in found] == wanted


def test_a_card_without_room_leaves_the_carriers_in_the_store(front_door, monkeypatch):
    from gpuwm.core.dycore import step
    from tilestream import card_home

    def full(self, *args, **kwargs):
        raise cp.cuda.memory.OutOfMemoryError(1, 1, 1)

    monkeypatch.setattr(card_home.CardHome, "__init__", full)
    cfg, whole, cut, tiles = _domains(MYNN, 2, lambda names: names, monkeypatch, room=False)
    for _ in range(3):
        step(whole, cfg, refl_10cm_due=False)
        tiles(cut, cfg, refl_10cm_due=False)
    assert _other_words(whole, tiles) == []


def test_sparse_host_maps_beside_resident_fields(front_door, monkeypatch):
    from gpuwm.core.dycore import step

    sparse = ("state/qc", "state/qr", "state/qg", "state/qh")
    cfg, whole, cut, tiles = _domains(MYNN, 2, lambda names: ("state/qv",), monkeypatch, sparse=sparse)
    card = tiles.tiled_run._card
    assert set(card.sparse.host) == set(sparse)
    assert "state/qv" in card.arrays
    for done in range(4):
        if done == 2:
            # An external writer moves water into some previously dry sectors.
            whole.qc[3, 40:44, 24:48] = cp.float32(1e-6)
            tiles.store["state/qc"][3, 40:44, 24:48] = np.float32(1e-6)
        step(whole, cfg, refl_10cm_due=False)
        tiles(cut, cfg, refl_10cm_due=False)
        if done in (1, 3):
            assert _other_words(whole, tiles) == []
    assert card.loads == 2
    assert tiles.report["sparse_scatter_logical_bytes"] == len(sparse) * whole.qc.nbytes
    assert tiles.report["sparse_gather_logical_bytes"] > tiles.report["sparse_scatter_logical_bytes"]
