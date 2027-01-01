"""Budgeting the zero maps beside the regular homes and windows."""
from types import SimpleNamespace

from tilestream import card_home
from tilestream.sparse_store import mask_bytes


def test_amount_per_row_includes_the_last_sector():
    assert mask_bytes((2, 4, 256)) == 32
    assert mask_bytes((2, 4, 257)) == 64
    assert mask_bytes((49, 960, 1200)) == 940800


def test_only_read_the_part_of_a_window_not_supplied_by_the_ring():
    from tilestream.rings import build_ring_plan
    from tilestream.sparse_store import SparseStore
    from tilestream.spec import plan_tiles

    specs = plan_tiles(1200, 960, 240, 480, 19, False)
    for depth in (0, 1):
        maps = SimpleNamespace(reads={})
        plan = build_ring_plan(specs, ["mass", "u", "v"], prefetch_depth=depth)
        SparseStore.trim(maps, specs, plan)
        for i, spec in enumerate(specs):
            parts = maps.reads[i]
            saved = sum(p.h * p.w for p in plan.patches[i] if p.band.kind == "mass")
            assert sum(w * h for x, y, w, h in parts) == spec.cny * spec.cnx - saved
            for x, y, w, h in parts:
                for prior in specs[:max(0, i-depth)]:
                    assert (x + w <= prior.i0 or x >= prior.i1 or y + h <= prior.j0 or y >= prior.j1)


def test_charge_masks_inside_the_home_limit(monkeypatch):
    from gpuwm.config import RunConfig
    cfg = RunConfig(nx=1200, ny=960, nz=49, dx=3000., dy=3000., dt=15., ztop=20000.,
                    run_seconds=3600., specified=True, moist=True, mp_physics=18)
    shape = cfg.nz, cfg.ny, cfg.nx
    store = {k: SimpleNamespace(shape=shape) for k in ("state/qc", "state/qv", "state/qr", "state/qs")}
    decision = SimpleNamespace(detail={}, tile_nx=240, tile_ny=480, halo=19, nbuffers=2)
    monkeypatch.setattr(card_home, "moves", lambda _: (frozenset(), frozenset({"state/qr"})))
    for room, count in [(0, 0), (mask_bytes(shape)-1, 0), (mask_bytes(shape), 1), (2*mask_bytes(shape), 2)]:
        monkeypatch.setattr(card_home, "room_for", lambda *_: room)
        whole, maps = card_home.names_for(store, {}, cfg, decision, split=True)
        assert not whole
        assert len(maps) == count and set(maps) <= {"state/qc", "state/qs"}
    monkeypatch.setattr(card_home, "room_for", lambda *_: 2**30)
    whole, maps = card_home.names_for(store, {}, cfg, decision, split=True)
    assert not maps and set(whole) == set(store)

    # One byte below the cost of the second whole stack and one map.
    # The boundary interval must remain charged against the same budget.
    store.pop("state/qr")
    from tilestream.spec import plan_tiles
    specs = plan_tiles(cfg.nx, cfg.ny, 240, 480, 19, False)
    stack = card_home.price(cfg, specs, 2, shapes={"state/qv": store["state/qv"]}).vram_bytes
    bank = 512
    monkeypatch.setattr(card_home, "room_for", lambda *_: bank + stack * 2 + mask_bytes(shape))
    whole, maps = card_home.names_for(store, {}, cfg, decision, split=True, reserved=bank)
    assert len(whole) == 2 and "state/qv" in whole and len(maps) == 1
    whole, maps = card_home.names_for(store, {}, cfg, decision, split=True, reserved=bank+1)
    assert whole == ("state/qv",) and set(maps) == {"state/qc", "state/qs"}


def test_pin_reserves_only_the_spare_room_and_reprices_once(monkeypatch):
    from gpuwm.core import streaming
    from gpuwm.config import RunConfig
    from gpuwm.tiles_flags import TilesUse

    cfg = RunConfig(nx=1200, ny=480, nz=49, dx=3000., dy=3000., dt=15., ztop=20000.,
                    run_seconds=3600., specified=True, moist=True, mp_physics=18)
    price = streaming.StreamedEnvelope(
        vram_bytes=1000, store_bytes=3000, arena_bytes=400, host_bytes=3400, host_budget_bytes=None,
        tile_nx=240, tile_ny=480, nbuffers=2, halo=19, window_nx=278, window_ny=480, rung="full",
        radiation_transient_bytes=200)
    admission = dict(need_bytes=1000, budget_bytes=1300)
    monkeypatch.setattr(streaming, "streamed_envelope", lambda *a, **k: price)
    legacy = SimpleNamespace(resident_bytes=1350)
    assert streaming.lone_tiles_price(cfg, None, legacy).peak_vram_bytes == 1350
    legacy.detail = {"pinned_home_bytes": 0}
    assert streaming.lone_tiles_price(cfg, None, legacy).peak_vram_bytes == 1200
    legacy.detail["pinned_home_bytes"] = 75
    assert streaming.lone_tiles_price(cfg, None, legacy).peak_vram_bytes == 1275
    monkeypatch.setattr(streaming, "admit_pinned_road", lambda *a, **k: admission)
    prices = []
    monkeypatch.setattr(streaming, "limit_tile_pool", lambda *a, **k: prices.append(k["planned_bytes"]))
    monkeypatch.setattr(card_home, "price", lambda *a, **k: card_home.Choice(home_bytes=200))
    for cap, expected in ((None, 200), (1350, 150)):
        opts = streaming.StreamingOptions(mode="on", tile_nx=240, tile_ny=480, nbuffers=2,
                                          store="host", vram_budget_bytes=cap)
        d = streaming.StreamingDecision(True, "pin", 240, 480, 2, 19, "host", "ring",
                                        resident_bytes=1000 if cap else None)
        for free, room in ((1550, expected), (1550, expected), (1250, 50), (1200, 0)):
            machine = SimpleNamespace(vram_bytes=free)
            use = streaming.admit_lone_tiles(cfg, opts, d, machine=machine)
            assert use == TilesUse.of(cfg, opts, d, machine=machine)
            assert d.detail["card_home_bytes"] == room
            assert prices[-1] == use.card_bytes == 1200 + room


def test_pin_only_widens_after_paying_for_all_the_fields(monkeypatch):
    from gpuwm.core import streaming
    from gpuwm.config import RunConfig
    from tilestream import autoplan, suite_transfers

    cfg = RunConfig(nx=1200, ny=480, nz=49, dx=3000., dy=3000., dt=15., ztop=20000.,
                    run_seconds=3600., specified=True, moist=True, mp_physics=18, bl_pbl_physics=5)
    opts = streaming.StreamingOptions(mode="on", tile_nx=240, tile_ny=480, nbuffers=1, store="host")
    d = streaming.StreamingDecision(True, "pin", 240, 480, 1, 19, "host", "ring")

    def price(*a, decision, **k):
        extra = 300 if decision.detail.get("mynn_columns") else 0
        return streaming.StreamedEnvelope(
            vram_bytes=1000 + extra, store_bytes=3000, arena_bytes=400, host_bytes=3400, host_budget_bytes=None,
            tile_nx=240, tile_ny=480, nbuffers=1, halo=19, window_nx=278, window_ny=480, rung="full")

    m = autoplan.CARD_HOME_MARGIN
    monkeypatch.setattr(streaming, "streamed_envelope", price)
    monkeypatch.setattr(streaming, "admit_pinned_road", lambda *a, **k: dict(
        window=[278, 480], need_bytes=1000, budget_bytes=2000 + m))
    monkeypatch.setattr(streaming, "limit_tile_pool", lambda *a, **k: None)
    monkeypatch.setattr(card_home, "price", lambda *a, **k: card_home.Choice(home_bytes=200))
    monkeypatch.setattr(suite_transfers, "suite_for", lambda cfg: suite_transfers.NSSL_GSD41)
    monkeypatch.setattr(autoplan, "mynn_walks", lambda *a, **k: ((None, 12), (33376, 0)))
    for free, columns in ((1500, 33376), (1499, None), (1600, 33376)):
        use = streaming.admit_lone_tiles(cfg, opts, d, machine=SimpleNamespace(vram_bytes=free+m))
        assert d.detail.get("mynn_columns") == columns
        assert d.detail["card_home_bytes"] == 200
        assert use.card_bytes == (1500 if columns else 1200)
    monkeypatch.setattr(autoplan, "mynn_walks", lambda *a, **k: ((None, 12),))
    streaming.admit_lone_tiles(cfg, opts, d, machine=SimpleNamespace(vram_bytes=1600+m))
    assert "mynn_columns" not in d.detail
