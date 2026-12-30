"""Which carriers a tiled domain keeps on the card, and when the store in system memory is true again."""
from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import card_home
from tilestream.rings import build_ring_plan
from tilestream.spec import plan_tiles

NZ, NY, NX = 20, 120, 160


def _cfg(**settings):
    from gpuwm.config import RunConfig
    return RunConfig(nx=NX, ny=NY, nz=NZ, dx=3000.0, dy=3000.0, ztop=20000.0, dt=15.0, run_seconds=3600.0, **settings)


def _choose(shapes, budget=None, **k):
    specs = plan_tiles(NX, NY, 40, 40, 8, False)
    cells = sum(s.cnx * s.cny for s in specs) / (NX * NY)
    return card_home.choose(shapes, _cfg(), build_ring_plan(specs, prefetch_depth=1), cells, budget, **k), cells


FIELD, PLANE = (NZ, NY, NX), (NY, NX)
SHAPES = {"state/qv": FIELD, "state/u": (NZ, NY, NX + 1), "state/v": (NZ, NY + 1, NX), "fields/tsk": PLANE,
          "fields/lakemask": PLANE, "fields/swdown": PLANE, "state/znu": (NZ,)}


def test_everything_that_moves_is_kept_where_there_is_room():
    choice, cells = _choose(SHAPES, geography_bytes=1000)
    assert choice.names == ("fields/tsk", "geography", "state/qv", "state/u", "state/v")
    held = 4 * (NZ * NY * NX + NZ * NY * (NX + 1) + NZ * (NY + 1) * NX + NY * NX)
    assert choice.home_bytes == held + 1000 and choice.ring_bytes > 0
    assert choice.down_bytes == held
    assert choice.up_bytes == pytest.approx(cells * (held + 1000), abs=8)
    assert choice.vram_bytes == choice.home_bytes + choice.ring_bytes


def test_a_choice_stays_inside_its_room():
    whole, _ = _choose(SHAPES)
    for part in range(1, 12):
        room = whole.vram_bytes * part // 12
        choice, _ = _choose(SHAPES, room)
        assert choice.vram_bytes <= room
        assert set(choice.names) < set(whole.names)
    assert _choose(SHAPES, 0)[0] == card_home.Choice()


def test_what_goes_both_ways_comes_before_what_only_goes_up(monkeypatch):
    monkeypatch.setattr(card_home, "moves", lambda cfg: (frozenset({"state/w"}), frozenset({"state/w", "state/ph"})))
    shapes = {name: FIELD for name in ("state/ph", "state/qv", "state/w")}
    whole, _ = _choose(shapes)
    assert whole.names == ("state/ph", "state/qv")      # state/w does not move in an ordinary step
    first, _ = _choose(shapes, whole.vram_bytes // 2 + 1)
    assert first.names == ("state/qv",)


def test_a_plan_counts_the_carriers_by_the_names_of_the_store():
    from gpuwm.core.devices_memory import inventory_shapes
    cfg = _cfg(mp_physics=8, bl_pbl_physics=5, sf_sfclay_physics=5, sf_surface_physics=3, num_soil_layers=9)
    shapes = card_home.store_names(inventory_shapes(cfg))
    assert not [name for name in shapes if name.startswith(("driver/fields/", "driver/_pending"))]
    assert {"fields/tsk", "fields/xland", "driver/pending_rainbl"} <= shapes.keys()
    assert not [name for name in shapes if name.startswith(("driver/lake/", "driver/radiation/"))]


def test_a_price_from_the_configuration_counts_the_acoustic_carrier():
    cfg = _cfg(mp_physics=8)
    specs = plan_tiles(NX, NY, 40, 40, 8, False)
    whole = card_home.price(cfg, specs, 2)
    assert "acoustic/ww_pp" in whole.names and "state/thp" in whole.names
    assert card_home.price(cfg, specs, 2, whole.vram_bytes) == whole


class _Card:
    def __init__(self, *names):
        self.names, self.changed, self.store_written, self.wrote = frozenset(names), set(names), False, []

    def write_back(self, stream, names=None):
        self.wrote.append(sorted(self.changed))
        self.changed.clear()


def _run(card):
    from tilestream.driver import TiledRun
    run = object.__new__(TiledRun)
    run._domain_words = None
    run.__dict__.update(_card=card, _home={"state/qv": np.zeros(PLANE), "fields/tsk": np.zeros(PLANE)}, _closed=False,
                        _pending=False, _invalid_sweep=False, _device_id=0, _copy_out=[None],
                        _finish_pending_checks=lambda: None, _pending_checks=None, _gathered_ahead=None)
    return run


@pytest.fixture
def no_device(monkeypatch):
    import contextlib
    import sys
    cuda = SimpleNamespace(runtime=SimpleNamespace(deviceSynchronize=lambda: None), Device=lambda n: contextlib.nullcontext())
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=cuda))


def test_the_store_is_written_back_before_anybody_reads_it(no_device):
    card = _Card("state/qv")
    run = _run(card)
    run.read_store()
    assert card.wrote == [["state/qv"]] and not card.store_written
    run.store                                            # noqa: B018  (whoever takes it may write to it)
    assert card.store_written and len(card.wrote) == 1


def test_one_field_that_lives_on_the_card_is_read_in_its_newest_words(no_device):
    card = _Card("state/qv")
    run = _run(card)
    assert run.field_ready_view("fields/tsk") is run._home["fields/tsk"] and not card.wrote
    assert run.field_ready_view("state/qv") is run._home["state/qv"] and card.wrote


def test_a_refused_sweep_is_not_written_back(no_device):
    card = _Card("state/qv")
    run = _run(card)
    run._invalid_sweep = True
    run.drain()
    assert not card.wrote


def test_a_reset_of_a_running_maximum_reaches_the_card(no_device):
    from gpuwm.core.streaming import live_scratch
    card = _Card()
    state = SimpleNamespace(_streamed_domain=SimpleNamespace(_run=_run(card)),
                            _streamed_scratch={"up_heli_max": np.ones(PLANE)})
    live_scratch(state, "up_heli_max")
    assert card.store_written


def test_a_new_step_length_leaves_the_fields_on_the_card(no_device):
    """An adaptive step changes the configuration in every step: the kernels are waited for, and nothing goes down for it."""
    card = _Card("state/qv")
    run = _run(card)
    given = []
    run.__dict__.update(cfg=SimpleNamespace(dt=15.0, grid_id=1), _set_live_config=given.append, _sweep=lambda *a: None,
                        _card_settled=True, graph_steppers=None, _streams=[])
    live = SimpleNamespace(dt=14.0, grid_id=1)
    run.sweep(1, live_config=live)
    assert given == [live] and not card.wrote and card.changed == {"state/qv"}
    run.read_store()
    assert card.wrote == [["state/qv"]]


@pytest.mark.parametrize("kind, rows, columns", [("v", 1, 0), ("u", 0, 1), ("mass", 0, 0)])
@pytest.mark.parametrize("direction", ["gather", "scatter"])
def test_fields_of_one_stagger_alone_are_copied_as_what_they_are(kind, rows, columns, direction):
    """The room on the card can end after the ``v`` fields: then no array left has the rows of the grid."""
    from tilestream import gather
    whole = plan_tiles(NX, NY, NX, NY, 0, False)
    for spec in (*whole, *plan_tiles(NX, NY, 40, 40, 8, False)):
        store = {"driver/rv": np.zeros((NZ, NY + rows, NX + columns), np.float32)}
        window = {"driver/rv": np.zeros((NZ, spec.cny + rows, spec.cnx + columns), np.float32)}
        source, target = (store, window) if direction == "gather" else (window, store)
        plan = gather.make_plan(source, target, spec, direction, nz=NZ)
        assert {copy.kind for copy in plan.copies} == {kind}
        cells = sum(copy.height * copy.w_bytes // copy.itemsize for copy in plan.copies)
        if direction == "gather":
            assert cells == window["driver/rv"][0].size
        elif spec is whole[0]:
            assert cells == store["driver/rv"][0].size
