"""Every road that hands out a history frame under GPUWM_WRF_EXACT=1 writes the whole run's RTHRATEN.

WRF's RTHRATEN in a file is the held heating over the column mass of the moment. The whole run divides when it writes;
a domain in tiles, on several cards or in windows of an offline nest has only the store, whose ``diag/rthraten`` is the
last radiation call's. Two of those roads wrote that one, up to 1.4 % off on a real 333 m nest (29 Dec 2026).
"""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]

#: Every function outside the tests that makes a frame from a store, and the road below that takes it. A new one fails
#: test_no_road_is_missing_here: send it through StreamedDomain._strict_rows, add its road, then its line.
MAKERS = {
    ("gpuwm/core/streaming.py", "history_fields"): ("tiles", "tiles, no whole state"),
    ("gpuwm/core/streaming.py", "history_frame"): ("tiles, written beside",),
    ("gpuwm/core/streaming.py", "_ranked_frame"): ("cards", "cards, no whole state"),
    ("gpuwm/core/streaming.py", "_planned_frame"): (),              # only plans it; the three above ask it for rows
    ("gpuwm/io/child_store_frame.py", "freeze_frame"): ("offline nest, copied inputs",),
    ("gpuwm/core/dfi_tiles.py", "_add_fire"): (),                   # the fire's own fields only, never the heating
    ("tilestream/output.py", "materialize"): (),                    # assembles what the makers above handed over
    ("tilestream/output.py", "submit"): (),                         # StoreHistoryWriter, the tile tests' own writer
    ("tilestream/endure.py", "open_writer"): (),                    # a bench of its own, never a forecast's files
    ("tilestream/realcase_wrfout.py", "bind"): (),                  # the same
    ("tilestream/realcase_wrfout.py", "write"): (),
}
ROADS = ("whole", *dict.fromkeys(road for roads in MAKERS.values() for road in roads))


def _makers(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(function):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            owner = getattr(node.func, "value", None)
            asked = name == "fields" and getattr(owner, "attr", getattr(owner, "id", "")) in ("_frame", "frame")
            if asked or name in ("StoreFrame", "DeferredStoreFrame", "OwnedStoreFrame"):
                yield function.name


def test_no_road_is_missing_here():
    found = set()
    for folder in ("gpuwm", "tilestream"):
        for path in (ROOT / folder).rglob("*.py"):
            if path.name.startswith("test_"):
                continue
            found |= {(path.relative_to(ROOT).as_posix(), name) for name in _makers(path)}
    assert found == set(MAKERS)


class _Nothing(SimpleNamespace):
    """A physics driver with every scheme off but what it is given."""

    def __getattr__(self, name):
        return None


class _Cards:
    """The parts of a run on several cards a frame asks for. The mirror of the heating is stale, the cards' is not."""

    ranked = True
    global_keys = ()

    def __init__(self, store, live):
        self.raw_store, self._live, self.waited = store, live, False
        self.cfg = SimpleNamespace()

    def download(self, keys):
        pass

    def pending_downloads(self):
        return ()

    def wait_downloads(self, downloads):
        self.waited = True

    def read_window(self, key, window, *, report_host_bytes=None):
        import cupy as cp
        return cp.asarray(self._live[key][(..., *window)])


def _case(monkeypatch, *, ready=True, coupled=True):
    import cupy as cp
    import gpuwm.core.dycore as dycore
    import gpuwm.wrf_exact as wrf_exact
    from gpuwm.core.physics import PhysicsDriver
    from test_nest_strict_cold_frame import _state

    monkeypatch.setattr(dycore, "WRF_EXACT", True)
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    state = _state()
    state._wrf_mass_carriers_ready = ready
    muts = state.mub2d + state.mup + cp.float32(8.125)
    state.existing_scratch = lambda _slot: muts
    state.total_mu = lambda: state.mub2d + state.mup
    heating = cp.arange(state.thp.size, dtype=cp.float32).reshape(state.thp.shape) * cp.float32(.00013)
    state.physics = SimpleNamespace(state=state, _wrf_rthraten=heating, _wrf_rthraten_coupled=coupled)
    expected = cp.asnumpy(PhysicsDriver.radiation_theta_forcing(state.physics))
    live = {"state/mup": cp.asnumpy(state.mup), "diag/_wrf_rthraten": cp.asnumpy(heating),
            "diag/rthraten": np.full(heating.shape, -9.5, "f"), "scratch/wrf_exact_muts": cp.asnumpy(muts)}
    return state, live, expected


def _domain(state, store, run, *, whole_state, ranked):
    from gpuwm.core.streaming import StreamedDomain

    fields = {"RTHRATEN": store["diag/rthraten"], "MU": store["state/mup"]}
    frame = SimpleNamespace(fields=lambda **_kw: dict(fields), reads_clocks=False, plan=None)
    domain = SimpleNamespace(
        store=store, _geography={"setup/mub2d": state.mub2d.get()}, template_state=state,
        _state=None, steps=5, host_store=True,
        scalars={"wrf_mass_carriers_ready": state._wrf_mass_carriers_ready,
                 "wrf_rthraten_coupled": state.physics._wrf_rthraten_coupled},
        decision=SimpleNamespace(tile_ny=2, tile_nx=3), _run=run, tiled_run=run, _frame=frame,
        _planned_frame=lambda: frame, _ranked_road=lambda: ranked, complete_store=lambda reader: None,
        _chemistry_behind_feedback=lambda: None, _store_keys=lambda: tuple(store),
        _frame_keys=lambda **_kw: tuple(store), _start_rows=lambda rows: rows, _ocean_rows=lambda: None)
    for name in ("history_fields", "history_frame", "_ranked_frame", "_strict_rows"):
        setattr(domain, name, getattr(StreamedDomain, name).__get__(domain))
    if whole_state:
        domain._state = SimpleNamespace(_streamed_domain=domain)
    return domain


def _rows(road, state, live, monkeypatch):
    if road == "whole":
        from collections import defaultdict

        from gpuwm.core.physics import PhysicsDriver
        from gpuwm.io.history_layout import physics_history_fields

        physics = _Nothing(**vars(state.physics), rthraten=np.full(state.thp.shape, -9.5, "f"),
                           fields=defaultdict(lambda: np.zeros(state.mup.shape, "f")),
                           _zero_accumulator=lambda: np.zeros(state.mup.shape, "f"))
        physics.radiation_theta_forcing = lambda: PhysicsDriver.radiation_theta_forcing(physics)
        return physics_history_fields(physics)["RTHRATEN"].get()
    if road == "offline nest, copied inputs":
        from gpuwm.io.child_store_frame import freeze_frame

        # It hands the frame back, and the nest then asks history_fields (offline_child_run._store_frame).
        assert freeze_frame(SimpleNamespace(store=live), None, None, None) is None
        road = "tiles, no whole state"
    store = {key: value.copy() for key, value in live.items()}
    cards = road.startswith("cards")
    if cards:
        store["diag/_wrf_rthraten"].fill(77)
    run = _Cards(store, {**live, "setup/mub2d": state.mub2d.get()}) if cards else SimpleNamespace(cfg=SimpleNamespace(), drain=lambda: None)
    before = {key: value.copy() for key, value in store.items()}
    domain = _domain(state, store, run, whole_state=not road.endswith("no whole state"), ranked=cards)
    if road == "tiles, written beside":
        monkeypatch.setenv("GPUWM_ASYNC_HOST_HISTORY", "1")
        frame = domain.history_frame()
        assert frame.deferred
        rows = frame.materialize()
    else:
        rows = domain.history_fields()
        if getattr(rows, "deferred", False):
            rows = rows.materialize()
    if cards:
        assert run.waited
    for key, value in store.items():
        np.testing.assert_array_equal(value, before[key], err_msg=key)      # the store's own words stay
    return rows["RTHRATEN"]


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ready, coupled", [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize("road", ROADS)
def test_every_road_writes_the_whole_runs_heating(road, ready, coupled, monkeypatch):
    state, live, expected = _case(monkeypatch, ready=ready, coupled=coupled)
    written = _rows(road, state, live, monkeypatch)
    np.testing.assert_array_equal(written.view(np.uint32), expected.view(np.uint32))
