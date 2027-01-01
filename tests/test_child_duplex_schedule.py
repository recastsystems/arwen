"""A complete host ring can overlap copies independently of physics."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import config, wrf_exact
from gpuwm.core import regional_speed, streaming as st
from tilestream import overlap, spec


@pytest.fixture
def pair(monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    return st.StreamingDecision(True, "test", 234, 315, 2, 18, "host", "ring", ntiles=6)


def test_overlap_is_independent_of_physics(pair):
    # Exercise the switch over each menu, without claiming all combinations
    # are physically valid. Physics validation remains the run's job.
    for key, menu in (("mp_physics", config.MP_PHYSICS_ACCEPTED),
                      ("bl_pbl_physics", config.PBL_SCHEMES),
                      ("sf_sfclay_physics", config.SURFACE_LAYER_SCHEMES),
                      ("sf_surface_physics", config.LAND_SURFACE_SCHEMES)):
        for value in menu:
            assert st.host_duplex_enabled(SimpleNamespace(**{key: value}), pair)
    assert st.host_duplex_enabled(None, replace(pair, cards=(0, 1)))
    assert not st.host_duplex_enabled(None, pair, custom_hook=True)
    for change in (dict(nbuffers=1), dict(ntiles=1), dict(write_mode="shadow"),
                   dict(store="device"), dict(stream=False)):
        assert not st.host_duplex_enabled(None, replace(pair, **change))


@pytest.mark.parametrize("name,value", [
    ("GPUWM_FAST_DEFAULTS", "0"), ("GPUWM_NUMERICS", "strict"), ("GPUWM_WRF_EXACT", "1")])
def test_protected_modes(monkeypatch, pair, name, value):
    monkeypatch.setenv(name, value)
    assert not st.host_duplex_enabled(None, pair)


def test_copy_group_release_before_buffer_reuse(pair):
    """Run the driver's two issue loops on a fake device that delays writes."""
    from tilestream import driver

    class Stream:
        def __init__(self):
            self.todo = []
            self.waits = []

        def wait_event(self, event):
            self.waits.append(event)
            self.todo.append(event.finish)

        def drain(self):
            while self.todo:
                self.todo.pop(0)()

    class Event:
        def record(self, stream):
            self.stream = stream
            self.done = False
            stream.todo.append(lambda: setattr(self, "done", True))

        def finish(self):
            while not self.done:
                self.stream.todo.pop(0)()

    class Copy:
        def __init__(self, key):
            self.key = key

        def execute(self, src, dst, stream):
            stream.todo.append(lambda: np.copyto(dst[self.key], src[self.key]))

    assert st.host_duplex_enabled(None, pair)
    specs = spec.plan_tiles(700, 630, pair.tile_nx, pair.tile_ny, pair.halo,
                            False, balance_edges=True)
    keys = ["fields/swdown", "state/w", "fields/uh_max", "fields/hail_max"]
    home = {key: np.zeros(5) for key in keys}
    tile = {key: np.full(5, i + 1., dtype=float) for i, key in enumerate(keys)}
    tile[keys[-1]] = tile[keys[-2]]
    group, events = overlap.duplex_resources(home, specs, Event, tile_inv=tile)
    assert group[keys[-1]] == group[keys[-2]]
    assert len(events) == pair.ntiles
    # Include empty bins. Each must release its own event exactly as the
    # driver does when gather and scatter use different subsets.
    parts = [None] * 17
    for key in keys[:-1]:
        parts[group[key]] = Copy(key)
    before = {k: v.copy() for k, v in tile.items()}
    after = {k: -v for k, v in tile.items()}
    outgoing, incoming = Stream(), Stream()
    overlap.issue_parts(parts, tile, home, outgoing, signal=events[0])
    overlap.issue_parts(parts, after, tile, incoming, wait=events[0])
    incoming.drain()
    outgoing.drain()
    assert all(ev.done for ev in events[0])
    assert incoming.waits == [events[0][q] for q, part in enumerate(parts) if part]
    for key in keys[:-1]:
        np.testing.assert_array_equal(home[key], before[key])
        np.testing.assert_array_equal(tile[key], after[key])

    # Tie the ordering witness to the real driver, including the alias guard.
    import inspect
    code = inspect.getsource(driver.TiledRun.__init__)
    assert "signal=ev_released[itile]" in code and "wait=ev_released[prev]" in code
    assert "_overlap.spans_compatible(_cand_spans)" in code
