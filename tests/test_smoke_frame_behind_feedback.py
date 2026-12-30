"""The smoke rows of a parent in tiles follow the feedback of its nest.

3 km with a 1 km nest and HRRR-Smoke: the nest's feedback changes the parent's smoke after the parent's step, and a
frame is written after both. A whole domain works the surface smoke, the optical depth and PM2.5 out at the frame; a
tile makes them at the end of its step, so the parent's file had them without the feedback, up to 1,400 ug/m3 away.
"""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import streaming


class _Domain:
    _fed_back = streaming.StreamedDomain._fed_back
    _chemistry_behind_feedback = streaming.StreamedDomain._chemistry_behind_feedback

    def __init__(self, *keys):
        self.keys = keys

    def _store_keys(self):
        return self.keys


@pytest.fixture
def made(monkeypatch):
    from tilestream import sfire_smoke

    calls = []
    monkeypatch.setattr(sfire_smoke, "refresh_history", calls.append)
    return calls


def _fed_back(domain, monkeypatch):
    """``domain`` after its nest's feedback, through the coupler's own transaction."""
    from gpuwm.core import nest, nest_operands, trajectory

    class Source:
        host_to_device_bytes = device_to_host_bytes = max_host_scratch_bytes = 0
        owner = None

        def __init__(self, _state):
            pass

        def array(self, _name):
            return np.zeros((2, 2, 2))

    monkeypatch.setattr(nest_operands, "NestWindowSource", Source)
    monkeypatch.setattr(trajectory, "feedback", lambda *_a: None)
    monkeypatch.setattr(nest, "_is_streamed", lambda state: getattr(state, "_streamed_domain", None) is not None)
    parent = SimpleNamespace(state=SimpleNamespace(_streamed_domain=domain))
    node = SimpleNamespace(parent=parent, state=SimpleNamespace(), clock=SimpleNamespace(ticks=3),
                           cfg=SimpleNamespace(run=SimpleNamespace(spec_zone=1), grid_id=2))
    coupler = SimpleNamespace(
        child_node=node, feedback=1, _prepared_feedback={"ticks": 3, "kinds": ("mu",)}, smooth_option=0,
        microphysics_reverse_transition=None, feedback_sync_bytes=0, feedback_host_scratch_bytes=0, feedback_count=0,
        registrations={}, _bind_geometry=lambda: None, _feedback_child_is_bounded=lambda: False,
        _restrict_windowed=lambda *_a, **_k: None, _feedback_scheme_surfaces=lambda *_a, **_k: None,
        _feedback_base_key=lambda: [], _wrf_base_fed_back=[],
        _feedback_registry_surface=lambda *_a, after_surface, after_physics, **_k: (after_surface(), after_physics()))
    nest.NestCoupler.feedback_commit(coupler, node)
    assert coupler.feedback_count == 1


def test_a_frame_behind_a_feedback_makes_the_smoke_rows_again_once(made, monkeypatch):
    domain = _Domain("theta", "diag/chem/PM2_5_DRY")
    domain._chemistry_behind_feedback()
    assert made.pop() is domain                      # the start's frame: the nests have fed back ahead of the store
    domain._chemistry_behind_feedback()
    assert not made                                  # no nest has written: the step's own rows stand
    _fed_back(domain, monkeypatch)
    domain._chemistry_behind_feedback()
    domain._chemistry_behind_feedback()
    assert made == [domain]
    _fed_back(domain, monkeypatch)
    domain._chemistry_behind_feedback()
    assert made == [domain, domain]


def test_a_domain_without_chemistry_makes_nothing(made, monkeypatch):
    domain = _Domain("theta", "diag/rainnc")
    _fed_back(domain, monkeypatch)
    domain._chemistry_behind_feedback()
    assert not made and not domain._fed_back


def test_both_kinds_of_frame_ask_for_it():
    import inspect

    for frame in (streaming.StreamedDomain.history_fields, streaming.StreamedDomain.history_frame):
        text = inspect.getsource(frame)
        assert text.index('complete_store("a history frame")') < text.index("_chemistry_behind_feedback()")


def test_the_rows_made_again_reach_the_store_wherever_it_keeps_them(monkeypatch):
    """The extinction and its column are arrays of the state, so the store has them under the state's own key."""
    import sys
    from types import ModuleType

    from gpuwm import chem_table
    from gpuwm.core import chem_history
    from tilestream import gather, sfire, sfire_smoke

    done = SimpleNamespace(synchronize=lambda: None)
    cupy = ModuleType("cupy")
    cupy.cuda = SimpleNamespace(get_current_stream=lambda: done)
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    table = chem_table.load_sets(("smoke",), ("rave-3km",))
    tile = SimpleNamespace(p=SimpleNamespace(device=nullcontext()), chem=SimpleNamespace(table=table),
                           chemdiag_extcof55=np.zeros(1), chemdiag_aod550=np.zeros(1))
    store = {key: np.zeros(1) for key in ("state/theta", "state/chemdiag_extcof55", "state/chemdiag_aod550",
                                          "diag/chem/PM2_5_DRY", "diag/chem/EXTCOF55")}
    written = []
    monkeypatch.setattr(sfire, "configure_tile", lambda *_a: None)
    monkeypatch.setattr(gather, "gather_tile", lambda *_a, **_k: None)
    monkeypatch.setattr(gather, "scatter_tile", lambda *_a, names, **_k: written.append(set(names)))
    monkeypatch.setattr(chem_history, "streaming_fields", lambda _tile: {})
    run = SimpleNamespace(tiles=[tile], specs=[0, 1], ranked=False, cfg=SimpleNamespace(nz=1), drain=lambda: None)
    sfire_smoke.refresh_history(SimpleNamespace(tiled_run=run, store=store, _geography=None, inventory_fn=None))
    assert written == [set(store) - {"state/theta"}] * 2


def test_a_buffer_takes_its_geography_again_after_the_rows_were_made(monkeypatch):
    """Six windows on two buffers: the sweep leaves the next step's first window in its buffer, the loop another one.

    The buffer's note still named the first window, so the first window's next step ran over the terrain of the fifth:
    3 km with a 1 km nest and HRRR-Smoke was up to 154 Pa away five minutes after its first frame.
    """
    import sys
    from types import ModuleType

    from gpuwm.core import chem_history
    from tilestream import driver, gather, sfire, sfire_smoke

    cupy = ModuleType("cupy")
    cupy.cuda = SimpleNamespace(get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setattr(sfire, "configure_tile", lambda *_a: None)
    monkeypatch.setattr(chem_history, "made_at_the_frame", lambda _tile: ())
    monkeypatch.setattr(chem_history, "streaming_fields", lambda _tile: {})
    monkeypatch.setattr(gather, "scatter_tile", lambda *_a, **_k: None)
    monkeypatch.setattr(gather, "gather_tile", lambda source, tile, spec, **_k: source == "geography"
                        and setattr(tile, "terrain_of", spec))
    run = driver.TiledRun.__new__(driver.TiledRun)
    vars(run).update(tiles=[SimpleNamespace(terrain_of=spec, p=SimpleNamespace(device=nullcontext())) for spec in (0, 5)],
                     specs=list(range(6)),
                     cfg=SimpleNamespace(nz=1), drain=lambda: None, _geography_of=[0, 5], _gathered_ahead=0, _card=None)
    sfire_smoke.refresh_history(SimpleNamespace(tiled_run=run, store={}, _geography="geography", inventory_fn=None))
    for tile, noted in zip(run.tiles, run._geography_of):
        assert noted is None or noted == tile.terrain_of
    assert run._gathered_ahead is None
