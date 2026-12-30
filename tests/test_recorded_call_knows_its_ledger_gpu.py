"""A recorded call is not replayed for a health ledger it was not recorded with (needs a card).

THE BREAKAGE THIS PREVENTS: every leg of a run with nests that are born and end has a new ledger.  A recording knew its
ledger by its address, and the new one could get the address of the old one, on the computer and on the card.  The
recording then ran for a ledger that did not have its sites: ``KeyError: 'mynn-mass-flux'`` right after a nest had ended
(30 Dec 2026).
"""
import gc

import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


def _refuse(flags):
    raise FloatingPointError(f"the scheme refused the state: {flags:#x}")


def _leg(graph, status, steps):
    """One leg: a ledger of its own, ``steps`` steps of one recorded call, read as the executor reads it."""
    from gpuwm.core import health_ledger

    ledger = health_ledger.HealthLedger(label="a leg")
    known_by = id(ledger), int(ledger.slots.data.ptr)
    how = []
    with health_ledger.deferring(ledger):
        for _ in range(steps):
            how.append(graph.run("the same fields", lambda: ledger.record("a scheme", status, _refuse)))
            ledger.poll()
    ledger.drain()
    return known_by, how


def test_the_next_leg_records_its_own():
    import cupy as cp
    from gpuwm.core import physics_graph

    if not physics_graph.graphs_allowed():
        pytest.skip("recorded calls are switched off")
    graph, status, legs = physics_graph.StepGraph("a test call"), cp.zeros(1, dtype=cp.uint32), []
    again = lambda: len({known_by for known_by, _ in legs}) < len(legs)
    while len(legs) < 6 or (not again() and len(legs) < 40):
        legs.append(_leg(graph, status, 4))
        gc.collect()
    assert [how for _, how in legs] == [["warm", "captured", "replayed", "replayed"]] * len(legs)
    if not again():
        pytest.skip("no address came again in 40 legs, so this run could not have shown the fault")


def test_a_mark_of_the_next_leg_is_read():
    import cupy as cp
    from gpuwm.core import physics_graph

    if not physics_graph.graphs_allowed():
        pytest.skip("recorded calls are switched off")
    graph, status = physics_graph.StepGraph("a test call"), cp.zeros(1, dtype=cp.uint32)
    _leg(graph, status, 4)
    gc.collect()
    status[0] = 4
    with pytest.raises(FloatingPointError, match="the scheme refused the state: 0x4"):
        _leg(graph, status, 4)


def test_a_field_that_lies_elsewhere_is_not_read_where_it_lay(monkeypatch):
    """The aerosol-aware Thompson call names every array it was recorded with, also the surface emission."""
    import cupy as cp
    from gpuwm.core import microphysics_aerosol, physics_graph
    from test_regional_fast_physics_gpu import _fast, _mp28_call, _mp28_state_and_cfg

    graph = microphysics_aerosol._MP28_GRAPH

    def words(replayed):
        _fast(monkeypatch, GPUWM_THOMPSON_F32="1", GPUWM_PHYSICS_CUDA_GRAPH="1" if replayed else "0")
        graph.clear()
        before = graph.captures, graph.replays
        state, cfg = _mp28_state_and_cfg()
        for _ in range(4):
            _mp28_call(state, cfg, 18.0, False)
        state.nwfa2d, gone = cp.full_like(state.nwfa2d, 3.0e6), state.nwfa2d
        gone[...] = 7.0e7                                  # what another domain has there by now
        for _ in range(4):
            _mp28_call(state, cfg, 18.0, False)
        cp.cuda.Device().synchronize()
        if replayed:
            assert graph.replays > before[1], graph.last_refusal
        return {name: cp.asnumpy(getattr(state, name)).tobytes()
                for name in ("thp", "qv", "qc", "qr", "qi", "qs", "qg", "nc", "nr", "ni", "nwfa", "nifa")}

    eager, recorded = words(False), words(True)
    assert [name for name in eager if eager[name] != recorded[name]] == []


def test_the_slot_count_of_a_module_is_its_own():
    import cupy as cp
    from gpuwm.core import g3

    class Module:
        def __init__(self, count):
            self.count = count

        def get_function(self, name):
            return lambda grid, block, args: args[0].fill(self.count)

    counts = [(g3.g3_slot_count(module), module.count) for module in map(Module, range(1, 40))]
    cp.cuda.Device().synchronize()
    assert [found for found, _ in counts] == [count for _, count in counts]


def test_a_moved_nest_is_not_given_the_latitudes_of_its_old_place(monkeypatch):
    """The recorded Noah-MP call: same ledger, same fields, another place (a nest that moves keeps its leg's ledger)."""
    import cupy as cp
    import numpy as np
    from gpuwm.core import health_ledger, noahmp_runtime
    from gpuwm.core.dycore import step
    from tilestream import step_record, suite_gate

    monkeypatch.setattr(suite_gate, "NX", 48)
    monkeypatch.setattr(suite_gate, "NY", 40)

    def words(replayed):
        monkeypatch.setenv("GPUWM_NOAHMP_CUDA_GRAPH", "1" if replayed else "0")
        cfg = suite_gate.suite_config("land4")
        state = step_record.mixed_state(cfg, suite_gate.STARTS.get("land4", {}).get("day"))
        ledger = health_ledger.HealthLedger(label="a leg")
        with health_ledger.deferring(ledger):
            for n in range(12):
                if n == 6:
                    old = state.physics.noahmp_geometry
                    new = noahmp_runtime.NoahmpSolarGeometry(
                        start_time=old.start_time, latitude_deg=-np.abs(old.latitude_deg),
                        longitude_deg=old.longitude_deg, generation=old.solar_generation)
                    for latitude in old.__dict__.get("_device_latitude_cache", {}).values():
                        latitude[...] = 1.0                # what another array has there by now
                    state.physics.noahmp_geometry = new
                    del old
                step(state, cfg)
            cp.cuda.Device().synchronize()
        ledger.drain()
        fields = state.physics.fields
        return {name: cp.asnumpy(value).tobytes() for name, value in sorted(fields.items())
                if isinstance(value, cp.ndarray)}

    eager, recorded = words(False), words(True)
    assert [name for name in eager if eager[name] != recorded.get(name)] == []
