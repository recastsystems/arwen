"""Processor checks for stage preparation across split RK3 boundaries."""
import ast
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from threading import local
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import numpy as np
import pytest

from tilestream.stage_exchange import StageExchange, stage_arrays


ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "gpuwm" / "core"
DYCORE = ast.parse((CORE / "dycore.py").read_text(encoding="utf-8"))


@pytest.fixture
def dy():
    # The reduced checkout omits the device imports of dycore. Run its
    # actual context manager and dispatch functions in isolation.
    names = {"stage_boundaries", "_stage_exchange_after", "_stage_boundary"}
    nodes = [node for node in DYCORE.body if getattr(node, "name", None) in names]
    scope = {"_STAGE_BOUNDARY": local()}
    exec(compile(ast.Module(nodes, []), "dycore.py", "exec"), scope)
    return NS(**scope)


def test_plain_callback_and_context_restore(dy):
    def callback(state, istage):
        pass

    assert not dy._stage_exchange_after(0)
    with dy.stage_boundaries(callback):
        assert dy._stage_exchange_after(0)
        assert dy._stage_exchange_after(1)
        with dy.stage_boundaries(None):
            assert not dy._stage_exchange_after(1)
        assert dy._stage_exchange_after(1)
    assert not dy._stage_exchange_after(1)


@pytest.mark.parametrize("skip_first", [True, False])
def test_rank_hook_uses_reset_decision_and_calls_both_boundaries(dy, skip_first):
    ranks = (ROOT / "tilestream" / "ranks.py").read_text(encoding="utf-8")
    assert "with dycore.stage_boundaries(self._stage.for_rank(rank)):" in ranks
    stage = StageExchange.__new__(StageExchange)
    stage.skip_first = skip_first
    stage.exchange = Mock()
    with dy.stage_boundaries(stage.for_rank(2)):
        assert dy._stage_exchange_after(0) is (not skip_first)
        assert dy._stage_exchange_after(1) is True
        stage.exchange.assert_not_called()
        dy._stage_boundary(None, 0)
        dy._stage_boundary(None, 1)
    assert stage.exchange.call_args_list == [call(2, 0), call(2, 1)]


@pytest.mark.parametrize("exchanges,expected", [
    (None, [True, True, False]),
    ((False, True), [True, False, False]),
    ((True, True), [False, False, False]),
])
def test_finish_next_and_preparation_flag(dy, exchanges, expected):
    # Execute both arms of the real finish branch with host launchers.
    branch, = (node for node in ast.walk(DYCORE) if isinstance(node, ast.If)
               and ast.unparse(node.body[0]) == "stage_rhs.finish_next()")
    finish = compile(ast.Module([branch], []), "dycore.py", "exec")
    hook = None if exchanges is None else NS(exchanges_after=exchanges.__getitem__)
    separate = [Mock() for _ in range(3)]
    joined = Mock()
    scope = dict(stages=range(3), stage_rhs=NS(finish_next=joined),
                 small_step_finishes=separate, fused_sumflux=True, refreshed=False,
                 dfi_diagnostics=None, _stage_exchange_after=dy._stage_exchange_after)
    with dy.stage_boundaries(hook):
        for i, prepped in enumerate(expected):
            scope["istage"] = i
            exec(finish, scope)
            assert scope["next_stage_prepped"] is prepped
            assert separate[i].called is not prepped
            assert joined.called is prepped
            joined.reset_mock()


def test_no_step_wide_hook_veto():
    for node in DYCORE.body:
        if getattr(node, "name", None) in ("_native_column_physics", "step"):
            assert "_STAGE_BOUNDARY" not in ast.unparse(node)
    assert "_STAGE_BOUNDARY" not in (CORE / "rk_stage_fused.py").read_text(encoding="utf-8")


@pytest.fixture
def pack(monkeypatch, dy):
    # Load the scalar launch logic without importing the device runtime.
    monkeypatch.setitem(sys.modules, "gpuwm.core", NS(
        dycore=dy, arwen_plus=NS(full_mixing_main=lambda cfg: False)))
    monkeypatch.setitem(sys.modules, "gpuwm.core.state", NS(DTYPE=np.float32))
    monkeypatch.setitem(sys.modules, "gpuwm.core.settled", NS(by_card=lambda: lambda function: function))
    monkeypatch.setitem(sys.modules, "gpuwm.core.advection", NS(vertical_orders=lambda cfg: (3, 3)))
    monkeypatch.setitem(sys.modules, "gpuwm.core.moist", NS(moist_species=lambda s: ("qv", "qh")))
    spec = spec_from_file_location("scalar_pack", CORE / "scalar_pack.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("exchanges,collects", [
    (None, True), ((False, True), True), ((True, True), False)])
def test_activity_is_not_collected_across_an_exchange(dy, exchanges, collects):
    # RK2 follows the words RK1 wrote for its own output.
    line, = (node for node in ast.walk(DYCORE) if isinstance(node, ast.Assign)
             and ast.unparse(node.targets[0]) == "collect")
    scope = dict(can_roll=True, cfg=NS(mp_physics=18), state=NS(),
                 scalar_pack=NS(activity_enabled=lambda state: True),
                 _stage_exchange_after=dy._stage_exchange_after)
    hook = None if exchanges is None else NS(exchanges_after=exchanges.__getitem__)
    with dy.stage_boundaries(hook):
        exec(compile(ast.Module([line], []), "dycore.py", "exec"), scope)
    assert scope["collect"] is collects


def test_split_rolling_excludes_stage_occupancy(dy, pack):
    pack._USE_STAGE_OCCUPANCY = True
    with dy.stage_boundaries(lambda state, istage: None):
        assert pack.rolling_sources(None, None, None, 1) is None


def test_exchange_resolves_exposed_species_and_fixed_hail_pointer(dy, pack):
    state = NS(qv=np.array(1), qv0=np.array(2), qh=np.array(1), qh0=np.array(2),
               p=NS(shape=(49, 100, 100)), has_msf=True, _tile_buffer=True,
               rdnw=None, fnm=None, fnp=None, c1h=None, c2h=None, msft=None)
    cfg = NS(mp_physics=18, spec_zone=1, dx=1, dy=1)
    rows = [("qv", state.qv, state.qv0), ("qh", state.qh, state.qh0)]
    plan = pack._RollingSources({"qv": object(), "qh": object()}, rows, 1)
    pack._species = lambda s, c: [(name, True, 1) for name, *_ in rows]
    pack._lateral = lambda *args: ({}, (0, 0), ())
    pack._dense_enabled = lambda: True
    pack._storm_stage_columns = lambda *args: None
    pack._ptr = id
    pack._by_value = lambda *columns: columns
    pack._kernel = Mock()

    def advance(i):
        pack.advance(state, cfg, None, None, None, None, None, 1, first=i == 0,
                     final=i == 2, physics_tendencies=None, fixed_tendencies=plan,
                     export=False, ordered=True)

    # A record of RK2's own output must not steer the sweep after the exchange.
    plan.sweep_ready, plan.phase, plan.owner = True, 2, (None, None)
    pack._OCC = NS(get=lambda state: plan.owner)
    with dy.stage_boundaries(lambda state, istage: None):
        advance(0)
        first = stage_arrays(state)
        advance(1)
        assert pack._kernel.call_args.kwargs == dict(dense=True, window=False, ring_rate=False)
        middle = stage_arrays(state)
        assert middle["state/qv"] is state.qv0
        assert middle["state/qh"] is first["state/qh"]
        assert state.qh == 2
        advance(2)
        # The final launch reads the exchanged arrays and the folded
        # donor, and writes hail through its separate saved buffer.
        arguments = pack._kernel.return_value.call_args.args[2]
        live, donor, *_, out, scale, flags = arguments[0]
        assert live == [id(middle["state/qv"]), id(middle["state/qh"])]
        assert donor == [id(plan["qv"]), id(plan["qh"])]
        assert out == [id(first["state/qv"]), id(state.qh0)]
        assert state.qv is first["state/qv"]
        assert state.qh is first["state/qh"]
