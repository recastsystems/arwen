"""A triggered child must read the live parent, including its land state."""

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm.core import streaming
from gpuwm.ensemble.state_sha import live_state_sha256
from gpuwm.ingest.nest_spawn_init import spawn_child_from_parent, spawn_land_state_from_parent


def _land(child, parent):
    return spawn_land_state_from_parent(
        child, parent, names=("tsk", "smois"),
        static_fields={"LU_INDEX": np.ones((child.run.ny, child.run.nx))},
        parent_static_fields={"LU_INDEX": np.ones((parent.cfg.run.ny, parent.cfg.run.nx))},
        landuse_attrs={"ISWATER": 16, "ISICE": 24, "ISLAKE": 21})["fields"]


def _compare_spawn(child, parent, *, xp, inventory, geography):
    state = parent.state
    # One reduction for both births: the live parent would be hashed on the card, the drained store on the host.
    options = dict(state_digest=live_state_sha256, **(dict(array_module=np) if xp is np else {}))
    expected = spawn_child_from_parent(child, parent, **options)
    land = _land(child, parent)
    copy = np.copy if xp is np else xp.asnumpy
    current = {key: copy(value) for key, value in inventory.items()}
    static = {key: copy(value) for key, value in geography.items()}

    # The attached arrays are stale. Even the host mirror holds the
    # previous sweep until the owner is asked to land pending scatters.
    old = {key: value for key, value in current.items()}
    for key in ("state/u", "state/qv", "fields/tsk", "fields/smois"):
        inventory[key].fill(0)
        old[key] = np.zeros_like(current[key])
    drained = []

    def read_store():
        old.update(current)
        drained.append(True)
        return old

    state._streamed_domain = SimpleNamespace(
        template=None, read_store=read_store, _geography=static, scalars={})
    result_land = {}

    def prepare(initialized, child_dc, donor):
        result_land.update(_land(child_dc, donor))

    actual = spawn_child_from_parent(child, parent, on_child_built=prepare, **options)
    assert drained
    assert parent.state is state
    assert actual["parent_bitwise_unchanged"]
    assert actual["parent_state_sha256_before"] == expected["parent_state_sha256_before"]
    assert actual["child_state_sha256"] == expected["child_state_sha256"]
    for name in ("tsk", "smois"):
        assert result_land[name].tobytes() == land[name].tobytes()
    assert not copy(state.u).any()  # No full parent refresh.


def test_trigger_reads_pending_parent_store_for_weather_and_land(monkeypatch):
    from test_nest_spawn_init import _experiment, _live_parent
    from gpuwm.state_serialization_contract import STATE_SETUP_ARRAYS, STATE_DERIVED_SETUP_ARRAYS
    from tilestream import driver

    exp = _experiment()
    view, _ = _live_parent(exp)
    state = view.state
    parent = SimpleNamespace(cfg=view.cfg, grid=view.grid, state=state)
    area = (view.cfg.run.ny, view.cfg.run.nx)
    state.physics = SimpleNamespace(fields={
        "tsk": np.full(area, 290., np.float32),
        "smois": np.full((4,) + area, .28, np.float32)})
    # Build the inventories without importing CUDA on a CPU-only host.
    setup = STATE_SETUP_ARRAYS + STATE_DERIVED_SETUP_ARRAYS
    inventory = {"state/" + name: value for name, value in vars(state).items()
                 if isinstance(value, np.ndarray) and value.ndim >= 2 and name not in setup}
    inventory.update({"fields/" + k: v for k, v in state.physics.fields.items()})
    geography = {"setup/" + name: value for name, value in vars(state).items()
                 if isinstance(value, np.ndarray) and value.ndim >= 2 and name in setup}
    monkeypatch.setattr(streaming, "streamed_store_inventory", lambda: lambda _: inventory)
    monkeypatch.setattr(driver, "geography_inventory", lambda _: geography)
    _compare_spawn(exp.domains[1], parent, xp=np,
                   inventory=inventory, geography=geography)


@pytest.mark.gpu
@requires_gpu
def test_cuda_trigger_matches_live_parent_for_weather_and_land(monkeypatch):
    import cupy as cp
    from test_nest_window_gpu import _real_window_case
    from tilestream.driver import geography_inventory

    _, child, parent = _real_window_case(monkeypatch)
    _compare_spawn(child, parent, xp=cp,
                   inventory=streaming.streamed_store_inventory()(parent.state),
                   geography=geography_inventory(parent.state))
