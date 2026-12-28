"""The writer's derivatives must see one exact sweep boundary."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.io.child_store_frame import copy_rows, freeze_frame


@pytest.mark.parametrize("snapshot", [True, False])
def test_worker_derives_only_from_owned_rows(monkeypatch, snapshot):
    from tilestream import output

    monkeypatch.setenv("GPUWM_ASYNC_HOST_HISTORY", "1")
    shape = (5, 7, 9)
    cfg = SimpleNamespace(nz=5, ny=7, nx=9, use_theta_m=1)
    setup = SimpleNamespace(output_statics=lambda *args: {},
                            thb=np.full(shape, 300.0, 'f'),
                            pb=np.full(shape, 90000.0, 'f'),
                            phb=np.zeros(6, 'f'))
    fields = {
        "T": None, "P": None, "THM": None, "U": "state/u",
        "HAIL_MAX2D": "scratch/hail", "QVAPOR": "state/qv"}
    plan = output.FramePlan(
        order=tuple(fields),
        source={k: output.SOURCE_CARRIER if v else output.SOURCE_DERIVED
                for k, v in fields.items()},
        origin=fields, shape={k: shape for k in fields},
        dtype={k: np.dtype('f') for k in fields})
    store = {k: np.full(shape, v, 'f') for k, v in (
        ("state/u", 1), ("state/qv", .01), ("state/p", 80000),
        ("state/thp", -1), ("scratch/hail", 17))}
    if snapshot:
        store["scratch/wrf_history_t"] = np.full(shape, -5, 'f')
    radar = np.full(shape, 22, 'f')
    owner = SimpleNamespace(physics=SimpleNamespace(_swdd_from_scheme=False))

    def measured(template, store, cfg, **kwargs):
        assert template.physics._swdd_from_scheme
        assert set(kwargs["extra_available"]) == set(store)
        return plan

    def drain():
        store["state/u"].fill(14)

    monkeypatch.setattr(output, "store_frame_plan", measured)
    stepper = SimpleNamespace(template=owner, store=store,
                              output_setup=lambda: setup, _live_solar_split=lambda: True,
                              _run=SimpleNamespace(drain=drain))
    produce = freeze_frame(stepper, cfg, radar, np.empty(65536, 'u1'))
    assert not owner.physics._swdd_from_scheme
    expected = output.StoreFrame(plan, store, setup, cfg).fields()
    if snapshot:
        expected["T"] = store["scratch/wrf_history_t"]
    expected["REFL_10CM"] = radar
    expected = {k: a.copy() for k, a in expected.items()}
    radar.fill(-9)
    for v in store.values():
        v.fill(-9)
    actual = produce()
    assert tuple(actual) == tuple(expected)
    for k, arr in expected.items():
        assert actual[k].tobytes() == arr.tobytes(), k


def test_no_partial_snapshot_on_capacity_or_layout_failure():
    dst = np.empty(64, "u1")
    fields = {"u": np.arange(64, dtype='f'), "v": np.ones(1, 'f')}
    assert copy_rows(fields, dst) is None
    assert copy_rows({"obj": object()}, dst) is None
    arr = np.arange(20, dtype='i')[::2]
    copy = copy_rows({"a": arr}, dst)
    assert copy["a"].flags.c_contiguous
    assert copy["a"].tobytes() == arr.tobytes()


def test_freeze_one_history_plane_does_not_allocate_the_whole_stack(monkeypatch):
    from tilestream import output

    monkeypatch.setenv("GPUWM_ASYNC_HOST_HISTORY", "1")
    cfg = SimpleNamespace(nz=3, ny=10, nx=12, use_theta_m=1)
    setup = SimpleNamespace(output_statics=lambda *args: {},
                            thb=np.zeros(3, 'f'), pb=np.zeros(3, 'f'),
                            phb=np.zeros(4, 'f'))
    plan = output.FramePlan(order=("GLW",), source={"GLW": output.SOURCE_CARRIER},
                            origin={"GLW": "stack"}, row={"GLW": 73},
                            shape={"GLW": (10, 12)}, dtype={"GLW": np.dtype('f')})
    stack = np.arange(96 * 120, dtype='f').reshape(96, 10, 12)
    store = {"stack": stack}
    monkeypatch.setattr(output, "store_frame_plan", lambda *a, **kw: plan)
    stepper = SimpleNamespace(store=store, template=None, _run=None,
                              output_setup=lambda: setup, _live_solar_split=lambda: None)
    expected = stack[73].tobytes()
    produce = freeze_frame(stepper, cfg, None, np.empty(480, 'u1'))
    stack.fill(-50)
    assert produce()["GLW"].tobytes() == expected


def test_only_selected_rows_take_space_and_full_order_survives(monkeypatch):
    from tilestream import output
    from gpuwm.io.history_selection import HistorySelection

    monkeypatch.setenv("GPUWM_ASYNC_HOST_HISTORY", "1")
    setup = SimpleNamespace(output_statics=lambda *args: {},
                            thb=np.zeros(3, 'f'), pb=np.zeros(3, 'f'),
                            phb=np.zeros(4, 'f'))
    cfg = SimpleNamespace(nz=3, ny=10, nx=12, use_theta_m=0)
    order = ("TSQ", "T2", "QSQ")
    plan = output.FramePlan(order=order, source={k: output.SOURCE_CARRIER for k in order},
                            origin={k: k for k in order}, dtype={k: np.dtype('f') for k in order},
                            shape={k: (10, 12) for k in order})
    fields = {k: np.ones((10, 12), 'f') for k in order}
    monkeypatch.setattr(output, "store_frame_plan", lambda *a, **kw: plan)
    stepper = SimpleNamespace(store=fields, template=None, _run=None,
                              output_setup=lambda: setup, _live_solar_split=lambda: None)
    selection = HistorySelection(preset="standard")
    frozen = freeze_frame(stepper, cfg, None, np.empty(480, 'u1'), selection)
    assert frozen.produced == order
    assert list(frozen()) == ["T2"]
    assert selection.wrfout_attrs(frozen.produced)["GPUWM_HISTORY_DROPPED"] == "TSQ,QSQ"
