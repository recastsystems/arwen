"""The convective rain a species is lifted by, after its nest has moved and after the hourly emptying of RAINC."""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu


def _state(rain, **marks):
    state = SimpleNamespace(existing_scratch=lambda name: rain if name == "cu_rainc" else None)
    for name, value in marks.items():
        setattr(state, "chemdiag_convective_rain_" + name, value)
    return state


def test_rain_the_parent_handed_over_is_not_rain_that_fell():
    """New ground starts its window at the parent's total; kept ground keeps its marks word for word."""
    from gpuwm.core.chem_convective import follow_moved_rain

    rain = np.array([[3.3, 7.1, 38.0]], np.float32)       # kept, the old outer row, new ground
    start = np.array([[2.7, 0.2, 0.0]], np.float32)
    previous = np.array([[3.3, 0.4, 0.0]], np.float32)
    kept = start[0, 0].tobytes()
    assert follow_moved_rain(_state(rain, start=start, previous=previous))
    assert start[0, 0].tobytes() == kept
    assert previous.tobytes() == rain.tobytes()           # nothing fell since the last step
    np.testing.assert_allclose(rain - start, [[0.6, 0.2, 0.0]], atol=1e-6)      # and the window holds what fell in it


def test_an_emptied_bucket_put_back_by_a_move_is_not_rain_that_fell():
    from gpuwm.core.chem_convective import follow_moved_rain

    rain, start, previous = (np.array([[value]], np.float32) for value in (104.5, 3.5, 4.5))
    assert follow_moved_rain(_state(rain, start=start, previous=previous))
    assert float(previous[0, 0]) == 104.5 and float(start[0, 0]) == 103.5


def test_the_hourly_emptying_is_not_rain_that_did_not_fall(monkeypatch):
    """``bucket_mm`` takes 100 mm off RAINC inside an open window: the window keeps the rain that fell in it."""
    import gpuwm.core.kernels as kernels
    from gpuwm.core.misc_buckets import COUNTERS, update

    rain = np.array([[100.75, 40.3]], np.float32)
    start, previous = np.array([[98.5, 38.1]], np.float32), np.array([[100.5, 40.1]], np.float32)
    dry = [mark[0, 1].tobytes() for mark in (start, previous)]
    scratch = {name: np.zeros((1, 2), np.int32) for name in COUNTERS} | {
        "output_zero": np.zeros((1, 2), np.float32), "bucket_epoch": np.zeros(2, np.float32), "cu_rainc": rain}
    state = _state(rain, start=start, previous=previous)
    state.existing_scratch, state.elapsed_seconds = scratch.get, 3600.0
    state.physics = SimpleNamespace(rainc=rain, microphysics=None, fields={})

    def empty(_grid, _block, arguments):
        full = arguments[0] > 100.0
        arguments[0][full] -= np.float32(100.0)

    monkeypatch.setattr(kernels, "get_kernel", lambda *_: empty)
    update(state, SimpleNamespace(bucket_mm=100.0, bucket_j=-1.0, nx=2, ny=1))
    assert rain[0, 0] == 0.75 and rain[0, 0] - start[0, 0] == 2.25 and rain[0, 0] - previous[0, 0] == 0.25
    assert [mark[0, 1].tobytes() for mark in (start, previous)] == dry      # a cell that was not emptied: word for word


def test_a_run_without_the_window_is_left_alone():
    from gpuwm.core.chem_convective import follow_moved_rain

    rain = np.ones((1, 1), np.float32)
    assert not follow_moved_rain(_state(rain))
    assert not follow_moved_rain(_state(None, start=rain, previous=rain))


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("staging", ["host", "device"])
def test_gpu_a_moved_nest_lifts_no_species_by_its_parents_rain(staging):
    """The move itself, then the rate the next step reads: none on new ground, none where no rain fell."""
    import cupy as cp
    from gpuwm.core.chem_convective import ALLOCATES
    from gpuwm.core.kernels import get_kernel
    from gpuwm.core.nest_relocation import relocate_child
    from test_chem_nest_lifecycle import _tree

    _, model = _tree(sets="tracer_test", run_overrides={"cu_physics": 1, "sf_sfclay_physics": 1, "bl_pbl_physics": 1})
    child = model.node(2)
    ny, nx = child.state.p.shape[-2:]
    names = [row.name for row in ALLOCATES if row.name != "convective_work"]
    assert all(getattr(child.state, "chemdiag_" + name, None) is not None for name in names)
    own = cp.arange(ny * nx, dtype=cp.float32).reshape(ny, nx) / 16
    child.state.scratch((ny, nx), "cu_rainc")[...] = own
    child.state.chemdiag_convective_rain_start[...] = own - 1
    child.state.chemdiag_convective_rain_previous[...] = own

    def hand_over(initialized, _dc, _parent):
        rain = initialized.state.scratch((ny, nx), "cu_rainc")
        rain[...] = 38.0                       # the parent's total on new ground
        rain[:, :-3] = own[:, 3:]

    relocate_child(child, i_parent_start=5, j_parent_start=4, staging=staging, on_child_built=hand_over)
    state = child.state
    rain, rate = state.existing_scratch("cu_rainc"), state.chemdiag_convective_rain_rate
    arrays = (rain, state.chemdiag_convective_rain_start, state.chemdiag_convective_rain_previous, rate,
              state.chemdiag_convective_rain_seconds)
    assert float(cp.abs(rain - state.chemdiag_convective_rain_previous).max()) == 0.0
    kernel = get_kernel("chem_convective", "chem_convective_rain")
    for first, close in ((1, 0), (0, 1)):
        kernel(((rain.size + 127) // 128,), (128,),
               (*arrays, np.float32(3.0), np.int32(0), np.int32(first), np.int32(close), np.int32(rain.size)))
        assert not cp.any(rate[:, -3:])        # no rain fell on the new ground
        if close:
            assert float(rate[:, :-3].min()) > 0        # what fell in the open window is still in it


@pytest.mark.gpu
@requires_gpu
def test_gpu_the_window_an_emptying_falls_in_keeps_its_rain():
    """The two kernels in the order of a step at the full hour, with and without ``bucket_mm``."""
    import cupy as cp
    from gpuwm.core.kernels import get_kernel
    from gpuwm.core.misc_buckets import COUNTERS, update

    rates = []
    for bucket in (-1.0, 100.0):
        rain, start, previous, rate, seconds = (cp.asarray([[a, b]], cp.float32) for a, b in (
            (100.5, 40.5), (98.5, 38.5), (100.5, 40.5), (0.0, 0.0), (1794.0, 1794.0)))
        scratch = {name: cp.zeros((1, 2), cp.int32) for name in COUNTERS} | {
            "output_zero": cp.zeros((1, 2), cp.float32), "bucket_epoch": cp.zeros(2, cp.float32), "cu_rainc": rain}
        state = _state(rain, start=start, previous=previous)
        state.existing_scratch, state.elapsed_seconds = scratch.get, 3600.0
        state.physics = SimpleNamespace(rainc=rain, microphysics=None, fields={})
        update(state, SimpleNamespace(bucket_mm=bucket, bucket_j=-1.0, nx=2, ny=1))
        assert float(rain[0, 0]) == (0.5 if bucket > 0 else 100.5)
        rain += 0.25
        get_kernel("chem_convective", "chem_convective_rain")(
            (1,), (128,), (rain, start, previous, rate, seconds, np.float32(6.0), np.int32(0), np.int32(0),
                           np.int32(1), np.int32(2)))
        rates.append(cp.asnumpy(rate))
    assert rates[0].min() > 0 and rates[0].tobytes() == rates[1].tobytes()
