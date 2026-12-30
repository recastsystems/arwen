"""A nest that follows a storm holds the same numbers in tiles as whole: after a move, before any step, and after the steps behind it."""
import gc
from types import SimpleNamespace

import numpy as np
import pytest

CASES = {"one window": (1, 0, False), "two windows": (2, 0, False), "fields at home on the card": (1, 2, False),
         "two windows, all at home": (2, 1, False), "its parent in main memory": (1, 0, True)}


def _hills(grid, dc):
    """Ground that a parent and its nest see differently, with a coast."""
    lat, lon = (np.asarray(value) for value in grid.latlon_mass())
    shape = (dc.run.ny, dc.run.nx)
    height = 400.0 + 350.0 * np.sin(900.0 * lat) * np.cos(700.0 * lon) + (120.0 if dc.grid_id == 2 else 0.0)
    water = np.sin(500.0 * lat + 300.0 * lon) > 0.7
    return {"HGT_M": np.where(water, 0.0, height), "LANDMASK": np.where(water, 0.0, 1.0),
            "LU_INDEX": np.where(water, 17, 10).astype(np.int32), "SCT_DOM": np.where(water, 14, 6).astype(np.int32),
            "GREENFRAC": np.full((12,) + shape, 0.5), "LAI12M": np.full((12,) + shape, 2.0),
            "TMN": np.full(shape, 285.0), "SNOALB": np.full(shape, 0.5)}


def _moved(monkeypatch, tiles):
    """Every array of the nest after its move, and after two steps of its parent; ``tiles`` is None for the whole nest."""
    import cupy as cp
    from test_nest_window_gpu import _real_window_case
    from gpuwm.core.model import execute_experiment
    from gpuwm.core.nest_relocation import relocate_child
    from gpuwm.core.streamed_relocation import StreamedChildReconstruction
    from gpuwm.core.streaming import prime_lazy_carriers, streamed_store_inventory
    from gpuwm.runtime import PreparedTreeRelocationChildPreparer
    from tilestream import driver, test_nest_executor as executor, test_streamed_child

    monkeypatch.setattr(executor, "PARENT_DT", 6.0)
    initialize, moved, parent, model = _real_window_case(monkeypatch, size=72, return_model=True, statics=_hills)
    child = model.node(2)
    old = initialize(child.cfg, parent)
    child.state, child.grid = old.state, old.grid
    # The parent's ground differs from cell to cell, so a mean over it ends between two numbers now and then.
    rng = np.random.default_rng(5)
    for name in ("tsk", "tslb", "smois", "sh2o", "canwat"):
        value = parent.state.physics.fields[name]
        value += cp.asarray(0.01 * rng.random(value.shape), dtype=value.dtype)
    model._prepared_by_grid_id = {1: SimpleNamespace(static_fields=_hills(parent.grid, parent.cfg)),
                                  2: SimpleNamespace(static_fields=old.static_fields)}
    preparer = PreparedTreeRelocationChildPreparer(exp=executor.experiment(parent.cfg.run, child.cfg.run, steps=2), model=model)
    monkeypatch.setattr(preparer, "_landuse_attrs", lambda *_: {
        "MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "ISWATER": 17, "ISLAKE": 21, "ISICE": 15}, raising=False)
    preparer._rebuild_driver(old, child.cfg, parent, {})
    prime_lazy_carriers(child.state, child.cfg.run)
    steppers, reconstruction, take = {}, None, streamed_store_inventory()
    if tiles is not None:
        buffers, share, _ = tiles
        monkeypatch.setattr(test_streamed_child, "NBUFFERS", buffers)
        made = driver.TiledRun

        def at_home(store, *args, **kwargs):
            from tilestream import card_home
            names = [n for n, a in store.items() if getattr(a, "ndim", 0) >= 2 and n not in card_home.STAYS_IN_THE_STORE
                     and n not in (kwargs.get("global_keys") or ())]
            kwargs["card_home"] = (*names[::share], card_home.GEOGRAPHY)
            return made(store, *args, **kwargs)
        if share:
            monkeypatch.setattr(driver, "TiledRun", at_home)
        steppers = test_streamed_child.stream_child(model)
    stream = steppers.get(2)
    preparer.capture_outgoing(child)
    if stream is not None:
        reconstruction = StreamedChildReconstruction(
            stream, initializer=initialize, preparer=preparer, device_budget_bytes=256 * 1024 * 1024,
            host_budget_bytes=512 * 1024 * 1024, rows_per_slab=12)
    fields = parent.state.physics.fields
    kept = dict(fields)
    if tiles is not None and tiles[2]:   # as the move reads a parent that is in tiles itself
        fields.update({name: cp.asnumpy(value) for name, value in kept.items()})
    receipt = relocate_child(
        child, i_parent_start=moved.i_parent_start, j_parent_start=moved.j_parent_start, initializer=initialize,
        static_provenance=initialize.static_provenance, on_child_built=preparer, staging="host",
        reconstruction=reconstruction)
    preparer.after_move(child)
    fields.update(kept)
    assert receipt["parent_bitwise_unchanged"]

    def arrays():
        if stream is None:
            prime_lazy_carriers(child.state, child.cfg.run)
            return {key: cp.asnumpy(value) for key, value in take(child.state).items()}
        stream.read_store()
        return {key: np.array(value) for key, value in stream.store.items()}

    after_move = arrays()
    execute_experiment(model, steppers=steppers, relocation_runner=None, validate_state=True, pool_trim_per_period=False)
    after_steps = arrays()
    if stream is not None:
        # THE BREAKAGE: every move left 120 to 180 MiB of the nest before it in the room for its rebuilds.
        pool = stream._reconstruction_reservation.pool
        assert pool.used_bytes() > 0
        StreamedChildReconstruction(stream, initializer=initialize, preparer=preparer, device_budget_bytes=256 * 1024 * 1024,
                                    host_budget_bytes=512 * 1024 * 1024, rows_per_slab=12).release_outgoing(child)
        gc.collect()
        assert pool.used_bytes() < 2**20, f"{pool.used_bytes()} bytes of the old nest are still held"
    return after_move, after_steps


@pytest.fixture(scope="module")
def whole():
    with pytest.MonkeyPatch.context() as patch:
        numbers = _moved(patch, None)
    gc.collect()
    return numbers


@pytest.mark.gpu
@pytest.mark.parametrize("how", CASES)
def test_the_nest_in_tiles_is_the_whole_nest(monkeypatch, whole, how):
    tiled = _moved(monkeypatch, CASES[how])
    gc.collect()
    for when, want, got in zip(("after the move", "after two steps"), whole, tiled):
        assert set(got) == set(want), when
        off = {key: int((want[key] != got[key]).sum()) for key in want
               if want[key].tobytes() != got[key].tobytes()}
        assert not off, (when, off)


@pytest.mark.gpu
def test_the_ground_is_known_before_the_nest_is_built(monkeypatch):
    import cupy as cp
    from test_nest_window_gpu import _real_window_case
    initialize, moved, parent, _ = _real_window_case(monkeypatch, size=72, return_model=True, statics=_hills)
    known = initialize.prepare_footprint(moved, parent).terrain()
    built = cp.asnumpy(initialize(moved, parent).state.ht)
    assert known.dtype == built.dtype and known.tobytes() == built.tobytes()
