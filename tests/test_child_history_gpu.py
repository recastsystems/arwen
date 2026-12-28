"""An asynchronous offline frame is the original file even after the next reset."""
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import pytest
from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


def test_child_history_keeps_exact_file_and_producer_order(tmp_path):
    import cupy as cp
    from idealised_parent_fixture import _build_parent_state, _parent_run
    from gpuwm.core.physics import initialize_physics
    from gpuwm.io.child_history import ChildHistory
    from gpuwm.offline_child_run import _write_frame
    from gpuwm.static.lambert import LambertGrid
    from gpuwm.runtime import _global_wrf_attrs

    cfg = replace(_parent_run(), mp_physics=6, ra_lw_physics=0, ra_sw_physics=0,
                  bl_pbl_physics=0, sf_sfclay_physics=0, sf_surface_physics=0,
                  cu_physics=0)
    grid = LambertGrid(ref_lat=35, ref_lon=-97, truelat1=30, truelat2=60,
                       stand_lon=-97, dx=cfg.dx, dy=cfg.dy,
                       e_we=cfg.nx + 1, e_sn=cfg.ny + 1)
    lat, lon = grid.latlon_mass()
    stamp = datetime(2024, 1, 1)
    initial = SimpleNamespace(valid_time=stamp, fields={"XLAT": lat, "XLONG": lon})
    placement = SimpleNamespace(i_parent_start=1, j_parent_start=1, parent_grid_ratio=3)
    reference, result = tmp_path / "sync.nc", tmp_path / "async.nc"
    ready = []
    with cp.cuda.Stream(non_blocking=True), ChildHistory() as writer:
        state, coord = _build_parent_state(cfg)
        initialize_physics(state, cfg)
        attrs = _global_wrf_attrs(grid, stamp, domain=cfg, coord=coord)
        refl = cp.full_like(state.thp, 18.25)
        args = state, cfg, initial, stamp, attrs, placement
        _write_frame(reference, *args, refl_field=refl)
        _write_frame(result, *args, refl_field=refl, history=writer,
                     landed=lambda: ready.append(result.is_file()))
        state.u.fill(-1)
        state.thp.fill(-9)
        refl.fill(0)
    assert ready == [True]
    assert result.read_bytes() == reference.read_bytes()


def test_writer_reuses_pinned_memory_without_a_device_snapshot(tmp_path, monkeypatch):
    import numpy as np
    import cupy as cp
    from gpuwm.io.child_history import ChildHistory, HistoryFile
    from gpuwm.io.checkpoint_staging import StagedSnapshot
    monkeypatch.setenv("GPUWM_CHECKPOINT_PINNED", "1")
    staged = []
    original = StagedSnapshot.stage

    def track(stage, fields, copy):
        views = original(stage, fields, copy)
        assert stage.staged_arrays == 1
        assert stage.staged_bytes == fields["T2"].nbytes
        staged.append(views["T2"].ctypes.data)
        return views

    monkeypatch.setattr(StagedSnapshot, "stage", track)
    options = dict(nx=64, ny=65, nz=8, dx=3000., dy=3000.,
                   global_attrs={"START_DATE": "2024-01-01_00:00:00"})
    stamp = "2024-01-01_00:00:00"
    ready = []
    with cp.cuda.Stream(non_blocking=True), ChildHistory() as writer:
        for i in range(3):
            x = cp.arange(65 * 128, dtype=cp.float32).reshape(65, 128) + i
            a = cp.asarray(x[:, ::2])
            b = np.ones(a.shape, np.float32)
            frame = {"TSK": a, "PSFC": a, "T2": x[:, :64].copy(), "XLAT": b}
            reference = tmp_path / f"ref{i}"
            target = tmp_path / f"out{i}"
            HistoryFile(reference, stamp, options)(
                {k: cp.asnumpy(v) for k, v in frame.items()})
            writer.submit(frame, HistoryFile(target, stamp, options),
                          lambda: ready.append(target.is_file()))
            x.fill(-2)
            b.fill(-3)
            frame["T2"].fill(-4)
            writer.wait()
            assert len(staged) == i + 1
            assert staged[-1] == staged[0]
            assert reference.read_bytes() == target.read_bytes()
    assert ready == [True] * 3
