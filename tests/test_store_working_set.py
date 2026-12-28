"""Host costs that do not belong in the CUDA transfer inventory."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from gpuwm.core import preflight, streaming
from tilestream.hostroom import GIB, decoded_restart_bytes, store_work


def test_peak_catches_work_omitted_from_the_pin_count():
    cfg = SimpleNamespace(nx=1200, ny=1000, nz=49)
    work = store_work(cfg, native=True)
    assert work.frame_bytes >= 3 * cfg.nx * cfg.ny * cfg.nz * 4
    assert work.setup_bytes >= 104 * cfg.nx * cfg.ny * 8
    env = streaming.StreamedEnvelope(
        vram_bytes=11 * GIB, store_bytes=15 * GIB, arena_bytes=3 * GIB,
        boundary_table_bytes=GIB, host_bytes=19 * GIB,
        host_available_bytes=24 * GIB, host_budget_bytes=20 * GIB,
        host_reserve_bytes=4 * GIB, pin_budget_bytes=14 * GIB,
        tile_nx=150, tile_ny=200, nbuffers=2, halo=18,
        window_nx=186, window_ny=236, rung="full", host_work=work)
    assert env.pinned_bytes == 14 * GIB
    assert env.host_bytes < env.host_budget_bytes < env.peak_host_bytes
    # The real prepared case measured 20.58 GiB non-reclaimable.
    assert env.peak_host_bytes > 20.58 * GIB
    phased = preflight.PhaseMemoryEstimate(
        forecast=None, ingest=None, forecast_envelope_bytes=env.peak_vram_bytes,
        ingest_envelope_bytes=None, streamed=env)
    assert "20.00 GiB host budget" in phased.streamed_host_refusal()
    assert replace(phased, streamed=replace(env, host_budget_bytes=env.peak_host_bytes)
                   ).streamed_host_refusal() is None
    assert env.peak_host_bytes - env.physical_host_bytes(
        live=True) == work.setup_bytes + work.process_bytes


def test_decoded_checkpoint_competes_with_frame_not_with_compressed_size(tmp_path):
    path = tmp_path / "state.npz"
    field = np.zeros((17, 29, 31), dtype=np.float32)
    np.savez_compressed(path, first=field, second=field)
    payload = decoded_restart_bytes(path)
    assert payload > 2 * field.nbytes > 10 * path.stat().st_size
    assert decoded_restart_bytes(None) == 0
    work = store_work(SimpleNamespace(nx=17, ny=29, nz=31), native=False)
    assert work.setup_bytes == 0
    # Build owns mapped storage only until the arena can be made.
    args = dict(store=13 * GIB, build=5 * GIB, arena=GIB, tables=GIB, live=True)
    assert work.peak(**args, restart=payload) == 19 * GIB
    assert work.peak(**args, restart=9 * GIB) == 24 * GIB
