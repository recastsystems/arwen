"""Host costs that do not belong in the CUDA transfer inventory."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import preflight, streaming
from tilestream.hostroom import GIB, decoded_restart_bytes, history_copy_bytes, store_work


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


def test_the_stated_memory_holds_the_history_copy_and_refuses_nothing_for_it(monkeypatch):
    import gpuwm

    # The lower 48 at 3 km. Its history file held 13,382,349,719 bytes of rows, 784,918,092 of them the base state
    # and the terrain, which no step changes and nothing copies.
    recipe = Path(gpuwm.__file__).parent / "data/recipes/hrrr_v4_gsd41.toml"
    cfg = preflight._load_experiment_any(recipe).root.run
    copied = history_copy_bytes(cfg)
    assert copied == pytest.approx(13_382_349_719 - 784_918_092, rel=.01)
    options = streaming.StreamingOptions(mode="on", tile_nx=257, tile_ny=265, nbuffers=2)
    decision = streaming.StreamingDecision(
        True, "test", tile_nx=257, tile_ny=265, nbuffers=2, halo=21, ntiles=28, redundancy=1.3)
    env = streaming.streamed_envelope(cfg, options, decision=decision)
    work = env.host_work or env.stated_work
    # A source whose budget is the page-locked one leaves the process, the static fields and the frame out of
    # what it weighs; the stated figure holds them, and the copy.
    assert env.history_copy_bytes == copied
    assert env.expected_host_bytes == copied + work.peak(
        store=env.store_bytes, arena=env.arena_bytes, build=0, tables=env.boundary_table_bytes)
    assert env.expected_host_bytes - copied > env.host_bytes + GIB
    # Without the room the forecast waits for its file: the copy is never a reason to refuse.
    assert env.peak_host_bytes == replace(env, history_copy_bytes=0).peak_host_bytes
    phased = preflight.PhaseMemoryEstimate(
        forecast=None, ingest=None, forecast_envelope_bytes=env.peak_vram_bytes, ingest_envelope_bytes=None,
        streamed=replace(env, host_budget_bytes=env.peak_host_bytes))
    assert phased.streamed_host_refusal() is None
    # A run that writes checkpoints copies its store for each (child_store_checkpoint.own_copy), beside the history copy:
    # 480 x 400 x 200 held 25 GiB in its first checkpoint where the start had promised 18.8.
    saved = streaming.streamed_envelope(replace(cfg, restart_interval_s=3600.0), options, decision=decision)
    assert env.checkpoint_copy_bytes == 0 and saved.checkpoint_copy_bytes == saved.store_bytes
    assert saved.expected_host_bytes == env.expected_host_bytes + saved.store_bytes
    assert saved.peak_host_bytes == env.peak_host_bytes
    # A declared limit holds the copies, and never what the run cannot do without.
    needed = env.expected_host_bytes - copied
    for limit, held in ((needed + GIB, needed + GIB), (needed - GIB, needed), (1 << 50, saved.expected_host_bytes)):
        told = replace(saved, declared_host_bytes=int(limit))
        assert told.expected_host_bytes == held and told.file_copy_bytes == held - needed
    assert streaming.streamed_envelope(
        cfg, replace(options, host_budget_bytes=64 * GIB), decision=decision).declared_host_bytes == 64 * GIB
    monkeypatch.setenv("GPUWM_ASYNC_HOST_HISTORY", "0")
    assert history_copy_bytes(cfg) == 0
