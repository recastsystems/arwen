"""Bitwise contracts for preparing native HRRR without a resident domain."""
import numpy as np
import pytest

from conftest import requires_gpu


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(18, 24), (17, 23)])
def test_native_projection_retains_all_words(shape):
    from test_hrrr_target import _target, _snapshot_with_water_rows
    from gpuwm.ingest.hrrr import interpolate_hrrr_to_lambert
    from gpuwm.ingest.bounded_cuda import BoundedCudaPreprocessBackend
    from gpuwm.ingest.preprocess_backend import CudaPreprocessBackend

    ny, nx = shape
    target = _target(ny=ny, nx=nx)
    snapshot = _snapshot_with_water_rows(target, slice(10, 12))
    land = np.ones(shape)
    land[:, :2] = 0
    whole = CudaPreprocessBackend(host_workers=1)
    bounded = BoundedCudaPreprocessBackend(device_budget_bytes=2**30, host_workers=1)
    bounded.chunk_cells = 7 * snapshot.ny * snapshot.nx
    outputs = [
        interpolate_hrrr_to_lambert(snapshot, target.grid(), target_landmask=land,
                                    backend=engine).fields
        for engine in (whole, bounded)]
    assert outputs[0].keys() == outputs[1].keys()
    for name, value in outputs[0].items():
        expected = value.get() if hasattr(value, "get") else value
        actual = outputs[1][name]
        assert isinstance(actual, np.ndarray), name
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
        assert actual.tobytes() == expected.tobytes(), name


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(12, 16), (11, 13)])
@pytest.mark.parametrize("mp", [8, 28])
def test_native_real_row_blocks_retain_state_and_boundaries(shape, mp):
    from test_real_init import _analyzed_hrrr_real_init
    from gpuwm.ingest.lateral_bc import StateBoundaryFrames
    from gpuwm.ingest.bounded_cuda import BoundedCudaPreprocessBackend
    from gpuwm.ingest.preprocess_backend import CudaPreprocessBackend

    def build(engine, rows):
        frames = StateBoundaryFrames(spec_bdy_width=3, spec_zone=1, relax_zone=2)
        arrays = {}
        for hour in range(2):
            result, cfg = _analyzed_hrrr_real_init(
                mp, terrain_m=100 + hour, shape=shape, preprocess_backend=engine,
                **({"mp28_aerosol_source": "synthetic"} if mp == 28 else {}),
                extra_fields={"OMEGA": -0.1},
                state_backend="preprocess", init_kwargs={"column_block_rows": rows})
            for obj in (result, result.base, result.state):
                for name, value in vars(obj).items():
                    if hasattr(value, "shape") and hasattr(value, "dtype"):
                        arrays[hour, type(obj).__name__, name] = value
            frames.add_state(result.state, index=hour)
            for side, fields in frames._frames[hour].items():
                for name, value in fields.items():
                    arrays[hour, side, name] = value
        return arrays

    whole = build(CudaPreprocessBackend(host_workers=1), None)
    engine = BoundedCudaPreprocessBackend(device_budget_bytes=2**30, host_workers=1)
    engine.chunk_cells = 192
    bounded = build(engine, 4)
    assert bounded.keys() == whole.keys()
    for key, v in whole.items():
        expected = v.get() if hasattr(v, "get") else v
        actual = bounded[key]
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, key
        assert actual.tobytes() == expected.tobytes(), key


def test_native_batches_choose_same_peak_before_decode_and_at_build(monkeypatch):
    from gpuwm.core import preflight
    from gpuwm.ingest import preprocess_backend as backend
    from gpuwm.ingest.memory_refusal import InitializationMemoryRefused
    from test_hrrr_preparation_priced import _hrrr_experiment
    from tilestream import hostroom
    from tools.hrrr_single_domain_benchmark import native_preparation_price

    gib = 2**30
    exp = _hrrr_experiment(1200, 1000, 49, 1)
    price = native_preparation_price(
        exp.root.run, forcing_times=2, prepare_workers=1, host_return=True)
    free = 15 * gib
    card = {"free_bytes": free, "total_bytes": 16 * gib}
    phases = preflight.estimate_phases(
        exp, source="hrrr", forcing_interval_seconds=3600.0,
        card_free_bytes=free, preprocess_backend="cuda")
    assert price.need_bytes > free > price.native_batches.device_bytes
    assert phases.ingest_envelope_bytes == price.native_batches.device_bytes
    assert phases.host_preparation_bytes == price.native_batches.host_bytes
    assert "for CUDA batches" in phases.verdict(free)
    assert phases.host_preparation_bytes > price.native_batches.host_terms["model_state"]
    room = hostroom.host_room
    monkeypatch.setattr(hostroom, "host_room", lambda **kw: room(
        total_bytes=64 * gib, available_bytes=kw.get("available_bytes") or 48 * gib))
    original = backend.CudaPreprocessBackend(host_workers=1)
    original.selection = {"requested": "auto"}
    selected = backend.admit_preparation(original, price, probe=card)
    assert selected.bounded_cuda
    assert selected.selection["device_fit"]["need_bytes"] == phases.ingest_envelope_bytes
    assert selected.selection["host_fit"]["need_bytes"] == phases.host_preparation_bytes
    assert phases.host_preparation_refusal(48 * gib) is None
    assert "reserved" in phases.host_preparation_refusal(phases.host_preparation_bytes)
    monkeypatch.setattr(hostroom, "host_room", lambda: room(
        total_bytes=32 * gib, available_bytes=14 * gib))
    with pytest.raises(InitializationMemoryRefused, match="host RAM"):
        backend.admit_preparation(original, price, probe=card)
    # An installation that only prepares carries no tilestream: the batches are not considered, and the whole-card price stands.
    with monkeypatch.context() as alone:
        from gpuwm.ingest import boundary_stream
        alone.setattr(boundary_stream, "forecast_installed", lambda: False)
        alone.setattr(hostroom, "host_room", lambda **kw: pytest.fail("the forecast's host reader was asked"))
        with pytest.raises(backend.PreparationDeviceRefused, match="this preparation needs 23.9 GiB on the card"):
            backend.admit_preparation(original, price, probe=card)
    # A card that already held the state stays on the original backend.
    large = {"free_bytes": 46 * gib, "total_bytes": 48 * gib}
    assert backend.admit_preparation(original, price, probe=large) is original
