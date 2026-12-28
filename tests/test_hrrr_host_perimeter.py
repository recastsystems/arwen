"""The bounded native start retains only its boundary strips."""
import numpy as np


def test_host_perimeter_matches_the_full_coupled_snapshot():
    from test_real_init import _analyzed_hrrr_real_init
    from gpuwm.ingest.lateral_bc import domain_boundary_snapshot, extract_lateral_side
    from tools.hrrr_single_domain_benchmark import _initial_perimeter

    result, _ = _analyzed_hrrr_real_init(8, terrain_m=101, shape=(17, 23))
    state = result.state
    state._external_scalar_boundary_fields = ("qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni")
    snapshot = domain_boundary_snapshot(state)
    sides = _initial_perimeter(state, 5)
    for side in ("west", "east", "south", "north"):
        expected = extract_lateral_side(snapshot, side, 5)
        assert list(sides[side]) == list(expected)
        for name, field in expected.items():
            got = sides[side][name]
            assert got.shape == field.shape and got.dtype == np.float64
            assert got.tobytes() == field.tobytes()


def test_all_sealed_boundary_times_are_counted_after_the_column_workspace_is_gone():
    from test_hrrr_preparation_priced import _hrrr_experiment
    from tools.hrrr_single_domain_benchmark import native_preparation_price

    cfg = _hrrr_experiment(1200, 1000, 49, 48).root.run
    def batches(hours, chained):
        return native_preparation_price(
            cfg, forcing_times=hours + 1, prepare_workers=2,
            host_return=True, chained=chained).native_batches

    assert batches(1, False).host_bytes == batches(48, True).host_bytes
    long = batches(48, False)
    assert long.host_bytes > batches(48, True).host_bytes
    assert "boundary_frames_and_tables" in long.host_terms
    assert "native_analysis" not in long.host_terms


def test_inline_boundary_worker_uses_device_stream_for_host_arrays(monkeypatch):
    """One interval runs inline with the controller's host-returning backend."""
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    import pytest
    from gpuwm.config import RunConfig
    from gpuwm.ingest import preprocess_backend, real
    from tools import hrrr_single_domain_benchmark as runner

    streams = []
    def stream(*, non_blocking):
        streams.append(non_blocking)
        return nullcontext()

    class ReachedReal(Exception):
        pass

    backend = SimpleNamespace(array_module=np, name="cuda", bounded_cuda=True)
    def initialize(*args, **kw):
        assert kw["preprocess_backend"] is backend
        assert kw["boundary_only"]
        raise ReachedReal

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(Stream=stream)))
    monkeypatch.setattr(preprocess_backend, "resolve_preprocess_backend",
                        lambda *args, **kw: backend)
    monkeypatch.setattr(real, "initialize_real", initialize)
    cfg = RunConfig(nx=15, ny=12, nz=4, dx=3000.0, dy=3000.0, ztop=20000.0,
                    dt=10.0, run_seconds=60.0, mp_physics=8)
    with pytest.raises(ReachedReal):
        runner._initialize_boundary_sides(
            {"west": SimpleNamespace(flag_sh_surface_fallback=False)}, cfg,
            {"west": {"HGT_M": np.zeros((12, 3)), "LANDMASK": np.ones((12, 3))}},
            [1.0, 0.7, 0.4, 0.1, 0.0], p_top=5000.0, width=3,
            preprocess_backend=backend)
    assert streams == [True]
