"""Moving native rings keep the release bands without a full coupled snapshot."""
from types import SimpleNamespace
import numpy as np


def test_bounded_initial_frame_retains_the_same_bands_and_rates():
    from test_real_init import _analyzed_hrrr_real_init
    from gpuwm.ingest.lateral_bc import domain_boundary_snapshot, extract_lateral_side, ring_bands
    from tools.hrrr_single_domain_benchmark import _initial_perimeter

    result, _ = _analyzed_hrrr_real_init(8, terrain_m=101, shape=(17, 23))
    state = result.state
    state._external_scalar_boundary_fields = ("qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni")
    state.qc[...] = np.arange(state.qc.size, dtype=np.float32).reshape(state.qc.shape) * 1e-8
    snapshot = domain_boundary_snapshot(state)
    cfg = SimpleNamespace(dx=3000.)
    reference = ring_bands(snapshot, state, 7, cfg.dx)
    sides = _initial_perimeter(state, 5, band_columns=7, run_cfg=cfg)
    actual = sides.pop("ring_bands")
    assert list(sides) == list(actual) == list(reference)

    def same(left, right):
        assert (left is None) == (right is None)
        if left is not None:
            assert left.shape == right.shape
            assert left.dtype == right.dtype
            assert left.tobytes() == right.tobytes()

    for side, (before, winds) in reference.items():
        expected = extract_lateral_side(snapshot, side, 5)
        assert list(sides[side]) == list(expected)
        for name, field in expected.items():
            same(field, sides[side][name])
        after, velocities = actual[side]
        assert list(before) == list(after)
        for name in before:
            same(before[name], after[name])
        assert len(winds) == len(velocities) == 2
        for old, new in zip(winds, velocities):
            same(old, new)
