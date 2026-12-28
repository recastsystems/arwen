"""The ring's held hydrometeors in Rust equal the NumPy statements they replaced, bit for bit."""
from __future__ import annotations

import numpy as np
import pytest

from gpuwm.ingest.lateral_bc import hold_hydrometeor_ring_envelope
from tests import numpy_references as ref


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n,radius", [(70, 5), (9, 5), (11, 5), (12, 13), (90, 1)])
def test_the_rings_hold(dtype, n, radius):
    rng = np.random.default_rng(n + radius)
    names = ("qc", "qr", "nr", "qs", "ns", "qg", "ng", "volg", "qv")
    tables = {}
    for name in names:
        for side in ("west", "east", "south", "north"):
            shape = (7, n, 5) if side in ("west", "east") else (7, 5, n)
            cloud = rng.random(shape) < 0.6
            value = np.where(cloud, rng.random(shape), -1e-9 * rng.random(shape)).astype(dtype)
            value[2] = 0
            tables[name, side, "value"] = value
            tables[name, side, "tendency"] = (rng.uniform(-1, 1, shape) / 3600).astype(dtype)
    tables["qr", "west", "value"][3, 4, 1] = np.nan
    answers = []
    for one in (hold_hydrometeor_ring_envelope, ref.hold_hydrometeor_ring_envelope):
        own = {key: table.copy() for key, table in tables.items()}
        with np.errstate(invalid="ignore"):
            held = one(lambda name, side, item: own[name, side, item], names, 3600.0, radius, np)
        answers.append((held, own))
    assert answers[0][0] == answers[1][0] == 4
    for key, want in answers[1][1].items():
        got = answers[0][1][key]
        assert got.dtype == want.dtype and np.array_equal(np.isnan(got), np.isnan(want)), key
        assert np.nan_to_num(got).tobytes() == np.nan_to_num(want).tobytes(), key
