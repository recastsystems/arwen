"""A point is moved by the window that owns its cell, with the words of the whole run (card)."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _card():
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _card(), reason="needs a card")


def test_windows_move_every_point_once_and_as_the_whole_run_does():
    from gpuwm.core.kernels import get_kernel
    from gpuwm.core.trajectory import whole_fields
    nx, ny, nz, count = 60, 44, 12, 1000
    rng = np.random.default_rng(5)
    f32, i32 = np.float32, np.int32
    mass = lambda sy=0, sx=0, lo=0.9, hi=1.1: rng.uniform(lo, hi, (ny + sy, nx + sx)).astype(f32)
    wind = lambda sz=0, sy=0, sx=0, top=1.0: rng.uniform(-top, top, (nz + sz, ny + sy, nx + sx)).astype(f32)
    three = [(wind(sx=1, top=9e5), 0, 1), (wind(sy=1, top=9e5), 1, 0), (wind(sz=1, top=2e3), 0, 0)]
    two = [(mass(lo=8e4, hi=9e4), 0, 0), (mass(sx=1, lo=8e4, hi=9e4), 0, 1), (mass(sy=1, lo=8e4, hi=9e4), 1, 0),
           (mass(), 0, 0), (mass(sx=1), 0, 1), (mass(sy=1), 1, 0)]
    eta = np.linspace(1, 0, nz + 1, dtype=f32)
    column = [cp.asarray(v.astype(f32)) for v in (np.full(nz + 1, 1.0), np.zeros(nz + 1), np.full(nz + 1, 1.0),
                                                  np.zeros(nz + 1), eta)]
    # Polar stereographic (2) keeps x,y as the point's own place; a few points stand outside or are gone.
    coords = np.full((5, count), -9999.0, dtype=f32)
    coords[0], coords[1] = rng.uniform(0.5, nx + 1.4, count), rng.uniform(0.5, ny + 1.4, count)
    coords[2], coords[3:] = rng.uniform(1.0, nz + 0.4, count), 0.0
    coords[:, 7] = -9999.0
    coords[0, 8], coords[1, 9] = -3.0, ny + 5.0
    moving = cp.asarray((np.arange(count) % 9 != 0).astype(i32))
    proj = cp.zeros(32, dtype=cp.float64)
    advance = get_kernel("trajectory", "trajectory_advance")

    def move(at, fields, last):
        advance(((count + 127) // 128,), (128,), (
            at, i32(count), i32(count), moving, i32(2), proj, f32(18.0), f32(1 / 3000), f32(1 / 3000), *fields, *column,
            i32(nx), i32(ny), i32(nz), *last))

    whole = cp.asarray(coords)
    move(whole, [cp.asarray(a) for a, _sy, _sx in (*three, *two)], whole_fields(nx, ny))
    start, merged, seen = cp.asarray(coords), cp.asarray(coords), cp.zeros(count, dtype=cp.int32)
    halo = 4
    for j0, j1 in ((0, 20), (20, ny)):
        for i0, i1 in ((0, 25), (25, nx)):
            w, e, s, n = max(i0 - halo, 0), min(i1 + halo, nx), max(j0 - halo, 0), min(j1 + halo, ny)
            held, shifted = [], []
            for a, sy, sx in (*three, *two):
                part = cp.asarray(np.ascontiguousarray(a[..., s:n + sy, w:e + sx]))
                held.append(part)
                shifted.append(np.uintp((part.data.ptr - 4 * (w + s * (e - w + sx))) % 2**64))
            at, mine = start.copy(), cp.full(count, 7, dtype=cp.int32)
            move(at, shifted, (i32(e - w), i32(n - s), i32(i0), i32(i1), i32(j0), i32(j1), i32(i0 == j0 == 0), mine))
            merged = cp.where(mine.astype(bool), at, merged)
            seen += mine
    assert not bool((cp.asarray(merged).view(cp.uint32) != whole.view(cp.uint32)).any())
    gone = coords[0] == -9999.0
    assert np.array_equal(cp.asnumpy(seen), np.where(gone, 0, 1))
    assert int((whole != cp.asarray(coords)).any(axis=0).sum()) > count // 2
