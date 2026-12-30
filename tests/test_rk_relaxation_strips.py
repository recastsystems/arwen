"""Coverage of the wide relaxation grid and its fallback without CUDA."""
import pytest

from gpuwm.core import lbc_nest_units


def launch(n, spec, width, d, *, rk_stage=True, nz=49):
    calls = []
    strip = lbc_nest_units._strip_launch(
        lambda g, b, a: calls.append(g),
        lambda g, b, a: calls.append(None), rk_stage=rk_stage)
    args = (width, spec, d, 1, 2, 0, 0, 1, 1, 2, nz, n, n + 1, 0, 15)
    strip((1,), (128,), args)
    return calls[0]


@pytest.mark.parametrize("d", [1, 4, 6, 7, 8, 12, 13, 14, 19, 20, 21, 48])
def test_each_distance_once_with_both_neighbours(d):
    grid = launch(2 * d + 1, 1, d + 1, d)
    assert grid[1] % 4 == 0
    for side in range(4):
        seen = []
        for row in range(side, grid[1], 4):
            group = row >> 2
            for local in range(8):
                distance = 6 * group + local
                if distance >= d or local == 7 or (group and not local):
                    continue
                seen.append(distance)
                if distance:
                    assert 1 <= local <= 6 and distance + 1 < d + 1
        assert seen == list(range(d))
    assert (launch(2*d+1, 1, d+1, d, rk_stage=False) is None) == (d > 7)


@pytest.mark.parametrize("n,spec,width,d,nz", [
    (40, 1, 21, 20, 49), (61, 1, 20, 20, 49), (43, 0, 21, 20, 64),
    (41, 1, 21, 20, 65536), (41, 21, 41, 20, 49)])
def test_unsupported_strip_keeps_the_frame_walker(n, spec, width, d, nz):
    assert launch(n, spec, width, d, nz=nz) is None
