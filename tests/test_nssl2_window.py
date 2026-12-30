from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import nssl2_window as region
from tilestream.spec import plan_tiles


@pytest.mark.parametrize("bounds", [(700, 630, 234, 315, 18), (79, 65, 32, 28, 4),
                                     (481, 385, 121, 102, 17), (155, 97, 88, 54, 2)])
def test_every_owned_column_and_gust_sample(bounds):
    nx, ny, tx, ty, halo = bounds
    tiles = plan_tiles(nx, ny, tx, ty, halo, periodic_x=False,
                       periodic_y=False, balance_edges=True)
    total = 0
    for tile in tiles:
        box = region.owned_ring(tile, 49, 2)
        cells = np.zeros((tile.cny, tile.cnx), bool)
        cells[box.y:box.y + box.height, box.x:box.x + box.width] = True
        ix = np.arange(tile.cnx) + tile.ci0
        iy = np.arange(tile.cny) + tile.cj0
        want = (((ix >= tile.i0 - 2) & (ix < tile.i1 + 2))[None, :] &
                ((iy >= tile.j0 - 2) & (iy < tile.j1 + 2))[:, None])
        np.testing.assert_array_equal(cells, want)
        assert box.x + tile.ci0 == max(0, tile.i0 - 2)
        assert box.y + tile.cj0 == max(0, tile.j0 - 2)
        # A skipped fallout block cannot contain any requested lane.
        left = np.arange(0, tile.cnx * tile.cny, 8)
        row, x = divmod(left, tile.cnx)
        skip = ((x + 8 <= tile.cnx) &
                ((row < box.y) | (row >= box.y + box.height) |
                 (x + 8 <= box.x) | (x >= box.x + box.width)))
        assert not cells.ravel()[(left[skip, None] + np.arange(8))].any()
        total += cells.sum()
    if nx == 700:
        assert total == 448872


def test_no_stale_window_after_a_visit():
    assert region.active_columns(SimpleNamespace(_tile_buffer=True), None) is None
    assert region.active_columns(SimpleNamespace(), None) is None
