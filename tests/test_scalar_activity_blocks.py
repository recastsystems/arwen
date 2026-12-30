"""Window geometry, filter lifetime and direct compiler inputs without a device."""

import sys
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from gpuwm import early_dynamics, early_physics
from gpuwm.core import kernels, scalar_pack as pack
from gpuwm.core.nssl2_window import owned_ring


def _placements(size):
    width = size * 2 // 3
    for start in (0, (size - width) // 2, size - width):
        yield start, start + width


def _blocks(x, y, right, top):
    """Fixed blocks intersecting a nonempty half-open rectangle."""
    return set(product(range(x // 32, (right - 1) // 32 + 1),
                       range(y // 8, (top - 1) // 8 + 1)))


def _check_window(spec):
    nx, ny, nz = spec.nx, spec.ny, 49
    middle = owned_ring(spec, nz, 9)
    final = owned_ring(spec, nz, 2)
    grid = ((nx + 31) // 32, (ny + 7) // 8, nz)
    (gx, band, gz), origin = pack._banded_grid(grid, middle)
    bx, by, past_y = map(int, origin)
    assert gz % nz == 0
    # Every band repeats at all nz levels. Only its last rows may be padding.
    rows = [by + z // nz * band + y for z in range(0, gz, nz) for y in range(band)]
    launched = [(bx + x, y) for y in rows if y < past_y for x in range(gx)]
    written = _blocks(middle.x, middle.y, middle.x + middle.width, middle.y + middle.height)
    assert len(launched) == len(written) and set(launched) == written

    h = pack._sweep_rows(3)
    sx, sy, depth = pack._sweep_grid(final, h, 1)
    for n in (3, 4):
        assert pack._sweep_grid(final, h, n) == (sx, sy * n, 1)
    assert depth == 1 and sx * sy <= grid[0] * grid[1] * nz
    hits = np.zeros((final.height, final.width), dtype=np.uint8)
    for y, x in product(range(sy), range(sx)):
        i, j = 29 * x, (h - 3) * y
        assert i < final.width and j < final.height
        hits[j:j+h-3, i:i+29] += 1
        x0, y0 = final.x + i, final.y + j
        # Only the outputs inside the box require valid operands.
        right = min(x0 + 29, final.x + final.width)
        top = min(y0 + h - 3, final.y + final.height)
        left, bottom = max(x0 - 4, 0), max(y0 - 4, 0)
        needed = _blocks(left, bottom, min(nx, right + 4), min(ny, top + 4))
        reads = {(a, b) for a in range(left // 32, left // 32 + 3)
                 for b in range(bottom // 8, bottom // 8 + 4)
                 if a * 32 < nx and b * 8 < ny and a * 32 <= x0 + 32 and b * 8 <= y0 + h}
        assert needed <= reads and needed <= written
    assert np.all(hits == 1)


def test_window_blocks_and_sweep_operands():
    for nx in range(67, 421):
        ny = 420 + 67 - nx
        for (i0, i1), (j0, j1) in product(_placements(nx), _placements(ny)):
            _check_window(SimpleNamespace(nx=nx, ny=ny, cnx=nx, cny=ny, ci0=0, cj0=0,
                                          i0=i0, i1=i1, j0=j0, j1=j1))


def test_whole_window_bands():
    for rows in (1, 19, 20, 21, 40, 53):
        assert pack._banded_grid((13, rows, 64), None) == ((13, 20, ((rows + 19) // 20) * 64), ())


def test_next_visit_invalidates_previous_record():
    class State:
        _tile_buffer = True

    state = State()
    buf = object()
    with pack.collect_activity(state) as ticket:
        ticket.entry = (buf, object())
    assert pack._OCC[state] is ticket.entry
    with pack.collect_activity(state) as fresh:
        assert fresh.entry is None
        assert pack._OCC[state] == (buf, None)
        fresh.entry = (buf, object())
    assert pack._OCC[state] is fresh.entry
    old = SimpleNamespace(occupancy=ticket.entry)
    assert pack._stage_map(state, old, [None] * 16, (), True, None) is None
    with pack.collect_activity(state):
        pass
    assert pack._OCC[state] == (buf, None)


def test_activity_predictions_match_live_units():
    live = {}

    def record(name, code, options):
        live[name] = early_physics.final_request(name, code, options, name + ".cu", "direct")
        return SimpleNamespace(get_function=lambda entry: entry)

    device = SimpleNamespace(cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0)))
    with (patch.dict(sys.modules, cupy=device), patch.object(pack, "_UNITS", {}),
          patch.object(kernels, "_load_module_preserving_subnormals", record)):
        for n in (6, 5):
            pack._kernel("scalar_pack_banded_first", n, False, 3, True)
            for window in (False, True):
                pack._kernel("scalar_pack_banded_middle", n, False, 3, True, window=window)
        for n in (1, 4, 3):
            for window in (False, True):
                pack._kernel("scalar_pack_rolling_sweep", n, False, 3, True, True, window=window)

    with patch.object(pack, "activity_enabled", return_value=True):
        requests = list(early_dynamics._nssl_scalars(tuple(range(16))))
    assert len(requests) == len(live) == 12
    assert {r[0]: r for r in requests} == live
    for name, source, options, filename, route in requests:
        assert filename == name + ".cu" and route == "direct"
        assert ("-maxrregcount=48" if "band" in name else "-maxrregcount=56") in options
        if "window" in name and "band1" in name:
            assert "gx = (nx + 31) / 32;" in source and "if (by >= past_y) return;" in source
        if "window" in name and "rolling" in name:
            assert "int x0 = origin_x + blockIdx.x * 29, y0 = origin_y +" in source
            assert "int certificate = (blockIdx.y / PACK_N) * gridDim.x + blockIdx.x;" in source


def test_dense_requests_stay_with_prognostic_tke():
    """A forecast with prognostic TKE is no large-eddy nest: its stages are dense, so it asks for the dense units.

    A storm nest skips dry blocks (tests/test_scalar_dry_blocks_les.py) and is started without these requests.
    """
    fields = tuple(range(16))
    with patch.dict("os.environ", {"GPUWM_SCALAR_ACTIVITY": "0"}):
        dense = list(early_dynamics._nssl_scalars(fields))
    assert list(early_dynamics._nssl_scalars(fields, activity=False)) == dense
    assert dense and not any("band" in r[0] or "rolling" in r[0] for r in dense)


def test_the_switch_of_the_dry_blocks_names_the_form_of_the_domain():
    # Breakage: a loss in one form could only be switched off together with the gain in the other.
    from types import SimpleNamespace

    from gpuwm.core import scalar_pack
    whole, window = SimpleNamespace(), SimpleNamespace(_tile_buffer=True)
    for value, expected in (("1", (True, True)), ("0", (False, False)), ("whole", (True, False)), ("windows", (False, True))):
        with patch.dict("os.environ", {"GPUWM_SCALAR_ACTIVITY": value}), patch.object(scalar_pack, "_dense_enabled", lambda: True):
            assert (scalar_pack.activity_enabled(whole), scalar_pack.activity_enabled(window)) == expected
