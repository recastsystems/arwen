"""The packed frame of the lateral tendencies is priced by the sides of a window, not by its cells."""
from dataclasses import replace
from math import prod

import pytest

from gpuwm.core import arwen_plus
from tilestream import autoplan


@pytest.fixture
def cfg(monkeypatch):
    run = autoplan._config_for_rung(700, 630, 49, "full+mynn+noahmp", dx=3000., dy=3000., dt=15., mp_physics=8,
                                    periodic=False, specified=True, spec_bdy_width=5, relax_zone=4)
    monkeypatch.setattr(arwen_plus, "requested", lambda: True)
    monkeypatch.setattr(arwen_plus, "on", lambda part, cfg=None: part in ("ARWEN_PLUS_SCALARS", "ARWEN_PLUS_RK3_SLOW"))
    return run


@pytest.mark.parametrize("window", [(148, 148), (111, 148), (148, 111), (370, 234), (700, 630)])
@pytest.mark.parametrize("depth", [4, 20])
def test_the_frame_of_a_window_is_its_own(cfg, window, depth):
    cfg = replace(cfg, relax_zone=depth, spec_bdy_width=depth + 1)
    fp = autoplan.footprint_for(cfg)
    own = arwen_plus.scratch_slots(replace(cfg, nx=window[0], ny=window[1]))["arwen_plus_scalar_frame"]
    assert fp.band_bytes(prod(window) * cfg.nz, window) == 4 * prod(own)
    # The rest of the work planes follow the cells and do not hold the frame a second time.
    assert fp.buffer_bytes(prod(window) * cfg.nz, window) == pytest.approx(
        fp.buffer_fixed_bytes + fp.bytes_per_cell * prod(window) * cfg.nz + 4 * prod(own))


def test_without_a_shape_the_frame_grows_with_the_window(cfg):
    fp = autoplan.footprint_for(cfg)
    sizes = [fp.band_bytes(columns * cfg.nz) for columns in (2_000, 20_000, 80_000, 441_000)]
    assert sizes == sorted(sizes) and sizes[0] > 0
    # A square window has the shortest sides of all, so it never costs more than that.
    assert fp.band_bytes(148 * 148 * cfg.nz) >= fp.band_bytes(148 * 148 * cfg.nz, (148, 148))


def test_the_largest_window_of_a_budget_fits_it(cfg):
    fp = autoplan.footprint_for(cfg)
    for nbuffers in (1, 2):
        for gib in (6, 8, 12):
            cells = autoplan._max_window_cells(fp, nbuffers, gib * autoplan.GIB)
            assert cells > 0 and fp.vram_bytes(cells, nbuffers) <= gib * autoplan.GIB
            assert fp.vram_bytes(int(1.02 * cells), nbuffers) > gib * autoplan.GIB


def test_no_frame_without_the_part_that_packs_it(cfg, monkeypatch):
    monkeypatch.setattr(arwen_plus, "on", lambda part, cfg=None: False)
    fp = autoplan.footprint_for(cfg)
    assert fp.band[0] == 0 and fp.band_bytes(148 * 148 * cfg.nz, (148, 148)) == 0
