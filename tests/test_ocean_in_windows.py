"""A coupled ocean under a domain in windows: what the plan counts for it, without a card."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def _cfg(folder, **more):
    from gpuwm.config import RunConfig
    from tilestream.suite_gate import write_sea

    y, x = np.mgrid[:46, :63].astype(np.float64)
    path = write_sea(folder, latitude=30.0 + y / 37.0, longitude=-80.0 + x / 32.0, water=x > 5.0, dx=3000.0, coarsening=2)
    return RunConfig(**{**dict(nx=63, ny=46, nz=10, dx=3000.0, dy=3000.0, ztop=16000.0, dt=20.0, run_seconds=3600.0,
                               sf_sfclay_physics=1, ocean_config=path), **more})


def test_the_plan_prices_the_ocean_and_the_run_takes_no_list(tmp_path):
    from tilestream import whole_values

    cfg = _cfg(tmp_path / "sea")
    assert whole_values.wanted(cfg) == ("ocean",)
    assert "coupled ocean" in whole_values.without_lists(cfg)
    wave_cells = 23 * 32
    assert whole_values.card_bytes(cfg, 4) > 4 * wave_cells * 16 * 12 * 5       # the spectra alone
    assert whole_values.card_bytes(_cfg(tmp_path / "sea", ocean_config=""), 4) == 0


def test_the_host_view_of_a_domain_in_windows_gives_the_one_ocean():
    """The receipts at the end of a run read the waves' cost and products through that view."""
    from gpuwm.core.streamed_state import _CanonicalArrays, _CanonicalView
    from gpuwm.ocean.windows import DomainOcean, OceanPart

    ocean, part = object.__new__(DomainOcean), object.__new__(OceanPart)
    part.domain = ocean
    for held in (ocean, part):
        assert _CanonicalView(SimpleNamespace(ocean=held), _CanonicalArrays(), {}).ocean is ocean


def test_a_whole_run_counts_the_ocean_too(tmp_path):
    from types import SimpleNamespace

    from gpuwm.core.preflight import estimate_domain
    from gpuwm.ocean.windows import card_bytes

    def items(cfg, **how):
        domain = SimpleNamespace(run=cfg, grid_id=1, parent_id=0, nx=cfg.nx, ny=cfg.ny, time_step=20, time_step_den=1)
        return {item.name: item.nbytes for item in estimate_domain(domain, **how).items}

    cfg = _cfg(tmp_path / "sea")
    counted, tile = items(cfg), items(cfg, tile_buffer=True)
    assert counted["coupled_ocean"] == card_bytes(cfg)
    assert "coupled_ocean" not in tile
    assert "coupled_ocean" not in items(_cfg(tmp_path / "sea", ocean_config=""))
