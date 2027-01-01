"""Every window that holds an edge of the domain holds the row the outflow rule reads there.

THE BREAKAGE: the rule reads the wind profile three zone widths in from the edge.  The planner held a tile only to the
relaxation zone and the halo, and the cut over cards only to the halo: with a zone of 17 cells and a halo of 17 a tile of
114 cells had 50 rows where row 51 is read, and 4 cards side by side over 69 cells had 30 rows where row 30 is read.
Such a run read another row than the same run whole.
"""
import re
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import numerics
from gpuwm.config import RunConfig
from gpuwm.core import devices as dv
from gpuwm.core import streaming as st
from gpuwm.core.devices import DEVICES_OFF, DeviceOptions, choose_cards
from gpuwm.ingest.lateral_outflow import SHAPE_DEPTH
from tilestream import autoplan, multigpu, spec


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    monkeypatch.setattr(st, "_PINS_SAID", set())


def _domain(nx, ny=None, width=5, **changes):
    return replace(RunConfig(nx=nx, ny=nx if ny is None else ny, nz=49, dx=1000., dy=1000., ztop=20000., dt=5., run_seconds=60.,
                             time_step_sound=4, specified=True, spec_bdy_width=width, relax_zone=width - 1), **changes)


def _row(cells, width):
    """The row the rule reads, counted from 0 at the edge (gpuwm.ingest.lateral_outflow, ``deep``)."""
    return min(SHAPE_DEPTH * width, cells // 2 - 1)


def _cuts(cfg, halo, band):
    """Every cut of the x axis the searches offer: equal tiles, and the balanced windows."""
    n = int(cfg.nx)
    for tile in range(1, n - 2 * halo + 1):
        if not spec.edge_band_unowned(n, tile, halo, band):
            yield tile, False
    for tile, count, _ in autoplan._balanced_axes(n, halo, band, 32):
        if count > 1:
            yield tile, True


def _least_edge_window(n, tile, halo, balanced):
    windows = spec.plan_tiles(n, n, tile, n, halo, False, balance_edges=balanced)
    return min(w.cnx for w in windows if w.ci0 == 0 or w.ci0 + w.cnx == n)


@pytest.mark.parametrize("cells, width, halo", [(114, 17, 17), (154, 25, 25), (300, 25, 17), (120, 20, 18), (90, 25, 17)])
def test_every_cut_of_the_planner_holds_the_row(cells, width, halo):
    cfg = _domain(cells, width=width)
    band = spec.edge_band(cfg, halo)
    for tile, balanced in _cuts(cfg, halo, band):
        assert _least_edge_window(cells, tile, halo, balanced) > _row(cells, width), (tile, balanced)


@pytest.mark.parametrize("cells, width, halo", [(114, 17, 17), (300, 25, 17), (120, 20, 18)])
def test_the_relaxation_zone_alone_did_not_hold_it(cells, width, halo):
    cfg = _domain(cells, width=width)
    assert any(_least_edge_window(cells, tile, halo, balanced) <= _row(cells, width)
               for tile, balanced in _cuts(cfg, halo, spec.edge_band(cfg)))


@pytest.mark.parametrize("halo", range(17, 28))
@pytest.mark.parametrize("width", [5, 7, 10])
def test_the_usual_zones_plan_as_before(width, halo):
    assert spec.edge_band(_domain(300, width=width), halo) == spec.edge_band(_domain(300, width=width)) == width - 1


@pytest.mark.parametrize("changes, mode", [(dict(lbc_outflow="forcing"), "fast"), (dict(nested=True, specified=False), "fast"),
                                           (dict(), "strict")])
def test_a_domain_without_the_rule_plans_as_before(changes, mode, monkeypatch):
    monkeypatch.setattr(numerics, "peek", lambda: mode)
    cfg = _domain(300, width=25, **changes)
    assert spec.outflow_rows(cfg, 300) == 0 and spec.edge_band(cfg, 17) == 24


@pytest.mark.parametrize("pin", [(114, 23), (23, 23), (114, 38), (16, 114)])
@pytest.mark.parametrize("whole_rows", [False, True])
def test_a_pinned_tile_holds_the_row_too(pin, whole_rows, capsys):
    cfg = _domain(114, width=17, **(dict(cu_physics=6) if whole_rows else {}))
    options = st.StreamingOptions(mode="on", tile_nx=pin[0], tile_ny=pin[1])
    try:
        runs = st.pins_that_fit(cfg, options, 17)
    except st.StreamingRefused as error:
        assert "Run d01 whole" in str(error) or "run it whole" in str(error)
        return
    windows = spec.plan_tiles(114, 114, runs.tile_nx, runs.tile_ny, 17, False, balance_edges=bool(st._pinned_strip(cfg, runs, 17)))
    assert min(min(w.cnx, w.cny) for w in windows) > _row(114, 17)
    if (runs.tile_nx, runs.tile_ny) != pin:
        assert "The forecast is the same." in capsys.readouterr().err


def test_the_cut_over_cards_holds_the_row():
    cfg = _domain(69, 200, width=10)
    assert min(s.cnx for s in multigpu.plan_split(69, 200, 9, gx=4, periodic=False)) == 30 == _row(69, 10)
    with pytest.raises(multigpu.EdgePartTooNarrow, match="reads 31 rows in.*holds 30") as said:
        st.ranked_specs(cfg, DeviceOptions(count=4, grid=(1, 4)), halo=9)
    assert "fewer cards" in str(said.value)
    for cards in (2, 3):
        specs = st.ranked_specs(cfg, DeviceOptions(count=cards, grid=(1, cards)), halo=9)
        assert min(s.cnx for s in specs if s.i0 == 0 or s.i1 == 69) > _row(69, 10)


def test_uneven_shares_hold_the_row_too():
    cfg = _domain(100, 60, width=10)
    held = st.ranked_specs(cfg, DeviceOptions(count=3, shares=(1.0, 1.0, 1.0)), halo=9)
    assert min(held[0].cnx, held[-1].cnx) > _row(100, 10)
    with pytest.raises(multigpu.EdgePartTooNarrow):
        st.ranked_specs(cfg, DeviceOptions(count=3, shares=(0.5, 1.5, 1.0)), halo=9)


@pytest.mark.parametrize("cells", [75, 100, 200, 400])
@pytest.mark.parametrize("cards", [2, 4])
def test_the_usual_cuts_over_cards_stay(cells, cards):
    cfg = _domain(cells, width=5)
    assert (st.ranked_specs(cfg, DeviceOptions(count=cards), halo=9)
            == multigpu.plan_split(cells, cells, 9, gy=DeviceOptions(count=cards).resolved_grid(cells, cells)[0],
                                   gx=DeviceOptions(count=cards).resolved_grid(cells, cells)[1], periodic=False))


def test_a_run_goes_on_fewer_cards_and_one_sentence_says_why(monkeypatch):
    # 69 x 69 on 8 cards is 2 x 4 parts, and 4 of them side by side leave the edge parts a row short.
    run = _domain(69, width=10)
    monkeypatch.setattr(st, "ranked_halo", lambda cfg, **_: 9)
    monkeypatch.setattr(dv, "refuse_split_readers", lambda exp, chosen=False: None)
    monkeypatch.delenv("GPUWM_NO_MEMORY_GATE", raising=False)
    exp, lines = _Experiment(run, DeviceOptions(count=8)), []

    def fits(exp):
        if exp.devices.enabled:
            try:
                st.ranked_specs(exp.root.run, exp.devices, halo=9)
            except RuntimeError:
                return False
        return True
    chosen = choose_cards(exp, fits=fits, log=lines.append)
    assert 1 <= max(1, chosen.devices.count) < 8 and len(lines) == 1
    assert "because the outflow at the domain's edge reads 31 rows in" in lines[0] and "holds 30" in lines[0]
    monkeypatch.setenv("GPUWM_NO_MEMORY_GATE", "1")
    assert choose_cards(exp, fits=fits, log=lines.append).devices.count < 8        # no matter of memory


@dataclass(frozen=True)
class _Experiment:
    run: object
    devices: object = DEVICES_OFF
    tiles: object = None

    @property
    def root(self):
        return SimpleNamespace(run=self.run, grid_id=1)

    @property
    def domains(self):
        return (SimpleNamespace(run=self.run, grid_id=1, parent_id=0),)


def test_every_search_asks_with_its_halo():
    # A search that asks without its halo gets the relaxation zone alone.
    root = Path(st.__file__).resolve().parents[2]
    for name in ("gpuwm/core/streaming.py", "tilestream/autoplan.py", "tilestream/device_window.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert not re.findall(r"edge_band\(\s*cfg\s*\)", text), name
