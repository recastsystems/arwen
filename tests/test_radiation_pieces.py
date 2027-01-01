"""Narrower pieces of a radiation scheme, where no road takes the run with the default ones.

Breakage: RRTM/Dudhia with 300 levels was refused on 8 and 12 GB cards at every size. Its 3,125 columns at once take
6 GB, in a tile as in the whole domain. With column_chunk = 512 in the file the same forecast ran on both cards.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import pytest

from gpuwm.config import DEFAULT_COLUMN_CHUNK, RunConfig
from gpuwm.core import preflight as pf, streaming
from gpuwm.experiment import experiment_config_document, experiment_from_run_config

MIB = 1 << 20
OFF_BY_HAND = streaming.StreamingOptions(mode="off")


@pytest.fixture(autouse=True)
def fast_steps(monkeypatch):
    """The process as the doors run a forecast by default; the strict modes keep an older price for tiles."""
    from gpuwm import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    for name in ("GPUWM_WRF_EXACT", "GPUWM_FWD_SPEED_ALL", "GPUWM_NO_MEMORY_GATE"):
        monkeypatch.delenv(name, raising=False)


def _exp(nz=300, nx=150, ny=130, lw=1, sw=1, tiles="auto", **run):
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=3000.0, dy=3000.0, ztop=20000.0, dt=15.0, run_seconds=3600.0, moist=True,
                    moist_cq=True, mp_physics=8, bl_pbl_physics=1, sf_sfclay_physics=1, sf_surface_physics=2,
                    ra_lw_physics=lw, ra_sw_physics=sw, specified=True, **run)
    exp = experiment_from_run_config(cfg, datetime(2023, 3, 31, 18))
    # Without a model top (0 Pa) this longwave has no price.
    exp = replace(exp, vertical=replace(exp.vertical, p_top=5000.0))
    return exp if tiles is None else replace(exp, tiles=streaming.StreamingOptions(mode=tiles))


def _card(mib):
    # An RTX 5080: the kernels' stack goes with the number of processors.
    return streaming.planner_machine(vram_bytes=mib * MIB, name="test card", device_profile=replace(
        pf.MEASURED_LOCAL_MEMORY_PROFILE, multiprocessor_count=84))


def _starts(mib):
    return lambda exp: streaming.run_starts(exp, machine=_card(mib))


@pytest.mark.parametrize("mib", (8000, 12000))
def test_a_deep_run_that_no_road_takes_gets_the_widest_pieces_that_have_one(mib):
    exp, said = _exp(), []
    assert not _starts(mib)(exp)
    fitted = streaming.radiation_pieces_that_run(exp, _starts(mib), log=said.append)
    assert fitted.column_chunk < DEFAULT_COLUMN_CHUNK and fitted.column_chunk_by == "card"
    assert _starts(mib)(fitted)
    wider = fitted.column_chunk * 2 + 1             # the step before: 3125, 1562, 781, 390 ...
    assert not _starts(mib)(replace(exp, column_chunk=wider))
    # One sentence, with the number of columns and the key that sets it by hand.
    assert len(said) == 1 and f"{fitted.column_chunk:,} columns at once" in said[0] and "column_chunk" in said[0]


def test_a_run_that_starts_today_is_the_same_object():
    """Its width, its road and its speed stay: whole, and in tiles with the default pieces."""
    whole, tiled = _exp(nz=49), _exp(nz=129, nx=200, ny=160)
    assert streaming.radiation_pieces_that_run(whole, _starts(12000), log=None) is whole
    assert not streaming.run_starts(replace(tiled, tiles=OFF_BY_HAND), machine=_card(8000))
    assert streaming.radiation_pieces_that_run(tiled, _starts(8000), log=None) is tiled


def test_a_run_on_all_of_the_free_card_stays_too():
    """400 x 400 x 129 on 8 GB runs in tiles there; narrower pieces would give it another road, and nobody asked."""
    tiled = _exp(nz=129, nx=400, ny=400)
    decided = streaming.cold_single_domain_decision(
        tiled, machine=_card(8000), options=streaming.options_for_domain(tiled.root, tiled.tiles),
        estimate=streaming.cold_single_domain_admission(tiled, machine=_card(8000), options=tiled.tiles))
    assert decided.detail.get("margin_budget_bytes")
    assert streaming.radiation_pieces_that_run(tiled, _starts(8000), log=None) is tiled


def test_a_file_that_names_no_road_gets_the_width_of_the_tiles():
    """Tiles with the default pieces come before narrower pieces, whether the door goes in tiles by itself or not."""
    tiled = _exp(nz=129, nx=200, ny=160, tiles=None)
    assert streaming.run_starts(tiled, machine=_card(8000))
    assert streaming.radiation_pieces_that_run(tiled, _starts(8000), log=None) is tiled
    unnamed, named = (streaming.radiation_pieces_that_run(_exp(tiles=mode), _starts(12000), log=None)
                      for mode in (None, "auto"))
    assert unnamed.column_chunk == named.column_chunk < DEFAULT_COLUMN_CHUNK
    # Tiles ruled out by hand: the widest pieces with which it fits whole.
    whole = streaming.radiation_pieces_that_run(
        replace(_exp(), tiles=OFF_BY_HAND), _starts(12000), log=None)
    assert whole.column_chunk < named.column_chunk


def test_a_scheme_without_fixed_pieces_is_not_asked():
    exp = _exp(lw=4, sw=4, ra_rrtmg_variant="rrtmg_legacy")

    def never(_exp):
        raise AssertionError("asked")
    assert streaming.radiation_pieces_that_run(exp, never) is exp


def test_a_number_from_the_file_stays():
    exp = replace(_exp(), column_chunk_by="config")
    assert streaming.radiation_pieces_that_run(exp, _starts(8000), log=None) is exp


def test_a_run_that_no_width_lifts_is_refused_as_before():
    exp = _exp()
    assert streaming.radiation_pieces_that_run(exp, lambda _exp: False, log=None) is exp


def test_the_file_is_remembered_as_the_one_who_chose(tmp_path):
    from gpuwm.experiment import load_experiment
    from test_experiment import _write
    assert load_experiment(_write(tmp_path)).column_chunk_by == "default"
    named = _write(tmp_path, experiment=f"restart_interval_s = 0.0\ncolumn_chunk = {DEFAULT_COLUMN_CHUNK}")
    assert load_experiment(named).column_chunk_by == "config"


def test_a_checkpoint_is_not_bound_to_the_width_the_card_chose():
    from gpuwm.core.model import restart_identity_payload
    exp = _exp()
    card = replace(exp, column_chunk=390, column_chunk_by="card")
    assert restart_identity_payload(card) == restart_identity_payload(exp)
    assert "column_chunk_by" not in experiment_config_document(exp)
    # A number the file names binds as before.
    named = replace(exp, column_chunk=390, column_chunk_by="config")
    assert restart_identity_payload(named) != restart_identity_payload(exp)


def test_a_nest_in_a_tree_is_asked_too():
    root = _exp(nz=300, nx=100, ny=100, tiles=None)
    nest = replace(root.root, grid_id=2, parent_id=1, i_parent_start=30, j_parent_start=30, parent_grid_ratio=3,
                   run=replace(root.root.run, nx=120, ny=120, dx=1000.0, dy=1000.0, dt=5.0, grid_id=2))
    tree = replace(root, domains=(root.root, nest))
    # With the default pieces it starts from 14,134 MiB on, its nest in tiles, and with the next narrower ones from 10,757 on.
    assert not _starts(12000)(tree)
    fitted = streaming.radiation_pieces_that_run(tree, _starts(12000), log=None)
    assert fitted.column_chunk == 1562 and _starts(12000)(fitted)


def test_the_check_names_the_pieces_the_run_takes(tmp_path, capsys):
    """The page and the run ask one function: same width, same sentence, and no refusal."""
    from types import SimpleNamespace
    exp = _exp(tiles=None)
    args = SimpleNamespace(column_chunk=None, alloc=False)
    seen = []

    def page(again):
        seen.append(pf._with_the_cards_pieces(again, exp))
        return 0
    old, pf._check_main = pf._check_main, page
    try:
        assert pf._check_main_at_the_cards_pieces(args, exp, _card(12000), None, None) == 0
        assert args._radiation_pieces is None
        named = SimpleNamespace(column_chunk=3125, alloc=False)
        assert pf._check_main_at_the_cards_pieces(named, exp, _card(12000), None, None) is None
    finally:
        pf._check_main = old
    run = streaming.radiation_pieces_that_run(
        streaming.streams_when_the_card_cannot_hold_it(exp, machine=_card(12000), log=lambda _line: None),
        _starts(12000), log=None)
    assert seen[0].column_chunk == run.column_chunk < DEFAULT_COLUMN_CHUNK
