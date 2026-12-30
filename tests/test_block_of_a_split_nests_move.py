"""The block a split nest is built again in at a move: as large as what is built, cut to the card, and let go."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

GIB = 2.0 ** 30
ROOT = Path(__file__).resolve().parents[1]


def _nest(nx, ny):
    from gpuwm.experiment import load_experiment

    run = load_experiment(ROOT / "configs" / "gfs_wrf_hierarchy_proof.toml").domains[1].run
    return replace(run, nx=nx, ny=ny)


def test_the_block_holds_three_slabs_and_neither_a_step_nor_a_radiation_call():
    from gpuwm.core.streamed_relocation import MOVE_BLOCK_FIXED_BYTES, ranked_reconstruction_price
    from gpuwm.core.streaming import radiation_footprint

    small, large = _nest(150, 132), _nest(300, 300)
    for cfg, window, most in ((small, 95*132, 0.25), (large, 170*300, 0.75)):
        rows, size = ranked_reconstruction_price(cfg, window)
        store = radiation_footprint(cfg).store_bytes_per_cell * cfg.nx * rows * cfg.nz
        assert 3*store + MOVE_BLOCK_FIXED_BYTES < size < most*GIB and size % 512 == 0
        thin = ranked_reconstruction_price(cfg, window, rows=8)
        assert thin[0] == 8 < rows and thin[1] < size


def _reconstruction(monkeypatch, free_bytes):
    from gpuwm.core.streamed_relocation import RankedChildReconstruction, ranked_reconstruction_price

    cfg = _nest(150, 132)
    monkeypatch.setattr(RankedChildReconstruction, "_free_on_first_card", lambda self: int(free_bytes))
    one = object.__new__(RankedChildReconstruction)
    one._window_columns, one.cards = 95*132, (0, 1)
    one.rows_per_slab, one.device_budget_bytes = ranked_reconstruction_price(cfg, one._window_columns)
    return one, SimpleNamespace(cfg=SimpleNamespace(run=cfg, grid_id=2))


def test_a_card_with_less_free_gets_thinner_slabs(monkeypatch):
    from gpuwm.core.streamed_relocation import ranked_reconstruction_price

    cfg = _nest(150, 132)
    rows, size = ranked_reconstruction_price(cfg, 95*132)
    thin = ranked_reconstruction_price(cfg, 95*132, rows=8)
    one, node = _reconstruction(monkeypatch, size)
    one._cut_to_free(node)
    assert (one.rows_per_slab, one.device_budget_bytes) == (rows, size)
    one, node = _reconstruction(monkeypatch, thin[1])
    one._cut_to_free(node)
    assert (one.rows_per_slab, one.device_budget_bytes) == thin


def test_a_card_without_room_for_the_thinnest_slab_says_so(monkeypatch):
    from gpuwm.core.streaming import StreamingRefused

    one, node = _reconstruction(monkeypatch, 4*2**20)
    with pytest.raises(StreamingRefused, match=r"d02 cannot move: building it again takes 0\.\d\d GiB in one piece on card 0"):
        one._cut_to_free(node)


def test_a_nest_that_leaves_empties_the_tables_whoever_holds_them():
    from gpuwm.core.nest import NestCoupler
    from gpuwm.core.nest_interp import register_nest

    def reg(place):
        made = register_nest(nri=3, nrj=3, i_parent_start=place, j_parent_start=place, child_nx=30, child_ny=30,
                             parent_nx=60, parent_ny=60, wrapper="bdy")
        made._device["ci"] = np.zeros(30)
        return made

    now, before = reg(20), reg(17)
    coupler = object.__new__(NestCoupler)
    coupler.registrations, coupler._force_window_registrations = {"m": now}, (before,)
    tables = now._device, before._device
    coupler.let_tables_go()
    assert tables == ({}, {})
    del coupler._force_window_registrations
    coupler.let_tables_go()


def test_the_owner_of_what_is_left_has_a_name():
    from gpuwm.ingest.reconstruction_store import _holders

    class Tables:
        pass

    class Coupler:
        pass

    Tables.__module__ = Coupler.__module__ = "gpuwm.core.nest"
    thing, tables, coupler = [np.zeros(3)], Tables(), Coupler()
    tables.device = {"ci": thing}
    coupler.held = (tables,)
    name, *more = _holders([thing])
    assert not more, (name, more)
    assert "ci" in name and "device" in name and "held" in name
    assert name.index("Tables") < name.index("Coupler")


def test_a_move_that_leaves_something_names_the_size_and_searches_nothing(monkeypatch, capfd):
    import gc
    from gpuwm.core.streamed_relocation import OWNERS_ENV, StreamedChildReconstruction

    class Block:
        pool = SimpleNamespace(total_bytes=lambda: 3*2**29)

        def __init__(self):
            self.asked = 0

        def left(self):
            return 12616*1024

        def owners(self):
            self.asked += 1
            return ("[ci] < NestRegistration._device < NestCoupler",)

    move, node = object.__new__(StreamedChildReconstruction), SimpleNamespace(cfg=SimpleNamespace(grid_id=2))
    move.reservation = block = Block()
    monkeypatch.delenv(OWNERS_ENV, raising=False)

    def search(*things):
        raise AssertionError("a move went through every object of the process")

    with monkeypatch.context() as patch:
        patch.setattr(gc, "get_objects", search)
        patch.setattr(gc, "get_referrers", search)
        move._tell_what_is_left(node)
    said = capfd.readouterr().err
    assert "nest move: 12616 KiB of a place d02 has left stay on the card, and with them the 1.50 GiB they lie in" in said
    assert (block.asked, move.left_behind, move.left_owners) == (0, 12616*1024, ())
    monkeypatch.setenv(OWNERS_ENV, "1")
    move._tell_what_is_left(node)
    assert block.asked == 1 and "held by [ci] < NestRegistration" in capfd.readouterr().err


def test_the_search_goes_through_the_process_once_for_each_step_up(monkeypatch):
    """However much is left: a pass for each of 351 holders took 76 s of a move."""
    import gc
    from gpuwm.ingest import reconstruction_store

    class Table:
        pass

    Table.__module__ = "gpuwm.core.ruc_gpu"
    things, passes = [np.zeros(1) for _ in range(300)], []
    tables = [Table() for _ in things]
    for number, (table, thing) in enumerate(zip(tables, things)):
        setattr(table, f"held{number}", [thing])
    everyone = gc.get_referrers
    monkeypatch.setattr(reconstruction_store.gc, "get_referrers", lambda *asked: passes.append(len(asked)) or everyone(*asked))
    names = reconstruction_store._holders(things)
    assert len(passes) <= 9 and passes[0] == 300
    assert {name.split(" < ")[0] for name in names} >= {f"Table.held{number}" for number in range(300)}, names[:5]
