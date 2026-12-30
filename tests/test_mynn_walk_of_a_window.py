"""How many columns of MYNN a window walks at a time: the plan prices and chooses it, and every buffer takes it."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm.core import mynn_pbl_scratch as mynn, streaming
from tests.test_root_tile_price import HRRR, MIB, _model, fast  # noqa: F401
from tilestream import autoplan

GRID = (700, 630, 3000.0)
RATES = autoplan.TransferRates(h2d=10., d2h=15.5, h2d_pitch=45., d2h_pitch=21., h2d_seam=17., d2h_seam=4.8,
                               duplex=12.4, device_copy=610.)


@pytest.fixture(autouse=True)
def own_width(monkeypatch):
    monkeypatch.delenv(mynn.MYNN_PBL_COLUMN_CHUNK_ENV, raising=False)
    monkeypatch.setattr(mynn, "_RESOLVED", {})
    monkeypatch.setattr(mynn, "_PINNED", None)


def _plan(model, gib):
    # An empty card at the start: the plan reads its own processors and memory and nothing else.
    context = SimpleNamespace(experiment=model.experiment)
    model = replace(model, options=replace(model.options, resident_context=context))
    machine = autoplan.Machine(int(gib * 1024 * MIB), 64 * 1024 * MIB, transfer_rates=RATES)
    fp = replace(autoplan.footprint_for(model.cfg), prepared_memory=model)
    from tilestream.harness import halo_radius
    return autoplan.balanced_root_plan(model.cfg, model.options, machine, fp, halo_radius(model.cfg))


def test_the_walks_of_a_window_are_equal_pieces_up_to_what_fills_the_card():
    cfg = SimpleNamespace(bl_pbl_physics=5, nz=49)
    walks = autoplan.mynn_walks(cfg, 86_580, 70)
    assert walks[0][0] is None
    widths = [width for width, _ in walks[1:]]
    assert widths == sorted(widths) and all(width % 32 == 0 and width > 8192 for width in widths)
    # No piece is a short remainder, and what is lost falls with the width.
    assert all(86_580 % width == 0 or 86_580 % width > .98 * width for width in widths)
    lost = [loss for _, loss in walks]
    assert lost == sorted(lost, reverse=True) and lost[-1] < .1 * lost[0]
    # A larger card is filled by wider pieces only; another boundary layer has no walk.
    assert autoplan.mynn_walks(cfg, 86_580, 170)[-1][0] > widths[-1]
    assert autoplan.mynn_walks(SimpleNamespace(bl_pbl_physics=1, nz=49), 86_580) == ((None, 0.),)
    # Beside a second window half the card is enough; more only holds that window's kernels up.
    pair = autoplan.mynn_walks(cfg, 86_580, 70, 2)
    assert 15_050 <= pair[-1][0] < 20_000 and pair[-1][1] == 0


def test_a_width_somebody_asked_for_is_the_only_one(monkeypatch):
    monkeypatch.setenv(mynn.MYNN_PBL_COLUMN_CHUNK_ENV, "8192")
    assert len(autoplan.mynn_walks(SimpleNamespace(bl_pbl_physics=5, nz=49), 86_580)) == 1


@pytest.mark.parametrize("gib", (7.5, 10., 12., 15.2))
def test_the_plan_prices_the_width_it_chooses(tmp_path, fast, gib):  # noqa: F811
    model = _model(tmp_path, "RTX 5070 Ti", HRRR, {}, GRID)
    plan = _plan(model, gib)
    detail, (wx, wy) = plan["detail"], plan["detail"]["balanced_window"]
    width = detail.get("mynn_columns")
    sized = replace(model.with_mynn_width(width), edge_way=detail["edge_data"])
    price = sized.vram_bytes(wx * wy * model.nz, plan["nbuffers"], (wx, wy))
    # The search prices rows padded to whole cache lines beside it, 20 MiB a buffer.
    assert 0 <= plan["resident_bytes"] - price - detail.get("card_home_bytes", 0) < 24 * MIB * plan["nbuffers"]
    assert plan["resident_bytes"] <= plan["budget_bytes"]
    if gib >= 10:
        assert width and width > mynn.MYNN_PBL_COLUMN_CHUNK_MINIMUM


def test_a_wider_walk_costs_little_beside_the_land_scheme(tmp_path, fast):  # noqa: F811
    # Its block and the land scheme's are one: 16,384 columns for 8,192 take 233 MiB a buffer at most, not the 446 that
    # its slots are listed with. (Where the radiation or cumulus works in the block too, it is wide enough already.)
    model = _model(tmp_path, "RTX 5070 Ti", HRRR, {}, GRID)
    window = (370, 234)
    price = lambda m: m.vram_bytes(window[0] * window[1] * m.nz, 2, window)
    assert 0 < price(model.with_mynn_width(16384)) - price(model) < 2 * 240 * MIB
    assert price(model.with_mynn_width(None)) == price(model)


def test_every_buffer_is_bound_to_the_width_of_the_plan(monkeypatch):
    bound = []
    monkeypatch.setattr(mynn, "bind_mynn_rank_chunk", lambda tile, cfg, width: bound.append((tile, width)))

    def factory(tile_cfg, shared=None):
        return ("tile", tile_cfg, shared)

    factory._supports_shared = True
    wide = streaming._walking_mynn_at(factory, 28864)
    assert wide("cfg", shared=3) == ("tile", "cfg", 3) and bound == [(("tile", "cfg", 3), 28864)]
    assert wide._supports_shared and streaming._walking_mynn_at(factory, None) is factory


def test_the_card_of_the_plan_says_how_wide_a_walk_may_be(tmp_path, fast):  # noqa: F811
    small, large = (_model(tmp_path, card, HRRR, {}, GRID) for card in ("RTX 5070 Ti", "RTX 5090"))
    assert autoplan._processors(SimpleNamespace(prepared_memory=small)) == 70
    assert autoplan._processors(SimpleNamespace(prepared_memory=large)) == 170


def _whole(monkeypatch, free_gib, *, price=lambda width: 10 * 1024 * MIB, processors=70):
    from gpuwm.core import arwen_plus, preflight
    monkeypatch.setattr(arwen_plus, "on", lambda name: True)
    monkeypatch.setattr(mynn, "resolve_mynn_column_chunk", lambda nz: 15360)
    pinned = []
    monkeypatch.setattr(mynn, "pin_mynn_column_chunk", pinned.append)
    monkeypatch.setattr(preflight, "admission_estimate", lambda exp, *, mynn_column_chunk, **_:
                        SimpleNamespace(peak_envelope_bytes=price(mynn_column_chunk)))
    run = SimpleNamespace(bl_pbl_physics=5, nz=49, nx=480, ny=416)
    exp = SimpleNamespace(domains=(SimpleNamespace(run=run),), root=SimpleNamespace(run=run), tiles=None)
    machine = SimpleNamespace(vram_bytes=int(free_gib * 1024 * MIB),
                              device_profile=SimpleNamespace(multiprocessor_count=processors))
    lines = []
    return streaming.widen_resident_mynn(exp, machine=machine, log=lines.append), pinned, lines


def test_a_whole_domain_walks_wider_where_the_card_has_the_room(monkeypatch):
    width, pinned, lines = _whole(monkeypatch, 15.2)
    assert width == 32768 and pinned == [32768] and "32,768" in lines[0]


def test_a_whole_domain_keeps_its_width_on_a_full_card(monkeypatch):
    assert _whole(monkeypatch, 10.2) == (None, [], [])


def test_a_whole_domain_takes_the_width_between_that_fits(monkeypatch):
    width, pinned, _ = _whole(monkeypatch, 11, price=lambda width: (10 * 1024 + (width - 15360) // 16) * MIB)
    assert width == 20480 and pinned == [20480]
