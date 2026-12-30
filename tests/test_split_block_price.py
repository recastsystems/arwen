"""The price of one card's block of a split main domain ([devices]) against what the cards held."""
from __future__ import annotations

from dataclasses import replace

import pytest

from gpuwm.core import devices_memory as dm, preflight as pf
from gpuwm.core.devices import DeviceOptions
from tests.test_root_tile_price import MIB, RTE, _experiment, fast  # noqa: F401

#: What `gpuwm domain --physics-choices {"microphysics": "nssl2-mp18"}` wrote for those runs, as far as it takes memory.
SEVERE = {**RTE, "num_soil_layers": 9, "mp_physics": 18, "bl_pbl_physics": 5, "bl_mynn_version": "gsd_41", "sf_sfclay_physics": 5,
          "sf_surface_physics": 3, "ruc_snow": "wrf_45", "ruc_soilprop": "wrf_45", "uh_layers": 1,
          "enable_severe_diagnostics": True, "diff_6th_slopeopt": 1, "use_adaptive_time_step": True, "zadvect_implicit": 1,
          "h_sca_adv_order": 5, "v_sca_adv_order": 5, "v_mom_adv_order": 5, "terrain_opt": 1, "hypsometric_opt": 2,
          # Without these the priced domain is not the one that ran: its rims were two columns narrower and it had no work
          # arrays for the sixth-order filter's edge, 122 MiB a card at 376 x 376 on two cards.
          "diff_6th_form": "noaa_wrf39", "diff_6th_factor": 0.08, "diff_6th_factor2": 0.04, "mix_full_fields": False,
          "target_cfl": 2.5, "target_hcfl": 1.1, "max_time_step": 12, "w_crit_cfl": 2.2, "terrain_clock": "pinned",
          "emdiv": 0.01, "smdiv": 0.1, "epssm": 0.5, "nz": 50, "eta_levels": [round(1.0 - (k / 50) ** 1.3, 5) for k in range(51)]}
RTX_5080 = ("NVIDIA GeForce RTX 5080", 84, 1536)
#: Free on each RTX 5080 before the run, as the check read it.
FREE = 15626 * MIB

#: ``(grid, spacing, cards, columns the boundary layer walked, card held)``, MiB by nvidia-smi, 29 Dec 2026, gpuwm 3.1.4,
#: RTX 5080 cards, NSSL, MYNN, RUC and RTE+RRTMGP at 50 levels, whole forecasts over radiation, frames and a checkpoint.
READINGS = (
    ((376, 376, 1000.0), 2, 98304, (7118, 7130)),
    ((376, 376, 1000.0), 3, 65536, (5548, 5676, 5556)),
    ((376, 376, 1000.0), 4, 49152, (4244, 4236, 4236, 4236)),
    ((920, 1000, 1000.0), 4, 8192, (12582, 12544, 12544, 12544)),
    ((920, 1000, 1000.0), 4, 65536, (12912, 12832, 12832, 12832)),
    # With the memory check on, over the hour, a checkpoint at 18:55 and carried on from it; 92,160 columns on average.
    ((920, 1000, 1000.0), 4, 90112, (13212, 13292, 13292, 13292)),
    ((920, 1000, 1000.0), 8, 90112, (9030, 9020, 9108, 9108, 9022, 9022, 8932, 8932)),
    ((1796, 1056, 3000.0), 8, 32768, (13250, 13276, 13278, 13098, 13096, 13276, 13278, 13098)),
)


def _price(tmp_path, grid, cards, *, width=None, budget=None, **options):
    exp = replace(_experiment(tmp_path, SEVERE, {}, grid), devices=DeviceOptions(count=cards))
    profile = pf.DeviceLocalMemoryProfile(*RTX_5080, compile_platform=("120", "13.4.92"))
    return dm.estimate_devices(exp, profiles=dict.fromkeys(range(cards), profile), mynn_width=width,
                               budgets=None if budget is None else dict.fromkeys(range(cards), budget), **options)


@pytest.mark.parametrize("grid, cards, width, held", READINGS, ids=[f"{r[0][0]}x{r[0][1]} on {r[1]}, {r[2]}" for r in READINGS])
def test_a_block_is_priced_near_what_its_card_held(tmp_path, fast, grid, cards, width, held):  # noqa: F811
    # Breakage: the ledger, every slot beside the others times 1.19, asked 1.3 to 1.6 times these figures.
    for row, read in zip(_price(tmp_path, grid, cards, width=width)["cards"], held):
        whole = row["total_bytes"] - row["frame_snapshot_bytes"]
        assert read <= whole / MIB
        # The context, the tables and the first card's room are a fifth of what a block of 188 x 188 holds.
        assert row["minimum_bytes"] / MIB <= (1.13 if read > 5000 else 1.2) * read
        # What the card must hold is the price less the blocks the pool can give back, and nothing else.
        assert 0 < whole - row["minimum_bytes"] <= 1280 * MIB


@pytest.mark.parametrize("grid, cards", [((920, 1000, 1000.0), 4), ((1796, 1056, 3000.0), 8)])
def test_a_domain_that_ran_is_let_in(tmp_path, fast, grid, cards):  # noqa: F811
    # Breakage: 17.2 and 19.1 GiB a card were asked for runs that held 12.9 and 13.3.
    priced = _price(tmp_path, grid, cards, budget=FREE)
    assert not dm.devices_gate(priced, budgets=dict.fromkeys(range(cards), FREE))["refuse"]
    assert all(row["frame_snapshot_bytes"] <= max(0, FREE - row["required_bytes"]) for row in priced["cards"])
    ledger, table = (_price(tmp_path, grid, cards, block_table=table)["cards"] for table in (False, True))
    assert all(new["minimum_bytes"] < 0.9 * old["minimum_bytes"] for new, old in zip(table, ledger))


def test_the_check_prices_the_block_the_run_takes(tmp_path, fast):  # noqa: F811
    # Breakage: `gpuwm check` asked 30 % more for the boundary layer's block than the run it checks, which walks it
    # fused: 2,215 MiB for 76,328 columns where a card held 1,697 (376 x 376 x 50, two blocks), 540 MiB a card.
    from gpuwm.core import arwen_plus
    grid = (376, 376, 1000.0)
    exp = _experiment(tmp_path, SEVERE, {}, grid)
    prices = lambda: [row["total_bytes"] for row in _price(tmp_path, grid, 2, width=98304)["cards"]]
    with arwen_plus.priced_for(exp):                      # as the run has it settled
        run = prices()
    assert prices() == pytest.approx(run, rel=1e-3)


def test_the_walk_of_the_boundary_layer_follows_the_free_memory(tmp_path, fast):  # noqa: F811
    # Breakage: 8,192 columns were kept on every card whose price was over its budget, 374 ms a step for 271.
    narrowest = min(dm_widths())
    wide = _price(tmp_path, (920, 1000, 1000.0), 4, budget=FREE)
    assert min(rank["mynn_column_chunk"] for rank in wide["rank_shapes"]) >= 65536
    # Over the budget, a width is taken only where it asks for no more than the narrowest does.
    tight = _price(tmp_path, (920, 1000, 1000.0), 4, budget=FREE // 2)
    at = {width: _price(tmp_path, (920, 1000, 1000.0), 4, width=width)["cards"][0]["resident_bytes"]
          for width in (narrowest, *{rank["mynn_column_chunk"] for rank in tight["rank_shapes"]})}
    assert max(at.values()) == at[narrowest]


def dm_widths():
    from gpuwm.core.mynn_pbl_scratch import mynn_rank_chunk_candidates
    return mynn_rank_chunk_candidates(50)


def test_other_runs_keep_the_ledger(tmp_path, fast, monkeypatch):  # noqa: F811
    split = ((920, 1000, 1000.0), 4)
    table = _price(tmp_path, *split)["cards"][0]["minimum_bytes"]
    ledger = _price(tmp_path, *split, block_table=False)["cards"][0]["minimum_bytes"]
    assert table < ledger
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    strict = _price(tmp_path, *split)["cards"][0]["minimum_bytes"]
    assert strict == _price(tmp_path, *split, block_table=False)["cards"][0]["minimum_bytes"] > table
