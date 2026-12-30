"""The price of an ordinary root in tiles against what the card held (gpuwm.core.root_tile_price)."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from gpuwm.core import preflight as pf, root_tile_price as root, streaming
from gpuwm.core.prepared_tile_memory import PreparedTileMemory
from gpuwm.experiment import load_experiment

MIB = 1 << 20
CARDS = {"RTX 5070 Ti": ("NVIDIA GeForce RTX 5070 Ti", 70, 1536), "RTX 5090": ("NVIDIA GeForce RTX 5090", 170, 1536)}

SHARED = {"nz": 49, "eta_levels": [round(1.0 - (k / 49) ** 1.3, 5) for k in range(50)], "ztop": 20000.0, "p_top": 5000.0, "hybrid_opt": 2, "etac": 0.2, "base_temp": 290.0,
          "time_step_sound": 4, "h_sca_adv_order": 5, "moist_adv_opt": 1, "w_damping": 1, "damp_opt": 3, "zdamp": 5000.0,
          "dampcoef": 0.2, "khdif": 0.0, "kvdif": 0.0, "spec_zone": 1, "relax_zone": 4, "nwp_diagnostics": 1,
          "diff_6th_opt": 2, "km_opt": 4, "moist": True, "ra_physics": 0, "ra_lw_physics": 4, "ra_sw_physics": 4,
          "top_lid": False, "map_proj": 1}
HRRR = {"mp_physics": 28, "aer_init_opt": 1, "wif_input_opt": 1, "bl_pbl_physics": 5, "bl_mynn_version": "gsd_41",
        "bl_mynn_mixlength": 2, "sf_sfclay_physics": 5, "sf_surface_physics": 3, "num_soil_layers": 9,
        "ra_rrtmg_variant": "rrtmg_legacy", "wrf_rrtmg_compatibility": "wrf-rrtmg-4-4-legacy-v1", "scalar_pblmix": 1,
        "thompson_fork_snow_fall": "wrf_39_noaa", "thompson_version": "wrf_39_noaa", "sf_lake_physics": 1, "gwd_opt": 3,
        "aer_opt": 3, "fractional_seaice": 1, "mosaic_lu": 1, "mosaic_soil": 1, "ruc_snow": "wrf_45"}
RTE = {"ra_rrtmg_variant": "rte-rrtmgp", "wrf_rrtmg_compatibility": "wrf-rrtmg-4-4-to-rte-rrtmgp-v2", "num_soil_layers": 4}
GRELL_FREITAS = {"cu_physics": 3, "cudt_minutes": 0.0, "clos_choice": 10}
NOAHMP = {**RTE, "mp_physics": 8, "bl_pbl_physics": 1, "sf_sfclay_physics": 91, "sf_surface_physics": 4}
MYJ = {**RTE, "mp_physics": 28, "aer_init_opt": 1, "wif_input_opt": 1, "bl_pbl_physics": 2, "sf_sfclay_physics": 2, "sf_surface_physics": 2}

#: ``(name, card, suite, domain keys, grid, window, buffers, pool given out, card held)``, MiB, read 29 Dec 2026 on
#: forecasts of the packed engine from their first radiation call on; the last column is the card's own reading, on the
#: RTX 5070 Ti less the 232 MiB it showed before the run. The last column is the block of edge data in that pool, from the
#: run's own list of blocks (named beside it): those runs still kept four sides for every window.
READINGS = (
    ("HRRR suite 3 km", "RTX 5070 Ti", HRRR, {}, (700, 630, 3000.0), (202, 234), 2, 5692, 7246, 294.3),  # mem-hrrr-a.mem
    ("HRRR suite 3 km", "RTX 5090", HRRR, {}, (700, 630, 3000.0), (202, 234), 2, 6438, 8740, 294.3),  # m3x-mem-175,210,2.mem
    ("HRRR suite 3 km, large windows", "RTX 5090", HRRR, {}, (700, 630, 3000.0), (368, 333), 2, 12134, 14046, 157.7),  # m3x-mem-350,315,2.mem
    ("HRRR suite and Grell-Freitas 12 km", "RTX 5070 Ti", HRRR, GRELL_FREITAS, (434, 348, 12000.0), (173, 195), 2, 7825, 10391, 124.2),  # mem-12.mem
    ("Noah-MP, YSU and Grell-Freitas 12 km", "RTX 5070 Ti", NOAHMP, GRELL_FREITAS, (442, 354, 12000.0), (242, 354), 1, 6078, 8780, 53.7),  # mem-k12-noahmp.mem
    ("Noah, MYJ and Grell-Freitas 12 km", "RTX 5070 Ti", MYJ, GRELL_FREITAS, (430, 344, 12000.0), (236, 344), 1, 6379, 9041, 65.2),  # mem-k12-myj.mem
)


def _experiment(tmp_path, suite, domain, grid):
    nx, ny, dx = grid
    rows = ["[experiment]", 'name = "price"', "start_time = 2024-05-21T18:00:00", "run_seconds = 3600.0", "spec_bdy_width = 5",
            "restart_interval_s = 0.0", "feedback = 0", "smooth_option = 0", "blend_width = 5",
            "[projection]", 'map_proj = "lambert"', "ref_lat = 40.0", "ref_lon = -97.0", "truelat1 = 38.5", "truelat2 = 38.5",
            "stand_lon = -97.5", "[shared]"]
    rows += [f"{key} = {json.dumps(value)}" for key, value in {**SHARED, **suite}.items()]
    own = {"grid_id": 1, "parent_id": 0, "i_parent_start": 1, "j_parent_start": 1, "parent_grid_ratio": 1,
           "parent_time_step_ratio": 1, "nx": nx, "ny": ny, "time_step": round(dx / 200), "dx": dx, "specified": True,
           "nested": False, "history_interval_s": 900.0, "radt": 15.0, "cu_physics": 0, **domain}
    rows += ["[[domain]]"] + [f"{key} = {json.dumps(value)}" for key, value in own.items()]
    path = tmp_path / "price.toml"
    path.write_text("\n".join(rows) + "\n")
    return load_experiment(path)


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    for name in ("GPUWM_RRTMGP_COLUMN_CHUNK", "GPUWM_MYNN_COLUMN_CHUNK"):
        monkeypatch.delenv(name, raising=False)


def _model(tmp_path, card, suite, domain, grid):
    exp = _experiment(tmp_path, suite, domain, grid)
    exp = replace(exp, tiles=streaming.StreamingOptions(mode="on"))
    profile = pf.DeviceLocalMemoryProfile(*CARDS[card], compile_platform=("120", "13.4.92"))
    return PreparedTileMemory(exp, profile, 1, options=exp.tiles)


@pytest.mark.parametrize("name, card, suite, domain, grid, window, buffers, given, held, edges", READINGS,
                         ids=[f"{row[0]}, {row[1]}" for row in READINGS])
def test_the_price_covers_what_the_card_held_and_little_more(tmp_path, fast, monkeypatch, name, card, suite, domain, grid,
                                                             window, buffers, given, held, edges):
    # Breakage: a price far above the card's own reading leaves it half empty and cuts the domain into more windows than
    # it needs; one below it ends the run in its first steps.
    # The readings are of windows that handed each other nothing; tilestream/test_window_bands.py holds the price of that.
    monkeypatch.setattr(PreparedTileMemory, "window_bands_bytes", lambda self, nx, ny, sized=True: 0)
    model = _model(tmp_path, card, suite, domain, grid)
    assert model.root_route
    cells = window[0] * window[1] * model.nz
    terms = model.terms(cells, buffers, window)
    # Edge data are priced at their own size, so reading and price are compared without them.
    own = root.shared_terms(model, *window)["forcing_bank_bytes"] / MIB
    assert given - edges <= terms["pool_bytes"] / MIB - own <= 1.08 * (given - edges)
    assert held - edges <= terms["vram_bytes"] / MIB - own <= 1.15 * (held - edges)
    # The rows a refusal prints add up to the total, and the search's own bound is never under the window's price.
    assert terms["vram_bytes"] == model.vram_bytes(cells, buffers, window)
    assert model.vram_bytes(cells, buffers) >= model.vram_bytes(cells, buffers, window)
    outside = sum(value for key, value in terms.items() if key in (
        "fixed/cuda_context_bytes", "fixed/local_memory_bytes", "fixed/kernel_code_bytes", "fixed/cumulus_heap_bytes",
        "fixed/cumulus_stack_bytes"))
    assert terms["pool_with_headroom_bytes"] + outside == terms["vram_bytes"]


THOMPSON = {**RTE, "num_soil_layers": 9, "mp_physics": 8, "bl_pbl_physics": 5, "bl_mynn_version": "gsd_41", "sf_sfclay_physics": 5,
            "sf_surface_physics": 3, "ruc_snow": "wrf_45", "moist_cq": True}
#: What those forecasts had beside their physics, each with fields of its own.
AS_RUN = {"use_adaptive_time_step": True, "zadvect_implicit": 1, "w_crit_cfl": 2.2, "uh_layers": 1, "diff_6th_slopeopt": 1,
          "diff_6th_form": "noaa_wrf39", "diff_6th_factor2": 0.04}
#: ``(name, suite, domain keys, grid, window, halo, way of the edge data, columns MYNN solves at once, blocks of
#: Grell-Freitas, fields kept on the card, most card memory read, the price those runs had)``, MiB: forecasts in one
#: buffer on the RTX 5070 Ti, 29 Dec 2026, each run's own plan.
ONE_BUFFER = (
    ("12 km default, 7.5 GiB", HRRR, GRELL_FREITAS, (434, 348, 12000.0), (245, 195), 21, "domain", 23904, 1, 1598, 7110, 7679),
    ("12 km default, 10 GiB", HRRR, GRELL_FREITAS, (434, 348, 12000.0), (434, 144), 21, "windows", 15632, 2, 2552, 9396, 10239),
    ("12 km default, 12 GiB", HRRR, GRELL_FREITAS, (434, 348, 12000.0), (434, 195), 21, "domain", 52224, 1, 2699, 10604, 11726),
    ("HRRR suite, 10 GiB", HRRR, {}, (700, 630, 3000.0), (260, 333), 18, "domain", 20480, None, 2745, 9142, 10239),
    ("HRRR suite, 12 GiB", HRRR, {}, (700, 630, 3000.0), (370, 333), 18, "domain", 18432, None, 2897, 10750, 12232),
    ("HRRR suite, 15 GiB", HRRR, {}, (700, 630, 3000.0), (700, 234), 18, "domain", 20480, None, 3356, 13192, 14609),
    ("Thompson, 10 GiB", THOMPSON, {}, (598, 480, 3000.0), (325, 261), 21, "sent", 8192, None, 3911, 9260, 10123),
    ("Thompson, 12 GiB", THOMPSON, {}, (598, 480, 3000.0), (325, 480), 21, "windows", 8192, None, 3000, 10810, 12287),
)


@pytest.mark.parametrize("name, suite, domain, grid, window, halo, way, walk, blocks, kept, held, was", ONE_BUFFER,
                         ids=[row[0] for row in ONE_BUFFER])
def test_one_buffer_is_charged_little_beside_what_the_pool_gives_out(tmp_path, fast, name, suite, domain, grid, window,
                                                                     halo, way, walk, blocks, kept, held, was):
    # Breakage: a fifth of the pool charged again as spare left up to 1.4 GB of the card empty, which holds the busiest
    # fields instead; a price below the reading ends the run in its first steps.
    model = replace(_model(tmp_path, "RTX 5070 Ti", {**suite, **AS_RUN}, domain, grid), edge_way=way)
    model = model.with_mynn_width(walk)
    model = model.with_gf_blocks(blocks) if blocks else model
    model._cache["halo"] = halo
    price = model.vram_bytes(window[0] * window[1] * model.nz, 1, window) / MIB + kept
    assert held <= price <= min(1.08 * held, was)
    # The spare of two buffers is as it was, and a whole domain keeps it too where its blocks have not been read.
    used = 6000 * MIB
    if not root.listed(model):
        assert root.held_bytes(model, used, 1) < root.held_bytes(model, used, 2)
        assert root.held_bytes(replace(model, kept_whole=True), used, 1) == root.held_bytes(model, used, 2)


AEROSOL = {**THOMPSON, "mp_physics": 28, "aer_init_opt": 1, "wif_input_opt": 1}


@pytest.mark.parametrize("suite, domain, blocks", ((AEROSOL, {}, None), ({**THOMPSON, "mp_physics": 10}, {}, None),
                                                   (THOMPSON, GRELL_FREITAS, 3)), ids=("mp 28", "mp 10", "cumulus 3"))
def test_radiation_that_does_not_borrow_the_block_is_charged_beside_it(tmp_path, fast, suite, domain, blocks):
    # Breakage: three such runs ended in their first radiation call, 450 x 369 x 49 at 8 and 9 GiB. mp 28 asked the pool
    # for 7,587 MiB where the plan had 7,283.
    model = _model(tmp_path, "RTX 5070 Ti", suite, domain, (450, 369, 3000.0)).with_mynn_width(16384)
    model = model.with_gf_blocks(blocks) if blocks else model
    assert not root.listed(model)
    window = (242, 369)
    terms = model.terms(window[0] * window[1] * model.nz, 1, window)
    run = replace(model.cfg, nx=window[0], ny=window[1])
    items = {item.name: item for item in root.itemize(model, *window).items}
    from gpuwm.core import arwen_plus
    from gpuwm.core.gfl_lanes import block_bytes
    with arwen_plus.priced_for(model.experiment):
        _, block = root._block(run, items)
        if blocks:
            block = max(block, block_bytes(run.nz, run.nx * run.ny, model.profile.multiprocessor_count, blocks))
    assert block > 200 * MIB
    phase = terms["buffer/step_transient_bytes"] + terms.get("buffer/radiation_named_storage_bytes", 0)
    assert phase == max(terms["buffer/step_transient_bytes"], block + root.radiation_peak(model, run))


@pytest.mark.parametrize("suite", (AEROSOL, {**THOMPSON, "mp_physics": 10}, {**NOAHMP, "mp_physics": 18}),
                         ids=("mp 28", "mp 10", "mp 18, no MYNN"))
def test_a_domain_kept_whole_is_charged_neither_the_block_nor_the_tables(tmp_path, fast, suite):
    # Breakage: the first form of this price made whole domains up to 1.4 GiB dearer, and one that ran whole on 16 GB
    # went to two windows.
    model = replace(_model(tmp_path, "RTX 5070 Ti", suite, {}, (450, 369, 3000.0)).with_mynn_width(16384), kept_whole=True)
    assert root._block_beside_radiation(model, model.cfg, 700 * MIB) == 0
    assert "single_tables_bytes" not in root.shared_terms(model, 450, 369)
    step = model.terms(450 * 369 * model.nz, 1, (450, 369))
    assert step["buffer/radiation_named_storage_bytes"] == max(
        0, root.radiation_peak(model, model.cfg) - step["buffer/step_transient_bytes"])


def test_the_older_radiation_works_in_the_block_and_is_not_charged_beside_it(tmp_path, fast):
    # Breakage: the wizard's own suite would lose the memory of a block it has only once, and with it its sizes.
    model = _model(tmp_path, "RTX 5070 Ti", HRRR, {}, (450, 369, 3000.0)).with_mynn_width(16384)
    assert root._block_beside_radiation(model, model.cfg, 700 * MIB) == 0
    # Without the split solver of MYNN nobody keeps a block.
    other = _model(tmp_path, "RTX 5070 Ti", NOAHMP, {}, (450, 369, 3000.0))
    assert root._block_beside_radiation(other, other.cfg, 700 * MIB) == 0


@pytest.mark.parametrize("scheme, levels, charged", ((8, 129, True), (18, 129, True), (28, 129, False), (8, 80, False)))
def test_a_block_that_cannot_step_aside_is_charged_beside_the_older_radiation(tmp_path, fast, scheme, levels, charged):
    # Breakage: the step's arrays of mp 8 and mp 18 are cut from the block, so it stays beside a call that uses a third
    # of it, and the plan counted the larger of the two.
    older = {key: HRRR[key] for key in (HRRR if scheme == 28 else ("ra_rrtmg_variant", "wrf_rrtmg_compatibility"))}
    model = _model(tmp_path, "RTX 5070 Ti", {**_deep(levels, mp_physics=scheme), **older}, {}, (320, 280, 3000.0))
    beside = root._block_beside_radiation(model, model.cfg, 900 * MIB)
    assert (300 * MIB < beside < 900 * MIB) if charged else beside == 0


def test_the_single_precision_tables_are_a_row_of_every_suite_that_makes_them(tmp_path, fast):
    # Breakage: only mp 8 with MYNN, RUC and RTE had the row; mp 28 keeps three times as much and the plan knew nothing.
    def row(suite, domain={}):
        model = _model(tmp_path, "RTX 5070 Ti", suite, domain, (450, 369, 3000.0))
        return root.shared_terms(model, 242, 369).get("single_tables_bytes", 0) / MIB
    assert row(THOMPSON) == row(THOMPSON, GRELL_FREITAS) == row(NOAHMP) == 60
    assert row(AEROSOL) == 180
    # The unit of WRF 3.9 stays in double precision.
    assert row(HRRR) == row({**AEROSOL, "thompson_version": "wrf_39_noaa"}) == 0


def test_the_tables_rows_cover_the_copies_the_launches_make():
    # Breakage: a table more in the contract would leave the rows behind it.
    from gpuwm.core.thompson_contract import AUXILIARY_TABLE_RECORDS, GENERATED_TABLE_FILES
    records = [*(r for group in GENERATED_TABLE_FILES.values() for r in group), *AUXILIARY_TABLE_RECORDS]
    whole = sum(r.payload_bytes / 2 for r in records)
    one_bin = sum(r.payload_bytes / 2 / (r.shape[-1] if tuple(r.shape) in ((37, 37, 45, 55), (37, 100, 45, 55)) else 1)
                  for r in records)
    # The launches take all but a few small ones: 58 and 179 MiB were read.
    assert abs(one_bin - root.THOMPSON_SINGLE_TABLES) <= 4 * MIB
    assert abs(whole - root.AEROSOL_SINGLE_TABLES) <= 8 * MIB


def test_the_bands_between_windows_are_priced_at_the_halo_of_the_plan(tmp_path, fast):
    # Breakage: with an adaptive clock the plan's windows have a halo of 21, the price counted with 18, knew no plan with
    # such windows and charged bands as wide as the window: 843 MiB for 160, and the 12 km default at 7.5 GiB went from
    # four windows to five of a third more columns.
    from gpuwm.core.streaming import _halo_for
    model = _model(tmp_path, "RTX 5070 Ti", {**HRRR, **AS_RUN}, GRELL_FREITAS, (434, 348, 12000.0))
    assert model.halo == _halo_for(model.cfg, model.options) == 21
    assert 100 * MIB < model.window_bands_bytes(245, 195) < 200 * MIB
    wider = replace(model, options=replace(model.options, halo=24), _cache={})
    assert wider.halo == 24


def test_more_or_larger_windows_never_cost_less(tmp_path, fast):
    model = _model(tmp_path, "RTX 5070 Ti", HRRR, {}, (700, 630, 3000.0))
    halo = 2 * model.halo
    prices = [model.vram_bytes((ceil_x + halo) * (ceil_y + halo) * model.nz, 2, (ceil_x + halo, ceil_y + halo))
              for ceil_x, ceil_y in ((83, 100), (111, 119), (166, 149), (222, 199), (332, 297))]
    assert prices == sorted(prices)
    shape = (202, 234)
    cells = shape[0] * shape[1] * model.nz
    assert model.vram_bytes(cells, 1, shape) < model.vram_bytes(cells, 2, shape)
    assert model.process_overhead_bytes < model.vram_bytes(cells, 1, shape)


def test_a_strict_run_and_a_nest_keep_the_ledger(tmp_path, fast, monkeypatch):
    model = _model(tmp_path, "RTX 5070 Ti", HRRR, {}, (700, 630, 3000.0))
    assert root.applies(model)
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    assert not root.applies(replace(model, _cache={}))


def _deep(nz, **more):
    return {**THOMPSON, "nz": nz, "eta_levels": [round(1.0 - (k / nz) ** 1.3, 7) for k in range(nz + 1)], **more}


def _radiation_row(model, window):
    nx, ny = window
    return root.radiation_peak(model, replace(model.cfg, nx=nx, ny=ny))


@pytest.mark.parametrize("nz", (179, 200, 300))
@pytest.mark.parametrize("physics", (8, 18))
def test_a_deep_domain_is_charged_the_radiation_it_has_to_take(tmp_path, fast, nz, physics):
    """Above 178 levels the run cuts the ordinary solve to the card, so its price is a piece and not 3,125 columns.

    Breakage: 200 x 160 x 200 was refused with 8.8 GiB free, "no tile fits": 4.3 GiB of the smallest window's price were
    radiation. The same forecast ran in 6.4 GiB.
    """
    from gpuwm.core import rrtmgp
    model = _model(tmp_path, "RTX 5070 Ti", _deep(nz, mp_physics=physics), {}, (200, 160, 3000.0))
    assert model.root_route
    layers = nz + rrtmgp.rrtmgp_above_model_layer_counts(5000.0)[0]
    a_column = rrtmgp.ordinary_piece_bytes_per_column(layers, 256)
    smallest, window = (44, 42), (122, 160)
    for nx, ny in (smallest, window):
        row = _radiation_row(model, (nx, ny))
        assert row < 0.5 * model.radiation_storage_bytes(nx * ny)
        # Room for the piece at the share of the free card a run gives it, beside the window's own columns.
        assert row >= root.DEEP_RADIATION_COLUMNS * a_column / rrtmgp.ORDINARY_FREE_SHARE + 4 * 26 * nx * ny * nz
    price = lambda shape: model.vram_bytes(shape[0] * shape[1] * nz, 1, shape)
    assert price(smallest) < price(window) < price((200, 160))
    # A window of fewer columns than the piece is charged its own.
    assert _radiation_row(model, (16, 16)) < _radiation_row(model, (32, 16)) < _radiation_row(model, smallest)


def test_every_other_radiation_keeps_its_price(tmp_path, fast, monkeypatch):
    """Up to 178 levels the paired kernels are charged as before, and a width somebody chose is charged whole."""
    from gpuwm.core.child_memory import _radiation
    window = (122, 160)
    for nz in (49, 128, 178):
        model = _model(tmp_path, "RTX 5070 Ti", _deep(nz), {}, (200, 160, 3000.0))
        run = replace(model.cfg, nx=window[0], ny=window[1])
        assert root._deep_radiation(model, run) is None
        assert _radiation_row(model, window) == int(_radiation(run, 5000.0, allow_loan=False))
    deep = _model(tmp_path, "RTX 5070 Ti", _deep(300), {}, (200, 160, 3000.0))
    whole = deep.radiation_storage_bytes(window[0] * window[1])
    assert _radiation_row(deep, window) < whole
    chosen = PreparedTileMemory(replace(deep.experiment, column_chunk=4000), deep.profile, 1, options=deep.options)
    assert _radiation_row(chosen, window) == chosen.radiation_storage_bytes(window[0] * window[1]) > whole
    with monkeypatch.context() as m:
        m.setenv("GPUWM_RRTMGP_COLUMN_CHUNK", "3125")
        assert _radiation_row(deep, window) == whole
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "0")
    assert _radiation_row(deep, window) == whole


@pytest.mark.parametrize("nz", (129, 200, 300))
@pytest.mark.parametrize("physics", (8, 18))
def test_a_deep_domain_is_charged_the_narrowest_call_of_the_older_radiation(tmp_path, fast, nz, physics):
    """Above 107 levels the older RRTMG cuts its wave to the card by itself, so its price is the narrowest call.

    Breakage: 200 x 160 x 200 with YSU and Noah was refused with 7.81 GiB free, "no tile fits": one whole wave, 4.0 GB,
    was in the price of the smallest window, 8.02 GiB.
    """
    older = {**_deep(nz, mp_physics=physics), "ra_rrtmg_variant": "rrtmg_legacy",
             "wrf_rrtmg_compatibility": "wrf-rrtmg-4-4-legacy-v1", "bl_pbl_physics": 1, "sf_sfclay_physics": 91,
             "sf_surface_physics": 2, "num_soil_layers": 4}
    model = _model(tmp_path, "RTX 5070 Ti", older, {}, (200, 160, 3000.0))
    assert model.root_route
    for nx, ny in ((52, 42), (122, 160)):
        row, wave = _radiation_row(model, (nx, ny)), model.radiation_storage_bytes(nx * ny)
        assert row == model.least_radiation_call_bytes(nx * ny) < 0.5 * wave
    assert _radiation_row(model, (52, 42)) < _radiation_row(model, (122, 160))


def test_a_shallow_domain_keeps_the_older_radiations_price(tmp_path, fast):
    """Up to 107 levels the fused shortwave runs, and the call is charged as before."""
    for nz in (49, 100, 107):
        model = _model(tmp_path, "RTX 5070 Ti", {**HRRR, "nz": nz, "eta_levels": _deep(nz)["eta_levels"]}, {}, (200, 160, 3000.0))
        assert _radiation_row(model, (122, 160)) == model.radiation_storage_bytes(122 * 160)


def test_a_refusal_names_a_budget_the_domain_runs_on(tmp_path, fast):
    # Breakage: 3.2 GiB was refused with "one buffer of it already costs 3.85 GiB", and 3.96 GiB again: the smallest
    # window fitted and did ten times the work.
    import re
    from test_prepared_tile_memory import priced
    from tilestream import autoplan
    exp = _experiment(tmp_path, {**_deep(80, mp_physics=28), **HRRR}, {}, (200, 160, 3000.0))
    options = streaming.StreamingOptions(mode="on", resident_context=streaming.ResidentAdmissionContext(experiment=exp))
    exp = replace(exp, tiles=options)

    def decided(budget):
        machine, estimate, _ = priced(exp, budget / 2**30)
        return streaming.decide(exp.root.run, replace(options, vram_budget_bytes=int(budget)), machine=machine,
                                resident_estimate=estimate)
    with pytest.raises(autoplan.CannotPlan) as refused:
        decided(3.2 * 2**30)
    least = refused.value.detail["least_vram_bytes"]
    said = float(re.search(r"runs in tiles on is ([0-9.]+) GiB \(--tiles-vram-gib", str(refused.value))[1])
    assert abs(said * 2**30 - least) < 2**20 and decided(said * 2**30).stream
    with pytest.raises(autoplan.CannotPlan) as short:
        decided(least - streaming._BUDGET_STEP)
    assert short.value.detail["least_vram_bytes"] == least
    # A search over sizes asks many refused ones and reads no advice.
    with autoplan.any_fitting_windows(), pytest.raises(autoplan.CannotPlan) as plain:
        decided(3.2 * 2**30)
    assert "least_vram_bytes" not in plain.value.detail
