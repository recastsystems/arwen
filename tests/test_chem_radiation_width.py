"""The columns at a time of the RTE radiation with the chemistry's aerosols: the plan picks, prices and names them.

Such a call runs in the ordinary solver, whose arrays are whole cubes over the g-points. It took the 50,000 columns of
the paired kernels, which have none, on every card, and the plan counted 3,125: 30,240 columns held 12.5 GB of a plan
of 7.0 GB, and stopped for memory where 7.6 GB were free.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm.core import preflight as pf, rrtmgp as r
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from tests.test_root_tile_price import CARDS, HRRR, MIB, RTE, _experiment, fast  # noqa: F401

CHEM = {**HRRR, **RTE, "num_soil_layers": 9, "mp_physics": 8, "aer_init_opt": 0, "wif_input_opt": 0,
        "aer_opt": 0, "thompson_version": "wrf_461", "thompson_fork_snow_fall": "blend",
        "chem_sets": "gocart_primary", "aer_ra_feedback": 1}

#: ``(nx, ny, {columns at a time: MiB held})``: whole forecasts, 49 levels, RTX 5090, 30 Dec 2026, over three calls.
HELD = ((180, 168, {50000: 12516, 25000: 10900, 12500: 6988, 6250: 5014, 3125: 4160}),
        (450, 369, {50000: 24076, 25000: 16190, 12500: 12892, 6250: 10698, 3125: 9492}))


#: How far above the memory held a plan may lie.
CLOSE = 1.40
CLOSE_5080 = 1.25


@pytest.fixture(autouse=True)
def no_plan_left(monkeypatch):
    monkeypatch.delenv("GPUWM_RRTMGP_COLUMN_CHUNK", raising=False)
    r.plan_ordinary_columns(())
    yield
    r.plan_ordinary_columns(())


def _case(tmp_path, nx=180, ny=168, **changed):
    return _experiment(tmp_path, {**CHEM, **changed}, {}, (nx, ny, 3000.0))


def _priced(exp, free_mib=None):
    profile = pf.DeviceLocalMemoryProfile(*CARDS["RTX 5090"], compile_platform=("120", "13.4.92"))
    free = None if free_mib is None else free_mib * MIB
    with mynn_pricing_memory(total_bytes=32607 * MIB, free_bytes=30500 * MIB):
        priced = pf.estimate_experiment(exp, profile=profile, card_free_bytes=free)
    assert priced.aerosol_radiation_widths == ()        # the narrowest, until the domain is known to stay whole
    return priced if free is None else pf.fit_aerosol_radiation(priced, exp, free)


def _width(estimate):
    return estimate.aerosol_radiation_widths[0]


def test_a_card_with_room_gets_wide_pieces_and_a_small_one_narrow_ones(tmp_path, fast):  # noqa: F811
    exp, got = _case(tmp_path), []
    for free in (6600, 7600, 9600, 12000, 16000, 20000, 31500):
        priced = _priced(exp, free)
        assert priced.peak_envelope_bytes <= free * MIB
        got.append((_width(priced), priced.peak_envelope_bytes))
    assert got == sorted(got) and got[0][0] == r.DEFAULT_COLUMN_CHUNK and got[-1][0] == r.FUSED_FAST_COLUMN_CHUNK
    assert len({width for width, _ in got}) >= 4
    # The next wider piece would not have fitted: the plan leaves no speed on the table.
    for free, (width, _) in zip((6600, 7600, 9600, 12000), got):
        wider = r.ORDINARY_COLUMN_CHUNKS[r.ORDINARY_COLUMN_CHUNKS.index(width) - 1]
        r.plan_ordinary_columns([(exp.root.run, wider)])
        over = _priced(exp, free)
        r.plan_ordinary_columns(())
        assert _width(over) == wider
        assert over.peak_envelope_bytes - over.history_snapshot_bytes > free * MIB - pf.EXTERNAL_MARGIN_BYTES


@pytest.mark.parametrize("nx, ny, held", HELD, ids=("180x168", "450x369"))
def test_no_width_holds_more_than_its_price(tmp_path, fast, nx, ny, held):  # noqa: F811
    exp = _case(tmp_path, nx, ny)
    narrowest = min(held.values())
    context = 509                       # MiB the process holds before the first array; HELD is without it
    for width, mib in held.items():
        r.plan_ordinary_columns([(exp.root.run, width)])
        priced = _priced(exp, 31500)
        assert _width(priced) == width
        plan = (priced.peak_envelope_bytes - priced.history_snapshot_bytes) / MIB
        assert mib + context <= plan
        # And not far above: at the general estimate the same runs were planned 28 to 66 % over, and a 16 GB card took
        # 3,125 columns (604 ms a call) where 30,240 fit (248 ms).
        assert plan <= CLOSE * (mib + context)
        # What the wider pieces add is near what they were read to hold, and no margin is put on it.
        added = priced.wider_radiation_bytes / MIB
        r.plan_ordinary_columns([(exp.root.run, r.DEFAULT_COLUMN_CHUNK)])
        least = _priced(exp, 31500)
        assert priced.alloc_estimate_bytes - priced.history_snapshot_bytes - (
            least.alloc_estimate_bytes - least.history_snapshot_bytes) == priced.wider_radiation_bytes
        assert 0.8 * (mib - narrowest) <= added <= 1.25 * (mib - narrowest) or width == r.DEFAULT_COLUMN_CHUNK


def test_the_run_takes_the_width_of_the_plan_and_a_window_its_own(tmp_path, fast):  # noqa: F811
    run = _case(tmp_path).root.run
    engine = SimpleNamespace(column_chunk=r.FUSED_FAST_COLUMN_CHUNK, _automatic_fast_chunk=True)
    assert r._ordinary_column_chunk(engine, 62, run) == r.DEFAULT_COLUMN_CHUNK          # nobody planned: the least
    r.plan_ordinary_columns([(run, 12500)])
    assert r._ordinary_column_chunk(engine, 62, run) == 12500
    assert r._ordinary_column_chunk(engine, 62, replace(run, nx=run.nx - 20)) == r.DEFAULT_COLUMN_CHUNK
    assert r._ordinary_column_chunk(engine, 192, run) == r.DEFAULT_COLUMN_CHUNK         # a deep column has its own rule
    # A width somebody asked for, and the workspace nested domains share, stay.
    assert r._ordinary_column_chunk(SimpleNamespace(column_chunk=4000), 62, run) == 4000


def test_the_door_hands_over_what_it_priced(tmp_path, fast, capsys):  # noqa: F811
    from gpuwm.core import streaming
    exp = _case(tmp_path)
    profile = pf.DeviceLocalMemoryProfile(*CARDS["RTX 5090"], compile_platform=("120", "13.4.92"))
    for free in (7600, 12000, 31500):
        machine = SimpleNamespace(vram_bytes=free * MIB, device_profile=profile)
        with mynn_pricing_memory(total_bytes=32607 * MIB, free_bytes=30500 * MIB):
            streaming.admit_resident_road(exp, None, machine=machine, pin_width=False)
            assert r.planned_ordinary_columns(exp.root.run) is None                     # only asked
            record = streaming.admit_resident_road(exp, None, machine=machine)
            pinned = r.planned_ordinary_columns(exp.root.run)
            r.plan_ordinary_columns(())
            planned = pf.fit_aerosol_radiation(pf.admission_estimate(exp, machine=machine), exp, free * MIB)
            assert pinned == _width(planned) and record["need_bytes"] == planned.peak_envelope_bytes <= free * MIB
        assert f"{pinned:,} columns (d01)" in capsys.readouterr().out
    # A later forecast of this process without the aerosols has no width left over.
    with mynn_pricing_memory(total_bytes=32607 * MIB, free_bytes=30500 * MIB):
        streaming.admit_resident_road(_case(tmp_path, aer_ra_feedback=0), None, machine=machine)
    assert r.planned_ordinary_columns(exp.root.run) is None


def test_mynn_walks_wider_only_beside_the_pieces_of_the_plan(tmp_path, fast, monkeypatch):  # noqa: F811
    """Its walk is widened once the radiation has its pieces, into room that was counted with the narrowest ones."""
    from gpuwm.core import arwen_plus, mynn_pbl_scratch as mynn, streaming
    exp, pinned = _case(tmp_path), []
    priced = _priced(exp)
    monkeypatch.setattr(pf, "admission_estimate", lambda exp, **_: priced)
    monkeypatch.setattr(pf, "mynn_width_adjustable", lambda exp: True)
    monkeypatch.setattr(arwen_plus, "on", lambda name: True)
    monkeypatch.setattr(mynn, "resolve_mynn_column_chunk", lambda nz: 15360)
    monkeypatch.setattr(mynn, "pin_mynn_column_chunk", pinned.append)
    machine = SimpleNamespace(vram_bytes=priced.peak_envelope_bytes + 3000 * MIB,
                              device_profile=SimpleNamespace(multiprocessor_count=70))
    r.plan_ordinary_columns([(exp.root.run, r.FUSED_FAST_COLUMN_CHUNK)])
    assert streaming.widen_resident_mynn(exp, machine=machine, log=lambda line: None) is None and not pinned
    r.plan_ordinary_columns([(exp.root.run, r.DEFAULT_COLUMN_CHUNK)])
    assert streaming.widen_resident_mynn(exp, machine=machine, log=lambda line: None) == 32768 == pinned[0]


def test_a_frame_leaves_the_pieces_their_room(tmp_path, fast):  # noqa: F811
    from gpuwm.core import resident_main
    exp = _case(tmp_path)
    r.plan_ordinary_columns([(exp.root.run, r.FUSED_FAST_COLUMN_CHUNK)])
    priced = _priced(exp, 31500)
    assert priced.wider_radiation_bytes > 8000 * MIB
    assert resident_main.peak_beside_frames(priced) == priced.peak_envelope_bytes - priced.history_snapshot_bytes


def test_a_limit_below_the_card_keeps_the_domain_whole(tmp_path, fast):  # noqa: F811
    """Whole or windows is chosen with the narrowest pieces; the width is what the limit then leaves room for.

    Pieces fitted to the card would put the peak over the user's limit, and auto would leave "whole" for windows.
    """
    from gpuwm.core import streaming
    exp = _case(tmp_path)
    profile = pf.DeviceLocalMemoryProfile(*CARDS["RTX 5090"], compile_platform=("120", "13.4.92"))
    machine = replace(streaming.planner_machine(vram_bytes=31500 * MIB, name="card", device_profile=profile),
                      host_bytes=256 << 30, pinned_fraction=0.5)
    with mynn_pricing_memory(total_bytes=32607 * MIB, free_bytes=30500 * MIB):
        least = pf.admission_estimate(exp, machine=machine).peak_envelope_bytes
        widths = []
        for limit in (least + 64 * MIB, least + 5000 * MIB, 31000 * MIB):
            limited = replace(exp, tiles=streaming.StreamingOptions(mode="auto", vram_budget_bytes=limit))
            decided = streaming.cold_single_domain_decision(limited, machine=machine)
            assert not decided.stream
            streaming.admit_resident_road(limited, decided, machine=machine)
            width = r.planned_ordinary_columns(exp.root.run)
            assert pf.fit_aerosol_radiation(pf.admission_estimate(exp, machine=machine), exp,
                                            limit).peak_envelope_bytes <= limit
            widths.append(width)
    assert widths[0] == r.DEFAULT_COLUMN_CHUNK < widths[1] < widths[2]


def test_every_domain_has_its_width_and_no_workspace_stands_beside(tmp_path, fast):  # noqa: F811
    from gpuwm.core.model import builds_shared_radiation_workspace
    exp = _case(tmp_path)
    root = exp.root
    nest = replace(root, grid_id=2, parent_id=1, run=replace(root.run, grid_id=2, nx=240, ny=210))
    tree = SimpleNamespace(domains=(root, nest), column_chunk=exp.column_chunk, vertical=exp.vertical, root=root)
    one = _priced(exp)
    both = replace(one, domains=(one.domains[0], replace(one.domains[0], grid_id=2)))
    priced = pf.fit_aerosol_radiation(both, tree, 31500 * MIB)
    assert len(priced.aerosol_radiation_widths) == 2 and min(priced.aerosol_radiation_widths) > r.DEFAULT_COLUMN_CHUNK
    assert "(d01)" in pf.aerosol_radiation_words(priced) and "(d02)" in pf.aerosol_radiation_words(priced)
    r.plan_ordinary_columns(zip((root.run, nest.run), priced.aerosol_radiation_widths))
    assert r.planned_ordinary_columns(root.run) and r.planned_ordinary_columns(nest.run)
    assert not builds_shared_radiation_workspace(tree)
    r.plan_ordinary_columns([(root.run, r.DEFAULT_COLUMN_CHUNK)])
    assert builds_shared_radiation_workspace(tree)
    # Only the domain with the aerosols has one.
    plain = replace(nest, run=replace(nest.run, chem_sets="", aer_ra_feedback=0))
    r.plan_ordinary_columns(())
    priced = pf.fit_aerosol_radiation(both, SimpleNamespace(**{**vars(tree), "domains": (root, plain)}), 31500 * MIB)
    assert priced.aerosol_radiation_widths[0] and priced.aerosol_radiation_widths[1] is None


@pytest.mark.parametrize("changed", ({"aer_ra_feedback": 0}, {"ra_rrtmg_variant": "rrtmg_legacy"}))
def test_other_radiation_has_no_such_width(tmp_path, fast, changed):  # noqa: F811
    exp = _case(tmp_path, **changed)
    assert not pf.aerosol_radiation_domains(exp) and _priced(exp, 31500).aerosol_radiation_widths == ()


def test_strict_numerics_keep_the_default_width(tmp_path, monkeypatch):
    from gpuwm.core import rrtmg_fast
    monkeypatch.setattr(rrtmg_fast, "enabled", lambda **kw: False)
    assert not pf.aerosol_radiation_domains(_case(tmp_path))


@pytest.fixture
def card(monkeypatch):
    """What the card can still give, in bytes; None where it cannot be asked."""
    from gpuwm.core import rrtm_lw, rrtmg_sw
    left = SimpleNamespace(bytes=None, capturing=False)
    monkeypatch.setitem(__import__("sys").modules, "cupy", SimpleNamespace())
    monkeypatch.setattr(rrtmg_sw, "sw_batch_free_device_bytes", lambda cp: left.bytes)
    monkeypatch.setattr(rrtm_lw, "_stream_is_capturing", lambda cp: left.capturing)
    return left


def test_the_call_is_cut_only_where_one_piece_has_no_room_and_never_widened(tmp_path, fast, card, capsys):  # noqa: F811
    run = _case(tmp_path).root.run
    engine = SimpleNamespace(column_chunk=r.FUSED_FAST_COLUMN_CHUNK, _automatic_fast_chunk=True)
    fit = lambda width: r._fitting_ordinary_chunk(engine, width, 62, 256, aerosol_columns=30240, cfg=run)
    column = r.ordinary_piece_bytes_per_column(62, 256, aerosols=True)
    for width in r.ORDINARY_COLUMN_CHUNKS:
        for left in (None, min(width, 30240) * column, 64 << 30):
            card.bytes = left
            assert fit(width) == width
    assert capsys.readouterr().out == ""
    card.bytes = 12500 * column - 1
    cut = fit(12500)
    assert cut < 12500 and cut % r.ORDINARY_COLUMN_QUANTUM == 0 and cut * column <= card.bytes
    assert fit(12500) == cut and capsys.readouterr().out.count("instead of the planned 12,500") == 1    # said once
    card.capturing = True                       # a recorded step may not ask the card
    assert fit(12500) == 12500


#: The two suites of these runs, beside CHEM: the domains of 49 levels, and the deep ones with implicit vertical advection.
PLAIN = {"bl_mynn_version": "wrf_461", "bl_mynn_mixlength": 1, "scalar_pblmix": 0, "sf_lake_physics": 0, "gwd_opt": 0,
         "mosaic_lu": 0, "mosaic_soil": 0, "fractional_seaice": 0, "nwp_diagnostics": 0, "diff_opt": 1, "mix_full_fields": False,
         "usemonalb": True, "rdlai2d": True, "ruc_snow": "wrf_461", "hypsometric_opt": 2}
DEEP = {**PLAIN, "bl_mynn_version": "gsd_41", "nwp_diagnostics": 1, "diff_opt": 2, "zadvect_implicit": 1, "w_crit_cfl": 2.0,
        "ruc_snow": "wrf_45"}

#: ``(nx, ny, levels, microphysics, columns at a time, MiB held, the process's context included)``: whole forecasts through
#: their second radiation call and, with 49 levels, a history frame, RTX 5080, 30 Dec 2026. No copy of a frame is in it.
READ_5080 = (
    (180, 168, 49, 8, 50000, 12393), (180, 168, 49, 8, 25000, 10773), (180, 168, 49, 8, 12500, 6861),
    (180, 168, 49, 8, 6250, 4910), (180, 168, 49, 8, 3125, 4033), (450, 369, 49, 8, 12500, 13255),
    (450, 369, 49, 8, 6250, 11067), (450, 369, 49, 8, 3125, 10124),
    (200, 160, 107, 18, 12500, 12577), (200, 160, 107, 18, 3125, 6945), (200, 160, 128, 18, 6250, 9959),
    (200, 160, 128, 18, 3125, 7991), (200, 160, 160, 18, 3125, 11203))


@pytest.mark.parametrize("nx, ny, levels, scheme, width, held", READ_5080)
def test_the_plan_stands_a_little_above_what_was_held_at_every_depth(  # noqa: F811
        tmp_path, fast, nx, ny, levels, scheme, width, held):
    """THE BREAKAGE: above 80 levels the general estimate refused 200 x 160 x 128 on 9.0 GiB as needing 10.5."""
    exp = _case(tmp_path, nx, ny, nz=levels, mp_physics=scheme, terrain_opt=1, **(DEEP if levels > 80 else PLAIN),
                eta_levels=[round(1.0 - (k / levels) ** 1.3, 5) for k in range(levels + 1)])
    profile = pf.DeviceLocalMemoryProfile("NVIDIA GeForce RTX 5080", 84, 1536, compile_platform=("120", "13.4.92"))
    r.plan_ordinary_columns([(exp.root.run, width)])
    with mynn_pricing_memory(total_bytes=15902 * MIB, free_bytes=15632 * MIB):
        priced = pf.fit_aerosol_radiation(pf.estimate_experiment(exp, profile=profile, card_free_bytes=15632 * MIB), exp,
                                          15632 * MIB)
    assert _width(priced) == width
    plan = (priced.peak_envelope_bytes - priced.history_snapshot_bytes) / MIB
    assert held <= plan <= CLOSE_5080 * held, f"plan {plan:.0f} MiB"
