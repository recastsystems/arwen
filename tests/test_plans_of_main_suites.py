"""How many windows the main nest suites get at four card sizes, for each compiler a plan may meet.

Each number is the most windows the plan may take.  Two buffers have their radiation beside MYNN's block, which the
storm schemes' price counts since it was read by name (test_nest_window_price.py), so small cards take smaller windows
and keep the fields that move most.  A price with a fixed part that does not shrink with the
window shows here first: small cards are refused, or get many more windows than their size asks for.

3.1.2 cut the same nest into fewer, larger windows on some cards.  It held one buffer, took it through a whole step and
wrote every field back; its windows are larger because nothing else stood beside them.  A plan of this version is chosen
by its estimated time: a second buffer that is copied while the first is computed, and the busiest fields kept on the
card, take memory from the windows and give back more than the extra overlap costs.  So more windows than 3.1.2 had are
right here, and more than the numbers below are not.
"""
from dataclasses import replace

import pytest

from tilestream import autoplan as ap

SIZES = (7.32, 10., 12., 15.23)

#: The storm nest a user runs: 300 m, 700 x 630 x 49, severe products on.
SEVERE = dict(
    periodic=False, specified=True, cu_physics=0, time_step_sound=4, hybrid_opt=2, terrain_opt=1, map_proj=1,
    use_theta_m=1, run_seconds=180., sf_surface_physics=3, num_soil_layers=9, epssm=.2, damp_opt=3, w_damping=1,
    output_interval_s=60., diff_6th_opt=2, spec_bdy_width=21, relax_zone=20, relax_timescale_s=15., relax_w=True,
    emdiv=.01, h_sca_adv_order=5, ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1, radt=3., hypsometric_opt=2,
    wrf_rrtmg_compatibility="wrf-rrtmg-4-4-to-rte-rrtmgp-v2", nwp_diagnostics=1, diff_opt=1,
    mix_full_fields=False, enable_severe_diagnostics=True, severe_diagnostics_start_minutes=0.)
#: What the downscale door writes beside them.
CHILD = dict(grid_id=2, terrain_clock="pinned", seaice_prognostic=False, lake_state_source="forcing", ra_call_offset=-1,
             uh_layers=1, usemonalb=True, rdlai2d=True, restart_interval_s=180., lbc_hydrometeor_envelope_km=0.)

NONE, FULL = None, ("120", "13.4.92")       # the card has not been asked yet; the compiler a plain install brings
OTHERS = (("120", "12.9.86"), ("120", "13.2.86"), ("89", "13.4.92"), ("89", "13.2.86"), ("89", "13.0.88"), ("89", "12.9.86"))
#: No reading of the storm scheme's stack: the plan keeps the whole reserve for it.
UNREAD = (("120", "13.0.88"), ("89", "13.2.51"))

#: suite, compiler: the most windows at each of SIZES (1 = whole).  What a window hands the next on the card costs up to
#: 150 MiB there: on the smallest card a few more windows, 1 to 4 % more cells stepped, for a third fewer columns of
#: radiation and boundary layer.
MOST = {
    (18, NONE): (21, 12, 8, 6), (18, FULL): (18, 9, 8, 1),
    (8, NONE): (21, 10, 8, 1), (8, FULL): (18, 8, 6, 1),
    (28, NONE): (20, 12, 8, 6), (28, FULL): (20, 12, 8, 6),
}
#: Scheme 28 takes 12 windows at 10 GiB and 9 from 10.5 GiB on: with moist theta the joined steps hold a little more.
#: The other compilers, with a reading and without one.  Scheme 18 on a card of 128 processors with 7.32 GiB: with 19
#: cells of halo two windows of 150 x 236 have no room (two of 148 x 234, with 18, had), and the next cut is 6 x 4
#: windows of 150 x 186, 2 % more time a step.
MOST_OTHERS = {18: (24, 12, 8, 6), 8: (21, 9, 8, 1), 28: (20, 12, 8, 6)}
MOST_UNREAD = {**MOST_OTHERS, 18: (28, 18, 12, 8)}


def _plan(monkeypatch, scheme, compiler, gib, **changed):
    from gpuwm import downscale_pricing as dp
    from gpuwm.core import preflight as pf, regional_speed, streaming as st
    from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    cfg = ap._config_for_rung(700, 630, 49, "full+mynn+noahmp", dx=300., dy=300., dt=1.5, mp_physics=scheme,
                              **{**SEVERE, **({"nssl_ccn_on": 0} if scheme == 18 else {}), **changed})
    cfg = replace(cfg, **CHILD)
    name, processors = (("NVIDIA GeForce RTX 4090", 128) if compiler and compiler[0] == "89"
                        else ("NVIDIA GeForce RTX 5070 Ti", 70))
    profile = (None if compiler is None else
               pf.DeviceLocalMemoryProfile(name, processors, 1536, compile_platform=compiler))
    card = ap.Machine(int(gib * ap.GIB), 62 * ap.GIB, device_profile=profile,
                      transfer_rates=ap.TransferRates(10., 15.5, 45., 21., 17.5, 4.8, 12.4))
    with mynn_pricing_memory(total_bytes=16611278848, free_bytes=card.vram_bytes):
        return dp.price_child(cfg, st.StreamingOptions(mode="auto"), machine=card, basis="test", profile=profile,
                              vram_gib=None if profile else 16., forcing_intervals=1, _search_smaller=False).decision


def _windows(decision):
    return decision.ntiles if decision.stream else 1


@pytest.mark.parametrize("scheme,compiler", sorted(MOST, key=str))
def test_a_suite_gets_no_more_windows_than_its_card_asks_for(monkeypatch, scheme, compiler):
    got = tuple(_windows(_plan(monkeypatch, scheme, compiler, gib)) for gib in SIZES)
    assert all(a <= b for a, b in zip(got, MOST[scheme, compiler])), (got, MOST[scheme, compiler])


@pytest.mark.parametrize("scheme", sorted(MOST_OTHERS))
@pytest.mark.parametrize("compiler", OTHERS + UNREAD)
def test_every_compiler_runs_the_suite_on_a_small_card(monkeypatch, scheme, compiler):
    from gpuwm.core.child_price_terms import price_checked
    assert price_checked(compiler, "nssl_64") == (compiler in OTHERS)
    most = (MOST_OTHERS if compiler in OTHERS else MOST_UNREAD)[scheme]
    got = tuple(_windows(_plan(monkeypatch, scheme, compiler, gib)) for gib in SIZES)
    assert all(a <= b for a, b in zip(got, most)), (got, most)


@pytest.mark.parametrize("scheme", (8, 18, 28))
@pytest.mark.parametrize("compiler", (NONE, FULL))
def test_the_price_of_a_window_follows_its_columns(monkeypatch, scheme, compiler):
    """What stays when the window shrinks to nothing is less than half the smallest card."""
    small, large = (_plan(monkeypatch, scheme, compiler, gib) for gib in (7.32, 12.))
    assert small.stream and large.stream
    a, b = ((d.tile_nx + 2 * d.halo) * (d.tile_ny + 2 * d.halo) * d.nbuffers for d in (small, large))
    slope = (large.resident_bytes - small.resident_bytes) / (b - a)
    fixed = small.resident_bytes - slope * a
    assert slope > 0 and fixed < 3.66 * ap.GIB, (fixed / ap.GIB, a, b)
