"""A domain that steps in tiles holds its windows on the card, and nothing of the whole domain.

A route that builds its domain whole keeps nothing of it once the host store has it.  This file is
the arithmetic, without a card: the domain is wide enough that one copy of it stands far above what
two readings of the same windows differ by.  The readings are taken in
``test_tiles_hold_windows_gpu.py``, with these suites and this price.
"""
from __future__ import annotations

import pytest

NX, NY = 240, 200
TILE = (48, 40)

NOAH = dict(nz=40, moist=True, ztop=20000.0, dt=15.0, km_opt=4, mp_physics=8, sf_sfclay_physics=1,
            bl_pbl_physics=1, bldt=0.0, sf_surface_physics=2, num_soil_layers=4,
            ra_sw_physics=4, ra_lw_physics=4, radt_minutes=1.0)
#: One suite of each kind; every one of them calls its radiation in the first step.
SUITES = {
    "severe nest, NSSL": dict(
        nz=49, ztop=20000.0, dx=1000.0, dy=1000.0, dt=3.0, moist=True, use_theta_m=1, mp_physics=18,
        nssl_ccn_on=0, nwp_diagnostics=1, enable_severe_diagnostics=True, uh_layers=1,
        sf_surface_physics=3, num_soil_layers=9, isfflx=1, bl_pbl_physics=5, bl_mynn_version="wrf_461",
        bl_mynn_closure=2.6, bl_mynn_mixlength=1, bl_mynn_cloudpdf=2, bl_mynn_tkeadvect=False,
        sf_sfclay_physics=5, mynn_sfclay_variant="wrf_461", bldt=0.0, km_opt=4, diff_opt=1, cu_physics=0,
        physics_order="wrf", ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1, ra_rrtmg_variant="rte-rrtmgp",
        radt=0.1, ra_call_offset=-1),
    "aerosol Thompson, legacy radiation": dict(
        NOAH, mp_physics=28, ra_rrtmg_variant="rrtmg_legacy",
        wrf_rrtmg_compatibility="wrf-rrtmg-4-4-legacy-v1"),
    "Noah-MP": dict(NOAH, sf_surface_physics=4),
    "cumulus and MYJ": dict(NOAH, cu_physics=1, cudt_minutes=1.0, bl_pbl_physics=2, sf_sfclay_physics=2),
}
MIB = 1 << 20


def config(suite):
    """The suite on the test domain, with a specified lateral forcing and real terrain and map factors."""
    from gpuwm.config import RunConfig
    from tilestream.harness import GEOGRAPHY_OVERRIDES

    return RunConfig(**{
        **GEOGRAPHY_OVERRIDES, **dict(specified=True, spec_bdy_width=5, spec_zone=1, relax_zone=4, spec_exp=0.0),
        **dict(nx=NX, ny=NY, dx=12000.0, dy=12000.0, run_seconds=3600.0), **SUITES[suite]})


def tiles():
    from gpuwm.core.streaming import StreamingOptions

    return StreamingOptions(mode="on", tile_nx=TILE[0], tile_ny=TILE[1], nbuffers=2, store="host")


def plan_price(cfg, decision):
    """``(steps, call)``: what the plan gives the run between steps, and a radiation call on top of it."""
    from gpuwm.core import streaming

    envelope = streaming.streamed_envelope(cfg, tiles(), decision=decision)
    return int(envelope.vram_bytes), int(envelope.radiation_transient_bytes)


def whole_copy(cfg):
    """Bytes of one copy of the domain's carriers: the least a route that keeps its domain holds of it."""
    from tilestream import autoplan

    return int(autoplan.itemized_store_bytes(cfg))


#: What two roads to the same windows may differ by on the card.
BETWEEN_ROADS = 64 * MIB


@pytest.mark.parametrize("suite", SUITES)
def test_one_copy_of_the_domain_cannot_hide_between_two_readings(suite):
    from gpuwm.core import streaming

    cfg = config(suite)
    decision = streaming.decide(cfg, tiles())
    assert decision.stream and decision.ntiles == 25 and decision.nbuffers == 2
    assert whole_copy(cfg) > 6 * BETWEEN_ROADS
