"""The price of a nest of ``gpuwm downscale`` lies a little above what the same nest took on a 16 GB card.

THE BREAKAGE: nests with NSSL and the MYNN of the HRRR recipes (gsd_41) got the general price, up to 1.9 times what they
take, so the size chosen for a card of 16 GB was 390 x 390 where 648 x 516 runs in 11 GiB. The price of the listed nests
lay up to 280 MiB below the card's own reading, for the radiation unit of 128 layers was not in it.

Each number is the whole card in MiB, read by the driver on an RTX 5070 Ti with one CUDA process, 30 and 31 Dec 2026.
"""
from __future__ import annotations

import pytest

from gpuwm.core import arwen_plus
from gpuwm.core.child_memory import ChildWorkspaceEstimate
from gpuwm.core.les_child_memory import LesChildWorkspaceEstimate
from test_child_workspace import FREE, MIB, door, mapped, measured_mode, plan  # noqa: F401
from test_storm_audits import _storm, device, ready  # noqa: F401

CARD = 16_611_278_848
SEVERE = dict(nwp_diagnostics=1, uh_layers=1, enable_severe_diagnostics=True, nssl_ccn_on=0, epssm=0.2, damp_opt=3,
              radt=3.0, lbc_hydrometeor_envelope_km=0.0)
#: One kilometre below a 3 km forecast with the NSSL suite of ``gpuwm domain``, 49 levels.
SUITE = dict(SEVERE, bl_mynn_version="gsd_41", mynn_sfclay_variant="gsl_wrf39", ruc_snow="wrf_45", dx=1000.0, dy=1000.0,
             dt=5.0, relax_timescale_s=50.0, restart_interval_s=3600.0)


@pytest.mark.parametrize("nx, ny, read, above", [(390, 390, 6654, 1.09), (648, 516, 11218, 1.04), (759, 606, 14672, 1.04)])
def test_the_nssl_suite_of_the_wizard(nx, ny, read, above):
    price = plan(mapped(nx=nx, ny=ny, **SUITE), free=CARD)
    assert isinstance(price.estimate, ChildWorkspaceEstimate) and price.mode == "resident"
    assert read * MIB <= price.peak_envelope_bytes <= above * read * MIB


def test_the_nssl_suite_at_500_metres():
    price = plan(mapped(nx=648, ny=516, **dict(SUITE, dx=500.0, dy=500.0, dt=2.5)), free=CARD)
    assert price.mode == "resident" and 11162 * MIB <= price.peak_envelope_bytes <= 1.04 * 11162 * MIB


@pytest.mark.parametrize("nx, ny", [(801, 639), (840, 672)])
def test_a_nest_that_ran_out_of_memory_whole_goes_in_tiles(nx, ny):
    assert plan(mapped(nx=nx, ny=ny, **SUITE), free=CARD).mode == "streamed"


def test_the_mynn_of_wrf_461_with_a_wide_edge():
    cfg = mapped(nx=700, ny=630, dt=1.5, spec_bdy_width=21, relax_zone=20, restart_interval_s=900.0, **SEVERE)
    price = plan(cfg, free=CARD)
    assert isinstance(price.estimate, ChildWorkspaceEstimate) and price.mode == "resident"
    assert 14940 * MIB <= price.peak_envelope_bytes <= 1.04 * 14940 * MIB


@pytest.mark.parametrize("points, levels, dx, ccn, read", [
    (270, 64, 300.0, 0, 5000), (324, 80, 37.04, -1, 7238), (405, 64, 111.11, -1, 8200), (405, 80, 111.11, -1, 9700)])
def test_large_eddy_nests_of_a_storm(device, points, levels, dx, ccn, read):  # noqa: F811
    cfg = _storm(nx=points, ny=points, nz=levels, dx=dx, dy=dx, dt=dx / 200, nssl_ccn_on=ccn)
    with arwen_plus.offline_child_scope():
        price = plan(cfg, free=CARD)
    assert isinstance(price.estimate, LesChildWorkspaceEstimate) and price.mode == "resident"
    assert read * MIB <= price.peak_envelope_bytes <= 1.14 * read * MIB
