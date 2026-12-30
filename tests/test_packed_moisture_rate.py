"""The advective moisture rate (RQVFTEN) a cumulus scheme reads, from the packed scalar launches.

THE BREAKAGE THIS PREVENTS: the packed third-order stage formed this rate in the outermost ring of cells with another
order of roundings than the ordinary launch. Nothing else differed after one step, but the scheme reads the rate, so
after twenty steps 126 of 237 arrays of a forecast with the physics of WRF's example namelist (moist theta, diff_opt 2)
had other words. Moist theta with diff_opt 1 and dry theta have run the packed text since 3.1.2: there it is the
reference, and it must stay.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from conftest import requires_gpu


#: Settings of the rows of the spectral bins.
SPECTRAL = dict(mp_physics=30, use_theta_m=0, v_sca_adv_order=3, ra_lw_physics=0, ra_sw_physics=0)


def _stage(source):
    a = source.index("void scalar_pack_stage(")
    return source[a:source.index('extern "C"', a)]


def test_only_the_ring_of_the_rate_changes_and_only_when_it_is_asked_for():
    from gpuwm.core import scalar_pack as sp
    plain = sp._ordered_fluxes(sp.unit_source())
    rate = sp._ordered_ring_rate(plain)
    assert "(m * dx_inv) * (fx_r - fx_l)" in _stage(plain)
    assert "(m * dx_inv) * (fx_r - fx_l)" not in _stage(rate)
    a, b = plain.index("            if (ring) {"), plain.index("            real r = __fdiv_rn(adv, chm0);")
    c = rate.index("            real r = __fdiv_rn(adv, chm0);")
    assert plain[:a] == rate[:a] and plain[b:] == rate[c:]


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("diff_opt, more", [
    (1, {}), (2, {}),
    # The bins have the ordinary words with dry theta too, whose other schemes keep the packed ones.
    (2, SPECTRAL), (1, SPECTRAL)])
def test_full_mixing_keeps_the_ordinary_words_and_diff_opt_1_the_packed_ones(monkeypatch, diff_opt, more):
    from gpuwm import numerics
    from gpuwm.core import arwen_plus, dycore, scalar_pack, streaming
    from gpuwm.ingest.lateral_bc import bind_lateral_boundary_clock
    from tilestream.ranks_gate import _clock, config, fixture
    if dycore.WRF_EXACT:
        pytest.skip("strict numerics has no packed scalars")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("ARWEN_PLUS", "1")
    cfg = dataclasses.replace(config(nx=64, ny=56, nz=12), **{**dict(
        use_theta_m=1, diff_opt=diff_opt, h_sca_adv_order=5, h_mom_adv_order=5, moist_adv_opt=1, scalar_adv_opt=1, cu_physics=3,
        cudt_minutes=0.0, ra_physics=0, ra_lw_physics=4, ra_sw_physics=4), **more})
    ordinary = diff_opt == 2 or cfg.mp_physics == 30
    assert arwen_plus.moist_coordinates(cfg) == bool(cfg.use_theta_m)
    packed, launch = [], scalar_pack.advance
    monkeypatch.setattr(scalar_pack, "advance", lambda *a, **k: packed.append(k["ordered"]) or launch(*a, **k))
    kernel, units = scalar_pack._kernel, set()

    def watch(name, *a, ring_rate=False, **k):
        if name in ("scalar_pack_stage", "scalar_pack_middle"):
            units.add(ring_rate)
        return kernel(name, *a, ring_rate=ring_rate, **k)
    monkeypatch.setattr(scalar_pack, "_kernel", watch)
    words, taken = {}, {}
    for part in ("1", "0"):
        monkeypatch.setenv("ARWEN_PLUS_SCALARS", part)
        packed.clear()
        state, _ = fixture(cfg, wind=8.0)
        clock = _clock(cfg)
        bind_lateral_boundary_clock(state, clock)
        clock.step_ticks = int(round(cfg.dt * clock.tick_den))
        clock.dt_fp32 = np.float32(cfg.dt)
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()
        dycore.step(state, cfg)
        words[part] = {k: v.get() for k, v in streaming.streamed_store_inventory()(state).items() if hasattr(v, "get")}
        words[part]["rqvften"] = state.rqvften.get()
        taken[part] = list(packed)
    assert taken["1"] and all(taken["1"]) and not taken["0"]
    ring = np.ones(words["1"]["rqvften"].shape, bool)
    ring[:, 1:-1, 1:-1] = False
    assert np.abs(words["0"]["rqvften"][ring]).max() > 0
    # The vapor's launch is asked for the rate. A second launch, for more species than one takes, is not.
    assert (True in units) == ordinary
    differ = [k for k in words["0"] if words["0"][k].tobytes() != words["1"][k].tobytes()]
    if ordinary:
        assert differ == []
    else:
        assert {k.split("/")[-1] for k in differ} <= {"rqvften", "rthften"}
        assert words["0"]["rqvften"][~ring].tobytes() == words["1"]["rqvften"][~ring].tobytes()
