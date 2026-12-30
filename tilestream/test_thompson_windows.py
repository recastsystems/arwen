"""Fixed-size Thompson windows at physical edges."""
from dataclasses import replace

import pytest

from tilestream import autoplan, spec
from gpuwm.core import streaming as st


@pytest.fixture
def thompson(monkeypatch):
    from gpuwm.core import regional_speed
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    return _thompson_cfg()


def _thompson_cfg():
    return autoplan._config_for_rung(
        450, 369, 49, "full+mynn+noahmp", dx=3000., dy=3000., dt=15.,
        mp_physics=8, sf_surface_physics=3, num_soil_layers=9, ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1,
        periodic=False, specified=True, cu_physics=0, time_step_sound=4,
        hybrid_opt=2, terrain_opt=1, map_proj=1, use_theta_m=1, run_seconds=900.)


#: 4 substeps, and the cell the limited transport reads.  Two windows an axis are a tile and one halo wide.
HALO = 10 + 6 + 1


@pytest.mark.parametrize("x,y,shape", [
    (225, 369, (225 + HALO, 369)), (450, 185, (450, 185 + HALO)), (225, 185, (225 + HALO, 185 + HALO))])
def test_host_thompson_footprint(thompson, x, y, shape):
    cfg = thompson
    o = st.StreamingOptions(mode="on", tile_nx=x, tile_ny=y, store="host",
                            nbuffers=2, resident_snapshot_bytes=1024)
    assert st._pinned_strip(cfg, o, HALO) == shape
    decision = st.decide(cfg, o)
    windows = st.tile_specs(cfg, decision)
    spec.validate_plan(windows, cfg.ny, cfg.nx)
    assert all((w.cnx, w.cny) == shape for w in windows)
    assert decision.redundancy == len(windows)*shape[0]*shape[1]/(cfg.nx*cfg.ny)
    for w in windows:
        assert w.ci0 == 0 or w.halo_left >= HALO
        assert w.ci0 + w.cnx == cfg.nx or w.halo_right >= HALO
        assert w.cj0 == 0 or w.halo_south >= HALO
        assert w.cj0 + w.cny == cfg.ny or w.halo_north >= HALO


def test_host_thompson_restrictions(thompson, monkeypatch):
    from gpuwm.core import regional_speed
    o = st.StreamingOptions(mode="on", tile_nx=225, tile_ny=185, store="host",
                            nbuffers=2, resident_snapshot_bytes=1024)
    assert st._pinned_strip(thompson, replace(o, store="device"), 16) is None
    assert st._pinned_strip(thompson, replace(o, resident_snapshot_bytes=0), 16) is None
    assert st._pinned_strip(replace(thompson, nested=True), o, 16) is None
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: False)
    assert st._pinned_strip(thompson, o, 16) is None


def test_thompson_full_axis_is_priced_once(thompson):
    from gpuwm import downscale_pricing as dp
    from gpuwm.core import preflight
    from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory

    profile = preflight.DeviceLocalMemoryProfile(
        "NVIDIA GeForce RTX 5070 Ti", 70, 1536, compile_platform=("120", "13.4.92"))
    card = autoplan.Machine(16369909760, 32 * autoplan.GIB, device_profile=profile)
    with mynn_pricing_memory(total_bytes=16611278848, free_bytes=card.vram_bytes):
        p = dp.price_child(thompson, st.StreamingOptions(
            mode="on", tile_nx=225, tile_ny=369, store="host", nbuffers=2),
            machine=card, basis="test", profile=profile, forcing_intervals=1)
        d = p.decision
        got = st.admit_pinned_road(thompson, p.options, d, machine=card,
                                   resident_estimate=p.estimate)
        env = st.streamed_envelope(thompson, p.options, machine=card, decision=d,
                                   resident_estimate=p.estimate)
        assert got["window"] == [225 + HALO, 369]
        assert got["need_bytes"] == env.peak_vram_bytes


@pytest.mark.parametrize("mode", ["strict", "exact", "off", "adjoint"])
def test_no_fast_pins_in_reference_modes(monkeypatch, mode):
    from gpuwm import numerics, wrf_exact
    from gpuwm.core import regional_speed
    from tilestream import physics_inventory

    cfg = _thompson_cfg()
    o = st.StreamingOptions(mode="on", tile_nx=225, tile_ny=369,
                            store="host", nbuffers=2, resident_snapshot_bytes=1)
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    assert physics_inventory._standalone_mynn(cfg)
    assert st._pinned_strip(cfg, o, 16) == (241, 369)
    if mode == "off":
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    elif mode == "strict":
        monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    elif mode == "exact":
        monkeypatch.setattr(wrf_exact, "ENABLED", True)
    else:
        monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert not physics_inventory._standalone_mynn(cfg)
    assert st._pinned_strip(cfg, o, 16) is None
