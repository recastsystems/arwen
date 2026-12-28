"""Prepared root planning, with a synthetic per-window allocation model."""
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from gpuwm.config import RunConfig
from gpuwm.core import streaming
from tilestream import autoplan

GIB = 1 << 30


@dataclass(frozen=True)
class Footprint:
    host_window_high_water: bool = False
    radiation_transient_bytes: int = 0
    paired: bool = True

    @property
    def prepared_memory(self):
        return SimpleNamespace(paired_thompson=self.paired,
                               pool_headroom=1.19, snapshot_road=False)

    def store_bytes(self, cells):
        return 280 * cells

    def vram_bytes(self, cells, buffers, shape):
        assert cells == shape[0] * shape[1] * 49
        return 4 * GIB + 945 * cells * buffers


@pytest.fixture
def root(monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    cfg = RunConfig(nx=1200, ny=1000, nz=49, dx=3000., dy=3000., dt=15.,
                    moist=True, mp_physics=8, specified=True, time_step_sound=4,
                    nwp_diagnostics=1, km_opt=4, diff_opt=2,
                    sf_surface_physics=3, bl_pbl_physics=5, sf_sfclay_physics=5,
                    num_soil_layers=9, ztop=20000., run_seconds=600.)
    opt = streaming.StreamingOptions(
        mode="auto", store="host",
        resident_context=SimpleNamespace(experiment=SimpleNamespace(domains=(cfg,))))
    return cfg, opt


def test_root_prefers_lowest_estimated_time_that_fits(root, monkeypatch):
    cfg, opt = root
    monkeypatch.setattr(streaming, "radiation_footprint", lambda *a, **kw: Footprint())
    for gib, count, window in ((14.54, 12, (327, 358)), (18.30, 9, (424, 358))):
        machine = autoplan.Machine(int(gib * GIB), 64 * GIB)
        decision = streaming.decide(cfg, opt, machine=machine,
                                    resident_estimate=object(), allow_resident=False)
        assert decision.stream and decision.ntiles == count
        assert decision.nbuffers == 2 and decision.halo == 18
        assert decision.detail["balanced_window"] == window
        assert decision.resident_bytes <= decision.budget_bytes <= machine.vram_bytes
        assert 0 < decision.detail["host_claim_bytes"] <= machine.host_budget_bytes
        assert decision.detail["predicted_ms"] > 0
        specs = streaming.tile_specs(cfg, decision)
        assert len(specs) == count
        assert all((s.cnx, s.cny) == window for s in specs)


@pytest.mark.parametrize("key,value", [
    ("GPUWM_WRF_EXACT", "1"), ("GPUWM_FAST_DEFAULTS", "0"),
    ("GPUWM_NUMERICS", "strict")])
def test_keep_existing_numerics_and_manual_controls(root, monkeypatch, key, value):
    cfg, opt = root
    assert autoplan.root_host_eligible(cfg, opt)
    for change in (dict(halo=20), dict(nbuffers=1), dict(write_mode="shadow"),
                   dict(pipeline="naive"), dict(resident_snapshot_bytes=1)):
        assert not autoplan.root_host_eligible(cfg, replace(opt, mode="on", **change))
    monkeypatch.setenv(key, value)
    assert not autoplan.root_host_eligible(cfg, opt)


def test_capacity_guards_and_redundancy_limit(root):
    cfg, opt = root
    machine = autoplan.Machine(16 * GIB, 64 * GIB)
    plan = autoplan.balanced_root_plan
    assert plan(cfg, replace(opt, max_redundancy=1.0), machine, Footprint(), 18) is None
    assert plan(cfg, opt, replace(machine, host_bytes=GIB), Footprint(), 18) is None
    assert plan(cfg, opt, replace(machine, vram_bytes=GIB), Footprint(), 18) is None
    for fp in (Footprint(paired=False), Footprint(radiation_transient_bytes=GIB)):
        assert autoplan.root_window_footprint(fp) is fp
    custom = replace(machine, vram_headroom=.2)
    assert autoplan.budget_for(custom, autoplan.root_window_footprint(
        Footprint())) == custom.vram_budget_bytes
