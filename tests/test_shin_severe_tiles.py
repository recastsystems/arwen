"""Old maxima stay with the owning cells. Lightning reads the preceding halo."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import severe_diagnostics as severe
from tilestream import gather, physics_inventory as inventory, rings, spec
from test_shin_tile_transfers import cfg  # noqa: F401


def _severe(cfg):
    cfg.nwp_diagnostics = cfg.uh_layers = 1
    cfg.enable_severe_diagnostics = True
    return cfg


@pytest.mark.parametrize("mosaic", [0, 1])
@pytest.mark.parametrize("publish", [False, True])
def test_severe_uses_both_reflectivity_directions_at_every_step(cfg, mosaic, publish):
    cfg.sf_surface_mosaic = mosaic
    _severe(cfg)
    assert inventory._standalone_shin(cfg)
    assert inventory.REFL_KEY not in inventory.StepInventory.likely_skipped_keys(cfg)
    physics = SimpleNamespace(eclipse=None, swint=None, topo_shortwave=None,
                              urban_coupler=None, surface_pbl_due_override=None)
    run = SimpleNamespace(pre_step_hook=None, store={}, tiles=[SimpleNamespace(physics=physics)])
    plan = inventory.StepInventory(dict)
    with plan.sweep(run, cfg, None, {}, publish_ephemeral=publish, refl_due=publish):
        assert inventory.REFL_KEY not in plan.inputs | plan.outputs
        assert inventory.REFL_KEY not in plan.interior_only
        for k in severe.FILTER_SLOTS:
            assert "scratch/" + k not in plan.inputs | plan.outputs | plan.interior_only
        for k in severe.RESET_SLOTS:
            assert "scratch/" + k in plan.interior_only - plan.inputs - plan.outputs
        for k in set(severe.HISTORY) - set(severe.RESET_SLOTS):
            assert "scratch/" + k in plan.inputs
            assert ("scratch/" + k in plan.outputs) == (not publish)
        for k in ("w_mean", "wspd10max", "up_heli_max02", "up_heli_max", "refd_max"):
            assert "scratch/" + k in plan.interior_only - plan.inputs - plan.outputs
        for k in ("hailcast_wdur", "hailcast_wup_mask"):
            assert "scratch/" + k not in plan.interior_only
        assert "fields/el_pbl" in plan.inputs & plan.outputs
    assert not (plan.interior_only or plan.inputs or plan.outputs)
    run.pre_step_hook = object()
    with plan.sweep(run, cfg, None, {}):
        assert not (plan.interior_only or plan.inputs or plan.outputs)


@pytest.mark.parametrize("change", [
    {"enable_severe_diagnostics": False}, {"uh_layers": 0},
    {"shinhong_scu_mixing": True}, {"gsd_diagnostics": 1},
])
def test_other_consumers_keep_the_complete_plan(cfg, change):
    _severe(cfg)
    for k, value in change.items():
        setattr(cfg, k, value)
    assert not inventory._standalone_transfers(cfg)


@pytest.mark.parametrize("balanced", [False, True])
def test_owned_window_is_exactly_the_scatter_rectangle(monkeypatch, balanced):
    monkeypatch.setattr(gather, "_runtime", lambda: SimpleNamespace(memcpyHostToDevice=1))
    for table in (gather._HostBatch, gather._DeviceWindows):
        monkeypatch.setattr(table, "build", lambda copies: None)
    x, y = 141, 113
    specs = spec.plan_tiles(x, y, 47, 57, 18, False, balance_edges=balanced)
    old = np.arange(x * y, dtype=np.int32).reshape(y, x)
    a, b = "scratch/sv_uh25_min", "scratch/sv_ltg_ema"
    source = {k: old for k in (a, b)}
    visits = np.zeros_like(old)
    for tile in specs:
        target = {k: np.full((tile.cny, tile.cnx), -1, dtype=np.int32) for k in source}
        copies = [
            gather._FieldCopy(k, "mass", 4, 1, old.shape, target[k].shape,
                              tile.cj0, tile.ci0, 0, 0, tile.cny, tile.cnx, 1)
            for k in source]
        plan = gather.TilePlan("gather", tile, copies, (), tuple(source))
        selected = gather._trim_host_gather(
            plan, source, target, (), frozenset(source), interior_only=inventory._SHIN_WINDOW)
        assert selected.copies[1] is plan.copies[1]
        part = selected.copies[0]
        assert part.nbytes == 4 * tile.interior_nx * tile.interior_ny
        src_y = slice(part.src_y, part.src_y + part.height)
        src_x = slice(part.src_x // 4, (part.src_x + part.w_bytes) // 4)
        dst_y = slice(part.dst_y, part.dst_y + part.height)
        dst_x = slice(part.dst_x // 4, (part.dst_x + part.w_bytes) // 4)
        target[a][dst_y, dst_x] = old[src_y, src_x]
        visits[src_y, src_x] += 1
        area = tile.interior_in_tile("mass")
        np.testing.assert_array_equal(target[a][area], old[tile.j0:tile.j1, tile.i0:tile.i1])
        target[a][area] = -1
        assert np.all(target[a] == -1)
        assert gather._trim_host_gather(plan, source, target, (), frozenset(source)) is plan
    assert np.all(visits == 1)


def test_ring_bands_omit_only_local_history(monkeypatch):
    monkeypatch.setattr(rings._WordBands, "build", lambda *a: None)
    plan = inventory.StepInventory(dict)
    owner = SimpleNamespace(_step_inventory=plan, _selected={})
    a, b = "scratch/sv_max_gust10", "scratch/sv_ltg_dvar"
    blocks = rings._BlockList("save", [(k, (10, 10), []) for k in (a, b)])
    plan.interior_only = inventory._SHIN_WINDOW
    selected = rings.RingArena._select(owner, blocks)
    assert [row[0] for row in selected.groups] == [b]
    plan.interior_only = frozenset()
    assert rings.RingArena._select(owner, blocks) is blocks
