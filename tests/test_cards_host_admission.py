"""Host admission for a single domain shared by several streaming cards."""
from dataclasses import replace
from math import ceil

import pytest

from gpuwm.core import streaming
from gpuwm.core.devices import tiles_set_aside
from gpuwm.core.devices_memory import include_streaming_over_cards
from tilestream.autoplan import CannotPlan, Machine
from tilestream.card_ring import ordered_specs
from tilestream.rings import saved_cells
from test_tiles_over_cards import _experiment


_GIB = 1 << 30
_TABLES = 313 * 2**20


def _gate(exp, *, host_available=None):
    gate = {"refuse": True, "verdict": "split", "devices": {
        "cards": [{"admission": "REFUSED"}] * 2, "host_boundary_bytes": _TABLES}}
    return include_streaming_over_cards(gate, exp, budgets={0: 128 * _GIB, 1: 128 * _GIB},
                                       host_available=host_available)


def _pinned(mode, *, budget=None, write_mode="ring"):
    exp = _experiment(mode, tile_nx=300, tile_ny=220, write_mode=write_mode)
    table = tiles_set_aside(exp.tiles, exp.domains)
    return exp if budget is None else replace(exp, tiles=replace(table, host_budget_bytes=budget))


@pytest.mark.parametrize("mode", ["auto", "on"])
def test_before_download_keeps_writer_room_even_with_a_pinned_tile(mode):
    # A pin goes straight past the usual automatic host search.
    exp = _pinned(mode, write_mode="shadow")
    admitted = _gate(exp)
    assert not admitted["refuse"], admitted["verdict"]
    data = admitted["tiles_over_cards"]
    assert data["write_mode"] == "shadow"
    assert 0 < data["card_bytes"] <= data["card_budget_bytes"]
    host = data["host"]
    assert host["boundary_bytes"] == _TABLES
    assert host["arena_bytes"] == host["store_bytes"]
    assert host["host_bytes"] == (2 * host["store_bytes"] + host["setup_bytes"]
                                  + host["writer_bytes"] + _TABLES)
    almost = host["host_bytes"] - 1
    refused = _gate(_pinned(mode, budget=almost, write_mode="shadow"))
    assert refused["refuse"] and "writer" in refused["verdict"]
    # The standard table does not require the second store.
    fits = _gate(_pinned(mode, budget=almost))
    assert not fits["refuse"], fits["verdict"]
    ring = fits["tiles_over_cards"]
    assert ring["write_mode"] == "ring"
    assert ring["host"]["host_bytes"] < almost < ring["host"]["shadow_host_bytes"]
    assert "two full stores" in fits["verdict"]


def test_admission_uses_the_workers_order_and_only_spare_memory_for_copies():
    exp = _pinned("on")
    cfg = exp.root.run
    table = tiles_set_aside(exp.tiles, exp.domains)
    machine = Machine(vram_bytes=128 * _GIB, host_bytes=400 * _GIB)

    def planned(budget):
        return streaming.decide_over_cards(
            exp, replace(table, host_budget_bytes=budget), (0, 1), machine=machine,
            reason="host admission", boundary_bytes=_TABLES)

    decision = planned(400 * _GIB)
    host = decision.detail["cards_host"]
    specs, ahead = ordered_specs(streaming.tile_specs(cfg, decision), 2, decision.nbuffers)
    cells = max(saved_cells(specs, ahead).values())
    assert host["arena_bytes"] == ceil(1.05 * host["store_bytes"] * cells / (cfg.nx * cfg.ny))
    assert host["upload_bytes"] > 0
    assert host["host_bytes"] == sum(host[k] for k in (
        "store_bytes", "arena_bytes", "upload_bytes", "setup_bytes", "writer_bytes", "boundary_bytes"))
    exact = planned(host["host_bytes"]).detail["cards_host"]
    assert exact["file_copy_bytes"] == 0
    assert exact["store_budget_bytes"] == exact["store_bytes"]
    with pytest.raises(CannotPlan, match="writer"):
        planned(host["host_bytes"] - 1)


def test_pinned_shadow_also_obeys_a_live_pin_limit():
    exp = _pinned("on", write_mode="shadow")
    table = tiles_set_aside(exp.tiles, exp.domains)
    machine = Machine(vram_bytes=128 * _GIB, host_bytes=400 * _GIB,
                      host_available_bytes=300 * _GIB, pin_ceiling_bytes=1, probe_device=0)
    with pytest.raises(CannotPlan, match="pinned host RAM"):
        streaming.decide_over_cards(exp, table, (0, 1), machine=machine, reason="host admission")


def test_full_snapshot_feature_is_charged_for_both_stores(monkeypatch):
    from tilestream import cards
    monkeypatch.setattr(cards, "can_ring", lambda cfg: False)
    data = _gate(_pinned("on"))["tiles_over_cards"]
    assert data["write_mode"] == "shadow"
    assert data["host"]["host_bytes"] == data["host"]["shadow_host_bytes"]


def test_fast_nssl_plans_private_double_buffers_without_a_shared_device_cache(tmp_path, monkeypatch):
    from gpuwm.core.devices import DeviceOptions
    from gpuwm.core.preflight import DeviceLocalMemoryProfile
    from tests.test_root_tile_price import CARDS, RTE, _experiment as regional

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    suite = {**RTE, "mp_physics": 18, "sf_sfclay_physics": 5, "bl_pbl_physics": 5,
             "sf_surface_physics": 3, "num_soil_layers": 9}
    exp = replace(regional(tmp_path, suite, {}, (1200, 960, 3000.0)), devices=DeviceOptions(count=2),
                  tiles=streaming.StreamingOptions(mode="auto"))
    profile = DeviceLocalMemoryProfile(*CARDS["RTX 5070 Ti"])
    machine = Machine(vram_bytes=int(10.91 * _GIB), host_bytes=90 * _GIB,
                      host_available_bytes=50 * _GIB, device_profile=profile)
    decision = streaming.decide_over_cards(
        exp, tiles_set_aside(exp.tiles, exp.domains), (0, 1), machine=machine, reason="admission")
    assert decision.write_mode == "ring" and decision.nbuffers == 2
    assert decision.ntiles >= 4 and decision.detail["balanced_window"]
    assert not decision.detail.get("card_home_bytes")
    assert decision.detail["forcing_bank_bytes"] == 0
    assert decision.detail["forcing_upload_bytes"] > 0
    assert decision.resident_bytes <= decision.budget_bytes
    from gpuwm.tiles_flags import TilesUse

    use = TilesUse.of(exp.root.run, tiles_set_aside(exp.tiles, exp.domains), decision, machine=machine)
    host = decision.detail["cards_host"]
    assert use.system_bytes == host["total_host_bytes"] + host["file_copy_bytes"]
    line = streaming.tiles_in_plain_words({1: decision}, use)
    assert "shared by 2 cards" in line and "one after another" not in line


def test_live_gate_cannot_spend_the_declared_targets_ram(monkeypatch):
    exp = _pinned("on")
    probe = Machine(vram_bytes=128 * _GIB, host_bytes=128 * _GIB, host_available_bytes=100 * _GIB,
                    host_source="probe", host_probe=(128 * _GIB, "probe"))
    monkeypatch.setattr(streaming, "planner_machine", lambda **kwargs: probe)
    assert not _gate(exp)["refuse"]
    refused = _gate(exp, host_available=16 * _GIB)
    assert refused["refuse"] and "host RAM" in refused["verdict"]


def test_only_an_explicit_budget_can_replace_an_unread_host(monkeypatch):
    exp = _pinned("on")
    monkeypatch.setattr(streaming, "planner_machine", lambda **kwargs: None)
    assert not _gate(exp)["refuse"]
    table = tiles_set_aside(exp.tiles, exp.domains)
    refused = _gate(replace(exp, tiles=replace(table, host_budget_bytes=None)))
    assert refused["refuse"] and "host_budget_bytes" in refused["verdict"]
