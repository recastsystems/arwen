"""Admission of the optional packed boundary rows in a host child."""
from dataclasses import replace

import pytest

from gpuwm.core import edge_store, streaming as st
from gpuwm.core.child_memory import child_forcing_words
from tilestream import autoplan as ap
from test_child_store_choice import _child, _plan, door, measured_mode  # noqa: F401
from test_child_window_inventory import child, price, window_machine, row_sizes, edge_cache  # noqa: F401


@pytest.fixture
def sent(monkeypatch):
    """No room for edge data on the card, whatever the limit."""
    monkeypatch.setattr(edge_store, "DEFAULT", edge_store.SENT)
    monkeypatch.setattr(edge_store, "WAYS", (edge_store.SENT,))


def _row_bytes(cfg, d):
    nx, ny = d.detail.get("balanced_window") or (
        d.tile_nx + 2 * d.halo, d.tile_ny + 2 * d.halo)
    return ((4 * child_forcing_words(replace(cfg, nx=nx, ny=ny)) + 511) // 512) * 512


@pytest.mark.parametrize("mp", [8, 18])
def test_separate_packed_host_rows_and_upload_slots(window_machine, mp, edge_cache, sent):
    cfg = child(700, 630, mp=mp)
    opts = dict(mode="on", tile_nx=140, tile_ny=210, nbuffers=2,
                vram_budget_bytes=14 * ap.GIB)
    p, env = price(cfg, window_machine, **opts)
    d = p.decision
    assert d.ntiles == 15 and d.detail["forcing_bank_bytes"] == 0
    row = _row_bytes(cfg, d)
    bank = sum((n + 511) // 512 * 512 for n in row_sizes(cfg, d)) if edge_cache else 15 * row
    assert d.detail["forcing_host_bank_bytes"] == bank
    slots = 2 * (1 << (row - 1).bit_length())
    assert slots > 2 * row
    assert env.forcing_host_bytes == bank + slots
    assert dict(env.terms)["host/forcing_upload_bytes"] == slots
    assert env.pinned_bytes == env.store_bytes + max(
        env.build_host_bytes, env.arena_bytes + bank + slots)
    assert env.host_bytes == env.pinned_bytes + env.boundary_table_bytes
    assert env.peak_host_bytes == env.host_bytes
    # A byte less than the claim drops the retained rows, preserving
    # the device decision and the pinned tile dimensions.
    floor = d.detail["host_claim_bytes"]
    low = replace(window_machine, host_bytes=floor - 1, pinned_fraction=1.)
    q, small = price(cfg, low, **opts)
    assert q.decision.detail["forcing_host_bank_bytes"] == 0
    assert small.forcing_host_bytes == 0
    assert small.peak_vram_bytes == env.peak_vram_bytes
    assert small.pinned_bytes < env.pinned_bytes
    exact = replace(low, host_bytes=floor)
    _, same = price(cfg, exact, **opts)
    assert same.pinned_bytes == env.pinned_bytes


# 7.6: two windows of 150 x 236 (halo 19) and the bank. At 7.5 the bank fits beside 148 x 234 (halo 18), not beside these.
@pytest.mark.parametrize("free", [7.6, 12])
def test_device_bank_excludes_a_host_bank(door, free):
    d = _plan(_child(18), free, "auto")
    assert d.detail["forcing_bank_bytes"] > 0
    assert d.detail["forcing_host_bank_bytes"] == 0


def test_auto_budgets_rows_using_the_balanced_compute_rectangle(door, edge_cache, sent):
    cfg = _child(18)
    d = _plan(cfg, 7.5, "auto")
    assert d.ntiles > 12 and d.detail["forcing_bank_bytes"] == 0
    row = _row_bytes(cfg, d)
    bank = (sum((n + 511) // 512 * 512 for n in row_sizes(cfg, d))
            if edge_cache else d.ntiles * row)
    assert d.detail["forcing_host_bank_bytes"] == bank
    store, arena = st._store_and_arena_bytes(cfg, d)
    assert st.pinned_host_claim_bytes(cfg, d) == pytest.approx(
        store + max(arena + bank + d.nbuffers * (1 << (row - 1).bit_length()),
                    d.detail["child_build"]["host_bytes"]), abs=1)


def test_repeated_pinned_admission_drops_a_stale_grant(window_machine, sent):
    cfg = child(700, 630)
    p, env = price(cfg, window_machine, mode="on", tile_nx=140, tile_ny=210,
                   nbuffers=2, vram_budget_bytes=14 * ap.GIB)
    d = p.decision
    assert d.detail["forcing_host_bank_bytes"] > 0
    low = replace(window_machine, host_bytes=env.pinned_bytes - 1, pinned_fraction=1.)
    admitted = st.admit_pinned_road(cfg, p.options, d, machine=low,
                                    resident_estimate=p.estimate)
    assert admitted["forcing_host_bank_bytes"] == d.detail["forcing_host_bank_bytes"] == 0
    assert st.pinned_host_claim_bytes(cfg, d) <= low.host_budget_bytes
    assert "host_claim_bytes" not in d.detail
    assert admitted["need_bytes"] == d.resident_bytes
