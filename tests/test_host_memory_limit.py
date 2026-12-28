"""How much host memory a streamed run may page-lock: one answer for the planner and the store.

Breakage this prevents: 47 percent of the memory was the limit on every
computer, although only Windows and WSL2 stop page-locking at half.  A plain
Linux computer with 91 GiB and 85 GiB free was refused every store above
42.8 GiB.  And a plan judged on the memory a computer HAS starts beside other
large runs and takes the computer down.
"""

from __future__ import annotations

import dataclasses

import pytest

from tilestream import autoplan, host_limit, hoststore

GIB = 1 << 30


def _computer(monkeypatch, *, total, free, half=False):
    monkeypatch.delenv(hoststore.PINNED_CEILING_ENV, raising=False)
    monkeypatch.setattr(hoststore, "host_memory", lambda: {
        "total": int(total * GIB), "available": int(free * GIB), "free": int(free * GIB)})
    monkeypatch.setattr(host_limit, "half_wall_system", lambda: half)
    monkeypatch.setattr(host_limit, "_own_bytes", lambda: 0)


def test_plain_linux_is_judged_by_the_memory_free_now(monkeypatch):
    _computer(monkeypatch, total=91, free=85)
    limit = host_limit.host_limit()
    assert limit.budget_bytes > 0.6 * 91 * GIB
    assert limit.budget_bytes * (1 + host_limit.BESIDE_STORE_SHARE) <= (85 - 8) * GIB
    hoststore.check_allocatable(limit.budget_bytes)

    _computer(monkeypatch, total=91, free=30)
    beside = host_limit.host_limit()
    assert beside.budget_bytes * (1 + host_limit.BESIDE_STORE_SHARE) <= (30 - 8) * GIB
    with pytest.raises(hoststore.HostMemoryExhausted, match="30.00 GiB is available"):
        hoststore.check_allocatable(40 * GIB)


@pytest.mark.parametrize("free", (90, 60))
def test_windows_and_wsl2_keep_the_share_below_their_wall(monkeypatch, free):
    _computer(monkeypatch, total=93.91, free=free, half=True)
    limit = host_limit.host_limit()
    assert limit.budget_bytes == int(int(93.91 * GIB) * 0.47)
    assert "half of the memory" in limit.words
    hoststore.check_allocatable(int(0.46 * 93.91 * GIB))
    with pytest.raises(hoststore.HostMemoryExhausted, match="47%"):
        hoststore.check_allocatable(int(0.48 * 93.91 * GIB))


def test_the_planner_and_the_store_give_one_answer(monkeypatch):
    for half in (False, True):
        _computer(monkeypatch, total=91, free=85, half=half)
        fraction, room = autoplan.this_host_share(91 * GIB)
        machine = autoplan.Machine(vram_bytes=16 * GIB, host_bytes=91 * GIB,
                                   pinned_fraction=fraction, host_room=room)
        limit = host_limit.host_limit()
        assert abs(machine.host_budget_bytes - limit.budget_bytes) <= 1
        assert machine.host_words == limit.words
        hoststore.check_allocatable(machine.host_budget_bytes)


def test_a_declared_budget_drops_the_words_of_the_reading(monkeypatch):
    _computer(monkeypatch, total=91, free=85)
    fraction, room = autoplan.this_host_share(91 * GIB)
    machine = dataclasses.replace(
        autoplan.Machine(vram_bytes=16 * GIB, host_bytes=91 * GIB,
                         pinned_fraction=fraction, host_room=room),
        host_bytes=20 * GIB, pinned_fraction=1.0, host_source="explicit")
    assert machine.host_budget_bytes == 20 * GIB
    assert machine.host_words == "100% of 20.0 GiB, from explicit"


def test_a_measured_wall_replaces_the_share_on_both_kinds(monkeypatch):
    for half in (False, True):
        _computer(monkeypatch, total=93.91, free=90, half=half)
        monkeypatch.setenv(hoststore.PINNED_CEILING_ENV, str(60 * GIB))
        assert host_limit.host_limit().budget_bytes == 60 * GIB
        hoststore.check_allocatable(58 * GIB)
        with pytest.raises(hoststore.HostMemoryExhausted, match="60.00 GiB"):
            hoststore.check_allocatable(62 * GIB)


def test_the_run_does_not_refuse_itself_for_the_memory_it_holds(monkeypatch):
    _computer(monkeypatch, total=91, free=85)
    before = host_limit.host_limit()
    _computer(monkeypatch, total=91, free=61)
    assert host_limit.host_limit(own_bytes=24 * GIB).budget_bytes == before.budget_bytes


@pytest.mark.parametrize("release, dxg, half", (
    ("6.8.0-45-generic", False, False),
    ("6.6.87.1-microsoft-standard-WSL2", False, True),
    ("6.6.87-custom", True, True)))
def test_the_kind_of_system_is_read_from_the_kernel_and_its_card(monkeypatch, release, dxg, half):
    import os
    import types

    monkeypatch.setattr(host_limit.sys, "platform", "linux")
    monkeypatch.setattr(os, "uname", lambda: types.SimpleNamespace(release=release), raising=False)
    exists = os.path.exists
    monkeypatch.setattr(os.path, "exists",
                        lambda path: dxg if path == "/dev/dxg" else exists(path))
    assert host_limit.half_wall_system() is half


@pytest.mark.parametrize("system", ("win32", "darwin"))
def test_a_system_that_is_not_plain_linux_keeps_the_careful_share(monkeypatch, system):
    monkeypatch.setattr(host_limit.sys, "platform", system)
    assert host_limit.half_wall_system()


@pytest.mark.parametrize("pinned", (4, 20, 45, 100))
def test_the_computer_a_refusal_names_would_hold_the_store(monkeypatch, pinned):
    for half in (False, True):
        _computer(monkeypatch, total=1, free=1, half=half)
        need = host_limit.memory_for(pinned * GIB) + (1 << 20)
        _computer(monkeypatch, total=need / GIB, free=need / GIB, half=half)
        assert host_limit.host_limit().budget_bytes >= pinned * GIB


def test_a_refusal_names_the_free_memory(monkeypatch):
    _computer(monkeypatch, total=91, free=40)
    fraction, room = autoplan.this_host_share(91 * GIB)
    machine = autoplan.Machine(vram_bytes=16 * GIB, host_bytes=91 * GIB,
                               pinned_fraction=fraction, host_room=room)
    assert "40.0 GiB of 91.0 GiB is free now" in machine.host_words


def test_a_half_wall_system_keeps_its_share_exactly(monkeypatch):
    """The share itself is handed to the planner, not budget / total rounded down to a byte."""
    from tilestream import autoplan, host_limit
    monkeypatch.delenv("GPUWM_PINNED_CEILING_BYTES", raising=False)
    monkeypatch.setattr(host_limit, "half_wall_system", lambda: True)
    share, room = autoplan.this_host_share(30 * (1 << 30) + 1)
    assert share == autoplan.PINNED_FRACTION and "half of the memory" in room[1]


def test_the_computer_a_refusal_names_is_of_the_kind_the_limit_came_from(monkeypatch):
    from dataclasses import replace
    from tilestream import autoplan, host_limit
    gib = 1 << 30
    described = autoplan.Machine(vram_bytes=16 * gib, host_bytes=64 * gib, name="described")
    assert described.computer_for(30 * gib) == int(30 * gib / autoplan.PINNED_FRACTION)
    monkeypatch.setattr(host_limit, "half_wall_system", lambda: False)
    here = replace(described, pinned_fraction=0.7, host_room=(0.7, "read here"))
    assert here.computer_for(30 * gib) == host_limit.memory_for(30 * gib) < described.computer_for(30 * gib)
