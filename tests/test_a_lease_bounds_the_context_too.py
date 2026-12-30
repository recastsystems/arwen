"""A memory lease holds the CUDA context and the pool of its run: a reading with the context added back stays inside it."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from gpuwm import prepared_single_domain_forecast
from gpuwm.core import card_queue, device_probe, preflight
from gpuwm.core.device_inventory import DeviceLocalMemoryProfile
from tilestream import autoplan

MIB = 1 << 20
TOTAL, FREE = 16303 * MIB, 9000 * MIB
CARD = DeviceLocalMemoryProfile(name="test card", multiprocessor_count=84, max_threads_per_multiprocessor=1536,
                                default_stack_limit_bytes=1024, compile_platform=("120", "13.4.92"))
LEASES = {0: 5000 * MIB, 1: 4000 * MIB}


def _cards(monkeypatch, *, current, held, leased):
    """Two cards; the pool holds ``held`` bytes on the ``current`` one and nothing on the other."""
    now = [current]

    class Device:
        def __init__(self, number=None):
            self.id = now[0] if number is None else int(number)
            self.pci_bus_id = f"00000000:0{self.id}:00.0"

        def __enter__(self):
            self.before, now[0] = now[0], self.id
            return self

        def __exit__(self, *_):
            now[0] = self.before

    runtime = SimpleNamespace(
        memGetInfo=lambda: (FREE, TOTAL), deviceGetLimit=lambda which: 1024, is_hip=False, getDevice=lambda: now[0],
        getDeviceProperties=lambda number: {"name": b"test card", "multiProcessorCount": 84,
                                            "maxThreadsPerMultiProcessor": 1536})
    pool = SimpleNamespace(total_bytes=lambda: held if now[0] == current else 0)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(Device=Device, runtime=runtime), get_default_memory_pool=lambda: pool))
    monkeypatch.setattr(preflight, "cap_free_to_device_wide", lambda free, **_: (free, False))
    monkeypatch.setattr(preflight, "release_unreachable_device_memory", lambda *_: None)
    monkeypatch.setattr(preflight, "read_compile_platform", lambda: CARD.compile_platform)
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda *_: CARD)
    monkeypatch.setattr(card_queue, "granted_cards", lambda: ("0", "1") if leased else ())
    monkeypatch.setattr(device_probe, "pool_lease_budget_bytes", lambda device=0: LEASES[device] if leased else None)


@pytest.mark.parametrize("held", [0, 100 * MIB, 1500 * MIB])
@pytest.mark.parametrize("current", [0, 1])
def test_a_plan_stays_inside_the_lease_beside_what_the_run_holds(monkeypatch, current, held):
    _cards(monkeypatch, current=current, held=held, leased=True)
    left = LEASES[current] - held
    assert preflight.device_free_and_total_bytes() == (left, TOTAL)
    assert prepared_single_domain_forecast._free_device_bytes() == (left, TOTAL)
    machine = autoplan.Machine.detect(host_bytes=128 << 30, device=current)
    assert (machine.vram_bytes, machine.vram_beside_context_bytes) == (left, left)
    other = 1 - current                         # the pool of this run is not on that card
    assert preflight.device_free_and_total_bytes(other) == (LEASES[other], TOTAL)
    assert autoplan.Machine.detect(host_bytes=128 << 30, device=other).vram_bytes == LEASES[other]


def test_without_a_lease_the_context_is_added_back(monkeypatch):
    _cards(monkeypatch, current=0, held=1500 * MIB, leased=False)
    assert prepared_single_domain_forecast._free_device_bytes() == (FREE + CARD.own_context_bytes, TOTAL)
    machine = autoplan.Machine.detect(host_bytes=128 << 30)
    assert (machine.vram_bytes, machine.vram_beside_context_bytes) == (FREE + CARD.own_context_bytes, FREE)
