"""What a process still holds of its card from the run before is not missing for the next piece of a following child."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from gpuwm import downscale_pricing
from gpuwm.core import preflight
from tilestream.autoplan import Machine

GIB = 2**30


def _machine(free_gib: float) -> Machine:
    return Machine(vram_bytes=int(free_gib * GIB), host_bytes=64 * GIB, vram_beside_context_bytes=int((free_gib - 0.25) * GIB))


@pytest.fixture
def held(monkeypatch):
    """A process that has run nothing yet and will keep 1.2 GiB of its card after a run."""
    monkeypatch.setattr(downscale_pricing, "_before_any_run", {"free": None, "ran": False})
    monkeypatch.setattr(preflight, "non_pool_device_bytes", lambda exp, *, profile=None: int(0.8 * GIB))
    monkeypatch.setattr(downscale_pricing, "_pool_bytes", lambda: int(0.4 * GIB))
    return lambda free: downscale_pricing.with_own_store(_machine(free), SimpleNamespace(), None)


def test_the_first_piece_is_priced_on_what_is_free(held):
    assert held(7.5) == _machine(7.5)
    assert held(6.3) == _machine(6.3)       # another program came, nothing ran here


@pytest.mark.parametrize("free,counts", [
    (6.5, 7.5),     # less is missing than this process holds
    (6.3, 7.5),     # exactly that: the context, the kernels' memory and the tables stayed
    (4.0, 5.2),     # another program took the rest
    (8.0, 8.0),     # another program has gone
])
def test_a_later_piece_gets_back_what_this_process_holds(held, free, counts):
    held(7.5)
    downscale_pricing.ran_here()
    card = held(free)
    assert card.vram_bytes == pytest.approx(counts * GIB, abs=2)
    assert card.vram_bytes - card.vram_beside_context_bytes == pytest.approx(0.25 * GIB, abs=2)


def test_nothing_is_given_back_where_no_first_piece_was_read(held):
    downscale_pricing.ran_here()
    assert held(6.3) == _machine(6.3)
    assert downscale_pricing.with_own_store(None, SimpleNamespace(), None) is None
