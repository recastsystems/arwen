"""Plan the same two-card shadow store on a declared and on a live host."""
from dataclasses import replace

import pytest

from gpuwm.core import streaming
from gpuwm.core.devices import tiles_set_aside
from tilestream.autoplan import CannotPlan, Machine
from test_tiles_over_cards import _experiment

_GIB = 1 << 30


@pytest.mark.parametrize("mode", ["auto", "on"])
def test_explicit_host_is_the_target_of_a_multi_card_review(mode):
    exp = _experiment(mode)
    table = tiles_set_aside(exp.tiles, exp.domains)
    # A 400 GiB planning target is deliberately larger than this 32 GiB host.
    probe = Machine(vram_bytes=24 * _GIB, host_bytes=32 * _GIB, host_source="probe",
                    host_probe=(32 * _GIB, "probe"), host_available_bytes=16 * _GIB,
                    pin_ceiling_bytes=8 * _GIB)
    def review(machine, request=table):
        return streaming.decide_over_cards(exp, request, (0, 1), machine=machine,
                                           reason="two-card admission")

    declared = Machine(vram_bytes=probe.vram_bytes, host_bytes=table.host_budget_bytes)
    actual, expected = review(probe), review(declared)
    assert actual.stream and actual.cards == (0, 1)
    assert (actual.tile_nx, actual.tile_ny, actual.ntiles) == (
        expected.tile_nx, expected.tile_ny, expected.ntiles)
    assert probe.pinned_budget_bytes <= 8 * _GIB
    # A small declaration, a measured runtime host, an independent cap and
    # a request with no host declaration must each retain the refusal.
    for machine, request in (
        (probe, replace(table, host_budget_bytes=_GIB)),
        (replace(probe, probe_device=0), table),
        (replace(probe, host_limit_bytes=_GIB), table),
        (probe, replace(table, host_budget_bytes=None)),
    ):
        with pytest.raises(CannotPlan, match="host RAM"):
            review(machine, request)
