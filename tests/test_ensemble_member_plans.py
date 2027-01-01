"""Ensembles of the common physics sets are planned over one, two and four cards, with more members than fit at once.

THE BREAKAGE: a member was priced at the lower price a single forecast has. The parts of that price do not add up to its
total, so the plan of an ensemble with Thompson or NSSL members stopped with "a member's envelope is smaller than its
named parts", unless one card held all of them at once.
"""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from gpuwm.core import preflight as pf
from gpuwm.core.preflight import ExperimentMemoryEstimate
from gpuwm.core.resident_main import ordinary_storage_estimate
from gpuwm.ensemble import optional_routing, packing_policy as policy
from gpuwm.ensemble.admission import EnsembleMemoryModel, MemoryComponent
from gpuwm.ensemble.packing import CardBudget, pack_members
from tests.test_root_tile_price import CARDS, HRRR, RTE, _experiment, fast  # noqa: F401

GIB = 1 << 30
PROFILE = pf.DeviceLocalMemoryProfile(*CARDS["RTX 5090"], compile_platform=("120", "13.4.92"))
TOTAL, FREE = int(31.8 * GIB), int(30.5 * GIB)
PLAIN = {**HRRR, **RTE, "num_soil_layers": 9, "aer_init_opt": 0, "wif_input_opt": 0, "aer_opt": 0, "nz": 49,
         "eta_levels": [round(1.0 - (k / 49) ** 1.3, 5) for k in range(50)]}
THOMPSON = {"thompson_version": "wrf_461", "thompson_fork_snow_fall": "blend"}
YSU = {"bl_pbl_physics": 1, "sf_sfclay_physics": 1, "sf_surface_physics": 2, "num_soil_layers": 4,
       "mosaic_lu": 0, "mosaic_soil": 0}
MYJ = {"bl_pbl_physics": 2, "sf_sfclay_physics": 2, "sf_surface_physics": 2, "num_soil_layers": 4,
       "mosaic_lu": 0, "mosaic_soil": 0}
MYNN = {"bl_pbl_physics": 5, "sf_sfclay_physics": 5}
#: The aerosol-aware set as the wizard writes it, and a member of each other common microphysics with each boundary layer.
SETS = {"HRRR": HRRR, "HRRR with RTE": {**HRRR, **RTE, "num_soil_layers": 9}} | {
    f"{name} {layer}": {**PLAIN, **scheme, **mixing}
    for name, scheme in (("Thompson", {"mp_physics": 8, **THOMPSON}), ("NSSL", {"mp_physics": 18}),
                         ("Morrison", {"mp_physics": 10}), ("WSM6", {"mp_physics": 6}), ("P3", {"mp_physics": 50}))
    for layer, mixing in (("MYNN", MYNN), ("YSU", YSU), ("MYJ", MYJ))}


@pytest.fixture
def planned(tmp_path, fast, monkeypatch):  # noqa: F811
    monkeypatch.setattr(pf, "envelope_platform", lambda *a, **k: "linux")
    monkeypatch.setattr(optional_routing, "member_settings_scope", lambda inputs, **kwargs: nullcontext())
    known = {}

    def plan(suite, cards, members):
        if suite not in known:
            known[suite] = _experiment(tmp_path, SETS[suite], {}, (400, 360, 3000.0))
        exp = known[suite]
        prepared = SimpleNamespace(experiment=exp, boundary_interval_seconds=3600.0)
        roster = {f"m{number:02d}": prepared for number in range(members)}
        room = tuple(CardBudget(card, FREE, TOTAL) for card in range(cards))
        price = ordinary_storage_estimate(exp, profile=PROFILE, vram_gib=TOTAL / GIB)
        model = EnsembleMemoryModel((MemoryComponent("whole", "forecast", fixed_bytes=price.peak_envelope_bytes,
                                                     basis="envelope", evidence="the member's own price"),))
        fallback = pack_members(members, room, model, batched=False, concurrent_ordinary=True)
        found = policy.cohorts_for_run(
            fallback, roster, member_order=tuple(roster), hydro_settings=dict.fromkeys(roster), cards=room,
            profiles={card: PROFILE for card in range(cards)},
            admissions={card: ((), None) for card in range(cards)}, device_scope=lambda device: nullcontext())
        return price, fallback, found
    return plan


@pytest.mark.parametrize("suite", SETS)
def test_more_members_than_fit_at_once_are_planned_over_the_cards(planned, suite):
    for cards in (1, 2, 4):
        price, fallback, found = planned(suite, cards, 18)
        assert type(price) is ExperimentMemoryEstimate, suite
        parts = policy.member_price(price)
        assert parts.itemized_bytes + parts.margin_bytes + parts.shared_bytes == price.peak_envelope_bytes
        packing = fallback if found is None else found.packing
        placed = sorted(member for batch in packing.batches for member in batch.member_indices)
        assert placed == list(range(18)) and {batch.device_id for batch in packing.batches} == set(range(cards))
        assert all(batch.required_bytes <= FREE for batch in packing.batches)
        if cards == 1:
            assert packing.waves > 1        # more members than one card holds
