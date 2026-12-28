"""Budget the child build and the host-store sweep separately."""
from __future__ import annotations

from dataclasses import replace

import pytest

from test_offline_child_snapshot_price import CHILD_TOML, GIB, _auto, _card


@pytest.fixture(scope="module")
def child_cfg(tmp_path_factory):
    from gpuwm.offline_child import resolve_child_run_config
    path = tmp_path_factory.mktemp("child") / "child.toml"
    path.write_text(CHILD_TOML)
    return resolve_child_run_config(path)


def _envelope(cfg, pricing, machine):
    from gpuwm.core import streaming
    return streaming.streamed_envelope(cfg, pricing.options, machine=machine,
                                       decision=pricing.decision,
                                       resident_estimate=pricing.estimate)


def test_the_host_store_child_is_priced_with_its_snapshot_released(child_cfg):
    from gpuwm import downscale_pricing as dp
    machine = _card()
    pricing = dp.price_child(child_cfg, _auto(), machine=machine, basis=dp.DECLARED_BASIS)
    assert pricing.decision.stream and pricing.decision.store == "host"
    assert pricing.options.snapshot_released
    terms = dict(_envelope(child_cfg, pricing, machine).terms)
    assert "released" in terms["basis"]
    # The build (the whole child, no buffers) is priced and fits the budget.
    assert terms["build_bytes"] > pricing.options.resident_snapshot_bytes > 11.9 * 10 ** 9
    assert terms["build_bytes"] <= pricing.budget_bytes


def test_the_released_child_takes_fewer_larger_tiles(child_cfg):
    """With the snapshot beside the buffers this card got 42 tiles of 105 x 116; released, far fewer."""
    from gpuwm import downscale_pricing as dp
    machine = _card()
    released = dp.price_child(child_cfg, _auto(), machine=machine, basis=dp.DECLARED_BASIS)
    tiles = released.decision.ntiles
    assert tiles <= 12
    assert released.decision.tile_nx * released.decision.tile_ny >= 245 * 174


#: A 300 m child on a 16 GB card: MYNN with its surface layer, RUC with nine soil levels, NSSL 2-moment.  It was refused
#: for a 13.89 GiB build against a 13.55 GiB budget, and 686 x 618 was the largest that ran.  1.13 GiB of that price was
#: RUC work arrays that only a step makes.
MYNN_RUC_CHILD = dict(nx=699, ny=630, dx=300.0, dy=300.0, bl_pbl_physics=5, sf_sfclay_physics=5,
                      sf_surface_physics=3, num_soil_layers=9)


@pytest.fixture(scope="module")
def mynn_ruc(tmp_path_factory):
    import re
    from gpuwm.offline_child import resolve_child_run_config
    text = CHILD_TOML
    for key, value in MYNN_RUC_CHILD.items():
        text, count = re.subn(rf"(?m)^{key} = .*$", f"{key} = {value}", text)
        assert count == 1, key
    path = tmp_path_factory.mktemp("mynn_ruc") / "child.toml"
    path.write_text(text)
    return resolve_child_run_config(path)


def _price(cfg, machine, options=None, basis=None):
    from gpuwm import downscale_pricing as dp
    return dp.price_child(cfg, options or _auto(), machine=machine, basis=basis or dp.DECLARED_BASIS)


def test_the_child_that_was_refused_builds_on_the_card(mynn_ruc):
    """Measured on a card: 11.57 GiB for the whole process before the child was given back, and nothing in host memory."""
    from gpuwm import downscale_pricing as dp
    pricing = _price(mynn_ruc, _card(15.23))
    assert (pricing.decision.tile_nx, pricing.decision.tile_ny, pricing.decision.nbuffers) == (233, 315, 2)
    assert 11.57 * GIB < pricing.decision.resident_bytes < pricing.budget_bytes
    assert pricing.build_note is None
    whole = dp.resident_snapshot_bytes(pricing.options.resident_context.experiment, pricing.estimate)
    assert whole - pricing.options.resident_snapshot_bytes == pytest.approx(1.13 * GIB, rel=0.01)


def test_a_build_over_the_card_goes_through_host_memory(mynn_ruc):
    from gpuwm.core import streaming
    machine = _card(15.23)
    mynn_ruc = replace(mynn_ruc, nx=999, ny=900)
    pricing = _price(mynn_ruc, machine)
    decision = pricing.decision
    assert decision.stream and decision.store == "host"
    share = decision.detail["child_build"]
    # A run of it held 13.61 GiB of card pool, 0.69 GiB beside the pool and 8.29 GiB in host memory.
    assert share["build_bytes"] > 22.59 * GIB and 8.29 * GIB < share["host_bytes"] < 1.3 * 8.29 * GIB
    assert share["card_bytes"] == pricing.budget_bytes
    assert share["host_bytes"] == share["build_bytes"] - pricing.budget_bytes > 0
    envelope = _envelope(mynn_ruc, pricing, machine)
    assert envelope.peak_vram_bytes <= pricing.budget_bytes
    # The store is filled beside the build's share, and the arena is made after it: the larger of the two counts.
    assert envelope.build_host_bytes == share["host_bytes"]
    assert envelope.pinned_bytes == envelope.store_bytes + max(envelope.arena_bytes, share["host_bytes"])
    assert dict(envelope.terms)["build/host_bytes"] == share["host_bytes"]
    # One plain sentence in the plan, the printed line, the planner's text and the receipt.
    entry = pricing.plan_entry()
    assert "10.49 GiB of the build goes through host memory" in entry["build_note"]
    assert entry["build_host_bytes"] == share["host_bytes"]
    assert "through pinned host memory" in decision.detail["plan"]
    receipt = streaming.streaming_receipt(pricing.options, {2: decision})
    assert receipt["domains"]["2"]["child_build_note"] == entry["build_note"]


def test_a_build_the_card_holds_keeps_its_plan(mynn_ruc):
    """The largest child that ran before: the tiles and the budget it had, and no word of host memory."""
    from gpuwm.core import streaming
    pricing = _price(replace(mynn_ruc, nx=686, ny=618), _card(15.23))
    decision = pricing.decision
    assert (decision.tile_nx, decision.tile_ny, decision.nbuffers) == (343, 206, 2)
    assert decision.resident_bytes < 14_435_420_747 and decision.budget_bytes == 14_550_919_701
    entry = pricing.plan_entry()
    assert not [key for key in entry if key.startswith(("build", "analysis"))] and pricing.build_note is None
    assert "child_build" not in decision.detail and "child build" not in decision.detail["plan"]
    receipt = streaming.streaming_receipt(pricing.options, {2: decision})
    assert not [key for key in receipt["domains"]["2"] if key.startswith("child_build")]


def test_a_larger_child_is_limited_by_host_memory(mynn_ruc):
    from tilestream.autoplan import CannotPlan
    big = replace(mynn_ruc, nx=1000, ny=900)
    peak = _price(big, _card(15.23)).decision.detail["host_claim_bytes"]
    assert peak < 0.47 * 64 * GIB
    with pytest.raises(CannotPlan) as refused:
        _price(big, _card(15.23, host_gib=32))
    error = refused.value
    assert error.resource == "host" and error.detail["host_need_bytes"] == pytest.approx(peak, abs=2)
    text = str(error)
    assert "pinned host RAM at once" in text and "build that the card's 13.55 GiB cannot hold" in text
    # The figures it names are enough, each by itself.
    ram, free = _named(text, "computer with at least"), _named(text, "card with at least")
    assert _price(big, _card(15.23, host_gib=ram)).decision.stream
    assert _price(big, _card(free, host_gib=32)).decision.stream and free < 30
    assert "fits this computer" in text and "larger one" not in text
    nx, ny = error.detail["largest_child"]
    assert 800 < nx < 900
    assert _price(replace(big, nx=nx, ny=ny), _card(15.23, host_gib=32)).decision.stream
    # A store that is over the budget by itself is named with the build beside it.
    with pytest.raises(CannotPlan) as refused:
        _price(replace(mynn_ruc, nx=1600, ny=1440), _card(15.23))
    assert refused.value.detail["host_need_bytes"] > 77 * GIB


def _named(text, before):
    import re
    return float(re.search(re.escape(before) + r" ([0-9.]+) GiB", text).group(1))


def test_a_refusal_names_figures_that_are_enough(mynn_ruc):
    """A store over the host budget by itself was named without its arena, and a card that was short as well was not named."""
    from tilestream.autoplan import CannotPlan
    big = replace(mynn_ruc, nx=844, ny=760)
    with pytest.raises(CannotPlan) as refused:
        _price(big, _card(23.5, host_gib=16))
    assert _price(big, _card(23.5, host_gib=_named(str(refused.value), "computer with at least"))).decision.stream
    long = replace(mynn_ruc, nx=1600, ny=300)
    with pytest.raises(CannotPlan) as refused:
        _price(long, _card(3.4, host_gib=16))
    text = str(refused.value)
    free, ram = _named(text, "card with at least"), _named(text, "free and run it on a computer with at least")
    assert _price(long, _card(free, host_gib=ram)).decision.stream
    # The smaller card is named before the one that holds the child whole.
    with pytest.raises(CannotPlan) as refused:
        _price(mynn_ruc, _card(2.0))
    assert _named(str(refused.value), "card with at least") < 6


@pytest.mark.parametrize("shape,free,host,mode", [((200, 1600), 6.0, 12, "on"), ((4000, 3600), 15.23, 32, "auto")])
def test_the_largest_child_is_named_when_a_quarter_of_it_does_not_run(mynn_ruc, shape, free, host, mode):
    """A quarter of 200 x 1600 is too narrow to tile, and a quarter of 4000 x 3600 is still too large."""
    from gpuwm.core import streaming
    from tilestream.autoplan import CannotPlan
    options = streaming.StreamingOptions.from_mapping({"mode": mode})
    machine = _card(free, host_gib=host)
    child = replace(mynn_ruc, nx=shape[0], ny=shape[1])
    with pytest.raises(CannotPlan) as refused:
        _price(child, machine, options)
    nx, ny = refused.value.detail["largest_child"]
    assert _price(replace(child, nx=nx, ny=ny), machine, options).decision.stream
    with pytest.raises(CannotPlan):
        _price(replace(child, nx=int(nx * 1.03), ny=int(ny * 1.03)), machine, options)


def test_a_child_without_rrtmg_is_not_held_to_its_build_either(mynn_ruc):
    """Its tiles are priced by a measured rung, which kept the whole child beside them although the run gives it back."""
    from gpuwm.core import streaming
    dudhia = replace(mynn_ruc, ra_physics=0, ra_lw_physics=1, ra_sw_physics=1)
    pricing = _price(dudhia, _card(15.23))
    assert pricing.decision.stream and pricing.decision.resident_bytes <= pricing.budget_bytes
    assert pricing.build_note is None
    big = _price(replace(dudhia, nx=999, ny=900), _card(15.23))
    share = big.decision.detail["child_build"]
    assert share["host_bytes"] == share["build_bytes"] - big.budget_bytes > 0
    assert big.decision.resident_bytes <= big.budget_bytes
    kept = streaming.radiation_footprint(dudhia, replace(pricing.options, snapshot_released=False),
                                         resident_estimate=pricing.estimate, machine=_card(15.23))
    assert kept.released_child is None and kept.domain_fixed_bytes > 10 * GIB


def test_a_card_too_small_for_the_build_floor_or_a_tile_is_refused_for_the_card(mynn_ruc):
    from tilestream.autoplan import CannotPlan
    with pytest.raises(CannotPlan) as refused:
        _price(mynn_ruc, _card(3.0))
    assert refused.value.resource == "vram" and "with all it can spare in host memory" in str(refused.value)


def test_a_pinned_tiling_is_admitted_by_the_review_and_the_run_alike(mynn_ruc):
    from gpuwm import downscale_pricing as dp
    from gpuwm.core import streaming
    from tilestream.autoplan import CannotPlan
    pinned = streaming.StreamingOptions.from_mapping({"mode": "on", "tile_nx": 233, "tile_ny": 210, "nbuffers": 2})
    big = replace(mynn_ruc, nx=900, ny=840)
    for basis in (dp.DECLARED_BASIS, dp.MEASURED_BASIS):
        machine = _card(15.23)
        pricing = _price(big, machine, pinned, basis)
        share = pricing.decision.detail["child_build"]
        admitted = streaming.admit_pinned_road(big, pricing.options, pricing.decision, machine=machine,
                                               resident_estimate=pricing.estimate)
        assert admitted["child_build"] == share and admitted["need_bytes"] <= admitted["budget_bytes"]
        with pytest.raises(CannotPlan) as refused:
            _price(big, _card(15.23, host_gib=24), pinned, basis)
        assert refused.value.resource == "host"
        with pytest.raises(CannotPlan) as refused:
            streaming.admit_pinned_road(big, pricing.options, pricing.decision, machine=_card(15.23, host_gib=24),
                                        resident_estimate=pricing.estimate)
        assert refused.value.resource == "host"


def test_a_child_that_keeps_its_snapshot_keeps_its_price(child_cfg):
    """Only a build that is given back may leave the card: the device store and an unreleased one are priced as before."""
    from gpuwm.core import streaming
    from tilestream import autoplan
    machine = _card()
    pricing = _price(child_cfg, machine)
    released = streaming.radiation_footprint(child_cfg, pricing.options, resident_estimate=pricing.estimate,
                                             machine=machine)
    assert autoplan.with_build_budget(released, GIB).prepared_memory.build_host_bytes() > 0
    kept = streaming.radiation_footprint(child_cfg, replace(pricing.options, snapshot_released=False),
                                         resident_estimate=pricing.estimate, machine=machine)
    assert autoplan.with_build_budget(kept, GIB) is kept
    device = streaming.StreamingOptions.from_mapping({"mode": "auto", "store": "device"})
    with pytest.raises(autoplan.CannotPlan) as refused:
        _price(child_cfg, machine, device)
    assert refused.value.resource == "vram" and "kept on the card beside the tile buffers" in str(refused.value)


def test_the_price_and_the_allocator_hold_the_same_reserve():
    from gpuwm.core.build_spill import CARD_RESERVE_BYTES
    from gpuwm.core.prepared_tile_memory import BUILD_CARD_RESERVE_BYTES
    assert BUILD_CARD_RESERVE_BYTES == CARD_RESERVE_BYTES


def test_the_parent_analysis_is_stated_at_its_measured_peak(mynn_ruc):
    from gpuwm.downscale_pricing import analysis_host_bytes
    for shape, held in (((699, 630), 12.83), ((999, 900), 25.53)):
        assert analysis_host_bytes(replace(mynn_ruc, nx=shape[0], ny=shape[1])) / GIB == pytest.approx(held, rel=0.03)


@pytest.mark.parametrize("pinned", [False, True])
def test_host_refusal_prices_interpolation_apart_from_the_store(mynn_ruc, pinned):
    from gpuwm import downscale_pricing as dp
    from gpuwm.core import streaming
    from tilestream.autoplan import CannotPlan

    cfg = replace(mynn_ruc, nx=924, ny=840)
    tiles = (streaming.StreamingOptions(
        mode="on", tile_nx=308, tile_ny=420, nbuffers=2) if pinned else _auto())
    with pytest.raises(CannotPlan) as refused:
        dp.price_child(cfg, tiles, machine=_card(15.23, host_gib=24),
                       basis=dp.MEASURED_BASIS, _search_smaller=False)
    error = refused.value
    assert error.resource == "host"
    assert error.detail["analysis_host_bytes"] == dp.analysis_host_bytes(cfg)
    assert error.detail["host_need_bytes"] == pytest.approx(
        error.detail["store_bytes"] + error.detail["build_host_bytes"], abs=1)
    assert "22.67 GiB of ordinary host RAM" in str(error)
    assert "GiB of device memory" in str(error)


def test_other_routes_release_nothing():
    from gpuwm.core import streaming
    assert streaming.OFF.snapshot_released is False
    assert _auto().snapshot_released is False
    assert "snapshot_released" not in streaming.StreamingOptions.from_mapping(
        {"mode": "auto"}).to_mapping()


def test_help_names_the_release():
    import subprocess
    import sys
    from gpuwm.downscale_pricing import CHILD_SNAPSHOT_HELP_PHRASE, CHILD_STREAM_HELP_PHRASE
    out = subprocess.run(
        [sys.executable, "-c", "from gpuwm.cli import main; main([\"downscale\", \"--help\"])"],
        capture_output=True, text=True).stdout
    assert out.count(CHILD_STREAM_HELP_PHRASE) == 1
    assert out.count(CHILD_SNAPSHOT_HELP_PHRASE) == 1


def test_the_store_survey_names_the_field_that_went_non_finite(monkeypatch):
    """The released child's NaN survey reads the store by its own member names (``state/u``).

    It used to look the bare attribute names up, found nothing in a real store, and told a run that had just gone
    non-finite that no carrier was non-finite.
    """
    from types import SimpleNamespace

    import numpy as np
    from gpuwm.core import dycore
    from gpuwm.offline_child_run import _survey_nonfinite_store

    if dycore.cp is None:   # no CuPy (the public CPU job): numpy holds every array here
        monkeypatch.setattr(dycore, "cp", SimpleNamespace(get_array_module=lambda array: np))

    class _Stepper:
        def read_store(self):
            u = np.ones((4, 5, 7), np.float32)
            u[1, 2, 3] = np.nan
            return {"state/u": u, "state/w": np.ones((5, 5, 6), np.float32),
                    "state/thp": np.ones((4, 5, 6), np.float32),
                    "scratch/mp_rainnc": np.full((5, 6), np.nan, np.float32)}

    survey = _survey_nonfinite_store(_Stepper())
    assert "error" not in survey
    assert set(survey["surveyed"]) == {"U", "W", "T"}
    (entry,) = survey["fields"]
    assert entry["field"] == "U" and entry["count"] == 1
    assert entry["cell"] == {"k": 1, "j": 2, "i": 3}
