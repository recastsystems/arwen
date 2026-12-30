"""A main domain is charged the stack of the NSSL entries it launches, as a nest is.

The fallout through 64 levels has entries of its own. Above them the fast forecast's fallout runs in blocks of the
column's height on a card whose compiler was read (gpuwm.core.nssl2_fast.first_fall); any other card launches the
entries for 256 levels, which keep whole columns on the stack.
"""
from dataclasses import replace

import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.core import child_memory, child_price_terms as terms, nssl2, nssl2_driver_support, nssl2_fast, preflight as pf
from gpuwm.core.arwen_plus import offline_child_scope, settle_child
from gpuwm.experiment import experiment_from_run_config
from test_child_workspace import mapped, measured_mode  # noqa: F401

MIB = 1 << 20
DEEP = 15_504


def card(pair=("120", "13.4.92"), processors=70):
    return pf.DeviceLocalMemoryProfile("target", processors, 1536, 1024, compile_platform=pair)


def storm(nz, scheme=18):
    return mapped(nx=450, ny=369, nz=nz, mp_physics=scheme)


def test_the_launchers_and_the_price_change_at_the_same_level():
    assert nssl2._SHALLOW_KMAX == nssl2_driver_support._SHALLOW_KMAX == terms.SHALLOW_NSSL_LEVELS


@pytest.mark.parametrize("nz, deep", [(49, False), (64, False), (65, True)])
def test_a_main_domain_is_charged_the_entries_it_launches(nz, deep):
    # Breakage: 450 x 369 x 49 with NSSL was priced 1,485 MiB over what the card held.
    exp, profile = experiment_from_run_config(storm(nz), dp.PRICING_EPOCH), card()
    frames = pf.kernel_local_frame_bytes(exp, profile=profile)
    others = max(size for name, size in frames.items() if name not in ("nssl2", "nssl2_driver_support"))
    assert others < DEEP
    assert pf.kernel_local_memory_bytes(exp, profile=profile) == profile.reservation_bytes(DEEP if deep else others)


@pytest.mark.parametrize("nz", [49, 64, 65, 80, 120])
@pytest.mark.parametrize("processors", [70, 84, 170])
def test_a_main_domain_and_a_nest_have_one_rule(measured_mode, nz, processors):  # noqa: F811
    cfg, profile = storm(nz), card(processors=processors)
    with offline_child_scope():
        settle_child(cfg)
        exp = experiment_from_run_config(cfg, dp.PRICING_EPOCH)
        frames = pf.kernel_local_frame_bytes(exp, profile=profile)
        launched = terms.launched_nssl(frames, (cfg,), profile)
        assert nz <= 64 or nssl2_fast.falls_in_registers(nz, profile)
        assert launched["nssl2_driver_support"] == terms.SHALLOW_NSSL_FRAME
        held, margin = child_memory._outside_pool(exp, profile)
        main = pf.kernel_local_memory_bytes(exp, profile=profile)
    assert main == profile.reservation_bytes(max(launched.values()))
    if margin:      # The card of the census has a reading in its place. A nest's solvers are built for its column.
        nest = profile.reservation_bytes(max({**launched, "rrtmgp_rte": terms.paired_radiation_stack(profile, nz)}.values()))
        assert nest <= main and held - margin == -(-(profile.cuda_context_bytes + nest) // MIB) * MIB


@pytest.mark.parametrize("nz, pair", [(65, ("120", "13.9.1")), (80, ("120", "13.9.1")), (65, ("89", "13.4.92")),
                                      (129, ("120", "13.4.92"))])
def test_a_deep_domain_pays_the_deep_stack_where_its_fallout_was_not_read(measured_mode, nz, pair):  # noqa: F811
    cfg, profile = storm(nz), card(pair)
    exp = experiment_from_run_config(cfg, dp.PRICING_EPOCH)
    frames = pf.kernel_local_frame_bytes(exp, profile=profile)
    assert not nssl2_fast.falls_in_registers(nz, profile)
    assert terms.launched_nssl(frames, (cfg,), profile) is frames and frames["nssl2_driver_support"] >= DEEP
    assert pf.kernel_local_memory_bytes(exp, profile=profile) >= profile.reservation_bytes(DEEP)


def test_one_deep_domain_keeps_the_deep_stack():
    shallow, deep = storm(49), storm(80)
    frames = {"nssl2": DEEP, "nssl2_driver_support": DEEP, "rrtmgp_rte": 3600}
    assert terms.launched_nssl(frames, (shallow, deep), card()) is frames
    # A deep domain with another scheme launches none of them.
    assert max(terms.launched_nssl(frames, (shallow, replace(deep, mp_physics=8)), card()).values()) == 3600
    assert terms.launched_nssl(frames, (storm(49, 8),), card()) is frames
    # A larger reading than the one the pair was read with counts.
    grown = dict(frames, nssl2=18_000)
    assert terms.launched_nssl(grown, (shallow,), card()) is grown


def test_a_compiler_without_a_reading_is_charged_the_entries_it_launches():
    exp, profile = experiment_from_run_config(storm(49), dp.PRICING_EPOCH), card(("120", "13.9.1"))
    frames = terms.launched_nssl(pf.kernel_local_frame_bytes(exp, profile=profile), (exp.domains[0].run,), profile)
    assert frames["nssl2"] == frames["nssl2_driver_support"] == terms.UNREAD_NSSL_FRAME > 280
    assert pf.kernel_local_memory_bytes(exp, profile=profile) == profile.reservation_bytes(max(frames.values()))
    # An AMD card has its own bound for the memory of a thread.
    hip = replace(profile, backend="hip")
    whole = pf.kernel_local_frame_bytes(exp, profile=profile)
    assert terms.launched_nssl(whole, (exp.domains[0].run,), hip) is whole
