"""The first plan of a nest, made before any card is asked.

The reference profiles carry no compiler. NSSL through 64 levels never
launches the 256-level entries there either, so the plan charges the small
stack; the run prices the nest again on the card it finds.
"""
from dataclasses import replace

import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.core import child_memory, child_price_terms as terms, preflight as pf
from gpuwm.core import regional_speed, streaming
from gpuwm.core.arwen_plus import offline_child_scope, settle_child
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from gpuwm.domain_wizard import card_assumed_free_gib
from gpuwm.experiment import experiment_from_run_config
from test_child_workspace import mapped, measured_mode  # noqa: F401
from tilestream import autoplan
from tilestream.autoplan import CannotPlan, Machine

GIB = 1 << 30
MIB = 1 << 20
ABSENT = (pf.MEASURED_LOCAL_MEMORY_PROFILE, pf.LARGE_CARD_LOCAL_MEMORY_PROFILE)
APPROVED = ("120", "13.4.92")
UNLISTED = [("120", "13.9.1"), ("120", "13.0.88"), ("120", "13.3.33"),
            ("89", "13.2.51")]


@pytest.fixture(autouse=True)
def door(measured_mode, monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(pf, "host_platform", lambda: "linux")
    rates = autoplan.TransferRates(
        d2h=45.7, d2h_pitch=39.46, d2h_seam=3.84, device_copy=738.95,
        duplex=32.94, h2d=24.99, h2d_pitch=41.03, h2d_seam=3.95)
    monkeypatch.setattr(autoplan, "_probe_rates", lambda *a, **k: rates)


def severe(mp=18, **changes):
    cfg = mapped(nx=700, ny=630, nz=49, mp_physics=mp, dx=300., dy=300., dt=1.5,
                 spec_bdy_width=21, relax_zone=20, enable_severe_diagnostics=True,
                 nwp_diagnostics=1)
    return replace(cfg, **changes)


def card(pair, processors=70):
    return pf.DeviceLocalMemoryProfile("target", processors, 1536, 1024, compile_platform=pair)


def first_plan(cfg, profile, gib):
    free = int(card_assumed_free_gib(gib) * GIB)
    machine = Machine(free, 62 * GIB, device_profile=profile)
    with offline_child_scope(), mynn_pricing_memory(
            total_bytes=16_652_042_240, free_bytes=int(15.2 * GIB)):
        settle_child(cfg)
        return dp.price_child(
            cfg, replace(streaming.OFF, mode="on", store="host", write_mode="ring"),
            machine=machine, basis=dp.DECLARED_BASIS, vram_gib=gib, profile=profile,
            _search_smaller=False).decision


def windows(cfg, profile, gib):
    return first_plan(cfg, profile, gib).ntiles


def outside(cfg, profile):
    with offline_child_scope():
        settle_child(cfg)
        return child_memory._outside_pool(experiment_from_run_config(cfg, dp.PRICING_EPOCH), profile)


# The smallest card has no room for busy fields beside what a window hands the next: 24 windows with the edges on the
# card are expected to be faster there than 28 without. With the cell the limited transport reads beyond the last stage
# (a halo of 19 here) the same holds with Thompson.
@pytest.mark.parametrize("gib, count", [(7.32421875, 24), (10., 18), (12., 15)])
def test_first_plan_with_nssl_fits_small_cards(gib, count):
    assert windows(severe(), ABSENT[0], gib) == count


@pytest.mark.parametrize("gib, count", [(7.32421875, 24), (10., 18), (12., 12)])
def test_first_plan_with_thompson_fits_them_too(gib, count):
    assert windows(severe(8), ABSENT[0], gib) == count


@pytest.mark.parametrize("profile", ABSENT)
@pytest.mark.parametrize("nz", [49, 64, 65, 80])
def test_unasked_card_takes_the_stack_that_is_launched(profile, nz):
    held, margin = outside(severe(nz=nz), profile)
    frames = pf.kernel_local_frame_bytes(
        experiment_from_run_config(severe(nz=nz), dp.PRICING_EPOCH), profile=profile)
    if nz <= 64:
        frames = {**frames, "nssl2": 112, "nssl2_driver_support": 112}
    frames["rrtmgp_rte"] = 28 * (nz + 1) + 24       # the solvers are built for the column, not for 128 layers
    expected = profile.cuda_context_bytes + profile.reservation_bytes(max(frames.values()))
    assert margin == 256 * MIB
    assert held == (expected + MIB - 1) // MIB * MIB + margin


@pytest.mark.parametrize("pair", [None, *UNLISTED])
def test_a_compiler_nobody_has_read_is_charged_a_little_more_than_the_ones_read(pair):
    """Breakage: the 256-level stack, 1.5 GiB no step takes, left the severe nest on an 8 GB card 9 windows with one
    buffer and a step 40 percent longer."""
    profile, read = card(pair), card(("89", "13.4.92"))
    assert not terms.shallow_nssl_checked(profile)
    held, margin = outside(severe(), profile)
    known, modules = outside(severe(), read)
    assert margin == 256 * MIB > modules and 0 < held - margin - (known - modules) < 32 * MIB
    own, best = (first_plan(severe(), p, 7.32421875).detail["predicted_ms"] for p in (profile, card(APPROVED)))
    assert best <= own < 1.1 * best
    # Above 64 levels the deep entries run, and their stack was read with every compiler.
    deep = pf.kernel_local_memory_bytes(experiment_from_run_config(severe(nz=80), dp.PRICING_EPOCH), profile=profile)
    assert deep == profile.reservation_bytes(terms.DEEP_NSSL_FRAME)


def test_the_reference_is_known_by_identity():
    copy = replace(ABSENT[0])
    assert copy == ABSENT[0]
    assert terms.shallow_nssl_checked(ABSENT[0]) and not terms.shallow_nssl_checked(copy)


def test_listed_compilers_keep_their_price():
    assert terms.shallow_nssl_checked(card(APPROVED))
    assert terms.shallow_nssl_checked(card(("89", "13.4.92")))
    assert outside(severe(), card(APPROVED)) == (576 * MIB, 0)


def test_child_pool_cannot_act_on_the_reference(monkeypatch):
    """It asks for 70 processors. Both references have more, whatever the table says."""
    before = [outside(severe(), p) for p in ABSENT]
    ordinary = terms.price_checked
    monkeypatch.setattr(terms, "price_checked",
                        lambda pair, name: name == "child_pool" or ordinary(pair, name))
    assert [outside(severe(), p) for p in ABSENT] == before


def test_too_small_a_budget_still_refuses():
    with pytest.raises(CannotPlan):
        windows(severe(), ABSENT[0], 3.)


@pytest.mark.parametrize("layers, read", [(50, 1424), (62, 1760), (65, 1840), (77, 2176), (81, 2288), (93, 2624)])
def test_the_radiation_stack_follows_the_layers(layers, read):
    """Largest stack of the paired solvers in the built kernels, four compilers alike."""
    assert read <= terms.paired_radiation_stack(card(APPROVED), layers - 1) <= read + 8
    assert terms.paired_radiation_stack(card(APPROVED), 30) == terms.paired_radiation_stack(card(APPROVED), 49)
    assert 1.1 * read < terms.paired_radiation_stack(card(None), layers - 1) < 1.15 * read


def test_the_severe_nest_whole_is_priced_just_over_what_a_card_held():
    """700 x 630 x 49 on a 16 GiB card of 84 processors, 15 steps with radiation, a frame and a checkpoint.

    One run held 14,488 MiB at its most, 566 of them outside the pool; another 14,200. It has to run whole there,
    and the price may not go under either.
    """
    cfg, profile = severe(nssl_ccn_on=0), card(APPROVED, 84)
    machine = Machine(int(15.2 * GIB), 62 * GIB, device_profile=profile)
    with offline_child_scope(), mynn_pricing_memory(total_bytes=16_652_042_240, free_bytes=int(15.2 * GIB)):
        settle_child(cfg)
        price = dp.price_child(cfg, streaming.OFF, machine=machine, basis=dp.MEASURED_BASIS, vram_gib=15.5,
                               profile=profile, forcing_intervals=1, parent_top_pa=5000.).estimate
    assert 566 * MIB <= price.non_pool_device_bytes <= 640 * MIB
    assert 14_488 * MIB <= price.peak_envelope_bytes <= 1.03 * 14_488 * MIB
