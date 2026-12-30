"""A card named by its model is priced with its own processors; a memory size alone with the most a card of it has."""
import pytest

from gpuwm import downscale_pricing as dp
from gpuwm import domain_wizard as dw
from gpuwm.core.child_price_terms import card_not_asked
from gpuwm.core.device_inventory import (LARGE_CARD_LOCAL_MEMORY_PROFILE, LARGEST_CARDS, MEASURED_LOCAL_MEMORY_PROFILE,
                                         NAMED_CARD_PROCESSORS, NAMED_CARD_THREADS, most_processors)


@pytest.mark.parametrize("name, count, gib", [
    ("RTX 5080", 84, 16.), ("NVIDIA GeForce RTX 5070 Ti", 70, 16.), ("rtx4090", 128, 24.), ("5090", 170, 32.),
    ("RTX 4090 Laptop", 76, 16.), ("RTX 3080 10GB", 70, 10.), ("RTX PRO 6000", 188, 95.6)])
def test_a_named_model_has_its_own_processors(name, count, gib):
    sizing = dw.resolve_sizing_budget(name, None)
    assert sizing.device_profile.multiprocessor_count == count and sizing.vram_gib == gib and not sizing.measured
    # It was named, not read: the answer stays an estimate, and only this model's count is tried again.
    assert card_not_asked(sizing.device_profile) and sizing.device_profile.compile_platform is None
    assert {card.multiprocessor_count for card in dp.cards_not_read(sizing.device_profile)} == {count}


@pytest.mark.parametrize("name", ["16gb", "10", "24 GB"])
def test_a_size_alone_names_no_card(name):
    for sizing in (dw.resolve_sizing_budget(name, None), dw.resolve_sizing_budget(None, 16.)):
        assert not sizing.measured and card_not_asked(sizing.device_profile)
        assert sizing.device_profile.multiprocessor_count == most_processors(sizing.vram_gib)
    assert {card.multiprocessor_count for card in dp.cards_not_read()} == {6, 70}


def test_the_size_can_be_given_beside_the_model():
    sizing = dw.resolve_sizing_budget("RTX 5080", 15.)
    assert sizing.vram_gib == 15. and sizing.device_profile.multiprocessor_count == 84


def test_the_counts_have_a_memory_row_and_the_measured_cards_agree():
    assert set(NAMED_CARD_PROCESSORS) <= set(dw.KNOWN_CARD_VRAM_GIB)
    assert set(dw.KNOWN_CARD_VRAM_GIB) == set(NAMED_CARD_PROCESSORS)
    assert NAMED_CARD_PROCESSORS["5090"] == MEASURED_LOCAL_MEMORY_PROFILE.multiprocessor_count
    assert NAMED_CARD_PROCESSORS["pro6000"] == LARGE_CARD_LOCAL_MEMORY_PROFILE.multiprocessor_count


@pytest.mark.parametrize("gib, count", [(4., 6), (8., 14), (10., 26), (16., 10), (24., 56), (32., 80), (48., 72), (96., 132)])
def test_a_size_stands_for_the_cards_that_are_made_in_it(gib, count):
    """No card of 24 GiB has 14 processors, so none is taken for a plan that only such a card holds."""
    cards = list(dp.cards_not_read(None, gib))
    assert min(card.multiprocessor_count for card in cards) == count
    assert {card.multiprocessor_count for card in cards} == ({count, 70} if count < 70 else {count})
    assert [card.multiprocessor_count for card in dp.cards_not_read(None, gib, main=True)] == [count]


def test_a_compiler_that_saves_nothing_more_is_not_asked():
    from gpuwm.core.storm_platform import AUDITED_PLATFORMS
    asked = [card.compile_platform for card in dp.cards_not_read(None, 32.)]
    prices = {pair: {part for part in parts if part == part.lower()} for pair, parts in AUDITED_PLATFORMS.items()}
    assert asked[0] == ("120", "13.4.92") and len(asked) < len(prices)
    assert all(any(has <= prices[pair] for pair in asked) for has in prices.values())


@pytest.mark.parametrize("gib, count", [
    (2., 20), (4., 20), (6., 32), (7.6, 48), (8., 48), (10., 68), (12., 80), (15.92, 84), (16., 84), (20., 84),
    (23.5, 128), (24., 128), (31.84, 170), (32., 170), (40., 144), (48., 142), (80., 176), (95.6, 188), (96., 188),
    (180., 214), (288., 214)])
def test_a_size_alone_is_priced_on_the_largest_card_of_it(gib, count):
    """Every size up to 32 GB was priced on the RTX 5090 (170), so an 8 GB card was offered two thirds of its domain;
    96 GB is the RTX PRO 6000."""
    from gpuwm.core.preflight import card_local_memory_profile
    assert most_processors(gib) == count
    profile = card_local_memory_profile(gib)
    assert profile.multiprocessor_count == count and card_not_asked(profile)
    sizing = dw.resolve_sizing_budget(None, gib)
    assert sizing.device_profile is profile
    assert f"the largest card of {gib:g} GiB, {count} processors" in sizing.note and "--card" in sizing.note
    assert "--card" not in dw.resolve_sizing_budget(None, gib, declare=("--vram-gib",)).note


def test_no_card_that_can_be_named_has_more_threads_than_its_size_is_priced_on():
    for model, count in NAMED_CARD_PROCESSORS.items():
        threads = count * NAMED_CARD_THREADS.get(model, 1536)
        # The V100 is priced by its name (LARGEST_CARDS); the count of the RTX 3080 is that of its 12 GB card.
        if model not in ("v100", "3080"):
            assert threads <= 1536 * most_processors(dw.KNOWN_CARD_VRAM_GIB[model]), model
    assert dw.resolve_sizing_budget("A100", None).device_profile.resident_thread_capacity == 108 * 2048
    assert {card.resident_thread_capacity for card in dp.cards_not_read(
        dw.resolve_sizing_budget("A100", None).device_profile)} == {108 * 2048}


def test_between_two_sizes_the_count_climbs_without_a_jump():
    """A jump would give a little more memory a smaller domain."""
    counts = [most_processors(tenth / 100) for tenth in range(100, 20000)]
    assert max(b - a for a, b in zip(counts, counts[1:])) <= 1


def test_every_count_names_its_card_and_its_source():
    """These numbers decide whether a run fits, so each can be looked up again."""
    assert [size for size, *_ in LARGEST_CARDS] == sorted({size for size, *_ in LARGEST_CARDS})
    for _, card, count, threads, source in LARGEST_CARDS:
        assert card and threads in (1536, 2048) and source.startswith("https://") and 1 < count < 200
    by_name = {"3080ti": "RTX 3080 Ti", "3070ti": "RTX 3070 Ti", "5080": "RTX 5080", "4090": "RTX 4090",
               "5090": "RTX 5090", "a100": "A100", "h100": "H100 SXM5", "pro6000": "RTX PRO 6000"}
    counts = {card: count for _, card, count, _, _ in LARGEST_CARDS}
    assert {model: NAMED_CARD_PROCESSORS[model] for model in by_name} == {
        model: counts[card] for model, card in by_name.items()}
