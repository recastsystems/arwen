"""The free memory of the card is asked in full once in a process, and later answers follow the memory in use."""
from __future__ import annotations

import pytest

from gpuwm.core import device_probe

GIB = 1024 ** 3


def _full(free=10 * GIB, total=16 * GIB, **more):
    return {"free_bytes": free, "free_bytes_memgetinfo": free, "free_bytes_nvml": free + GIB // 4,
            "total_bytes": total, "utilization_gpu_percent": 3, "profile": {"name": "card"}, **more}


@pytest.fixture
def card(monkeypatch):
    """A stand-in card: ``used`` is what the driver's library says, ``answers`` what the full question gives."""
    class Card:
        used, busy, own_context, answers, asked = 5 * GIB, 7, False, [], 0

        def ask(self, *, device=0, report_failure=False):
            assert report_failure
            self.asked += 1
            return self.answers.pop(0)

    card = Card()
    monkeypatch.setattr(device_probe, "_KEPT_ANSWERS", {})
    monkeypatch.setattr(device_probe, "_card_in_use",
                        lambda device: None if card.used is None else (card.used, card.busy))
    monkeypatch.setattr(device_probe, "process_holds_primary_context", lambda device=0: card.own_context)
    monkeypatch.setattr(device_probe, "device_memory_probe_subprocess", card.ask)
    return card


def test_a_second_question_starts_no_process_and_follows_the_memory_in_use(card):
    card.answers = [_full()]
    assert device_probe.device_memory_reading() == _full()
    card.used, card.busy = card.used + 3 * GIB, 60          # another program took 3 GiB
    later = device_probe.device_memory_reading()
    assert later["free_bytes"] == later["free_bytes_memgetinfo"] == 7 * GIB
    assert later["utilization_gpu_percent"] == 60 and later["profile"] == {"name": "card"}
    card.used -= 5 * GIB                                    # and gave back more than that
    assert device_probe.device_memory_reading()["free_bytes"] == 12 * GIB
    assert card.asked == 1


def test_a_nearly_full_card_is_asked_through_cuda(card):
    refused = {"cuda_error": "cudaErrorMemoryAllocation", "nvml": None}
    card.answers = [_full(free=2 * GIB), refused, _full(free=9 * GIB)]
    device_probe.device_memory_reading()
    card.used += GIB + 1                                    # less than a GiB is left
    assert device_probe.device_memory_reading() == refused
    assert device_probe.device_memory_reading()["free_bytes"] == 9 * GIB   # a refusal is never kept
    assert card.asked == 3


def test_an_answer_the_card_moved_under_is_not_kept(card, monkeypatch):
    ask = card.ask

    def moving(*, device=0, report_failure=False):
        card.used += 2 ** 20
        return ask(device=device, report_failure=report_failure)

    card.answers = [_full(), _full(free=4 * GIB)]
    monkeypatch.setattr(device_probe, "device_memory_probe_subprocess", moving)
    device_probe.device_memory_reading()
    assert device_probe.device_memory_reading()["free_bytes"] == 4 * GIB
    assert card.asked == 2


@pytest.mark.parametrize("change", [{"used": None}, {"own_context": True}])
def test_without_the_library_or_with_a_context_of_its_own_every_question_is_asked_in_full(card, change):
    card.answers = [_full(), _full(free=8 * GIB), _full(free=6 * GIB)]
    device_probe.device_memory_reading()
    for name, value in change.items():
        setattr(card, name, value)
    assert device_probe.device_memory_reading()["free_bytes"] == 8 * GIB
    assert device_probe.device_memory_reading()["free_bytes"] == 6 * GIB
    assert card.asked == 3


def test_an_unread_card_stays_unread(card):
    card.answers = [None, None]
    assert device_probe.device_memory_reading() is None
    assert device_probe.device_memory_reading() is None
    assert card.asked == 2


class _Library:
    """The driver's library with one card in it."""
    def __init__(self, *, split=0, no_card=False, no_rates=False):
        self.split, self.no_card, self.no_rates, self.open = split, no_card, no_rates, 0

    def nvmlInit_v2(self):
        self.open += 1
        return 0

    def nvmlShutdown(self):
        self.open -= 1
        return 0

    def nvmlDeviceGetHandleByPciBusId_v2(self, bus_id, device):
        assert bus_id == b"0000:01:00.0"
        return 6 if self.no_card else 0

    def nvmlDeviceGetMemoryInfo(self, device, memory):
        memory._obj.used = 3 * GIB
        return 0

    def nvmlDeviceGetMigMode(self, device, split, pending):
        split._obj.value = self.split
        return 0

    def nvmlDeviceGetUtilizationRates(self, device, rates):
        rates._obj.gpu = 41
        return 3 if self.no_rates else 0


@pytest.mark.parametrize("library, answer", [
    ({}, (3 * GIB, 41)), ({"no_rates": True}, (3 * GIB, None)), ({"no_card": True}, None),
    ({"split": 1}, None)])                                  # a split card counts its neighbours' instances too
def test_what_the_driver_s_library_says_of_the_memory_in_use(library, answer, monkeypatch):
    from gpuwm import cards
    library = _Library(**library)
    monkeypatch.setattr(cards, "_library", lambda: library)
    assert cards.in_use("0000:01:00.0") == answer
    assert library.open == 0


def test_no_driver_s_library_means_no_answer(monkeypatch):
    from gpuwm import cards

    def none():
        raise OSError("libnvidia-ml.so.1: cannot open shared object file")
    monkeypatch.setattr(cards, "_library", none)
    assert cards.in_use("0000:01:00.0") is None
