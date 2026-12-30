"""The card's memory, read from the driver's library with nvidia-smi's own numbers."""

import shutil
import subprocess

import pytest

from gpuwm import cards, supervisor
from gpuwm.core import device_probe, preflight

TWO = (cards.Reading("00000000:01:00.0", "GPU-a", 1648, 16303, 7), cards.Reading("00000000:C1:00.0", "GPU-b", 4, 16303, None))


def test_a_card_is_found_by_uuid_and_by_address(monkeypatch):
    monkeypatch.setattr(cards, "readings", lambda: TWO)
    assert cards.reading_of("GPU-b") is TWO[1]
    assert cards.reading_of("0000:c1:00.0") is TWO[1]       # CUDA writes the domain with four digits
    assert cards.reading_of(None) is TWO[0]
    assert cards.reading_of("GPU-c") is None


def test_the_library_answers_and_no_program_is_started(monkeypatch):
    monkeypatch.setattr(cards, "readings", lambda: TWO)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("a program was started"))
    assert preflight.device_wide_used_bytes(device_id="GPU-a") == 1648 << 20


def test_nvidia_smi_is_asked_where_the_library_is_silent_or_replaced(monkeypatch):
    asked = []

    def smi(arguments):
        asked.append(arguments)
        return "12\n"
    monkeypatch.setattr(cards, "readings", lambda: None)
    monkeypatch.setattr(supervisor, "_run_nvidia_smi", smi)
    monkeypatch.setattr(supervisor, "ASK_NVIDIA_SMI", smi)
    assert preflight.device_wide_used_bytes(device_id="GPU-a") == 12 << 20 and len(asked) == 1
    monkeypatch.setattr(cards, "readings", lambda: pytest.fail("the driver was asked beside a recorded card"))
    monkeypatch.setattr(supervisor, "ASK_NVIDIA_SMI", None)
    assert preflight.device_wide_used_bytes(device_id="GPU-a") == 12 << 20 and len(asked) == 2


def test_rocm_is_left_to_its_own_reader(monkeypatch):
    monkeypatch.setenv("GPUWM_BACKEND", "rocm")
    monkeypatch.setattr(cards, "_library", lambda: pytest.fail("the NVIDIA library was opened"))
    assert cards.readings() is None


@pytest.mark.skipif(shutil.which("nvidia-smi") is None or not cards.readings(), reason="no NVIDIA driver answers here")
def test_every_number_is_nvidia_smis():
    fields, compared = "pci.bus_id,uuid,memory.used,memory.total", 0
    for _attempt in range(10):
        before = cards.readings()
        told = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True).stdout
        rows = [[part.strip() for part in line.split(",")] for line in told.strip().splitlines()]
        after = cards.readings()
        assert len(rows) == len(before) == len(after)
        for one, (bus, uuid, used, total), again in zip(before, rows, after, strict=True):
            assert (one.bus_id.lower(), one.uuid, str(one.total_mib)) == (bus.lower(), uuid, total)
            # A card a program holds, and that took or gave back nothing in between: nvidia-smi itself opens an idle card
            # and then counts a few MiB of its own.
            if one.used_mib == again.used_mib > 100:
                assert str(one.used_mib) == used
                compared += 1
    if not compared:
        pytest.skip("no program held a card quietly")
