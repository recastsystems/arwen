"""No shipped kernel image adds a whole number as if it were a floating-point one (tools/kernel_image_scan.py).

The two images in ``tests/data/kernel_image_scan`` are the table kernel's ``tt_freeze_chance`` for sm_120, alone in its
text. Compiler 12.9.86 made ``wrong``: its ``log`` adds -6.5 where the text subtracts the whole number 0x3fe6000000000000.
Compiler 13.4.92 made ``right``.
"""
from __future__ import annotations

import lzma
from pathlib import Path

import pytest

from tools import kernel_image_scan as scan

DATA = Path(__file__).parent / "data" / "kernel_image_scan"
MINUS_SIX_AND_A_HALF, OFFSET = 0xC01A0000, 0x3FE60000


@pytest.fixture(scope="module")
def images():
    return {name: lzma.decompress((DATA / f"{name}.cubin.xz").read_bytes()) for name in ("wrong", "right")}


def test_the_wrong_image_is_named_and_the_right_one_is_not(images):
    """THE BREAKAGE (found 29 Dec 2026): with CUDA 12 on an RTX 50 the card made qr_acr_qg.dat with zeros and wrong signs,
    and only the file's checksum kept it out of a forecast."""
    (half, function, address), = scan.misread(images["wrong"], images["right"])
    assert (half, function) == (MINUS_SIX_AND_A_HALF, "tt_freeze_chance") and address > 0
    assert scan.misread(images["right"], images["wrong"]) == []
    assert scan.misread(images["right"], images["right"]) == []


def test_without_a_partner_the_constants_of_the_library_are_looked_for(images):
    assert [found[:2] for found in scan.misread(images["wrong"])] == [(MINUS_SIX_AND_A_HALF, "tt_freeze_chance")]
    assert scan.misread(images["right"]) == []


def test_a_constant_counts_where_a_whole_number_addition_takes_it(images):
    (doubles, wholes, _), (doubles_there, wholes_there, _) = (scan.constants(images[name]) for name in ("wrong", "right"))
    assert (doubles[MINUS_SIX_AND_A_HALF], wholes[OFFSET]) == (1, 0)
    assert (doubles_there[MINUS_SIX_AND_A_HALF], wholes_there[OFFSET]) == (0, 1)


def test_a_finding_fails_the_scan(monkeypatch, capsys):
    place = dict(file="a.json.xz", arch="sm_120", source="ab" * 32, image="cd" * 32, constant=MINUS_SIX_AND_A_HALF,
                 function="kernel", address=0x180)
    for findings, code, words in (([], 0, "0 where a whole number"), ([place], 1, "kernel at 0x180 adds -6.5")):
        monkeypatch.setattr(scan, "scan", lambda files, findings=findings: dict(findings=findings, compared=1, alone=0))
        assert scan.main([]) == code and words in capsys.readouterr().out


def test_no_image_in_the_wheels_adds_a_whole_number_as_a_double():
    """``python tools/kernel_image_scan.py`` names the place. Change the kernel's text and build its rows again."""
    files = scan.packs()
    assert files
    result = scan.scan(files)
    assert not result["findings"], "\n".join(scan.lines(result))
    assert result["compared"] > 1000
