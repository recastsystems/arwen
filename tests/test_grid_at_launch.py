"""A kernel that takes its grid at the launch fuses the same products as with the grid in its text.

``tools/grid_at_launch.json`` holds what ``tools/grid_at_launch.py`` found for each compiler a release ships kernels for
and each card generation. A change of one of these kernels makes the first test red until the comparison has run again.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from gpuwm.core.kernel_shape import GRID_AT_LAUNCH
from tools import grid_at_launch as tool

COMPILERS = ("12.8.93", "12.9.86", "13.2.86", "13.4.92")
ROOT = Path(tool.__file__).resolve().parents[1]
FOUND = json.loads(tool.RECEIPT.read_text(encoding="utf-8"))["compilers"]


def rows():
    return [(version, arch, label, row) for version in COMPILERS for arch in tool.ARCHITECTURES
            for label, row in FOUND[version][arch].items()]


def test_every_kernel_was_compared_as_it_stands_today():
    done = subprocess.run([sys.executable, tool.__file__, "--texts"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    today = json.loads(done.stdout.splitlines()[-1])
    assert {f"{unit}.{kernel}" for unit, kernel in GRID_AT_LAUNCH} <= set(today)
    for version in COMPILERS:
        for arch in tool.ARCHITECTURES:
            compared = {label: row["text"] for label, row in FOUND[version][arch].items()}
            assert compared == today, (f"{version}, {arch}: a kernel that takes its grid at the launch has another text. "
                                       "Run tools/grid_at_launch.py with each compiler; it says whether the kernel may stay.")


def test_no_kernel_is_fused_otherwise_with_the_grid_at_launch():
    assert [(version, arch, label, tool.unexpected(label, row)) for version, arch, label, row in rows()
            if tool.unexpected(label, row)] == []
    assert min(row["products"] for _v, _a, _l, row in rows()) >= 16     # nothing passed because nothing was read
    # Every product of these kernels has a name of its own, so nothing about them is left open.
    assert [(version, arch, label) for version, arch, label, row in rows()
            if row["unclear"] and tuple(label.split(".")) in GRID_AT_LAUNCH] == []


def test_the_comparison_sees_a_kernel_that_is_fused_otherwise():
    """advance_w_phi_msf: with the grid at launch 80 of 242 history arrays of a strict run were different on such a card."""
    assert FOUND["13.4.92"]["sm_89"][".".join(tool.WITNESS)]["fused_otherwise"]


LISTING = """
\t.section\t.text.kernel,"ax",@progbits
\t//## File "unit.cu", line 1
        /*0000*/                   LDG.E R2, [R10] ;
\t//## File "unit.cu", line 2
        /*0010*/                   LDG.E R3, [R12] ;
\t//## File "unit.cu", line 3
        /*0020*/                   FMUL R4, {separate}, c[0x0][0x180] ;
\t//## File "unit.cu", line 4
        /*0030*/                   FFMA R5, {fused}, c[0x0][0x184], R4 ;
"""


@pytest.mark.parametrize("copies", [1, 3])
def test_only_the_choice_of_the_fused_product_counts(copies):
    plain, place = ["a", "b", "x", "y"], {1: 0, 2: 1, 3: 2, 4: 3}
    one = tool.products(LISTING.format(separate="R2", fused="R3"), place, plain)["kernel"]
    body = LISTING.format(separate="R2", fused="R3").split("\n", 2)
    unrolled = "\n".join(body[:2]) + "\n" + body[2] * copies
    assert tool.products(unrolled.replace("R5", "R7"), place, plain)["kernel"] == one
    assert set(map(tuple, one.values())) == {("fused",), ("separate",)}
    other = LISTING.replace("0x180", "0x18x").replace("0x184", "0x180").replace("0x18x", "0x184")
    swapped = tool.products(other.format(separate="R3", fused="R2"), place, plain)["kernel"]
    assert set(swapped) == set(one) and all(swapped[product] != one[product] for product in one)


def test_the_two_forms_are_laid_out_to_the_same_words():
    launch = "void k(int nx, float a) {\n    // the sum\n    float s = a*0x1.8p-3f + nx*1e-5f;\n}\n"
    grid = ("#define GPUWM_SHAPE_NX 584\nvoid k(int gpuwm_runtime_nx, float a) {\n    constexpr int nx = 584;\n"
            "    float s = a*0x1.8p-3f + nx*1e-5f;\n}\n")
    (one, words, _), (two, same, place) = tool.laid_out(launch), tool.laid_out(grid)
    assert words == same and "0x1.8p-3f" in words and "1e-5f" in words
    assert "constexpr\nint\nnx\n=\n584\n;" in two and "constexpr" not in one
    lines = two.split("\n")
    assert all(lines[line - 1].removeprefix("gpuwm_runtime_") == words[at] for line, at in place.items())
