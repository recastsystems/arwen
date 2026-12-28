# SPDX-License-Identifier: Apache-2.0
"""The TEMPO twin of tempo_profile "gfs_v17" (gpuwm.ad.tempo_gfs) is pinned to the forward it was derived from.

Breakage these prevent: an edit of the engine's TEMPO v3.2.5 column (kernels/tempo325, glibc_flt64.cuh) that the
twin has not been regenerated and re-proven for would give a tangent-linear and adjoint of a different forward.
CPU only (no card): the generator reads the headers and writes the active copy.
"""
import hashlib
import json
import re
from pathlib import Path

from gpuwm.ad.tempo_gfs import generate as g


def test_forward_sources_match_the_pins():
    g.check_pins()


def test_pins_cover_every_forward_file():
    pins = json.loads((g.HERE / "PINS.json").read_text())
    assert set(pins["forward"]) == set(g.FORWARD_FILES)


def test_house_tape_is_the_hex_copy_byte_for_byte():
    pins = json.loads((g.HERE / "PINS.json").read_text())
    assert hashlib.sha256((g.HERE / "adreal.cuh").read_bytes()).hexdigest() == pins["adreal_hex_sha256"]


def test_generator_output_is_pinned():
    src, man = g.generate()
    pins = json.loads((g.HERE / "PINS.json").read_text())
    assert man["output_sha256"] == pins["output_sha256"], (
        "the generated twin source changed: re-run tools/ad_tempo_gfs/prove.py, then re-pin")
    assert man["regularized"] is False and man["held_precip"] is False
    assert "namespace adt {" in src and man["type_rewrites"] > 500
    assert "AdHoldScope _ad_hold;" not in src


def test_regularized_generator_output_is_pinned():
    src_r, man_r = g.generate(regularized=True)
    src_h, man_h = g.generate(held_precip=True)
    pins = json.loads((g.HERE / "PINS.json").read_text())
    assert src_r == src_h
    assert man_r["output_sha256"] == pins["output_regularized_sha256"], (
        "the generated regularized twin source changed: re-run proofs, then re-pin")
    assert man_r["regularized"] is True and man_r["held_precip"] is True
    assert set(man_r["held_functions_applied"]) == set(g.HELD_PRECIP_FUNCTIONS)
    assert "AdHoldScope _ad_hold;" in src_r


def test_the_active_column_hands_out_no_address_of_its_own_variables():
    """Breakage prevented (public 3.1.1 and 3.1.2, RTX 4090): cloud_fallspeed wrote through a wrong address of its caller's
    ktop_sedi and the record stopped with cudaErrorIllegalAddress."""
    source, manifest = g.generate()
    column = source.split("active column code", 1)[1].split("void tempo_main_column(", 1)[1].split("\n}\n", 1)[0]
    handed = set(re.findall(r"[(,]\s*&([A-Za-z_]\w*)\s*(?=[,)])", column))
    assert handed == {"substeps_sedi", "ktop_sedi", "sl_substeps_unused", "sl_ktop_unused", "supersaturated"}
    for name in sorted(handed):
        assert re.search(rf"(?:int|bool)& {name} = W\.out_[ib]", column), name
    assert manifest["rules"]["caller_slots"] == len(g.CALLER_SLOTS)


def test_a_changed_forward_is_refused(tmp_path):
    d = tmp_path / "tempo325"
    d.mkdir()
    src = g.kernel_dir()
    for name in g.FORWARD_FILES:
        p = d / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((src / name).read_bytes())
    p = d / "tempo_column.cuh"
    p.write_text(p.read_text() + "\n// edited\n")
    try:
        g.check_pins(d)
    except RuntimeError as e:
        assert "tempo_column.cuh" in str(e)
    else:
        raise AssertionError("an edited forward header was not refused")


def test_forecast_does_not_import_the_twin():
    root = Path(g.__file__).resolve().parents[2]
    for p in (root / "gpuwm" / "core").glob("*.py"):
        assert "tempo_gfs" not in p.read_text(errors="ignore"), p


def _arguments(text: str, start: int) -> int:
    """How many arguments the parenthesis that opens at ``start`` holds."""
    depth, count = 0, 1
    for char in text[start:]:
        depth += (char in "([{<") - (char in ")]}>")
        if depth == 0:
            return count
        count += char == "," and depth == 1
    raise AssertionError("no closing parenthesis")


def test_the_stage_a_cell_calls_the_forward_functions_as_they_are_declared():
    """Breakage prevented (3.1.2): the forward function collected_cloud_fusion_heat took one argument more, the call in
    the twin's own stage-A cell did not, and the switch's TEMPO derivative stopped with a compile error on every card."""
    from gpuwm.ad.gfs_v17.analytical import tempo325_ad_fast as TF
    source = re.sub(r"//[^\n]*", "", TF.generate_fast_f32_source()[0])
    start = source.index("#define DEFINE_STAGE_A_CELL(")
    cell = source[start:source.index("\n\n", start)]
    calls = {}
    for call in re.finditer(r"\bNS::([a-z]\w*)\(", cell):
        if call.group(1) not in ("tmin", "tmax"):
            calls.setdefault(call.group(1), set()).add(_arguments(cell, call.end() - 1))
    assert len(calls) > 15 and "collected_cloud_fusion_heat" in calls
    for name, counts in calls.items():
        declared = [_arguments(source, m.end() - 1)
                    for m in re.finditer(rf"^(?:__device__|TEMPO_HD)[^\n;(#]*\b{name}\(", source, re.M)]
        assert declared, name
        assert counts <= set(declared), f"{name}: called with {sorted(counts)} arguments, declared with {sorted(set(declared))}"
