"""One word chooses the look of every map a command draws (gpuwm.map_look)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import map_look


@pytest.fixture(autouse=True)
def _no_look(monkeypatch):
    # Set first, so that what a test writes is taken back.
    for name in (map_look.LOOK_ENV, map_look.ONLY_ENV):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


@pytest.mark.parametrize("command", ["render", "go", "downscale", "run"])
def test_every_map_door_takes_a_look(command, capsys):
    import gpuwm.cli as cli

    parser = cli.build_parser()
    sub = next(action for action in parser._actions
               if isinstance(action, argparse._SubParsersAction))
    door = sub.choices[command]
    assert next(a for a in door._actions if "--look" in a.option_strings).default is None
    with pytest.raises(SystemExit) as stopped:
        door.parse_args(["--look", "shiny"])
    assert stopped.value.code == 2
    assert "there is no look 'shiny'" in capsys.readouterr().err


def test_a_look_reaches_every_render_a_door_starts():
    from gpuwm.go_cli import render_command

    plan = {"render": Path("case/png"), "run": Path("case")}
    frames = [Path("case/wrfout/wrfout_d01_2026-01-31_18:00:00")]
    map_look.install(SimpleNamespace(look=None))
    assert map_look.LOOK_ENV not in os.environ
    assert not any(term.startswith("--look") for term in render_command(plan, frames))
    map_look.install(SimpleNamespace(look="next:sbcape,var:wrf_pblh"))
    assert os.environ[map_look.LOOK_ENV] == "next"
    assert os.environ[map_look.ONLY_ENV] == "sbcape,var_wrf_pblh"
    assert "--look=next:sbcape,var_wrf_pblh" in render_command(plan, frames)
    map_look.install(SimpleNamespace(look="next"))
    assert "--look=next" in render_command(plan, frames)
    map_look.install(SimpleNamespace(look="ordinary"))
    assert map_look.active_term() is None


def test_a_colon_without_a_product_is_refused():
    with pytest.raises(ValueError, match="names no product"):
        map_look.look("next:")


def test_the_names_are_the_renderers():
    root = Path(__file__).resolve().parents[1]
    source = root / "tools/rustwx/crates/rustwx-atlas/src/manner.rs"
    if not source.is_file():
        pytest.skip("the renderer's source is not here")
    line = next(l for l in source.read_text().splitlines() if "NAMES:" in l)
    names = tuple(n for n in line.split("=", 1)[1].split('"')[1::2])
    assert names == map_look.LOOKS


def test_metric_units_beside_a_look_are_said_to_have_no_effect(monkeypatch):
    from gpuwm import map_units

    monkeypatch.setenv(map_units.UNITS_ENV, "metric")
    assert map_look.units_notice() is None
    monkeypatch.setenv(map_look.LOOK_ENV, "next")
    assert "--units metric does not change it" in map_look.units_notice()
    monkeypatch.setenv(map_look.ONLY_ENV, "sbcape")
    assert "the other maps are metric" in map_look.units_notice()
    monkeypatch.setenv(map_units.UNITS_ENV, "us")
    assert map_look.units_notice() is None


def test_a_renderer_older_than_the_looks_is_named(monkeypatch, tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.write_bytes(b"\x7fELF RUSTWX_THEME")
    new.write_bytes(b"\x7fELF RUSTWX_THEME RUSTWX_STYLE RUSTWX_LOOK_ONLY")
    monkeypatch.delenv(map_look.LOOK_ENV, raising=False)
    assert map_look.renderer_notice(old) is None
    monkeypatch.setenv(map_look.LOOK_ENV, "next")
    assert map_look.renderer_notice(old).startswith("this map renderer is older than --look")
    assert map_look.renderer_notice(new) is None and map_look.renderer_notice(None) is None


def test_a_misspelled_product_behind_the_colon_is_named(monkeypatch):
    nested = [Path("maps/d01/sbcape/2024-05-21/a.png"),
              Path("maps/d01/2m_temperature/2024-05-21/b.png")]
    flat = [Path("maps/rustwx_wrf_20240521_18z_f001_d01_sbcape_valid1900.png")]
    assert map_look.unused_notice(nested) is None
    monkeypatch.setenv(map_look.LOOK_ENV, "next")
    assert map_look.unused_notice(nested) is None
    monkeypatch.setenv(map_look.ONLY_ENV, "sbcap,2m_temperature")
    said = map_look.unused_notice(nested)
    assert "'sbcap'" in said and "2m_temperature'" not in said
    monkeypatch.setenv(map_look.ONLY_ENV, "sbcape")
    assert map_look.unused_notice(flat) is None
    monkeypatch.setenv(map_look.ONLY_ENV, "sbcap")
    assert "'sbcap'" in map_look.unused_notice(flat)


def test_what_the_renderer_says_of_a_look_reaches_the_user_once(monkeypatch, capsys):
    from gpuwm import rustwx

    monkeypatch.setattr(rustwx, "_LOOK_LINES_SAID", set())
    line = ("look: with a scale of your own the ordinary style is kept for "
            "2m_temperature")
    assert rustwx.relay_native_warnings(f"progress\n{line}\n{line}\n") == [line]
    assert rustwx.relay_native_warnings(f"{line}\nwarning: a cut subtitle\n") == [
        "warning: a cut subtitle"]
    assert capsys.readouterr().err.splitlines() == [line, "warning: a cut subtitle"]


def test_the_renderer_opens_its_lines_with_the_word_that_is_passed_on():
    root = Path(__file__).resolve().parents[1]
    source = root / "tools/rustwx/crates/rw-wrfbatch/src/atlas.rs"
    if not source.is_file():
        pytest.skip("the renderer's source is not here")
    assert 'eprintln!("look: with a scale of your own' in source.read_text()


# -- the look in the names --------------------------------------------------

_ENGINE = "rustwx_wrf_20260820_3z_f003_d01-3km_"
_EXACT = "_valid_20260820_061500z_lead_003h15m00s"


def _picture(path: Path, look: str | None = None) -> Path:
    """A PNG as the renderer writes it: with a look, the word stands behind the size (``atlas_hook::signed``)."""
    import struct
    import zlib

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
                     + (chunk(b"tEXt", b"Look\0" + look.encode()) if look else b"")
                     + chunk(b"IDAT", zlib.compress(b"\0\0\0\0\0")) + chunk(b"IEND", b""))
    return path


@pytest.mark.parametrize("exact", ["", _EXACT])
@pytest.mark.parametrize("look", ["next", "radar-screen", "next-contours"])
def test_a_map_in_another_look_lies_beside_the_ordinary_one(tmp_path, look, exact):
    """THE BREAKAGE: --look next into the folder of an ordinary render overwrote its pictures without a word."""
    from gpuwm import render_layout
    from gpuwm.render import _place_engine_output

    def drawn(look, layout, root):
        png = _picture(root / f"{_ENGINE}composite_reflectivity{exact}.png", look)
        return _place_engine_output(png, root, "d01-3km", layout)

    ordinary = drawn(None, render_layout.NESTED, tmp_path)
    assert ordinary.relative_to(tmp_path).as_posix() == (
        "d01-3km/composite_reflectivity/2026-08-20/arwen_wrf_20260820_03z_f003_composite_reflectivity" + exact + ".png")
    before = ordinary.read_bytes()
    other = drawn(look, render_layout.NESTED, tmp_path)
    slug = f"composite_reflectivity_look-{look}"
    assert other.relative_to(tmp_path).as_posix() == (
        f"d01-3km/{slug}/2026-08-20/arwen_wrf_20260820_03z_f003_{slug}{exact}.png")
    assert ordinary.read_bytes() == before != other.read_bytes()
    # The names read back: the product with its look, the time, the engine's own name.
    engine = render_layout.engine_name(other.name, domain="d01-3km", product=slug)
    assert render_layout.parse_engine_output(engine) == ("d01-3km", slug, "2026-08-20")
    assert render_layout.engine_output_time(other.name) == render_layout.engine_output_time(ordinary.name)
    assert render_layout.ordinary_product(slug) == "composite_reflectivity"
    flat = tmp_path / "flat"
    one, two = drawn(None, render_layout.FLAT, flat), drawn(look, render_layout.FLAT, flat)
    assert one.name == f"arwen_wrf_20260820_03z_f003_d01-3km_composite_reflectivity{exact}.png"
    assert two.name == f"arwen_wrf_20260820_03z_f003_d01-3km_{slug}{exact}.png" and one.is_file()


def test_the_receipts_and_the_page_know_the_product_of_a_look(tmp_path, monkeypatch):
    from gpuwm import colour_scales, render_receipts
    from gpuwm.product_publish import PRIORITY_PRODUCTS, LocalPublisher
    from gpuwm.render import _place_engine_output

    pictures = [_place_engine_output(_picture(tmp_path / f"{_ENGINE}{slug}.png", "next"), tmp_path, "d01-3km", "nested")
                for slug in PRIORITY_PRODUCTS]
    assert render_receipts.drawn_families(tmp_path, pictures, "nested") == set(PRIORITY_PRODUCTS)
    summary = render_receipts.publish_invocation(
        root=tmp_path, engine="rust", requested_spec=",".join(PRIORITY_PRODUCTS), written=pictures, failures=[],
        skipped=[("qpf_1h", "F000: no hour before it")], layout="nested")
    assert summary["undrawn_family_count"] == 0
    assert {row["name"] for row in summary["rendered_families"]} == {f"{slug}_look-next" for slug in PRIORITY_PRODUCTS}
    row = LocalPublisher(tmp_path / "www").publish(
        tmp_path, pictures, domain=1, valid_time="2026-08-20T06:00:00", hour_closed_at="2026-08-20T06:00:00",
        render_start=None, render_end=None, complete=True)
    assert row["priority_present"] == list(PRIORITY_PRODUCTS) and row["online_at"] is not None
    assert '"composite_reflectivity_look-next"' in (tmp_path / "www" / "maps.js").read_text()
    monkeypatch.setenv(map_look.LOOK_ENV, "next")
    monkeypatch.setenv(map_look.ONLY_ENV, "qpf_1h")
    assert map_look.unused_notice(pictures) is None
    assert colour_scales.unused_notice(["qpf_1h=0:2"], pictures) is None


def test_the_quick_set_of_a_look_has_its_own_folder(tmp_path, monkeypatch):
    from gpuwm import render_quick

    store = _picture(tmp_path / "wrfout_d01_2026-08-20_03_00_00")
    args = SimpleNamespace(wrfout=[store], out=tmp_path / "maps")
    monkeypatch.setattr("gpuwm.render_compare.frame_identity", lambda path: ("d01", None))
    folder = lambda: Path(render_quick.commands("rw", args)[0][-1]).name
    assert folder() == "d01"
    monkeypatch.setenv(map_look.LOOK_ENV, "next")
    assert folder() == "d01_look-next"
