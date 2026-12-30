"""``gpuwm domain --grid NXxNY`` writes the root at the stated grid, with no hand edit after the wizard.

CPU tier.  The square grids of a scaling series (500 x 500 to 1414 x 1414 at 3 km) were made by running the wizard
and then editing ``nx``/``ny`` in the TOML and ``e_we``/``e_sn`` in the WPS namelist by hand.  The forcing area
the wizard had written still described the fitted grid.  The option writes the same files as that edit, with the
forcing area derived from the stated grid, and refuses the requests it cannot serve.
"""

from __future__ import annotations

import re

import pytest

from gpuwm import domain_wizard as dw
from gpuwm.cli import main as cli_main

PROFILE = "thompson-mp8-mynn-mynn-ruc-monthly-rrtmg-legacy-v1"


def _domain(tmp_path, name, *extra):
    out = tmp_path / name / "arwen.toml"
    out.parent.mkdir(parents=True)
    argv = ["domain", "--point", "36.0,-97.5", "--point-extent-km", "1500", "--root-dx", "3", "--vram-gib", "95",
            "--nz", "50", "--physics-profile", PROFILE, "--clock", "fixed", "--source", "gfs",
            "--cycle", "2026-10-31T12", "--hours", "2", "--history-interval", "3600",
            "--geog-root", str(tmp_path / "geog"), "--data-dir", str(tmp_path / "gfs_data"), "--out", str(out),
            *extra]
    return cli_main(argv), out, out.with_suffix(".namelist.wps")


def _hand_edit(toml: str, wps: str, n: int) -> tuple[str, str]:
    """The edit the benchmark record made after the wizard (sed, transcribed)."""
    toml = re.sub(r"^nx\s*=\s*[0-9]+", f"nx = {n}", toml, flags=re.M)
    toml = re.sub(r"^ny\s*=\s*[0-9]+", f"ny = {n}", toml, flags=re.M)
    wps = re.sub(r"e_we\s*=\s*[0-9]+", f"e_we = {n + 1}", wps)
    wps = re.sub(r"e_sn\s*=\s*[0-9]+", f"e_sn = {n + 1}", wps)
    return toml, wps


def _area(toml: str) -> str:
    return re.search(r'^area = "([^"]+)"', toml, re.M).group(1)


def test_square_grid_is_the_hand_edit_with_its_own_forcing_area(tmp_path, capsys):
    rc, fitted, fitted_wps = _domain(tmp_path, "fitted")
    assert rc == 0, capsys.readouterr().err
    rc, square, square_wps = _domain(tmp_path, "square", "--grid", "500x500")
    out = capsys.readouterr().out
    assert rc == 0
    assert "(500 x 500 cells, --grid)" in out
    edited, edited_wps = _hand_edit(fitted.read_text().replace(str(tmp_path / "fitted"), str(tmp_path / "square")),
                                    fitted_wps.read_text(), 500)
    assert re.search(r"^nx = 500$", edited, re.M) and "e_we = 501," in edited_wps
    # The WPS namelist is the hand edit, value for value; the option keeps the wizard's own column alignment, which
    # the hand edit's substitution collapsed ("e_we = 501," against "e_we              = 501,").
    def spaced(text):
        return re.sub(r" *= *", " = ", text)
    assert spaced(square_wps.read_text()) == spaced(edited_wps)
    assert square_wps.read_text() == fitted_wps.read_text().replace("= 401,", "= 501,")
    # The TOML is the hand edit except the forcing area, which now covers the 500 x 500 root ...
    assert re.sub(r'^area = ".*"$', "", square.read_text(), flags=re.M) == \
        re.sub(r'^area = ".*"$', "", edited, flags=re.M)
    assert re.search(r"^nx = 500$", square.read_text(), re.M) and re.search(r"^ny = 500$", square.read_text(), re.M)
    import tomllib
    projection = tomllib.loads(square.read_text())["projection"]
    projection = {**projection, "map_proj": "lambert"}
    assert _area(square.read_text()) == dw.fetch_area_hint(projection, 500, 500, source="gfs", root_dx_m=3000.0)
    # ... and holds the area the fitted grid's file named.
    s, w, n, e = (float(v) for v in _area(square.read_text()).split(","))
    s0, w0, n0, e0 = (float(v) for v in _area(edited).split(","))
    assert s <= s0 and w <= w0 and n >= n0 and e >= e0


def test_grid_without_it_is_unchanged(tmp_path, capsys):
    rc, plain, plain_wps = _domain(tmp_path, "plain")
    assert rc == 0
    assert re.search(r"^nx = 500$", plain.read_text(), re.M) and re.search(r"^ny = 400$", plain.read_text(), re.M)
    assert "(--point-extent-km 1500)" in capsys.readouterr().out


@pytest.mark.parametrize("extra, words", [
    (("--grid", "8x8"), "each axis needs at least"),
    (("--grid", "300x300", "--chain", "3"), "give --root-dx KM with no --chain"),
])
def test_grid_refusals(tmp_path, capsys, extra, words):
    with pytest.raises(ValueError, match=words):
        rc, *_ = _domain(tmp_path, "r", *extra)
        assert rc != 0
        raise ValueError(capsys.readouterr().err)


def test_a_grid_too_large_for_the_card_is_refused_in_the_readers_words(tmp_path, capsys):
    """A stated grid past the card's budget used to stop as an "internal fit regression"."""
    rc, out, wps = _domain(tmp_path, "big", "--grid", "500x500", "--vram-gib", "8")
    err = capsys.readouterr().err
    assert rc != 0
    assert "internal fit regression" not in err
    assert re.search(r"--grid 500x500 needs about [0-9.]+ GiB on the card at its \w+ peak, and a 8 GiB card "
                     r"leaves [0-9.]+ GiB for it", err), err
    assert "give a smaller --grid or a larger card" in err
    assert not out.exists() and not wps.exists()


def _hrrr_grid(tmp_path, monkeypatch, capsys, grid, *extra, host_gib=128):
    from gpuwm.core import streaming
    from tilestream import autoplan

    monkeypatch.setattr(streaming, "_host_total_bytes", lambda: host_gib * dw.GIB)
    monkeypatch.setattr(autoplan, "this_host_share", lambda total: (autoplan.PINNED_FRACTION, None))
    monkeypatch.setattr(autoplan, "_host_memavailable", lambda *_, **__: host_gib * dw.GIB)
    out = tmp_path / "arwen.toml"
    rc = cli_main(["domain", "--point", "38.5,-97.5", "--grid", grid, "--root-dx", "3", "--source", "hrrr",
                   "--vram-gib", "16", "--cycle", "2026-10-31T12", "--hours", "2",
                   "--geog-root", str(tmp_path / "geog"), "--out", str(out), *extra])
    err = capsys.readouterr().err
    assert rc != 0 and not out.exists()
    (line,) = [line for line in err.splitlines() if f"--grid {grid} needs about" in line]
    assert "give a smaller --grid or a larger card" in line
    return line


def test_a_grid_that_runs_in_tiles_is_offered_tiles(tmp_path, monkeypatch, capsys):
    """THE BREAKAGE (28 Dec 2026, a 16 GB card): 800x640 was answered with a smaller grid or a larger card, and
    ``gpuwm check`` of the same layout named tiles, which take it."""
    line = _hrrr_grid(tmp_path, monkeypatch, capsys, "800x640")
    offer = re.search(r"or give --tiles auto, which runs this size on this card in tiles: it needs ([0-9.]+) GiB", line)
    budget = re.search(r"leaves ([0-9.]+) GiB for it", line)
    assert offer and float(offer.group(1)) <= float(budget.group(1)), line


def test_a_grid_too_large_even_in_tiles_is_not_offered_tiles(tmp_path, monkeypatch, capsys):
    """Its ingest is one piece and over the budget, however small the forecast's tiles are.

    The native HRRR start builds its state in batches where the card is short, so that road is closed here:
    with it every HRRR grid takes tiles on this card (the test below)."""
    from gpuwm.ingest import preparation_price
    monkeypatch.setattr(preparation_price, "prices_native_batches", lambda route: False)
    line = _hrrr_grid(tmp_path, monkeypatch, capsys, "1200x1000")
    assert "or give --tiles auto" not in line
    refusal = re.search(r"--tiles auto does not take this size on this card either: it needs ([0-9.]+) GiB at its "
                        r"ingest peak", line)
    assert refusal and float(refusal.group(1)) > 14.54, line


def test_a_grid_whose_start_is_built_in_batches_is_offered_tiles(tmp_path, monkeypatch, capsys):
    line = _hrrr_grid(tmp_path, monkeypatch, capsys, "1200x1000")
    offer = re.search(r"or give --tiles auto, which runs this size on this card in tiles: it needs ([0-9.]+) GiB", line)
    assert offer and float(offer.group(1)) <= 14.54, line


def test_a_grid_whose_tiles_the_computer_memory_cannot_hold_is_not_offered_tiles(tmp_path, monkeypatch, capsys):
    line = _hrrr_grid(tmp_path, monkeypatch, capsys, "800x640", host_gib=8)
    assert "or give --tiles auto" not in line
    assert "--tiles auto does not take this size here either: " in line


def test_grid_argument_form():
    assert dw.root_grid_argument("1414x1414") == (1414, 1414)
    assert dw.root_grid_argument(" 700 X 500 ") == (700, 500)
    import argparse
    for bad in ("500", "500by500", "-5x5", "5.5x5"):
        with pytest.raises(argparse.ArgumentTypeError):
            dw.root_grid_argument(bad)


def test_grid_refused_beside_a_polygon(tmp_path, capsys):
    area = tmp_path / "area.geojson"
    area.write_text('{"type": "Polygon", "coordinates": [[[-98, 35], [-97, 35], [-97, 36], [-98, 36], [-98, 35]]]}')
    out = tmp_path / "p.toml"
    with pytest.raises(ValueError, match="a --polygon root is sized to the drawing"):
        rc = cli_main(["domain", f"--polygon={area}", "--root-dx", "3", "--vram-gib", "24", "--source", "gfs",
                       "--cycle", "2026-10-31T12", "--grid", "100x100", "--out", str(out)])
        raise ValueError(capsys.readouterr().err if rc else "accepted")
