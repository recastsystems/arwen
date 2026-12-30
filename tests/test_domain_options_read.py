"""Every option of ``gpuwm domain`` is written, answered or refused by name on the road the request takes."""
import argparse
import json
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import domain_wizard as wizard, region_recipe
from gpuwm.source_adapters import source_adapters

BOX = {"type": "Polygon", "coordinates": [[[-98, 38], [-92, 38], [-92, 43], [-98, 43], [-98, 38]]]}
POINT = ("--point", "40,-95", "--source", "gfs", "--cycle", "2026-12-01T12", "--card", "24gb")


def parser():
    top = argparse.ArgumentParser()
    return top, wizard.register_cli(top.add_subparsers())


def parse(*argv, out="unused.toml"):
    return parser()[0].parse_args(["domain", *map(str, argv), "--out", str(out)])


def options():
    return [action for action in parser()[1]._actions if action.option_strings and action.dest != "help"]


def test_every_option_has_a_road():
    """A new option is added to the set of the road that reads it; without that the command refuses it by name."""
    hints = {hint[0] for adapter in source_adapters() for hint in adapter.acquisition_hints}
    known = wizard._PLAIN_READS | set(wizard._PLAIN_READS_WHEN) | hints
    dests = {action.dest for action in options()}
    assert dests <= known
    late = {"explain", "accept_licence"}        # added by the command line itself, not by this parser
    assert known - hints - late <= dests
    assert region_recipe._RECIPE_READS | set(region_recipe._RECIPE_SIZING) <= dests
    source = Path(wizard.__file__).read_text(encoding="utf-8")
    for dest in sorted(wizard._PLAIN_READS - late):
        assert re.search(rf'args\.{dest}\b|args, *[\'"]{dest}[\'"]|"{dest}"', source), dest


def values(tmp_path):
    box = tmp_path / "other.json"
    box.write_text(json.dumps(BOX).replace("-98", "-99"), encoding="utf-8")
    return {"polygon": box, "buffer_km": 60, "spacing_km": 4, "root_dx": 5, "source": "gfs-pressure", "hours": 9,
            "cycle": "2026-12-02T12", "cadence": 3, "forecast_start_hour": 6, "projection": "mercator",
            "history_interval": 1800, "name": "other", "geog_root": tmp_path, "data_dir": tmp_path,
            "initial_source": "hrrr-native", "recipe": "hrrr", "card": "16gb", "vram_gib": 16, "tiles": "on",
            "ladder": "12-3", "cumulus": "suite", "les_closure": "tke", "les_inflow_seeding": "on", "mosaic_cat": 2,
            "sf_surface_mosaic": 1, "mosaic_urban_canopy": "dominant", "isftcflx": 0, "lake_model": "off",
            "sst_update": "auto", "clock": "auto", "era5_product": "reanalysis", "era5_provider": "arco",
            "terrain_smoothing_precision": "float64", "grid": "150x140", "point": "41,-96",
            "physics_profile": wizard.MORRISON_PROFILE_ID}


@pytest.mark.parametrize("dest", sorted({action.dest for action in options()} - {"out", "region", "recipe"}))
def test_a_recipe_writes_answers_or_refuses_each_option(tmp_path, capsys, dest):
    """Typed at its default or not, no option is dropped without a word."""
    action = next(action for action in options() if action.dest == dest)
    flag = action.option_strings[0]
    box = tmp_path / "box.json"
    box.write_text(json.dumps(BOX), encoding="utf-8")
    base = {"--recipe": "hrrr_v4_gsd41", "--polygon": box, "--spacing-km": 3, "--source": "gfs", "--cycle": "2026-12-01T12"}
    out = tmp_path / "o.toml"

    def run(request):
        out.unlink(missing_ok=True)
        argv = [word for name, value in request.items() for word in ((name,) if value is None else (name, value))]
        try:
            args = parse(*argv, out=out)
            assert region_recipe.domain_recipe_main(args) == 0
        except (ValueError, OSError, SystemExit) as error:
            said = capsys.readouterr()
            return None, f"{error}{said.err}"
        return out.read_text(encoding="utf-8"), "".join(capsys.readouterr())
    before, _ = run(base)
    value = None if action.nargs == 0 else values(tmp_path).get(dest, "no-such")
    after, words = run({**base, flag: value})
    if after is None:
        assert flag in words or "competing metadata" in words or str(value) in words, words
    else:
        assert after != before or flag in words, f"{flag} changed nothing and nothing was said"


@pytest.mark.parametrize("argv, words", [
    (("--region-table", "t.json"), "--region-table is read with --recipe and --region"),
    (("--recipe-table", "t.json"), "--recipe-table is read with --recipe"),
    (("--vtable", "Vtable"), "--vtable is read with --source era5"),
    (("--quicklook-vars", "T2"), "--quicklook-vars is read with --quicklook-interval"),
    (("--model", "x"), "--model is not read with --source gfs"),
    (("--model", "x", "--vtable", "V"), "Next: run the command without them, or add what they need.")])
def test_a_point_request_refuses_what_it_does_not_read(argv, words):
    with pytest.raises(ValueError, match=re.escape(words)):
        wizard._refuse_unread_options(parse(*POINT, *argv))


def test_what_a_point_request_reads_passes():
    wizard._refuse_unread_options(parse(*POINT, "--quicklook-vars", "T2", "--quicklook-interval", "300", "--nz", "50"))
    args = parse(*POINT, "--vtable", "Vtable")
    args.source = "era5"
    wizard._refuse_unread_options(args)
    # A caller that builds its arguments itself names what it moved off the default.
    built = SimpleNamespace(source="gfs", vtable=Path("Vtable"), quicklook_vars=None)
    with pytest.raises(ValueError, match="--vtable"):
        wizard._refuse_unread_options(built)


def test_options_about_grids_the_file_does_not_have_are_said():
    grid = lambda **run: SimpleNamespace(run=SimpleNamespace(**run))
    plain, eddies = grid(bl_pbl_physics=5, diff_opt=1), grid(bl_pbl_physics=0, diff_opt=2)
    args = parse(*POINT, "--nest-history-interval", "600", "--les-closure", "smagorinsky")
    assert wizard._options_without_effect(args, SimpleNamespace(domains=(plain,))) == [
        "--nest-history-interval changes nothing here: the file has no nest",
        "--les-closure changes nothing here: no grid of the file runs the large-eddy closure"]
    assert wizard._options_without_effect(args, SimpleNamespace(domains=(plain, eddies))) == []


def recipe(tmp_path, capsys, *argv):
    box, out = tmp_path / "box.json", tmp_path / "o.toml"
    box.write_text(json.dumps(BOX), encoding="utf-8")
    args = parse("--recipe", "hrrr_v4_gsd41", "--polygon", box, "--spacing-km", 3, "--source", "gfs-pressure",
                 "--hours", 48, *argv, out=out)
    assert region_recipe.domain_recipe_main(args) == 0
    return tomllib.loads(out.read_text(encoding="utf-8")), capsys.readouterr().out


def test_a_recipe_starts_from_the_named_analysis(tmp_path, capsys):
    document, said = recipe(tmp_path, capsys, "--cadence", 3, "--initial-source", "hrrr-native", "--cycle", "2026-12-26T12")
    assert document["fetch"]["initial_source"] == "hrrr-native" and document["fetch"]["cycle"] == "2026-12-26T12"
    assert "starts from hrrr-native, edges from gfs-pressure" in said
    receipt = json.loads((tmp_path / "o.recipe.json").read_text(encoding="utf-8"))
    assert receipt["initial_source"] == "hrrr-native"


def test_a_recipe_takes_an_earlier_boundary_run(tmp_path, capsys):
    document, _ = recipe(tmp_path, capsys, "--initial-source", "hrrr-native", "--cycle", "2026-12-26T12",
                         "--boundary-cycle", "2026-12-26T06")
    fetch = document["fetch"]
    assert (fetch["cycle"], fetch["boundary_cycle_offset_hours"], fetch["boundary_lead_offset_hours"]) == (
        "2026-12-26T12", -6, 6) and fetch["boundary_cycle_fixed"] is True
    assert document["experiment"]["start_time"].isoformat() == "2026-12-26T12:00:00"


def test_a_separate_start_brings_its_own_model_top(tmp_path, capsys):
    """HRRR reached 20 hPa before its fourth version: the recipe's 15 hPa would be extrapolated past it."""
    document, said = recipe(tmp_path, capsys, "--initial-source", "hrrr-native", "--cycle", "2020-06-01T12")
    assert document["shared"]["p_top"] == 2000.0 and "hrrr-native start 2020-06-01T12 reaches only 2000 Pa" in said


def test_a_boundary_run_without_a_start_is_refused(tmp_path, capsys):
    with pytest.raises(ValueError, match="give the start with --initial-source"):
        recipe(tmp_path, capsys, "--cycle", "2026-12-26T12", "--boundary-cycle", "2026-12-26T06")


def test_a_recipe_takes_the_finest_edges_the_source_gives(tmp_path, capsys):
    document, said = recipe(tmp_path, capsys, "--cycle", "2026-12-26T12")
    assert document["fetch"]["cadence"] == 3
    assert "new weather at the edges every 3 h, the finest spacing gfs-pressure gives; the recipe asks for 1 h" in said
    # A named one is kept, and refused in the fetch's own words where the source cannot serve it.
    document, said = recipe(tmp_path, capsys, "--cycle", "2026-12-26T12", "--cadence", 6)
    assert document["fetch"]["cadence"] == 6 and "finest spacing" not in said
    with pytest.raises(ValueError, match="any whole multiple of 3 h"):
        recipe(tmp_path, capsys, "--cycle", "2026-12-26T12", "--cadence", 1)


def test_two_spacings_and_an_unread_region_table_are_refused(tmp_path, capsys):
    with pytest.raises(ValueError, match="two spacings of one grid"):
        recipe(tmp_path, capsys, "--cycle", "2026-12-26T12", "--root-dx", 5)
    with pytest.raises(ValueError, match="--region-table is read with --region ID"):
        recipe(tmp_path, capsys, "--cycle", "2026-12-26T12", "--region-table", "t.json")
