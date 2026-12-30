"""`gpuwm render --range/--ladder`: a product on a fixed value range or a
colour ladder, carried to every renderer process by its environment rows.

THE BREAKAGE THIS PREVENTS: a map could not be drawn to match a reference
figure (reflectivity on 5-75 dBZ stayed on the renderer's own 10-85 bar).
The Rust side is tested in tools/rustwx/crates/rw-wrfbatch/tests/
scale_override.rs; this file holds the Python door.
"""
import argparse

import pytest

from gpuwm import render, rustwx


def _parse(*argv):
    parser = argparse.ArgumentParser()
    render.register_cli(parser.add_subparsers(dest="command"))
    return parser.parse_args(["render", "frame.nc", *argv])


def test_the_door_takes_repeated_ranges_and_ladders():
    args = _parse("--range", "1km_reflectivity=5:75", "--range", "composite_reflectivity=0:70:5",
                  "--ladder", "1km_reflectivity=nws-reflectivity")
    assert args.ranges == ["1km_reflectivity=5:75", "composite_reflectivity=0:70:5"]
    assert args.ladders == ["1km_reflectivity=nws-reflectivity"]
    plain = _parse()
    assert plain.ranges is None and plain.ladders is None


def test_rows_reach_the_environment_and_a_ladder_file_is_made_absolute(tmp_path, monkeypatch):
    ladder = tmp_path / "mine.txt"
    ladder.write_text("5 #000000\n75\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    env = rustwx.scale_override_env(["1km_reflectivity=5:75", "refc=0:70"],
                                    ["1km_reflectivity=mine.txt", "refc=nws-reflectivity"])
    assert env[rustwx.RANGES_ENV] == "1km_reflectivity=5:75;refc=0:70"
    assert env[rustwx.LADDERS_ENV] == f"1km_reflectivity={ladder.resolve()};refc=nws-reflectivity"
    # Nothing asked: nothing set, so a plain render runs exactly as before.
    assert rustwx.scale_override_env(None, None) == {}
    with pytest.raises(ValueError, match="PRODUCT"):
        rustwx.scale_override_env(["5:75"], None)


def test_a_cf_render_hands_its_bars_to_the_renderer(tmp_path, monkeypatch):
    """THE BREAKAGE: ``gpuwm render --cf`` took ``--range``, ``--ladder`` and ``--scale`` and passed none of them on."""
    from types import SimpleNamespace

    from gpuwm import colour_scales

    seen = {}

    def run(command, env=None, **options):
        seen.update(env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(rustwx.subprocess, "run", run)
    monkeypatch.setattr(render, "require_renderer", lambda: tmp_path / "rw_wrfbatch")
    for name in (rustwx.RANGES_ENV, rustwx.LADDERS_ENV, colour_scales.SCALES_ENV):
        monkeypatch.delenv(name, raising=False)
    parser = argparse.ArgumentParser()
    render.register_cli(parser.add_subparsers(dest="command"))
    asked = ["render", "--cf", "field.nc", "--variable", "refc", "--out", str(tmp_path)]
    args = parser.parse_args([*asked, "--range", "refc=0:70:5", "--ladder", "refc=nws-reflectivity",
                              "--scale", "composite_reflectivity=0:60"])
    assert render._cf_main(args) == 0
    assert seen[rustwx.RANGES_ENV] == "refc=0:70:5"
    assert seen[rustwx.LADDERS_ENV] == "refc=nws-reflectivity"
    assert seen[colour_scales.SCALES_ENV] == "composite_reflectivity=0:60"
    seen.clear()
    assert render._cf_main(parser.parse_args(asked)) == 0
    assert not {rustwx.RANGES_ENV, rustwx.LADDERS_ENV, colour_scales.SCALES_ENV} & set(seen)


def test_the_renderer_contract_names_the_new_flags():
    assert ("\tgpuwm-rw-wrfbatch-scale-override-v1\t--range\t--ladder\t"
            in rustwx.RENDERER_ABI_MARKER)
    assert ("\tgpuwm-rw-wrfbatch-observed-radar-v1\t--radar-volumes\t"
            "obs_radar_lowest_tilt\tobs_radar_composite\t"
            in rustwx.RENDERER_ABI_MARKER)
    assert rustwx.RENDERER_ABI_MARKER.endswith(
        "\tgpuwm-rw-wrfbatch-one-launch-v1\t--scratch-store\t"
        "--leave-out-unavailable\tUNAVAILABLE\tslug\tdetail\tcode")


def test_radar_volumes_reach_the_environment_as_absolute_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "radar").mkdir()
    args = _parse("--products", "var:obs_radar_composite", "--radar-volumes", "radar",
                  "--radar-volumes", "a.gz;b.gz")
    assert args.radar_volumes == ["radar", "a.gz;b.gz"]
    env = rustwx.radar_volumes_env(args.radar_volumes)
    assert env[rustwx.RADAR_VOLUMES_ENV] == ";".join(
        str((tmp_path / name).resolve()) for name in ("radar", "a.gz", "b.gz"))
    assert rustwx.radar_volumes_env(None) == {}
