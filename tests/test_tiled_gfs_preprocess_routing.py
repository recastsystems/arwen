"""A domain in tiles is prepared where the same domain whole is prepared."""
from argparse import Namespace
import inspect

import pytest

from gpuwm import go_cli, preprocess_policy


def config(tmp_path, mode, store):
    path = tmp_path / "forecast.toml"
    tiles = "" if mode is None else f'[tiles]\nmode = "{mode}"\nstore = "{store}"\n'
    path.write_text(tiles + "[[domain]]\ngrid_id = 1\nparent_id = 0\n", encoding="utf-8")
    return path


def command(path, tmp_path):
    plan = {"source": "gfs", "config": path, "data": tmp_path / "data",
            "authority": tmp_path / "authority", "prepared": tmp_path / "prepared"}
    return go_cli.prepare_command(plan, tmp_path / "bridge", manifest=tmp_path / "manifest.json",
        manifest_sha256="a" * 64, cycle_stamp="2026-09-08_18:00:00", geog_root=tmp_path / "geog")


@pytest.mark.parametrize("mode", ["auto", "on"])
@pytest.mark.parametrize("store", ["host", "device"])
def test_go_prepares_a_tiled_gfs_domain_with_the_whole_domains_command(tmp_path, mode, store):
    """THE BREAKAGE THIS PREVENTS (3.1.2): with [tiles] the command named the processors and without it nothing, so one
    GFS domain started from two sets of last digits and its whole and tiled forecasts parted."""
    whole = command(config(tmp_path, None, None), tmp_path)
    assert command(config(tmp_path, mode, store), tmp_path) == whole
    assert "--preprocess-backend" not in whole


def test_the_choice_of_a_backend_is_told_nothing_but_the_request():
    assert list(inspect.signature(preprocess_policy.resolve_preprocess_backend).parameters) == ["requested"]
    assert preprocess_policy.resolve_preprocess_backend() == "auto"


def test_prep_forwards_no_backend_nobody_named(tmp_path):
    from gpuwm import source_cli
    args = source_cli._parser().parse_args([
        "--source", "gfs", "--gfs-series", str(tmp_path / "series.tsv"),
        "--cycle", "2026-09-08_18:00:00", "--bridge", str(tmp_path / "b"),
        "--wps-namelist", str(tmp_path / "namelist.wps"),
        "--experiment-config", str(config(tmp_path, "on", "host")),
        "--source-manifest", str(tmp_path / "manifest.json"), "--source-manifest-sha256", "a" * 64,
        "--output-root", str(tmp_path / "out")])
    assert isinstance(args, Namespace)
    forwarded = source_cli._gfs_command(args)
    assert forwarded[forwarded.index("--preprocess-backend") + 1] == "auto" if (
        "--preprocess-backend" in forwarded) else True
    assert "--preprocess-backend-reason" not in forwarded
