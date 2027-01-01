"""A run fetches the geography tiles under its own domains, not the whole world.

What this closes: the README's first forecast, three hours over one part of Missouri, was refused until
``gpuwm fetch-geog`` had downloaded 2.6 GB and unpacked 28 GB, seven soil datasets among them of which a
regional forecast reads two (3.0.19).
"""
from __future__ import annotations

import http.server
import importlib.util
import io
import json
from multiprocessing.pool import ThreadPool
from pathlib import Path
import tarfile
import threading

import numpy as np
import pytest

from gpuwm import geog_area, geog_assets
from gpuwm.geog_assets import GeogFetchError
from test_go_dry_run_geography import REAL_GEOGRAPHY_REFUSAL   # read before tests/conftest.py's pin replaces it

INDEX = ("type=categorical\nprojection=regular_ll\ndx=1.0\ndy=1.0\nknown_x=1.0\nknown_y=1.0\nknown_lat=-89.5\n"
         "known_lon=-179.5\nwordsize=2\ntile_x=60\ntile_y=60\ntile_z=60\niswater=17\n")


def _indexer():
    path = Path(__file__).resolve().parents[1] / "tools" / "build_geog_tile_index.py"
    spec = importlib.util.spec_from_file_location("build_geog_tile_index", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A small published archive of the globe with its table, served with byte ranges."""
    rng = np.random.default_rng(3)
    files = {"land/index": INDEX.encode()}
    for y in range(1, 181, 60):
        for x in range(1, 361, 60):
            files[f"land/{x:05d}-{x + 59:05d}.{y:05d}-{y + 59:05d}"] = rng.integers(0, 9999, 60**3).astype(">i2").tobytes()
    published = tmp_path / "published"
    published.mkdir()
    with tarfile.open(published / "land.tar.bz2", "w:bz2") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    _indexer().index(str(published / "land.tar.bz2"), str(tmp_path), ThreadPool(2))
    monkeypatch.setattr(geog_area, "TABLES", tmp_path)
    geog_area.table.cache_clear()
    archive = (published / "land.tar.bz2").read_bytes()
    sent = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            first, last = (int(v) for v in self.headers["Range"].removeprefix("bytes=").split("-"))
            body = archive[first:last + 1]
            sent.append(len(body))
            self.send_response(206)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/land.tar.bz2", files, archive, sent
    server.shutdown()
    geog_area.table.cache_clear()


def test_single_tiles_come_out_of_the_published_archive(world, tmp_path):
    url, files, archive, sent = world
    tiles = geog_area.table("land.tar.bz2")
    wanted = ["land/00121-00180.00061-00120", "land/00301-00360.00121-00180"]
    geog_area.fetch_members(tiles, wanted, tmp_path / "out", [url])
    assert {path.name for path in (tmp_path / "out" / "land").iterdir()} == {name[5:] for name in wanted}
    for name in wanted:
        assert (tmp_path / "out" / name).read_bytes() == files[name]
    assert sum(sent) < len(archive) / 2 and abs(sum(sent) - geog_area.download_bytes(tiles, wanted)) < 64
    # every member, so every block boundary is crossed once
    geog_area.fetch_members(tiles, list(files), tmp_path / "all", [url])
    assert all((tmp_path / "all" / name).read_bytes() == data for name, data in files.items())


def test_a_connection_that_closes_part_way_is_asked_again(world, tmp_path, monkeypatch):
    """http.client.IncompleteRead is no OSError: a first run on a poor line ended in its traceback."""
    from http.client import IncompleteRead
    from urllib.request import urlopen
    url, files, _, _ = world
    monkeypatch.setattr(geog_area.time, "sleep", lambda seconds: None)
    closed = []

    def opener(request, timeout):
        response = urlopen(request, timeout=timeout)
        if not closed:
            closed.append(request)

            def read():
                raise IncompleteRead(b"half", 4)
            response.read = read
        return response
    name = "land/00121-00180.00061-00120"
    geog_area.fetch_members(geog_area.table("land.tar.bz2"), [name], tmp_path / "out", [url], opener=opener)
    assert closed and (tmp_path / "out" / name).read_bytes() == files[name]


def test_changed_bytes_never_land(world, tmp_path):
    url, files, _, _ = world
    tiles = geog_area.table("land.tar.bz2")
    name = "land/00121-00180.00061-00120"
    offset, size, _ = tiles.members[name]
    tiles.members[name] = (offset, size, b"\0" * 32)
    with pytest.raises(GeogFetchError, match="SHA-256"):
        geog_area.fetch_members(tiles, [name], tmp_path / "out", [url])
    assert not (tmp_path / "out" / name).exists()


def test_the_tiles_under_a_domain(world):
    tiles = geog_area.table("land.tar.bz2")

    def under(*box):
        south, north, west, east = box
        lat, lon = np.meshgrid(np.linspace(south, north, 9), np.linspace(west, east, 9))
        return {name[5:] for name in geog_area.tiles_under("land", tiles, [(lat, (lon + 180) % 360 - 180)])}
    assert under(-10, 10, -30, -28) == {"00121-00180.00061-00120"}
    # 16 source cells beyond an edge bring the next tile
    assert under(-10, 10, -30, -10) == {"00121-00180.00061-00120", "00181-00240.00061-00120"}
    # across 180 degrees: both edge columns, with the rows above and below that the coast repair reads
    assert under(-10, 10, 175, 185) == {f"{x}.{y}" for x in ("00001-00060", "00301-00360")
                                        for y in ("00001-00060", "00061-00120", "00121-00180")}


def test_a_few_tiles_are_read_as_part_of_the_whole_dataset(world, tmp_path):
    from gpuwm.static.geog import GeogDataset
    url, files, _, _ = world
    tiles = geog_area.table("land.tar.bz2")
    whole, part = tmp_path / "whole", tmp_path / "part"
    geog_area.fetch_members(tiles, list(files), whole, [url])
    geog_area.fetch_members(tiles, ["land/00001-00060.00001-00060"], part, [url])
    (part / "land" / "index").write_text(geog_area._whole_index("land", tiles))
    one, other = GeogDataset(whole / "land"), GeogDataset(part / "land")
    assert (one.nx_global, one.ny_global, one.wraps_x) == (360, 180, True)
    assert (other.nx_global, other.ny_global, other.wraps_x) == (360, 180, True)
    with pytest.raises(FileNotFoundError, match="is absent"):
        other.read_window(100, 110, 5, 9)
    assert np.array_equal(one.read_window(-3, 0, 5, 9).raw, one.read_window(357, 360, 5, 9).raw)
    assert np.array_equal(one.read_window(2, 40, 5, 9).raw, other.read_window(2, 40, 5, 9).raw)


@pytest.fixture
def missouri(tmp_path, monkeypatch, _posted_gfs_cycle):
    """The README's quickstart configuration on a computer without geography."""
    from gpuwm.cli import main
    monkeypatch.setenv("GPUWM_CASE_DATA_ROOT", str(tmp_path / "case-data"))
    config = tmp_path / "forecast.toml"
    assert main(["domain", "--point=37.5,-90", "--point-extent-km", "720", "--root-dx", "12", "--card", "32gb",
                 "--source", "gfs", "--cycle", "2024-05-21T00", "--hours", "3", "--out", str(config)]) == 0
    return config


def test_the_quickstart_reads_a_few_tiles_of_two_soil_folders(missouri):
    needs = {need.archive.dataset: need for need in geog_area.needs(missouri)}
    soil = {name.split("/")[1] for name in needs["soilgrids"].names}
    assert soil == {"texture_top", "texture_bot"}
    assert all(need.tiles is not None or (geog_assets.SHIPPED_GEOG / name / "index").is_file()
               for name, need in needs.items())
    size = sum(geog_area.download_bytes(need.tiles, [n for n in need.names if not n.endswith("/index")])
               for need in needs.values() if need.tiles is not None)
    assert 1e6 < size < 80e6


@pytest.fixture
def fetched(monkeypatch):
    """The datasets a fetch asked for, their tiles written as zeros of the right size."""
    asked = []

    def fetch(need, absent, work, tree, progress, opener):
        asked.append(need.archive.dataset)
        for name in absent if need.tiles is not None else [f"{need.archive.dataset}/index"]:
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            size = 0 if name.endswith("/index") else need.tiles.members[name][1]
            (work / name).write_bytes(b"\0" * size)
    monkeypatch.setattr(geog_area, "_fetch_need", fetch)
    monkeypatch.setattr(geog_assets, "repair_gmted_east_of_180", lambda *a, **k: 0)
    monkeypatch.setattr(geog_assets, "validate_dataset_dir", lambda tree, name: ((tree / name / "index").is_file(), ""))
    return asked


def test_a_run_gets_its_tiles_beside_the_root_and_a_whole_tree_stays_as_it_is(missouri, tmp_path, fetched):
    root, asked = geog_assets.default_geog_root(), fetched
    tree = geog_area.stage_for_run(root, missouri, progress=lambda line: None)
    assert tree == root / "regional" and asked
    # a reader that asks only for an index must not take four tiles for the world
    assert [path.name for path in root.iterdir()] == ["regional"]
    asked.clear()
    assert geog_area.stage_for_run(root, missouri, progress=lambda line: None) == tree and not asked
    whole = tmp_path / "whole"
    for name in geog_assets.geography_for_run(missouri)["paths"]:
        (whole / name).mkdir(parents=True)
        (whole / name / "index").write_text("")
    assert geog_area.stage_for_run(whole, missouri) == whole and not asked
    with pytest.raises(GeogFetchError, match="does not exist"):
        geog_area.stage_for_run(tmp_path / "mistyped", missouri)


def test_go_check_and_fetch_geog_say_the_size_and_need_nothing_staged(missouri, monkeypatch, capsys):
    from gpuwm import go_cli
    from gpuwm.cli import main
    monkeypatch.setattr(go_cli, "geography_refusal", REAL_GEOGRAPHY_REFUSAL)
    capsys.readouterr()
    assert main(["go", str(missouri), "--dry-run"]) == 0
    assert "fetches this run's own tiles first" in capsys.readouterr().out
    from argparse import Namespace

    from gpuwm.cli import _check_geography
    assert _check_geography(Namespace(config=str(missouri), prepared_root=None)) is None
    assert "fetches this run's own tiles first" in capsys.readouterr().err
    assert main(["fetch-geog", "--config", str(missouri), "--tiles", "--list"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["reads_from"].endswith("regional") and "tiles first" in plan["summary"]
    # gpuwm prep reads the root itself, and its refusal names this command: it stages whole datasets
    asked = []
    monkeypatch.setattr(geog_assets, "fetch_geog", lambda **k: asked.append(k))
    assert main(["fetch-geog", "--config", str(missouri)]) == 0
    assert asked[0]["root"] == geog_assets.default_geog_root() and "topo_gmted2010_30s" in asked[0]["datasets"]


def test_a_static_source_already_staged_is_not_fetched_again(tmp_path):
    held = tmp_path / "static_sources" / "hrrr-conus-v4" / "soil.nc"
    held.parent.mkdir(parents=True)
    held.write_bytes(b"soil")
    geog_area._share_static_sources(tmp_path, tmp_path / "regional")
    assert (tmp_path / "regional" / "static_sources" / "hrrr-conus-v4" / "soil.nc").read_bytes() == b"soil"


# --- a downscaled child --------------------------------------------------------------------------------------------

def _child(tmp_path, monkeypatch, *, table="", lon=-90.0, **options):
    """A child's policy, its grid and its config, on a computer whose default geography is empty."""
    from gpuwm.config import RunConfig
    from gpuwm.offline_child_geography import load_child_static_policy
    from gpuwm.static.lambert import LambertGrid
    monkeypatch.setenv("GPUWM_CASE_DATA_ROOT", str(tmp_path / "case-data"))
    config = tmp_path / "child.toml"
    config.write_text(table or "[static]\nterrain = \"own\"\n", encoding="utf-8")
    cfg = RunConfig(nx=120, ny=90, nz=40, dx=1000.0, dy=1000.0, ztop=20000.0, dt=5.0, run_seconds=3600.0,
                    **{"bl_pbl_physics": 5, **options})
    grid = LambertGrid(ref_lat=37.5, ref_lon=lon, truelat1=30.0, truelat2=60.0, stand_lon=lon, dx=1000.0,
                       dy=1000.0, e_we=121, e_sn=91)
    return load_child_static_policy(config, cfg), grid, cfg


def test_a_child_fetches_the_tiles_under_itself(tmp_path, monkeypatch, fetched):
    from gpuwm.offline_child_geography import _selection_to_fetch, child_geography_note, stage_child_geography
    policy, grid, cfg = _child(tmp_path, monkeypatch)
    root = geog_assets.default_geog_root()
    plan, note = child_geography_note(policy, grid, cfg)
    assert plan.geog_root == root / "regional" and "fetches this child's own tiles first" in note and "MiB" in note
    assert not root.exists() and not fetched    # a plan downloads nothing
    selection = _selection_to_fetch(policy, grid, cfg)
    assert geog_area.child_tree(root, selection, grid) is None and not fetched
    lines = []
    assert stage_child_geography(policy, grid, cfg, progress=lines.append).geog_root == root / "regional"
    assert "fetching this child's own tiles" in lines[0]
    assert {"topo_gmted2010_30s", "soilgrids", "modis_landuse_20class_30s_with_lakes"} <= set(fetched)
    assert [path.name for path in root.iterdir()] == ["regional"]
    fetched.clear()
    assert stage_child_geography(policy, grid, cfg).geog_root == root / "regional" and not fetched
    assert geog_area.child_tree(root, selection, grid) == root / "regional" and not fetched
    assert child_geography_note(policy, grid, cfg)[1] == f"geography: this child's tiles are in {root / 'regional'}"
    # What it prevents: the folder holds every dataset's index by now, and a child over other ground took it as whole.
    policy, elsewhere, cfg = _child(tmp_path, monkeypatch, lon=10.0)
    stage_child_geography(policy, elsewhere, cfg, progress=lines.append)
    assert "topo_gmted2010_30s" in fetched


def test_a_childs_drag_and_lake_datasets_are_fetched_with_the_rest(tmp_path, monkeypatch):
    from gpuwm.offline_child_geography import _selection_to_fetch
    policy, grid, cfg = _child(tmp_path, monkeypatch, gwd_opt=1, sf_surface_physics=2, sf_lake_physics=1)
    plain = {need.archive.dataset for need in geog_area.child_needs(_selection_to_fetch(*_child(tmp_path, monkeypatch)),
                                                                    grid)}
    more = {need.archive.dataset for need in geog_area.child_needs(_selection_to_fetch(policy, grid, cfg), grid)}
    assert "lake_depth" in more - plain and any(name.startswith("orogwd") for name in more - plain)


def test_a_named_or_whole_tree_is_read_as_it_is(tmp_path, monkeypatch, fetched):
    from gpuwm.offline_child_geography import (ChildGeographyError, child_geography_note, load_child_static_policy,
                                               stage_child_geography)
    from gpuwm.static.build import _DEFAULT_GEOG_DIRS
    named = tmp_path / "named"
    named.mkdir()
    policy, grid, cfg = _child(tmp_path, monkeypatch, table=f"[static]\ngeog_root = {json.dumps(str(named))}\n")
    by_flag = load_child_static_policy(tmp_path / "child.toml", cfg, geog_root=named)
    parents = load_child_static_policy(tmp_path / "child.toml", cfg, terrain="parent")
    for policy in (policy, by_flag):
        for ask in (child_geography_note, stage_child_geography):
            with pytest.raises(ChildGeographyError, match="lacks the datasets.*--parent-terrain"):
                ask(policy, grid, cfg)
    assert stage_child_geography(parents, grid, cfg) is parents
    policy, grid, cfg = _child(tmp_path, monkeypatch)
    root = geog_assets.default_geog_root()
    for name in _DEFAULT_GEOG_DIRS.values():
        (root / name).mkdir(parents=True)
        (root / name / "index").write_text("")
    assert child_geography_note(policy, grid, cfg) == (policy, None)
    assert stage_child_geography(policy, grid, cfg) is policy
    assert not fetched and not (root / "regional").exists()


def test_a_child_without_a_network_is_told_the_ways_round(tmp_path, monkeypatch):
    from urllib.error import URLError

    from gpuwm.offline_child_geography import ChildGeographyError, stage_child_geography
    policy, grid, cfg = _child(tmp_path, monkeypatch)

    def offline(*args, **options):
        raise URLError("Name or service not known")
    monkeypatch.setattr(geog_area.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(geog_area.stage_for_child, "__kwdefaults__", {"progress": print, "opener": offline})
    with pytest.raises(ChildGeographyError) as told:
        stage_child_geography(policy, grid, cfg)
    text = str(told.value)
    assert all(word in text for word in ("could not be fetched", "Name or service not known", "--geog-root",
                                         "gpuwm fetch-geog", "--highres-cache", "--parent-terrain"))


def _unpacked(root, datasets):
    """Whole datasets as a WPS user has them: the published indexes and tiles (empty space), no manifest of ours."""
    for dataset in datasets:
        tiles = geog_area.table(geog_area._archive_of(dataset).filename)
        (root / dataset).mkdir(parents=True)
        if tiles is None:
            (root / dataset / "index").write_text((geog_assets.SHIPPED_GEOG / dataset / "index").read_text())
            continue
        (root / dataset / "index").write_text(tiles.index_text[f"{dataset}/index"])
        for name, (_, size, _) in tiles.members.items():
            if name.rpartition("/")[0] == dataset and not name.endswith("/index"):
                with open(root / name, "wb") as file:
                    file.truncate(size)


@pytest.fixture
def partly_unpacked(missouri, tmp_path):
    """A WPS_GEOG folder whose unpacking was stopped: every index is there, a terrain tile under the run is not."""
    root = tmp_path / "wps-geog"
    _unpacked(root, geog_assets.geography_for_run(missouri)["paths"])
    [need] = [need for need in geog_area.needs(missouri) if need.archive.dataset == "topo_gmted2010_30s"]
    plan, corners = geog_area._footprints(missouri)
    under = geog_area.tiles_under("topo_gmted2010_30s", need.tiles, [corners[1]], margin_cells=0)
    return root, root / under[0]


def test_only_the_perimeter_is_projected_to_name_a_missing_tile(missouri, partly_unpacked, monkeypatch):
    from gpuwm.static.build import HALO
    from gpuwm.static.lambert import LambertGrid

    root, tile = partly_unpacked
    tile.unlink()
    grid = geog_assets.geography_for_run(missouri, footprints=True)["grids"][1]
    sizes = []
    project = LambertGrid.ij_to_latlon

    def count(self, x, y):
        sizes.append(np.broadcast(x, y).size)
        return project(self, x, y)

    monkeypatch.setattr(LambertGrid, "ij_to_latlon", count)
    assert geog_area.run_lacks(root, missouri) == {tile.parent.name: [tile.relative_to(root).as_posix()]}
    assert max(sizes) == 2 * (grid.e_we + grid.e_sn + 4 * HALO - 2)


@pytest.mark.parametrize("lat, lon, dx, moved", [
    (41., -94., 3000., False), (-33., 150., 3000., False), (41., 0., 3000., False),
    (41., 179.9, 3000., False), (41., -94., 333., True), (87., 20., 27000., False),
])
def test_missing_tiles_match_the_full_corner_mesh(lat, lon, dx, moved):
    from gpuwm.static.build import _DomainSampler
    from gpuwm.static.lambert import LambertGrid

    grid = LambertGrid(ref_lat=lat, ref_lon=lon, truelat1=np.copysign(30., lat), truelat2=np.copysign(60., lat),
                       stand_lon=lon, dx=dx, dy=dx, e_we=161, e_sn=145)
    if moved:
        grid = grid.translated(13, -7)
    mesh = _DomainSampler(grid)
    bounds = geog_area._TileBounds(grid)
    for dataset in ("topo_gmted2010_30s", "soilgrids/texture_top"):
        published = geog_area.table(geog_area._archive_of(dataset).filename)
        expected = geog_area.tiles_under(dataset, published, [(mesh.lat_c, mesh.lon_c)], margin_cells=0)
        assert expected and geog_area.tiles_under(dataset, published, [bounds], margin_cells=0) == expected


def test_a_run_does_not_start_on_a_tree_whose_tiles_are_missing_under_it(missouri, partly_unpacked, fetched):
    root, tile = partly_unpacked
    size = tile.stat().st_size
    far = root / "topo_gmted2010_30s" / "00001-01200.00001-01200"
    far.unlink()                                    # the Antarctic coast: this run never reads it
    assert REAL_GEOGRAPHY_REFUSAL(root, config=missouri) is None
    assert geog_area.stage_for_run(root, missouri) == root and not fetched
    for cut in (tile.unlink, lambda: tile.write_bytes(b"\0" * (size // 2))):
        cut()
        told = REAL_GEOGRAPHY_REFUSAL(root, config=missouri)
        assert told is not None and tile.name in told and "gpuwm fetch-geog --config" in told
        assert geog_area.run_tree(root, missouri) == root / "regional"
    assert geog_area.stage_for_run(root, missouri, progress=lambda line: None) == root / "regional"
    assert "topo_gmted2010_30s" in fetched


def test_a_tree_of_another_tiling_or_declared_sparse_is_not_judged_by_our_tile_names(missouri, partly_unpacked):
    root, tile = partly_unpacked
    tile.unlink()
    index = root / "topo_gmted2010_30s" / "index"
    text = index.read_text()
    index.write_text(text + "\nsparse=yes\n")
    assert geog_area.lacking_tiles(root, "topo_gmted2010_30s") == []
    index.write_text(text.replace("1200", "2400"))
    assert geog_area.lacking_tiles(root, "topo_gmted2010_30s") == []
    index.write_text(text)
    assert geog_area.lacking_tiles(root, "topo_gmted2010_30s") == [f"topo_gmted2010_30s/{tile.name}"]


def _as_it_stands(root):
    return {path.relative_to(root).as_posix(): (path.stat().st_ino, path.stat().st_size, path.stat().st_mtime_ns)
            for path in root.rglob("*")}


def test_fetch_geog_names_what_a_persons_own_folder_lacks_and_completes_its_own(tmp_path, monkeypatch, capsys):
    """A WPS user's folder with a tile missing was renamed and replaced.  Now the tiles and the way are named and
    nothing is touched; the folder of an install of ours is loaded again."""
    monkeypatch.setenv("GPUWM_FETCH_LOCK_ROOT", str(tmp_path / "locks"))
    root = tmp_path / "wps-geog"
    _unpacked(root, ["maxsnowalb_modis"])
    asked = []

    def download(url, dest, **options):
        asked.append(url)
        raise GeogFetchError("no network here")
    monkeypatch.setattr(geog_assets, "download_archive", download)
    ask = dict(root=root, datasets=("maxsnowalb_modis",), source="hf", progress=lambda line: None)
    assert geog_assets.fetch_geog(**ask) == 0 and not asked
    files, size = geog_assets.dataset_corpus(root, "maxsnowalb_modis")
    lost = next(path for path in (root / "maxsnowalb_modis").iterdir() if path.name != "index")
    lost.unlink()
    ok, detail = geog_assets.validate_dataset_dir(root, "maxsnowalb_modis")
    assert not ok and "lacks 1 of its tiles" in detail
    # gpuwm fetch --prefetch sets no standing folder aside, one that was cut down on purpose included.
    assert geog_assets.fetch_geog(**ask, leave_standing=True) == 0 and not asked
    assert "lacks 1 of its tiles, or holds them cut short; left as it is" in capsys.readouterr().err
    before = _as_it_stands(root / "maxsnowalb_modis")
    # A dataset that is not there at all is asked for beside it: the call stops before any download.
    with pytest.raises(GeogFetchError, match="gpuwm did not download this folder, so nothing in it was changed") as stop:
        geog_assets.fetch_geog(**{**ask, "datasets": ("greenfrac_fpar_modis", "maxsnowalb_modis")})
    told = str(stop.value)
    assert lost.name in told and f"--root {root.as_posix()} --tiles" in told
    assert "gpuwm fetch-geog --datasets maxsnowalb_modis --root NEW_FOLDER" in told
    assert not asked and _as_it_stands(root / "maxsnowalb_modis") == before
    assert sorted(path.name for path in root.iterdir() if path.is_dir() and path.name != ".fetch-geog") == [
        "maxsnowalb_modis"]
    # With the record of an install of ours the same folder is loaded again.
    geog_assets.publish_archive_entry(root, geog_assets.archive_for("maxsnowalb_modis").filename, {
        "datasets": {"maxsnowalb_modis": {"files": files, "bytes": size}}})
    with pytest.raises(GeogFetchError, match="no network here"):
        geog_assets.fetch_geog(**ask)
    assert asked


def test_the_ways_named_for_a_persons_own_folder_fit_the_configuration(missouri, partly_unpacked, monkeypatch, capsys):
    """gpuwm go, fetch-geog --config and the folder itself: the same words, and --tiles only where it is taken."""
    from gpuwm import cli

    root, tile = partly_unpacked
    tile.unlink()
    monkeypatch.setattr(geog_assets, "download_archive", lambda *a, **k: pytest.fail("a download"))
    before = _as_it_stands(root / "topo_gmted2010_30s")
    refusal = REAL_GEOGRAPHY_REFUSAL(root, config=missouri)
    assert "gpuwm did not download topo_gmted2010_30s and changes nothing in it" in refusal
    assert cli.main(["fetch-geog", "--config", str(missouri), "--root", str(root)]) != 0
    for told in (refusal, capsys.readouterr().err):
        assert tile.name in told and "--tiles" in told and "--root NEW_FOLDER" in told
    assert cli.main(["fetch-geog", "--config", str(missouri), "--root", str(root), "--leave-standing"]) != 0
    told = capsys.readouterr().err
    assert tile.name in told and "--tiles" in told and "sets it aside" not in told
    assert _as_it_stands(root / "topo_gmted2010_30s") == before and not list(root.glob("*.rejected-*"))
    cased = missouri.with_name("cased.toml")
    cased.write_text(missouri.read_text() + "\n[case_data]\n")
    said = geog_assets.own_folder_commands(root, ["topo_gmted2010_30s"], config=cased)
    assert "--tiles" not in said and "geog_root = NEW_FOLDER" in said


def test_a_short_tile_far_from_the_run_stops_no_prefetch(missouri, partly_unpacked, tmp_path, monkeypatch, capsys):
    """A folder without a record of ours was refused by --leave-standing for one short tile anywhere in the world."""
    from gpuwm import cli

    monkeypatch.setenv("GPUWM_FETCH_LOCK_ROOT", str(tmp_path / "locks"))
    monkeypatch.setattr(geog_assets, "download_archive", lambda *a, **k: pytest.fail("a download"))
    monkeypatch.setattr(geog_assets, "_repair_standing_terrain", lambda root, **_: None)
    root, tile = partly_unpacked
    ask = ["fetch-geog", "--config", str(missouri), "--root", str(root), "--leave-standing"]
    far = root / "topo_gmted2010_30s" / "00001-01200.00001-01200"
    with open(far, "r+b") as file:
        file.truncate(1000)
    assert cli.main(ask) == 0
    assert "left as it is" in capsys.readouterr().err
    with open(tile, "r+b") as file:
        file.truncate(1000)
    assert cli.main(ask) != 0
    assert tile.name in capsys.readouterr().err and far.stat().st_size == 1000
