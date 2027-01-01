"""``fetch-geog --datasets wrf`` stages the two soil folders the WRF door reads, not all seven.

THE BREAKAGE THIS PREVENTS: the regional setup downloaded the 864 MB soilgrids
archive and unpacked all seven of its folders, 13.1 GB, where the WRF static
builder reads texture_top and texture_bot (1.9 GB on disk, 31.7 MB by byte
range out of the same archive).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gpuwm import geog_area, geog_assets
from gpuwm.doctor import _short_geog_datasets
from gpuwm.geog_assets import (GEOG_CONSUMER_WRF, parse_children, parse_datasets, part_sizes,
                               validate_dataset_dir)
from test_go_dry_run_geography import REAL_GEOGRAPHY_REFUSAL   # read before tests/conftest.py's pin replaces it

WRF = ("texture_top", "texture_bot")


def test_the_wrf_door_asks_for_two_of_the_seven_soil_folders():
    assert parse_children("wrf") == {"soilgrids": WRF}
    for raw in ("default", "all", "wrf,mesh", "wrf,soilgrids", "soilgrids", "mesh"):
        assert parse_children(raw) == {}, raw
    assert part_sizes("soilgrids") == (864_090_244, 13_138_518_107)
    download, unpacked = part_sizes("soilgrids", WRF)
    assert download < 40e6 and unpacked < 2.0e9


def test_the_stated_size_of_the_wrf_set_is_what_it_stages():
    wrf = parse_datasets("wrf")
    whole = geog_assets.size_phrase(wrf)
    part = geog_assets.size_phrase(wrf, consumers=(GEOG_CONSUMER_WRF,))
    unpacked = [float(text.split("~")[2].split(" GB")[0]) for text in (whole, part)]
    assert unpacked[0] - unpacked[1] > 10, (whole, part)


def _fake_fetch(tiles, fetched):
    def fetch(table, names, folder, urls, *, opener=None, workers=8):
        assert table is tiles and urls and urls[0].endswith("soilgrids.tar.bz2")
        for name in names:
            fetched.append(name)
            path = Path(folder) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith("/index"):
                path.write_text(tiles.index_text[name], encoding="utf-8", newline="\n")
            else:
                with open(path, "wb") as sink:  # sparse, at the member's own size
                    sink.truncate(tiles.members[name][1])
    return fetch


def test_fetch_geog_wrf_stages_the_two_folders_with_a_receipt(tmp_path, monkeypatch):
    tiles = geog_area.table("soilgrids.tar.bz2")
    fetched: list[str] = []
    monkeypatch.setattr(geog_area, "fetch_members", _fake_fetch(tiles, fetched))
    root = tmp_path / "geog"
    staged = geog_assets.fetch_geog(root=root, datasets=("soilgrids",), source="hf",
                                    progress=lambda line: None, children=parse_children("wrf"))
    assert staged == 1
    assert sorted(path.name for path in (root / "soilgrids").iterdir()) == sorted(WRF)
    assert {name.split("/")[1] for name in fetched} == set(WRF)
    recorded = geog_assets._load_manifest(root)["archives"]["soilgrids.tar.bz2"]
    assert recorded["byte_ranges"] is True
    assert recorded["datasets"]["soilgrids"]["children"] == list(WRF)
    assert recorded["datasets"]["soilgrids"]["bytes"] == part_sizes("soilgrids", WRF)[1]
    # The WRF door's question passes; the mesh door's (every folder) does not,
    # so `--datasets mesh` stages the whole archive over it.
    assert validate_dataset_dir(root, "soilgrids", children=WRF)[0]
    ok, detail = validate_dataset_dir(root, "soilgrids")
    assert not ok and "soilcomp" in detail
    # Run again: nothing to do.
    fetched.clear()
    assert geog_assets.fetch_geog(root=root, datasets=("soilgrids",), source="hf",
                                  progress=lambda line: None, children=parse_children("wrf")) == 0
    assert not fetched
    # gpuwm doctor does not call the two folders a short soil tree.
    assert not [line for line in _short_geog_datasets(root) if line.startswith("soilgrids")]


def _stage_wrf_soil(root, monkeypatch):
    tiles = geog_area.table("soilgrids.tar.bz2")
    monkeypatch.setattr(geog_area, "fetch_members", _fake_fetch(tiles, []))
    options = dict(root=root, datasets=("soilgrids",), source="hf", progress=lambda line: None)
    assert geog_assets.fetch_geog(**options, children=parse_children("wrf")) == 1
    return tiles, options


def test_a_temporary_dedupe_link_is_neither_an_extra_tile_nor_a_replacement(tmp_path, monkeypatch):
    tiles, options = _stage_wrf_soil(tmp_path, monkeypatch)
    tile = next(tmp_path / name for name in tiles.members
                if "/texture_top/" in name and not name.endswith("/index"))
    temporary = tile.with_name(tile.name + ".dedupe-tmp")
    temporary.hardlink_to(tile)
    monkeypatch.setattr(geog_area, "fetch_members", lambda *a, **kw: pytest.fail("downloaded again"))
    assert geog_assets.fetch_geog(**options, children=parse_children("wrf")) == 0
    assert temporary.samefile(tile)
    tile.unlink()
    assert not validate_dataset_dir(tmp_path, "soilgrids", children=WRF)[0]


def test_the_whole_soil_archive_keeps_the_two_installed_folders(tmp_path, monkeypatch):
    tiles, options = _stage_wrf_soil(tmp_path, monkeypatch)
    existing = tmp_path / "soilgrids" / "texture_top" / "index"
    previous = existing.stat()
    archive = geog_assets.archive_for("soilgrids")

    def download(url, dest, **kwargs):
        dest.write_bytes(b"archive")
        return {"sha256": archive.archive_sha256}

    def unpack(kind, *, output, **kwargs):
        assert kind == "unpack"
        _fake_fetch(tiles, [])(tiles, tiles.members, output, [archive.filename])
        files, total = geog_assets.dataset_corpus(output, "soilgrids")
        return {"soilgrids": {"files": files, "bytes": total}}

    monkeypatch.setattr(geog_assets, "download_archive", download)
    monkeypatch.setattr(geog_assets, "_rw_asset", unpack)
    assert geog_assets.fetch_geog(**options) == 1
    assert not list(tmp_path.glob("soilgrids.rejected-*"))
    assert existing.stat().st_ino == previous.st_ino
    assert geog_assets.dataset_corpus(tmp_path, "soilgrids") == (len(tiles.members), archive.extracted_bytes)
    assert validate_dataset_dir(tmp_path, "soilgrids")[0]
    assert geog_assets.fetch_geog(**options) == 0


def test_an_unrecorded_soil_folder_is_left_alone_before_download(tmp_path, monkeypatch):
    _, options = _stage_wrf_soil(tmp_path, monkeypatch)
    own = tmp_path / "soilgrids" / "soilcomp"
    own.mkdir()
    (own / "notes").write_bytes(b"keep")
    monkeypatch.setattr(geog_assets, "download_archive", lambda *a, **kw: pytest.fail("downloaded"))
    with pytest.raises(geog_assets.GeogFetchError, match="left it in place"):
        geog_assets.fetch_geog(**options)
    assert (own / "notes").read_bytes() == b"keep"


def test_failed_extension_removes_only_its_own_additions(tmp_path):
    staged, final = tmp_path / "staged", tmp_path / "soilgrids"
    (staged / "soilcomp").mkdir(parents=True)
    (final / "texture_top").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        geog_assets._publish_extracted(staged, final, ("soilcomp", "texture_layer1"), print, "soilgrids")
    assert list(final.iterdir()) == [final / "texture_top"]
    assert (staged / "soilcomp").is_dir()


def test_an_era5_run_starts_on_what_the_wrf_set_stages(tmp_path, monkeypatch):
    """`gpuwm fetch-geog --datasets wrf`, then `gpuwm go` on an ERA5 configuration, was refused for five soil
    folders no forecast reads, and the command it named downloaded the whole soil archive for them."""
    from gpuwm import cli
    config, root = tmp_path / "era5.toml", tmp_path / "geog"
    assert cli.main(["domain", "--point=37.5,-90", "--point-extent-km", "720", "--root-dx", "12", "--card", "32gb",
                     "--source", "era5", "--cycle", "2024-05-21T00", "--hours", "3", "--out", str(config)]) == 0
    assert "[case_data]" in config.read_text()
    parts = parse_children("wrf")
    for dataset in (*parse_datasets("wrf"), "lake_depth", "orogwd3_10m"):    # the suite's lakes and terrain drag
        for child in parts.get(dataset) or geog_assets.archive_for(dataset).index_subdirs or ("",):
            (root / dataset / child).mkdir(parents=True, exist_ok=True)
            (root / dataset / child / "index").write_text("type=continuous\n")
    assert REAL_GEOGRAPHY_REFUSAL(root, config=config) is None
    (root / "soilgrids" / "texture_bot" / "index").unlink()
    told = REAL_GEOGRAPHY_REFUSAL(root, config=config)
    assert "soilgrids/texture_bot/index" in told and "soilcomp" not in told
    asked = {}
    monkeypatch.setattr(geog_assets, "fetch_geog", lambda **options: asked.update(options))
    assert cli.main(["fetch-geog", "--config", str(config), "--root", str(root)]) == 0
    assert "soilgrids" in asked["datasets"] and asked["children"] == {"soilgrids": WRF}
