"""``gpuwm fetch-geog`` copies the finished deep-soil temperature out of the package.

THE BREAKAGE THIS PREVENTS: every fresh install read 459 MB of ERA5 to write two 69 kB tiles that never change."""
from __future__ import annotations

import json

import pytest

from gpuwm import geog_assets

NAME = "soiltemp_era5_1deg"


def _fetch(root, **options):
    said = []

    def no_network(*_args, **_kwargs):
        raise AssertionError("the deep-soil temperature opened a connection")

    geog_assets.fetch_geog(root=root, datasets=(NAME,), source="hf", progress=said.append,
                           urlopen_fn=no_network, **options)
    return said


def test_the_finished_dataset_is_staged_without_a_download_or_a_native_reader(tmp_path, monkeypatch):
    def no_build(*_args, **_kwargs):
        raise AssertionError("the deep-soil temperature was built from ERA5")
    monkeypatch.setattr(geog_assets, "produce_dataset", no_build)
    said = _fetch(tmp_path)
    ok, detail = geog_assets.validate_dataset_dir(tmp_path, NAME)
    assert ok, detail
    assert any("need staging: 0 " in line for line in said), said
    provenance = json.loads((tmp_path / NAME / "PROVENANCE.json").read_text(encoding="utf-8"))
    assert "Copernicus Climate Change Service" in provenance["attribution"]
    for name, digest in provenance["sha256"].items():
        assert geog_assets.sha256_file(tmp_path / NAME / name) == digest
    assert any("skipped" in line for line in _fetch(tmp_path))


def test_a_damaged_package_copy_is_refused(tmp_path, monkeypatch):
    import shutil
    shipped = tmp_path / "geog"
    shutil.copytree(geog_assets.SHIPPED_GEOG, shipped)
    (shipped / NAME / "index").write_text("type=continuous\n", encoding="utf-8")
    monkeypatch.setattr(geog_assets, "SHIPPED_GEOG", shipped)
    with pytest.raises(geog_assets.GeogFetchError, match="reinstall gpuwm"):
        geog_assets.stage_shipped_dataset(tmp_path, NAME, progress=lambda _line: None)
    assert not (tmp_path / NAME).exists()


def test_a_rebuild_goes_to_the_source_even_when_the_dataset_is_there(tmp_path, monkeypatch):
    _fetch(tmp_path)
    asked = []

    def build(root, dataset, *, progress):
        asked.append(dataset)
        return geog_assets.stage_shipped_dataset(root, dataset, progress=progress)
    monkeypatch.setattr(geog_assets, "produce_dataset", build)
    said = _fetch(tmp_path, rebuild=True)
    assert asked == [NAME]
    assert any("459" in line or "437" in line for line in said if "need staging" in line), said


def test_the_package_copy_is_what_the_producer_row_describes():
    provenance = json.loads((geog_assets.SHIPPED_GEOG / NAME / "PROVENANCE.json").read_text(encoding="utf-8"))
    producer = geog_assets.GEOG_PRODUCERS[geog_assets.archive_for(NAME).producer]
    assert provenance["request"] == producer.request
    assert (provenance["source"], provenance["licence"], provenance["attribution"]) == \
        (producer.source, producer.licence, producer.attribution)


# The folder in the package counts when its files are whole, not because it is there.
HARM = {
    "a tile gone": (lambda folder: (folder / "00181-00360.00001-00180").unlink(), "lacks 00181-00360"),
    "a tile cut short": (lambda folder: (folder / "00001-00180.00001-00180").write_bytes(b"\1" * 900), "sha256"),
    "a tile of zeros": (lambda folder: (folder / "00001-00180.00001-00180").write_bytes(bytes(69192)), "sha256"),
    "the index gone": (lambda folder: (folder / "index").unlink(), "lacks index"),
    "the record gone": (lambda folder: (folder / "PROVENANCE.json").unlink(), "PROVENANCE.json"),
    "every file gone": (lambda folder: [path.unlink() for path in folder.iterdir()], "PROVENANCE.json"),
}


@pytest.fixture
def damaged(tmp_path, monkeypatch, request):
    """A package whose deep-soil folder is damaged in the named way, and what its fault says."""
    import shutil
    harm, said = HARM[request.param]
    whole, shipped = geog_assets.SHIPPED_GEOG / NAME, tmp_path / "package"
    shutil.copytree(whole, shipped / NAME)
    harm(shipped / NAME)
    monkeypatch.setattr(geog_assets, "SHIPPED_GEOG", shipped)
    return whole, said


def _run_stage(tree):
    """What a run does for its deep-soil temperature."""
    from gpuwm import geog_area
    said, need = [], geog_area.Need(geog_assets.archive_for(NAME), None, (NAME,))
    tree.mkdir(exist_ok=True)
    geog_area._stage(tree, [need], "run", said.append, None)
    assert geog_area._absent(need, tree) == []
    return said


@pytest.mark.parametrize("damaged", HARM, indirect=True)
def test_a_run_builds_the_dataset_when_the_package_copy_is_not_whole(tmp_path, monkeypatch, damaged):
    whole, fault = damaged

    def build(root, dataset, *, progress):
        import shutil
        shutil.copytree(whole, root / dataset)
        return "built"
    monkeypatch.setattr(geog_assets, "produce_dataset", build)
    said = _run_stage(tmp_path / "tree")
    assert any(fault in line and "reinstall gpuwm" in line and "437.7 MiB to read" in line for line in said), said
    assert any("own tiles, 437.7 MiB" in line for line in said), said
    for path in whole.iterdir():
        assert (tmp_path / "tree" / NAME / path.name).read_bytes() == path.read_bytes()


@pytest.mark.parametrize("damaged", HARM, indirect=True)
def test_a_damaged_copy_never_enters_the_geography_when_it_cannot_be_built(tmp_path, monkeypatch, damaged):
    def offline(*_args, **_options):
        raise OSError("no network")
    monkeypatch.setattr(geog_assets, "produce_dataset", offline)
    with pytest.raises(geog_assets.GeogFetchError) as told:
        _run_stage(tmp_path / "tree")
    assert damaged[1] in str(told.value) and "reinstall gpuwm" in str(told.value) and "no network" in str(told.value)
    assert list((tmp_path / "tree").iterdir()) == [], "a part of the dataset was left in the geography"


def test_a_half_folder_an_earlier_release_left_is_mended(tmp_path, monkeypatch):
    from gpuwm import geog_area

    def no_build(*_args, **_kwargs):
        raise AssertionError("the deep-soil temperature was built from ERA5")
    monkeypatch.setattr(geog_assets, "produce_dataset", no_build)
    tree = tmp_path / "tree"
    assert any("own tiles, 0 " in line for line in _run_stage(tree))
    assert geog_area.lacking_tiles(tree, NAME) == []
    tile = tree / NAME / "00181-00360.00001-00180"
    for harm in (tile.unlink, lambda: tile.write_bytes(b"\1" * 900)):
        harm()
        assert geog_area.lacking_tiles(tree, NAME) == [f"{NAME}/{tile.name}"]
        ok, detail = geog_assets.validate_dataset_dir(tree, NAME)
        assert not ok and tile.name in detail
        _run_stage(tree)
        assert tile.read_bytes() == (geog_assets.SHIPPED_GEOG / NAME / tile.name).read_bytes()
    (tree / NAME / "PROVENANCE.json").unlink()      # a person's own edition has no record of ours
    tile.unlink()
    assert geog_area.lacking_tiles(tree, NAME) == []
