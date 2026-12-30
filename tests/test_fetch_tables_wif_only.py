"""`gpuwm fetch-tables --wif-only` stages the WIF dataset (it implies --wif) and leaves the coefficient tables alone.

THE BREAKAGE (published gpuwm 3.0.14, 9 Dec 2026): --wif-only without --wif staged nothing and exited 0."""
from types import SimpleNamespace

from gpuwm import table_assets


def test_wif_only_stages_the_wif_dataset_and_nothing_else(monkeypatch):
    calls = []
    monkeypatch.setattr(table_assets, "stage_wif_dataset", lambda source, root: calls.append(("wif", source, root)) or 0)
    monkeypatch.setattr(table_assets, "stage_classic_tables", lambda args: calls.append(("classic",)) or 0)
    code = table_assets.fetch_tables_main(SimpleNamespace(wif_only=True))
    assert code == 0
    assert calls == [("wif", None, None)]


def test_wif_with_wif_only_is_unchanged(monkeypatch):
    calls = []
    monkeypatch.setattr(table_assets, "stage_wif_dataset", lambda source, root: calls.append("wif") or 0)
    monkeypatch.setattr(table_assets, "stage_classic_tables", lambda args: calls.append("classic") or 0)
    assert table_assets.fetch_tables_main(SimpleNamespace(wif=True, wif_only=True)) == 0
    assert calls == ["wif"]


def _no_network(monkeypatch, tmp_path, switch):
    """The WIF leg on an empty folder with a downloader that only writes down what it was asked for."""
    asked = []

    def rw_asset(kind, **options):
        asked.append(options.get("url"))
        raise table_assets.GeogFetchError("no network in this test")

    monkeypatch.setattr(table_assets, "_rw_asset", rw_asset)
    monkeypatch.delenv(table_assets.ASSET_URL_BASE_ENV, raising=False)
    monkeypatch.delenv(table_assets.BRIDGE_ASSET_URL_BASE_ENV, raising=False)
    monkeypatch.setenv("GPUWM_OFFLINE", switch)
    return asked


def test_offline_switch_stops_the_download_and_names_the_command(monkeypatch, tmp_path, capsys):
    """3.1.2 loaded 147.6 MiB from UCAR with GPUWM_OFFLINE=1 set: only the GFS files and the kernel images read it."""
    asked = _no_network(monkeypatch, tmp_path, "1")
    assert table_assets.stage_wif_dataset(root=tmp_path) == 2
    said = capsys.readouterr().out
    assert asked == []
    assert "GPUWM_OFFLINE is set" in said
    assert "downloading" not in said
    assert "`gpuwm fetch-tables --wif --wif-only`" in said and "`gpuwm fetch-tables --wif --wif-only --from DIR`" in said


def test_offline_switch_unset_or_zero_still_downloads(monkeypatch, tmp_path):
    asked = _no_network(monkeypatch, tmp_path, "0")
    assert table_assets.stage_wif_dataset(root=tmp_path) == 2
    assert asked and all(url.startswith("https://") for url in asked)


def test_offline_switch_leaves_a_folder_mirror_alone(monkeypatch, tmp_path):
    asked = _no_network(monkeypatch, tmp_path, "1")
    mirror = (tmp_path / "mirror").as_uri()
    monkeypatch.setenv(table_assets.ASSET_URL_BASE_ENV, mirror)
    assert table_assets.stage_wif_dataset(root=tmp_path / "root") == 2
    assert asked and all(url.startswith(mirror) for url in asked)


def test_offline_switch_stops_a_named_network_mirror_too(monkeypatch, tmp_path):
    asked = _no_network(monkeypatch, tmp_path, "1")
    monkeypatch.setenv(table_assets.ASSET_URL_BASE_ENV, "https://mirror.invalid/tables")
    assert table_assets.stage_wif_dataset(root=tmp_path) == 2
    assert asked == []
