"""Publication only advertises closed, immutable product generations."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess

import pytest

from gpuwm.product_publish import LocalPublisher, PRIORITY_PRODUCTS, SCHEMA
from gpuwm.netcdf_bridge import find_netcdf_bin

needs_reader = pytest.mark.skipif(find_netcdf_bin() is None, reason="needs rw_netcdf, which is not built here")

CYCLE = datetime(2026, 10, 21, tzinfo=timezone.utc)


def pictures(root, slugs=PRIORITY_PRODUCTS):
    paths = []
    for slug in slugs:
        path = root / "d01-3km" / slug / "20261021" / "frame.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(slug.encode())
        paths.append(path)
    return paths


def publish(publisher, source, paths, *, hour=3, complete=False, domain=1):
    return publisher.publish(source, paths, domain=domain,
        valid_time=CYCLE + timedelta(hours=hour),
        hour_closed_at=CYCLE.isoformat(), render_start=CYCLE.isoformat(),
        render_end=(CYCLE + timedelta(seconds=1)).isoformat(), complete=complete)


def test_manifest_never_names_a_missing_file_and_priority_bytes_are_immutable(tmp_path, monkeypatch):
    from gpuwm import product_publish
    source, root = tmp_path / "render", tmp_path / "www"
    paths = pictures(source)
    publisher = LocalPublisher(root, cycle=CYCLE, hydro="off")
    atomic_text = product_publish._atomic_text
    publications = []

    def inspect(target, text):
        if target.name == "manifest.json":
            manifest = json.loads(text)
            for hour in manifest["hours"]:
                for product in hour["products"]:
                    assert (root / product["url"]).is_file()
                assert (root / hour["index"]).is_file()
            publications.append(manifest)
        atomic_text(target, text)

    monkeypatch.setattr(product_publish, "_atomic_text", inspect)
    row = publish(publisher, source, paths)
    original = (root / row["products"][0]["url"]).read_bytes()
    paths[0].write_bytes(b"full render overwrites scratch")
    assert (root / row["products"][0]["url"]).read_bytes() == original
    full = publish(publisher, source, paths, complete=True)
    assert full["online_at"] == row["online_at"]
    assert full["all_products_online_at"] >= row["online_at"]
    assert full["online_lag_seconds"] >= 0
    assert full["hydro"] == "off"
    assert full["priority_present"] == list(PRIORITY_PRODUCTS)
    assert full["products_count"] == 5
    assert publications[-1]["schema"] == SCHEMA
    assert (root / "index.html").is_file()


def test_incomplete_priority_set_never_claims_online(tmp_path):
    publisher = LocalPublisher(tmp_path / "www", cycle=CYCLE)
    source = tmp_path / "render"
    row = publish(publisher, source, pictures(source, PRIORITY_PRODUCTS[:-1]), complete=True)
    assert row["online_at"] is None
    assert row["online_lag_seconds"] is None


def test_analysis_has_no_previous_hour_precipitation(tmp_path):
    publisher = LocalPublisher(tmp_path / "www", cycle=CYCLE)
    source = tmp_path / "render"
    paths = pictures(source, [s for s in PRIORITY_PRODUCTS if s != "qpf_1h"])
    assert publish(publisher, source, paths, hour=0)["online_at"] is not None
    assert publish(publisher, source, paths, hour=1)["online_at"] is None


def test_independent_publishers_keep_every_hour_and_cycle(tmp_path):
    root, source = tmp_path / "www", tmp_path / "render"
    paths = pictures(source)

    def one(hour):
        return publish(LocalPublisher(root, cycle=CYCLE), source, paths, hour=hour)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, range(4)))
    publish(LocalPublisher(root, cycle=CYCLE - timedelta(days=1)), source, paths)
    manifest = json.loads((root / "manifest.json").read_text())
    assert len(manifest["hours"]) == 5


def test_copy_failure_leaves_previous_manifest_intact(tmp_path, monkeypatch):
    from gpuwm import product_publish
    root, source = tmp_path / "www", tmp_path / "render"
    paths = pictures(source)
    publisher = LocalPublisher(root, cycle=CYCLE)
    publish(publisher, source, paths)
    before = (root / "manifest.json").read_bytes()

    def fail(*args, **kwargs):
        raise OSError("injected full disk")

    monkeypatch.setattr(product_publish.shutil, "copyfile", fail)
    with pytest.raises(OSError, match="full disk"):
        publish(publisher, source, paths, hour=4)
    assert (root / "manifest.json").read_bytes() == before


def _as_windows(monkeypatch):
    """filesystem_paths answers as on Windows; pathlib keeps this machine's paths."""
    import os
    from gpuwm import filesystem_paths

    class Windows:
        name = "nt"

        def __getattr__(self, name):
            return getattr(os, name)

    monkeypatch.setattr(filesystem_paths, "os", Windows())
    monkeypatch.setattr(filesystem_paths, "io_path", lambda path: path)
    monkeypatch.setattr(filesystem_paths, "_windows_posix_replace", lambda source, destination: False)


def test_a_windows_drive_without_hard_links_still_gets_the_page(tmp_path, monkeypatch):
    """exFAT on Windows answers a hard link with error 1, "Incorrect function" (EINVAL)."""
    import errno
    from gpuwm import product_publish

    class WindowsError1(OSError):
        winerror = 1

    def no_links(source, target):
        raise WindowsError1(errno.EINVAL, "Incorrect function")

    _as_windows(monkeypatch)
    monkeypatch.setattr(product_publish.os, "link", no_links)
    root, source = tmp_path / "www", tmp_path / "render"
    row = publish(LocalPublisher(root, cycle=CYCLE), source, pictures(source), complete=True)
    for product in row["products"]:
        assert (root / product["url"]).is_file()
    assert "f03" in (root / "maps.js").read_text(encoding="utf-8")


def test_an_open_page_does_not_lose_an_hour(tmp_path, monkeypatch):
    """Windows refuses to replace a file that a browser or a file server has open for a moment."""
    from gpuwm import filesystem_paths, product_publish
    root, source = tmp_path / "www", tmp_path / "render"
    paths = pictures(source)
    publisher = LocalPublisher(root, cycle=CYCLE)
    publish(publisher, source, paths)
    refused, replace = set(), product_publish.os.replace

    def briefly_open(old, new):
        if Path(new).name in ("index.html", "manifest.json", "maps.js") and Path(new).parent == root and new not in refused:
            refused.add(new)
            raise PermissionError(13, "Access is denied", str(new))
        return replace(old, new)

    _as_windows(monkeypatch)
    monkeypatch.setattr(product_publish.os, "replace", briefly_open)
    monkeypatch.setattr(filesystem_paths.time, "sleep", lambda seconds: None)
    publish(publisher, source, paths, hour=4)
    assert refused
    hours = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["hours"]
    assert [hour["forecast_hour"] for hour in hours] == [3, 4]


def test_hook_is_off_by_default_and_explicit_command_gets_committed_row(tmp_path, monkeypatch):
    root, source = tmp_path / "www", tmp_path / "render"
    paths = pictures(source)
    calls = []

    def command(argv, **kwargs):
        row = json.loads(kwargs["input"])
        manifest = json.loads((root / "manifest.json").read_text())
        assert row in manifest["hours"]
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", command)
    publish(LocalPublisher(root, cycle=CYCLE), source, paths)
    assert calls == []
    publish(LocalPublisher(root, cycle=CYCLE, command='local-hook "a path"'), source, paths)
    assert calls[0][0] == ["local-hook", "a path"]
    assert "shell" not in calls[0][1]
    assert calls[0][1]["env"]["GPUWM_PUBLISH_ROOT"] == str(root)


def test_the_publish_command_keeps_windows_folders(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace
    from gpuwm import product_publish
    line = r'''C:\tools\send.exe "D:\my maps\key.txt" --to site'''
    monkeypatch.setattr(product_publish, "os", SimpleNamespace(name="nt", replace=os.replace))
    assert LocalPublisher(tmp_path / "www", cycle=CYCLE, command=line).command == [
        r"C:\tools\send.exe", r"D:\my maps\key.txt", "--to", "site"]
    monkeypatch.setattr(product_publish, "os", os)
    assert LocalPublisher(tmp_path / "www", cycle=CYCLE, command=r"send a\ b '#1'").command == ["send", "a b", "#1"]


def test_live_worker_publishes_priority_before_launching_full_set(tmp_path):
    from gpuwm.live_products import LiveProducts
    frame = tmp_path / "wrfout_d01_2026-10-21_03_00_00"
    frame.write_bytes(b"test frame identity")
    root, render = tmp_path / "www", tmp_path / "png"
    requests, reports, warnings = [], [], []

    def runner(argv):
        request = argv[argv.index("--products") + 1]
        requests.append(request)
        scratch = Path(argv[argv.index("--out") + 1])
        if request == "all":
            row = json.loads((root / "manifest.json").read_text())["hours"][0]
            assert row["online_at"] and not row["complete"]
            assert row["hour_closed_at"]
        pictures(scratch)
        return subprocess.CompletedProcess(argv, 0, "", "")

    live = LiveProducts(dict(render=render, render_products="all", cycle=CYCLE,
                             publish_root=root), runner=runner,
        report=reports.append, warn=lambda *args, **kwargs: warnings.append(args))
    valid = CYCLE + timedelta(hours=3)
    live.frame_submitted(domain=1, valid_time=valid)
    live.frame_committed(domain=1, valid_time=valid, path=frame)
    live.stop(timeout=10)
    assert not warnings
    assert requests == [",".join(PRIORITY_PRODUCTS), "all"]
    assert len(reports) == 1
    row = json.loads((root / "manifest.json").read_text())["hours"][0]
    assert row["forecast_hour"] == 3
    assert row["hour_closed_at"] <= row["render_start"] <= row["render_end"]
    assert row["complete"] and row["online_at"] <= row["all_products_online_at"]


@needs_reader
def test_a_forecast_taken_back_to_a_checkpoint_stays_one_forecast_on_the_page(tmp_path):
    """THE BREAKAGE: 12, 3 and 1 km from 12:00 went unstable at 12:35 and went on from 12:30. The frames of 12:45 and 13:00
    were listed as hours 0 and 0.25 of a second forecast that began at 12:45."""
    from netCDF4 import Dataset
    from gpuwm.live_products import LiveProducts
    root = tmp_path / "www"

    def runner(argv):
        pictures(Path(argv[argv.index("--out") + 1]))
        return subprocess.CompletedProcess(argv, 0, "", "")

    for minutes in ((0, 15, 30), (45, 60)):         # before the stop, and after it
        live = LiveProducts(dict(render=tmp_path / "png", render_products="all", publish_root=root), runner=runner,
                            report=lambda row: None, warn=lambda *args, **kwargs: None)
        for minute in minutes:
            valid = CYCLE + timedelta(minutes=minute)
            frame = tmp_path / f"wrfout_d01_{valid:%Y-%m-%d_%H_%M_%S}"
            with Dataset(frame, "w") as history:
                history.SIMULATION_START_DATE = f"{CYCLE:%Y-%m-%d_%H:%M:%S}"
            live.frame_submitted(domain=1, valid_time=valid)
            live.frame_committed(domain=1, valid_time=valid, path=frame)
        live.stop(timeout=30)
    hours = json.loads((root / "manifest.json").read_text())["hours"]
    assert {row["cycle"] for row in hours} == {f"{CYCLE:%Y%m%dT%H%M%SZ}"}
    assert sorted(row["forecast_hour"] for row in hours) == [0, 0.25, 0.5, 0.75, 1]


def test_final_render_takes_all_available_cores_after_stepping(tmp_path, monkeypatch):
    from gpuwm import first_products, live_products
    calls = []
    monkeypatch.setattr(live_products, "_available_cpus", lambda: 16)
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.setattr(first_products, "_run_render", lambda command, **kw: calls.append(kw))
    live = live_products.LiveProducts(dict(render=tmp_path / "png"),
        report=lambda row: None, warn=lambda *a, **k: None)
    live._closed, live._active = True, 1
    live._run_render(["renderer"])
    assert calls[0]["env_overrides"] == {"RUSTWX_LIVE_RENDER_SLOTS": "1", "RUSTWX_RASTER_DEVICE": "cpu", "RUSTWX_LIVE_RENDER_DRAWING": "1",
                                          "RAYON_NUM_THREADS": "16"}
    assert calls[0]["nice"] == 0


def test_submission_fanout_does_not_call_step_log_twice():
    from gpuwm.prepared_single_domain_forecast import _LandingObservers

    class Observer:
        def __init__(self):
            self.calls = []
        def frame_submitted(self, **event):
            self.calls.append(event)
        def output_committed(self, **event):
            pass

    step_log, publisher = Observer(), Observer()
    fan = _LandingObservers(step_log.output_committed, publisher.output_committed,
                            on_submit=step_log.frame_submitted)
    event = dict(domain=1, valid_time=CYCLE)
    fan.frame_submitted(**event)
    assert step_log.calls == publisher.calls == [event]


def test_publish_command_and_root_reach_runner_without_shell_expansion(tmp_path):
    from gpuwm import go_cli, prepared_single_domain_forecast, prepared_domain_tree_forecast
    command = 'local-hook "path with spaces"'
    root = tmp_path / "web root"
    flags = go_cli._early_render_flags(dict(render=tmp_path / "png", publish_root=root, publish_cmd=command), "all")
    for module in (prepared_single_domain_forecast, prepared_domain_tree_forecast):
        args, _ = module.build_parser().parse_known_args([
            "--source", sorted(prepared_single_domain_forecast.SUPPORTED_SOURCES)[0],
            "--prepared-root", str(tmp_path), "--experiment-config", str(tmp_path / "config"),
            "--experiment-config-sha256", "0" * 64, "--wps-namelist", str(tmp_path / "wps"),
            "--io-mode", "history", "--outdir", str(tmp_path / "run"), *flags])
        assert args.publish_root == root
        assert args.publish_cmd == command


def _named(root, slugs, *, day="2026-10-21", hour=3):
    paths = []
    for slug in slugs:
        path = root / "d01-3km" / slug / day / f"arwen_wrf_20261021_00z_f{hour:03d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(slug.encode())
        paths.append(path)
    return paths


def test_the_results_page_reads_its_list_from_disk(tmp_path):
    """THE BREAKAGE: double-clicked, the page said "Loading forecast hours" for ever, because a
    browser refuses to fetch a JSON file from disk.  It runs a script from disk."""

    root, source = tmp_path / "www", tmp_path / "render"
    publisher = LocalPublisher(root, cycle=CYCLE)
    for hour in (1, 2):
        publish(publisher, source, _named(source, PRIORITY_PRODUCTS, hour=hour), hour=hour)
    page = (root / "index.html").read_text(encoding="utf-8")
    assert "fetch(" not in page and "maps.js" in page
    script = (root / "maps.js").read_text(encoding="utf-8")
    assert script.startswith("forecastHours(") and script.endswith(");\n")
    rows = json.loads(script[len("forecastHours("):-3])
    assert [row["hour"] for row in rows] == [1.0, 2.0]
    assert [name for name, _ in rows[0]["maps"]] == list(PRIORITY_PRODUCTS)
    for row in rows:
        for _name, url in row["maps"]:
            assert (root / url).is_file()


def test_a_run_in_an_ordinary_windows_folder_gets_its_page(tmp_path):
    """THE BREAKAGE: 3.1.2, `gpuwm go` in C:\\Users\\Administrator\\Documents\\iowa: 109 maps drawn, the
    page's folder empty. The longest path inside the run folder was 242 characters, and Windows opens none past 259."""
    chain = tmp_path / "forecast-go" / "run-20261230-184948Z_i202405211800Z" / "chain"
    source, root, name = tmp_path / "png", chain / "www", "500mb_absolute_vorticity_height_winds"
    paths = _named(source, [*PRIORITY_PRODUCTS, name, f"storm1/{name}", f"storm1-{name}"])
    inside = lambda path: len(str(path.relative_to(tmp_path)))
    old = root / "20261021T000000Z/f03/d01" / ("0" * 32) / "d01-3km" / name / "2026-10-21" / f"arwen_wrf_20261021_00z_f003_{name}.png"
    assert inside(old) == 242
    row = publish(LocalPublisher(root, cycle=CYCLE), source, paths, complete=True)
    assert [p["name"] for p in row["products"]] == [p.relative_to(source).as_posix() for p in paths]
    urls = [p["url"] for p in row["products"]]
    assert len(set(urls)) == len(paths)                  # storm1/x and storm1-x do not share a file
    for path, url in zip(paths, urls):
        assert (root / url).read_bytes() == path.read_bytes()
    page = (root / row["index"]).read_text(encoding="utf-8")
    assert all(f'href="{Path(url).name}"' in page for url in urls)
    assert max(inside(p) for p in root.rglob("*")) < 150
    # A start folder that alone brings the old path to 242 characters and more, and one past every limit.
    from gpuwm.filesystem_paths import io_path
    deep = tmp_path.joinpath(*["a folder of forty characters, more or less"] * 6, "www")
    row = publish(LocalPublisher(deep, cycle=CYCLE), source, paths, complete=True)
    assert all((io_path(deep) / p["url"]).is_file() for p in row["products"])
    from gpuwm.product_publish import results_page
    assert results_page(deep) == deep / "index.html"


def test_hours_published_by_an_older_version_stay_on_the_page(tmp_path):
    """A run folder of 3.1.2 carried on by this version: its hours keep the paths they were published under."""
    root, source = tmp_path / "www", tmp_path / "render"
    paths = _named(source, PRIORITY_PRODUCTS)
    publish(LocalPublisher(root, cycle=CYCLE), source, paths, hour=1)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    generation = f"20261021T000000Z/f01/d01/{'a' * 32}"
    for product in manifest["hours"][0]["products"]:
        new, product["url"] = root / product["url"], f"{generation}/{product['name']}"
        (root / product["url"]).parent.mkdir(parents=True)
        new.rename(root / product["url"])
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    publish(LocalPublisher(root, cycle=CYCLE), source, paths, hour=2)
    script = (root / "maps.js").read_text(encoding="utf-8")
    rows = json.loads(script[len("forecastHours("):-3])
    assert [row["hour"] for row in rows] == [1.0, 2.0]
    assert all(url.startswith(generation) for _name, url in rows[0]["maps"])
    assert all((root / url).is_file() for row in rows for _name, url in row["maps"])


def test_a_storm_keeps_its_own_maps_apart():
    from gpuwm.product_publish import _product_key

    assert _product_key("d02-1km/storm1/2m_temperature/2026-10-21/a.png") == "storm1/2m_temperature"
    assert _product_key("d02-1km/500mb_height_winds/20261021/a.png") == "500mb_height_winds"


def test_the_page_in_a_browser_opened_from_disk(tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    root, source = tmp_path / "www", tmp_path / "render"
    publisher = LocalPublisher(root, cycle=CYCLE)
    for hour in (1, 2, 3):
        slugs = [s for s in PRIORITY_PRODUCTS if hour != 2 or s != "qpf_1h"]
        publish(publisher, source, _named(source, slugs, hour=hour), hour=hour)
    with playwright.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as error:  # noqa: BLE001 - no browser on this computer
            pytest.skip(f"no browser: {str(error).splitlines()[0]}")
        tab = browser.new_page()
        tab.goto((root / "index.html").as_uri())
        playwright.expect(tab.locator("#when")).to_have_text("hour 3, 2026-10-21 03:00 UTC")
        assert "f03" in tab.locator("#picture").get_attribute("src")
        assert "composite_reflectivity" in tab.locator("#picture").get_attribute("src")
        tab.locator("#map").select_option("qpf_1h")
        tab.locator("#back").click()
        playwright.expect(tab.locator("#missing")).to_be_visible()
        tab.locator("#back").click()
        playwright.expect(tab.locator("#picture")).to_have_attribute(
            "src", __import__("re").compile("f01.*qpf_1h"))
        browser.close()


def test_the_run_ends_with_the_pages_path(tmp_path):
    from gpuwm import go_cli

    assert go_cli.results_page_line(None, tmp_path / "www") is None
    source = tmp_path / "render"
    publish(LocalPublisher(tmp_path / "www", cycle=CYCLE), source, _named(source, PRIORITY_PRODUCTS))
    line = go_cli.results_page_line(None, tmp_path / "www")
    assert line == f"go: open this page in a browser to see the maps: {tmp_path / 'www' / 'index.html'}"
