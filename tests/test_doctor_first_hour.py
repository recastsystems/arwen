"""The health check a new user meets: what it opens with, what fails it and what does not.

Each test names the 3.0.19 breakage it holds shut.
"""
from __future__ import annotations

import json
from pathlib import Path
import platform

import pytest

from gpuwm import cards, doctor


@pytest.fixture(autouse=True)
def _own_card_allowed(monkeypatch):
    monkeypatch.delenv("GPUWM_NO_LOCAL_GPU", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def _row(name, status="verified", **kwargs):
    return doctor.Check(name, status, "detail", **kwargs)


# --- the first lines -----------------------------------------------------------------------------

def test_a_good_install_opens_with_ready_and_folds_what_nobody_needs():
    # 3.0.19: 65 MISSING lines and exit 1 on a good fresh install.
    checks = [_row("python", brief="3.12"), _row("CUDA kernel headers", brief="kernels compile and run")]
    checks += [_row(f"tool {n}", "info", group=doctor._GROUP_ON_DEMAND, action=f"fetch {n}") for n in range(40)]
    checks += [_row(f"route {n}", brief="x") for n in range(75)]
    checks += [_row("pip extra [render]", "missing", blocking=False, severity=doctor.SEVERITY_DEGRADED,
                    action="pip install 'gpuwm[render]'"),
               _row("ocean climatology", "missing", blocking=False, severity=doctor.SEVERITY_OPT_IN, action="a")]
    brief = doctor.format_brief(checks)
    assert brief.startswith("gpuwm doctor: READY: ") and brief.splitlines()[1].startswith("  next: gpuwm ")
    assert "MISSING" not in brief and len(brief.splitlines()) < 12
    assert "40 programs that download themselves" in brief
    assert "optional, not installed" in brief and "[render]" in brief and "ocean climatology" in brief
    assert doctor.blocking_gaps(checks) == []


def test_the_long_report_calls_an_optional_piece_optional_and_a_named_empty_place_missing():
    # ``--explain`` listed 62 optional programs as MISSING under a report that said READY; and a path the reader had
    # set himself, with nothing there, was counted among the optional pieces in the short one.
    piece = _row("rw_ocean", "missing", blocking=False, severity=doctor.SEVERITY_UNREACHABLE, remedy="gpuwm fetch-bridges",
                 action="gpuwm fetch-bridges")
    full = doctor.format_report([piece])
    assert "  optional rw_ocean: detail" in full and "remedy: gpuwm fetch-bridges" in full and "MISSING" not in full
    named = _row("rw_asos", "missing", blocking=False, severity=doctor.SEVERITY_UNREACHABLE,
                 action="unset GPUWM_RW_ASOS, or point it at a real build", brief="GPUWM_RW_ASOS names a missing file")
    assert "  MISSING rw_asos" in doctor.format_report([named]) and "  MISSING rw_asos" in doctor.format_brief([named])
    assert doctor.blocking_gaps([piece, named]) == []


def test_not_ready_opens_with_the_first_repair_and_prints_the_problem_first():
    checks = [_row("python", brief="3.12"),
              _row("cupy (GPU runtime)", "missing", brief="not installed", action="pip install 'gpuwm[gpu-cu13]'",
                   severity=doctor.SEVERITY_UNREACHABLE)]
    lines = doctor.format_brief(checks, "gpuwm 3.0.20 (installed wheel)").splitlines()
    assert lines[0] == "gpuwm doctor: NOT READY: 1 problem stops a forecast on this machine"
    assert lines[1] == "  next: pip install 'gpuwm[gpu-cu13]'"
    assert "gpuwm 3.0.20" in lines[2] and lines[3].startswith("  MISSING cupy (GPU runtime)")


# --- the card ------------------------------------------------------------------------------------

def _cupy_answers(monkeypatch, **probe):
    monkeypatch.setattr(doctor, "_import_probe", lambda module, distribution=None: (True, "14.3.0"))
    monkeypatch.setattr(doctor, "_installed_cupy_wheels", lambda: [("cupy-cuda13x", 13)])
    monkeypatch.setattr(doctor, "_cublas_pairing_probe", lambda: probe)


def test_no_usable_card_fails_unless_the_machine_is_declared_without_one(monkeypatch):
    # 3.0.19: a machine whose driver was missing passed.
    _cupy_answers(monkeypatch, devices=0, device_error="cudaErrorNoDevice: no CUDA-capable device is detected")
    check = doctor._cupy_check()
    assert check.status == "missing" and doctor.blocking_gaps([check]) == [check]
    assert check.action.startswith("nvidia-smi")
    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")
    assert doctor.blocking_gaps([doctor._cupy_check()]) == []
    assert doctor.verdict([doctor._cupy_check()])[0].startswith("gpuwm doctor: READY to prepare")


def test_a_driver_too_old_for_the_wheel_is_not_a_missing_card(monkeypatch):
    # 3.1.3: cupy-cuda13x on a CUDA 12 driver read "no NVIDIA card", and the next step was to install the driver.
    refused = "CUDARuntimeError: cudaErrorInsufficientDriver: CUDA driver version is insufficient for CUDA runtime version"
    _cupy_answers(monkeypatch, wheel_runtime=13050, driver=12080, devices=0, device_error=refused)
    check = doctor._cupy_check()
    assert doctor.blocking_gaps([check]) == [check]
    assert check.action == "pip uninstall -y cupy-cuda13x  # then: pip install 'gpuwm[gpu-cu12]'"
    assert "CUDA 12.8" in check.brief and "no NVIDIA card" not in check.detail + check.brief
    _cupy_answers(monkeypatch, wheel_runtime=13050, driver=11040, devices=0, device_error=refused)
    check = doctor._cupy_check()
    assert check.action.startswith("update the NVIDIA driver to 525") and "pip install" not in check.remedy
    # The same driver with no CuPy yet: neither extra runs on it.
    assert doctor._gpu_extra_hint(11)[1] == check.action


def test_a_card_hidden_by_the_environment_is_not_a_missing_driver(monkeypatch):
    # 3.1.3: CUDA_VISIBLE_DEVICES=1 on a one-card machine was answered with "install the NVIDIA driver".
    monkeypatch.setattr(doctor.bridges, "WINDOWS_SHELL", False)
    monkeypatch.setattr(cards, "installed_cards", lambda: (cards.Card("RTX 4090", "sm_89", 24 << 30),))
    _cupy_answers(monkeypatch, driver=13000, devices=0, device_error="cudaErrorNoDevice: no CUDA-capable device")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    check = doctor._cupy_check()
    assert doctor.blocking_gaps([check]) == [check] and check.action == "unset CUDA_VISIBLE_DEVICES"
    assert "'1'" in check.brief and "RTX 4090" in check.detail
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert doctor._cupy_check().action.startswith("nvidia-smi")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert doctor._cupy_check().action.startswith("nvidia-smi")


def test_a_card_older_than_turing_is_sent_to_cuda_12(monkeypatch):
    # 3.1.3: a V100 with driver 580 (CUDA 13) was told to install gpu-cu13, whose compiler builds nothing for it.
    v100, ada = cards.Card("Tesla V100-SXM2-16GB", "sm_70", 16 << 30), cards.Card("RTX 4090", "sm_89", 24 << 30)
    monkeypatch.setattr(cards, "installed_cards", lambda: (v100,))
    monkeypatch.setattr(doctor, "_driver_cuda_major", lambda: 13)
    remedy, action = doctor._gpu_extra_hint(13)
    assert action == "pip install 'gpuwm[gpu-cu12]'" and "V100" in remedy and "gpu-cu13" not in remedy
    _cupy_answers(monkeypatch, wheel_runtime=13050, driver=13000, devices=1, cublas="ok")
    check = doctor._cupy_check()
    assert doctor.blocking_gaps([check]) == [check]
    assert check.action == "pip uninstall -y cupy-cuda13x  # then: pip install 'gpuwm[gpu-cu12]'"
    assert "gpu-cu12" in doctor._driver_fit(13, 13)
    # One newer card beside it runs on CUDA 13.
    monkeypatch.setattr(cards, "installed_cards", lambda: (v100, ada))
    assert doctor._gpu_extra_hint(13)[1] == "pip install 'gpuwm[gpu-cu13]'"
    assert doctor._cupy_check().status == "verified"


def test_a_missing_card_in_wsl_asks_for_the_driver_in_windows(monkeypatch):
    # In WSL the driver is Windows' own; one installed in the Linux inside it hides the card.
    _cupy_answers(monkeypatch, devices=0, device_error="cudaErrorNoDevice: no CUDA-capable device is detected")
    monkeypatch.setattr(doctor.sys, "platform", "linux")
    monkeypatch.setattr(platform, "release", lambda: "5.15.167.4-microsoft-standard-WSL2")
    check = doctor._cupy_check()
    assert "install the NVIDIA driver in Windows, not in this Linux" in check.action
    assert "wsl --shutdown" in check.remedy
    monkeypatch.setattr(platform, "release", lambda: "6.8.0-45-generic")
    check = doctor._cupy_check()
    assert "Windows" not in check.action + check.remedy


def test_a_card_check_that_did_not_finish_is_not_a_missing_card(monkeypatch):
    _cupy_answers(monkeypatch, probe="did not run: timed out")
    check = doctor._cupy_check()
    assert check.status == "untested" and doctor.blocking_gaps([check]) == []


def test_each_card_is_named_with_its_memory_family_and_driver(monkeypatch):
    gib = 2 ** 30
    monkeypatch.setattr(cards, "installed_cards", lambda: (
        cards.Card("Card A", "sm_86", 10 * gib, 9 * gib), cards.Card("Card B", "sm_89", 4 * gib, 4 * gib),
        cards.Card("Card C", "sm_120", 32 * gib, 3 * gib)))
    monkeypatch.setattr(cards, "driver_version", lambda: "580.95")
    first, small, busy = doctor._card_checks()
    assert first.name == "card 0" and first.status == "verified"
    assert first.brief == "Card A, 10 GiB (9.0 free), sm_86, driver 580.95"
    assert small.status == "info" and "only small domains" in small.brief
    assert busy.status == "info" and "in use by other programs" in busy.brief


def test_a_card_without_ready_made_kernels_is_told_the_wait(monkeypatch):
    # 3.0.19: cards of compute capability 7.5, 8.0 and 8.6 compiled every kernel in the first forecast and nothing said so.
    images = [{"card": "sm_75", "state": "none", "bytes": 0}, {"card": "sm_120", "state": "fetch", "bytes": 82_000_000}]
    row = doctor._ready_made_kernels_check({"identity": {"nvrtc_package": "n"}, "images": images})
    assert row.status == "info" and "none for sm_75" in row.brief and doctor.COLD_KERNEL_WAIT in row.brief
    assert "fetches 82 MB once" in row.brief
    row = doctor._ready_made_kernels_check({"images": [{"card": "sm_120", "state": "here", "bytes": 1}]})
    assert row.status == "verified" and row.brief == "on this machine"
    assert doctor._ready_made_kernels_check({"cupy": "not installed"}) is None


def test_no_probe_downloads_kernels(monkeypatch):
    # 3.0.19: the report says it uses no network and fetched an 85 MB kernel file in its probes.
    seen = []

    def run(command, **options):
        seen.append(options["env"])
        raise OSError("not run")
    monkeypatch.setattr(doctor.subprocess, "run", run)
    monkeypatch.setattr(doctor, "find_spec", lambda name: object())
    doctor._json_probe("pass")
    doctor._nvrtc_header_probe()
    doctor._nvrtc_header_probe(reuse_bound=True)
    assert len(seen) == 3 and all(env["GPUWM_KERNEL_IMAGES_FETCH"] == "0" for env in seen)


# --- the packages --------------------------------------------------------------------------------

def _versions(monkeypatch, installed):
    def version(name):
        if name not in installed:
            raise doctor.importlib.metadata.PackageNotFoundError(name)
        return installed[name]
    monkeypatch.setattr(doctor.importlib.metadata, "version", version)


def _need(*texts):
    return tuple(doctor._parse_requirement(text) for text in texts)


def test_a_package_outside_its_declared_range_fails_with_one_command(monkeypatch):
    # 3.0.19: numpy 1.26, a companion of another release and CuPy 13 all read ok.
    base = _need("numpy>=2.0", "gpuwm-kernels==3.0.20", "psutil>=5.9")
    extras = {"gpu-cu13": _need("cupy-cuda13x[ctk]>=14.0; extra == 'gpu-cu13'"),
              "gpu-cu12": _need("cupy-cuda12x[ctk]>=14.0; extra == 'gpu-cu12'"),
              "torch": _need("torch>=2.11; extra == 'torch'", "nvidia-nvjitlink<13.3; extra == 'torch'")}
    _versions(monkeypatch, {"numpy": "1.26.4", "gpuwm-kernels": "3.0.19", "psutil": "7.0", "cupy-cuda13x": "13.6.0",
                            "nvidia-nvjitlink": "13.4.92"})
    check = doctor._package_versions_check(base, extras)
    assert check.status == "missing" and doctor.blocking_gaps([check]) == [check]
    assert check.action == "pip install 'cupy-cuda13x[ctk]>=14.0' 'gpuwm-kernels==3.0.20' 'numpy>=2.0'"
    # The torch extra is not installed here, so its narrower nvJitLink range does not count against the machine.
    assert "nvjitlink" not in check.detail
    _versions(monkeypatch, {"numpy": "2.3.1", "gpuwm-kernels": "3.0.20", "psutil": "7.0", "cupy-cuda13x": "14.3.0"})
    assert doctor._package_versions_check(base, extras).status == "verified"


def test_an_optional_package_never_fails_the_check(monkeypatch):
    # 3.0.19: the smaller GPU extra ended in a failed health check for want of the drawing package.
    monkeypatch.setattr(doctor, "_package_evidence", lambda requirement, probe: ("absent", requirement.specifier, "no"))
    check = doctor._extra_check("render", _need("wrf-rust<0.3,>=0.2.52; extra == 'render'"), {})
    assert check.status == "missing" and not check.blocking and doctor.blocking_gaps([check]) == []
    assert "gates on the wrf package" not in check.detail


def test_the_repair_command_fits_the_install(monkeypatch, tmp_path):
    # 3.0.19: every repair said `pip install -e .`, which fails outside a checkout.
    monkeypatch.setattr(doctor.importlib.metadata, "version", lambda name: "3.0.20")
    monkeypatch.setattr(doctor, "__file__", str(tmp_path / "site-packages" / "gpuwm" / "doctor.py"))
    assert doctor._reinstall_hint().splitlines()[0] == "pip install --force-reinstall --no-deps 'gpuwm==3.0.20'"
    (tmp_path / "site-packages" / "pyproject.toml").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "site-packages" / "pyproject.toml").write_text("")
    assert doctor._reinstall_hint().splitlines()[0] == "pip install -e ."


# --- the data ------------------------------------------------------------------------------------

def test_both_data_settings_judge_the_folder_a_forecast_reads(monkeypatch, tmp_path):
    # 3.0.19: with both set, the report judged $GPUWM_CASE_DATA_ROOT/WPS_GEOG and the forecast read the other.
    (tmp_path / "case").mkdir()
    monkeypatch.setenv("GPUWM_CASE_DATA_ROOT", str(tmp_path / "case"))
    monkeypatch.setenv("GPUWM_WPS_GEOG", str(tmp_path / "geog"))
    row = next(check for check in doctor._case_data_root_check() if check.name == "WPS_GEOG")
    assert str(tmp_path / "geog") in row.detail and str(tmp_path / "case") not in row.detail


def test_a_tree_of_index_files_without_tiles_is_named(monkeypatch, tmp_path):
    # 3.0.19: every index file in place and no tiles read `ok`, and the forecast stopped in its static fields.
    from gpuwm import geog_assets
    for name in geog_assets.WRF_DEFAULT_GEOG_DIRS:
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "index").write_text("type=continuous\n")
    row = next(check for check in doctor._geog_tree_checks(tmp_path) if check.name == "WPS_GEOG")
    assert row.status == "missing" and doctor.blocking_gaps([row]) == [row]
    assert "topo_gmted2010_30s (0 of 1,885 MB)" in row.brief
    # A person's own folders are never touched, so the way round them is named; a tree of ours is loaded again.
    assert row.action == "gpuwm fetch-geog --root NEW_FOLDER" and "--tiles" in row.remedy
    with monkeypatch.context() as ours:
        ours.setattr(geog_assets, "is_users_own", lambda root, name: False)
        row = next(check for check in doctor._geog_tree_checks(tmp_path) if check.name == "WPS_GEOG")
        assert row.status == "missing" and row.action == "gpuwm fetch-geog"
    monkeypatch.setattr(geog_assets, "dataset_corpus", lambda root, name: (9, geog_assets.archive_for(name).extracted_bytes))
    row = next(check for check in doctor._geog_tree_checks(tmp_path) if check.name == "WPS_GEOG")
    assert row.status == "verified"


def test_the_downloads_ahead_are_one_total_and_the_disk_is_judged_by_it(monkeypatch, tmp_path):
    # 3.0.19: the 225 MB aerosol file of runs finer than 4 km was not mentioned, nor any total, nor the disk.
    import shutil
    import types
    from gpuwm.ingest import wif_dataset
    monkeypatch.delenv("GPUWM_CASE_DATA_ROOT", raising=False)
    monkeypatch.setenv("GPUWM_WPS_GEOG", str(tmp_path / "geog"))
    monkeypatch.setattr(wif_dataset, "wif_dataset_is_staged", lambda *a, **k: False)
    rows = {check.name: check for check in doctor._first_run_downloads_checks()}
    aerosol = rows["aerosol climatology (grids finer than 4 km)"]
    assert aerosol.action == "gpuwm fetch-tables --wif" and f"{wif_dataset.WIF_DATASET_BYTES / 1e6:.0f} MB" in aerosol.brief
    assert "GB in all" in rows["still to download"].brief and "land and terrain data" in rows["still to download"].detail
    monkeypatch.setattr(shutil, "disk_usage", lambda path: types.SimpleNamespace(free=1e8))
    rows = {check.name: check for check in doctor._first_run_downloads_checks()}
    assert rows["free disk"].status == "missing" and "0 GB free" in rows["free disk"].brief
    assert doctor.blocking_gaps([rows["free disk"]])


def test_a_folder_the_first_run_downloads_into_and_cannot_write_is_a_problem(monkeypatch, tmp_path):
    # 3.1.3: with a read-only home every line said the data comes at the first run, which then stopped there.
    import os
    from gpuwm.ingest import wif_dataset
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for name in ("GPUWM_CASE_DATA_ROOT", "GPUWM_WPS_GEOG", "XDG_DATA_HOME", "GPUWM_WIF_DATA_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(wif_dataset, "wif_dataset_is_staged", lambda *a, **k: False)
    assert not [check for check in doctor._first_run_downloads_checks() if check.name.startswith("folder for")]
    home.chmod(0o555)
    if os.name == "nt" or os.access(home, os.W_OK):
        pytest.skip("this account writes every folder")
    rows = {check.name: check for check in doctor._first_run_downloads_checks()}
    land = rows["folder for the land and terrain data"]
    assert land.status == "missing" and doctor.blocking_gaps([land])
    assert "GPUWM_WPS_GEOG=DIR" in land.action and f"cannot write in {home}" in land.brief
    aerosol = rows["folder for the aerosol climatology"]
    assert aerosol.status == "info" and "HOME=DIR" in aerosol.action and not doctor.blocking_gaps([aerosol])
    # A folder the user named is moved by the setting that named it, not by the home.
    monkeypatch.setenv("GPUWM_WIF_DATA_ROOT", str(home / "shared"))
    rows = {check.name: check for check in doctor._first_run_downloads_checks()}
    assert "GPUWM_WIF_DATA_ROOT=DIR" in rows["folder for the aerosol climatology"].action


def test_programs_that_download_themselves_are_not_gaps(monkeypatch):
    monkeypatch.setattr(doctor.bridges, "on_demand_fetch_offered", lambda *a, **k: True)
    row = doctor._on_demand_row("sounding window renderer (rw_soundings)", "rw_soundings", "gpuwm soundings")
    assert row.status == "info" and row.group == doctor._GROUP_ON_DEMAND and row.severity is None


def test_run_plan_is_not_ready_before_the_next_step(monkeypatch):
    # The report exits 0 with a step left; a program that asks whether a forecast can start still hears no.
    from gpuwm import capabilities, runplan
    step = _row("WPS_GEOG", "missing", blocking=False, severity=doctor.SEVERITY_NEXT_STEP, action="gpuwm fetch-geog")
    monkeypatch.setattr(doctor, "collect_checks", lambda: [step])
    monkeypatch.setattr(capabilities, "unmet_run_requirements", lambda: [])
    source = Path(runplan.__file__).read_text(encoding="utf-8")
    assert "not next_steps(checks)" in source
    assert json.dumps([step.__dict__])


def test_the_short_report_names_the_data_sources_that_cannot_start_a_forecast():
    # Breakage: "info route (28)" and "ok route (75)" were the only words; only --explain said that RTMA, URMA,
    # NBM, REFS and the rest of the 28 have no route to a forecast.
    route = doctor._GROUP_ROUTE
    checks = [_row("python", brief="3.12"),
              _row("gfs route decoder", group=route), _row("gfs route fetch transport", group=route),
              _row("rap route", group=route), _row("rrfs route", group=route),
              _row("geos-fp route", "info", group=route, brief="mapped engine unresolved; see the engine line")]
    checks += [_row(f"{name} route", "info", group=route, brief=doctor._NO_ROUTE_BRIEF, blocking=False)
               for name in ("rtma", "urma", "nbm", "refs", "era5-land")]
    brief = doctor.format_brief(checks)
    line = next(text for text in brief.splitlines() if "data sources:" in text)
    assert "3 start a forecast here (gfs, rap, rrfs)" in line, line
    assert "5 cannot start one in this release: rtma, urma, nbm, refs, era5-land" in line, line
    assert "1 wait on the mapped engine" in line and "geos-fp" not in line, line
    assert "route (" not in brief, brief
