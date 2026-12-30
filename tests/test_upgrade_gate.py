"""The gate that upgrades an earlier release with the user's own command (tools/release/upgrade_gate.py)."""
from __future__ import annotations

import importlib.util
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("upgrade_gate", ROOT / "tools/release/upgrade_gate.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def _release(folder: Path, version: str, native: str) -> Path:
    folder.mkdir()
    for name in ("gpuwm", "gpuwm_kernels", "gpuwm_kernels_startup"):
        (folder / f"{name}-{version}-py3-none-any.whl").touch()
    for system in ("any", "win_amd64", "manylinux_2_28_x86_64"):
        (folder / f"gpuwm_native-{native}-py3-none-{system}.whl").touch()
    return folder


def test_an_upgrade_that_keeps_the_old_native_package_is_red(tmp_path, monkeypatch):
    """THE BREAKAGE (3.1.4 before its release): pip install -U over 3.1.2 kept gpuwm-native 3.1.2."""
    words = []

    def run(command, log, **options):
        words.append(([str(word) for word in command], options["env"].get("PIP_FIND_LINKS")))
        return 0

    new = _release(tmp_path / "new", "3.1.4", "3.1.4")
    have = {**gate.versions(new), "gpuwm-data": "3.0.19"}
    args = SimpleNamespace(new=new, extra="gpu")
    monkeypatch.setattr(gate, "run", run)
    monkeypatch.setattr(gate, "installed", lambda python, env: have)
    assert gate.upgrade(args, tmp_path, {}) == []
    assert words[0] == ([str(tmp_path / "env/bin/pip"), "install", "-U", "gpuwm[gpu]"], str(new)), "the words a user types"
    have["gpuwm-native"] = "3.1.2"
    assert gate.upgrade(args, tmp_path, {}) == ["after pip install -U, gpuwm-native is 3.1.2 and the release has 3.1.4"]


def test_a_folder_of_wheels_is_one_release(tmp_path):
    assert gate.versions(_release(tmp_path / "a", "3.1.3", "3.1.2")) == {
        "gpuwm": "3.1.3", "gpuwm-kernels": "3.1.3", "gpuwm-kernels-startup": "3.1.3", "gpuwm-native": "3.1.2"}
    (tmp_path / "a/gpuwm_native-3.1.4-py3-none-any.whl").touch()
    with pytest.raises(SystemExit, match="one version of gpuwm-native"):
        gate.versions(tmp_path / "a")


def test_every_door_of_the_order_starts(tmp_path):
    args = SimpleNamespace(data_dir="d", geog_root="g", seconds=900, point="1,2")
    for name in ("before/run-1/prepared", "before-nest/run-1/prepared", "before-storm/run-1/prepared", "before-wrfinput", "before-met-em", "before-tiles"):
        (tmp_path / name).mkdir(parents=True)
    for name in (*gate.WRF_DOORS, "tiles"):
        (tmp_path / f"before-{name}/gpuwmrst_d01_x.npz").touch()
    rows = list(gate.doors(args, tmp_path))
    doors = {row.name: row.words for row in rows}
    assert list(doors) == ["resume", "old start", "resume-nest", "old start-nest", "resume-storm", "old start-storm", "go", "wrfinput on",
                           "met-em on", "whole to tiles", "tiles to whole", "earlier end", "wrfinput", "met-em", "downscale",
                           "downscale on", "follow on"]
    goes_on = {row.name: row.begun for row in rows if row.begun}
    assert list(goes_on) == ["resume", "resume-nest", "resume-storm", "wrfinput on", "met-em on", "whole to tiles", "tiles to whole",
                             "earlier end", "downscale on", "follow on"]
    assert goes_on["tiles to whole"] == tmp_path / "before-tiles" and doors["tiles to whole"][-5:-4] == ["off"]
    assert doors["earlier end"][doors["earlier end"].index("--run-seconds") + 1] == "1800"
    assert "--carry-on" in doors["follow on"] and doors["downscale on"][-4:-2] == ["--restart", "latest"]
    assert len({str(words[-1]) for words in doors.values()}) == len(doors)
    (tmp_path / "go/run-2").mkdir(parents=True)
    assert next(row for row in gate.doors(args, tmp_path) if row.name == "downscale").words[1] == tmp_path / "go/run-2"
    assert all(words[-2] in ("--outdir", "--out") for words in doors.values())
    assert doors["old start"][doors["old start"].index("--prepared-root") + 1] == tmp_path / "before/run-1/prepared"
    nest = doors["old start-nest"]      # a tree of domains is prepared and read again by roads of its own
    assert nest[1] == "case-nest.toml" and nest[nest.index("--prepared-root") + 1] == tmp_path / "before-nest/run-1/prepared"
    assert doors["resume-nest"][1:] == ["case-nest.toml", "--outdir", tmp_path / "before-nest/run-1"]
    for door in gate.WRF_DOORS:         # THE BREAKAGE: run --wrfinput --restart refused every checkpoint of 3.1.2
        assert doors[f"{door} on"][doors[f"{door} on"].index("--restart") + 1] == tmp_path / f"before-{door}/gpuwmrst_d01_x.npz"
        assert "--restart" not in doors[door]


def test_a_run_that_goes_on_with_a_new_default_is_red():
    """THE BREAKAGE (3.1.4 before its release): a run of 3.1.2 went on under WRF 4.8.1's column mass at its edges."""
    first = {"d01": {"mp_physics": 8, "run_seconds": 3600.0}, "d02": {"mp_physics": 8, "ntu_version": "wrf_480"}}
    assert gate.moved(first, {"d01": {"mp_physics": 8, "run_seconds": 1800.0, "mu_relax_version": "wrf_480"}, "d02": first["d02"]}) == []
    assert gate.moved(first, {"d01": {**first["d01"], "mu_relax_version": "wrf_481"}, "d02": {"mp_physics": 8, "ntu_version": "wrf_481"}}) == [
        "d01 began with mu_relax_version = wrf_480 and goes on with wrf_481", "d02 began with ntu_version = wrf_480 and goes on with wrf_481"]
    assert gate.moved(first, {"d01": first["d01"]}) == ["d02 wrote no checkpoint after it went on"]
    adaptive = {"use_adaptive_time_step": True, "dt": 25.09, "max_time_step": 33}      # its dt is the step of the moment
    assert gate.moved({"d01": adaptive}, {"d01": {**adaptive, "dt": 21.0}}) == []
    assert gate.moved({"d01": adaptive}, {"d01": {**adaptive, "max_time_step": 30}}) == ["d01 began with max_time_step = 33 and goes on with 30"]
    assert gate.moved({"d01": {"dt": 18.0}}, {"d01": {"dt": 15.0}}) == ["d01 began with dt = 18.0 and goes on with 15.0"]


def test_the_wrf_case_gets_checkpoints_and_the_environment_nothing_of_ours(tmp_path):
    source = tmp_path / "case"
    source.mkdir()
    (source / "wrfinput_d01").touch()
    (source / "namelist.input").write_text("&time_control\n run_hours = 1,\n restart_interval_s = 3600,\n restart = .false.,\n/\n", encoding="utf-8")
    gate.with_checkpoints(source, tmp_path / "copy", 900)
    text = (tmp_path / "copy/namelist.input").read_text(encoding="utf-8")
    assert "restart_interval_s = 900," in text and "3600" not in text and "restart = .false.," in text
    assert (tmp_path / "copy/wrfinput_d01").is_symlink()
    ours = {"GPUWM_SNOW_ANALYSIS": "off", "GPUWM_VERIFY_VISUALS": "0", "LANG": "C"}
    assert set(gate.clean(ours, tmp_path, tmp_path)) == {"LANG", "HOME", "PATH"}


@pytest.mark.skipif(sys.platform == "win32", reason="process groups")
def test_a_shared_card_is_free_between_two_forecasts(tmp_path):
    """Breakage (30 Dec 2026): a loop held the lock of a shared card around all its programs, and four jobs waited."""
    import fcntl
    lock = tmp_path / "card.lock"
    with lock.open("w") as other:
        with gate.card(lock), pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with gate.card(None):
        pass


def test_the_old_run_is_stopped_at_its_first_checkpoint(tmp_path):
    folder = tmp_path / "before"
    folder.mkdir()
    code = "import pathlib, sys, time; pathlib.Path(sys.argv[1], 'gpuwmrst_d01_x.npz').touch(); time.sleep(60)"
    reached = lambda: gate.checkpoint(folder) is not None  # noqa: E731
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)       # as in a gate that a script started in the background
    try:
        assert gate.start_and_stop([sys.executable, "-c", code, folder], tmp_path / "log", reached, 30) == ""
    finally:
        signal.signal(signal.SIGINT, before)
    assert "KeyboardInterrupt" in (tmp_path / "log").read_text(encoding="utf-8")
    (folder / "gpuwmrst_d01_x.npz").unlink()
    assert "first checkpoint" in gate.start_and_stop([sys.executable, "-c", "print('stopped early')"], tmp_path / "log", reached, 30)
    deaf = code.replace("import pathlib", "import signal; signal.signal(signal.SIGINT, signal.SIG_IGN); import pathlib").replace("60", "3")
    assert "went on to its end after Ctrl-C" in gate.start_and_stop([sys.executable, "-c", deaf, folder], tmp_path / "log", reached, 30)
    (folder / "gpuwmrst_d01_x.npz").unlink()
    gone = "import pathlib, sys, time\np = pathlib.Path(sys.argv[1], 'gpuwmrst_d01_x.npz'); p.touch()\ntry:\n    time.sleep(60)\nfinally:\n    p.unlink()"
    assert gate.start_and_stop([sys.executable, "-c", gone, folder], tmp_path / "log", lambda: any(folder.iterdir()), 30) == ""


def test_a_place_counts_once_its_domain_runs(tmp_path):
    for name in ("s00", "s00-parent", "s01-parent", "s01"):
        (tmp_path / "segments" / name).mkdir(parents=True)
    for name in ("s00", "s00-parent", "s01-parent"):
        (tmp_path / "segments" / name / "wrfout_d02_2025-07-29_18_00_00").touch()
    assert gate.places(tmp_path) == 1
    (tmp_path / "segments/s01/wrfout_d02_2025-07-29_18_15_00").touch()
    assert gate.places(tmp_path) == 2
