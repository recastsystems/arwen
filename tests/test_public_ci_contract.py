"""The public CI's jobs hold on the tree the release publishes.

ci failed on the public repository for 2.7.6, 2.7.7 and 2.8.0 (run
36518598383 at 2.8.0) while publish succeeded on all three.  Each test here
names the job and the breakage it keeps out:

* syntax: five vendored scripts needed Python 3.12 and the job ran the 3.11
  floor the package declares;
* cpu: three card-test modules imported cupy through a sibling test module,
  so collection ended with three errors and nothing ran;
* oracles: on Windows every listed deck path kept a carriage return through
  bash, so pytest found no file and no oracle ran;
* publish (tests/test_publish_workflow_state_machine.py): nothing read ci.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.battery import python_floor, run_must_run_gates, run_stage1, stage1_select  # noqa: E402

#: The modules that reached cupy only through a sibling test module.
SIBLING_CARD_MODULES = ("tests/test_noahmp_cold_start_device.py",
                        "tests/test_noahmp_device_wiring.py")


@pytest.fixture(scope="module")
def ci():
    return yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))


def _runs(job) -> str:
    return "\n".join(step.get("run", "") for step in job["steps"])


# --- syntax -----------------------------------------------------------------

def test_the_syntax_job_installs_the_python_the_package_declares(ci):
    steps = ci["jobs"]["syntax"]["steps"]
    floor = [step for step in steps if step.get("id") == "floor"]
    assert len(floor) == 1 and "tools/battery/python_floor.py" in floor[0]["run"]
    setup = [step for step in steps if step.get("uses", "").startswith("actions/setup-python@")]
    assert [step["with"]["python-version"] for step in setup] == ["${{ steps.floor.outputs.version }}"]
    assert steps.index(floor[0]) < steps.index(setup[0])
    compile_line = _runs(ci["jobs"]["syntax"]).split("compileall", 1)[1].split()
    assert set(python_floor.SYNTAX_JOB_ROOTS) <= set(compile_line), compile_line
    assert python_floor.declared_floor(ROOT) == python_floor.declared_floor(ROOT / "gpuwm-data")


def test_every_file_the_syntax_job_compiles_parses_under_the_declared_floor():
    floor = python_floor.declared_floor(ROOT)
    problems = []
    for path in python_floor.syntax_job_files(ROOT):
        raw = path.read_bytes()
        try:
            source = raw.decode("utf-8")
        except UnicodeDecodeError:
            source = raw.decode("latin-1")
        problems += python_floor.newer_syntax(source, floor, path.relative_to(ROOT).as_posix())
    assert not problems, (
        f"Python {floor[0]}.{floor[1]} (requires-python) cannot read these; the public CI's "
        "syntax job compiles them under it. A vendored crate's script re-vendored from "
        "upstream brings its own syntax back (libc's etc/libc-util.py did):\n" + "\n".join(problems))


@pytest.mark.parametrize("source, newer", [
    ('print(f"{E.YEL}Skipping {fulldesc} ({", ".join(t.skip)}){E.RST}")\n', True),
    ("print(f\"{E.YEL}Skipping {fulldesc} ({', '.join(t.skip)}){E.RST}\")\n", False),
    ("x = f\"{'\\n'.join(y)}\"\n", True),
    ('x = f"{y # why\n}"\n', True),
    ('x = f"{f"{1}"}"\n', True),
    ("x = f'''{'a'}'''\n", False),
    ('x = f"{y!r:>{w}}"\n', False),
    ("type Alias = int\n", True),
    ("def f[T](x: T): return x\n", True),
])
def test_the_floor_scan_reads_what_the_floor_can_and_cannot(source, newer):
    found = python_floor.newer_syntax(source, (3, 11))
    assert bool(found) is newer, found


def test_a_floor_without_a_lower_bound_is_refused(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python = "<4"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="lower bound"):
        python_floor.declared_floor(tmp_path)


# --- cpu --------------------------------------------------------------------

def test_card_modules_reaching_cupy_through_a_sibling_are_dropped_whole():
    from conftest import _cupy_install_scope

    for name in SIBLING_CARD_MODULES:
        whole, _functions = _cupy_install_scope(str(ROOT / name))
        assert whole and "imports test_" in whole, (name, whole)


def test_the_sibling_closure_follows_a_rootless_directory_only(tmp_path):
    from conftest import _cupy_install_scope

    loose = tmp_path / "loose"
    loose.mkdir()
    (loose / "test_scratch_helper.py").write_text("import cupy\n", encoding="utf-8")
    (loose / "test_scratch_user.py").write_text(
        "from test_scratch_helper import x\n\n\ndef test_x():\n    pass\n", encoding="utf-8")
    _cupy_install_scope.cache_clear()
    whole, _ = _cupy_install_scope(str(loose / "test_scratch_user.py"))
    assert whole == "imports test_scratch_helper"
    package = tmp_path / "package"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "test_scratch_helper.py").write_text("import cupy\n", encoding="utf-8")
    (package / "test_scratch_user.py").write_text(
        "from test_scratch_helper import x\n\n\ndef test_x():\n    pass\n", encoding="utf-8")
    _cupy_install_scope.cache_clear()
    whole, _ = _cupy_install_scope(str(package / "test_scratch_user.py"))
    assert whole is None, "inside a package a bare name is not the sibling file"
    guarded = tmp_path / "guarded"
    guarded.mkdir()
    (guarded / "test_scratch_helper.py").write_text("import cupy\n", encoding="utf-8")
    (guarded / "test_scratch_user.py").write_text(
        "try:\n    from test_scratch_helper import x\nexcept ImportError:\n    x = None\n",
        encoding="utf-8")
    _cupy_install_scope.cache_clear()
    whole, _ = _cupy_install_scope(str(guarded / "test_scratch_user.py"))
    assert whole is None, "a guarded sibling import is not a card dependence"


def test_the_card_modules_collect_on_an_install_without_cupy(tmp_path):
    """The public cpu job's own selection over the three modules, cupy absent."""
    hide = ("import sys; sys.modules['cupy'] = None; import pytest; "
            "raise SystemExit(pytest.main(sys.argv[1:]))")
    env = dict(os.environ, GPUWM_NO_LOCAL_GPU="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, "-c", hide, "-q", "-p", "no:cacheprovider", "--basetemp",
         str(tmp_path / "bt"), "-m",
         "not gpu and not slow and not network and not static_platform_qualification",
         *SIBLING_CARD_MODULES],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    output = result.stdout + result.stderr
    assert result.returncode in (0, 5), output[-4000:]
    assert "ERROR" not in output and "during collection" not in output, output[-4000:]
    assert f"{len(SIBLING_CARD_MODULES)} module(s) SKIPPED whole" in output, output[-4000:]


def test_the_cpu_job_uses_the_complete_release_list_and_platform_worker_counts(ci):
    job = ci["jobs"]["cpu"]
    assert "python tools/battery/run_stage1.py --manifest tools/battery/stage1_files.txt" in _runs(job)
    assert "--native-manifest tools/battery/stage1_native_files.txt --platform ${{ matrix.platform }} --minimum 389 --" in _runs(job)
    assert '--basetemp="$RUNNER_TEMP/b"' in _runs(job)
    assert "-n ${{ matrix.workers }} --dist loadfile" in _runs(job)
    assert {item["os"]: item["workers"] for item in job["strategy"]["matrix"]["include"]} == {
        "ubuntu-24.04": 4, "windows-2025": 4}  # four on both since 3.0.14 (stage1_by_test_files.txt)
    assert {item["os"]: item["platform"] for item in job["strategy"]["matrix"]["include"]} == {
        "ubuntu-24.04": "linux", "windows-2025": "windows"}
    # Each system runs the selection as shards K/N that together are all of it (run_stage1.shard_files).
    assert "--minimum 389 --shard ${{ matrix.shard }} --" in _runs(job)
    shards = job["strategy"]["matrix"]["shard"]
    assert shards == [f"{part}/{len(shards)}" for part in range(1, len(shards) + 1)]
    # The floor on both systems, and every shard once more on a newer Python on ubuntu.
    setup = next(step for step in job["steps"] if "setup-python" in step.get("uses", ""))
    assert setup["with"]["python-version"] == "${{ matrix.python }}" and job["strategy"]["matrix"]["python"] == ["3.11"]
    newest = [item for item in job["strategy"]["matrix"]["include"] if "python" in item]
    assert [item["shard"] for item in newest] == shards and len({(item["python"], item["numpy"]) for item in newest}) == 1
    assert {item["os"] for item in newest} == {"ubuntu-24.04"} and int(newest[0]["python"].split(".")[1]) >= 15
    files = run_stage1.selected_files(ROOT, platform="linux")
    assert set(run_stage1.listed_files(ROOT)) <= set(files)
    assert set(run_stage1.publication_files(ROOT)) <= set(files)
    assert set(run_stage1.CONTRACT_FILES) <= set(files)
    assert len(files) == len(set(files)) and all((ROOT / name).is_file() for name in files)


def test_stage1_keeps_the_full_publication_contracts_after_tag_smoke_is_narrowed(ci):
    # These six vanished from R5 when its union still read publish.yml/test.
    full = set(re.findall(r'tests/\S+\.py', _runs(ci['jobs']['publication_contracts'])))
    assert full == set(run_stage1.publication_files(ROOT))
    assert {'tests/test_carried_channel.py', 'tests/test_carried_release_packet.py',
            'tests/test_gpu_pin_set.py', 'tests/test_native_build_inputs.py',
            'tests/test_precut_gate_completion.py', 'tests/test_release_bump_version.py'} <= full



def _stage1_root(tmp_path, text):
    folder = tmp_path / "tools/battery"
    folder.mkdir(parents=True)
    (folder / "stage1_files.txt").write_bytes(text.replace("\n", "\r\n").encode())
    (folder / "stage1_native_files.txt").write_text("# no native-dependent fixture files\n", encoding="utf-8")
    for name in run_stage1.CONTRACT_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def test_control(): pass\n", encoding="utf-8")
    return tmp_path


def test_stage1_runner_names_missing_files_before_pytest(tmp_path, monkeypatch, capsys):
    root = _stage1_root(tmp_path, "tests/test_absent.py\n")
    monkeypatch.setattr(run_stage1, "publication_files", lambda root: [])
    assert run_stage1.main(["--root", str(root)]) == 2
    assert "tests/test_absent.py" in capsys.readouterr().err


def test_stage1_runner_rejects_duplicate_files_instead_of_inflating_coverage(tmp_path, capsys):
    root = _stage1_root(tmp_path, "tests/test_present.py\ntests/test_present.py\n")
    assert run_stage1.main(["--root", str(root)]) == 2
    assert "duplicates coverage" in capsys.readouterr().err


def test_stage1_runner_passes_the_full_union_without_shell_translation(tmp_path, monkeypatch):
    root = _stage1_root(tmp_path, "# release list\ntests/test_release.py\n")
    for name in ("tests/test_release.py", "tests/test_publication.py"):
        (root / name).write_text("def test_x(): pass\n", encoding="utf-8")
    monkeypatch.setattr(run_stage1, "publication_files", lambda root: ["tests/test_publication.py"])
    calls = []
    monkeypatch.setattr(run_stage1.subprocess, "call", lambda command, **kwargs: calls.append((command, kwargs)) or 0)
    arguments = ["-q", "-n", "2", "-m", "not gpu and not slow and not network"]
    assert run_stage1.main(["--root", str(root), "--minimum", "1", "--", *arguments]) == 0
    assert calls == [([sys.executable, "-m", "pytest", *arguments, "tests/test_release.py",
                      "tests/test_publication.py", *run_stage1.CONTRACT_FILES], {"cwd": root})]


def test_the_shards_deal_every_selected_file_to_exactly_one_part(ci):
    """THE BREAKAGE THIS PREVENTS: a file in no shard is coverage that left the public cpu job unseen, and a
    file in two is run twice; the parts must also come out the same on every runner, or the jobs disagree."""
    seconds = run_stage1.recorded_seconds(ROOT)
    assert seconds, run_stage1.SECONDS + " records no seconds, so the shards are dealt blind"
    hosted = ci["jobs"]["cpu"]["strategy"]["matrix"]["shard"]
    for platform in ("linux", "windows"):
        files = run_stage1.selected_files(ROOT, platform=platform)
        # Cover the undivided release check, the original three-way split and
        # the exact split of the current job, including its K/N spelling.
        for shards in (["1/1"], ["1/3", "2/3", "3/3"], hosted):
            pairs = [run_stage1.parse_shard(shard) for shard in shards]
            parts = [run_stage1.shard_files(files, part, count, seconds) for part, count in pairs]
            assert sorted(name for part in parts for name in part) == sorted(files), (platform, shards)
            assert all(parts) and parts == [
                run_stage1.shard_files(list(files), part, count, dict(seconds)) for part, count in pairs
            ], (platform, shards)
    assert run_stage1.shard_files(["tests/a.py", "tests/b.py"], 1, 1, {}) == ["tests/a.py", "tests/b.py"]


def test_stage1_runner_runs_only_its_shard_and_the_shards_cover_the_selection(tmp_path, monkeypatch, capsys):
    names = [f"tests/test_s{index}.py" for index in range(5)]
    root = _stage1_root(tmp_path, "".join(name + "\n" for name in names))
    for name in names:
        (root / name).write_text("def test_x(): pass\n", encoding="utf-8")
    (root / run_stage1.SECONDS).write_text(json.dumps({"seconds": {
        "tests/test_s0.py": 100.0, "tests/test_s1.py": 60.0, "tests/test_s2.py": 50.0}}), encoding="utf-8")
    monkeypatch.setattr(run_stage1, "publication_files", lambda root: [])
    seen = []
    monkeypatch.setattr(run_stage1.subprocess, "call", lambda command, **kwargs: seen.append(command) or 0)
    for part in ("1/2", "2/2"):
        assert run_stage1.main(["--root", str(root), "--minimum", "1", "--shard", part, "--", "-q"]) == 0
    first, second = ([item for item in command if item.endswith(".py")] for command in seen)
    assert sorted(first + second) == sorted([*names, *run_stage1.CONTRACT_FILES])
    assert not set(first) & set(second) and "tests/test_s0.py" in first
    assert "shard 2 of 2: 4 of the 8 selected files" in capsys.readouterr().out
    for wrong in ("0/2", "3/2", "2", "a/b"):
        assert run_stage1.main(["--root", str(root), "--minimum", "1", "--shard", wrong]) == 2


def test_stage1_runner_hands_a_long_list_to_pytest_by_folder(tmp_path, monkeypatch):
    # 3.0.8 and 3.0.9's public Windows CPU job selected 1,122 and 1,131 files and passed every path on one command
    # line; Windows refused it with WinError 206 before pytest started, so the job ran no test.
    names = [f"tests/test_long_{index:04d}_{'x' * 40}.py" for index in range(1200)]
    root = _stage1_root(tmp_path, "".join(name + "\n" for name in names))
    for name in names:
        (root / name).write_text("def test_x(): pass\n", encoding="utf-8")
    monkeypatch.setattr(run_stage1, "publication_files", lambda root: [])
    seen = []

    def call(command, **kwargs):
        listing = pathlib.Path(kwargs["env"][stage1_select.LIST_VARIABLE])
        seen.append((command, kwargs, listing.read_text(encoding="utf-8").splitlines()))
        return 0

    monkeypatch.setattr(run_stage1.subprocess, "call", call)
    arguments = ["-q", "-n", "4", "-m", "not gpu and not slow and not network"]
    assert run_stage1.main(["--root", str(root), "--minimum", "1", "--", *arguments]) == 0
    (command, kwargs, listed), = seen
    assert command == [sys.executable, "-m", "pytest", "-p", stage1_select.PLUGIN, *arguments, "tests"]
    assert len(subprocess.list2cmdline(command)) < run_stage1.COMMAND_LINE_BUDGET
    assert listed == [*names, *run_stage1.CONTRACT_FILES] and kwargs["cwd"] == root
    assert kwargs["env"][stage1_select.ROOT_VARIABLE] == str(root.resolve())


def _serial_root(tmp_path, known=()):
    root = _stage1_root(tmp_path, "tests/test_light.py\ntests/test_heavy.py\n")
    for name in ("tests/test_light.py", "tests/test_heavy.py"):
        (root / name).write_text("def test_x(): pass\n", encoding="utf-8")
    (root / run_stage1.SERIAL).write_text(
        "# heavy\ntests/test_heavy.py # a pool sized to the machine\n", encoding="utf-8")
    (root / run_stage1.KNOWN_WINDOWS).write_text("".join(row + "\n" for row in known), encoding="utf-8")
    return root


def test_windows_runs_the_serial_files_after_the_parallel_pass_with_no_workers(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: on the hosted windows-2025 runner (16 GB, no overcommit) the census and
    composition pricing pools ran beside three xdist siblings and ran out of memory (public ci 48102746724:
    ArrayMemoryError 496 MiB, BrokenProcessPool, 6 errors). They now run after the parallel pass, alone; none
    of their tests is dropped."""
    root = _serial_root(tmp_path, ["tests/test_light.py::test_x | light known",
                                   "tests/test_heavy.py::test_x | heavy known"])
    monkeypatch.setattr(run_stage1, "publication_files", lambda root: [])
    calls = []

    def call(command, **kwargs):
        known = kwargs["env"].get(stage1_select.KNOWN_VARIABLE)
        calls.append((command, pathlib.Path(known).read_text(encoding="utf-8") if known else None))
        return 0

    monkeypatch.setattr(run_stage1.subprocess, "call", call)
    arguments = ["-q", "-n", "4", "--dist", "loadfile", "--junitxml=out/stage1.xml", "-m", "not gpu"]
    assert run_stage1.main(["--root", str(root), "--platform", "windows", "--minimum", "1",
                            "--", *arguments]) == 0
    (parallel, parallel_known), (serial, serial_known) = calls
    assert "tests/test_heavy.py" not in parallel and "tests/test_light.py" in parallel
    assert parallel[parallel.index("-n") + 1] == "4" and parallel_known == "tests/test_light.py::test_x | light known\n"
    assert serial == [sys.executable, "-m", "pytest", "-p", stage1_select.PLUGIN, "-q",
                      "--junitxml=out/stage1-serial.xml", "-m", "not gpu", "tests/test_heavy.py"]
    assert serial_known == "tests/test_heavy.py::test_x | heavy known\n"


def test_linux_runs_the_serial_files_alone_too(tmp_path, monkeypatch):
    """The Linux leg runs four workers on the same 16 GB runner since 3.0.14, so it takes the serial pass."""
    root = _serial_root(tmp_path)
    monkeypatch.setattr(run_stage1, "publication_files", lambda root: [])
    calls = []
    monkeypatch.setattr(run_stage1.subprocess, "call", lambda command, **kwargs: calls.append(command) or 0)
    assert run_stage1.main(["--root", str(root), "--minimum", "1", "--", "-n", "4"]) == 0
    parallel, serial = calls
    assert "tests/test_heavy.py" not in parallel and "tests/test_light.py" in parallel
    assert serial[-1] == "tests/test_heavy.py" and "-n" not in serial


def _by_test_root(tmp_path, known=()):
    root = _serial_root(tmp_path, known)
    (root / run_stage1.MANIFEST).write_text(
        "tests/test_light.py\ntests/test_heavy.py\ntests/test_long.py\n", encoding="utf-8")
    (root / "tests/test_long.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (root / run_stage1.BY_TEST).write_text("# long\ntests/test_long.py # 40 min by file\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("platform", ["linux", "windows"])
def test_long_files_run_first_by_test_then_the_rest_by_file_then_the_serial_files(tmp_path, monkeypatch, platform):
    """THE BREAKAGE THIS PREVENTS: public ci 48102746724 cancelled the Linux cpu job at its 300-minute limit at
    [ 96%] and the Windows job took 262 minutes, because by-file scheduling left the long files to one worker
    each at the end. Every selected file is in exactly one pass and every pass runs whatever another returned."""
    root = _by_test_root(tmp_path, ["tests/test_long.py::test_x | long known",
                                    "tests/test_light.py::test_x | light known"])
    monkeypatch.setattr(run_stage1, "publication_files", lambda root: [])
    codes = iter([3, 0, 0])
    calls = []

    def call(command, **kwargs):
        known = kwargs.get("env", {}).get(stage1_select.KNOWN_VARIABLE)
        calls.append((command, pathlib.Path(known).read_text(encoding="utf-8") if known else None))
        return next(codes)

    monkeypatch.setattr(run_stage1.subprocess, "call", call)
    arguments = ["-q", "-n", "4", "--dist", "loadfile", "--junitxml=out/stage1.xml", "-m", "not gpu"]
    assert run_stage1.main(["--root", str(root), "--platform", platform, "--minimum", "1",
                            "--", *arguments]) == 3
    (by_test, by_test_known), (by_file, by_file_known), (serial, _serial_known) = calls
    assert by_test[-1] == "tests/test_long.py" and "tests/test_light.py" not in by_test
    assert by_test[by_test.index("--dist") + 1] == "worksteal" and "--junitxml=out/stage1-by-test.xml" in by_test
    assert by_file[by_file.index("--dist") + 1] == "loadfile" and "--junitxml=out/stage1.xml" in by_file
    assert "tests/test_light.py" in by_file and "tests/test_long.py" not in by_file
    assert "tests/test_heavy.py" not in by_file and serial[-1] == "tests/test_heavy.py"
    if platform == "windows":
        assert by_test_known == "tests/test_long.py::test_x | long known\n"
        assert by_file_known == "tests/test_light.py::test_x | light known\n"
    else:
        assert by_test_known is None and by_file_known is None
    files = run_stage1.selected_files(root, platform=platform)
    passes = [by_test[-1:], [name for name in by_file if name in files], serial[-1:]]
    assert sorted(name for part in passes for name in part) == sorted(files)


def test_the_by_test_arguments_change_only_the_scheduling_and_the_report():
    assert run_stage1.by_test_arguments(["-n", "4", "--dist", "loadfile", "--junitxml", "a/s.xml", "-q"]) == \
        ["-n", "4", "--dist", "worksteal", "--junitxml", "a/s-by-test.xml", "-q"]
    assert run_stage1.by_test_arguments(["--dist=loadfile", "--junitxml=s.xml"]) == \
        ["--dist=worksteal", "--junitxml=s-by-test.xml"]


@pytest.mark.parametrize("row,named", [("tests/test_nowhere.py # long", "no Stage 1 list selects"),
                                       ("tests/test_heavy.py # long", "both the serial and the by-test")])
def test_a_by_test_row_outside_stage1_or_also_serial_refuses(tmp_path, monkeypatch, capsys, row, named):
    root = _by_test_root(tmp_path)
    (root / run_stage1.BY_TEST).write_text(row + "\n", encoding="utf-8")
    monkeypatch.setattr(run_stage1, "publication_files", lambda root: [])
    monkeypatch.setattr(run_stage1.subprocess, "call", lambda *a, **k: pytest.fail("ran pytest"))
    assert run_stage1.main(["--root", str(root), "--minimum", "1"]) == 2
    assert named in capsys.readouterr().err


def test_the_shipped_by_test_list_names_stage1_files_with_reasons():
    rows = run_stage1.by_test_files(ROOT)
    assert rows and all(rows.values())
    assert set(rows) <= set(run_stage1.selected_files(ROOT, platform="linux"))
    assert not set(rows) & set(run_stage1.serial_files(ROOT))


def test_a_failed_parallel_pass_still_runs_the_serial_files_and_fails_the_leg(tmp_path, monkeypatch):
    root = _serial_root(tmp_path)
    monkeypatch.setattr(run_stage1, "publication_files", lambda root: [])
    codes = iter([1, 0])
    calls = []
    monkeypatch.setattr(run_stage1.subprocess, "call",
                        lambda command, **kwargs: calls.append(command) or next(codes))
    assert run_stage1.main(["--root", str(root), "--platform", "windows", "--minimum", "1"]) == 1
    assert len(calls) == 2 and calls[1][-1] == "tests/test_heavy.py"
    assert "-p" not in calls[1]  # no known failure of its own: the selection plugin is not loaded


def test_the_shipped_serial_list_names_files_both_legs_select_with_reasons():
    serial = run_stage1.serial_files(ROOT)
    assert serial and all(serial.values())
    assert set(serial) <= set(run_stage1.selected_files(ROOT, platform="windows"))
    assert set(serial) <= set(run_stage1.selected_files(ROOT, platform="linux"))


def _select_tree(tmp_path, listed):
    (tmp_path / "tests").mkdir()
    for index in range(4):
        (tmp_path / "tests" / f"test_file_{index}.py").write_text("def test_x(): pass\n", encoding="utf-8")
    listing = tmp_path / "files.txt"
    listing.write_text("".join(name + "\n" for name in listed), encoding="utf-8")
    # Not the leg's own known-failure list: the Windows leg sets it for this process, and a child tree that does
    # not hold those tests refuses them (the emulated Windows partition, 3.0.14: "names tests that were not
    # collected").
    environment = {key: value for key, value in os.environ.items() if key != stage1_select.KNOWN_VARIABLE}
    environment.update({stage1_select.LIST_VARIABLE: str(listing),
                        stage1_select.ROOT_VARIABLE: str(tmp_path.resolve()), "PYTHONPATH": str(ROOT)})
    # The child tree is its own rootdir: a setup.py or ini file above the temporary folder (a desktop Temp held one)
    # otherwise becomes the rootdir, and the node ids no longer read tests/test_file_N.py.
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path),
                           "-p", stage1_select.PLUGIN, "tests"], cwd=tmp_path, env=environment, capture_output=True,
                          text=True, timeout=300)


def test_the_selection_plugin_collects_only_the_listed_files(tmp_path):
    result = _select_tree(tmp_path, ["tests/test_file_0.py", "tests/test_file_2.py"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout


def test_the_selection_plugin_stops_on_a_listed_file_it_never_collected(tmp_path):
    result = _select_tree(tmp_path, ["tests/test_file_0.py", "tests/sub/test_elsewhere.py"])
    assert result.returncode != 0
    assert "tests/sub/test_elsewhere.py" in result.stdout + result.stderr


def test_a_test_that_stands_still_is_ended_once_and_named(tmp_path):
    """xdist gives the test its worker died in to the next worker, again and again: 16 workers with four."""
    pytest.importorskip("xdist")
    (tmp_path / "test_still.py").write_text(
        "import time\n\n\ndef test_before():\n    pass\n\n\ndef test_still():\n    time.sleep(120)\n\n\n"
        "def test_after():\n    pass\n", encoding="utf-8")
    environment = {**os.environ, "PYTHONPATH": str(ROOT), "GPUWM_TEST_LIMIT_SECONDS": "3"}
    for name in ("GPUWM_TEST_LIMIT_FOLDER", "PYTEST_XDIST_WORKER", "PYTEST_ADDOPTS"):
        environment.pop(name, None)
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path),
                             "-p", "tools.battery.time_limit", "-n", "2", "--dist", "loadfile", "test_still.py"],
                            cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=100)
    said = result.stdout + result.stderr
    assert result.returncode == 1, said
    assert "2 passed" in said and said.count("crashed while running 'test_still.py::test_still'") <= 3, said
    assert "Timeout (0:00:03)!" in said and "in test_still" in said              # the stack names the line
    assert "an earlier worker ended inside this test" in said


def test_the_hosted_selection_runs_under_that_limit():
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    assert "-p tools.battery.time_limit" in _runs(jobs["cpu"])


def _known_tree(tmp_path, known):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_known.py").write_text(
        "def test_fails():\n    assert False\n\n\ndef test_passes():\n    pass\n", encoding="utf-8")
    listing = tmp_path / "known.txt"
    listing.write_text("# a comment\n" + "".join(row + "\n" for row in known), encoding="utf-8")
    environment = {**os.environ, stage1_select.KNOWN_VARIABLE: str(listing), "PYTHONPATH": str(ROOT)}
    environment.pop(stage1_select.LIST_VARIABLE, None)
    # The child tree is its own rootdir: a setup.py or ini file above the temporary folder (a desktop Temp held one)
    # otherwise becomes the rootdir, and the node ids no longer read tests/test_file_N.py.
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path),
                           "-p", stage1_select.PLUGIN, "tests"], cwd=tmp_path, env=environment, capture_output=True,
                          text=True, timeout=300)


def test_a_known_windows_failure_runs_and_is_reported_as_expected(tmp_path):
    result = _known_tree(tmp_path, ["tests/test_known.py::test_fails | asserts False"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed, 1 xfailed" in result.stdout


def test_a_known_failure_that_passes_fails_the_run(tmp_path):
    result = _known_tree(tmp_path, ["tests/test_known.py::test_fails | asserts False",
                                    "tests/test_known.py::test_passes | listed by mistake"])
    assert result.returncode != 0
    assert "XPASS(strict)" in result.stdout


def test_a_known_failure_that_is_not_collected_stops_the_run(tmp_path):
    result = _known_tree(tmp_path, ["tests/test_known.py::test_gone | removed"])
    assert result.returncode != 0
    assert "tests/test_known.py::test_gone" in result.stdout + result.stderr


def test_the_windows_known_failure_list_reads_and_names_a_reason_for_each_test():
    rows = stage1_select.known_failures(ROOT / run_stage1.KNOWN_WINDOWS)
    assert all(nodeid.startswith(("tests/", "tilestream/")) and "::" in nodeid for nodeid in rows)
    assert all(reason for reason in rows.values())
    # Each named test is in the tree. Breakage this prevents: five tests renamed for 3.0.20 stayed on the list, and the
    # Windows job stopped at collection, after every build of the cut. These contract tests run in the cut's battery.
    gone = []
    for nodeid in rows:
        path, *_, name = nodeid.partition("[")[0].split("::")
        file = ROOT / path
        if not file.is_file() or f"def {name}(" not in file.read_text(encoding="utf-8"):
            gone.append(nodeid)
    assert not gone, "renamed or removed; follow it in " + run_stage1.KNOWN_WINDOWS + ": " + ", ".join(gone)


def test_every_battery_list_names_files_that_are_there():
    """A list entry whose file is gone stops the leg that reads it, or drops its coverage without a word."""
    gone = []
    for listing in sorted((ROOT / "tools/battery").glob("*_files.txt")):
        for line in listing.read_text(encoding="utf-8").splitlines():
            name = line.partition("#")[0].partition("|")[0].strip().split(" ")[0].partition("::")[0]
            if name.endswith(".py") and not (ROOT / name).is_file():
                gone.append(f"{listing.name}: {name}")
    assert not gone, gone


def test_stage1_runner_holds_the_declared_minimum(tmp_path, monkeypatch, capsys):
    root = _stage1_root(tmp_path, "tests/test_present.py\n")
    monkeypatch.setattr(run_stage1, "publication_files", lambda root: [])
    assert run_stage1.main(["--root", str(root), "--minimum", "2"]) == 2
    assert "fewer than the 2" in capsys.readouterr().err


def test_stage1_runner_reads_the_explicit_manifest_argument(tmp_path, monkeypatch):
    root = _stage1_root(tmp_path, "tests/test_default_absent.py\n")
    selected = "tools/battery/selected-stage1.txt"
    (root / selected).write_bytes(b"tests/test_selected.py\r\n")
    (root / "tests/test_selected.py").write_text("def test_x(): pass\n", encoding="utf-8")
    monkeypatch.setattr(run_stage1, "publication_files", lambda root: [])
    calls = []
    monkeypatch.setattr(run_stage1.subprocess, "call", lambda command, **kwargs: calls.append(command) or 0)
    assert run_stage1.main(["--root", str(root), "--manifest", selected]) == 0
    assert "tests/test_selected.py" in calls[0] and "tests/test_default_absent.py" not in calls[0]


def test_windows_runner_reads_the_explicit_native_partition_and_preserves_linux_coverage(tmp_path, monkeypatch):
    root = _stage1_root(tmp_path, "tests/test_native.py\ntests/test_portable.py\n")
    for name in ("tests/test_native.py", "tests/test_portable.py", "tests/test_publication.py"):
        (root / name).write_text("def test_x(): pass\n", encoding="utf-8")
    partition = "tools/battery/selected-native.txt"
    (root / partition).write_bytes(b"tests/test_native.py # [linux only] C++ compiles a library Python there cannot load\r\n"
                                   b"tests/test_portable.py # rw_netcdf reads a native fixture\r\n")
    monkeypatch.setattr(run_stage1, "publication_files", lambda root: ["tests/test_publication.py"])
    calls = []
    monkeypatch.setattr(run_stage1.subprocess, "call", lambda command, **kwargs: calls.append(command) or 0)
    assert run_stage1.main(["--root", str(root), "--native-manifest", partition, "--platform", "Windows"]) == 0
    assert "tests/test_native.py" not in calls[0]
    assert "tests/test_portable.py" in calls[0] and "tests/test_publication.py" in calls[0]
    assert set(run_stage1.CONTRACT_FILES) <= set(calls[0])
    linux = set(run_stage1.selected_files(root, native_manifest=partition, platform="linux"))
    windows = set(run_stage1.selected_files(root, native_manifest=partition, platform="windows"))
    assert linux - windows == {"tests/test_native.py"}
    assert set(run_stage1.listed_files(root)) <= linux | windows
    assert run_stage1.native_files(root, partition) == {
        "tests/test_native.py": "[linux only] C++ compiles a library Python there cannot load",
        "tests/test_portable.py": "rw_netcdf reads a native fixture"}


@pytest.mark.parametrize("text, message", [
    ("tests/test_absent.py # rw_netcdf reads an external file\n", "no maintained Linux Stage 1 coverage"),
    ("tests/test_present.py\n", "names no required artifact"),
    ("tests/test_present.py # rw_netcdf\ntests/test_present.py # netcdf-writer\n", "duplicates coverage"),
])
def test_native_partition_refuses_uncovered_unexplained_or_duplicate_rows(tmp_path, monkeypatch, capsys, text, message):
    root = _stage1_root(tmp_path, "tests/test_present.py\n")
    (root / run_stage1.NATIVE_MANIFEST).write_text(text, encoding="utf-8")
    monkeypatch.setattr(run_stage1, "publication_files", lambda root: [])
    assert run_stage1.main(["--root", str(root), "--platform", "windows"]) == 2
    assert message in capsys.readouterr().err


# --- oracles ----------------------------------------------------------------

def test_the_oracles_job_hands_the_list_to_the_runner_not_to_a_shell(ci):
    run = _runs(ci["jobs"]["oracles"])
    assert "tools/battery/run_must_run_gates.py --minimum 20" in run
    assert "mapfile" not in run and "${decks" not in run
    assert "-p tools.battery.no_silent_skip" in run


@pytest.mark.parametrize("job", ["cpu", "oracles"])
def test_numeric_hosted_jobs_pin_the_measured_platform_numpy_profiles(ci, job):
    strategy = ci["jobs"][job]["strategy"]["matrix"]
    assert {item["os"]: item["numpy"] for item in strategy["include"] if "python" not in item} == {
        "ubuntu-24.04": "2.4.6", "windows-2025": "2.2.6"}
    # The kernel companions and gpuwm-native are pinned at the engine's own version, so the numeric jobs install them too.
    assert ('python -m pip install -e ./gpuwm-data -e ./gpuwm-kernels -e ./gpuwm-kernels-startup -e ./gpuwm-native -e ".[dev]" '
            'numpy==${{ matrix.numpy }}') in _runs(ci["jobs"][job])


def test_every_oracles_entry_exists():
    decks = run_must_run_gates.listed_decks(ROOT)
    assert len(decks) >= 20
    assert not run_must_run_gates.missing_decks(decks, ROOT)


def _manifest_root(tmp_path, text: str, newline: str = "\n") -> pathlib.Path:
    battery = tmp_path / "tools" / "battery"
    battery.mkdir(parents=True)
    (battery / "must_run_gates.txt").write_bytes(text.replace("\n", newline).encode("utf-8"))
    return tmp_path


def test_the_runner_refuses_a_missing_deck_by_name(tmp_path, capsys):
    root = _manifest_root(tmp_path, "# decks\ntests/test_present.py\ntests/test_gone.py\n")
    (root / "tests").mkdir()
    (root / "tests" / "test_present.py").write_text("def test_x():\n    pass\n", encoding="utf-8")
    assert run_must_run_gates.main(["--root", str(root)]) == 2
    error = capsys.readouterr().err
    assert "tests/test_gone.py" in error and "tests/test_present.py" not in error


def test_the_runner_reads_a_crlf_list_as_plain_paths_and_holds_the_minimum(tmp_path, capsys):
    root = _manifest_root(tmp_path, "tests/test_present.py\n", newline="\r\n")
    (root / "tests").mkdir()
    (root / "tests" / "test_present.py").write_text("def test_x():\n    pass\n", encoding="utf-8")
    assert run_must_run_gates.listed_decks(root) == ["tests/test_present.py"]
    assert run_must_run_gates.main(["--root", str(root), "--minimum", "2"]) == 2
    assert "fewer than the 2" in capsys.readouterr().err


def test_the_runner_passes_every_manifest_deck_to_pytest_without_shell_translation(monkeypatch):
    calls = []
    monkeypatch.setattr(run_must_run_gates.subprocess, "call",
                        lambda command, **kwargs: calls.append((command, kwargs)) or 0)
    arguments = ["-q", "-p", "no:cacheprovider", "-p", "tools.battery.no_silent_skip",
                 "-m", "not gpu and not network"]
    assert run_must_run_gates.main(["--minimum", "20", "--", *arguments]) == 0
    assert calls == [([sys.executable, "-m", "pytest", *arguments,
                      *run_must_run_gates.listed_decks(ROOT)], {"cwd": ROOT})]


def _listed(path: pathlib.Path) -> list[str]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.split("#")[0].strip()
        if entry:
            rows.append(entry)
    return rows


def test_every_stage1_file_that_compiles_a_cxx_host_library_stays_off_windows():
    """A Stage 1 file that builds a C++ library with the PATH's compiler for ctypes is a [linux only] row.

    THE BREAKAGE: tests/test_urban_slucm_regime_wrf461.py compiled the SLUCM host twin with ``$CXX`` (default
    ``c++``) and loaded it through ctypes. The windows-2025 runner's MinGW ``c++`` builds a library that needs
    runtime DLLs Python does not search, so all ten regime cases errored in public ci at the 2.9.0 r7 snapshot.
    """

    import re

    battery = ROOT / "tools" / "battery"
    native = {name for name, why in run_stage1.native_files(ROOT).items() if why.startswith(run_stage1.LINUX_ONLY)}
    compiles = re.compile(r"""os\.environ\.get\(\s*["']CXX["']""")
    missing = [name for name in _listed(battery / "stage1_files.txt")
               if (ROOT / name).is_file() and name not in native
               and compiles.search((ROOT / name).read_text(encoding="utf-8"))]
    assert not missing, ("these Stage 1 files build a C++ library with $CXX but are not marked [linux only] in "
                         "tools/battery/stage1_native_files.txt, so the Windows cpu job runs them: " + ", ".join(missing))


@pytest.mark.parametrize("dependency, names", [
    ("gpuwm_preprocess_cpu", (
        "soil_smcdry_floor", "soil_texture_once", "wif_above_top", "ssib_soil_mesh_receipt",
        "px_soil_start", "frozen_soil", "ruc_surface_moisture", "island_soil_column")),
    ("C++", (
        "ruc_ground_vapour_and_heat", "milbrandt_melting_balance", "g3_closed_column", "ruc_ground_cover",
        "mynnsfc_part_ice_open_water", "bmj_wrf461_parity", "ice_size", "weno_scalar_wrf471_parity",
        "ruc_heat_books", "udm_refl_numberless_rain", "gf_closed_column", "kfcup_column_oracle")),
    ("sys.executable", ("renderer_discovery",)),
])
def test_native_dependencies_do_not_depend_on_an_earlier_shard(dependency, names):
    """Each shard needs its own programs, including the soil and WIF bridges.

    Both jobs build the bridges. A missing host compiler skips just the tests
    that need it, so all these files must still run on each platform.
    """
    rows = run_stage1.native_files(ROOT)
    files = {f"tests/test_{name}.py" for name in names}
    assert not {name for name in files if dependency not in rows.get(name, "")}
    for platform in ("linux", "windows"):
        assert files <= set(run_stage1.selected_files(ROOT, platform=platform))


def test_windows_leaves_out_only_the_files_marked_linux_only():
    """THE BREAKAGE: up to 3.1.4 the Windows leg left out 260 files and failed 3,741 tests of one shard, all for our own Rust
    libraries, which it did not build; it builds them now."""
    linux = set(run_stage1.selected_files(ROOT, platform="linux"))
    left_out = linux - set(run_stage1.selected_files(ROOT, platform="windows"))
    rows = run_stage1.native_files(ROOT)
    assert left_out == {name for name, why in rows.items() if why.startswith(run_stage1.LINUX_ONLY)} and 0 < len(left_out) < 10
    assert all("C++" in rows[name] or "$CXX" in rows[name] for name in left_out)


def test_a_windows_run_finds_no_compiler_of_posix_libraries():
    import conftest
    asked = conftest._without_the_host_compilers(lambda command, path=None: f"/bin/{command}")
    assert [asked(name) for name in ("g++", "c++", "cc", "G++.EXE")] == [None] * 4
    assert asked("cargo") == "/bin/cargo" and asked("git", path="x") == "/bin/git"
