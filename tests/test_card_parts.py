"""Every card test file is in exactly one named part, and a release's card tests are whole only when every file ran.

Breakage prevented (3.1.2): the parts were text files made by hand; 29 device files listed later were in none of them,
and a derivative that no longer compiled was found after the release was public.
"""
import json
import subprocess
from pathlib import Path

import pytest

from tools.battery import card_parts
from tools.battery.gate_legs import LegRefused

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("count", [1, 7, card_parts.COUNT])
def test_every_device_file_is_in_exactly_one_named_part(count):
    named = card_parts.parts(ROOT, count)
    held = [name for files in named.values() for name in files]
    assert sorted(held) == sorted(card_parts.device_files(ROOT))
    assert len(held) == len(set(held)) and all(named.values())
    assert "tests/test_ad_regional_gpu.py" in named["whole-card"]   # 24.9 GB measured beside nothing else


@pytest.fixture
def tree(tmp_path):
    battery = tmp_path / "tools/battery"
    battery.mkdir(parents=True)
    (tmp_path / ".r6-rev").write_text("a" * 40)
    (battery / "gpu_shard_files.txt").write_text("# list\ntests/test_a.py\ntests/test_b.py  # why\ntests/test_c.py\n")
    (battery / "whole_card_files.txt").write_text("# alone\ntests/test_c.py\n")
    (battery / "whole_file_skips.txt").write_text("tests/test_b.py # needs a file no node has\n")
    return tmp_path


def _record(out, name, files, *, ended="2026-12-28T16:00:00Z", revision="a" * 40, changed=0):
    out.mkdir(exist_ok=True)
    (out / f"card-{name}.json").write_text(json.dumps({
        "schema": card_parts.SCHEMA, "part": name, "revision": revision, "changed_files": changed, "ended_utc": ended,
        "card": {"name": "RTX 4090"}, "hostname": "node",
        "files": {f"tests/test_{k}.py": dict(zip(("passed", "failed", "skipped"), v)) for k, v in files.items()}}))


def test_the_judge_names_a_file_that_belongs_to_no_run(tree, capsys):
    out = tree / "out"
    _record(out, "part01", {"a": (3, 0, 0), "b": (0, 0, 2)})
    assert card_parts.judge(tree, out) == ["not run at aaaaaaaaaaaa: tests/test_c.py"]
    _record(out, "whole-card", {"c": (4, 0, 0)})
    assert card_parts.judge(tree, out) == []
    assert card_parts.main(["judge", "--tree", str(tree), "--out", str(out)]) == 0
    assert "whole-card: 1 files at aaaaaaaaaaaa on RTX 4090 (node)" in capsys.readouterr().out
    with open(tree / card_parts.MANIFEST, "a") as handle:   # a file listed after the parts ran
        handle.write("tests/test_new.py\n")
    assert card_parts.judge(tree, out) == ["not run at aaaaaaaaaaaa: tests/test_new.py"]
    assert card_parts.main(["judge", "--tree", str(tree), "--out", str(out)]) == 1


def test_the_last_run_of_a_file_counts(tree):
    out = tree / "out"
    _record(out, "part01", {"a": (3, 0, 0), "b": (1, 0, 0), "c": (0, 7, 0)})
    assert card_parts.judge(tree, out) == ["7 failed in part01: tests/test_c.py"]
    _record(out, "whole-card", {"c": (10, 0, 0)}, ended="2026-12-28T17:00:00Z")
    assert card_parts.judge(tree, out) == []
    _record(out, "part02", {"a": (2, 1, 0)}, ended="2026-12-28T18:00:00Z")
    assert card_parts.judge(tree, out) == ["1 failed in part02: tests/test_a.py"]


@pytest.mark.parametrize("other", [{"revision": "b" * 40}, {"changed": 2}])
def test_a_run_of_another_tree_counts_for_nothing(tree, other):
    _record(tree / "out", "part01", {k: (1, 0, 0) for k in "abc"}, **other)
    assert len(card_parts.judge(tree, tree / "out")) == 3


def test_a_file_that_ran_no_test_is_named(tree):
    _record(tree / "out", "part01", {"a": (0, 0, 5), "b": (0, 0, 5), "c": (1, 0, 0)})
    assert card_parts.judge(tree, tree / "out") == [
        "ran no test in part01 and is not named in tools/battery/whole_file_skips.txt: tests/test_a.py"]


def test_a_file_of_strict_or_fast_numerics_counts_by_its_leg(tree):
    """Breakage prevented (3.1.3): the judge asked for every file whose tests all belong to a leg, which had run them."""
    out = tree / "out"
    _record(out, "part01", {"a": (0, 0, 5), "b": (1, 0, 0), "c": (1, 0, 0)})

    def leg(row, **other):
        (out / "leg-strict.json").write_text(json.dumps({"schema": "arwen.gate-leg.v1", "leg": "strict", "revision": "a" * 40,
                                                         "changed_files": 0, "files": {"tests/test_a.py": row}, **other}))
        return card_parts.judge(tree, out)

    unnamed = "ran no test in part01 and is not named in tools/battery/whole_file_skips.txt: tests/test_a.py"
    assert leg({"passed": 5, "failed": 0, "skipped": 0}) == []
    assert leg({"passed": 4, "failed": 1, "skipped": 0}) == ["1 failed in the strict leg: tests/test_a.py"]
    assert leg({"passed": 0, "failed": 0, "skipped": 5}) == [unnamed]
    assert leg({"passed": 5, "failed": 0, "skipped": 0}, revision="b" * 40) == [unnamed]
    assert leg({"passed": 5, "failed": 0, "skipped": 0}, changed_files=1) == [unnamed]


def test_a_file_without_its_real_input_is_named_with_it(tree, monkeypatch):
    """Breakage prevented (3.1.3): seven files that read a real start folder or PyTorch were asked for without a word on
    what they lacked."""
    import sys
    out, name = tree / "out", "GPUWM_TEST_WRF_REAL_DIRECTORY"
    (tree / "tests").mkdir()
    (tree / "tests/test_a.py").write_text(f"import os\nHERE = os.environ.get('{name}')\n")
    _record(out, "part01", {"a": (0, 0, 5), "b": (1, 0, 0), "c": (1, 0, 0)})
    record = json.loads((out / "card-part01.json").read_text())
    (out / "card-part01.json").write_text(json.dumps({**record, "inputs_absent": [name, "torch"]}))
    assert card_parts.judge(tree, out) == [f"ran no test in part01, which had no {name}: tests/test_a.py"]
    env = {"PATH": "", name: str(tree)}
    absent = card_parts.absent_inputs(sys.executable, env, tree)
    assert name not in absent and "GPUWM_NCAR_CONUS12KM" in absent
    assert name in card_parts.absent_inputs(sys.executable, {"PATH": "", name: str(tree / "gone")}, tree)


def test_a_whole_card_file_that_is_not_on_the_device_list_is_refused(tree):
    (tree / card_parts.WHOLE_CARD).write_text("tests/test_z.py\n")
    with pytest.raises(LegRefused, match="tests/test_z.py"):
        card_parts.parts(tree)


def test_only_the_files_that_can_see_a_later_change_run_again(tree):
    def git(*what):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@localhost.invalid", "-C", str(tree), *what],
                              check=True, capture_output=True, text=True).stdout.strip()

    def commit(**files):
        for path, text in files.items():
            path = tree / path.replace("__", "/").replace("_dot_", ".")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        git("add", "-A")
        git("commit", "-qm", "x")

    def named():
        return [line.partition(": ")[2] for line in card_parts.judge(tree, out) if line.startswith("runs again")]

    (tree / ".r6-rev").unlink()
    git("init", "-q")
    commit(_dot_gitignore="out/\n", gpuwm__core__lake_dot_py="X = 1\n", gpuwm__core__rain_dot_py="SOURCE = 'rain.cu'\n",
           gpuwm__core__rain_dot_cu="x", gpuwm__run_dot_py="def go():\n    from .core import rain\n",
           tests__test_a_dot_py="from gpuwm import run\n", tests__test_b_dot_py="import gpuwm.core.lake\n",
           tests__test_c_dot_py="import json\n")
    out = tree / "out"
    _record(out, "part01", {k: (1, 0, 0) for k in "abc"}, revision=git("rev-parse", "HEAD"))
    assert card_parts.judge(tree, out) == []
    commit(CHANGELOG_dot_md="x", pyproject_dot_toml="version")
    assert card_parts.judge(tree, out) == []
    commit(tests__test_c_dot_py="import sys\n")
    assert named() == ["tests/test_c.py"]
    commit(gpuwm__core__rain_dot_cu="y")   # a kernel file: the module that names it, and what imports that inside a function
    assert named() == ["tests/test_a.py", "tests/test_c.py"]
    commit(gpuwm__core__lake_dot_py="X = 2\n")
    assert len(named()) == 3
    _record(out, "part02", {k: (1, 0, 0) for k in "abc"}, revision=git("rev-parse", "HEAD"), ended="2026-12-28T19:00:00Z")
    assert card_parts.judge(tree, out) == []
    # the record of the adjoint's own card gates, written after them: only the files that name the adjoint read it
    commit(**{card_parts.ADJOINT_PROOF.replace("/", "__").replace(".", "_dot_"): "{}"})
    assert named() == []
    commit(tests__test_b_dot_py="import gpuwm.core.lake\nfrom gpuwm.ad import doors\n")
    _record(out, "part03", {k: (1, 0, 0) for k in "abc"}, revision=git("rev-parse", "HEAD"), ended="2026-12-28T20:00:00Z")
    commit(**{card_parts.ADJOINT_PROOF.replace("/", "__").replace(".", "_dot_"): "{ }"})
    assert named() == ["tests/test_b.py"]
    commit(gpuwm__tables__new_dot_bin="x")   # named by nobody: every file
    assert len(named()) == 3


def test_long_files_and_first_files(tree):
    (tree / card_parts.SECONDS).write_text(json.dumps({"seconds": {
        "tests/test_a.py": 900, "tests/test_b.py": 800, **{f"tests/test_s{n}.py": 10 for n in range(6)}}}))
    with open(tree / card_parts.MANIFEST, "a") as handle:
        handle.write("".join(f"tests/test_s{n}.py\n" for n in range(6)))
    cut = card_parts.parts(tree, 3)
    assert ["tests/test_a.py"] in cut.values() and not any({"tests/test_a.py", "tests/test_b.py"} <= set(f) for f in cut.values())
    early = card_parts.parts(tree, 3, ["tests/test_s4.py"])
    assert early["part01"] == ["tests/test_s4.py"]
    assert sorted(n for files in early.values() for n in files) == sorted(card_parts.device_files(tree))
    with pytest.raises(LegRefused, match="tests/test_zz.py"):
        card_parts.parts(tree, 3, ["tests/test_zz.py"])


def test_a_process_gives_its_card_memory_back_between_two_files(monkeypatch, tmp_path):
    class Pool:
        held = 0

        def total_bytes(self):
            return self.held

        def free_all_blocks(self):
            self.held = 0

    pool = Pool()
    monkeypatch.setattr(card_parts, "_pool", lambda: pool)
    monkeypatch.setattr(card_parts, "_held", {"file": None, "mib": 0})
    monkeypatch.setenv(card_parts.MEMORY, str(tmp_path / "memory"))
    for node, mib in (("tests/test_a.py::test_1", 300), ("tests/test_a.py::test_2", 200), ("tests/test_b.py::test_1", 50)):
        card_parts.pytest_runtest_logstart(node, None)
        pool.held = max(pool.held, mib << 20)
        card_parts.pytest_runtest_logfinish(node, None)
    card_parts.pytest_sessionfinish(None)
    assert [json.loads(line) for line in (tmp_path / "memory").read_text().splitlines()] == [
        {"file": "tests/test_a.py", "mib": 300}, {"file": "tests/test_b.py", "mib": 50}]
