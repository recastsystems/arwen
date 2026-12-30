"""tools/battery/once_only.py: the order, the stop at the first red step, and what is committed.

The breakage it prevents: a record written before the one it reads, or a commit that carries another change of the
tree, is found only by the next reader, on a tree that was thought closed.
"""
import json
import subprocess

import pytest

from tools import check_doc_anchors
from tools.battery import once_only as once


def _git(root, *command):
    return subprocess.run(["git", *once.AUTHOR, *command], cwd=root, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root = tmp_path / "tree"
    root.mkdir()
    for name in ("one.txt", "two.txt", "other.txt"):
        (root / name).write_text("old\n")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "start")
    ran = []

    def step(name, red=False):
        def write(run):
            ran.append(name)
            (run.root / f"{name}.txt").write_text("new\n")
            if red:
                raise once.Red("FAILED because")
            return "written"

        def check(run):
            ran.append("check " + name)
            if red or (run.root / f"{name}.txt").read_text() != "new\n":
                raise once.Red("FAILED: stale")
            return "current"
        return once.Step(name, write, check, (), (f"{name}.txt",))
    monkeypatch.setattr(once, "ROOT", root)
    monkeypatch.setattr(once, "COMPARED", ())
    return root, ran, step, lambda *steps: monkeypatch.setattr(once, "STEPS", steps)


def test_every_step_names_records_and_tests_of_this_tree():
    names = [step.name for step in once.STEPS]
    assert len(set(names)) == len(names)
    for record in (record for step in once.STEPS for record in step.records):
        assert (once.ROOT / record).exists(), record
    for reader in (reader for step in (*once.STEPS, *once.COMPARED) for reader in (step[3] if len(step) == 5 else step[1])):
        if reader.startswith("-m "):
            assert (once.ROOT / (reader.split()[1].replace(".", "/") + ".py")).is_file(), reader
            continue
        assert (once.ROOT / "tests" / f"{reader}.py").is_file(), reader


def test_a_record_comes_after_what_it_reads():
    names = [step.name for step in once.STEPS]
    for earlier, later in (("version", "notices"), ("version", "registry"), ("version", "cli-manual"), ("registry", "history"), ("registry", "settings"), ("registry", "ground-truth"), ("registry", "composition-walk"), ("ftz-routes", "ftz-statement"),
                           ("ftz-statement", "claims"), ("citations", "claims"), ("adjoint-regional", "adjoint-gfs"), ("adjoint-gfs", "rounding"), ("claims", "list-census")):
        assert names.index(earlier) < names.index(later), (earlier, later)


def test_all_green_ends_in_one_commit_of_the_records(tree):
    root, ran, step, steps = tree
    steps(step("one"), step("two"))
    assert once.main([]) == 0
    assert ran == ["one", "two"]
    assert _git(root, "show", "--name-only", "--format=%an %ae").split() == ["gpuwm", "gpuwm@localhost.invalid", "one.txt", "two.txt"]
    assert once.main(["--check"]) == 0


def test_the_first_red_step_stops_the_writing(tree, capsys):
    root, ran, step, steps = tree
    steps(step("one", red=True), step("two"))
    assert once.main([]) == 1
    assert ran == ["one"] and "--from one" in capsys.readouterr().out
    assert _git(root, "rev-list", "--count", "HEAD").strip() == "1"
    steps(step("one"), step("two"))
    assert once.main(["--from", "one"]) == 0


def test_check_names_every_red_record_and_writes_nothing(tree, capsys):
    root, ran, step, steps = tree
    steps(step("one"), step("two"))
    assert once.main(["--check"]) == 1
    assert ran == ["check one", "check two"] and "red: one, two" in capsys.readouterr().out
    assert not _git(root, "status", "--short")


def test_a_step_left_out_is_named_and_the_end_is_red(tree, capsys):
    root, ran, step, steps = tree
    steps(step("one"), step("two"))
    assert once.main(["--without", "one"]) == 1
    assert ran == ["two"] and "red: one (left out)" in capsys.readouterr().out


def test_another_change_in_the_tree_is_not_taken_along(tree, capsys):
    root, ran, step, steps = tree
    steps(step("one"))
    (root / "other.txt").write_text("mine\n")
    assert once.main([]) == 2 and not ran
    assert "other.txt" in capsys.readouterr().out


def test_a_citation_moves_to_the_only_definition_of_its_name(tmp_path):
    (tmp_path / "docs/manual").mkdir(parents=True)
    (tmp_path / "docs/public").mkdir()
    (tmp_path / "gpuwm").mkdir()
    (tmp_path / "gpuwm/a.py").write_text("import x\n\n\ndef the_rule(a):\n    return a\n\n\nuse = the_rule(1)\n")
    page = tmp_path / "docs/manual/page.md"
    page.write_text("The `the_rule` returns it [gpuwm/a.py:1-2].\n\nBoth `the_rule` and `use_it` [gpuwm/a.py:4].\n")
    assert check_doc_anchors.repoint(tmp_path) == ["docs/manual/page.md: gpuwm/a.py:1-2 is now :4-5"]
    assert "[gpuwm/a.py:4-5]" in page.read_text()
    page.write_text("The `use_other` name [gpuwm/a.py:1].\n")
    assert not check_doc_anchors.repoint(tmp_path)


def test_the_loader_pin_moves_with_a_line_that_names_both_commits(tmp_path, monkeypatch):
    from tools.battery import once_card
    test = tmp_path / "loader_test.py"
    text = once_card.LOADER_TEST.read_text(encoding="utf-8")
    old = "0" * 64
    now = once_card._sha(once_card.ROOT / once_card.LOADER)
    pinned = text.split('"gpuwm/core/kernels/__init__.py").read_bytes()).hexdigest() == "')[1][:64]
    test.write_text(text.replace(pinned, old), encoding="utf-8")
    monkeypatch.setattr(once_card, "LOADER_TEST", test)
    monkeypatch.setattr(once_card, "_git", lambda *command: "a\nb")
    once_card._pin_loader("1" * 40, "2" * 40, 32170352)
    moved = test.read_text(encoding="utf-8")
    assert old not in moved and now in moved
    assert "0 of 32,170,352 words differ between" in moved and "# 1111111111 and 2222222222" in moved
    once_card._pin_loader("1" * 40, "2" * 40, 32170352)
    assert test.read_text(encoding="utf-8") == moved


def test_a_sealed_record_is_compared_by_its_own_command_too(tree, monkeypatch, capsys):
    root, _, step, steps = tree
    steps()
    (root / "same.py").write_text("print('GREEN: 3 records')\n")
    (root / "other.py").write_text("print('OLD mp 8'); raise SystemExit(1)\n")
    monkeypatch.setattr(once, "COMPARED", (("good", ("-m same",), "nothing"), ("bad", ("-m other",), "a card")))
    assert once.main(["--check"]) == 1
    said = capsys.readouterr().out
    assert "GREEN: 3 records" in said and "OLD mp 8" in said and said.rstrip().endswith("red: bad")


@pytest.mark.parametrize("error, native, taken", [
    ("SystemExit: 25435 of 178128 words moved; this is a numerical change, not a source transition", 0, True),
    ("SystemExit: 25435 of 178128 words moved; this is a numerical change, not a source transition", 1, False),
    ("RuntimeError: coordinate capture failed with exit 1", 0, False)])
def test_the_seal_takes_only_words_that_are_wrfs_own(tmp_path, error, native, taken):
    import json

    from tools.battery import once_card
    (tmp_path / "source-audit.json").write_text(json.dumps({
        "source_fingerprint_unchanged": True, "error": error, "native_proof": {
            "native_exact": not native, "native_different_words": native, "changed_previously_native_equal_words": 0}}))
    assert once_card.ready_to_compare(tmp_path, "coordinate") is taken
    assert not once_card.ready_to_compare(tmp_path, "acoustic")


@pytest.mark.parametrize("status, second, taken", [
    ("complete", {"arrays": 2200, "changed_arrays": 3, "pass": False}, True), ("complete", {"exit_code": 1, "pass": False}, False),
    ("refused", {"arrays": 2200, "changed_arrays": 0, "pass": True}, False)])
def test_the_seal_takes_the_drivers_only_when_every_case_ran(tmp_path, status, second, taken):
    import json

    from tools.battery import once_card
    (tmp_path / "source-audit.json").write_text(json.dumps({
        "source_fingerprint_unchanged": True, "status": status,
        "comparisons": {"horizontal-driver": {"arrays": 364, "changed_arrays": 120, "pass": False}, "vertical-driver": second}}))
    assert once_card.ready_to_compare(tmp_path, "drivers") is taken


def test_the_engine_asks_for_the_native_package_of_its_own_version_unless_that_is_said(tree, monkeypatch):
    """THE BREAKAGE (a test form of 3.1.4): the version was 3.1.4 and the pin on gpuwm-native 3.1.2."""
    import json

    root, *_ = tree
    record = root / "tools/release/carried_companions.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"gpuwm-native": "3.1.2"}))

    def say(version, pin, native):
        (root / "gpuwm-native/gpuwm_native").mkdir(parents=True, exist_ok=True)
        (root / "gpuwm-native/gpuwm_native/VERSION").write_text(native + "\n")
        (root / "pyproject.toml").write_text(f'[project]\nname = "gpuwm"\nversion = "{version}"\ndependencies = ["gpuwm-native=={pin}"]\n')

    say("3.1.4", "3.1.2", "3.1.2")
    with pytest.raises(once.Red, match="asks for gpuwm-native 3.1.2"):
        once._native_agrees(once.Run(root.parent / "s1", 1))
    once._native_agrees(once.Run(root.parent / "s2", 1, carry=("gpuwm-native",)))
    record.write_text("{}")
    say("3.1.4", "3.1.4", "3.1.4")
    once._native_agrees(once.Run(root.parent / "s3", 1))
    for number, three in enumerate((("3.1.4", "3.1.2", "3.1.4"), ("3.1.4", "3.1.4", "3.1.2"), ("3.1.5", "3.1.4", "3.1.4"))):
        say(*three)
        with pytest.raises(once.Red, match="not one version: gpuwm {}, its pin on gpuwm-native {}, gpuwm-native {}".format(*three)):
            once._native_agrees(once.Run(root.parent / f"s{4 + number}", 1))
    monkeypatch.setattr(once.shutil, "which", lambda name: None)
    with pytest.raises(once.Red, match="cargo"):
        once._version(once.Run(root.parent / "s9", 1))


def test_the_installed_native_package_is_the_one_the_engine_takes(tree, monkeypatch):
    """THE BREAKAGE: beside gpuwm-native 3.1.2 the card tables stopped in the reader, and eight rows were red without a reason."""
    root, *_ = tree
    monkeypatch.setattr(once.Run, "call", lambda run, *command: "ok")
    once._environment(once.Run(root.parent / "s1", 1))
    monkeypatch.setattr(once.Run, "call", lambda run, *command: "gpuwm-native 3.1.2 is installed, and the installed gpuwm asks for 3.1.4")
    with pytest.raises(once.Red, match="gpuwm-native 3.1.2 is installed, and the installed gpuwm asks for 3.1.4: install the two wheels"):
        once._sizes(once.Run(root.parent / "s2", 1))


@pytest.mark.parametrize("found", [{"unavailable": "no libnvrtc.so.13"}, {"version": [12, 8], "supported_architectures": [90, 100]}])
def test_rounding_is_red_without_the_compiler_in_a_pass_and_in_a_check(tree, monkeypatch, found):
    """The test of the record skips itself there, which pytest calls green."""
    run = once.Run(tree[0].parent / "s1", 1)
    monkeypatch.setattr(run, "call", lambda *words, **more: json.dumps(found))
    monkeypatch.setattr(run, "tests", lambda *files, **more: "1 skipped")
    (step,) = (step for step in once.STEPS if step.name == "rounding")
    for do in (step.write, step.check):
        with pytest.raises(once.Red, match="no NVRTC that compiles for sm_100 and sm_120"):
            do(run)


def test_a_source_that_did_not_compile_is_not_recorded(tree, monkeypatch):
    root = tree[0]
    run = once.Run(root.parent / "s1", 1)
    (root / "tools").mkdir()
    record = root / "tools/cuda_rounding_baseline.json"
    record.write_text(json.dumps({"units": {}}))
    (run.rounding / "rounding-audit-x.json").write_text("{}")

    def call(*words, **more):
        if "--update-baseline" in words:
            record.write_text(json.dumps({"units": {"kernels:a": {"coverage": "compiled"}, "kernels:b": {"coverage": "compile_failed"}}}))
        return json.dumps({"version": [13, 4], "supported_architectures": [100, 120]})

    def stale(*files, **more):
        raise once.Red("FAILED")
    monkeypatch.setattr(run, "call", call)
    monkeypatch.setattr(run, "tests", stale)
    with pytest.raises(once.Red, match="1 sources did not compile and may not be recorded: kernels:b"):
        once._rounding(run)


def test_what_the_tests_of_a_step_skipped_is_printed(tree, monkeypatch, capsys):
    run = once.Run(tree[0].parent / "s1", 1)
    monkeypatch.setattr(run, "call", lambda *words, **more: "..s\nSKIPPED [1] tests/test_x.py:3: no compiler\n2 passed, 1 skipped in 1s")
    assert run.tests("test_x") == "2 passed, 1 skipped in 1s"
    assert "SKIPPED [1] tests/test_x.py:3: no compiler" in capsys.readouterr().out


def test_a_count_that_fell_is_committed_with_the_commit_that_took_the_tests(tree):
    """The census asks why a count fell; written by hand at a closing tip, the reason was missing."""
    root, *_ = tree
    (root / "tests").mkdir()
    for name in ("test_a.py", "test_b.py"):
        (root / "tests" / name).write_text("def test_one():\n    pass\n\n\ndef test_two():\n    pass\n")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "tests")
    was = _git(root, "rev-parse", "HEAD").strip()
    (root / "tests/test_a.py").write_text("def test_one():\n    pass\n")
    _git(root, "commit", "-q", "-am", "The second door is gone")

    def census(at, **files):
        return {"recorded_at_commit": at, "legs": {"stage1": {"files": {f"tests/{name}.py": count for name, count in files.items()}}}}
    run = once.Run(root.parent / "s1", 1)
    fell = once._fell(run, census(was, test_a=2, test_b=2, test_c=4, test_d=1), census("x", test_a=1, test_b=1, test_d=3, test_e=5))
    assert len(fell) == 3 and fell[0].startswith("tests/test_a.py 2 to 1: ") and fell[0].endswith("The second door is gone")
    assert fell[1:] == ["tests/test_b.py 2 to 1: NO COMMIT OF THE FILE SAYS WHY", "tests/test_c.py 4 to none: off the stage1 list"]
    run.why = ["Files that collect fewer tests than at the last census:", *fell]
    (root / "one.txt").write_text("new\n")
    run.commit("Records")
    assert _git(root, "log", "-1", "--format=%B").splitlines()[:4] == ["Records", "", "Files that collect fewer tests than at the last census:", fell[0]]


def test_a_sum_pinned_anew_is_named_with_the_gate_that_shows_its_twin(tree, monkeypatch, capsys):
    import json

    root, *_ = tree
    path = root / "gpuwm/ad/gfs_v17/PINS.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"ice": {"file:a": "1", "file:b": "1"}, "edmf": {"file:c": "1"}, "drag": {"file:d": "1", "hexfile:e": "1"}}))

    def call(run, *command, beside=None):
        assert beside is None or command[1].endswith("pins")
        if command[-1] == "--check":
            if beside or not command[1].endswith("pins"):
                return "ice ok"
            raise once.Red(checked)
        if command[1].endswith("pins"):
            path.write_text(json.dumps({"ice": {"file:a": "1", "file:b": "2"}, "edmf": {"file:c": "1"}, "drag": {"file:d": "1", "hexfile:e": "2"}}))
            return "pinned ice, drag\nedmf NOT RE-PINNED: its twin did not load in this process (run where the hex package is importable)"
        return "wrote"
    monkeypatch.setattr(once.Run, "call", call)
    assert once._gfs_twins(once.Run(root.parent / "s1", 1)) == "1 of 3 slots pinned anew"
    assert json.loads(path.read_text())["drag"]["hexfile:e"] == "1"
    said = capsys.readouterr().out
    checked = "ice ok\nedmf NOT CHECKED: its twin did not load"
    assert once._gfs_check(once.Run(root.parent / "s2", 1)).startswith("current, but edmf NOT CHECKED")
    assert once._gfs_check(once.Run(root.parent / "s3", 1, hexcore=root)) == "every slot is current"
    checked = "ice STALE file:b\nedmf NOT CHECKED: its twin did not load"
    with pytest.raises(once.Red, match="STALE"):
        once._gfs_check(once.Run(root.parent / "s4", 1))
    assert "edmf NOT RE-PINNED" in said and "pinned anew: ice: file:b" in said and "adjoint-test --suite gfs_v17 --columns" in said


def test_the_records_of_a_card_come_after_the_commit_of_the_others_and_each_has_its_own(tree, monkeypatch, tmp_path, capsys):
    root, ran, step, steps = tree
    steps(step("one"))
    write = "import pathlib, sys; p = pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True); p.write_text('x')"
    monkeypatch.setattr(once, "CARD", (("seals", ("-c", write, "two.txt"), "Seals"),
                                       ("lists", ("-c", write, "tilestream/step_records/a.json"), "Lists")))
    assert once.main(["--card", str(tmp_path / "f")]) == 0
    said = _git(root, "log", "--format=%s", "--name-only").split("\n")
    assert [line for line in said if line][:6] == ["Lists", "tilestream/step_records/a.json", "Seals", "two.txt",
                                                   "The records of the joined tree that are made once", "one.txt"]
    monkeypatch.setattr(once, "CARD", (("seals", ("-c", "raise SystemExit(3)"), "Seals"), ("lists", ("-c", write, "other.txt"), "Lists")))
    assert once.main(["--card", str(tmp_path / "f")]) == 1
    assert (root / "other.txt").read_text() == "old\n" and "stopped at seals" in capsys.readouterr().out


def test_the_copy_lists_are_the_last_record():
    """Their sum covers the engine's texts: a record written there after them makes every list old."""
    assert [row[0] for row in once.CARD][-1] == "step records"
    assert any("-m tilestream.packed_records --check" in readers for _, readers, _ in once.COMPARED)
