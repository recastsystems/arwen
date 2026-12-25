# SPDX-License-Identifier: Apache-2.0
"""tools/release/compare_public_surface.py names what a release dropped, and the publish step stops on it."""
import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OLD = {
    "METADATA": ["Provides-Extra: gpu", 'Requires-Dist: cupy-cuda12x[ctk]>=14; extra == "gpu"'],
    "demo/run.py": """import argparse
LIMIT = 5
def start(path, *, hours=3, _own=1):
    parser = argparse.ArgumentParser(); parser.add_argument("--hours"); parser.add_argument("--quiet")
    return {"rain_total": path, "wind": "GPUWM_DEMO_SWITCH"}
class Plan:
    steps = 3
    def go(self): pass
""",
    "demo/extra.py": "def helper(): pass\n",
    "demo/data/table.dat": "1",
}


def _load(name):
    path = ROOT / f"tools/release/{name}.py"
    if not path.is_file():
        pytest.skip("needs the source tree")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wheel(folder, version, files):
    folder.mkdir()
    path = folder / f"demo-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            if name == "METADATA":
                name, text = f"demo-{version}.dist-info/METADATA", "\n".join(["Name: demo", f"Version: {version}", *text]) + "\n\n"
            archive.writestr(name, text)
    return path


def _rows(tmp_path, new, *options):
    out = tmp_path / "rows.tsv"
    code = _load("compare_public_surface").main(["--old", str(_wheel(tmp_path / "old", "1.0", OLD)), "--new", str(
        _wheel(tmp_path / "new", "1.1", new)), "--allow", str(tmp_path / "allow.tsv"), "--out", str(out), *options])
    return code, {tuple(line.split("\t")[:2]) for line in out.read_text().splitlines()}


def test_the_same_files_drop_nothing(tmp_path):
    assert _rows(tmp_path, OLD) == (0, set())


def test_everything_a_user_could_call_is_named_when_it_goes(tmp_path):
    new = {
        "METADATA": ["Provides-Extra: gpu", 'Requires-Dist: cupy-cuda12x>=14; extra == "gpu"'],
        "demo/run.py": """import argparse
def start(path):
    parser = argparse.ArgumentParser(); parser.add_argument("--hours")
    return {"wind": path}
class Plan:
    def go(self): pass
""",
    }
    code, rows = _rows(tmp_path, new)
    assert code == 1
    assert rows == {
        ("requirement", "demo[gpu] -> cupy-cuda12x[ctk]"), ("module", "demo.extra"), ("name", "demo.run.LIMIT"),
        ("member", "demo.run.Plan.steps"), ("parameter", "demo.run.start(hours)"), ("option", "demo.run --quiet"),
        ("word", "--quiet"), ("word", "rain_total"), ("word", "GPUWM_DEMO_SWITCH"), ("environment", "GPUWM_DEMO_SWITCH"),
        ("file", "demo/data/table.dat")}


def test_only_an_item_agreed_by_name_and_reason_may_go(tmp_path):
    new = {name: text for name, text in OLD.items() if name != "demo/data/table.dat"}
    (tmp_path / "allow.tsv").write_text("# agreed\nfile\tdemo/data/table.dat\tnothing reads it\n")
    assert _rows(tmp_path, new)[0] == 0
    (tmp_path / "allow.tsv").write_text("file\tdemo/data/table.dat\t\n")
    for name in ("old", "new"):
        for path in (tmp_path / name).iterdir():
            path.unlink()
        (tmp_path / name).rmdir()
    with pytest.raises(SystemExit, match="is not kind"):
        _rows(tmp_path, new)


def test_the_publish_step_stops_on_a_dropped_item(tmp_path):
    preflight = _load("publish_preflight")
    packet = tmp_path / "packet"
    packet.mkdir()
    for name in ("gpuwm-9.9.9-py3-none-any.whl", "gpuwm_native-9.9.9-py3-none-win_amd64.whl", "gpuwm-9.9.9.tar.gz", "NOTICE"):
        (packet / name).write_bytes(b"")
    seen = []
    assert preflight.nothing_dropped(tmp_path, packet, lambda argv: seen.append(argv) or 0).name.endswith(".tsv")
    assert [Path(v).name for v in seen[0][seen[0].index("--new") + 1:]] == [
        "gpuwm-9.9.9-py3-none-any.whl", "gpuwm-9.9.9.tar.gz", "gpuwm_native-9.9.9-py3-none-win_amd64.whl"]
    with pytest.raises(preflight.SomethingDropped, match="lacks something"):
        preflight.nothing_dropped(tmp_path, packet, lambda argv: 1)
