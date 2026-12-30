"""A list of a former version is not taken when any file that decides what a step reads or writes has changed.

THE BREAKAGE THIS PREVENTS: a user keeps the lists of a version in the cache.  A next version that changed only the driver
of the tiles would have taken them, and a field that its step reads would have stayed behind without a word."""
import functools
import pathlib

import pytest

from tests.test_recorded_transfers import _cfg
from tilestream import step_record as sr


class _Text:
    def __init__(self, text):
        self.text = text

    def read_bytes(self):
        return self.text


def test_one_changed_byte_in_any_of_the_files_changes_the_word():
    files, same = sr.step_files(), []
    beside = {"beside": _Text(b"beside")}
    for name, path in files.items():
        text = bytearray(path.read_bytes())
        held = sr.one_word({name: _Text(bytes(text)), **beside})
        text[len(text) // 2:len(text) // 2 + 1] = bytes([(text[len(text) // 2] + 1) % 256]) if text else b"x"
        if sr.one_word({name: _Text(bytes(text)), **beside}) == held:
            same.append(name)
    assert not same
    # A file that is gone, new or renamed counts as well.
    assert len({sr.one_word(f) for f in ({"a": _Text(b"1"), **beside}, beside, {"b": _Text(b"1"), **beside})}) == 3


@pytest.mark.parametrize("name", ["tilestream/driver.py", "tilestream/overlap.py", "tilestream/recorded_transfers.py",
                                  "tilestream/step_record.py", "gpuwm/core/streaming.py", "gpuwm/core/ruc_fused.py",
                                  "gpuwm/ingest/lateral_bc.py", "gpuwm/physics_params.py"])
def test_a_kept_list_is_not_taken_after_a_change_in_one_file(name, tmp_path, monkeypatch):
    monkeypatch.setenv(sr.FOLDER_ENV, str(tmp_path / "lists"))
    monkeypatch.setattr(sr, "engine", functools.lru_cache(maxsize=1)(sr.engine.__wrapped__))
    cfg, files = _cfg(), sr.step_files()
    key = sr.suite_key(cfg)
    sr.save({"schema": sr.SCHEMA, "suite": key, "key": sr._digest(key), "program": sr.program(),
             "kinds": dict.fromkeys(sr.wanted_kinds(cfg), {})})
    assert sr.find(cfg)[0]
    changed = tmp_path / pathlib.Path(name).name
    changed.write_bytes(files[name].read_bytes() + b"\n")
    monkeypatch.setattr(sr, "step_files", lambda: {**files, name: changed})
    sr.engine.cache_clear()          # the next version starts in a process of its own
    row, why = sr.find(cfg)
    assert row is None and "another version" in why


def test_the_named_files_are_there_and_a_new_one_counts():
    root = pathlib.Path(sr.__file__).parent
    assert not [n for n in sr.NOT_A_TILE_STEP if not (root / n).is_file()]
    assert not [n for n in sr.BESIDE_THE_ENGINE if not (root.parent / "gpuwm" / n).is_file()]
    files = sr.step_files()
    left = {p.name for p in root.glob("*.py")} - {pathlib.Path(n).name for n in files if n.startswith("tilestream/")}
    assert all(n in sr.NOT_A_TILE_STEP or n.startswith(("test_", "skeptic_")) for n in left)
