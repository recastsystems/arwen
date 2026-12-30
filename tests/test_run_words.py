"""What only one of two runs wrote is a difference, on either side."""
from pathlib import Path
import sys

import netCDF4
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/battery"))
import run_words  # noqa: E402

TIMES = ("18_00_00", "18_05_00", "18_10_00")


def run(folder, times=TIMES, without=(), lost=(), **changed):
    """A run of two domains with a history file and a checkpoint at each time; ``without``: (file, array) left out."""
    folder.mkdir()
    for domain in ("d01", "d02"):
        for time in times:
            history, mark = f"wrfout_{domain}_2024-05-21_{time}", f"gpuwmrst_{domain}_2024-05-21_{time}"
            if history not in lost:
                with netCDF4.Dataset(folder / history, "w") as f:
                    f.createDimension("x", 3)
                    for name in ("T", "CLOUDNC"):
                        if (history, name) not in without:
                            f.createVariable(name, "f4", ("x",))[:] = [1, 2, changed.get(history, 3)]
            if mark not in lost:
                arrays = {name: np.arange(4.0) + changed.get(mark, 0) for name in ("state/u", "fields/rainnc") if (mark, name) not in without}
                np.savez(folder / f"{mark}__{folder.name}.npz", __gpuwm_restart_header__=np.frombuffer(folder.name.encode(), "u1"), **arrays)
    return folder


def said(a, b, since=""):
    try:
        return run_words.compare("pair", run_words.digests(a), run_words.digests(b), since)
    except run_words.Differs as error:
        return f"RED {error}"


def test_equal_runs_are_equal(tmp_path):
    assert said(run(tmp_path / "a"), run(tmp_path / "b")) == "pair: 24 arrays, 0 differ"


LAST, MARK = "wrfout_d02_2024-05-21_18_10_00", "gpuwmrst_d01_2024-05-21_18_10_00"


@pytest.mark.parametrize("other, number", [
    (dict(without=[(LAST, "CLOUDNC")]), 1), (dict(without=[(MARK, "fields/rainnc")]), 1),       # a field
    (dict(lost=[LAST]), 2), (dict(lost=[MARK]), 2), (dict(times=TIMES[:2]), 8),                 # a file, a time
    ({LAST: 4}, 2), ({MARK: 1}, 2)])                                                            # a word, in the main domain's checkpoint too
@pytest.mark.parametrize("since", ["", "gpuwmrst_d01_2024-05-21_18_05_00__x.npz"])
def test_what_one_side_lacks_counts_whichever_side_it_is(tmp_path, other, number, since):
    a, b = run(tmp_path / "a"), run(tmp_path / "b", **other)
    assert f"RED pair: {number} of" in said(a, b, since)
    assert f"RED pair: {number} of" in said(b, a, since) or other.get("times")


def test_a_run_that_went_on_owes_only_the_later_files(tmp_path):
    a, b = run(tmp_path / "a"), run(tmp_path / "b", times=TIMES[2:])
    assert said(a, b, "gpuwmrst_d02_2024-05-21_18_05_00__x.npz") == "pair: 8 arrays, 0 differ"
    assert "RED pair: 16 of 24" in said(a, b)
    assert "RED pair: 8 of 16" in said(a, b, "2024-05-21_18:00:00")
    assert "nothing to compare" in said(a, b, "2024-05-21_18:10:00")


def test_runs_without_a_history_file_or_a_checkpoint_are_not_compared(tmp_path):
    a = run(tmp_path / "a")
    marks = [p.name.partition("__")[0] for p in a.glob("gpuwmrst*")]
    assert "0 checkpoints, nothing to compare" in said(a, run(tmp_path / "b", lost=marks))
    assert "0 history files" in said(run(tmp_path / "c", lost=[p.name for p in a.glob("wrfout*")]), a)
