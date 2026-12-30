"""A nest that starts late inside a nest that moves is born where that nest stands then, on the ground of that place.

The run was refused: the analysis of a late nest is prepared for the place its row names, and under a moving parent that
is another place by the time it starts.
"""
from __future__ import annotations

import pytest
from test_nest_start_between_forcing_times import INNER, _case

from gpuwm.experiment import dormant_domain_ids, load_experiment

MOVES = "moves = [ { at_seconds = 1800.0, di_parent_cells = 2, dj_parent_cells = 1 } ]"
TABLE = "\n[relocation]\nenabled = true\ngrid_id = 2\n[[relocation.move]]\nat_seconds = 1800.0\ndi_parent_cells = 2\n"
SEVEN = "start_time = 2011-04-27T07:00:00"


def _tree(tmp_path, outer="", inner=SEVEN, *, table="", more=""):
    path = _case(tmp_path, outer, cadence="cadence = 1")
    path.write_text(path.read_text(encoding="utf-8") + INNER + inner + "\n" + more + table, encoding="utf-8")
    return path


@pytest.mark.parametrize("outer, table", [(MOVES, ""), ("", TABLE)])
def test_a_late_nest_inside_a_moving_one_is_born_from_it(tmp_path, capsys, outer, table):
    exp = load_experiment(_tree(tmp_path, outer, table=table))           # 07:00 is a forcing time
    nest = exp.domains[2]
    assert (nest.spawn.trigger, nest.spawn.at_s) == ("time", 3600.0)
    assert (nest.i_parent_start, nest.j_parent_start) == (20, 20)        # cells of the nest that moves
    said = capsys.readouterr().err
    assert "inside d02, which moves, so it is born from d02 as it runs then" in said
    assert "forcing time" not in said
    from gpuwm.prepared_domain_tree_forecast import _validate_delayed_prepared_geometry
    _validate_delayed_prepared_geometry(exp)
    assert dormant_domain_ids(exp) == (3,)


def test_beside_a_moving_nest_it_keeps_its_own_analysis(tmp_path, capsys):
    beside = INNER.replace("parent_id = 2", "parent_id = 1")
    path = _case(tmp_path, MOVES, cadence="cadence = 1")
    path.write_text(path.read_text(encoding="utf-8") + beside + SEVEN + "\n", encoding="utf-8")
    exp = load_experiment(path)
    assert exp.domains[2].spawn is None and exp.domains[2].start_time.hour == 7
    # A table that names no move, and a nest that itself moves: nothing around it does.
    exp = load_experiment(_tree(tmp_path, "", SEVEN + "\n" + MOVES.replace("1800", "7200")))
    assert exp.domains[2].spawn is None and exp.domains[2].start_time.hour == 7
    assert "born from" not in capsys.readouterr().err


def test_every_nest_below_a_moving_one_is_born(tmp_path):
    deeper = INNER.replace("grid_id = 3", "grid_id = 4").replace("parent_id = 2", "parent_id = 3")
    exp = load_experiment(_tree(tmp_path, MOVES, "", more=deeper + SEVEN + "\n"))
    assert exp.domains[2].spawn is None and exp.domains[2].start_time == exp.start_time
    assert exp.domains[3].spawn.at_s == 3600.0
