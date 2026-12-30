"""A nest in tiles that steps with the recorded list of its physics leaves nothing of the list's check behind at a move.

The check counts, after every step, the words of the fields that stayed on the card. Its four small tables lay in the block
the nest is built in, 12 KiB in all, and the block could not go while they lived.
"""
import gc

import numpy as np
import pytest

from test_a_move_leaves_nothing_gpu import MOVES, _run

pytestmark = pytest.mark.gpu


def test_the_tables_of_the_list_go_with_the_place(monkeypatch, capfd, tmp_path):
    from tilestream import step_record, test_streamed_child
    from tilestream.recorded_transfers import RecordedInventory

    monkeypatch.setenv(step_record.FOLDER_ENV, str(tmp_path))
    monkeypatch.delenv(step_record.OFF_ENV, raising=False)
    plain, left, tables = test_streamed_child.stream_child, [], []

    def with_a_list(model):
        step_record.save(step_record.record(model.node(2).cfg.run))
        steppers = plain(model)
        assert isinstance(steppers[2].tiled_run.inventory_fn, RecordedInventory)
        return steppers

    def watch(move):
        release = move.release_outgoing

        def watched(node):
            tables.append(len(move.stream.tiled_run.inventory_fn.watch.tables))
            got = release(node)
            left.append(move.left_behind)
            return got
        move.release_outgoing = watched
        return move

    whole, _ = _run(monkeypatch, "mynn-ruc")
    gc.collect()
    monkeypatch.setattr(test_streamed_child, "stream_child", with_a_list)
    tiles, _ = _run(monkeypatch, "mynn-ruc", watch)
    assert len(tables) == len(MOVES) and min(tables) > 0, f"no step before a move used the list: {tables}"
    assert left == [0]*len(MOVES), left
    assert "nest move:" not in capfd.readouterr().err
    assert set(tiles) == set(whole)
    for key, value in whole.items():
        np.testing.assert_array_equal(tiles[key], value, err_msg=key)
