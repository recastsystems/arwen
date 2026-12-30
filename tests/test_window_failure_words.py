"""The failure words of two windows that step at once, read and given back when their run ends."""
from types import SimpleNamespace

import pytest

from tilestream.driver import TiledRun


class _Ledger:
    def __init__(self, bad=False):
        self.bad, self.drained, self.children = bad, 0, []

    def drain(self):
        self.drained += 1
        if self.bad:
            raise FloatingPointError("a window's own refusal")

    def detach(self, child):
        self.children.remove(child)


def _run(*own):
    run = TiledRun.__new__(TiledRun)
    domain = _Ledger()
    domain.children = list(own)
    vars(run).update(_closed=False, drain=lambda: None, _stream_ledgers=(domain, list(own)))
    return run, domain


def test_a_run_that_ends_reads_its_words_and_leaves_none_with_the_domain():
    """A nest that moves in tiles ends one run and begins another under the same ledger; without this the
    domain read two more words at every step after each move."""
    own = _Ledger(), _Ledger()
    run, domain = _run(*own)
    run.close()
    assert run.closed and domain.children == [] and [ledger.drained for ledger in own] == [1, 1]


def test_a_refusal_in_the_last_step_is_still_heard():
    run, domain = _run(_Ledger(bad=True), _Ledger())
    with pytest.raises(FloatingPointError, match="own refusal"):
        run.close()
    assert not run.closed and len(domain.children) == 2


def test_a_run_without_a_domain_ledger_closes_as_before():
    run = TiledRun.__new__(TiledRun)
    vars(run).update(_closed=False, drain=lambda: None, _stream_ledgers=None, tiles=[SimpleNamespace()])
    run.close()
    assert run.closed and run.tiles is None


def test_the_first_step_waits_for_the_card_after_every_window_and_later_steps_do_not():
    """What a scheme puts on the card in its first call has arrived before the window beside it reads it."""
    from tilestream.overlap import TablesArrive

    waits = []
    streams = [SimpleNamespace(synchronize=lambda b=b: waits.append(b)) for b in range(2)]
    arrive = TablesArrive()

    def step():
        waits.clear()
        for window in range(4):
            arrive.after_window(streams[window % 2], last=window == 3)
        return list(waits)

    assert [step() for _ in range(3)] == [[0, 1, 0, 1], [], []]
    arrive.again()          # a checkpoint was loaded: its road may use a table for the first time
    assert [step() for _ in range(2)] == [[0, 1, 0, 1], []]
