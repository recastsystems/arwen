"""Where the cards that stream one domain meet in the middle of a step.

Each card sweeps its own windows on its own thread (:mod:`tilestream.cards`). A few settings need something of the
whole domain before a window can take its step: the cloud toward the sun, the wind at every turbine. Every card brings
what its windows hold as host arrays, waits for the others and goes on with what all of them brought."""
from __future__ import annotations

import threading

#: How long a card waits for the others (as tilestream.cloud_shadow_gather): the first step may still compile.
WAIT_SECONDS = 900.0


class Meeting:
    def __init__(self, cards: int):
        self._met = threading.Barrier(int(cards))
        self._brought = [None] * int(cards)

    def _wait(self):
        from tilestream.nudging_windows import MeetingAborted
        try:
            self._met.wait(WAIT_SECONDS)
        except threading.BrokenBarrierError as exc:
            raise MeetingAborted("a card waited for the others' part of a value over the whole domain, and one of them "
                                 "did not come") from exc

    def share(self, card: int, value) -> list:
        """What every card brought to this meeting, in the order of the cards."""
        self._brought[card] = value
        self._wait()
        everybody = list(self._brought)
        # Nobody brings the next one before all have taken this one.
        self._wait()
        self._brought[card] = None
        return everybody

    def abort(self) -> None:
        self._met.abort()

    def reset(self) -> None:
        """A failed step leaves nothing for the next one."""
        if self._met.broken:
            self._met.reset()
        self._brought = [None] * len(self._brought)


def to_host(array):
    """``array`` as a host array, whichever card is in use."""
    import numpy as np

    if isinstance(array, np.ndarray):
        return array
    with array.device:
        return array.get()
