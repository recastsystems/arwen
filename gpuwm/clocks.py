"""Time on a computer whose date is set while a forecast runs.

A computer has two clocks.  ``time.monotonic`` counts seconds and only goes forward.  The date (``time.time``, a file's
own time, a UTC time in a record) is put right by a time service, by a fraction of a second or by hours, forward and back.

So a length of time is counted with the first, never as the difference of two dates.  Where another process wrote the
date (a heartbeat, a lock, a file in a run folder), the two meet in one of the classes below.

THE BREAKAGE (30 Dec 2026, a rented computer): the date went back by 0.45 s between two steps, the second heartbeat was
dated before the first, and ``gpuwm go`` stopped a healthy forecast for it.
"""

from __future__ import annotations

import time

#: Two looks further apart than this mean that the process did not run in between: a computer that slept, a job stopped in
#: its terminal.  What it watches did not run then either, so that time counts for nothing.
WATCH_GAP_SECONDS = 90.0


class WatchClock:
    """The seconds this process has been watching: what every limit on something it watches is counted in.

    ``clock`` is the source of seconds; None reads ``time.monotonic`` as it stands at each call.
    """

    def __init__(self, clock=None):
        self._clock, self._read, self._seconds = clock, None, 0.0

    def __call__(self) -> float:
        now = time.monotonic() if self._clock is None else self._clock()
        gap = 0.0 if self._read is None else now - self._read
        self._read = now
        if 0.0 < gap <= WATCH_GAP_SECONDS:
            self._seconds += gap
        return self._seconds


class Unrenewed:
    """For how long a thing another process renews (a heartbeat, a lock) has not been renewed.

    Its date alone says so wrongly: a clock set forward makes everything look old until it is renewed, and one set back
    makes what a dead process left look new.  So the date is believed only once this process has seen no renewal for
    ``confirm`` seconds itself, and what it has seen itself counts whatever the date says.
    """

    def __init__(self, confirm: float, clock=None):
        self._confirm, self._watched = float(confirm), WatchClock(clock)
        self._mark = self._since = None

    def seconds(self, mark, dated: float | None) -> float:
        """``mark`` changes with every renewal; ``dated`` is the date of the last one, None where it has none."""
        now = self._watched()
        if self._since is None or mark != self._mark:
            self._mark, self._since = mark, now
        seen = now - self._since
        return seen if dated is None or seen < self._confirm else max(seen, time.time() - dated)


class Began:
    """When something began, for telling the files written since from older ones, and for how long ago that was.

    ``date`` is a date at which it began already, None for now.
    """

    def __init__(self, date: float | None = None):
        now, read = time.time(), time.monotonic()
        self.date = self._earliest = now if date is None else float(date)
        self._read = read - (now - self.date)

    def since(self) -> float:
        """The earliest date a file written since then can carry: also one written after the clock was set back."""
        self._earliest = min(self._earliest, time.time() - (time.monotonic() - self._read))
        return self._earliest

    def counted_on(self) -> float:
        """The date at the beginning plus the seconds since: for a deadline, which no set clock may move."""
        return self.date + (time.monotonic() - self._read)


#: The date as this process counts it on from its beginning, whatever is set meanwhile.
counted_date = Began().counted_on
