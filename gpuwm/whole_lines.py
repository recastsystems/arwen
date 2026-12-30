"""Whole lines on standard output and standard error while a second thread reports too.

THE BREAKAGE THIS PREVENTS: ``print(text, flush=True)`` hands the text and
its newline over one after the other. A line that another thread writes
between the two runs into it, and a program that reads the event stream line
by line loses both. The lines printed while a segment of a following child
starts come from a dozen modules (terrain, land cover, planner), so the
stream is what keeps them whole, not each of them.
"""

from contextlib import contextmanager
import sys
import threading


class _WholeLines:
    """``stream``, given each thread's lines in one piece, newline included."""

    def __init__(self, stream):
        self._stream = stream
        self._begun = {}                    # thread -> its line without a newline yet
        self._lock = threading.RLock()      # a signal's handler may print inside a write

    def write(self, text):
        thread = threading.get_ident()
        with self._lock:
            whole, newline, rest = (self._begun.pop(thread, "") + text).rpartition("\n")
            if rest:
                self._begun[thread] = rest
            if newline:
                self._stream.write(whole + newline)
        return len(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        """An unfinished line is shown when its writer asks for it, as on the stream itself."""
        with self._lock:
            rest = self._begun.pop(threading.get_ident(), "")
            if rest:
                self._stream.write(rest)
            self._stream.flush()

    def hand_back(self):
        with self._lock:
            for rest in self._begun.values():
                self._stream.write(rest)
            self._begun.clear()
            return self._stream

    def __getattr__(self, name):
        return getattr(self._stream, name)


@contextmanager
def whole_lines():
    """Both streams give whole lines inside; the ones from before stand again at the end."""
    ours = {name: _WholeLines(stream) for name in ("stdout", "stderr")
            if (stream := getattr(sys, name)) is not None}
    for name, stream in ours.items():
        setattr(sys, name, stream)
    try:
        yield
    finally:
        for name, stream in ours.items():
            before = stream.hand_back()
            if getattr(sys, name) is stream:
                setattr(sys, name, before)
