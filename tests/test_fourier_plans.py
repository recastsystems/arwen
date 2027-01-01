"""One thread at a time uses the card's Fourier library, and a plan goes to its next user instead of being destroyed."""
from __future__ import annotations

import gc
import re
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import fourier_plans


class Stream:
    def __init__(self, ptr):
        self.ptr, self.waited = ptr, []

    def is_capturing(self):
        return False

    def record(self):
        return f"the work of {self.ptr}"

    def wait_event(self, event):
        self.waited.append(event)


class Library:
    """Plans that count who is in the library, and how many were made."""

    def __init__(self):
        self.made, self.inside, self.most = [], 0, 0

    def plan(self, work, axes, value_type):
        assert axes == (-2, -1)
        self.made.append((tuple(work.shape), value_type))
        return self

    def __enter__(self):
        self.inside += 1
        self.most = max(self.most, self.inside)
        return self

    def __exit__(self, *raised):
        self.inside -= 1


@pytest.fixture
def library(monkeypatch):
    here, found = threading.local(), Library()
    monkeypatch.setattr(fourier_plans, "_ROWS", {})
    card = SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0), get_current_stream=lambda: here.stream,
                           Device=lambda: SimpleNamespace(synchronize=lambda: None))
    # Stand-ins: this file is run without a card.
    for name, module in (("cupy", SimpleNamespace(cuda=card)), ("cupyx", SimpleNamespace()),
                         ("cupyx.scipy", SimpleNamespace()), ("cupyx.scipy.fft", SimpleNamespace(get_fft_plan=found.plan))):
        monkeypatch.setitem(sys.modules, name, module)
    here.stream = Stream(1)
    found.here = here
    return found


def in_a_thread(work):
    failed = []

    def run():
        try:
            work()
        except BaseException as error:
            failed.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if failed:
        raise failed[0]


WORK = SimpleNamespace(shape=(25, 25))


def test_a_member_that_ended_hands_its_plan_to_the_next(library):
    """36 members on one card were lost when the second half started: the first half destroyed its plans meanwhile."""
    seen = []
    for ptr in (11, 12, 13):
        def member():
            library.here.stream = Stream(ptr)
            for _ in range(3):
                with fourier_plans.plan_of(WORK):
                    pass
            seen.append((fourier_plans.plan_of(WORK), library.here.stream))
        in_a_thread(member)
    assert library.made == [((25, 25), "C2C")] and len({id(plan) for plan, _ in seen}) == 1
    assert [stream.waited for _, stream in seen] == [[], ["the work of 11"], ["the work of 12"]]


def test_members_side_by_side_have_plans_of_their_own_and_take_turns(library):
    gate, plans = threading.Barrier(6), []

    def member(ptr):
        library.here.stream = Stream(ptr)
        plans.append(fourier_plans.plan_of(WORK))
        gate.wait()
        for _ in range(200):
            with fourier_plans.plan_of(WORK):
                pass
        gate.wait()

    threads = [threading.Thread(target=member, args=(ptr,)) for ptr in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len({id(plan) for plan in plans}) == len(library.made) == 6 and library.most == 1 and library.inside == 0


def test_an_owner_keeps_its_plans_apart_by_name_until_it_is_gone(library):
    class Owner:
        pass

    owner = Owner()
    u, v = (fourier_plans.plan_of(WORK, owner=owner, name=name) for name in "uv")
    assert u is not v and fourier_plans.plan_of(WORK, owner=owner, name="u") is u
    assert fourier_plans.plan_of(WORK) not in (u, v) and len(library.made) == 3
    del owner
    gc.collect()
    assert fourier_plans.plan_of(WORK, owner=(new := Owner()), name="t") in (u, v) and len(library.made) == 3 and new


def test_a_transform_that_fails_leaves_the_library_free(library):
    with pytest.raises(ZeroDivisionError):
        with fourier_plans.plan_of(WORK):
            1 / 0

    def member():
        library.here.stream = Stream(2)
        assert fourier_plans._LOCK.acquire(timeout=5)
        fourier_plans._LOCK.release()

    in_a_thread(member)


def test_no_member_code_transforms_outside_a_plan_of_the_pool():
    """Plans of CuPy's own cache are destroyed by the thread that ends."""
    root = Path(fourier_plans.__file__).parent
    for path in [*(root / "ensemble").glob("*.py"), *(root / "spectral_nudging").glob("*.py"), root / "da" / "perturb.py"]:
        lines = path.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines):
            if re.search(r"\b(cp|fft_xp|array_module)\.fft\.(i?r?fftn?2?)\(", line) and "np.fft" not in line:
                before = "\n".join(lines[max(0, number - 2):number])
                assert re.search(r"with (plan|self\.plans\[name\]|plan_of\(spectral\)|_transient_plan\(.*\)):|if fft_xp is np:", before), \
                    f"{path.name}:{number + 1}: {line.strip()}"
