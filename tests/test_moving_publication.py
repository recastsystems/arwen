"""A private moving checkpoint may finish first. Publication may not."""
import os
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from gpuwm.io.child_history import ChildHistory


@pytest.mark.parametrize("failure", [None, "history", "checkpoint", "both"])
def test_history_precedes_checkpoint_even_when_checkpoint_wins(tmp_path, failure):
    import errno
    history = ChildHistory()
    previous = tmp_path / "previous"
    previous.write_bytes(b"old")
    destination = tmp_path / "next"
    frame = Future()
    private_ready = Event()
    history._pending = frame, lambda: None

    def prepare(private):
        def write():
            private.write_bytes(b"data")
            private_ready.set()
            if failure in ("checkpoint", "both"):
                raise OSError(errno.ENOSPC, "no room")
        return write

    with ThreadPoolExecutor(1) as pool:
        publishing = pool.submit(history.staged_checkpoint(destination, prepare))
        assert private_ready.wait(5)
        assert not destination.exists() and not publishing.done()
        if failure in ("history", "both"):
            frame.set_exception(ValueError("bad history"))
            with pytest.raises(ValueError, match="bad history"):
                publishing.result(5)
        else:
            frame.set_result(None)
            if failure:
                with pytest.raises(OSError, match="no room"):
                    publishing.result(5)
            else:
                assert publishing.result(5) == destination
    history._pending = None
    history.__exit__(None, None, None)
    assert previous.read_bytes() == b"old"
    if failure:
        assert not destination.exists()
    else:
        assert destination.read_bytes() == b"data"
    assert not list(tmp_path.glob(".*.tmp.*"))


def test_private_checkpoint_fallback_with_no_history(tmp_path):
    target = tmp_path / "checkpoint"
    with ChildHistory() as history:
        assert history.staged_checkpoint(target, lambda p: lambda: p)() == target


def _crash_between_pieces(root, out):
    """Use the chain's test solver. Exit before the next piece publishes."""
    from test_downscale_carry_on import Chain, downscale
    with pytest.MonkeyPatch.context() as patch:
        chain = Chain(root, patch).frames()
        original = chain.piece

        def piece(args):
            folder = Path(args.out)
            if args.dry_run:
                return original(args)
            if folder.name == "s01":
                assert Path(args.warm_from).is_file()
                assert not list(folder.glob("wrfout*"))
                os._exit(73)
            rc = original(args)
            target, = folder.glob("gpuwmrst_*.npz")
            contents = target.read_bytes()
            target.unlink()
            frame = Future()
            with ChildHistory() as queue:
                queue._pending = frame, lambda: None

                def prepare(private):
                    def save():
                        with private.open("wb") as sink:
                            sink.write(contents)
                            sink.flush()
                            os.fsync(sink.fileno())
                        assert not target.exists()
                        frame.set_result(None)
                    return save
                assert queue.staged_checkpoint(target, prepare)() == target
            return rc

        patch.setattr(downscale, "downscale_main", piece)
        chain.call(out)


def test_carry_after_process_exit_before_next_publication(tmp_path, monkeypatch):
    from test_downscale_carry_on import Chain, _words, this_tree

    monkeypatch.setenv("GPUWM_FETCH_LOCK_ROOT", str(tmp_path / "locks"))
    chain = Chain(tmp_path, monkeypatch)
    (chain.parent / "fixed.npz").write_bytes(b"parent")
    chain.frames()
    through = tmp_path / "through"
    assert chain.call(through) == 0
    kept = tmp_path / "interrupted"
    child = subprocess.run([sys.executable, __file__, str(tmp_path), str(kept)],
                           timeout=60, capture_output=True, text=True, env=this_tree())
    assert child.returncode == 73, child.stderr
    assert chain.call(kept, "--carry-on") == 0
    assert chain.ran == [1, 2, 3]
    assert _words(kept) == _words(through)


if __name__ == "__main__":
    _crash_between_pieces(Path(sys.argv[1]), Path(sys.argv[2]))


def test_release_before_checkpoint_claim(tmp_path):
    frame = Future()
    released = Event()
    with ChildHistory() as queue:
        queue._pending = frame, lambda: None

        def prepare(private):
            def write():
                pytest.fail("a cancelled checkpoint was published")
            write.release = released.set
            return write

        action = queue.staged_checkpoint(tmp_path / "cp", prepare)
        action.release()
        assert released.is_set()
        frame.set_result(None)
    assert not list(tmp_path.iterdir())
