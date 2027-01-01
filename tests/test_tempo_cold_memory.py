"""TEMPO's column work outside the warm steps: what the start of a run takes, the run does not keep."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import column_scratch, transient_block

tempo = pytest.importorskip("gpuwm.core.arwen_plus_tempo")


@pytest.fixture
def host(monkeypatch):
    """The runtime on host arrays, with a column arena of its own; ``host.freed`` counts the pool's give-backs."""
    seen = SimpleNamespace(freed=0, arena=None)

    def borrow(nbytes):
        if seen.arena is None or seen.arena.nbytes < nbytes:
            seen.arena = np.empty(nbytes, np.uint8)
        return seen.arena[:nbytes]

    def release(device=None):
        seen.arena = None

    def free():
        seen.freed += 1

    fake = SimpleNamespace(
        float64=np.float64, cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0)),
        get_default_memory_pool=lambda: SimpleNamespace(free_all_blocks=free))
    monkeypatch.setattr(tempo, "cp", fake)
    monkeypatch.setattr(tempo._tr, "cp", fake)
    monkeypatch.setattr(tempo, "_COLD_BYTES", 1 << 20)
    monkeypatch.setattr(column_scratch, "borrow", borrow)
    monkeypatch.setattr(column_scratch, "release", release)
    monkeypatch.setattr(column_scratch, "held_bytes", lambda: 0 if seen.arena is None else seen.arena.nbytes)
    runtime = object.__new__(tempo.ArwenPlusTempoRuntime)
    runtime._arwen_ready = runtime.first_call = runtime.tiled = True
    runtime._can_use_arwen_fast = lambda *args: False
    runtime.batch = runtime.arwen_batch = 8192
    runtime.col_bytes, runtime.work_bytes = 1000, 2576
    runtime.arwen_col_bytes, runtime.arwen_work_bytes = 1000, 1544
    seen.runtime = runtime
    return seen


def test_the_analysis_gives_its_column_work_back(host, monkeypatch):
    """THE BREAKAGE: 2 GiB on a 16 GiB card, held beside the physics block for the whole run."""
    def reflectivity(self, state, cfg):
        assert 0 < self.batch < 8192 and self.batch % 32 == 0
        cols, work = self._buffers(self.batch)
        assert cols.nbytes + work.nbytes <= 1 << 20
        return "echo"

    monkeypatch.setattr(tempo._tr.TempoRuntime, "reflectivity", reflectivity)
    assert host.runtime.reflectivity(None, None) == "echo"
    assert host.arena is None and host.freed == 1 and host.runtime.batch == 8192


def test_an_arena_another_scheme_already_holds_stays(host, monkeypatch):
    column_scratch.borrow(4 << 20)
    held = host.arena
    monkeypatch.setattr(tempo._tr.TempoRuntime, "reflectivity", lambda self, state, cfg: self._buffers(self.batch))
    host.runtime.reflectivity(None, None)
    assert host.arena is held and not host.freed


@pytest.mark.parametrize("before, columns, size", [(0, 400, 1), (3, 400, 3), (0, 100, 0.3)])
def test_the_first_call_works_in_the_block_of_the_warm_steps(host, monkeypatch, before, columns, size):
    block = transient_block.TransientBlock(np)
    if before:
        block.lease("mynn", before << 20).close()
    runtime = host.runtime

    def seed(self, *args, **kwargs):
        assert 0 < self.batch < 8192 and self.batch % 32 == 0
        cols, work = self._buffers(self.batch)
        assert self._buffers(7)[0] is cols and self._buffers(7)[1] is work
        assert np.shares_memory(cols, block.buffer) and np.shares_memory(work, block.buffer)
        assert not np.shares_memory(cols, work) and (work.ctypes.data - cols.ctypes.data) % 512 == 0
        raise RuntimeError("end of the launch")

    monkeypatch.setattr(tempo._tr.TempoRuntime, "step", seed)
    with pytest.raises(RuntimeError, match="end of the launch"):
        runtime.step({"p": np.empty((2, 1, columns))}, 1.0, transient_block=block)
    assert host.arena is None and runtime.batch == 8192 and runtime._cold_buffers is None
    assert block.active is None and not block.overflow_bytes
    warm = (columns + 32) * (runtime.arwen_col_bytes + runtime.arwen_work_bytes)
    assert block.capacity <= max(before << 20, warm + (1 << 20)) and block.capacity >= size * (1 << 20)


def test_the_two_arrays_and_their_alignment_fit():
    assert tempo._tiles_that_fit(96 * 3576, 1000, 2576) == 64          # three tiles without the alignment
    assert tempo._tiles_that_fit(96 * 3576 + 512, 1000, 2576) == 96
    assert tempo._tiles_that_fit(100, 1000, 2576) == 0


def test_the_first_sizes_leave_nothing_behind(monkeypatch):
    """THE BREAKAGE: 1 GiB of binary64 columns and two volumes, kept for the one call before the first radiation."""
    from gpuwm.core import tempo
    dropped, slots = [], []

    class Runtime:
        def exner(self, pressure, output):
            output[...] = 1.0

        def gfs_radii(self, fields, land, *, exner, eff_out):
            assert land is None and not fields["qr"].any() and exner.all()
            raise RuntimeError("no room")

        def drop_radii_work(self):
            dropped.append(True)

    monkeypatch.setattr(tempo, "cp", np)
    monkeypatch.setattr(tempo, "_runtime", lambda cfg, nz: Runtime())
    volume = np.zeros((3, 2, 2), np.float32)
    state = SimpleNamespace(p=volume, total_theta=lambda: volume, effc=volume, effi=volume, effs=volume,
                            scratch=lambda *args: slots.append(args),
                            **{name: volume for name in ("qv", "qc", "qi", "qs", "ni", "nc")})
    with pytest.raises(RuntimeError, match="no room"):
        tempo.start_radii.__wrapped__(state, None)
    assert dropped == [True] and not slots
