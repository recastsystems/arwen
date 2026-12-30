"""Refuse optional host allocations while keeping verification and stream ordering."""
from concurrent.futures import Future
from contextlib import nullcontext
import errno
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import optional_pinned, strip_prefetch
from gpuwm.io import checkpoint_staging


class RuntimeFault(RuntimeError):
    def __init__(self, status):
        self.status = status


def backend(failure):
    def refused(_):
        raise failure

    cuda = SimpleNamespace(
        Device=lambda _: nullcontext(), alloc_pinned_memory=refused,
        runtime=SimpleNamespace(CUDARuntimeError=RuntimeFault, getDevice=lambda: 0))
    return SimpleNamespace(cuda=cuda, uint32=np.uint32, zeros=np.zeros, asnumpy=np.copy)


@pytest.fixture(autouse=True)
def reset_warning(monkeypatch):
    monkeypatch.setattr(checkpoint_staging, "_warned", False)


@pytest.mark.parametrize("failure", [
    MemoryError(), RuntimeFault(2), OSError(errno.ENOMEM, "cannot allocate")])
def test_upload_table_falls_back_only_for_allocation_failures(failure, capsys):
    cp = backend(failure)
    for _ in range(2):
        buffer = optional_pinned.upload_buffer(cp, 16)
        host = np.frombuffer(buffer, np.uint64)
        host[:] = [0, 2**64 - 1]
        assert host.tolist() == [0, 2**64 - 1]
    assert len(capsys.readouterr().err.splitlines()) == 1


@pytest.mark.parametrize("failure", [RuntimeFault(700), OSError(errno.EIO, "io")])
def test_delayed_errors_are_not_allocation_failures(failure):
    with pytest.raises(type(failure)) as caught:
        optional_pinned.upload_buffer(backend(failure), 16)
    assert caught.value is failure


def test_thompson_verification_keeps_fortran_words_on_refusal():
    from gpuwm.core import thompson_runtime as th

    cp = backend(RuntimeFault(2))
    table = np.array([[1., -0.], [np.nan, 2.]], dtype=np.float64, order="F")
    staging = th._pinned_staging(cp, table.nbytes)
    assert staging is None
    returned = th._to_host_fortran(cp, table, staging=staging)
    assert returned.flags.f_contiguous
    assert returned.tobytes(order="F") == table.tobytes(order="F")


def test_tile_validation_still_raises_on_refused_snapshot(monkeypatch):
    from gpuwm.core import health_ledger

    cp = backend(RuntimeFault(2))
    cp.cuda.get_current_stream = nullcontext     # Nothing wrote a flag on a stream of its own.
    monkeypatch.setitem(sys.modules, "cupy", cp)
    ledger = health_ledger.HealthLedger(stream=nullcontext())
    index = ledger._slot("test")
    ledger._describe["test"] = pytest.fail
    ledger.poll()
    assert not ledger._pending and not ledger._describe

    def bad(flags):
        raise ValueError(f"weather flags {flags}")

    ledger._slots[index] = 4
    ledger._describe["test"] = bad
    with pytest.raises(health_ledger.DeferredHealthError, match="weather flags 4"):
        ledger.poll()
    assert ledger._slots[index] == 0


def test_declined_transfer_probe_uses_the_review_estimate(monkeypatch):
    from tilestream import autoplan

    cp = backend(RuntimeFault(2))
    cp.cuda.PinnedMemory = cp.cuda.alloc_pinned_memory
    monkeypatch.setitem(sys.modules, "cupy", cp)
    review = autoplan._transfer_rates(SimpleNamespace(), 699, 16)
    assert autoplan._transfer_rates(SimpleNamespace(probe_device=17), 699, 16) == review


def test_refused_extra_donor_keeps_the_one_reader(monkeypatch):
    from gpuwm import parent_strip
    from gpuwm.core import arwen_plus

    donor = object.__new__(parent_strip._Donors)
    donor.anchored = True
    donor.options = {"source_mp_physics": 8, "backend": "cuda"}
    donor.strip = SimpleNamespace(count=5, interval=45)
    series = parent_strip._Intervals(donor, {})
    monkeypatch.setattr(arwen_plus, "on", lambda *args: True)
    monkeypatch.setattr(arwen_plus, "moist_coordinates", lambda *_: True)
    monkeypatch.setattr(parent_strip, "_CLEANUP", SimpleNamespace(get=lambda: object()))

    def refuse(source):
        assert source is donor
        raise MemoryError

    monkeypatch.setattr(strip_prefetch, "_clone", refuse)
    cfg = SimpleNamespace(dt=15, run_seconds=225, mp_physics=8)
    strip_prefetch._start_readers(series, cfg)
    assert series.donors is donor


def test_speculative_failure_retries_exact_record_then_stays_serial():
    reads = []
    def read(i):
        reads.append(i)
        return i

    def refuse(i):
        raise MemoryError

    donor = SimpleNamespace(strip=None, identity=None, options={}, sides=read)
    ahead = strip_prefetch._Lookahead(donor, SimpleNamespace(sides=refuse), None, 4)
    try:
        assert ahead.sides(0) == 0
        # Lane 1 failed while reading ahead. Retry 1 after joining both lanes.
        assert ahead.sides(1) == 1
        assert ahead.pending is None and not ahead.readers
        assert ahead.sides(2) == 2
        assert reads[-2:] == [1, 2]
    finally:
        ahead.close()


def test_refused_speculative_pack_leaves_demand_upload_active():
    pending = Future()
    pending.set_exception(MemoryError())
    series = SimpleNamespace(pending=(3, object()), bounds={3: (45., 90.)},
                             pool=SimpleNamespace(submit=lambda *args: pending))
    slot = SimpleNamespace(active_host_interval_id=7)
    upload = strip_prefetch._Upload(series, slot, {}, np.empty(1, np.float32))
    state = SimpleNamespace(_lateral_boundary_device=slot,
                            lateral_boundaries=SimpleNamespace(interval_at=lambda _: object()))
    upload.enter(state, 45.)
    upload.schedule()
    assert upload.host is None and upload.future is None
    assert slot.active_host_interval_id == 7


@pytest.mark.parametrize("stage", ["pin", "lookup", "wrap", "stream", "nomap", "delayed"])
def test_fold_releases_mapped_owner_and_preserves_cuda_errors(monkeypatch, stage):
    from gpuwm.core.streaming import StreamedStability

    calls = []

    def alloc(nbytes, flags):
        if stage == "pin":
            raise RuntimeFault(2)
        assert nbytes == 32
        calls.append("allocated")
        return 91

    def pointer(address):
        assert address == 91
        if stage == "delayed":
            raise RuntimeFault(700)
        if stage == "lookup":
            raise MemoryError
        return SimpleNamespace(devicePointer=0 if stage == "nomap" else 92)

    def stream(**kw):
        if stage == "stream":
            raise RuntimeFault(2)
        return nullcontext()

    def wrap(*args, **kw):
        raise MemoryError

    runtime = SimpleNamespace(hostAllocMapped=1, hostAllocPortable=2,
                              CUDARuntimeError=RuntimeFault,
                              hostAlloc=alloc, pointerGetAttributes=pointer,
                              freeHost=lambda address: calls.append(address))
    cuda = SimpleNamespace(runtime=runtime, Stream=stream, UnownedMemory=wrap)
    monkeypatch.setitem(sys.modules, "cupy",
                        SimpleNamespace(cuda=cuda, float32=np.float32, zeros=np.zeros))
    cfg = SimpleNamespace(nx=16, ny=16, nz=4)
    run = SimpleNamespace(specs=[1])
    if stage == "delayed":
        with pytest.raises(RuntimeFault) as caught:
            StreamedStability(run, cfg)
        assert caught.value.status == 700
    else:
        observer = StreamedStability(run, cfg)
        assert observer._result_mapped_dev is None
        assert observer._mapped_host_ptr == 0
    assert calls == ([] if stage == "pin" else ["allocated", 91])


@pytest.mark.parametrize("stage", ["pin", "lookup", "submit", "event", "record", "normal"])
def test_ruc_handoff_never_retries_a_live_transfer(monkeypatch, stage):
    # The RUC implementation imports the device backend at module load.
    # Execute just its transfer helpers against an ordered CPU stream.
    import ast
    from pathlib import Path

    calls, pending = [], []
    source = Path(__file__).resolve().parents[1] / "gpuwm/core/ruc_gpu.py"
    names = {"_upload_u64_bypass_h2d", "_stage_u64"}
    helpers = [node for node in ast.parse(source.read_text()).body
               if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in helpers} == names

    def pointer(address):
        if stage == "lookup":
            raise RuntimeFault(700)
        return SimpleNamespace(devicePointer=0 if stage == "pin" else 99, type=1)

    def launch(*args):
        calls.append("submitted")
        if stage == "submit":
            raise RuntimeFault(700)

    def record(stream):
        calls.append("recorded")
        if stage == "record":
            raise KeyboardInterrupt

    def event(**kw):
        if stage == "event":
            raise RuntimeFault(2)
        return SimpleNamespace(record=record)

    runtime = SimpleNamespace(pointerGetAttributes=pointer, CUDARuntimeError=RuntimeFault)
    cuda = SimpleNamespace(runtime=runtime, Event=event)
    cp = SimpleNamespace(ndarray=np.ndarray, cuda=cuda)
    env = dict(cp=cp, np=np, _ruc_u64_copy_kernel=lambda: launch)
    exec(compile(ast.Module(body=helpers, type_ignores=[]), str(source), "exec"), env)
    stream = nullcontext()
    stream.synchronize = lambda: calls.append("fenced")
    host = np.array([1, 7], dtype=np.uint64)
    dst = SimpleNamespace(size=2, flags=np.ones(2).flags, set=lambda *a, **k: calls.append("ordinary"))
    send = env["_stage_u64"]
    if stage in ("submit", "lookup", "record"):
        with pytest.raises(KeyboardInterrupt if stage == "record" else RuntimeFault):
            send(dst, host, host, stream, pending)
        assert not pending and calls[-1] == "fenced"
        assert "ordinary" not in calls
        assert calls.count("submitted") == int(stage != "lookup")
    else:
        send(dst, host, host, stream, pending)
        if stage == "event":
            assert calls == ["submitted", "fenced"] and not pending
        else:
            assert calls == ["ordinary" if stage == "pin" else "submitted", "recorded"]
            assert len(pending) == 1 and pending[0][1] is host and pending[0][2] is host


def test_interrupted_ruc_replacement_invalidates_last_success():
    import ast
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "gpuwm/core/ruc_fused.py"
    upload, = (node for node in ast.parse(source.read_text()).body
               if isinstance(node, ast.FunctionDef) and node.name == "_upload")
    copies = []

    def send(dst, host, stream):
        copies.append(tuple(host))
        return True

    def interrupt(stream):
        raise KeyboardInterrupt

    env = {"ruc_gpu": SimpleNamespace(_upload_u64_bypass_h2d=send)}
    exec(compile(ast.Module(body=[upload], type_ignores=[]), str(source), "exec"), env)
    stream = SimpleNamespace(synchronize=lambda: None)
    dst = SimpleNamespace(data=SimpleNamespace(ptr=73))
    work = SimpleNamespace(_last_uploaded={}, staged=SimpleNamespace(record=lambda _: None))
    a = np.array([11, 12], np.uint64)
    b = np.array([21, 22], np.uint64)
    env["_upload"](work, dst, a, stream)
    env["_upload"](work, dst, a, stream)
    work.staged.record = interrupt
    with pytest.raises(KeyboardInterrupt):
        env["_upload"](work, dst, b, stream)
    work.staged.record = lambda _: None
    env["_upload"](work, dst, a, stream)
    assert copies == [(11, 12), (21, 22), (11, 12)]


@pytest.mark.parametrize("fail_second", [False, True])
def test_release_copy_fences_live_sources_and_blocks_on_pageable_rows(monkeypatch, fail_second):
    import weakref

    from gpuwm.core import build_spill, streaming
    from tilestream import gather

    pending = []
    trace = []

    class Source:
        shape = (2,)
        dtype = np.dtype(np.uint32)
        nbytes = 8

        def __init__(self, tag):
            self.tag = tag

        def get(self, *, out, stream, blocking):
            trace.append((self.tag, blocking))
            if not blocking:
                pending.append(weakref.ref(self))
            out[:] = [self.tag, 0x80000000]

    def sync():
        assert all(ref() is not None for ref in pending)
        pending.clear()
        trace.append("fence")

    def allocate(shape, dtype):
        if not trace:
            return np.empty(shape, dtype=dtype)
        if fail_second:
            raise MemoryError
        return gather._PageableOwner(shape, dtype).view(np.ndarray)

    cp = SimpleNamespace(cuda=SimpleNamespace(
        get_current_stream=lambda: SimpleNamespace(synchronize=sync)),
        get_default_memory_pool=lambda: SimpleNamespace(free_all_blocks=lambda: None))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr(build_spill, "_open", None)
    monkeypatch.setattr(streaming, "_release_resident_state_arrays", lambda state: None)
    initial = {"b": Source(1), "a": Source(2)}
    if fail_second:
        with pytest.raises(MemoryError):
            streaming._streaming_release_copy(None, initial, allocate)
        assert trace == [(1, False), "fence"]
    else:
        store = streaming._streaming_release_copy(None, initial, allocate)
        assert list(store) == ["b", "a"]
        assert store["a"].tolist() == [2, 0x80000000]
        assert store["b"].tolist() == [1, 0x80000000]
        assert trace == [(1, False), (2, True), "fence"]
    assert not pending


def test_spill_order_uses_wrapped_pointer_inside_owner():
    from gpuwm.core.streaming import _is_spilled_array

    block = SimpleNamespace(ptr=4096, nbytes=256)
    spill = SimpleNamespace(spilled=True, blocks=[block])
    for ptr in (4095, 4096, 4224, 4351, 4352):
        wrapped = SimpleNamespace(data=SimpleNamespace(mem=SimpleNamespace(ptr=ptr)))
        assert _is_spilled_array(wrapped, spill) == (4096 <= ptr < 4352)
