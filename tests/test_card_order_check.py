"""The reader behind ``tools.battery.card_order.check``: made-up records, each with one answer.

The breakage prevented: a check that passes because its reader no longer sees a missing order between two streams.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "tools" / "battery" / "card_order"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"card_order_{name}", FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check = _load("check")
reader = check.reader
ONE, TWO, KERNEL, MODULE, EVENT = 0x5000_0010, 0x5000_0020, 0x6000_0010, 0x7000_0010, 0x8000_0010
BLOCK, OTHER = 0x7F00_0000_0200, 0x7F00_0000_8200


class Record:
    """Driver calls in the recorder's format, two non-blocking streams and one block of 4096 bytes to begin with."""

    def __init__(self, tmp_path):
        self.folder, self.rows, self.blocks, self.held = tmp_path, [], [], []
        self.stacks, self.names, self.sequence = [["made.py:1:make"], ["next.py:1:take"]], [f"{KERNEL} kernel {MODULE}"], 0
        self("STREAM", ONE, 1)
        self("STREAM", TWO, 1)
        self.take(BLOCK, 4096, ONE)

    def __call__(self, kind, stream=0, a=0, b=0, c=0, words=(), step=1):
        self.sequence += 1
        head = (reader.KINDS.index(kind) << 32) | len(words)
        self.rows += [head, self.sequence, step << 32, stream, a, b, c, *words]

    def take(self, address, size, stream, stack=0):
        self.blocks.append((self.sequence, address, size, stream, 1, 0, stack))

    def give_back(self, address, stream):
        self.blocks.append((self.sequence, address, 0, stream, 1, 0, 0))

    def fill(self, stream=ONE, address=BLOCK):
        self("H2D", stream, address, 4096)

    def launch(self, stream=TWO, *addresses):
        self("LAUNCH", stream, KERNEL, 1, words=addresses or (BLOCK,))

    def read(self):
        np.array(self.rows, "<u8").tofile(self.folder / "calls")
        (self.folder / "calls.names").write_text("\n".join(self.names) + "\n", encoding="utf-8")
        (self.folder / "blocks.json").write_text(json.dumps(
            {"blocks": self.blocks, "stacks": self.stacks, "held": self.held, "skipped": []}), encoding="utf-8")
        return reader.read(self.folder)

    def kinds(self):
        return "".join(sorted({found.kind for found in self.read().findings}))


@pytest.fixture
def record(tmp_path):
    return Record(tmp_path)


def _event(record):
    record("EVNEW", 0, EVENT, reader.NO_TIMING)
    record("RECORD", ONE, EVENT)


def test_a_read_behind_nothing_is_found(record):
    record.fill()
    record.launch()
    assert record.kinds() == "A"


@pytest.mark.parametrize("order, grade", [
    ("wait", "event"), ("asked", "event"), ("stop", "stop after the fill"), ("card", "stop after the fill"),
    ("late stop", "other host stop"), ("event stop", "other host stop"), ("nothing", "none")])
def test_the_order_behind_a_fill_has_a_name(record, order, grade):
    record.held.append([BLOCK, "gpuwm.core.x._TABLES", 10**6])
    record.fill()
    if order in ("wait", "asked", "event stop"):
        _event(record)
        record(*{"wait": ("WAIT", TWO, EVENT), "asked": ("EVQUERY", 0, EVENT), "event stop": ("EVSYNC", 0, EVENT)}[order])
    if order == "late stop":
        record.take(OTHER, 4096, ONE)
        record.launch(ONE, OTHER)
    if "stop" in order and order != "event stop":
        record("STSYNC", ONE)
    if order == "card":
        record("CTXSYNC")
    record.launch()
    result = record.read()
    assert [store.order for store in result.stores] == [grade]
    assert bool(result.findings) == (grade == "none")
    assert bool(check.judge(result, {}, set())) == (grade in ("none", "other host stop"))
    if grade == "other host stop":
        used = set()
        assert not check.judge(result, {"store gpuwm.core.x._TABLES": "why"}, used) and used


def test_an_event_with_timing_that_answers_done_is_luck(record):
    record.fill()
    record("EVNEW", 0, EVENT, 0)
    record("RECORD", ONE, EVENT)
    record("EVQUERY", 0, EVENT)
    record.launch()
    assert record.kinds() == "A"


def test_a_copy_without_a_stream_does_not_wait_for_a_window(record):
    record.fill()
    record.take(OTHER, 4096, ONE)
    record("COPYSYNC", 0, OTHER, 4096, BLOCK)
    assert record.kinds() == "A"


def test_the_default_stream_waits_for_blocking_streams(record):
    record("STREAM", ONE, 0)
    record.fill()
    record.take(OTHER, 4096, ONE)
    record("COPYSYNC", 0, OTHER, 4096, BLOCK)
    assert record.kinds() == ""


def test_constant_memory_is_read_by_every_launch_of_its_module(record):
    record.names.append(f"@ {OTHER} bank")
    record("GLOBAL", 0, OTHER, 256, MODULE)
    record("H2D", ONE, OTHER, 256)
    record.launch(TWO, 0x99)
    result = record.read()
    assert [found.kind for found in result.findings] == ["A"]
    assert result.stores[0].name == "constant memory bank" and result.stores[0].order == "none"


def test_constant_memory_that_came_with_the_image_needs_no_order(record):
    record.names.append(f"@ {OTHER} bank")
    record("GLOBAL", 0, OTHER, 256, MODULE)
    record.launch(ONE, 0x99)
    record.launch(TWO, 0x99)
    assert record.kinds() == ""


def test_a_table_of_addresses_leads_to_its_blocks(record):
    record.take(OTHER, 4096, ONE)
    record.fill()
    record("H2D", ONE, OTHER, 8, words=(BLOCK,))
    _event(record)
    record.fill()
    record("WAIT", TWO, EVENT)
    record.launch(TWO, OTHER)
    found, = record.read().findings
    assert found.kind == "A" and "address table" in found.second[0] and found.block.address == BLOCK


def test_a_block_given_on_while_the_old_owner_may_use_it(record):
    record.launch(ONE)
    record.give_back(BLOCK, ONE)
    record.take(BLOCK, 4096, TWO, stack=1)
    record.launch(TWO)
    assert record.kinds() == "C"


def test_a_block_used_after_it_was_given_back(record):
    record.launch(ONE)
    record.give_back(BLOCK, ONE)
    record.launch(ONE)
    assert record.kinds() == "E"


def test_written_over_and_copied_out_while_another_stream_may_use_it(record):
    record.fill()
    _event(record)
    record("WAIT", TWO, EVENT)
    record.launch(TWO)
    record.fill()
    assert record.kinds() == "F"


def test_a_table_made_by_a_kernel_counts_as_filled_by_it(record):
    record.launch(ONE)
    record.launch(TWO)
    assert record.kinds() == "A"


def _rectangle(record, stream, source, target, width=4, height=2):
    # address pairs, then count, width, height, source pitch and rows, pitch and rows, in 32-bit words
    record("LAUNCH", stream, KERNEL, 1, 7, words=(source, target, width * height, width, height, 16, 8, 16, 8))


@pytest.mark.parametrize("offset, kinds", [(16, ""), (8, "A")])
def test_rectangles_of_one_ring_block_meet_or_stand_apart(record, offset, kinds):
    record.take(OTHER, 4096, ONE)
    record.launch(ONE, OTHER)
    record("CTXSYNC")
    _rectangle(record, ONE, OTHER, BLOCK)
    _rectangle(record, TWO, BLOCK + offset, OTHER + 2048)
    assert record.kinds() == kinds


def _graph(record, body):
    record("BEGINCAP", ONE)
    body()
    record("ENDCAP", ONE, 0x91)
    record("INST", 0, 0x92, 0x91)


def test_a_fill_that_lies_in_a_graph(record):
    _graph(record, record.fill)
    record.launch()
    assert record.kinds() == "B"


def test_a_graph_that_uses_a_block_given_on(record):
    _graph(record, lambda: record.launch(ONE))
    record.give_back(BLOCK, ONE)
    record.take(BLOCK, 4096, TWO, stack=1)
    record("GRAPH", ONE, 0x92)
    assert record.kinds() == "D"


def test_a_driver_call_the_recorder_does_not_know_fails_the_check(record):
    record.names += ["# cuMemcpyDtoA_v2 3", "# cuLaunchKernel_ptsz 5", "# cuMemcpyHtoDAsync_v2_ptsz 2", "# cuEventQuery 9"]
    result = record.read()
    assert result.unseen == ["cuMemcpyDtoA_v2 3 times"]
    assert "not in the record" in check.judge(result, {}, set())[0]


def test_every_exception_gives_its_reason(tmp_path):
    assert all(check.exceptions().values())
    path = tmp_path / "exceptions.txt"
    path.write_text("A some/file.py:make H2D\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="gives no reason"):
        check.exceptions(path)


def test_the_recorder_and_the_reader_name_the_calls_in_one_order():
    text = (FOLDER / "recorder.cpp").read_text(encoding="utf-8")
    body = text[text.index("enum Kind"):text.index("};")]
    names = [word.strip(" ,\n") for word in body[body.index("{") + 1:].replace("LAUNCH = 1", "LAUNCH").split(",")]
    assert tuple(["", *names]) == reader.KINDS


def test_a_refused_graph_recording_is_recognised():
    assert check.REFUSED.findall("gpuwm: x CUDA graph capture refused at y (cudaErrorStreamCaptureInvalidated)") == [
        "graph capture refused", "cudaErrorStreamCaptureInvalidated"]
