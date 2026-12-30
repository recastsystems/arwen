"""A frame of the running forecast in shared memory, and the warm process that draws it.

What these pin: the box holds the words the file holds, for both history writers; nothing that goes wrong with a box
or with the process that draws reaches the forecast or leaves a frame without its maps; the memory is given back.
"""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime

import numpy as np
import pytest

from gpuwm import live_renderer
from gpuwm.io import frame_box
from gpuwm.io.child_history import HistoryFile
from gpuwm.io.wrfout import WrfoutWriter
from gpuwm.live_products import LiveProducts

NX, NY, NZ = 7, 5, 4
OPTIONS = dict(nx=NX, ny=NY, nz=NZ, dx=3000.0, dy=3000.0, soil_layers=4,
               global_attrs={"START_DATE": "2026-12-29_00:00:00", "DT": 15.0, "GRID_ID": 1})

pytestmark = pytest.mark.skipif(frame_box.available() is not None, reason=str(frame_box.available()))


def _fields(seed=1):
    rng = np.random.default_rng(seed)
    return {"T": rng.random((NZ, NY, NX), np.float32), "W": rng.random((NZ + 1, NY, NX), np.float32),
            "U": rng.random((NZ, NY, NX + 1), np.float32), "T2": rng.random((NY, NX), np.float32),
            "XLAT": rng.random((NY, NX), np.float32), "XLONG": rng.random((NY, NX), np.float32)}


def _by_writer(path, stamp, fields):
    with WrfoutWriter(path, field_schema=fields, **OPTIONS) as writer:
        writer.write_frame(stamp, fields)


def _by_child(path, stamp, fields):
    HistoryFile(path, stamp, dict(OPTIONS))(fields)


def _words(path):
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path) as data:
        data.set_auto_maskandscale(False)
        return ({name: (v.dimensions, v.dtype.str, v[:].tobytes()) for name, v in data.variables.items()},
                {name: np.asarray(data.getncattr(name)).tolist() for name in data.ncattrs()})


@pytest.fixture
def boxes(tmp_path):
    made = []

    def make(**options):
        folder = tmp_path / "memory"
        folder.mkdir(exist_ok=True)
        said, ready = [], []
        options = {"wants": lambda frame: True, "ready": ready.append, "say": said.append, "folder": folder,
                   **options}
        one = frame_box.arm(frame_box.FrameBoxes(**options))
        made.append(one)
        return one, ready, said, folder
    yield make
    for one in made:
        one.close()


@pytest.mark.parametrize("write", [_by_writer, _by_child])
def test_a_box_holds_the_words_of_the_file(tmp_path, boxes, write):
    one, ready, said, folder = boxes()
    run = tmp_path / "wrfout"
    for minute in (0, 15):
        write(run / f"wrfout_d01_2026-12-29_00_{minute:02d}_00", f"2026-12-29_00:{minute:02d}:00", _fields(minute))
    assert said == [] and len(ready) == 2
    for box in ready:
        (in_box, box_attrs), (in_file, file_attrs) = _words(box.path), _words(box.frame)
        assert in_box == in_file
        assert len(box_attrs.pop(frame_box.ID_ATTR)) == 32
        assert box_attrs == file_attrs
    # The run's earlier frames are found beside the box, under the folder's own name.
    beside = ready[1].path.parent
    assert beside.name == "wrfout"
    assert (beside / ready[0].frame.name).resolve() == ready[0].frame.resolve()
    for box in ready:
        box.release()
        box.release()
    one.close()
    assert list(folder.iterdir()) == [] and all(box.frame.is_file() for box in ready)


def test_a_box_closes_the_hour_of_its_run(tmp_path, boxes):
    """Counted as a series of its own, a frame in memory was drawn without the rain of its last hour."""
    from gpuwm.render import history_series_groups

    one, ready, said, _ = boxes()
    for hour in (0, 1):
        _by_writer(tmp_path / "wrfout" / f"wrfout_d01_2026-12-29_{hour:02d}_00_00", f"2026-12-29_{hour:02d}:00:00",
                   _fields())
    earlier, box = ready[1].path.with_name(ready[0].frame.name), ready[1].path
    assert earlier.resolve() == ready[0].frame.resolve()
    assert [path.name for path in box.parent.glob("wrfout_d01_*")].count(earlier.name) == 1
    assert history_series_groups([earlier, box], context_paths=[earlier]) == [([earlier, box], [earlier])]
    for box in ready:
        box.release()


def test_a_field_nobody_reads_is_left_out_and_named(tmp_path, boxes):
    one, ready, said, _ = boxes()
    one.learned(["T", "T2"], [])
    _by_writer(tmp_path / "wrfout" / "wrfout_d01_2026-12-29_00_00_00", "2026-12-29_00:00:00", _fields())
    assert ready[0].left_out == ("U", "W")
    in_box, attrs = _words(ready[0].path)
    in_file, _ = _words(ready[0].frame)
    assert attrs[frame_box.LEFT_OUT_ATTR] == "U,W"
    assert {n for n in in_file if in_file[n] != in_box[n]} == {"U", "W"}
    ready[0].release()


def test_no_box_free_leaves_the_frame_to_its_file(tmp_path, boxes):
    one, ready, said, folder = boxes(count=1)
    for minute in (0, 15, 30):
        _by_writer(tmp_path / "wrfout" / f"wrfout_d01_2026-12-29_00_{minute:02d}_00",
                   f"2026-12-29_00:{minute:02d}:00", _fields())
    assert len(ready) == 1 and one.record["from_file"] == {"busy": 2}
    assert len(said) == 1 and "still being drawn" in said[0]
    assert len(list((tmp_path / "wrfout").glob("wrfout_d01_*"))) == 3
    ready[0].release()


def test_too_little_memory_leaves_the_frame_to_its_file(tmp_path, boxes, monkeypatch):
    one, ready, said, folder = boxes()
    monkeypatch.setattr(frame_box, "_free_memory", lambda: 1 << 20)
    _by_writer(tmp_path / "wrfout" / "wrfout_d01_2026-12-29_00_00_00", "2026-12-29_00:00:00", _fields())
    assert ready == [] and one.record["from_file"] == {"memory": 1}
    assert (tmp_path / "wrfout" / "wrfout_d01_2026-12-29_00_00_00").is_file()


def test_the_memory_limit_of_a_job_counts(tmp_path, boxes, monkeypatch):
    """A box counts against the limit of the container or job; read past it, one frame got the forecast killed."""
    from functools import partial

    from gpuwm.ingest import preparation_workers

    job = tmp_path / "cgroup" / "job"
    job.mkdir(parents=True)
    (job / "memory.max").write_text(str(3 << 30))
    (job / "memory.current").write_text(str(2 << 30))
    (job / "memory.stat").write_text("inactive_file 0\n")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable: 90000000 kB\n")
    monkeypatch.setattr(preparation_workers, "host_available_bytes", partial(
        preparation_workers.host_available_bytes, root=tmp_path / "cgroup", membership="0::/job\n", meminfo=meminfo))
    one, ready, said, _ = boxes()
    _by_writer(tmp_path / "wrfout" / "wrfout_d01_2026-12-29_00_00_00", "2026-12-29_00:00:00", _fields())
    assert ready == [] and one.record["from_file"] == {"memory": 1}
    (job / "memory.max").write_text(str(8 << 30))
    _by_writer(tmp_path / "wrfout" / "wrfout_d01_2026-12-29_00_15_00", "2026-12-29_00:15:00", _fields())
    assert len(ready) == 1
    ready[0].release()


def test_boxes_filled_at_the_same_time_share_the_free_memory(tmp_path, boxes, monkeypatch):
    size = sum(values.nbytes for values in _fields().values())
    monkeypatch.setattr(frame_box, "_free_memory", lambda: frame_box._KEEP_FREE + size + size // 2)
    one, ready, said, _ = boxes()
    home = one._home

    def beside():                       # another domain's writer, while this box is chosen and not yet filled
        one._home = home
        _by_writer(tmp_path / "wrfout" / "wrfout_d02_2026-12-29_00_00_00", "2026-12-29_00:00:00", _fields())
        return home()
    one._home = beside
    _by_writer(tmp_path / "wrfout" / "wrfout_d01_2026-12-29_00_00_00", "2026-12-29_00:00:00", _fields())
    assert [box.frame.name[:10] for box in ready] == ["wrfout_d01"] and one.record["from_file"] == {"memory": 1}
    assert one._filling == 0
    ready[0].release()


@pytest.mark.parametrize("tiled", [True, False])
def test_no_box_where_the_step_waits_for_the_copy(tmp_path, boxes, monkeypatch, tiled):
    """A tiled forecast on one computer waits until its frame's borrowed arrays are read; a box would hold it up."""
    from types import SimpleNamespace

    from test_wrfout import _cpu_ticket, _manual_async_writer

    class Event:
        def record(self, stream): pass
        def synchronize(self): pass

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(Event=Event)))
    one, ready, said, _ = boxes()
    writer = _manual_async_writer(threading.Event())
    path = tmp_path / "wrfout_d01_2026-12-29_00_00_00"
    fields = {"T": np.zeros((1, 1, 1), np.float32)}
    if tiled:
        class Stream:
            def __enter__(self): return self
            def __exit__(self, *_): return False
            def wait_event(self, event): pass
        writer.stream = Stream()
        writer._admit_host_frame(path, datetime(2026, 12, 29), fields, extra_fields={}, refl_field=None,
                                 producer=Stream())
    else:                               # a frame staged off the card, which the step does not wait for
        writer._admit(_cpu_ticket(path, fields=fields))
    writer.close()
    assert path.is_file() and len(ready) == (not tiled)
    assert one.record["from_file"] == ({"the step waits": 1} if tiled else {})
    for box in ready:
        box.release()


def test_no_box_where_the_child_waits_for_its_writer(tmp_path, boxes):
    from gpuwm.io.child_history import ChildHistory

    one, ready, _, _ = boxes()
    write = HistoryFile(tmp_path / "wrfout" / "wrfout_d02_2026-12-29_00_00_00", "2026-12-29_00:00:00", dict(OPTIONS))
    with ChildHistory() as history:
        history.submit_store(_fields(), write, lambda: None)
    assert ready == [] and one.record["from_file"] == {"the step waits": 1} and write.path.is_file()


@pytest.mark.parametrize("write", [_by_writer, _by_child])
def test_whatever_breaks_in_a_box_the_frame_is_written(tmp_path, boxes, write):
    def broken(box):
        raise RuntimeError("no")

    one, _, said, folder = boxes(ready=broken)
    path = tmp_path / "wrfout" / "wrfout_d01_2026-12-29_00_00_00"
    write(path, "2026-12-29_00:00:00", _fields())
    assert path.is_file() and one.record["from_file"] == {"failed": 1} and "RuntimeError: no" in said[0]
    one.close()
    assert list(folder.iterdir()) == []


def test_boxes_of_a_killed_forecast_are_removed(tmp_path):
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    (tmp_path / f"gpuwm-frames-{gone.pid}-x").mkdir()
    (tmp_path / f"gpuwm-frames-{os.getpid()}-x").mkdir()
    (tmp_path / "another").mkdir()
    assert [p.name for p in frame_box.sweep(tmp_path)] == [f"gpuwm-frames-{gone.pid}-x"]
    assert len(list(tmp_path.iterdir())) == 2


# -- the every-frame render over it ---------------------------------------


_STOPPED = '''
import os, signal, sys, threading, time
from pathlib import Path
sys.path[:0] = {path!r}
import test_frame_box as t
from gpuwm.io import frame_box
from gpuwm.signal_report import report_on_signal

signal.signal(signal.SIGINT, signal.default_int_handler)   # a shell in the background hands it down as ignored
folder = Path(sys.argv[1])
held = []
if sys.argv[3] == "boxes":
    boxes = frame_box.arm(frame_box.FrameBoxes(wants=lambda path: True, ready=held.append, folder=folder))
    t._by_writer(folder.parent / "wrfout_d01_2026-12-29_00_00_00", "2026-12-29_00:00:00", t._fields())
    assert len(held) == 1 and list(folder.iterdir()), boxes.record
    # a map is being drawn from it, on a thread that nobody waits for
    threading.Thread(target=time.sleep, args=(60,), daemon=True).start()
with report_on_signal("gpuwm run"):
    try:
        os.kill(os.getpid(), getattr(signal, sys.argv[2]))
        time.sleep(30)
    except KeyboardInterrupt:
        sys.exit(130)
'''


@pytest.mark.parametrize("name, code", [("SIGTERM", -signal.SIGTERM), ("SIGINT", 130)])
def test_a_stopped_forecast_leaves_no_box(tmp_path, name, code):
    """THE BREAKAGE: SIGTERM, or Ctrl-C while a map was drawn, left 1.4 GB in /dev/shm until the next run with boxes."""
    script = _STOPPED.format(path=[str(Path(__file__).parent), *sys.path])
    told = {}
    for kind in ("boxes", "none"):
        folder = tmp_path / kind / "memory"
        folder.mkdir(parents=True)
        done = subprocess.run([sys.executable, "-c", script, str(folder), name, kind], capture_output=True, text=True,
                              timeout=120)
        assert done.returncode == code, done.stderr
        assert list(folder.iterdir()) == []
        # The same words with and without boxes; only the process and its memory differ.
        told[kind] = [line for line in done.stderr.splitlines() if " resident " not in line and " at pid " not in line]
    assert told["boxes"] == told["none"] and told["none"]


@pytest.mark.parametrize("name, told", [("SIGKILL", 0), ("SIGHUP", 0), ("SIGKILL", 2)])
def test_the_warm_process_clears_up_after_a_killed_forecast(tmp_path, name, told):
    """THE BREAKAGE with two words: the kernel and the watchdog each send SIGTERM, and the second ended the process while
    it waited for the forecast to be gone, so the box stayed."""
    script = f"""
import os, signal, sys, tempfile, time
from pathlib import Path
sys.path[:0] = {sys.path!r}
from gpuwm import live_renderer
from gpuwm.io import frame_box
renderers = live_renderer.Renderers()
renderers.run([sys.executable, "-m", "gpuwm.cli", "--version"], own_group=True)
root = Path(tempfile.mkdtemp(prefix=f"{{frame_box._PREFIX}}{{os.getpid()}}-", dir={str(tmp_path)!r}))
(root / "box").write_bytes(b"0" * 100)
print(renderers._idle[0].process.pid, flush=True)
for _ in range({told}):
    os.kill(renderers._idle[0].process.pid, signal.SIGTERM)
    time.sleep(1)
if "{name}" != "SIGKILL":
    signal.signal(signal.{name}, signal.SIG_DFL)            # nohup hands it down as ignored
os.kill(os.getpid(), signal.{name})
time.sleep(30)
"""
    (tmp_path / "gpuwm-frames-1-another").mkdir()   # of a forecast that runs
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120,
                          env={**os.environ, frame_box.FOLDER_ENV: str(tmp_path)})
    assert done.returncode == -getattr(signal, name), done.stderr
    until = time.monotonic() + 60
    while time.monotonic() < until and (len(list(tmp_path.iterdir())) > 1 or Path("/proc", done.stdout.strip()).exists()):
        time.sleep(0.05)
    assert [path.name for path in tmp_path.iterdir()] == ["gpuwm-frames-1-another"]
    assert not Path("/proc", done.stdout.strip()).exists()


class _Told:
    """A warm renderer that draws one picture and says what it read."""

    def __init__(self, *answers):
        self.sources, self.answers, self.closed = [], list(answers), False

    def run(self, command, **options):
        source = Path(command[command.index("--series") - 1])
        out = Path(command[command.index("--out") + 1])
        self.sources.append(source)
        code, told = self.answers.pop(0) if self.answers else (0, {"read": ["T"], "not_sent": []})
        picture = out / "d01-3km" / "2m_temperature" / "20261229" / "one.png"
        picture.parent.mkdir(parents=True, exist_ok=True)
        picture.write_bytes(b"\x89PNG " + str(len(self.sources)).encode())
        done = subprocess.CompletedProcess(command, code, f"{source}\n", "")
        done.frame_box = told
        return done

    def close(self):
        self.closed = True


def _play(tmp_path, monkeypatch, renderer, minutes=(0,), mode="memory", late=0.0, products="2m_temperature",
          publish=None):
    (tmp_path / "memory").mkdir()
    monkeypatch.setenv(frame_box.FOLDER_ENV, str(tmp_path / "memory"))
    monkeypatch.setenv(frame_box.LIVE_MAPS_ENV, mode)
    monkeypatch.setattr(live_renderer, "Renderers", lambda: renderer)
    reports, warnings = [], []
    live = LiveProducts({"run": tmp_path, "wrfout_dir": tmp_path / "wrfout", "render": tmp_path / "png",
                         "render_products": products, "publish_root": publish}, report=reports.append,
                        warn=lambda code, message, **fields: warnings.append((code, message)))
    for minute in minutes:
        path = tmp_path / "wrfout" / f"wrfout_d01_2026-12-29_00_{minute:02d}_00"
        _by_writer(path, f"2026-12-29_00:{minute:02d}:00", _fields(minute))
        time.sleep(late)
        live.frame_committed(domain=1, valid_time=datetime(2026, 12, 29, 0, minute), path=path)
    summary = live.stop(30)
    assert renderer.closed and list((tmp_path / "memory").iterdir()) == []
    return reports, warnings, summary


def test_maps_are_drawn_from_memory_and_named_after_the_file(tmp_path, monkeypatch):
    renderer = _Told()
    reports, warnings, summary = _play(tmp_path, monkeypatch, renderer, late=0.3)
    assert warnings == [] and summary["frames_in_memory"]["boxes"] == 1
    assert [source.parent.parent.parent.parent for source in renderer.sources] == [tmp_path / "memory"]
    path = tmp_path / "wrfout" / "wrfout_d01_2026-12-29_00_00_00"
    assert reports[0]["frame"] == str(path) and reports[0]["frame_size"] == path.stat().st_size
    assert reports[0]["complete"] is True and reports[0]["valid_time"] == "2026-12-29T00:00:00"


@pytest.mark.parametrize("answer", [(0, {"read": ["T"], "not_sent": ["W"]}), (-9, None)])
def test_a_box_that_could_not_serve_is_drawn_again_from_the_file(tmp_path, monkeypatch, answer):
    renderer = _Told(answer)
    reports, warnings, summary = _play(tmp_path, monkeypatch, renderer)
    path = tmp_path / "wrfout" / "wrfout_d01_2026-12-29_00_00_00"
    assert len(renderer.sources) == 2 and renderer.sources[1] == path
    assert summary["frames_in_memory"]["from_file"] == {"drawn again": 1}
    assert reports[0]["complete"] is True and warnings == []


@pytest.mark.parametrize("short", [False, True])
def test_the_headline_maps_come_first_from_memory_too(tmp_path, monkeypatch, short):
    from gpuwm.product_publish import LocalPublisher

    batches = []
    publish = LocalPublisher.publish
    monkeypatch.setattr(LocalPublisher, "publish", lambda self, source, pictures, **fields: (
        batches.append(fields["complete"]), publish(self, source, pictures, **fields))[1])
    renderer = _Told((0, {"read": ["T"], "not_sent": ["W"] if short else []}), (0, {"read": ["T", "W"], "not_sent": []}))
    reports, warnings, summary = _play(tmp_path, monkeypatch, renderer, publish=tmp_path / "www",
                                       products="all")
    assert warnings == [] and [source.name for source in renderer.sources] == ["wrfout_d01_2026-12-29_00_00_00"] * 2
    assert all((tmp_path / "memory") in source.parents for source in renderer.sources)
    # A box that could not serve them is no reason to publish what it made of them: they come with the others.
    assert batches == ([True] if short else [False, True])
    assert summary["frames_in_memory"]["from_file"] == {}


def test_the_whole_set_does_not_wait_for_the_file(tmp_path, monkeypatch):
    """THE BREAKAGE: the headline maps came from memory, then the whole set waited until the history file had landed (7 to
    20 s after the output time at 600x500), and memory was no faster than the file."""
    from gpuwm.product_publish import LocalPublisher

    batches, both = [], threading.Event()
    publish = LocalPublisher.publish

    def noted(self, source, pictures, **fields):
        batches.append((fields["complete"], [Path(picture).read_bytes() for picture in pictures]))
        return publish(self, source, pictures, **fields)

    class Slow(_Told):
        def run(self, command, **options):
            done = super().run(command, **options)
            if len(self.sources) == 2:
                both.set()                      # the whole set is drawn, over the headline picture of the same name
            return done

    monkeypatch.setattr(LocalPublisher, "publish", noted)
    commit = LiveProducts.frame_committed

    def committed(self, **fields):
        assert both.wait(10) and batches == []  # nothing is out before the file its record names
        commit(self, **fields)

    monkeypatch.setattr(LiveProducts, "frame_committed", committed)
    reports, warnings, _ = _play(tmp_path, monkeypatch, Slow(), publish=tmp_path / "www",
                                 products="all")
    assert warnings == [] and reports[0]["complete"] is True
    assert batches == [(False, [b"\x89PNG 1"]), (True, [b"\x89PNG 2"])]
    assert not list((tmp_path / "png").rglob("*.headline"))


def test_a_file_that_never_lands_holds_back_no_later_frame(tmp_path, monkeypatch):
    """THE BREAKAGE: the maps of every later frame waited until the forecast ended."""
    renderer, commit = _Told(), LiveProducts.frame_committed
    drawn = threading.Event()

    def committed(self, *, path, **fields):
        if path.name.endswith("00_00_00"):
            return                              # written, and lost before anybody heard of it
        if path.name.endswith("00_30_00"):
            assert drawn.wait(10)               # the second frame's maps are out while the forecast goes on
        commit(self, path=path, **fields)

    monkeypatch.setattr(LiveProducts, "frame_committed", committed)
    publish = LiveProducts._publish_frame
    monkeypatch.setattr(LiveProducts, "_publish_frame", lambda self, *args, **fields: (
        publish(self, *args, **fields), drawn.set())[0])
    reports, warnings, _ = _play(tmp_path, monkeypatch, renderer, minutes=(0, 15, 30))
    assert [Path(row["frame"]).name[-8:] for row in reports] == ["00_15_00", "00_30_00"]
    assert len(warnings) == 1 and "did not land" in warnings[0][1] and "00_00_00" in warnings[0][1]


def test_a_file_that_lands_after_all_is_drawn_from_the_file(tmp_path, monkeypatch):
    renderer, commit, late = _Told(), LiveProducts.frame_committed, []

    def committed(self, **fields):
        if fields["path"].name.endswith("00_00_00"):
            return late.append(fields)
        commit(self, **fields)
        for fields in late:
            commit(self, **fields)

    monkeypatch.setattr(LiveProducts, "frame_committed", committed)
    reports, _, _ = _play(tmp_path, monkeypatch, renderer, minutes=(0, 15))
    first = tmp_path / "wrfout" / "wrfout_d01_2026-12-29_00_00_00"
    assert sorted(Path(row["frame"]).name[-8:] for row in reports) == ["00_00_00", "00_15_00"]
    assert first in renderer.sources            # from the file, not from the box that nobody waited for


def _headline(tmp_path, monkeypatch, renderer, landed):
    """Both passes of one frame whose headline maps are drawn before its file lands; what was published."""
    from gpuwm.product_publish import LocalPublisher

    batches = []
    publish = LocalPublisher.publish
    monkeypatch.setattr(LocalPublisher, "publish", lambda self, source, pictures, **fields: (
        batches.append((fields["complete"], [Path(picture).read_bytes() for picture in pictures])),
        publish(self, source, pictures, **fields))[1])
    commit = LiveProducts.frame_committed
    monkeypatch.setattr(LiveProducts, "frame_committed", lambda self, **fields: landed(self, lambda: commit(self, **fields)))
    return batches, _play(tmp_path, monkeypatch, renderer, publish=tmp_path / "www", products="all")


def test_no_headline_map_is_out_when_the_file_never_lands(tmp_path, monkeypatch):
    from gpuwm import live_frames

    monkeypatch.setattr(live_frames, "_LAND_SECONDS", 0.5)
    renderer = _Told()
    batches, (reports, warnings, _) = _headline(tmp_path, monkeypatch, renderer, lambda live, commit: None)
    assert batches == [] and reports == [] and len(renderer.sources) == 2
    assert len(warnings) == 1 and "did not land" in warnings[0][1]
    assert not [path for path in (tmp_path / "png").rglob("*") if path.is_file() and path.suffix == ".png"]


def test_a_stop_between_the_two_passes_publishes_nothing(tmp_path, monkeypatch):
    from gpuwm import live_frames

    stopped = threading.Event()
    hold = live_frames.LiveFrames.when_landed

    def between(self, held, scratch, pictures, publish):
        out = hold(self, held, scratch, pictures, publish)
        self._products._abandoned = True        # the headline maps wait for the file, the whole set has not begun
        stopped.set()
        return out

    monkeypatch.setattr(live_frames.LiveFrames, "when_landed", between)
    renderer = _Told()
    batches, (reports, warnings, _) = _headline(tmp_path, monkeypatch, renderer,
                                                lambda live, commit: stopped.wait(10) and None)
    assert (batches, reports, warnings, len(renderer.sources)) == ([], [], [], 1)
    assert not list((tmp_path / "png").rglob("*.headline")) and not list((tmp_path / "png").rglob("one.png"))


@pytest.mark.parametrize("answer", [(0, {"read": ["T"], "not_sent": ["W"]}), (-9, None)])
def test_a_box_that_fails_in_the_second_pass_keeps_the_headline_maps(tmp_path, monkeypatch, answer):
    both = threading.Event()

    class Second(_Told):
        def run(self, command, **options):
            done = super().run(command, **options)
            if len(self.sources) == 2:
                both.set()
            return done

    renderer = Second((0, {"read": ["T"], "not_sent": []}), answer)
    batches, (reports, warnings, summary) = _headline(tmp_path, monkeypatch, renderer,
                                                      lambda live, commit: both.wait(10) and commit())
    file = tmp_path / "wrfout" / "wrfout_d01_2026-12-29_00_00_00"
    assert len(renderer.sources) == 3 and renderer.sources[2] == file
    assert batches == [(False, [b"\x89PNG 1"]), (True, [b"\x89PNG 3"])]
    assert warnings == [] and reports[0]["complete"] is True
    assert summary["frames_in_memory"]["from_file"] == {"drawn again": 1}


def test_it_is_off_until_it_is_asked_for(tmp_path, monkeypatch):
    monkeypatch.delenv(frame_box.LIVE_MAPS_ENV, raising=False)
    assert frame_box.live_maps() == "file" and live_renderer.make() is None
    live = LiveProducts({"run": tmp_path, "wrfout_dir": tmp_path / "wrfout", "render": tmp_path / "png",
                         "render_products": "2m_temperature"}, report=print, warn=print)
    assert frame_box._ACTIVE == () and "frames_in_memory" not in live.stop(5)


def test_the_words_that_choose(tmp_path, monkeypatch):
    renderer = _Told()
    _play(tmp_path, monkeypatch, renderer, mode="worker")
    assert renderer.sources == [tmp_path / "wrfout" / "wrfout_d01_2026-12-29_00_00_00"]
    monkeypatch.setenv(frame_box.LIVE_MAPS_ENV, "file")
    assert live_renderer.make() is None
    monkeypatch.setenv(frame_box.LIVE_MAPS_ENV, "maybe")
    with pytest.raises(ValueError, match="file, worker, memory"):
        frame_box.live_maps()


# -- the warm process -----------------------------------------------------

#: A stand-in for ``rw_wrfbatch``: the command protocol, and a process of its own for one command line.
_RENDERER = '''#!{python}
import json, os, sys
if sys.argv[1:] == ["--worker", "--commands"]:
    def say(value):
        for stream in (sys.stderr, sys.stdout):
            print("WORKER\\t" + json.dumps(value), file=stream, flush=True)
    say({{"event": "ready"}})
    for line in sys.stdin:
        args = json.loads(line)["args"]
        if "die" in args:
            os._exit(9)
        print("drew", args[-1], os.getpid())
        print("a word", file=sys.stderr)
        say({{"event": "result", "id": "frame", "exit_code": 3 if "fail" in args else 0, "box_read": ["T"],
              "box_not_sent": ["W"] if "short" in args else []}})
        if "fail" in args:
            sys.exit(3)
else:
    print("alone", sys.argv[-1])
'''


@pytest.fixture
def worker(tmp_path):
    binary = tmp_path / "renderer"
    binary.write_text(_RENDERER.format(python=sys.executable))
    binary.chmod(0o755)
    one = live_renderer._Worker()
    options = dict(capture_output=True, text=True, encoding="utf-8", errors="replace")
    one.begin()
    yield one, lambda *args, **env: one.run([binary, *args], env={**os.environ, **env}, **options)
    one.end()


def test_one_renderer_answers_every_command(worker):
    one, run = worker
    first, second = run("--store-root", "a"), run("--store-root", "b", RAYON_NUM_THREADS="1")
    assert first.stdout.split()[:2] == ["drew", "a"] and first.stderr == "a word\n"
    assert first.stdout.split()[2] == second.stdout.split()[2]
    assert run("--abi").stdout == "alone --abi\n"
    assert run("--store-root", "c", RUSTWX_UNITS="metric").stdout.split()[2] != second.stdout.split()[2]
    assert run("--store-root", "short").returncode == 0 and one.not_sent == {"W"} and one.whole


def test_a_renderer_that_breaks_costs_one_new_process(worker):
    one, run = worker
    assert run("--store-root", "fail").returncode == 3
    assert run("--store-root", "a").stdout.startswith("drew a")
    assert run("--store-root", "die").stdout == "alone die\n" and not one.whole
    assert run("--store-root", "a").stdout.startswith("drew a")


def _request(*argv):
    return [sys.executable, "-m", "gpuwm.cli", *argv]


def test_the_warm_process_gives_what_a_new_one_gives():
    renderers = live_renderer.Renderers()
    try:
        def words(done):                # the version line waits for git, a time at most
            return done.returncode, *([line for line in text.splitlines() if "source tree" not in line]
                                      for text in (done.stdout, done.stderr))

        for argv in (["render", "--help"], ["render", "a-file", "--no-such-option"]):
            warm = renderers.run(_request(*argv), own_group=True, env_overrides={"RAYON_NUM_THREADS": "1"})
            new = subprocess.run(_request(*argv), capture_output=True, text=True)
            assert words(warm) == words(new)
        assert renderers._idle[0].served == 2
    finally:
        renderers.close()


def test_a_warm_process_that_is_killed_costs_one_new_process(capsys):
    renderers = live_renderer.Renderers()
    try:
        renderers.run(_request("--version"))
        warm = renderers._idle[0]
        ask = warm.ask

        def killed(request):
            warm.process.kill()
            warm.process.wait()
            return ask(request)
        warm.ask = killed
        again = renderers.run(_request("--version"))
        assert again.returncode == 0 and again.stdout and again.warm_failed
        assert "is drawn by a new one" in capsys.readouterr().err
        assert renderers.run(_request("--version")).returncode == 0 and renderers._idle[0] is not warm
    finally:
        renderers.close()


def test_a_stop_ends_the_warm_process_and_starts_nothing(monkeypatch):
    from gpuwm import first_products

    renderers = live_renderer.Renderers()
    renderers.run(_request("--version"), own_group=True)
    warm = renderers._idle[0]
    found = []
    monkeypatch.setattr(first_products, "_run_render", lambda *a, **k: found.append("a new render"))

    def ask(request):                   # a frame that never ends
        warm.process.stdout.readline()
        raise live_renderer._Gone("it ended while it drew")
    warm.ask = ask
    ended = first_products.WorkerEnd()
    thread = threading.Thread(target=ended.run, args=(
        lambda: found.append(renderers.run(_request("--version"), own_group=True).returncode),))
    thread.start()
    while thread.ident not in first_products._RUNNING:
        time.sleep(0.01)
    renderers.close()
    assert first_products.end_render(thread, ended=ended)
    thread.join(20)
    # -9 where this test was itself started with SIGINT ignored: the stop then kills after its grace.
    assert found in ([130], [-9]) and warm.process.poll() == found[0]
