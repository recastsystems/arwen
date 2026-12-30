# SPDX-License-Identifier: Apache-2.0
"""The frames a running forecast's maps are drawn from in memory, for :class:`gpuwm.live_products.LiveProducts`.

:mod:`gpuwm.io.frame_box` lays each frame down in shared memory while its file is written, :mod:`gpuwm.live_renderer`
keeps the renderer warm. This is what the every-frame render needs between them: a frame is queued when its box is
full, drawn at once, and its pictures are published when its file has landed, because the record of a frame names the
file it was drawn from. A box that could not serve (a field it did not hold, a renderer that broke) is drawn again
from the file.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import shutil
import threading
from typing import Any, Callable, Sequence

#: How long a drawn frame waits for its file once the run takes no more frames; the writers are done by then.
_LAND_SECONDS = 30.0


class Held:
    """One queued frame in memory: its box, and what its landed file adds."""

    def __init__(self, box):
        self.box = box
        self.valid_time: Any = None
        self.hour_closed_at: str | None = None
        self.landed = threading.Event()
        #: A later frame of its domain landed and this one did not: nobody waits for it any longer.
        self.lost = False


class LiveFrames:
    def __init__(self, products, *, enabled: bool):
        from gpuwm import live_renderer
        from gpuwm.io import frame_box

        self._products = products
        #: Windows noted at the time a frame was written, taken back by its commit (:meth:`LiveProducts._note`).
        self.noted: dict[Path, tuple[bool, list[Path]]] = {}
        self._held: dict[Path, Held] = {}
        self._boxes = None
        self._accepted_exit: set[int] = set()
        self._renderers = live_renderer.make() if enabled else None
        if self._renderers is None or frame_box.live_maps() != "memory" or frame_box.available() is not None:
            return
        self._boxes = frame_box.arm(frame_box.FrameBoxes(wants=self._wants, ready=self._ready))

    def render_options(self) -> dict[str, Any]:
        return {} if self._renderers is None else {"run": self._renderers.run}

    # -- the history writer's side ----------------------------------------

    def _wants(self, frame: Path) -> bool:
        """Whether this run draws ``frame`` as it lands. Every frame of every grid passes here, in time order."""
        from gpuwm.live_products import is_quicklook_frame, off_map_cadence

        run = self._products
        home = run._plan.get("wrfout_dir")
        if home is not None and Path(home).absolute() not in frame.absolute().parents:
            return False
        if is_quicklook_frame(frame) or _parsed(frame) is None:
            return False
        with run._cond:
            if run._closed:
                return False
            if frame not in self.noted:
                self.noted[frame] = (run._closes_a_window(frame), run._closing_frames(frame))
            closes = self.noted[frame][0]
            first = run._first
            if first is not None and not first.dispatched:
                return False             # the early render takes it
        # Asked already by the worker of an earlier frame, or it draws every frame.
        return not off_map_cadence(frame) and (closes or not run._windows_only)

    def _ready(self, box) -> None:
        run = self._products
        domain, valid_time = _parsed(box.frame)
        held = Held(box)
        held.valid_time = valid_time
        with run._cond:
            if run._closed:
                return box.release()
            closes, context = self.noted.get(box.frame, (True, []))
            self._held[box.frame] = held
            run._enqueue({"domain": domain, "valid_time": valid_time, "hour_closed_at": None, "frame": box.frame,
                          "context": context, "closes": closes, "held": held})

    def landed(self, frame: Path, *, valid_time, domain: int, draw: bool) -> bool:
        """One durable file; ``True`` when its maps are drawn from its box."""
        from gpuwm.product_publish import instant

        run = self._products
        with run._cond:
            self._give_up_before(frame)
            held = self._held.pop(frame, None)
            if held is None:
                return False
            self.noted.pop(frame, None)
            if run._web.cycle is None:
                run._web.cycle = instant(valid_time)
            held.valid_time = valid_time
            held.hour_closed_at = run._closed_at.pop((int(domain), instant(valid_time).isoformat()), None)
        held.landed.set()
        return True

    def _give_up_before(self, frame: Path) -> None:
        """A domain's files land in time order, so one that a later file overtook does not come.

        THE BREAKAGE: the drawing of a frame whose file never landed waited for it until the forecast ended, and held
        back the maps of every later frame. Should the file come after all, it is drawn from the file.
        """
        if _parsed(frame) is None:
            return
        for other in [path for path in self._held if path.parent == frame.parent and path.name[:11] == frame.name[:11]
                      and path.name < frame.name]:
            self._held.pop(other).lost = True

    # -- the drawing side -------------------------------------------------

    def draw_first(self, held: Held, scratch: Path, render: Callable, baselines: Sequence[Path]):
        """The headline maps of a frame from its box; ``None``: they come with the others.

        Its file may still be on its way: see :meth:`when_landed`."""
        from gpuwm.live_products import _render_was_stopped

        completed = render(held.box.path, _beside(held.box, baselines))
        if self._products._abandoned or _render_was_stopped(completed.returncode):
            return completed
        if self._fault(held.box, completed) is None:
            return completed
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True)
        return None

    def when_landed(self, held: Held, scratch: Path, pictures: Sequence[Path], publish: Callable) -> Callable[[], None]:
        """``publish(folder, pictures)`` once the frame's file has landed; the answer waits for that.

        The full render does not wait beside it: the whole of it began only at the landing, 7 to 20 s after the frame
        was in hand (600x500, 15-minute output), and memory was no faster than the file. That render writes into
        ``scratch``, so the headline maps get a folder of their own while they wait.
        """
        if held.landed.is_set():
            publish(scratch, pictures)
            return lambda: None
        folder = scratch.with_name(scratch.name + ".headline")
        shutil.rmtree(folder, ignore_errors=True)
        kept = []
        for picture in pictures:
            kept.append(folder / Path(picture).relative_to(scratch))
            kept[-1].parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(picture, kept[-1])

        def wait():
            try:
                if self._wait_landed(held):
                    publish(folder, kept)
            finally:
                shutil.rmtree(folder, ignore_errors=True)

        waiting = threading.Thread(target=wait, name="gpuwm-live-headline", daemon=True)
        waiting.start()
        return waiting.join

    def draw(self, held: Held, scratch: Path, render: Callable, baselines: Sequence[Path]):
        """The finished render of a frame from its box, once its file has landed; ``None``: draw it from the file."""
        box, run = held.box, self._products
        completed = render(box.path, _beside(box, baselines))
        told = getattr(completed, "frame_box", None)
        if told is not None:
            self._boxes.learned(told["read"], told["not_sent"])
        why = self._fault(box, completed)
        box.release()
        if run._abandoned:
            return completed
        if not self._wait_landed(held):
            if run._abandoned:
                return completed
            raise RuntimeError("its file did not land")
        if why is not None:
            shutil.rmtree(scratch, ignore_errors=True)
            scratch.mkdir(parents=True)
            self._boxes.drawn_from_file("drawn again", box.frame, why)
            again = render(box.frame, list(baselines))
            if completed.returncode and again.returncode == completed.returncode:
                self._accepted_exit.add(completed.returncode)     # the frame's own failure, not the box's
            return again
        _name_the_file(scratch, box, completed)
        return completed

    def _fault(self, box, completed) -> str | None:
        """Why the pictures of a box cannot stand for the file's, or ``None``."""
        told = getattr(completed, "frame_box", None)
        if told is not None:
            if told["not_sent"]:
                return "it was sent without " + ", ".join(told["not_sent"])
        elif box.left_out:
            return "the renderer did not say what it read"
        if completed.returncode and completed.returncode not in self._accepted_exit:
            return f"the render from memory exited {completed.returncode}"
        return None

    def _wait_landed(self, held: Held) -> bool:
        run, waited = self._products, 0.0
        while not held.landed.wait(0.25):
            if run._abandoned or held.lost:
                return False
            if run._closed:
                waited += 0.25
                if waited > _LAND_SECONDS:
                    return False
        return True

    # -- the end ----------------------------------------------------------

    def drop(self, items) -> None:
        for item in items:
            if item.get("held") is not None:
                item["held"].box.release()

    def close(self) -> None:
        if self._boxes is not None:
            self._boxes.close()
        if self._renderers is not None:
            self._renderers.close()

    def record(self) -> dict[str, Any] | None:
        """What the run's receipt says of it: the boxes, the frames that took their file, and the warm renderer."""
        if self._renderers is None:
            return None
        return {**({} if self._boxes is None else self._boxes.record),
                "renderer": dict(getattr(self._renderers, "record", {}))}


def _beside(box, baselines: Sequence[Path]) -> list[Path]:
    """The earlier frames under the names they have beside the box: one folder makes one series, and a frame under two
    names is counted twice (the snow windows of every whole hour were refused for it)."""
    return [link if (link := box.path.with_name(path.name)).exists() else path for path in baselines]


def _parsed(frame: Path) -> tuple[int, datetime.datetime] | None:
    """``(domain, valid time)`` of a ``wrfout_dNN_<time>`` name."""
    name = frame.name
    if not (name.startswith("wrfout_d") and len(name) == 30 and name[8:10].isdigit()):
        return None
    try:
        return int(name[8:10]), datetime.datetime.strptime(name[11:].replace("_", ":"), "%Y-%m-%d:%H:%M:%S")
    except ValueError:
        return None


def _name_the_file(scratch: Path, box, completed) -> None:
    """The records beside the pictures name the history file, as they do for a frame drawn from it."""
    given, real = str(box.path), str(box.frame)
    folder, real_folder = str(box.path.parent), str(box.frame.parent)
    completed.stdout = (completed.stdout or "").replace(given, real).replace(folder, real_folder)
    completed.stderr = (completed.stderr or "").replace(given, real).replace(folder, real_folder)
    for record in scratch.rglob("*.json"):
        text = record.read_text(encoding="utf-8")
        if folder in text:
            quoted = [json.dumps(word)[1:-1] for word in (given, real, folder, real_folder)]
            record.write_text(text.replace(quoted[0], quoted[1]).replace(quoted[2], quoted[3]), encoding="utf-8")
