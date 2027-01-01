"""Run a standalone CUDA child from archived gpuwm/WRF parent history.

This is gpuwm's native offline-nest driver.  It consumes ordinary parent
history plus authoritative source-physics evidence, performs SINT cold-start
and lateral-boundary preparation, destroys any need for a live parent, and
advances only the requested child on the GPU.  It never invokes WPS,
``real.exe``, ``wrf.exe``, or ``ndown.exe``.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass, replace
from datetime import timedelta
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Mapping

import numpy as np

from gpuwm.ingest import host_arrays

from gpuwm.io import ncdata as netCDF4
from gpuwm import downscale_pricing
from gpuwm.core import streaming
from gpuwm.core.build_spill import BuildSpill, available_host_bytes
from tilestream.hoststore import HostStoreError
from gpuwm.aerosol_source_receipt import aerosol_source_report_entry
from gpuwm.config import (
    load_history_selection,
    radiation_scheme_ids,
    soil_layer_count,
)
from gpuwm.io.history_selection import HISTORY_VOCABULARY
from gpuwm.physics_registry import consumer_rows_by_selector
from gpuwm.io.wrfout import INITIAL_CONDITION_GLOBAL_ATTRS
from gpuwm.explain import warn
from gpuwm.core.microphysics_transition import TRANSITION_ORDER
from gpuwm.offline_child import (
    CHILD_REPORT_PIPELINE,
    DERIVED_CHILD_SURFACE_CAVEAT,
    PARENT_SCHEME_CONTRACT,
    OfflineChildContractError,
    OfflineChildPlacement,
    adapt_child_acoustics,
    bind_parent_physics_from_gpuwm_restart,
    bind_parent_physics_from_wrf_namelist,
    build_offline_child_domain_state,
    build_offline_lateral_boundaries,
    child_epssm_is_auto,
    child_mosaic_landuse,
    child_mosaic_refusal,
    child_surface_requirement,
    derive_child_surface_from_parent,
    child_inherits_parent_levels,
    interpolate_parent_initial_state,
    les_child_regime,
    open_parent_history,
    read_child_surface_state,
    require_child_host_room,
    require_child_motion_room,
    require_offline_child_root_forcing,
    require_runnable_child_radiation_from_archive,
    reserve_output_root,
    resolve_child_run_config,
    child_mixing_config,
    child_mixing_operator,
    resolve_child_streaming_options,
    validate_parent_history,
)


_PROJECTION_ATTRS = (
    "MAP_PROJ", "TRUELAT1", "TRUELAT2", "STAND_LON", "MOAD_CEN_LAT",
    "CEN_LAT", "CEN_LON", "POLE_LAT", "POLE_LON",
)

_CAPABILITIES = {
    "schema": "gpuwm-offline-child-capabilities-v1",
    "runner": "gpuwm.offline_child_run",
    "status": "IMPLEMENTED_UNVERIFIED",
    "explicit_expert_consent_required": False,
    "parent_producers": ["gpuwm", "stock-wrf"],
    "minimum_parent_frames": 2,
    "physics_evidence": ["gpuwm-restart", "wrf-namelist"],
    # DERIVED from the registry's consumers.offline_child rows, the same
    # source gpuwm.offline_child.OFFLINE_CHILD_MP_PHYSICS is built from, so
    # the capability receipt users read cannot disagree with the gate.
    "same_scheme_mp_physics": sorted(
        int(mp) for mp, row in
        consumer_rows_by_selector("microphysics", "offline_child").items()
        if row.get("same_scheme") is True),
    # A child of a DIFFERENT scheme is converted by the online nest edge's
    # own contract and kernel (gpuwm/core/microphysics_transition.py), run
    # on the archived parent's grid before interpolation, for every ordered
    # pair of these schemes; the one edge without a contract is mp=0 at
    # either end (gpuwm.offline_child.offline_cross_scheme_refusal).
    "cross_scheme_transitions": {
        "mp_physics": sorted(int(mp) for mp in PARENT_SCHEME_CONTRACT),
        "policy": "gpuwm.core.microphysics_transition (the online nest "
                  "edge contract and kernel, run on the parent archive)",
        "order": TRANSITION_ORDER,
    },
    # A child may carry its OWN eta ladder, deeper than the archived
    # parent's, when it declares one (``eta_levels`` in the child config,
    # written by ``gpuwm downscale --child-levels``).  The remap is
    # conservative in dry mass and every water substance
    # (gpuwm/vertical_remap.py) and runs once at preparation on the host; the
    # integration loop is unchanged.  p_top/hybrid_opt/etac stay shared with
    # the parent -- that is what gives the two ladders coincident endpoints.
    "vertical_remapping": "conservative-offline-prepare",
    # A child builds and runs on its OWN static geography by default
    # (gpuwm/offline_child_geography.py: WRF ndown's blend_terrain and
    # rebalance, every frame); --parent-terrain keeps the parent's
    # interpolated terrain, which is what every child ran before.
    "terrain_policy": "child-own-static-geography",
    "terrain_policies": ["child-own-static-geography",
                         "sint-parent-inherited"],
    "forecast_backend": "cuda",
    "preprocess_backends": ["cuda", "cpu"],
    "output_ownership": "create-only",
    # Davies clock bind era: the standalone child binds a DomainClock to
    # its external LBC mirror, so boundary consumers take WRF's
    # post-increment dtbc recurrence exactly like the production tree
    # root (gpuwm/ingest/lateral_bc.py bind_lateral_boundary_clock).
    "boundary_clock_semantics": "wrf-dtbc-bound",
    # Full-physics children (LSM/surface-layer/PBL) take a child-grid
    # surface source when one is given (--child-surface-from, the
    # ndown-equivalent contract, higher fidelity) and otherwise derive
    # one from the parent's own history through WRF's nest-birth
    # operators; mp-only children run without either.
    "full_physics_surface_source":
        "child-grid-file-or-parent-history-interpolated",
    # ``[tiles]`` in the child config: this route wires a streamed-domain
    # builder, so it HONORS the block rather than refusing it.  A child
    # refined out of an archived parent is the domain most likely to outgrow
    # the card it is being run on, and until this it was the one route that
    # could not ask to stream -- the RunConfig schema refused the table
    # outright as unknown.
    "tiles": "honored",
    # A stopped child continues from its own newest checkpoint into the
    # same output folder (--restart; gpuwm.offline_child_resume): the
    # engine's restore into the re-prepared child, frames before the
    # checkpoint kept.
    "restart": "own-checkpoint-continuation",
}


def _strict_json(document, **options) -> str:
    """One document as JSON a strict reader can open.

    WHAT BREAKAGE THIS PREVENTS (gate law).  ``NaN`` is not a JSON token:
    RFC 8259 has no spelling for it, and ``JSON.parse``, ``serde_json``,
    ``encoding/json`` and ``jq`` all reject a document carrying one,
    while Python's ``json`` writes and reads it by default.  A document
    written from this module could therefore be opened by the tree that
    wrote it and by nothing else -- and the outcome that writes the most
    of them is the one whose readings are exactly the ones that went.
    ``allow_nan=False`` is this tree's own convention for a receipt
    (``gpuwm/background_contract.py``, ``gpuwm/branch.py``,
    ``gpuwm/case_catalog.py``, ``gpuwm/certify/band.py``,
    ``gpuwm/certify/verdict.py``).

    Its REFUSAL is the wrong outcome here: these documents are written on
    the way out of a run that has already failed, and losing the whole
    report to save one number inverts what the report is for.  So a
    non-finite value that still reaches this function -- a health
    record's own CFL through the layer-geometry channel, a mean over no
    samples -- is written as ``null``, which every reader has, and the
    document stays strict.  The health readings never take that route:
    they arrive in the carrying shape :func:`child_health_log_fields`
    gives them, a number or ``null`` beside a state word.
    """

    try:
        return json.dumps(document, allow_nan=False, **options)
    except ValueError:
        # Written permissively, read back with every non-finite token
        # mapped to null, written strictly.  Token-level, so a numpy
        # float that ``default=`` resolved is covered by the same pass.
        relaxed = json.loads(json.dumps(document, default=_jsonable),
                             parse_constant=lambda _token: None)
        return json.dumps(relaxed, allow_nan=False, **options)


def _log(event: str, **values) -> None:
    # The history writer can announce an analysis while the solver
    # reports another event. Write the newline with its JSON as one unit.
    stream = sys.stdout
    if stream is not None:
        stream.write(_strict_json({"event": event, **values}, sort_keys=True) + "\n")
        stream.flush()


from gpuwm.first_products import DEFAULT_WAIT_SECONDS as _EARLY_RENDER_WAIT

def renderer_missing_remedy() -> str:
    """One sentence for the two doors that ask it (this runner at admission and
    gpuwm downscale before it opens a frame), so they cannot drift apart."""
    from gpuwm.native_package import program_command

    return ("The Rust renderer is unavailable, so this child's products cannot be "
            f"drawn. Next: {program_command('rw_wrfbatch')}, then repeat this command. Use "
            "--render-products none to run the child without pictures.")


class ChildStopped(SystemExit):
    """A stop asked for with SIGTERM, raised where the child was.

    THE BREAKAGE: ``gpuwm downscale`` tells a
    reader to stop it with SIGTERM when Ctrl-C cannot reach it, the page
    follows its own Ctrl+C with SIGTERM a minute later, and the child had
    no handler for it: the process died at the default disposition, exit
    143, with no line printed, no event, no ``report.json``, no banner and
    a run manifest carrying only its start, so every reader of the folder
    saw a run that was still going.  :func:`stop_on_signal` raises this
    instead, and the child's stop path records the stop.

    A ``SystemExit``, so nothing between the signal and that path that
    catches ``Exception`` can swallow it, and a door that does not catch
    it exits with ``128 +`` the signal: 143 for SIGTERM, the status a
    shell reports for a process SIGTERM killed.
    """

    def __init__(self, signal_number: int):
        self.signal_number = int(signal_number)
        try:
            self.signal_name = signal.Signals(self.signal_number).name
        except ValueError:
            self.signal_name = f"signal {self.signal_number}"
        super().__init__(128 + self.signal_number)

    def __str__(self) -> str:
        return f"stopped by {self.signal_name}"


#: How many :func:`stop_on_signal` blocks are open: the ``gpuwm
#: downscale`` door opens one and the child it runs opens another, and
#: only the outer one installs anything.
_STOP_DEPTH = 0


def _raise_stop(signal_number, _frame) -> None:
    raise ChildStopped(signal_number)


@contextlib.contextmanager
def stop_on_signal(command: str = "gpuwm downscale"):
    """A stop signal ends this child through its stop path, and says so.

    SIGTERM is turned into :class:`ChildStopped`, raised where the child
    was, exactly as Python turns SIGINT into ``KeyboardInterrupt``; the
    child's stop path (:func:`_record_stop`) then writes the stop into
    the event stream, ``report.json``, the banner and the run manifest.
    Both signals are reported on stderr first by the same report the
    supervisor installs (:func:`gpuwm.signal_report.report_on_signal`),
    in its wording for a door whose runs are stopped this way.

    A disposition somebody else set is left alone: SIGTERM is taken only
    from its default, and a SIGINT a shell set to ignore stays ignored.
    Restored on the way out, because tests and embedders call the door
    repeatedly in one interpreter.  Nested blocks install once.
    """

    global _STOP_DEPTH
    if _STOP_DEPTH:
        yield
        return
    from gpuwm.signal_report import report_on_signal

    replaced = None
    number = getattr(signal, "SIGTERM", None)
    try:
        if number is not None and signal.getsignal(number) is signal.SIG_DFL:
            signal.signal(number, _raise_stop)
            replaced = signal.SIG_DFL
    except (ValueError, OSError):
        # Not the main thread, or no signal support here: the child
        # runs exactly as it did before this existed.
        replaced = None
    _STOP_DEPTH += 1
    try:
        with report_on_signal(command, stoppable=True):
            yield
    finally:
        _STOP_DEPTH -= 1
        if replaced is not None:
            try:
                signal.signal(number, replaced)
            except (ValueError, OSError):
                pass


@contextlib.contextmanager
def _stop_signals_held():
    """While a stop is being recorded, a second stop signal is absorbed.

    The run is already stopping, and the recording takes a few seconds
    at most (the renders are ended on a 2 s grace).  A second Ctrl-C or
    SIGTERM landing in the middle of it used to raise again inside the
    code writing the banner and the report, leaving half of them.
    SIGKILL still ends the process at once, which is what the desktop
    sends 5 s after its stop.
    """

    held = []
    for name in ("SIGINT", "SIGTERM"):
        number = getattr(signal, name, None)
        if number is None:
            continue
        try:
            earlier = signal.getsignal(number)
            if earlier is signal.SIG_IGN or earlier is None:
                continue
            signal.signal(number, lambda _number, _frame: None)
        except (ValueError, OSError):
            continue
        held.append((number, earlier))
    try:
        yield
    finally:
        for number, earlier in held:
            try:
                signal.signal(number, earlier)
            except (ValueError, OSError):
                pass


class _ChildProgress:
    """The offline child's own run manifest and native event stream.

    A child used to publish ``report.json`` at the end and a stream of
    ``{"event": ...}`` lines on stdout, and nothing bound those lines to
    the process that wrote them.  No run browser could show a downscale
    in flight, and a finished one could not be listed beside the
    forecasts it came from.

    So this publishes THE SAME TWO RECEIPTS every other ArWen run
    publishes -- ``gpuwm.run-manifest.v1`` beside the frames and
    ``gpuwm.run-plan.event.v1`` in ``events.jsonl`` -- rather than
    inventing a third progress shape for one route.  Every existing
    reader (the controller's local progress reader, the desktop's live
    view) then works on a child unchanged, and the stream is mirrored to
    stdout so the job log keeps the lines it always had.

    Every method is a no-op until :meth:`start` has run, so a refusal
    raised before the contracts pass still costs nothing.
    """

    def __init__(self) -> None:
        self.events = None
        self.checkpoints = None
        self.manifest_path = None
        self.run_id = None
        self.outdir = None
        #: The plan the child's pictures are drawn from -- the very dict
        #: :func:`gpuwm.go_cli._render_stage` is handed, so the early
        #: render and the finalize one cannot drift apart in what they
        #: draw or where they put it.  ``None`` when no products were
        #: asked for.
        self.render_plan = None
        self._stage = None
        #: The stage the stream last opened, whichever way it was opened
        #: (the forecast loop emits its own ``stage_started``), so a stop
        #: can say where it landed.
        self._current_stage = None
        self._stage_phases: list[str] = []
        self._stage_started_wall = None
        self._started_wall = time.perf_counter()
        self._first_products = None
        self._first_products_seconds = None
        #: Every frame after the analysis, drawn as it lands
        #: (:mod:`gpuwm.live_products`), armed beside the early render.
        self._live_products = None
        #: The any-point column store, written as frames land (:mod:`gpuwm.live_columns`).
        self._columns = None
        #: Which of the child's frames carry the 3-D state, from its own [output]
        #: (:class:`gpuwm.live_columns.StateFrames`); ``None`` takes every frame.
        self.columns_frames = None
        #: How far the forecast got, from the last progress sample that
        #: carried a step number.  ``None`` until the first one, which
        #: is the state a child refused before its first step is in --
        #: and the banner says so rather than quoting a zero nobody
        #: measured.
        self._stopped = None
        #: The history frames this run has committed, in order, named
        #: for the banner a stopped run leaves.
        self._frames: list[str] = []
        #: The domain a coarse progress sample is attributed to.  A
        #: child is one domain and :meth:`start` learns which.
        self._root_domain = 1
        #: Set by :class:`gpuwm.runplan._GoObserver`, which is what the
        #: shared render stage reports through on every route.
        self._render_summary = None

    def start(self, *, outdir: Path, child_config: Path, ratio: int,
              start_time, parent: dict, name: str) -> None:
        from datetime import datetime, timezone
        import uuid

        from gpuwm import proc_identity, runplan
        from gpuwm.supervisor import atomic_write_json

        self.outdir = Path(outdir)
        events_path = self.outdir / "events.jsonl"
        # The stream first: the manifest names this file, and a reader
        # that finds the manifest must find the file it points at.
        self.events = runplan.EventStream(events_path)
        self.run_id = f"downscale-{uuid.uuid4().hex}"
        config = Path(child_config).resolve()
        document = {
            "schema": runplan.MANIFEST_SCHEMA,
            "name": name,
            "route": "downscale",
            "run_id": self.run_id,
            "pid": os.getpid(),
            # With its creation time, so a reader can tell this run from a
            # later program given the same pid (see gpuwm.proc_identity).
            "process": proc_identity.identify(os.getpid()),
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            # A child's "plan" IS its configuration: this route has no
            # run-plan document, and the reader's binding is the same
            # one either way -- name the source and hash it.
            "plan_source": f"gpuwm downscale {config}",
            "plan_sha256": _sha256(config),
            "run_dir": str(self.outdir),
            "outputs_dir": str(self.outdir),
            "events_path": str(events_path),
            "events_schema": runplan.EVENT_SCHEMA,
            # No supervisor heartbeat on this route.  Null rather than a
            # path to a file nothing writes: a reader that opened it
            # would wait forever for a first sample.
            "progress_path": None,
            "start_time": start_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "parent": dict(parent),
        }
        self.manifest_path = self.outdir / runplan.MANIFEST_FILENAME
        atomic_write_json(self.manifest_path, document)
        self.emit("resolved_plan", config_source=str(config),
                  config_sha256=document["plan_sha256"])

    def emit(self, event: str, **fields) -> None:
        # Read on the way past, because this is the one funnel every
        # route's events go through: the forecast loop emits
        # ``model_progress`` straight through here, and a banner written
        # on a failure path cannot ask a loop that already unwound how
        # far it got.
        if event == "model_progress":
            self._note_progress(fields)
        elif event == "stage_started":
            self._current_stage = fields.get("stage")
        elif event == "output_committed":
            path = fields.get("path")
            if path is not None:
                self._frames.append(Path(str(path)).name)
        if self.events is not None:
            self.events.emit(event, **fields)

    def _note_progress(self, fields) -> None:
        """Keep the last sample that names a STEP.

        The render stage's coarse heartbeat emits the same tag with a
        model clock and no step (:meth:`stage_progress`), and taking it
        would leave a stopped forecast reporting the render's second as
        the second it stopped at.

        The two SECONDS stay real and the two COUNTS stay integers.  A
        step count carried as a float reaches the banner as a float and
        was printed as one, which is how the sentence a reader opens
        after losing a forecast came to hold a mantissa.
        """

        if fields.get("outer_step") is None:
            return

        def number(key):
            value = fields.get(key)
            return None if value is None else float(value)

        def count(key):
            value = fields.get(key)
            return None if value is None else int(float(value))

        self._stopped = {"model_seconds": number("model_seconds"),
                         "run_seconds": number("run_seconds"),
                         "step": count("outer_step"),
                         "total_steps": count("total_steps")}

    def failed(self, error: BaseException | None = None, *,
               stage: str = "forecast") -> None:
        """This run failed.  Both callers of that sentence reach here.

        The runner's progress protocol calls ``failed()`` with no
        argument -- :meth:`gpuwm.runplan.RunObserver.failed` takes none,
        and :meth:`gpuwm.runplan._GoObserver.failed` forwards to it --
        while this module's own exit paths call it with the exception
        they caught.  A signature that took only the second spelling
        made this object incompatible with the very surface it is handed
        to, and the incompatibility was reachable: it is a
        ``TypeError`` raised on a failure path, which is where a
        readable message matters most.
        """

        if error is None:
            self.emit("failed", stage=stage)
            return
        # ONE SENTENCE, the same one the banner and the report's
        # ``failure.summary`` carry, with the class name in front.  This
        # message is what a run view puts on one line, and a whitespace
        # join of the whole exception turned a multi-paragraph refusal --
        # a survey block, a table of health checks, a command to type --
        # or a contract error's paragraphs into 1,600 characters of prose
        # with the sentence that matters buried at the front of it.
        # :func:`_stop_reason` chooses the sentence (a refusal's own
        # ``summary`` where it composed one, the first sentence of the
        # text otherwise); the whole text is in ``report.json`` under
        # ``failure.message``, so nothing is lost by saying it once here.
        body = _stop_reason(error)
        message = " ".join(f"{type(error).__name__}: {body}".split())
        self.emit("failed", stage=stage, message=message[:1600])

    # -- the run-plan observer surface the shared render stage drives --
    #
    # `gpuwm.runplan._finish_render` is the finalize render EVERY other
    # route uses, and it reports through `_GoObserver`, which asks its
    # observer for exactly these five things.  Supplying them here is
    # what lets a child's pictures be drawn by that function rather than
    # by a second render stage written for this route -- two renderers
    # for one product set is how a downscaled run ends up drawing a
    # different catalog, into a different folder, than the forecast it
    # was cut from.

    def warn(self, code: str, message: str, **fields) -> None:
        self.emit("warning", code=code, message=message, **fields)

    def stage_progress(self, *, phase: str, elapsed_seconds: float,
                       model_seconds: float, status=None) -> None:
        """One coarse sample from a stage that runs out of process.

        :meth:`gpuwm.runplan._GoObserver.stage_heartbeat` calls this
        whenever the running stage's progress file carries a model
        clock, so an observer that lacks it raises ``AttributeError``
        out of a heartbeat -- inside the render stage of a finished
        forecast.

        Spelled as :meth:`gpuwm.runplan.RunObserver.stage_progress`
        spells it, down to ``source``: one event tag, one field set, so
        a reader of a downscaled run's stream and a reader of a
        forecast's are the same reader.
        """

        speed = (round(model_seconds / elapsed_seconds, 4)
                 if elapsed_seconds > 0.0 and model_seconds > 0.0 else None)
        self.emit("model_progress", domain=self._root_domain,
                  model_seconds=float(model_seconds),
                  wall_seconds=round(float(elapsed_seconds), 6),
                  speed_x=speed, step_ms=None, phase=phase,
                  status=status, source="stage_progress_file")

    def enter_stage(self, stage: str, *, phase: str | None = None) -> None:
        """Close whatever stage is open and open ``stage``.

        Re-entering the open stage is a no-op, exactly as
        :meth:`gpuwm.runplan.RunObserver.enter_stage` treats it: the
        finalize render is announced by its caller AND by the stage
        hook, and one render is one ``stage_started``.
        """

        if stage == self._stage:
            return
        self.finish_stage()
        self._stage = stage
        self._stage_phases = [] if phase is None else [phase]
        self._stage_started_wall = time.perf_counter()
        fields = {"stage": stage}
        if phase is not None:
            fields["phase"] = phase
        self.emit("stage_started", **fields)

    def finish_stage(self, **fields) -> None:
        """Close the open stage, carrying the render summary on finalize."""

        if self._stage is None:
            return
        stage, started = self._stage, self._stage_started_wall
        self._stage = None
        if stage == "finalize" and self._render_summary is not None:
            fields.setdefault("render_summary", self._render_summary)
        self.emit("stage_finished", stage=stage,
                  wall_seconds=round(time.perf_counter() - started, 6),
                  phases=list(self._stage_phases), **fields)

    def arm_render(self, *, outdir, render_products, parent_frame=None) -> dict | None:
        """Arm this child's pictures: the plan and the renders that use it.

        The plan is built ONCE, here, and every render reads it: the
        early render of the analysis frame, the render of every later
        frame as it lands, and the finalize one
        :func:`_finish_child_render` runs.  ``render_products`` absent
        or ``none`` arms nothing and leaves :attr:`render_plan` ``None``,
        which is the single answer to "does this run draw?".

        That second answer is not decided here.  This door hands the
        plan to :func:`gpuwm.first_products.arm`, which is where the
        whole decision lives for every door, so a route cannot grow a
        second answer to "did this run ask for pictures".

        THE DEFECT THE SECOND RENDER CLOSES: only the analysis frame was
        drawn while the child ran, and every other frame waited for the
        forecast to end.  Measured on a 250 m child: its second frame
        landed at 10:40 and was drawn at 13:16, with every other hour,
        and the run emitted no ``live_products_ready`` while the forecast
        it was cut from emitted 12.  The run-plan route draws each frame
        as it lands (:class:`gpuwm.live_products.LiveProducts`); a child
        now gets the same object, on the same plan, sharing bounded slots
        with an exclusive early render, and the finalize
        render draws only what it cannot prove was drawn.

        Both renders start in a process group of their own
        (``own_group``), because this child ends them itself when it is
        stopped (:meth:`halt_renders`).  In the child's group, the Stop
        that the desktop and the terminal send to the whole group killed
        a render mid-organisation, and the child published what it had
        staged.
        """

        from gpuwm.first_products import arm
        from gpuwm.live_products import (LiveProducts, early_render_runner,
                                          shared_render_slots)

        root = Path(outdir)
        plan = {"run": root, "wrfout_dir": root,
                "render": root / "png",
                "render_products": str(render_products)}
        slot, early_slot = shared_render_slots()
        trigger = arm(plan, report=self._first_products_ready,
                      warn=self.warn, runner=early_render_runner,
                      slot=early_slot, own_group=True)
        if trigger is None:
            self.render_plan = None
            return None
        if parent_frame is not None:
            # The parent run's shared small-grid colour scales, before the
            # first frame is drawn, so the child's maps and its parent
            # nest's compare colour for colour (gpuwm.colour_scales).
            from gpuwm.colour_scales import seed_from_parent
            try:
                seed_from_parent(parent_frame, plan["render"])
            except OSError as error:
                self.warn("colour_scales_not_seeded",
                          f"the parent run's colour scales were not copied: {error}")
        self.render_plan = plan
        self._first_products = trigger
        self._live_products = LiveProducts(
            plan, report=self._live_products_ready, warn=self.warn,
            first=trigger, slot=slot, own_group=True)
        return self.render_plan

    @property
    def first_products(self):
        """The armed early render, read by the finalize stage."""

        return self._first_products

    @property
    def first_products_seconds(self) -> float | None:
        """Time to first plot, or ``None`` if no early render published."""

        return self._first_products_seconds

    @property
    def live_products(self):
        """The render of every frame as it lands, read by finalize."""

        return self._live_products

    def stop_live_products(self, *, halt: bool = False) -> dict | None:
        """Stop drawing frames as they land.

        ``halt`` is a stopped run: nothing queued is drawn and the render
        in flight is ended.  Otherwise the queue is finished first, which
        a child that failed on its own still gets, so the frames it wrote
        before the failure are pictures too.  The finalize stage
        stops it itself (:func:`gpuwm.go_cli._render_stage`).
        """

        self.stop_columns(halt=halt)
        live = self._live_products
        if live is None:
            return None
        return live.halt() if halt else live.stop()

    def stop_columns(self, *, halt: bool = False) -> None:
        """Settle column receipts before publishing the terminal event.

        Columns run even without pictures. Leaving them to close() put a
        columns_written event after the stop and abandoned no-picture passes.
        """
        # A stop can interrupt the final join. Keep the worker reachable
        # by _record_stop until the join has actually returned.
        columns = self._columns
        if columns is not None:
            try:
                s = columns.halt() if halt else columns.stop()
                self._columns = None
                #: Read by the finished child (:func:`_finish_child_render`): an hour still missing fails it.
                self.columns_summary = None if halt else s
                self.emit("columns_written", files=s["files"], bytes=s["bytes"], seconds=s["seconds"],
                          failed=len(s["failed"]), out=s["out"], missing=s.get("missing"))
            except Exception as error:  # noqa: BLE001 - the store's own failure is said; the child goes on
                self._columns = None
                self.warn("columns_not_written", str(error))

    def _column_frame(self, fields, *, final=False) -> None:
        """The child's any-point column store (rw-store v2), written beside its frames for every output hour."""
        try:
            if self._columns is None and self.outdir is not None:
                from gpuwm.live_columns import LiveColumns, columns_enabled
                if not columns_enabled():
                    return
                self._columns = LiveColumns(Path(self.outdir) / "columns", warn=self.warn,
                                            frames=self.columns_frames,
                                            say=lambda line: print(f"gpuwm downscale: {line}", flush=True))
            if self._columns is not None:
                self._columns.frame_committed(domain=int(fields["domain"]), valid_time=fields["valid_time"],
                                              path=fields["path"], final=final)
        except Exception as error:  # noqa: BLE001 - telemetry never fails
            self.warn("columns_not_written", f"committed frame could not be queued: {error}",
                      frame=str(fields.get("path")))

    def halt_renders(self) -> bool:
        """End every render this child started, for a stop.

        Nothing queued is drawn and nothing more is published; the early
        render, the render of the frame that landed last and the
        finalize render in flight are each ended rather than waited for
        (:meth:`gpuwm.first_products.FirstProducts.halt`,
        :meth:`gpuwm.live_products.LiveProducts.halt`,
        :func:`gpuwm.go_cli.end_stage_processes`), because the desktop
        kills a stopped run 5 s after asking and the stop still has to be
        written down.  The every-frame render is closed first and joined
        last: its worker may be waiting on the early render, which is
        ended in between.

        ``True`` once no render of this run is running, which is what
        licenses tidying the picture folder
        (:func:`gpuwm.first_products.discard_stopped_render`).
        """

        from gpuwm.go_cli import end_stage_processes

        first = self._first_products
        live = self._live_products
        if live is not None:
            live.halt(timeout=0)
        ended = True
        if first is not None:
            ended = first.halt() and ended
        if live is not None:
            live.halt()
            ended = not live.running and ended
        self.stop_columns(halt=True)
        return end_stage_processes() and ended

    def stopped(self, *, stage: str, message: str, signal_name: str,
                exit_code: int) -> None:
        """This run was stopped by request.  The stream's last word.

        The run-plan vocabulary's own spelling of a stop, which every
        reader already keys on: a ``failed`` event carrying
        ``interrupted: true`` and the exit code
        (:func:`gpuwm.runplan.execute_plan` writes the same fields, and
        the page reads that pair as Stopped).  A tag of its own would be
        a line no existing reader recognises as the end of a run.

        THE BREAKAGE: a Stop from the desktop or
        the terminal was published as ``failed`` with the message
        ``KeyboardInterrupt: KeyboardInterrupt``, which is neither a
        reason nor something a reader can act on.
        """

        self.emit("failed", stage=stage, message=message[:1600],
                  interrupted=True, exit_code=int(exit_code),
                  signal=signal_name)

    def end(self, state: str) -> None:
        """Write how and when this run ended into its run manifest.

        The manifest carried only ``started_at_utc``, so a folder whose
        run had stopped read as one still running to anything that read
        the folder rather than the process.
        ``end_state`` is ``completed``, ``failed`` or ``stopped``, beside
        ``ended_at_utc``.  Everything else in the document is kept as it
        was written.  Best effort: nothing raises.
        """

        if self.manifest_path is None:
            return
        from datetime import datetime, timezone

        from gpuwm.supervisor import atomic_write_json

        try:
            document = json.loads(
                Path(self.manifest_path).read_text(encoding="utf-8"))
            if not isinstance(document, dict):
                return
            document["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
            document["end_state"] = str(state)
            atomic_write_json(self.manifest_path, document)
        except (OSError, ValueError):
            pass

    def _live_products_ready(self, entry) -> None:
        """One frame is readable as pictures, spelled as run-plan spells it."""

        self.emit(
            "live_products_ready", domain=entry["domain"],
            valid_time=entry["valid_time"], frame=entry["frame"],
            pictures=entry["pictures"],
            render_seconds=entry["render_seconds"],
            queued=entry["queued"], complete=entry.get("complete", True))

    def _first_products_ready(self, receipt) -> None:
        """The early render published.  This is the TTFP number."""

        elapsed = round(time.perf_counter() - self._started_wall, 6)
        self._first_products_seconds = elapsed
        self.emit(
            "first_products_ready",
            domain=receipt["domain"], valid_time=receipt["valid_time"],
            frame=receipt["frame"], paths=list(receipt["paths"]),
            render_products=receipt["render_products"],
            render_seconds=receipt["render_seconds"],
            seconds_from_plan_accepted=elapsed,
            complete=receipt.get("complete", True))

    def output_committed(self, *, final=False, **fields) -> None:
        """One child history frame is durable.  It is drawn as it lands.

        The event is the same one this route always emitted; the
        dispatch beside it is what makes each frame a picture while the
        rest of the forecast is still integrating, as it is on every
        other route.  The analysis frame goes to the early render, which
        decides for itself that only the first frame wins; every other
        frame is queued for the every-frame render and this returns at
        once.  Nothing here raises into the forecast loop.
        """

        # The child's own domain, learned from the frames it commits:
        # this route has one, and a coarse progress sample has to name
        # it rather than the root of a hierarchy it does not have.
        self._root_domain = int(fields["domain"])
        self.emit("output_committed", **fields)
        self._column_frame(fields, final=final)
        claimed = False
        if self._first_products is not None:
            claimed = bool(self._first_products.frame_committed(
                domain=fields["domain"], valid_time=fields["valid_time"],
                path=fields["path"]))
        live = self._live_products
        if live is None:
            return
        try:
            live.frame_committed(domain=int(fields["domain"]),
                                 valid_time=fields["valid_time"],
                                 path=fields["path"], draw=not claimed)
        except Exception as error:  # noqa: BLE001 - telemetry never fails
            self.warn(
                "live_products_failed",
                f"a committed frame could not be queued for drawing "
                f"({type(error).__name__}: {error}); the end-of-run render "
                "draws it", frame=str(fields["path"]))

    def wait_early_render(self, *, timeout: float | None = _EARLY_RENDER_WAIT) -> None:
        """Join the early render, wherever this run is exiting from.

        A render dispatched on a worker thread outlives nothing: the
        subprocess it owns is still drawing when the process that armed
        it returns.  The finalize stage waits for exactly this reason,
        and every OTHER exit -- a refused forecast, a raised contract, a
        render stage that failed -- has the same obligation, so the wait
        lives on the one method all of them pass through.
        """

        if self._first_products is not None:
            self._first_products.wait(timeout=timeout)

    def early_pictures(self) -> int:
        """How many pictures the early render has published, after joining it."""

        if self._first_products is None:
            return 0
        # The bounded wait: this is a count for a sentence, and a wedged
        # renderer must not hold a run that already failed.  The receipt
        # lists what the early render published under "written".
        receipt = self._first_products.wait()
        written = receipt.get("written") if isinstance(receipt, dict) else None
        return len(written) if isinstance(written, list) else 0

    def pictures_drawn(self) -> tuple[int | None, str | None]:
        """``(pictures on disk, why they could not be counted)``.

        COUNTED from the tree rather than inferred from the early
        render's receipt.  A ``--series`` render draws frame by frame
        and the renderer exits nonzero at the END, when its batch
        summary carries a failure, so a run whose render stage failed
        has usually drawn every frame's other products: measured on the
        shipped 2.7.5 wheel, a 13-frame child whose two requested snow
        variables could not be drawn left 143 pictures on disk while its
        capsule said the rest were not drawn.  A reader who believed
        that re-drew six hours of frames for pictures already there.

        TWO ANSWERS, because a count that could not be TAKEN is not a
        count of zero.  A tree whose listing fails -- a permission wall,
        a dead mount, a path that is a regular file -- used to come back
        as ``0`` and print as "this run has no pictures", which is the
        sentence that sends a reader to re-draw a whole child.  It now
        comes back as ``(None, the error)`` and the caller says the tree
        could not be read.  A directory that is simply not there is
        still the empty case and still counts zero: a render stage that
        never created its output directory drew nothing, and that is a
        reading rather than a failure to read.

        Nothing raises: this is a number for a sentence in a refusal
        that is already being raised.
        """

        from gpuwm.first_products import count_pictures

        if self.render_plan is None:
            return 0, None
        try:
            root = Path(self.render_plan["render"])
        except (KeyError, TypeError, ValueError) as error:
            return None, f"this run recorded no picture directory ({error})"
        # ONE counter for the capsule, the banner, the render summary
        # and the report, so a reader cannot be handed two numbers for
        # one tree, and neither route can lose the difference between an
        # empty folder and one nothing could list.
        return count_pictures(root)

    def keep_early_render(self, why: str, *, requested: bool = False,
                          discard: bool = False) -> dict:
        """Keep what the early render drew, under a did-not-finish banner.

        THE DECISION, recorded where it is enforced: a child that does
        not finish KEEPS its pictures.  The early render draws the
        analysis frame while the forecast is still integrating, and this
        door used to remove every picture it had published the moment
        the run stopped -- so a child that stopped part way through its
        forecast left its reader nothing at all to look at.
        What the pictures were missing was never the pictures: it was
        the verdict beside them.  So the verdict is written beside them,
        in the banner at the top of the render directory, in the render
        summary and in this run's event stream, and nothing is removed.
        IN THE REPORT TOO: a child that stops inside its forecast
        publishes ``report.json`` whatever stopped it, carrying its
        failure capsule or, for a stop that composed none, the sentence
        this banner carries with the whole of what was raised
        (:func:`_stop_capsule`); and both stop arms put what this
        returned into that document's ``products`` block as ``status``
        ``KEPT`` with the count on disk and the banner's path, so the
        folder, the summary and the document say one thing about one
        run.

        The wait is UNBOUNDED, as the removal's was, for the same two
        reasons in their new order: the render thread owns a subprocess
        that must not outlive this process, and the count in the banner
        has to be the count of a render that finished drawing rather
        than of one caught mid-publish.

        ``{"pictures": n, "pictures_error": None, "banner": path or
        None, ...}`` comes back; nothing raises.  ``pictures`` is
        ``None`` with the error beside it when the tree could not be
        listed, which is not the same reading as a tree with nothing in
        it and is not printed as one.

        A run with no render at all keeps the same shape with a count of
        zero: it drew nothing because it was asked for nothing, which is
        a reading and not a failure to read.

        A STOP (``requested``) has already ended its renders
        (:meth:`halt_renders`) and is not held here: the unbounded wait
        is for a run that failed on its own.  ``discard`` removes what a
        stopped render left before anything is counted
        (:func:`gpuwm.first_products.discard_stopped_render`), and is
        passed only when every render has ended.
        """

        if self._first_products is None or self.render_plan is None:
            return {"pictures": 0, "pictures_error": None,
                    "banner": None, "summary": None}
        from gpuwm.first_products import keep

        if not requested:
            self.wait_early_render(timeout=None)
        render_dir = Path(self.render_plan["render"])
        kept = keep(render_dir, why=why, stopped=self._stopped,
                    frames=list(self._frames), requested=requested,
                    discard=discard)
        # A `warning` carrying its own code, because the event
        # vocabulary is a closed schema shared with every reader of
        # every route (:data:`gpuwm.runplan.EVENT_TAGS` for the tag and
        # :data:`gpuwm.runplan.WARNING_CODES` for the code) -- either one
        # invented for one route is a record nothing can read.
        self.warn(
            "early_render_kept", _kept_sentence(kept, render_dir),
            render=str(render_dir), pictures=kept["pictures"],
            banner=kept["banner"], status=kept["status"], why=why)
        return kept

    def close(self, *, wait: bool = True) -> None:
        # The floor under wait_early_render: every exit path closes the
        # stream, so every exit path waits.  And nothing is drawn after
        # the stream closes: a run that got here without its finalize
        # stage stopping the every-frame render (a finalize that raised
        # before it drew) halts it now rather than leave a render running
        # past the process that asked for it.  A stop has ended its
        # renders already and passes ``wait=False``: the desktop kills it
        # 5 s after asking.
        self.stop_live_products(halt=True)
        if wait:
            self.wait_early_render()
        if self.events is not None:
            self.events.close()
            self.events = None


#: Folder names every prepared route uses for its layout rather than for
#: the run's identity: ``<run>/wrfout/`` holds the frames, ``<run>`` is
#: itself called ``run`` under a stamped folder, and a run-plan forecast
#: keeps its whole chain under ``<run>/chain/`` (its frames land in
#: ``<run>/chain/run/wrfout/``).  A child named after one of these would
#: be "Downscale of wrfout" or "Downscale of chain".
_LAYOUT_FOLDERS = frozenset({"wrfout", "run", "chain"})


def _run_manifest(folder: Path) -> dict | None:
    """The run manifest in ``folder`` when it carries a name, else None."""

    from gpuwm import runplan

    try:
        document = json.loads((Path(folder) / runplan.MANIFEST_FILENAME)
                              .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (not isinstance(document, dict)
            or document.get("schema") != runplan.MANIFEST_SCHEMA):
        return None
    name = document.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    return document


def _binds(outer: Path, document: dict, producer: Path) -> bool:
    """True when the run in ``outer`` recorded ``producer`` as its native run.

    Compared by the names below ``outer`` rather than by the whole path,
    so a run folder copied to another disk or machine keeps the binding
    its manifest recorded where it ran.
    """

    native = document.get("native_run")
    recorded = native.get("run_dir") if isinstance(native, dict) else None
    if not isinstance(recorded, str):
        return False
    try:
        inside = producer.relative_to(outer).parts
    except ValueError:
        return False
    tail = tuple(part for part in recorded.replace("\\", "/").split("/") if part)
    return bool(inside) and tail[-len(inside):] == inside


def _parent_identity(frame: Path) -> tuple[str, str | None]:
    """The name a child is called after, and the route of the run it names.

    The parent run's own name first: the ``name`` in its run manifest,
    which is the name a run browser shows for that run.  It is looked
    for from the frame's folder upward, through layout folders and
    stamped run folders (a run-plan forecast's chain claims a stamped
    folder under ``<run>/chain/``), and no further than the first folder
    that is neither.  A run found there that another run recorded as its
    native producer (the ``gpuwm go`` run inside a run-plan forecast's
    chain) gives way to that run, because that is the run a person
    started.

    Where no manifest says, the nearest ancestor that is not a layout
    folder names the parent, so the stamped run folder names it on the
    prepared routes and the history directory itself does everywhere
    else (a WRF parent, a copied folder).  The route is then ``None``.

    The walk starts from the frame's absolute path: ``gpuwm downscale
    chain/run/wrfout`` run from inside the parent's run folder hands the
    frames on as typed, and a relative path runs out of folders at
    ``.`` before it reaches the run folder and its manifest.  ``abspath``
    rather than ``resolve``, so a folder reached through a link keeps
    the name it was given.
    """

    from gpuwm.run_stamp import is_run_folder

    frame = Path(os.path.abspath(frame))
    found = None
    for ancestor in frame.parents:
        if not ancestor.name:
            break
        document = _run_manifest(ancestor)
        if document is not None:
            found = ancestor, document
            break
        if ancestor.name not in _LAYOUT_FOLDERS and not is_run_folder(ancestor):
            break
    if found is not None:
        folder, document = found
        for outer in folder.parents:
            if not outer.name:
                break
            binder = _run_manifest(outer)
            if binder is not None and _binds(outer, binder, folder):
                folder, document = outer, binder
        route = document.get("route")
        return (document["name"].strip(),
                route if isinstance(route, str) else None)
    for ancestor in frame.parents:
        if ancestor.name and ancestor.name not in _LAYOUT_FOLDERS:
            return ancestor.name, None
    return frame.parent.name, None


def _parent_label(frame: Path) -> str:
    """The parent name a child is called after (see :func:`_parent_identity`)."""

    return _parent_identity(frame)[0]


def child_run_name(frame: Path, *, grid_id: int, ratio: int, dx: float) -> str:
    """``Downscale of <parent> · d03 ×3 · 1.33 km``: the run browser's name.

    ``<parent>`` is the parent run's own name as its manifest gives it
    (see :func:`_parent_identity`).  A parent that is itself a downscale
    already reads ``Downscale of <run> · d02 ×3 · 4 km``, so its child
    extends that name with its own grid rather than wrapping it in a
    second "Downscale of".

    Three significant figures on the spacing, so a grandchild at a third
    of 4 km reads as 1.33 km rather than a long fraction, and 4 km stays
    ``4 km``.
    """
    grid = (f"d{int(grid_id):02d} ×{int(ratio)} "
            f"· {float(dx) / 1000.0:.3g} km")
    parent, route = _parent_identity(frame)
    if route == "downscale":
        return f"{parent} · {grid}"
    return f"Downscale of {parent} · {grid}"


def _sha256(path: Path) -> str:
    from gpuwm.io import npfiles
    return npfiles.sha256_file(path)


def _file_receipt(path: Path, *, initial=False, final=False) -> dict[str, object]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise OfflineChildContractError(
            f"offline-child input is not a regular file: {resolved}")
    size = resolved.stat().st_size
    digest = None
    if initial or final:
        from gpuwm.child_inputs import take_digest
        digest = take_digest(resolved, final=final, shared=True)
    return {
        "path": str(resolved),
        "bytes": size,
        "sha256": digest or _sha256(resolved),
    }


def _file_receipts(paths, *, expected=None, label=None, initial=False, final=False):
    """Read independent files concurrently, keeping manifest and error order."""
    from concurrent.futures import ThreadPoolExecutor

    def read(index):
        path = paths[index]
        observed = _file_receipt(path, initial=initial, final=final)
        if expected is not None:
            receipt = expected[index]
            if (observed["bytes"] != receipt["bytes"]
                    or observed["sha256"] != receipt["sha256"]):
                raise OfflineChildContractError(
                    f"{label} changed while the offline child was running: {path}")
        return observed

    indices = range(len(paths))
    if len(paths) < 2:
        return [read(i) for i in indices]
    # Consume in history order, including failures.
    try:
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="child-hash") as pool:
            if initial or final:
                from contextvars import copy_context
                # The checkpoint is last in the report but usually the largest
                # file, so start it first. Keep result and failure order.
                order = reversed(indices) if final and expected is None else indices
                reads = {i: pool.submit(copy_context().run, read, i) for i in order}
                return [reads[i].result() for i in indices]
            return list(pool.map(read, indices))
    except (MemoryError, OSError, RuntimeError) as exc:
        from gpuwm.child_inputs import resource_refusal
        if not resource_refusal(exc):
            raise
    # Retry after all readers have joined and exception frames are gone.
    return [read(i) for i in indices]


def _verify_file_receipts(
        receipts: list[dict[str, object]], *, label: str) -> None:
    _file_receipts([Path(str(row["path"])) for row in receipts],
                   expected=receipts, label=label, final=True)


def _start_final_receipts(parents, surfaces, outputs):
    """Fresh reads beside the last frame. Validate file stamps again at exit."""
    from gpuwm.child_inputs import start_digest

    # Begin with a large strip. No reuse of the initial digest, even if
    # its file was untouched. The last history and checkpoint are still
    # unpublished here and will be read at the usual check.
    for row in sorted([*parents, *surfaces], key=lambda r: -r["bytes"]):
        start_digest(row["path"], final=True)
    for path in outputs:
        start_digest(path, final=True)


def _exact_steps(seconds: float, dt: float, label: str) -> int:
    raw = float(seconds) / float(dt)
    rounded = int(round(raw))
    if rounded < 1 or not np.isclose(raw, rounded, rtol=0.0, atol=1e-8):
        raise OfflineChildContractError(
            f"{label}/dt must be a positive integer, got {raw}: the "
            f"child integrates in whole steps of dt = {float(dt):g} s and "
            f"would never land on that instant; set {label} to a value that is "
            f"a whole multiple of dt")
    return rounded


def checkpoint_schedule(steps: int, restart_steps: int | None) -> frozenset:
    """The step indices a child writes a checkpoint at.

    Every whole multiple of ``restart_steps`` inside the run, and the last
    step always: a run with ``restart_interval_s`` unset or zero writes
    exactly one checkpoint, at its end, which is what it always wrote,
    now under a name the next downscale can discover.
    """
    due = {int(steps)}
    if restart_steps is not None and int(restart_steps) > 0:
        due.update(range(int(restart_steps), int(steps) + 1,
                         int(restart_steps)))
    return frozenset(due)


@dataclass(frozen=True)
class ChildCadence:
    """Every step count a child integrates on, as whole steps of ``dt``.

    Under the variable step, as whole clock marks (:mod:`gpuwm.offline_child_clock`).
    """

    steps: int
    output_steps: int
    restart_steps: int | None
    health_steps: int | None
    checkpoint_due: frozenset


def child_cadence(cfg, *, health_interval_seconds: float | None = None
                  ) -> ChildCadence:
    """Check the child's clock once, for the plan review and the run alike.

    ``run_seconds``, ``output_interval_s`` and ``restart_interval_s`` must
    each be a whole number of ``dt`` steps, and so must the health interval
    when the caller has one. Exact fixed-step parents pass down their
    clock ratio and the derived intervals are aligned to it. A hand-written
    ``--child-config`` can break this constraint. ``gpuwm downscale`` reviews with this
    function and the runner integrates on its answer, so the two doors
    cannot disagree about the same clock.  ``restart_interval_s`` unset or
    zero means one checkpoint, at the end.
    """
    from gpuwm.offline_child_clock import mark_seconds

    unit = mark_seconds(cfg)
    dt = cfg.dt if unit is None else float(unit)
    steps = _exact_steps(cfg.run_seconds, dt, "run_seconds")
    output_steps = _exact_steps(
        cfg.output_interval_s, dt, "output_interval_s")
    restart_steps = (
        _exact_steps(cfg.restart_interval_s, dt, "restart_interval_s")
        if float(cfg.restart_interval_s) > 0.0 else None)
    health_steps = (
        None if health_interval_seconds is None else
        _exact_steps(health_interval_seconds, dt,
                     "health_interval_seconds"))
    return ChildCadence(
        steps=steps, output_steps=output_steps, restart_steps=restart_steps,
        health_steps=health_steps,
        checkpoint_due=checkpoint_schedule(steps, restart_steps))


def child_checkpoint_retention(requested: int | None = None) -> int | None:
    """How many complete checkpoint sets a child keeps; ``None`` keeps every one.

    ``requested`` is ``--keep-checkpoints`` (0 keeps every set).  Without
    it, the run-plan knob decides when it is set
    (:data:`gpuwm.resume.KEEP_CHECKPOINTS_ENV`, which ``gpuwm run-plan``
    and ``gpuwm go`` export for what they start), and otherwise the one set
    every forecast route keeps (:data:`gpuwm.resume.DEFAULT_KEEP_CHECKPOINTS`).

    One set is all a child needs: a stopped child continues from its newest
    (:mod:`gpuwm.offline_child_resume`), and a downscale from this child
    binds its physics from the same one.  Keeping every
    hourly set was the breakage: an 11 hour 250 m child kept 11 sets of
    2.59 GB, 28.5 GB beside 14 GB of history, with nothing warning first.
    """
    from gpuwm.resume import (
        DEFAULT_KEEP_CHECKPOINTS, KEEP_CHECKPOINTS_ENV, checkpoint_retention)

    if requested is not None:
        if int(requested) < 0:
            raise OfflineChildContractError(
                f"--keep-checkpoints {requested} is negative; 0 keeps every "
                "checkpoint set")
        return int(requested) or None
    if os.environ.get(KEEP_CHECKPOINTS_ENV, "").strip():
        try:
            return checkpoint_retention()
        except ValueError as error:
            raise OfflineChildContractError(str(error)) from None
    return DEFAULT_KEEP_CHECKPOINTS


class ChildCheckpoints:
    """A child's checkpoint sets: each written whole, then the older ones removed.

    A child's set is one file, its own grid.  ``write`` publishes one set
    at the path it is handed (:func:`gpuwm.io.restart.write_restart`
    writes a temporary file and renames it), and only then are the sets
    beyond the newest ``keep`` removed (``None`` keeps every one), so the
    directory always holds one complete set and holds at most ``keep`` + 1
    while a set is being written.
    """

    def __init__(self, outdir: Path, *, grid_id: int, keep: int | None,
                 write=None, prepare=None, landed=None) -> None:
        from gpuwm.prepared_single_domain_forecast import _CheckpointPublisher

        self.outdir = Path(outdir)
        self.grid_id = int(grid_id)
        self.keep = keep
        self._write = write
        # ``prepare(path)`` takes the snapshot now and returns ``(publish,
        # deferrable)``; ``landed(path, retired)`` is told of each set once it
        # is whole on disk.
        self._prepare = prepare
        self._landed = landed
        self._publisher = _CheckpointPublisher()
        self._publishing = None
        self.written: list[Path] = []
        self.retired: list[Path] = []

    def emit(self, valid_time) -> tuple[Path, list[Path]]:
        """Write the set valid at ``valid_time``; returns it and the sets it retired."""
        from gpuwm.io.restart import restart_filename
        from gpuwm.resume import retire_superseded_checkpoints

        path = Path(self._write(self.outdir / restart_filename(
            valid_time, domain=f"d{self.grid_id:02d}")))
        self.written.append(path)
        # 0 is "keep every set" to the retirer; None would read the
        # environment again instead of the answer this run settled on.
        retired = retire_superseded_checkpoints(self.outdir, self.keep or 0, written=path)
        self.retired.extend(retired)
        return path, retired

    def start(self, valid_time) -> None:
        """Snapshot the set valid at ``valid_time`` and write it beside the steps.

        The archive and its fsync used to run between two steps with the card
        idle.  The set before this one is joined first, so one write is in
        flight at most, and superseded sets go only after this one is whole.
        """
        from concurrent.futures import Future

        from gpuwm.io.restart import restart_filename
        from gpuwm.resume import retire_superseded_checkpoints

        self.wait()
        publishing = Future()
        publish, deferrable = self._prepare(self.outdir / restart_filename(
            valid_time, domain=f"d{self.grid_id:02d}"))

        def write():
            # A stop can interrupt Thread.start after launch but before
            # the worker claims the payload. Only one side may release it.
            if not publishing.set_running_or_notify_cancel():
                return
            try:
                written = publish()
                self.written.append(Path(getattr(written, "path", written)))
            except BaseException as error:
                publishing.set_exception(error)
                raise
            else:
                publishing.set_result(None)

        def retire():
            if self._publishing is None:
                return  # Aborting. Keep the last known good set, too.
            retired = retire_superseded_checkpoints(
                self.outdir, self.keep or 0, written=self.written[-1])
            self.retired.extend(retired)
            if self._landed is not None:
                self._landed(self.written[-1], retired)

        try:
            self._publishing = publishing
            self._publisher.submit(write, then=retire)
        except BaseException as error:
            with _stop_signals_held():
                if publishing.cancel():
                    release = getattr(publish, "release", None)
                    if release is not None:
                        try:
                            release()
                        except BaseException as cleanup:
                            error.add_note(f"Checkpoint release also failed: {cleanup}")
            raise
        if not deferrable:
            self.wait()

    def wait(self) -> None:
        """Join the write in flight; a write that failed is raised here."""
        self._publisher.wait()
        self._publishing = None

    def finish_after_error(self, error):
        """Fence a previous good set before the stop report or ownership release.

        The publisher drops its thread handle before join. If a stop broke
        that join, only the worker's own completion still proves publication
        has ended. Its history dependency is serviced by a different thread.
        """
        publishing, self._publishing = self._publishing, None
        if publishing is None:
            return
        # Future.exception waits for the writer even after an interrupted
        # Thread.join. Also let the publisher clear its callback and failure.
        cleanup = None if publishing.cancelled() else publishing.exception()
        try:
            self._publisher.wait()
        except BaseException as other:
            if cleanup is None:
                cleanup = other
        if cleanup is not None and cleanup is not error and cleanup is not error.__cause__:
            error.add_note(f"Checkpoint publication also failed: {cleanup}")

    def release_child(self) -> None:
        """No further set: forget the snapshot function, which holds the child."""
        self._prepare = self._write = None

    @property
    def last(self) -> Path | None:
        return self.written[-1] if self.written else None

    def on_disk(self) -> list[Path]:
        return [path for path in self.written if path.exists()]


def child_history_frames(cadence: ChildCadence) -> int:
    """How many history frames a child on ``cadence`` writes.

    The initial frame, every whole ``output_interval_s``, and the last
    step when the run does not end on one.
    """
    steps, every = int(cadence.steps), int(cadence.output_steps)
    return 1 + steps // every + (1 if steps % every else 0)


def child_disk_remedy(projection: dict) -> str:
    """The ways out of a child that would not fit on its disk, in this door's own flags.

    Only the ways that shrink THIS projection are named.  Fewer products
    are offered whenever the child draws pictures: the shared per-product
    table also prices fewer products when no renderer catalog is available.
    Fewer checkpoint sets are offered only when it holds more than the
    two that keeping one needs.  Naming a flag that leaves the figure where
    it is sent a user whose child drew nothing back to --render-products
    for the same refusal.
    """
    ways = ["Free some disk", "pick a smaller child (--child-size) or a shorter one (--hours)",
            "write its history less often (--output-interval-seconds)"]
    if projection.get("picture_bytes"):
        ways.append("draw fewer products (--render-products; none draws nothing)")
    if int(projection.get("checkpoint_sets_held") or 0) > 2:
        ways.append("keep one checkpoint set (--keep-checkpoints 1)")
    ways.append("put --out on a disk with more room")
    return ", ".join(ways[:-1]) + ", or " + ways[-1]


def child_disk_projection(cfg, cadence: ChildCadence, *,
                          keep_checkpoints: int | None, render_products,
                          outdir: Path, history_selection=None) -> dict:
    """What this child will write, against the free space where it will write it.

    ONE function for the plan review and the run, as :func:`child_cadence`
    is: ``gpuwm downscale`` puts this block in the plan and refuses on it
    before the child starts, and the runner door, which no plan review
    stands in front of, refuses on the same answer.  ``refusal`` is the
    sentence when the projection is larger than the free space, else None.
    Pictures use the same measured per-product, horizontal-grid table as
    forecasts. ``pictures_per_frame`` reports the catalog count when it
    is available; it does not choose the pricing model.
    """
    from gpuwm import disk_budget

    projection = disk_budget.projected_child_bytes(
        cfg, history_frames=child_history_frames(cadence),
        checkpoints_written=len(cadence.checkpoint_due),
        keep_checkpoints=keep_checkpoints,
        render_products=render_products, history_selection=history_selection)
    free = disk_budget.free_bytes(Path(outdir))
    refusal = disk_budget.disk_refusal(
        projection, free, subject="this child", remedy=child_disk_remedy(projection))
    return dict(projection, keep_checkpoints=int(keep_checkpoints or 0),
                free_bytes=free,
                fits=None if free is None else refusal is None,
                refusal=refusal)


#: --carry-on refuses a child of another size, output or checkpoint count, so none of those is a way out there.
CARRY_ON_DISK_REMEDY = ("Free some disk, give a shorter --hours, or move the run folder to a disk with more room and "
                        "name it with --out")


def chain_disk_projection(cfg, chain: dict, *, health_interval_seconds: float | None = None,
                          outdir: Path, **how) -> dict:
    """:func:`child_disk_projection` for all the segments a following child still has to run.

    ``chain`` is their ``segment_seconds``, the ``parent_window_bytes`` of
    the cuts each reads, the ``freed_bytes`` a --carry-on takes away first or
    that are on the disk already, and the chain's ``outdir``.
    Each segment alone fits a disk the chain fills, so all are asked for
    before the first.
    """
    from gpuwm import disk_budget

    outdir = Path(chain.get("outdir") or outdir)
    parts = {}
    for seconds in chain["segment_seconds"]:
        if seconds not in parts:
            own = replace(cfg, run_seconds=float(seconds))
            parts[seconds] = child_disk_projection(
                own, child_cadence(own, health_interval_seconds=health_interval_seconds), outdir=outdir, **how)
    first, windows = parts[chain["segment_seconds"][0]], int(chain["parent_window_bytes"])
    summed = {key: sum(parts[seconds][key] for seconds in chain["segment_seconds"])
              for key in ("history_bytes", "checkpoint_bytes", "picture_bytes", "checkpoint_sets_written",
                          "checkpoint_sets_held", "total_bytes")}
    summed["total_bytes"] += windows
    projection = {**first, **summed, "preparation_bytes": windows, "segments": len(chain["segment_seconds"])}
    projection["domains"] = [{**first["domains"][0], **{key: summed[key] for key in (
        "history_bytes", "checkpoint_bytes", "picture_bytes")}, "history_frames": sum(
            parts[seconds]["domains"][0]["history_frames"] for seconds in chain["segment_seconds"])}]
    if projection["free_bytes"] is not None:
        projection["free_bytes"] += int(chain.get("freed_bytes", 0))
    refusal = disk_budget.disk_refusal(projection, projection["free_bytes"], subject="this following child",
                                       remedy=CARRY_ON_DISK_REMEDY if chain.get("carry_on")
                                       else child_disk_remedy(projection))
    return dict(projection, refusal=refusal, fits=None if projection["free_bytes"] is None else refusal is None)


def _memory_snapshot(cp) -> dict[str, int]:
    pool = cp.get_default_memory_pool()
    free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
    return {
        "pool_used_bytes": int(pool.used_bytes()),
        "pool_reserved_bytes": int(pool.total_bytes()),
        "device_free_bytes": int(free_bytes),
        "device_total_bytes": int(total_bytes),
    }


def _child_sweep_policy(stepper, cfg, *, detached, strips, boundary_upload):
    """Keep the absolute step on every duplex sweep, even with a reader."""
    run = getattr(stepper, "_run", None) if detached else None
    if run is not None:
        run._may_gather_ahead = False     # Its edges for the next step may not be there yet.
    if not getattr(run, "_duplex_on", False):
        return None, False
    may_defer = (run.deferred_seam and strips is None
                 and boundary_upload is None and not getattr(cfg, "ifire", 0)
                 and not getattr(stepper, "_smoke_ledger", None)
                 and not getattr(stepper, "_spotting_owner", None))
    return run, may_defer


@dataclass
class _ChildSweep:
    """State before a single ordinary solve. Two generations can overlap."""

    clock: object
    child: object
    stepper: object
    samples: list
    ticks: int
    step_count: int
    dtbc: object
    steps: int
    n_samples: int

    @classmethod
    def before(cls, clock, child, stepper, samples):
        return cls(clock, child, stepper, samples, clock.ticks, clock.step_count,
                   clock.dtbc_fp32, stepper.steps, len(samples))

    def reject(self, error):
        error.step = error.failed_step = self.step_count + 1
        self.clock.ticks = self.ticks
        self.clock.step_count = self.step_count
        self.clock.dtbc_fp32 = self.dtbc
        self.stepper.steps = self.steps
        del self.samples[self.n_samples:]
        from gpuwm.core.state import set_model_seconds
        set_model_seconds(self.child, self.clock.elapsed_seconds, self.stepper)


class _StepLead:
    """The host up to one step ahead of the card, for a child held whole on one card.

    THE COST THIS SAVES: after every step the loop waited for the card, only to time the step, and with no health ledger
    the land step and the finite checks waited inside it too.  The card then ran dry at the start of each step and at each
    check.  As in the forecast executor (gpuwm.core.model), the checks are read with a later step, and all of them before
    a frame, a checkpoint, a health row or the end.
    """

    def __init__(self, cp, label):
        from gpuwm.core.health_ledger import HealthLedger
        self.cp, self.ledger = cp, HealthLedger(label=label, plain=True)
        self.events = [cp.cuda.Event(disable_timing=True) for _ in range(2)]
        self.open = False           # whether events[0] marks a step that may still run

    def step(self):
        from gpuwm.core.health_ledger import deferring
        return deferring(self.ledger)

    def finish(self, read):
        """Behind the launches of a step.  ``read``: something reads the state or the host's copy of it next."""
        if read:
            self.cp.cuda.runtime.deviceSynchronize()
            self.open = False
            self.ledger.drain()
            return
        before, now = self.events
        if self.open:
            before.synchronize()
        self.ledger.poll()          # the marks of the step before this one have arrived
        now.record(self.cp.cuda.get_current_stream())
        self.events, self.open = [now, before], True


def _child_boundary_clock(cfg, *, lbc_interval_seconds: float, steps: int,
                          output_steps: int, exact_step=None, seam_seconds=None):
    """One bound DomainClock for the standalone child (Davies bind era).

    The production tree binds the root's DomainClock to the external LBC
    mirror so every Davies consumer takes WRF's post-increment ``dtbc``
    recurrence (dyn_em/solve_em.F:371-372) with interval selection from
    the solve-entry time.  The offline child is its own root, so it
    constructs the same integer-tick clock from the child config and the
    proven parent cadence; the runner drives the executor's exact
    per-step recurrence (seam reset -> prepare_step -> solve -> advance).

    ``seam_seconds`` are the beginnings of the boundary records where they
    do not come every ``lbc_interval_seconds``
    (:func:`gpuwm.offline_child.uneven_seams`).
    """
    import math

    from gpuwm.core.clock import DomainClock, DomainTicks
    from gpuwm.offline_child_clock import calendars, mark_seconds

    unit = mark_seconds(cfg)
    dt = exact_step if exact_step is not None else Fraction(cfg.dt).limit_denominator(1_000_000)
    if float(dt) != float(cfg.dt):
        raise OfflineChildContractError(
            f"child dt={cfg.dt!r} is not exactly rational within 1e-6; "
            "the bound boundary clock requires an exact tick lattice")
    interval = (lbc_interval_seconds if isinstance(lbc_interval_seconds, Fraction) else
                Fraction(lbc_interval_seconds).limit_denominator(1_000_000))
    if float(interval) != float(lbc_interval_seconds):
        raise OfflineChildContractError(
            f"parent cadence {lbc_interval_seconds!r} s is not exactly "
            "rational within 1e-6")
    seams = [Fraction(value).limit_denominator(1_000_000) for value in seam_seconds or ()]
    tick_den = math.lcm(dt.denominator, interval.denominator, *(seam.denominator for seam in seams),
                        *(() if unit is None else (unit.denominator,)))
    step_ticks = int(dt * tick_den)
    count_ticks = step_ticks if unit is None else int(unit * tick_den)
    interval_ticks = int(interval * tick_den)
    seam_ticks = tuple(int(seam * tick_den) for seam in seams)
    from gpuwm.experiment import boundary_seam_inside_a_step
    for told, seam in ([(f"parent frame at {float(seam):g} s", seam) for seam in seams] if seams
                       else [(f"parent cadence {float(lbc_interval_seconds):g} s", interval)]) if unit is None else ():
        refusal = boundary_seam_inside_a_step(seam, dt, grid="the child's")
        if refusal is not None:
            raise OfflineChildContractError(f"{told} {refusal}")
    spec = DomainTicks(
        grid_id=int(cfg.grid_id), parent_id=0, parent_time_step_ratio=1,
        step_ticks=step_ticks, dt_fp32=np.float32(cfg.dt),
        history_ticks=int(output_steps) * count_ticks,
        restart_ticks=None,
        **{**dict.fromkeys(("radt_ticks", "stepra", "cudt_ticks", "stepcu", "bldt_ticks", "stepbl")),
           **({} if unit is None else calendars(cfg, dt, step_ticks, tick_den))},
        lbc_interval_ticks=interval_ticks,
        # A variable step lands on every record.
        lbc_round_ticks=(step_ticks if unit is None and any(
            at % step_ticks for at in seam_ticks or (interval_ticks,)) else 1),
        **({"lbc_seam_ticks": seam_ticks} if seam_ticks else {}))
    return DomainClock(spec, tick_den, int(steps) * count_ticks)


def _initialize_child_physics(child, cfg, initial, surface, start_time, *,
                              terrain_drag_static=None, radiation_center_lat=None,
                              mosaic_landuse=None):
    """Attach the child physics driver with an accurate warm start.

    mp-only children keep the established default initialization.  A
    radiation scheme needs the child latitude/longitude and UTC start
    time (SINT of the parent's XLAT/XLONG unless the surface source
    carries the child's own).  Land-surface/surface-layer/PBL schemes
    require a child-grid surface source: soil state and land identity
    are never fabricated from scalar defaults on a real-data child.
    """
    from gpuwm.core.physics import initialize_physics
    from gpuwm.ingest import field_formula
    from gpuwm.static.orographic import required_static_fields_for
    from gpuwm.ingest.ruc_mosaic import ruc_mosaic_physics_inputs
    from gpuwm.ingest.lake_physics import lake_physics_inputs

    drag_fields = required_static_fields_for(cfg)
    drag_kwargs = {}
    if drag_fields:
        missing = [name for name in drag_fields
                   if terrain_drag_static is None or name not in terrain_drag_static]
        if missing:
            raise OfflineChildContractError(
                f"the downscaled child's terrain drag needs static fields {missing}; "
                "build its own geography with the terrain-drag options set.")
        drag_kwargs["terrain_drag_static"] = terrain_drag_static

    needs_surface = bool(cfg.sf_surface_physics or cfg.sf_sfclay_physics
                         or cfg.bl_pbl_physics)
    ra_lw, ra_sw = radiation_scheme_ids(cfg)
    radiation_active = bool(ra_lw or ra_sw)
    if needs_surface and surface is None:
        # The predicate and the sentence live in one place
        # (offline_child.child_surface_requirement) so the front door's
        # early refusal and this late guard cannot drift apart.
        raise OfflineChildContractError(child_surface_requirement(cfg))
    # The monthly aerosol of aercu_opt is made for the child's own columns.
    if surface is None and not radiation_active and not cfg.aercu_opt:
        return initialize_physics(child, cfg, **drag_kwargs)

    if surface is not None and "XLAT" in surface.fields:
        lat, lon = (host_arrays.contiguous(surface.fields[name]) for name in ("XLAT", "XLONG"))
    else:
        lat, lon = (host_arrays.contiguous(initial.fields[name]) for name in ("XLAT", "XLONG"))

    radiation = None
    gsfc_setup = ({"radiation_center_lat": radiation_center_lat}
                  if ra_sw == 2 else {})
    if 4 in radiation_scheme_ids(cfg):
        from gpuwm.physics_compat import RRTMG_VARIANT_LEGACY, rrtmg_variant
        if rrtmg_variant(cfg) == RRTMG_VARIANT_LEGACY:
            from gpuwm.core.cam_ozone import ROUTING_CHILD_GRID_CLIMATOLOGY
            from gpuwm.core.radiation_composition import make_radiation
            # OZONE ON THIS ROUTE, under o3input = 2.
            #
            # There is no resident parent to interpolate from: this is the
            # ndown-equivalent offline path and it stamps parent_id = 0 on
            # its own DomainTicks precisely because no parent domain is in
            # memory.  What WRF does for exactly this domain is the answer,
            # and WRF's answer is the climatology on the domain's own grid:
            # an offline child is configured as a WRF ROOT (specified =
            # true, nested = false, lateral boundaries read from a file),
            # and for id == 1 WRF calls oznini on that domain's own XLAT
            # (phys/module_physics_init.F:2203-2212) and evaluates
            # ozn_time_int/ozn_p_int on its own columns
            # (phys/module_radiation_driver.F:1801-1823).  Only a resident
            # NEST is handed the parent's field, through the rdf=(p2c)
            # forcing stream the Registry declares on o3rad
            # (Registry/Registry.EM_COMMON:1264).
            #
            # So the constructor takes its root branch, which is the
            # bit-ported chain on the child grid, and the route DECLARES
            # what that is.  The declaration is the whole difference from
            # what this did before the refusal was installed: it used to
            # evaluate the same field and then report
            # "ozone_routing": "root-climatology", which told a reader the
            # domain was a root rather than a refinement of an archived
            # forecast.  It now reports "child-grid-climatology", in the
            # radiation identity that reaches every checkpoint manifest and
            # in the run's report.json.
            radiation = make_radiation(
                cfg, start_time, lat, lon,
                p_top=float(initial.receipt["p_top"]),
                **({"center_lat": radiation_center_lat} if ra_sw == 2 else {}),
                ozone_routing=(ROUTING_CHILD_GRID_CLIMATOLOGY
                               if cfg.o3input == 2 else None))

    if surface is None:
        return initialize_physics(
            child, cfg, radiation=radiation,
            radiation_start_time=start_time,
            radiation_latitude=lat, radiation_longitude=lon,
            **gsfc_setup, **drag_kwargs)

    from gpuwm.core.landuse import (initialize_landuse, ruc_fractional_seaice,
                                    usemonalb_landuse_inputs)
    fields = surface.fields
    identity = surface.identity
    xice = fields.get("SEAICE", fields.get("XICE"))
    if xice is None:
        xice = np.zeros_like(fields["LANDMASK"])
    # usemonalb's monthly ALBBCK and SNOALB come from the child's own static
    # build (ALBEDO12M interpolated to the start date, real.exe
    # module_initialize_real.F:1192, :1235-1239), exactly as the case-data
    # roads take them.  A child-grid file or a parent-derived surface carries
    # no monthly albedo, and running the table albedo under the switch
    # would be the configuration it replaces, so that is refused by name.
    albedo_inputs = {}
    if bool(getattr(cfg, "usemonalb", False)):
        if terrain_drag_static is None or any(
                terrain_drag_static.get(name) is None
                for name in ("ALBEDO12M", "SNOALB", "LANDMASK")):
            raise OfflineChildContractError(
                "usemonalb=true on a downscaled child needs the monthly "
                "background albedo ALBEDO12M and the snow albedo SNOALB of "
                "the child's own static build; this child's surface "
                "source (a child-grid file or the parent-derived surface) "
                "carries neither, so landuse_init would run LANDUSE.TBL's "
                "seasonal albedo under a switch that names the monthly "
                "field. Build the child's own geography, or set "
                "usemonalb=false")
        albedo_inputs = usemonalb_landuse_inputs(
            cfg, terrain_drag_static, start_time)
    landuse = initialize_landuse(
        fields["LU_INDEX"], soil_type=fields["ISLTYP"],
        urban_legend=int(getattr(cfg, "sf_urban_physics", 0)) > 0,
        landmask=fields["LANDMASK"], snow=fields["SNOW"], xice=xice,
        valid_time=start_time, cen_lat=field_formula.mean(lat),
        mminlu=str(identity["MMINLU"]), iswater=int(identity["ISWATER"]),
        islake=int(identity["ISLAKE"]), isice=int(identity["ISICE"]),
        isoilwater=int(identity["ISOILWATER"]),
        # real.exe's landmask/soil-category reconciliation decides a
        # disagreeing column from its soil temperature, then its SST.
        soil_temperature=fields["TSLB"], sst=fields.get("SST"),
        # landuse_init reads the threshold the surface runs
        # (module_physics_init.F:1463-1465): 0.02 under fractional_seaice
        # = 1, the value the RUC seam and the lake take on this road too.
        fractional_seaice=ruc_fractional_seaice(cfg),
        **albedo_inputs)
    from gpuwm.core.noahmp_runtime import start_leaf_area
    from gpuwm.ingest.ice_snow import ice_on_water
    from gpuwm.ingest.soil import deep_soil_temperature_in_use
    # The slab scheme's TMN is no map value: it is its own fixed lowest level.
    deep_soil = (fields["TSLB"][-1] if int(cfg.sf_surface_physics) == 1 else deep_soil_temperature_in_use(
        fields["TMN"], land=np.asarray(fields["LANDMASK"]) > 0.5,
        skin=fields["TSK"], held=fields["TMN"],
        ice=ice_on_water(landuse, fields["LANDMASK"], isice=int(identity["ISICE"]))))
    driver = initialize_physics(
        child, cfg, landuse=landuse, tsk=fields["TSK"],
        landuse_dataset=str(identity["MMINLU"]),
        soil_temperature=fields["TSLB"], soil_moisture=fields["SMOIS"],
        liquid_moisture=fields.get("SH2O"),
        ivgtyp=fields["LU_INDEX"], isltyp=fields["ISLTYP"],
        vegfra=fields["VEGFRA"], tmn=deep_soil, xice=xice,
        ice_thickness=fields.get("ICETHICK"), snow=fields["SNOW"],
        snow_depth=fields.get("SNOWH", np.zeros_like(fields["SNOW"])),
        pblh=fields.get("PBLH", 0.0),
        # The parent's running land state, not a source's: lake ice the parent
        # ran keeps the skin and the column it had reached.
        lake_state_carried=True,
        radiation=radiation, radiation_start_time=start_time,
        radiation_latitude=lat, radiation_longitude=lon,
        **start_leaf_area(cfg, fields.get("LAI")),
        **gsfc_setup,
        **ruc_mosaic_physics_inputs(
            cfg, fields if terrain_drag_static is None else terrain_drag_static,
            landuse_attrs=identity, xice=xice,
            processed=terrain_drag_static is None,
            fractional_seaice=ruc_fractional_seaice(cfg)),
        **lake_physics_inputs(
            cfg, fields if terrain_drag_static is None else terrain_drag_static),
        **drag_kwargs)
    if int(cfg.sf_surface_physics) == 4:
        from gpuwm.wrf_exact import ENABLED as WRF_EXACT
        if not WRF_EXACT:  # WRF starts canopy and ground at 273.15 K under any trace of snow or hail
            from gpuwm.core.noahmp_runtime import start_warm_under_trace_of_ice
            start_warm_under_trace_of_ice(driver.fields)
    # Seed time-zero surface diagnostics from the child-grid source; the
    # first model step replaces them through SFCLAY/LSM/PBL in WRF
    # ordering (same convention as the experiment path's warm seed).
    import cupy as cp
    # A child on its OWN geography carries the land-model fields a
    # standalone run of its grid initializes from its static build (leaf
    # area on the start date, the greenness range, the snow albedo), the
    # way gpuwm.ingest.hrrr_physics seeds them; a surface that carries
    # none (a child-grid file, the parent-interpolated surface) leaves the
    # driver's own initialization, as before.
    for source_name, field_name in (("LAI", "lai"), ("SHDMIN", "shdmin"),
                                    ("SHDMAX", "shdmax")):
        value = fields.get(source_name)
        if value is not None and field_name in driver.fields:
            driver.fields[field_name][...] = cp.asarray(
                value, dtype=cp.float32)
    if (int(cfg.sf_surface_physics) == 3 and cfg.rdlai2d
            and terrain_drag_static is not None
            and terrain_drag_static.get("LAI12M") is not None
            and "lai" in driver.fields):
        from gpuwm.core.landuse import surface_leaf_area
        driver.fields["lai"][...] = cp.asarray(
            surface_leaf_area(cfg, terrain_drag_static["LAI12M"], start_time),
            dtype=cp.float32)
    if (int(cfg.sf_surface_physics) == 3 and cfg.usemonalb
            and "snoalb" in driver.fields):
        from gpuwm.core.landuse import surface_snow_albedo
        driver.fields["snoalb"][...] = cp.asarray(
            surface_snow_albedo(cfg, terrain_drag_static, None), dtype=cp.float32)
    noah_params = getattr(driver, "noah_params", None)
    if (fields.get("SNOALB") is not None and noah_params is not None
            and "snoalb" in driver.fields):
        from gpuwm.core.noah import noah_initial_snow_albedo
        driver.fields["snoalb"][...] = cp.asarray(
            noah_initial_snow_albedo(
                fields["SNOALB"], landuse.ivgtyp,
                noah_params, rdmaxalb=cfg.rdmaxalb),
            dtype=cp.float32)
    seed_surface(driver.fields, fields, cp)
    seed_leaves(driver, cfg, fields)
    if mosaic_landuse is not None:
        _attach_child_mosaic(driver, cfg, mosaic_landuse)
    return driver


def seed_surface(held, fields, xp) -> None:
    """The parent's surface at the start, into the driver's own fields.

    The last four are there for a followed nest alone
    (:func:`parent_ground_water`): RUC's first step keeps a ground vapour
    between 0 and 0.1 and otherwise takes saturated ground.
    """
    for source_name, field_name in (
            ("PSFC", "psfc"), ("T2", "t2"), ("Q2", "q2"), ("TH2", "th2"),
            ("U10", "u10"), ("V10", "v10"), ("UST", "ust"),
            ("QVG", "qvg"), ("QCG", "qcg"), ("SOILT1", "soilt1"),
            ("CANWAT", "canwat")):
        value = fields.get(source_name)
        if value is not None and field_name in held:
            held[field_name][...] = xp.asarray(value, dtype=xp.float32)


def seed_leaves(driver, cfg, fields) -> None:
    """The parent's leaf water where the land model is not RUC: on land alone, and no more than its leaves hold."""
    if fields.get("CANWAT") is not None and int(cfg.sf_surface_physics) != 3:
        from gpuwm.ingest import leaf_water

        leaf_water.seed(driver, cfg, {leaf_water.WPS_FIELD: fields["CANWAT"]})


def parent_ground_water(args, cfg) -> tuple[str, ...]:
    """What a followed nest reads of its parent's ground water, by its land model; nothing for any other child.

    Noah, Noah-MP, Pleim-Xiu and SSiB hold only the water on the leaves that a
    start does not already take, and their own start empties them: every newly
    covered strip was dry, whatever had rained on it.
    """
    from gpuwm import wrf_exact
    from gpuwm.offline_child import GROUND_WATER_FIELDS

    if not getattr(args, "moving_child", False) or wrf_exact.ENABLED:
        return ()
    scheme = int(cfg.sf_surface_physics)
    return GROUND_WATER_FIELDS if scheme == 3 else ("CANWAT",) if scheme in (2, 4, 7, 8) else ()


def takes_parent_ground(args, cfg) -> bool:
    """Whether this child starts with its parent's ground vapour and leaf water.

    A followed nest with RUC does: it starts its land model anew at every
    move.  Any other child, and every one under ``GPUWM_WRF_EXACT=1``, starts
    as WRF's land model does on its own.
    """
    from gpuwm import wrf_exact

    return (bool(getattr(args, "moving_child", False)) and int(cfg.sf_surface_physics) == 3
            and not wrf_exact.ENABLED)


def _attach_child_mosaic(driver, cfg, mosaic_landuse):
    """Build tiles last, so each tile starts from the final surface column."""
    from gpuwm.core.landuse import ruc_fractional_seaice
    from gpuwm.core.noah_mosaic_door import attach_noah_mosaic_to_driver

    attach_noah_mosaic_to_driver(
        driver, cfg, landusef=mosaic_landuse["landusef"],
        processed=mosaic_landuse["processed"],
        landuse_attrs=mosaic_landuse["landuse_attrs"],
        landmask=mosaic_landuse["landmask"],
        fractional_seaice=ruc_fractional_seaice(cfg))


def _child_ozone_routing(driver):
    """Where this child's radiation took its ozone from, for the report.

    One of :data:`gpuwm.core.cam_ozone.OZONE_ROUTINGS`, or ``None`` when the
    child's radiation carries no ozone routing at all: no radiation, or a
    scheme that builds its own gas profile rather than reading the WRF CAM
    climatology.  ``None`` is a third state and is reported as one, because
    a missing key would read as "not recorded" for a run that has an answer.
    """
    from gpuwm.core.radiation_composition import legacy_radiation_adapter
    scheme = getattr(driver, "radiation_callable", None)
    adapter = None if scheme is None else legacy_radiation_adapter(scheme)
    return None if adapter is None else adapter.ozone_routing


def _jsonable(value):
    """Plain JSON types for a receipt built from mappings, tuples and numpy."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _create_output_root(path: Path) -> Path:
    """Reserve one output tree without ever adopting a prior run's."""
    return reserve_output_root(path, flag="--outdir")


def _survey_nonfinite_child(streaming, stepper, child) -> dict:
    """The field survey behind a non-finite refusal, which cannot raise.

    THE WHOLE POINT of this survey is that a diagnostic died in front
    of the refusal it was decorating: 2.7.5 coerced a ``None`` CFL with
    ``float()`` in the health line immediately before "offline child
    became non-finite at step N" (``offline_child_run.py`` lines 1460
    and 1477 of the 2.7.5 tree) and the reader got a ``TypeError``
    traceback instead of the sentence.  A survey that can fail -- a device out of memory on a card
    that just filled itself, a carrier in a shape this does not expect --
    must therefore fail INTO the capsule and never over it.  A survey
    that could not be taken says so in the capsule, with its own error,
    and the refusal is raised either way.
    """

    try:
        streaming.refresh_streamed_state(stepper, child)
        from gpuwm.core.dycore import nonfinite_field_survey

        return nonfinite_field_survey(child)
    except BaseException as error:  # noqa: BLE001 - see the docstring
        return {"fields": [], "surveyed": [],
                "error": " ".join(f"{type(error).__name__}: {error}".split())}


def _survey_nonfinite_store(stepper) -> dict:
    """:func:`_survey_nonfinite_child` for a child whose state was given back.

    The same survey over the same carriers, read from the host store the
    tile sweep writes; like the other, it fails into the capsule.

    The store is keyed by restart member names (``state/u``, ``state/thp``:
    tilestream.physics_inventory.carrier_manifest), not by the state's
    attribute names.  Looking the bare names up found nothing, and a child
    that had just gone non-finite was told "No allocated carrier was still
    non-finite when the survey ran".
    """
    try:
        from types import SimpleNamespace

        from gpuwm.core.dycore import (NONFINITE_SURVEY_CARRIERS,
                                       nonfinite_field_survey)
        store = stepper.read_store()
        return nonfinite_field_survey(SimpleNamespace(**{
            attribute: store[f"state/{attribute}"]
            for attribute, _ in NONFINITE_SURVEY_CARRIERS
            if f"state/{attribute}" in store}))
    except BaseException as error:  # noqa: BLE001 - see _survey_nonfinite_child
        return {"fields": [], "surveyed": [],
                "error": " ".join(f"{type(error).__name__}: {error}".split())}


#: What a health reading IS, carried beside the reading itself.  A
#: number is ``"measured"``; a reading nothing ever produced is
#: ``"not computed"``; a reading that exists and is not finite is
#: ``"non-finite"``.  For both non-numbers the reading itself is
#: ``null``, which is what keeps every document this outcome writes
#: openable by a strict JSON reader.
READING_MEASURED = "measured"
READING_NOT_COMPUTED = "not computed"
READING_NON_FINITE = "non-finite"

#: The two spellings that are not a quantity, so not a thing a unit can
#: be put after.  One tuple, read by the row renderer and by the state
#: preserver, because a guard written against one spelling and not the
#: other is the defect this replaces.
READING_STATES_WITHOUT_A_NUMBER = (READING_NON_FINITE, READING_NOT_COMPUTED)


def _health_reading(value):
    """One health number as ``(value, state)``, never a non-finite float.

    The distinction is kept because it IS the reading: ``"non-finite"``
    is a number that went, and ``"not computed"`` is a number nothing
    ever produced (:func:`gpuwm.core.dycore.decode_stability_record`
    computes no CFL from fields that are not finite).  Flattening both to
    ``null`` would say the same thing about a field that blew up and a
    field nobody measured, which on this outcome is the whole reading.
    """

    if value is None:
        return None, READING_NOT_COMPUTED
    value = float(value)
    if not math.isfinite(value):
        return None, READING_NON_FINITE
    return value, READING_MEASURED


def _refresh_child_checkpoint(stepper, child):
    """Refresh the resident state read by the child checkpoint writer."""
    from gpuwm.core import streaming

    count = streaming.refresh_streamed_state(stepper, child)
    if streaming.is_streaming(stepper):
        # The legacy radiation adapter retains its last ozone grid outside
        # the swept inventory. Use the same assembled windows as the store
        # writer before taking the resident checkpoint manifest.
        retained = stepper._restart_only_members()
        if "radiation/o33d_grid" in retained:
            child.physics.radiation_callable._o33d_grid = retained["radiation/o33d_grid"]
    return count


def _read_child_health(child_stability, child, cfg):
    """Read the child at initialization and on each health check."""
    # The fold classifies cells at sweep time using the configured width.
    # The resident reduction needs the same width when the record is read.
    width = int(getattr(cfg, "spec_bdy_width", 0) or 0) or None
    return child_stability(child, cfg, boundary_width=width)


def child_health_log_fields(record) -> dict:
    """The health numbers one child step records, from its stability record.

    THE CARRYING SHAPE.  ``w_max`` and ``cfl`` are each a number or
    ``null``, and ``w_max_state`` / ``cfl_state`` beside them is
    ``"measured"``, ``"non-finite"`` or ``"not computed"``.  A non-finite
    reading never leaves here as a float, so the ``child_step`` event
    line and ``report.json`` are strict JSON on exactly the run that
    produces one, and the human row keeps both meanings rather than
    printing the same null twice.

    ``cfl`` travels as ``None``, never through ``float()``: the record's
    ``cfl`` IS ``None`` by construction whenever ``nan`` is true --
    :func:`gpuwm.core.dycore.decode_stability_record` computes no CFL
    from fields that are not finite -- and coercing it raised

        TypeError: float() argument must be a string or a real number,
        not 'NoneType'

    in the health line immediately before the refusal that names the
    breakage -- lines 1460 and 1477 of the 2.7.5 tree.  So a child
    that went non-finite, which is the one event this record exists to
    report, died with that traceback at exit 1 instead of with the
    capsule :func:`describe_nonfinite_child` composes -- which reads this
    record's ``w_max`` and ``cfl`` back over the last several checks, so
    the ``None`` this function is careful to pass through is a value the
    refusal prints as "not computed" rather than a hole in the trend.
    """

    cfl, cfl_state = _health_reading(record["cfl"])
    w_max, w_max_state = _health_reading(record["w_max"])
    return {"nan": bool(record["nan"]),
            "cfl": cfl, "cfl_state": cfl_state,
            "w_max": w_max, "w_max_state": w_max_state}


def w_max_location(record, *, nz: int, ny: int, nx: int) -> dict | None:
    """Where one health record's |w| maximum is, and how far from an edge.

    ``record["w_argmax"]`` is the flat index of the maximum on w's own
    ``(nz + 1, ny, nx)`` grid, which both health kernels reduce on every
    check (:func:`gpuwm.core.dycore.decode_stability_record`).  Returned
    as ``{"cell": {"k", "j", "i"}, "edge": name, "edge_cells": n}``: the
    lateral edge nearest the cell and how many cells in from it it sits,
    0 being the boundary row itself.  ``None`` when the record carries no
    finite maximum or no index inside the grid, because a place for a
    number that went is not a place.
    """

    w_max = record.get("w_max")
    index = record.get("w_argmax")
    if index is None or w_max is None:
        return None
    try:
        if not math.isfinite(float(w_max)):
            return None
        nz, ny, nx, index = int(nz), int(ny), int(nx), int(index)
    except (TypeError, ValueError):
        return None
    if ny <= 0 or nx <= 0 or not 0 <= index < (nz + 1) * ny * nx:
        return None
    k, rest = divmod(index, ny * nx)
    j, i = divmod(rest, nx)
    edge, cells = min((("south", j), ("north", ny - 1 - j),
                       ("west", i), ("east", nx - 1 - i)),
                      key=lambda item: item[1])
    return {"cell": {"k": k, "j": j, "i": i}, "edge": edge,
            "edge_cells": cells}


def child_health_trend_row(*, step, model_seconds, record, cfg) -> dict:
    """One health check as the run loop keeps it for the capsule.

    Both readings in the carrying shape :func:`child_health_log_fields`
    produces, plus WHERE the |w| maximum was (``w_max_cell``) and the
    lateral edge nearest it (``w_max_edge``), both ``null`` on a check
    whose maximum was not measured.  The place is kept because it is the
    one location a blow-up leaves that means anything: the survey taken
    after the fields have gone can only box what had already spread, and
    the last measured maximum's place is the nearest thing to where the
    climb started.
    """

    fields = child_health_log_fields(record)
    where = (w_max_location(record, nz=cfg.nz, ny=cfg.ny, nx=cfg.nx)
             if fields["w_max_state"] == READING_MEASURED else None)
    return {"step": int(step),
            "model_seconds": float(model_seconds),
            "w_max": fields["w_max"],
            "w_max_state": fields["w_max_state"],
            "cfl": fields["cfl"],
            "cfl_state": fields["cfl_state"],
            "w_max_cell": None if where is None else where["cell"],
            "w_max_edge": (None if where is None else
                           {"edge": where["edge"],
                            "cells": where["edge_cells"]})}


#: How far back the non-finite capsule reads the health record, in MODEL
#: seconds.  Five minutes: long enough that a reader is shown a trend
#: rather than two samples, short enough that every number quoted belongs
#: to the blow-up rather than to the calm hour before it.
NONFINITE_TREND_SECONDS = 300.0

#: The most checks that window is ever spelled out as, whatever the
#: cadence.  A one-second health cadence would otherwise quote 301 rows
#: into a capsule a run view shows a few lines of.
NONFINITE_TREND_CHECKS_MAX = 12


def nonfinite_trend_checks(cadence_seconds) -> int:
    """How many health checks cover the window, FROM the record's cadence.

    The window is a duration, not a row count: at the default 60-second
    cadence it is six checks and at a 300-second one it is two, and both
    cover the same five minutes of model time.  Deriving it from the
    cadence is what keeps the sentence "over the last 300 model seconds"
    true for a run that chose its own ``--health-interval-seconds``.

    The capsule quotes this many checks PLUS the one that found the
    fields gone, which is the row the window is measured back from and
    carries no w_max and no CFL of its own.
    """

    try:
        cadence = float(cadence_seconds)
    except (TypeError, ValueError):
        return 2
    if not math.isfinite(cadence) or cadence <= 0.0:
        return 2
    return max(2, min(NONFINITE_TREND_CHECKS_MAX,
                      int(math.ceil(NONFINITE_TREND_SECONDS / cadence)) + 1))


def _number(value, digits: int = 4) -> str:
    """One measured number, at the precision a reader can check it to."""

    if value is None:
        return "not computed"
    value = float(value)
    if not math.isfinite(value):
        return "non-finite"
    return f"{value:.{digits}g}"


def _reading(row, name: str, digits: int = 4) -> str:
    """One health reading out of a trend row, as a reader reads it.

    The state word wins when the row carries one, because the value
    beside it is ``null`` for BOTH non-numbers and the value alone can no
    longer tell them apart.  A row built before the state words existed,
    or by hand, still reads correctly: :func:`_number` spells a bare
    ``None`` "not computed" and a bare non-finite float "non-finite".
    """

    state = row.get(f"{name}_state")
    if state in READING_STATES_WITHOUT_A_NUMBER:
        return state
    return _number(row.get(name), digits)


def _health_row(row) -> dict:
    """One trend row with both readings in the carrying shape.

    :func:`describe_nonfinite_child` is handed the run loop's own trend,
    whose rows already come from :func:`child_health_log_fields` -- and
    it is also the composer a test, a sibling door or a later route can
    call with rows of its own.  Normalising here is what makes the
    capsule a document that cannot carry a non-finite float whoever built
    the row, which is the property ``report.json``, the ``child_step``
    line and the run-plan ``failed`` event are all written under.
    """

    row = dict(row)
    for name in ("w_max", "cfl"):
        if name not in row and f"{name}_state" not in row:
            continue
        value, state = _health_reading(row.get(name))
        given = row.get(f"{name}_state")
        # A row that already carries its state word keeps it: with the
        # value null for both non-numbers, re-deriving the state from the
        # value alone would turn every "non-finite" row into a
        # "not computed" one.
        if value is None and given in READING_STATES_WITHOUT_A_NUMBER:
            state = given
        row[name] = value
        row[f"{name}_state"] = state
    return row


def _plain_list(names) -> str:
    """``[a, b, c]`` as ``a, b and c``; one name as itself."""

    names = [str(name) for name in names]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + f" and {names[-1]}"


def _survey_box(entry: dict) -> dict:
    """A surveyed carrier's bounding box, axes in (k, j, i) order."""

    box = {str(label): [int(bounds[0]), int(bounds[1])]
           for label, bounds in (entry.get("bounding_box") or {}).items()}
    order = {"k": 0, "j": 1, "i": 2}
    return dict(sorted(box.items(), key=lambda item: order.get(item[0], 3)))


def _survey_edges(entry: dict) -> list[str]:
    """The lateral edges a surveyed box reaches, on the carrier's own grid.

    Read from the entry when the survey wrote them, and derived from its
    box and shape when it did not, so an entry built by hand or by an
    older survey is judged the same way.
    """

    from gpuwm.core.dycore import nonfinite_box_edges

    if entry.get("edges") is not None:
        return [str(edge) for edge in entry["edges"]]
    return nonfinite_box_edges(entry.get("bounding_box"), entry.get("shape"))


def _box_text(box: dict) -> str:
    return ", ".join(f"{label} {bounds[0]}-{bounds[1]}"
                     for label, bounds in box.items())


def _box_cell(box: dict) -> dict | None:
    """The one cell a box is, when it is one cell; otherwise ``None``."""

    if not box or any(bounds[0] != bounds[1] for bounds in box.values()):
        return None
    return {label: bounds[0] for label, bounds in box.items()}


def _edge_clause(edges, *, cell: bool) -> str:
    if not edges:
        return ""
    plural = "s" if len(edges) > 1 else ""
    if cell:
        return f", on the {_plain_list(edges)} edge{plural}"
    return f", a box that touches the {_plain_list(edges)} edge{plural}"


def _survey_line(entry: dict) -> str:
    """One surveyed carrier, as the capsule prints it.

    One cell is named and nothing else, because a bounding box around a
    single cell is that cell written twice.  Many cells are a count and
    the box they fall inside, which is the difference between a column
    that went, a plume that went, and a field that has gone entirely.  No
    single cell of many is named: which of them went first is not
    something a survey taken afterwards can know.
    """

    from gpuwm.core.dycore import format_survey_cell

    box = _survey_box(entry)
    edges = _survey_edges(entry)
    cell = _box_cell(box)
    if int(entry["count"]) == 1 and cell is not None:
        return (f"{entry['field']}: 1 cell at {format_survey_cell(cell)}"
                + _edge_clause(edges, cell=True))
    return (f"{entry['field']}: {int(entry['count']):,} cells of "
            f"{int(entry['size']):,}, all inside {_box_text(box)}"
            + _edge_clause(edges, cell=False))


def _nonfinite_extent(fields) -> tuple[dict, list[str], int]:
    """The box every surveyed carrier's non-finite cells fall inside.

    The union of the carriers' own boxes, the edges any of them reaches,
    and the cells counted between them.  A staggered carrier's box is on
    its own grid, one wider along its stagger, so the union is the range
    of indices the non-finite values occupy and not a claim about any one
    field.
    """

    from gpuwm.core.dycore import NONFINITE_SURVEY_EDGES

    box: dict = {}
    reached: set[str] = set()
    total = 0
    for entry in fields:
        total += int(entry["count"])
        reached.update(_survey_edges(entry))
        for label, (low, high) in _survey_box(entry).items():
            if label in box:
                box[label] = [min(box[label][0], low),
                              max(box[label][1], high)]
            else:
                box[label] = [low, high]
    order = {"k": 0, "j": 1, "i": 2}
    box = dict(sorted(box.items(), key=lambda item: order.get(item[0], 3)))
    edges = [name for _axis, _end, name in NONFINITE_SURVEY_EDGES
             if name in reached]
    return box, edges, total


def _found_text(fields) -> str:
    """What the check found, in the words the survey can stand behind.

    The fields, the box they fall inside and how many cells, and whether
    that box touches a lateral edge.  One cell is named only when the
    whole non-finite set IS one cell.
    """

    from gpuwm.core.dycore import format_survey_cell

    if not fields:
        return "non-finite values"
    names = [str(entry["field"]) for entry in fields]
    box, edges, total = _nonfinite_extent(fields)
    cell = _box_cell(box)
    if cell is not None:
        return (f"{_plain_list(names)} non-finite at one cell, "
                f"{format_survey_cell(cell)}"
                + _edge_clause(edges, cell=True))
    if len(names) == 1:
        counted = f" in {total:,} cell{'s' if total != 1 else ''}"
    else:
        counted = f", {total:,} cells between them"
    return (f"{_plain_list(names)} non-finite{counted}, all inside "
            f"{_box_text(box)}" + _edge_clause(edges, cell=False))


def _edge_distance_text(edge: dict | None) -> str:
    if not edge:
        return ""
    cells = int(edge["cells"])
    if cells == 0:
        return f", on the {edge['edge']} edge"
    return (f", {cells} cell{'s' if cells != 1 else ''} in from the "
            f"{edge['edge']} edge")


def describe_nonfinite_child(*, step, total_steps, model_seconds,
                             run_seconds, cadence_seconds, trend, survey,
                             regime=None, render_command=None) -> dict:
    """The capsule a reader is handed when a child stops being finite.

    WHAT BREAKAGE THIS PREVENTS (gate law).  "offline child became
    non-finite at step 6624" was the whole of what a blown-up child said,
    and it is the one sentence that sends a reader back to re-run the
    thing to learn anything at all: it names no field, no place in the
    grid, no model time, and none of the trend the health record was
    already holding.  On the run this was built from, that record held
    six checks of w_max climbing 10.73, 13.22, 15.77, 18.12, 21.05,
    22.97 m/s over the five minutes before the end, with the CFL never
    leaving the 0.19-0.21 band -- a reading that says plainly the time
    step was not what ran out -- and every one of those numbers was
    dropped at the moment it mattered.

    WHAT THE SENTENCE CLAIMS, and no more.  The fields found non-finite
    at the health check after step N, the box they fall inside with its
    cell count, and whether that box touches a lateral edge.  It used to
    name "the cell W went non-finite at", which was the lowest
    memory-order index of the whole non-finite set: always that set's
    lowest level and southmost row, so a block that had spread down to
    the ground read as a blow-up at k=0 on its south edge, and W, which
    is simply first in the survey's list, read as the field that failed
    first.  A single cell is named only when the set is one cell.  The
    last measured |w| maximum's place, which the trend rows carry, is
    the nearest thing to an origin the record holds, and the message
    says it as that.

    Returns the capsule as a document: ``summary`` is the one sentence
    the run-plan ``failed`` event carries and a run view shows first,
    ``message`` is the whole refusal, and the rest are the same facts as
    fields, so the sentence and ``report.json`` cannot disagree.

    THE CARRYING SHAPE, which this document is written under and which
    :func:`child_health_log_fields` produces: every ``trend`` row holds
    ``w_max`` and ``cfl`` as a number or ``null``, with ``w_max_state``
    and ``cfl_state`` beside them spelling ``"measured"``,
    ``"non-finite"`` or ``"not computed"``.  A row handed in any other
    shape is normalised to it here (:func:`_health_row`), so no reading
    this capsule carries can reach a serializer as a non-finite float --
    which is what lets ``report.json`` and the ``child_step`` line be
    written with ``allow_nan=False``, the receipt convention of the rest
    of this tree, on precisely the outcome whose readings went.
    """

    quoted = [_health_row(row) for row in
              list(trend)[-(nonfinite_trend_checks(cadence_seconds) + 1):]]
    finite = [row for row in quoted
              if row.get("w_max_state") == READING_MEASURED]
    fields = list((survey or {}).get("fields") or [])
    survey_error = (survey or {}).get("error")
    box, edges, _total = _nonfinite_extent(fields)

    if len(finite) >= 2:
        span = (float(finite[-1]["model_seconds"])
                - float(finite[0]["model_seconds"]))
        lead = ("w_max ran "
                + ", ".join(_reading(row, "w_max") for row in finite)
                + f" m/s over the {span:g} model seconds before ")
    elif len(finite) == 1:
        lead = (f"w_max read {_reading(finite[0], 'w_max')} m/s one check "
                "before ")
    else:
        lead = ""
    # The step and the model second come BEFORE the survey's findings:
    # a run view shows one line of this sentence, and those are the two
    # facts the old refusal had.
    summary = (f"The child blew up: {lead}the health check after step "
               f"{int(step)} of {int(total_steps)} (model second "
               f"{_number(model_seconds, 8)} of {_number(run_seconds, 8)}) "
               f"found {_found_text(fields)}.")

    paragraphs = [summary]
    if survey_error:
        paragraphs.append(
            "The field survey could not be taken, so this capsule names no "
            f"cell: {survey_error}")
    elif fields:
        paragraphs.append(
            "Non-finite fields at that check, listed dynamics first and "
            "then moisture, which is not the order they failed in:\n"
            + "\n".join(f"  {_survey_line(entry)}" for entry in fields))
    else:
        paragraphs.append(
            "No allocated carrier was still non-finite when the survey ran, "
            "so the reading came from the health record's own maxima (u, w "
            "and theta') and nothing narrower.")

    before = [row for row in finite if int(row["step"]) < int(step)]
    located = [row for row in before if row.get("w_max_cell")]
    when = []
    if before:
        # u, w and theta' only: those three maxima are all the check
        # reads, so a moisture carrier the survey lists may have gone
        # long before and the sentence must not date it.
        previous = int(before[-1]["step"])
        when.append(
            f"The check after step {previous}, {int(step) - previous} "
            "steps earlier, found u, w and theta' finite; the check reads "
            "only those three, and a survey taken afterwards cannot say "
            "which cell or which field went first.")
    elif fields:
        when.append("A survey taken after the fields have gone cannot say "
                    "which cell or which field went first.")
    last_w_max = None
    if located:
        from gpuwm.core.dycore import format_survey_cell

        row = located[-1]
        last_w_max = {"step": int(row["step"]),
                      "model_seconds": float(row["model_seconds"]),
                      "w_max": row["w_max"],
                      "cell": dict(row["w_max_cell"]),
                      "edge": (None if not row.get("w_max_edge")
                               else dict(row["w_max_edge"]))}
        when.append(
            f"The last |w| maximum measured, {_reading(row, 'w_max')} m/s "
            f"at the check after step {int(row['step'])}, was at "
            f"{format_survey_cell(row['w_max_cell'])}"
            f"{_edge_distance_text(row.get('w_max_edge'))}.")
    if when:
        paragraphs.append(" ".join(when))

    if quoted:
        rows = []
        for row in quoted:
            w_max = _reading(row, "w_max")
            # The unit rides the NUMBER, and the guard is on the RENDERED
            # text rather than on one spelling of it: "w_max non-finite
            # m/s" and "w_max not computed m/s" both read as a quantity
            # with a unit, and the whole point of either row is that
            # there is no quantity.  Written against the one spelling,
            # this guard covered the field that went and missed the field
            # nothing measured.
            unit = "" if w_max in READING_STATES_WITHOUT_A_NUMBER else " m/s"
            if unit and row.get("w_max_cell"):
                from gpuwm.core.dycore import format_survey_cell

                unit += f" at {format_survey_cell(row['w_max_cell'])}"
            rows.append(
                f"  step {int(row['step'])}"
                f"  model second {_number(row['model_seconds'], 8)}"
                f"  w_max {w_max}{unit}"
                f"  CFL {_reading(row, 'cfl')}")
        cadence_text = (f", {_number(cadence_seconds, 6)} model seconds apart"
                        if cadence_seconds else "")
        paragraphs.append(
            f"The last {len(quoted)} health checks{cadence_text}:\n"
            + "\n".join(rows))

    if regime is not None:
        paragraphs.append("This child's shape: " + regime["statement"])

    if render_command:
        paragraphs.append(
            "Next: every frame the run did reach is on disk and can be "
            "drawn by hand:\n  " + render_command)
    else:
        paragraphs.append(
            "Next: every frame the run did reach is on disk; `gpuwm render` "
            "draws them, and docs/public/DOWNSCALE.md says what a child "
            "that did not finish leaves behind.")

    return {
        "kind": "non-finite",
        "summary": summary,
        "message": "\n".join(paragraphs),
        "step": int(step),
        "total_steps": int(total_steps),
        "model_seconds": float(model_seconds),
        "run_seconds": float(run_seconds),
        "health_cadence_seconds": (None if cadence_seconds is None
                                   else float(cadence_seconds)),
        "fields": fields,
        "nonfinite_box": box or None,
        "nonfinite_edges": edges,
        "last_w_max": last_w_max,
        "surveyed": list((survey or {}).get("surveyed") or []),
        "survey_error": survey_error,
        "trend": quoted,
        "les_regime": regime,
        "render_command": render_command,
    }


class OfflineChildNonFinite(OfflineChildContractError):
    """A child whose own fields stopped being finite mid-integration.

    A RUN-TIME refusal, not an admission one, and it shares the contract
    error's class for one reason: that class is a ``ValueError``, and
    ``gpuwm.cli`` prints a ``ValueError`` as one message at exit 2 with
    no traceback.  Raised as a bare ``RuntimeError`` this capsule would
    reach its reader as the tail of a stack trace, which is the shape the
    2.7.5 failure already had and the reason none of it was readable.

    ``capsule`` is the document :func:`describe_nonfinite_child` built and
    ``summary`` is its first sentence, which is what the run-plan
    ``failed`` event carries.
    """

    def __init__(self, capsule: dict) -> None:
        super().__init__(capsule["message"])
        self.capsule = dict(capsule)
        self.summary = str(capsule["summary"])


def _parent_grid_metadata(path: Path) -> tuple[float, float, dict[str, object]]:
    """Parent geometry, plus the lineage attributes the child inherits.

    A downscaled child's initial state is the parent's history, so the
    child's initial condition descends from whatever the parent's did.
    The parent's initial-condition provenance is therefore copied
    forward verbatim -- it describes the ROOT of the lineage, which is
    the fact a published child chart must not lose.  The child's own
    time zero stays in ``START_DATE``, where WRF puts it.  A parent that
    carries no provenance (a stock-WRF archive, or a pre-1.4.1 file)
    hands the child nothing, and the child says nothing rather than
    inventing an analysis.  Opened through :func:`open_parent_history`,
    so a frame that cannot be read is refused naming it.
    """
    with open_parent_history(path, netCDF4.Dataset) as dataset:
        try:
            dx = float(dataset.getncattr("DX"))
            dy = float(dataset.getncattr("DY"))
        except AttributeError as exc:
            raise OfflineChildContractError(
                f"{path} lacks authoritative DX/DY attributes") from exc
        present = set(dataset.ncattrs())
        attrs = {
            name: dataset.getncattr(name)
            for name in (*_PROJECTION_ATTRS, *INITIAL_CONDITION_GLOBAL_ATTRS)
            if name in present
        }
    return dx, dy, attrs


def _history_refl_10cm(state, cfg, ticks):
    """Consume mature reflectivity, or write WRF's tick-zero initial field."""
    from gpuwm.core.refl import consume_refl_10cm, refl_10cm_is_stashed, analysis_refl_10cm
    from gpuwm.core.physics_inventory import REFL_10CM_MICROPHYSICS
    if refl_10cm_is_stashed(state):
        return consume_refl_10cm(state)
    if ticks == 0 and state.qv is not None and cfg.mp_physics in REFL_10CM_MICROPHYSICS:
        return analysis_refl_10cm(state, cfg, shape=(cfg.nz, cfg.ny, cfg.nx))
    return None


def _static_output_fields(state, *, device=False) -> dict[str, np.ndarray]:
    """The child's static map rows every frame carries, as host arrays."""
    import cupy as cp

    arrays = {
        "MAPFAC_M": state.msft, "MAPFAC_U": state.msfu, "MAPFAC_V": state.msfv,
        "F": state.f, "E": state.e, "SINALPHA": state.sina, "COSALPHA": state.cosa,
    }
    return arrays if device else {name: cp.asnumpy(a) for name, a in arrays.items()}


def _land_words(surface, state) -> dict[str, np.ndarray]:
    """LANDMASK and LU_INDEX of the child's files, with the ice ``state`` started on as WRF writes it."""
    from gpuwm.ingest.ice_snow import with_start_ice
    return with_start_ice({
        "LANDMASK": np.asarray(surface.fields["LANDMASK"], dtype=np.float32),
        "LU_INDEX": np.asarray(surface.fields["LU_INDEX"], dtype=np.float32),
    }, state, identity=surface.identity)


def _output_fields(state, initial, refl_field=None,
                   surface=None, store_frame=None,
                   statics=None, device=False, land=None) -> dict:
    import cupy as cp
    from gpuwm.io.wrfout import state_frame

    if store_frame is not None:
        # A host-store child whose whole-domain state was given back to its
        # tile buffers: the frame is the
        # store road's own (StreamedDomain.history_fields), and the static
        # rows below are the host copies taken before the release.
        result = dict(store_frame)
        if refl_field is not None:
            result["REFL_10CM"] = cp.asnumpy(refl_field)
        result.update({name: np.array(value, copy=True)
                       for name, value in statics.items()})
    elif device:
        from gpuwm.io.wrfout import _device_state_frame
        result = _device_state_frame(state, include_diagnostic_pressure=True)
        if refl_field is not None:
            result["REFL_10CM"] = refl_field
        result.update(_static_output_fields(state, device=True))
    else:
        result = state_frame(state, include_diagnostic_pressure=True)
        if refl_field is not None:
            result["REFL_10CM"] = cp.asnumpy(refl_field)
        result.update(_static_output_fields(state))
    result.update({
        "XLAT": np.asarray(initial.fields["XLAT"], dtype=np.float32),
        "XLONG": np.asarray(initial.fields["XLONG"], dtype=np.float32),
    })
    if surface is not None:
        # The two static land fields the experiment routes take from the
        # geography (gpuwm.runtime._metadata_frame) and this route has no
        # geography for.  It has something better: the child-grid surface
        # source it was warm-started from, which is where its land identity
        # legitimately comes from.  A child's own
        # history is itself a valid --child-surface-from file -- the same
        # completeness the parent's history now has, one generation down.
        # With the ice it started on, as WRF writes it; the readers of such a file take the ground under that ice.
        result.update(_land_words(surface, state) if land is None else land)
    return result


def _own_centre(lat, lon, projection_attrs, dx, dy) -> tuple[float, float]:
    """This grid's own centre, as WRF gives a nest (dyn_em/start_em.F:385-502).

    The middle mass point, or the mean of the two or four around the middle.
    A mean of latitudes is off the projection's centre by the bend of the
    parallels, 1.4e-5 degree at 9 km, which is more than
    :data:`gpuwm.obs.target_grid.GEOREF_TOLERANCE_DEG`; the projection takes
    that bend out.  Longitudes are averaged as differences from one of them,
    so a child over the date line is not centred on the other side of the
    earth.
    """
    from gpuwm.static.projection import WPS_MAP_PROJ_NAMES, projection_class

    def mean(lat, lon):
        first = lon[0, 0]
        return (float(np.mean(lat)),
                float(first + np.mean((lon - first + 180.0) % 360.0 - 180.0)))

    ny, nx = np.shape(lat)
    middle = np.ix_(sorted({(ny - 1) // 2, ny // 2}),
                    sorted({(nx - 1) // 2, nx // 2}))
    lat, lon = (np.asarray(np.asarray(value)[middle], dtype=np.float64) for value in (lat, lon))
    centre_lat, centre_lon = mean(lat, lon)
    kind = WPS_MAP_PROJ_NAMES.get(int(projection_attrs.get("MAP_PROJ", -1)))
    if lat.size > 1 and kind is not None and all(
            name in projection_attrs
            for name in ("TRUELAT1", "TRUELAT2", "STAND_LON")):
        there_lat, there_lon = mean(*projection_class(kind)(
            ref_lat=centre_lat, ref_lon=centre_lon,
            truelat1=float(projection_attrs["TRUELAT1"]),
            truelat2=float(projection_attrs["TRUELAT2"]),
            stand_lon=float(projection_attrs["STAND_LON"]),
            dx=float(dx), dy=float(dy),
            e_we=lat.shape[1] + 1, e_sn=lat.shape[0] + 1).latlon_mass())
        centre_lat += centre_lat - there_lat
        centre_lon += (centre_lon - there_lon + 180.0) % 360.0 - 180.0
    return centre_lat, (centre_lon + 180.0) % 360.0 - 180.0


def _write_frame(path: Path, state, cfg, initial, valid_time,
                 projection_attrs: dict[str, object], placement,
                 refl_field=None, surface=None,
                 history_selection=None, simulation_start=None,
                 history_parent_start=None, store_frame=None,
                 statics=None, history=None, landed=None,
                 store_checkpoint=False, snapshot_clock=None, store_order=None,
                 published=None, land=None) -> None:
    from gpuwm.io.child_history import HistoryFile
    from gpuwm.io.wrfout import severe_attrs, transport_attrs

    attrs = dict(projection_attrs)
    # The projection is the parent's; the centre is not.  ndown copies the
    # parent's CEN_LAT/CEN_LON into its child, and a reader that places a
    # grid by them (WPS intermediate files, observation grids) put the
    # child's data over the parent's centre.  MOAD_CEN_LAT stays the mother
    # domain's.
    centre_lat, centre_lon = _own_centre(
        initial.fields["XLAT"], initial.fields["XLONG"], projection_attrs,
        cfg.dx, cfg.dy)
    attrs["CEN_LAT"] = np.float32(centre_lat)
    attrs["CEN_LON"] = np.float32(centre_lon)
    # A segment of a moving step-down (gpuwm.moving_downscale) writes the
    # history of ONE moving nest: the forecast's start, and the segment's
    # place on its parent's lattice rather than in the cropped window it
    # was run in.  Written as the window place and the segment's own start,
    # every segment read to the renderer as a separate run, so no window
    # that spans a segment start (1 h rain, the 1 h maxima) was drawn on
    # the moving 1 km and 333 m grids of a WOOF setup-following run at any
    # hour (a recorded run, 2026-10-27).
    start = simulation_start or initial.valid_time
    i_start, j_start = (
        (placement.i_parent_start, placement.j_parent_start)
        if history_parent_start is None else history_parent_start)
    if surface is not None:
        # The land-use table identity, forwarded from the child's own
        # surface source.  read_child_surface_state requires these four as
        # EVIDENCE rather than assuming a table, so a child history file
        # that omitted them could not seed a grandchild however complete its
        # fields were -- and inventing them here would be exactly the
        # assumption that refusal exists to prevent.  ISOILWATER rides along
        # because stock WRF writes it too (share/output_wrf.F:973).
        identity = surface.identity
        attrs.update({
            "MMINLU": str(identity["MMINLU"]),
            "ISWATER": np.int32(identity["ISWATER"]),
            "ISLAKE": np.int32(identity["ISLAKE"]),
            "ISICE": np.int32(identity["ISICE"]),
            "ISOILWATER": np.int32(identity["ISOILWATER"]),
        })
    attrs.update({
        "GRID_ID": np.int32(cfg.grid_id),
        "PARENT_ID": np.int32(0),
        "I_PARENT_START": np.int32(i_start),
        "J_PARENT_START": np.int32(j_start),
        "PARENT_GRID_RATIO": np.int32(placement.parent_grid_ratio),
        "DT": np.float32(cfg.dt),
        "HYBRID_OPT": np.int32(cfg.hybrid_opt),
        "ETAC": np.float32(cfg.etac),
        # One forecast, one start: a moving step-down's segments continue
        # the forecast begun at the child's start the way a moving nest
        # continues across its moves, so START_DATE (which XTIME counts
        # from) is that start on every segment too, as in a moving nest's
        # history.
        "START_DATE": start.strftime("%Y-%m-%d_%H:%M:%S"),
        "SIMULATION_START_DATE": start.strftime("%Y-%m-%d_%H:%M:%S"),
        "GPUWM_OFFLINE_CHILD": np.int32(1),
    })
    if int(getattr(cfg, "use_theta_m", 0)):
        # THM beside this is moist theta, said as every other history writer
        # says it (gpuwm.io.wrfout).  Written only with a perimeter strip
        # before, so a child's frames were refused as the parent of the next
        # child: "requires parent archive USE_THETA_M=1 and native THM".
        attrs["USE_THETA_M"] = np.int32(cfg.use_theta_m)
    # From when the severe weather maxima count, as in the files of every other domain: without it their
    # first zeros read as "no storm".  Counted from START_DATE above, a following child's segments too.
    attrs.update(severe_attrs(cfg))
    attrs.update(transport_attrs(cfg))
    frame = _output_fields(state, initial, refl_field=refl_field,
                           surface=surface, store_frame=store_frame,
                           statics=statics, device=history is not None, land=land)
    # The child's own [output] selection, from its own child config.  A
    # refined child at a fraction of the parent's spacing is exactly the
    # domain whose history fills a disk, and `gpuwm downscale` is the one
    # RunConfig-TOML route that writes a wrfout, so the table is real
    # here rather than validated-and-ignored.  ``None`` -- and the FULL
    # default -- leaves the frame and the header byte-identical.
    if history_selection is not None:
        # A whole file every full_history_interval_s and the light set in
        # between, by the rule every other history writer uses.  Counted from
        # the forecast's start, so a segment of a moving child keeps the pace.
        history_selection = history_selection.for_lead((valid_time - start).total_seconds())
        if store_order is None:
            frame, history_attrs = history_selection.apply(frame)
        else:
            # The host worker already omitted unselected store rows.
            # The header must still describe the complete offered set.
            produced = tuple(dict.fromkeys((*store_order, *frame)))
            frame = {name: frame[name] for name in history_selection.select(produced)}
            history_attrs = history_selection.wrfout_attrs(produced)
        attrs.update(history_attrs)

    # A WRF Times record has only whole seconds. Freeze the clock rows
    # after selection and before hand-off, in the order the writer appends
    # them. A moving segment counts from the file's original START_DATE.
    if snapshot_clock is not None and start == initial.valid_time:
        elapsed, step = snapshot_clock
        frame["XTIME"] = np.asarray(elapsed / 60.0, dtype=np.float32)
        frame["ITIMESTEP"] = np.asarray(step, dtype=np.int32)
    elif valid_time.microsecond:
        from gpuwm.io.wrfout import between_seconds_stamp
        frame.update(between_seconds_stamp(valid_time, attrs))

    write = HistoryFile(
        path, valid_time.strftime("%Y-%m-%d_%H:%M:%S"),
        dict(nx=cfg.nx, ny=cfg.ny, nz=cfg.nz, dx=cfg.dx, dy=cfg.dy,
             title="gpuwm native standalone offline child", global_attrs=attrs,
             soil_layers=soil_layer_count(cfg)), published=published)
    if history is None:
        write(frame)
        if landed is not None:
            landed()
    elif store_checkpoint:
        if not history.submit_host_snapshot(frame, write, landed):
            history.submit_store(frame, write, landed)
    else:
        history.submit(frame, write, landed)


def _publish_later(path: Path, state, *where, frozen, surface=None, **options):
    """What the thread behind the solver does with a frame whose rows were copied from the store.

    That thread has no state.  What only the state knows is asked here, before the frame is handed over.  THE BREAKAGE
    THIS CLOSES: the ice a child in tiles had started on was asked of no state, and every frame between two checkpoints
    called a frozen lake LANDMASK 0 and LU_INDEX 21, where the whole domain and WRF write 1 and the ice category.
    """
    land = None if surface is None else _land_words(surface, state)

    def publish():
        _write_frame(path, None, *where, store_frame=frozen(), store_order=frozen.produced,
                     surface=surface, land=land, **options)
    return publish


def run(args: argparse.Namespace) -> dict[str, object]:
    """One offline child, with its progress receipts published.

    The receipts wrap the whole run so that the LAST event a reader sees
    is always terminal: ``completed`` for a run that produced a report,
    ``failed`` carrying the sentence for one that did not -- including a
    refusal raised before the model started, where the stream exists but
    is empty and the emit is a no-op.
    """

    from gpuwm import ownership
    from gpuwm.offline_child import output_owner_path

    # A folder this call reserves itself (the direct door; ``gpuwm
    # downscale`` reserves before it gets here and releases after) gives
    # up its owner file when the run ends, however it ends.  Only a claim
    # this call took is released: one an outer caller holds stays held.
    outdir = getattr(args, "outdir", None)
    owner_path = None if outdir is None else output_owner_path(outdir)
    held_before = None if owner_path is None else ownership.held_claim(owner_path)
    try:
        # A stop is a way this run ends, recorded like the others: SIGTERM
        # raises where the child is, as SIGINT always has, and both reach
        # the stop path below (:func:`stop_on_signal`).
        from gpuwm.core import arwen_plus
        with arwen_plus.offline_child_scope(), stop_on_signal():
            return _run_with_receipts(args)
    finally:
        held_after = None if owner_path is None else ownership.held_claim(owner_path)
        if held_after is not None and held_after is not held_before:
            held_after.release()


def _chain_seconds(args, start_time) -> float:
    """How long a following child had run when this segment of it starts; 0 for a child of its own."""
    chain_start = getattr(args, "simulation_start", None)
    if (getattr(args, "warm_start", None) or {}).get("whole"):
        return 0.0      # its own clock already counts from the chain's start
    return 0.0 if chain_start is None else (start_time - chain_start).total_seconds()


def _store_frame(stepper) -> dict:
    """One history frame read from the stepper's store; a split child's is a copy still under way, waited for here."""
    frame = stepper.history_fields()
    return frame.materialize() if getattr(frame, "deferred", False) else frame


@dataclass(frozen=True)
class _SegmentCounts:
    """The steps and seconds a child's lines and report name: its own.

    A segment of a following child that is carried on whole runs on the
    nest's clock (gpuwm.offline_child_carry), which stands at the end of the
    segment before when it starts. A reader of the lines adds the segments
    itself, so ``step``, ``total_steps``, ``elapsed_seconds``,
    ``model_seconds`` and ``run_seconds`` count from the segment's start for
    every segment, carried on or not. ``nest_seconds`` beside them is the time
    since the nest's start; a child of its own has none.
    """

    steps: int = 0                      # done before this segment started
    ticks: int = 0
    tick_den: int = 1
    nest_offset: float | None = None    # what the nest's time is ahead of this clock
    per_step: Fraction = Fraction(1)    # clock marks in one configured step, under a variable clock
    live: object = None                 # that clock, which alone knows how many steps a time took

    @classmethod
    def of(cls, args, carry, clock, start_time, unit=None) -> _SegmentCounts:
        done = 0 if carry is None else int(carry.steps)
        nest = (0.0 if carry is not None else None if getattr(args, "simulation_start", None) is None
                else _chain_seconds(args, start_time))
        count_ticks = int(clock.spec.step_ticks) if unit is None else int(unit * clock.tick_den)
        return cls(done, done * count_ticks, int(clock.tick_den), nest,
                   Fraction(int(clock.spec.step_ticks), count_ticks))

    def step(self, step) -> int:
        return int((step - self.steps) / self.per_step) if self.live is None else self.live.told(step)

    def seconds(self, clock) -> float:
        """As ``clock.elapsed_seconds`` of a clock that began with this segment."""
        return (int(clock.ticks) - self.ticks) / self.tick_den

    def nest(self, clock) -> dict[str, float]:
        return ({} if self.nest_offset is None else
                {"nest_seconds": self.nest_offset + float(clock.elapsed_seconds)})


def _say_now(tell, event, **row) -> None:
    tell(event, **row)


def _run_with_receipts(args: argparse.Namespace) -> dict[str, object]:
    from gpuwm.moving_close import settled_on_the_way_out

    progress = _ChildProgress()
    seam = getattr(args, "_seam", None)
    closing = getattr(seam, "after", None)
    report = _with_failure_receipts(progress, lambda: settled_on_the_way_out(
        getattr(seam, "before", None), lambda: _run_with_history(args, progress, closing)))
    if closing is not None and closing.taken:
        # A following child's segment with a successor: only its files are
        # left (gpuwm.moving_close). They are finished, and an error in them
        # is recorded, exactly as below, on that thread.
        files = closing.work
        closing.work = lambda: _after_forecast(
            args, progress, _with_failure_receipts(progress, files), closing)
        closing.start()
        return report
    return _after_forecast(args, progress, report)


def _run_with_history(args, progress, closing=None):
    from contextlib import ExitStack
    from gpuwm.io.child_history import ChildHistory

    with ExitStack() as stopping, ExitStack() as files:
        progress.history = files.enter_context(ChildHistory())
        try:
            report = _run(args, progress)
            if closing is not None and closing.taken:
                # The history writer and its buffers go with the files.
                closing.work = _files_beside(
                    closing.work, files.pop_all(), progress.history, progress.checkpoints)
        except BaseException as error:
            if _stopped_by_user(error):
                # Protect the history drain as well as the checkpoint
                # from a second signal while recording the first stop.
                stopping.enter_context(_stop_signals_held())
                progress.history.stop()
            if progress.checkpoints is not None:
                with _stop_signals_held():
                    progress.history.finish_followed(error)
                    progress.checkpoints.finish_after_error(error)
            raise
        finally:
            progress.checkpoints = None
    return report


def _files_beside(finish, files, history, checkpoints):
    """The files of a finished segment, with the history writer's own ending."""
    def work():
        from gpuwm.child_inputs import input_reads

        with files, input_reads():
            try:
                return finish()
            except BaseException as error:
                # The frames first, as in the old order: the checkpoint
                # follows the last of them, or its failure.
                history.finish_followed(error)
                checkpoints.finish_after_error(error)
                raise
    return work


def _with_failure_receipts(progress, work):
    try:
        return work()
    except BaseException as error:
        if _stopped_by_user(error):
            # A STOP IS NOT A FAILURE.  It was published as one -- event
            # ``failed``, report FAIL, "Why it stopped: KeyboardInterrupt"
            # -- and a SIGTERM was not published at all.
            with _stop_signals_held():
                _record_stop(progress, error)
            raise
        # Drawing stops before anything is counted, so the banner, the
        # report and the folder agree and no picture lands after them.
        # A stop draws nothing more (the desktop kills a run 5 s after
        # asking it to stop); a child that failed on its own finishes
        # the frames it already wrote.
        progress.stop_live_products(halt=_stopped_by_user(error))
        # The run did not finish, so it KEEPS what it drew and says so
        # twice: the early render's pictures stay where they are under a
        # banner naming the stop, and the same facts go into the report
        # this run leaves behind.  Every way a child stops reaches here
        # -- non-finite, a refusal raised mid-run, an interrupt -- so
        # there is one answer rather than one per cause, and the wait
        # inside the keep is what stops the render subprocess outliving
        # this process.
        kept = progress.keep_early_render(_stop_reason(error))
        # AND A RUN THAT BLEW UP LEAVES A DOCUMENT.  Every other outcome
        # of this route writes ``report.json`` -- a pass, a pass whose
        # pictures failed, a forecast its own health check refused -- and
        # the one outcome that wrote nothing was the one a reader most
        # needs to read afterwards, because the process was gone and the
        # event stream was all that was left of it.  Written from what
        # stopped the run (:func:`_stop_capsule`) and from what the keep
        # left on disk, so the banner, the sentence and the document are
        # the same facts.  EVERY stop, not only the ones that composed a
        # capsule: gating the document on the capsule left the interrupt,
        # the dead mount and the contract error raised mid-run writing a
        # banner over kept pictures and no report beside it, which is
        # this same hole three exception classes narrower.
        _publish_failure_report(progress, _stop_capsule(error), kept=kept)
        progress.failed(error)
        progress.end("failed")
        progress.close()
        raise


def _after_forecast(args, progress, report, closing=None):
    if (report["result"] == "PASS" and progress.render_plan is None
            and getattr(progress, "_columns", None) is not None
            and getattr(args, "moving_child", False)):
        if closing is not None:
            closing.columns = progress, report      # passed on by the successor (Closing.settle)
            return report
        from gpuwm.moving_window import defer_columns
        if defer_columns(progress, report):
            return report
    return _finish_child_receipts(progress, report)


def _finish_child_receipts(progress, report):
    if str(report["result"]) != "PASS":
        progress.stop_live_products()
        kept = progress.keep_early_render(
            "the child's own health check refused this forecast")
        if progress.render_plan is not None:
            from gpuwm.first_products import DID_NOT_FINISH_STATUS

            # TWO fields, because they answer two questions.  ``status``
            # is the PICTURES' own verdict in this block's existing
            # vocabulary beside DRAWN and FAILED; ``run_status`` is the
            # RUN's state, and it is the same string the banner and the
            # render summary carry, so a reader keys on one value across
            # all three documents.
            _record_products(
                progress, report, status="KEPT",
                run_status=DID_NOT_FINISH_STATUS,
                reason=_did_not_finish_capsule(kept),
                pictures_on_disk=kept["pictures"],
                pictures_on_disk_error=kept.get("pictures_error"),
                banner=kept["banner"],
                render_command=_render_command_text(progress.render_plan))
    else:
        try:
            _finish_child_render(progress, report=report)
        except BaseException as error:
            if _stopped_by_user(error):
                # Stopped while the pictures were being drawn: the
                # forecast finished, so its report keeps its verdict and
                # records the stop beside it.
                with _stop_signals_held():
                    _record_stop(progress, error, report=report)
                if isinstance(error, (KeyboardInterrupt, ChildStopped)):
                    raise
                # The render stage's own spelling of a Ctrl-C
                # (GoInterrupted) is an ordinary exception, which the CLI
                # boundary would print as a traceback at exit 1; the stop
                # leaves this door as the Ctrl-C it was, at exit 130.
                raise KeyboardInterrupt from error
            # Before the failure event, so the stream a reader tails
            # ends on the failure rather than on a picture published by
            # a thread that was still running when it was raised.
            progress.stop_live_products(halt=True)
            progress.wait_early_render()
            progress.failed(error, stage="finalize")
            progress.end("failed")
            progress.close()
            raise
    progress.emit(
        "completed", stage="forecast", result=report["result"],
        outputs=len(report.get("outputs", []) or []),
        # Time to first plot and the render's own summary ride the
        # terminal event, exactly as they do on the chain's, so one
        # reader shape serves a forecast and a downscaled forecast.
        first_products_seconds=progress.first_products_seconds,
        **({"render_summary": progress._render_summary}
           if progress._render_summary is not None else {}))
    progress.end("completed" if str(report["result"]) == "PASS"
                 else "failed")
    progress.close()
    return report


def _stopped_by_user(error: BaseException) -> bool:
    """Whether the child ended because it was asked to stop.

    The interrupt spellings the run-plan door already recognises
    (:func:`gpuwm.runplan._is_interrupt`: a ``KeyboardInterrupt``, and a
    stage that answered the same Ctrl-C), and :class:`ChildStopped`,
    which is what a SIGTERM becomes here (:func:`stop_on_signal`).
    """

    from gpuwm.runplan import _is_interrupt

    return isinstance(error, ChildStopped) or _is_interrupt(error)


def _stop_signal(error: BaseException) -> tuple[str, int]:
    """``(signal name, exit code)`` for a stop.

    SIGTERM exits 143 and SIGINT 130, the shell's 128 + the signal, so a
    stop reads the same to a script whichever signal asked for it.
    """

    if isinstance(error, ChildStopped):
        return error.signal_name, int(error.code)
    return "SIGINT", 130


def _stop_why(signal_name: str) -> str:
    """The banner's ``Why it stopped`` line for a stop."""

    return f"it was stopped by request ({signal_name})"


def _why_it_ended(error: BaseException) -> str:
    return _stop_why(_stop_signal(error)[0]) if _stopped_by_user(error) else _stop_reason(error)


def _stop_message(progress: "_ChildProgress", *, signal_name: str,
                  pictures: int | None, finished: bool) -> str:
    """The one sentence a stop publishes: the event, the report, the log.

    Where the forecast got to, and what is on disk, in the banner's own
    wording (:func:`gpuwm.first_products.banner_text`), so the three
    documents say one thing.
    """

    from gpuwm.first_products import _stop_sentence

    frames = len(progress._frames)
    if finished:
        where = ("The forecast had finished and every frame is on disk; "
                 "the pictures were being drawn.")
    else:
        where = _stop_sentence(progress._stopped)
        where += (f"  The {frames} frame{'s' if frames != 1 else ''} "
                  "written before the stop "
                  f"{'are' if frames != 1 else 'is'} on disk."
                  if frames else "  No frame was written before the stop.")
    if pictures is None:
        held = ""
    elif pictures:
        had, verb, _them = _pictures_phrase(pictures)
        held = f"  {had} drawn before the stop {verb} kept."
    else:
        held = ""
    return f"Stopped by request ({signal_name}).  {where}{held}"


def _record_stop(progress: "_ChildProgress", error: BaseException, *,
                 report: dict | None = None) -> None:
    """Write a stop down everywhere a finished or failed run is written.

    In order: every render is ended (:meth:`_ChildProgress.halt_renders`)
    so nothing is drawn after the stop; what a stopped render left is
    removed and the rest is kept under a banner that says the run was
    stopped by request (:meth:`_ChildProgress.keep_early_render`);
    ``report.json`` records ``result`` ``STOPPED`` with a ``stop`` block
    and the pictures' ``products`` block; the stream ends on the stop
    (:meth:`_ChildProgress.stopped`); and the run manifest gets its end.

    ``report`` is the finished forecast's own report, for a stop that
    landed while the pictures were being drawn: the forecast's verdict
    stands, and the stop is recorded beside it.

    Every step is best effort, because a stop that could not write one
    document must still write the others and still exit.
    """

    from gpuwm.first_products import (
        DID_NOT_FINISH_STATUS, count_pictures, discard_stopped_render)

    signal_name, exit_code = _stop_signal(error)
    stage = ("finalize" if report is not None
             else progress._current_stage or "forecast")
    try:
        ended = progress.halt_renders()
    except Exception:  # noqa: BLE001 - the stop is still written down
        ended = False
    command = (None if progress.render_plan is None
               else _render_command_text(progress.render_plan))
    try:
        if report is None:
            kept = progress.keep_early_render(
                _stop_why(signal_name), requested=True, discard=ended)
            pictures = kept.get("pictures")
            message = _stop_message(progress, signal_name=signal_name,
                                    pictures=pictures, finished=False)
            document = {"result": "STOPPED",
                        "pipeline": CHILD_REPORT_PIPELINE}
            products = dict(
                status="KEPT", run_status=DID_NOT_FINISH_STATUS,
                reason=_did_not_finish_capsule(kept),
                pictures_on_disk=pictures,
                pictures_on_disk_error=kept.get("pictures_error"),
                banner=kept.get("banner"),
                discarded_unfinished=kept.get("discarded", 0),
                render_command=command)
        else:
            discarded = 0
            if progress.render_plan is not None and ended:
                discarded = len(discard_stopped_render(
                    Path(progress.render_plan["render"]))["removed"])
            pictures, uncounted = ((0, None) if progress.render_plan is None
                                   else progress.pictures_drawn())
            message = _stop_message(progress, signal_name=signal_name,
                                    pictures=pictures, finished=True)
            document = report
            products = dict(
                status="STOPPED", run_status="stopped",
                reason=("the render was stopped by request before it "
                        "finished; the forecast finished and every frame "
                        "is on disk, so the rest draw with the command "
                        "beside this"),
                pictures_on_disk=pictures,
                pictures_on_disk_error=uncounted,
                discarded_unfinished=discarded,
                render_command=command)
        document["stop"] = {
            "requested": True, "signal": signal_name,
            "exit_code": exit_code, "stage": stage, "summary": message,
            "stopped_at": (None if progress._stopped is None
                           else dict(progress._stopped))}
        _record_products(progress, document, **products)
    except Exception:  # noqa: BLE001 - the stop is still written down
        message = f"Stopped by request ({signal_name})."
    try:
        progress.stopped(stage=stage, message=message,
                         signal_name=signal_name, exit_code=exit_code)
    finally:
        progress.end("stopped")
        progress.close(wait=False)


def _first_sentence(error: BaseException) -> str:
    """The refusal's first sentence, for the banner's ``Why it stopped``.

    One sentence rather than the whole capsule: a banner is read at a
    glance, the full text is already on the stream's ``failed`` event,
    and a capsule that runs to three paragraphs would bury the four
    facts this file exists to state.  An exception with nothing to say
    -- an interrupt is the ordinary one -- is named by its type instead
    of leaving the line blank.
    """

    text = " ".join(str(error).split())
    if not text:
        return type(error).__name__
    head = text.split(". ")[0].strip()
    return (head or text)[:400]


def _stop_reason(error: BaseException) -> str:
    """Why the run stopped, in the one sentence the banner carries.

    BOTH rules survive, one calling the other, because they answer two
    different exceptions.  A refusal that composed a capsule has already
    chosen which of its sentences is the one to read first and published
    it as ``summary`` -- :class:`OfflineChildNonFinite` does, and its
    capsule runs to paragraphs whose first sentence is not the one a
    reader needs.  Everything else that reaches the stop arm carries no
    such attribute: an interrupt, an ``OSError`` from a dead mount, a
    contract error raised mid-run.  Those are read by
    :func:`_first_sentence` off the exception's own text.

    The run-plan ``failed`` event (:meth:`_ChildProgress.failed`) and the
    report's ``failure.summary`` are built from this same function, so the
    banner, the report and the event say the same sentence about one run,
    the event with the exception's class name in front of it.
    """

    summary = getattr(error, "summary", None)
    if isinstance(summary, str) and summary.strip():
        return " ".join(summary.split())[:400]
    return _first_sentence(error)


def _stop_capsule(error: BaseException) -> dict:
    """The ``failure`` block of a stopped child's report, whatever stopped it.

    A refusal that composed a capsule publishes it verbatim: it holds
    the field that went, the cell, the model second and the trend the
    health record was keeping, and the report is where a reader goes for
    all of it.

    EVERYTHING ELSE GETS A DOCUMENT TOO, of the three keys every reader
    of this file keys on.  ``summary`` is the one sentence the banner
    and the run-plan ``failed`` event carry (the event with the class
    name in front), so the three say one thing;
    ``message`` is the whole of what the exception said, VERBATIM, line
    breaks included -- a contract error raised mid-run composes
    paragraphs, and running them onto one line here would leave the only
    copy of them unreadable -- which for an interrupt, an ``OSError``
    from a dead mount or such an error is all there is; ``error_type``
    names the class,
    because "KeyboardInterrupt" is a fact about the stop and an empty
    string is not.  Without this a reader who opened a folder of kept
    pictures under a banner found no document beside them on exactly
    the stops that leave no other trace, and could not tell a run that
    stopped from one that never wrote its report.
    """

    capsule = getattr(error, "capsule", None)
    if isinstance(capsule, Mapping):
        return dict(capsule)
    message = str(error).strip()
    return {"summary": _stop_reason(error),
            "message": message or type(error).__name__,
            "error_type": type(error).__name__}


def _pictures_phrase(count: int) -> tuple[str, str, str]:
    """``("1 picture", "is", "it")`` or ``("20 pictures", "are", "them")``.

    ONE pair for every sentence this module writes about a kept render,
    because a count made singular over a verb or a pronoun that stayed
    plural is the same defect as the parenthesised plural it replaced,
    and two sentences that disagree with each other about one run are
    worse than either.  The banner's own clause comes from
    :func:`gpuwm.first_products.banner_text` for the same reason.
    """

    if count == 1:
        return "1 picture", "is", "it"
    return f"{count} pictures", "are", "them"


def _kept_sentence(kept: dict, render_dir) -> str:
    """The warning's message: what was kept, and where the banner is.

    The event stream is read by run views as well as by logs, so this
    message agrees with itself on number exactly as the report's capsule
    and the banner do -- including on the third outcome, where the tree
    could not be listed and there is no number to agree about.
    """

    unreadable = kept.get("pictures_error")
    if kept.get("pictures") is None:
        return ("the child did not finish; its picture directory could not "
                f"be listed ({unreadable}), so what is in "
                f"{render_dir} is not known from here, and the banner at "
                "the top of it says where the forecast stopped")
    count = int(kept.get("pictures") or 0)
    if not count:
        return ("the child did not finish; no picture had been drawn yet, "
                f"and the banner at the top of {render_dir} says where the "
                "forecast stopped")
    had, verb, them = _pictures_phrase(count)
    return (f"the child did not finish; the {had} drawn while it ran "
            f"{verb} kept, and the banner beside {them} says where the "
            "forecast stopped")


def _did_not_finish_capsule(kept: dict) -> str:
    """What the report says about a stopped child's pictures.

    Its ``Next`` points at the pictures and the banner, NOT at redrawing
    the frames.  The reader of this sentence has just lost a forecast;
    what is useful to them is the pictures already on disk of the part
    that ran, and redrawing frames they can already see is work that
    answers nothing.  The command to draw them again is in the block
    beside this sentence for the reader who wants it.
    """

    where = kept.get("render") or "this run's picture directory"
    if kept.get("pictures") is None:
        # NOT "there is none to keep".  Nothing was removed and nothing
        # was counted: the tree could not be listed, and the sentence
        # that says a run has no pictures is the one that sends a reader
        # off to re-draw a child whose pictures are sitting behind the
        # error quoted here.
        return (f"this child did not finish.  {where} could not be listed "
                f"({kept.get('pictures_error')}), so what it holds is "
                "unknown; nothing was removed from it, and the frames this "
                "run did write and its checkpoints are on disk.")
    count = int(kept.get("pictures") or 0)
    if not count:
        return ("this child did not finish.  No picture had been drawn yet, "
                "so there is none to keep; the frames it did write and its "
                "checkpoints are on disk.")
    had, verb, them = _pictures_phrase(count)
    banner = kept.get("banner")
    if banner is None:
        return (f"this child did not finish; the {had} drawn while it ran "
                f"{verb} kept.  Next: open {where}.  Every picture there is "
                "of a frame written before the forecast stopped.")
    return (f"this child did not finish; the {had} drawn while it ran "
            f"{verb} kept.  Next: open {where} to see "
            f"{them}, and {Path(banner).name} beside {them} says where the "
            "forecast stopped and that every picture there is from before "
            "it.")


def _render_command_text(render_plan: dict) -> str:
    """The render command for this plan, as a reader would type it."""

    from gpuwm.go_cli import printable, render_command

    return printable(render_command(render_plan))


def _record_products(progress: "_ChildProgress", report: dict,
                     **block) -> None:
    """Record what became of this child's pictures, in its own report.

    ``report.json`` is the document that says what this run produced,
    and it used to say ``PASS`` beside an empty picture tree whenever
    the render stage failed -- while the process exited 1 with a
    traceback.  One run cannot have two verdicts: ``result`` stays the
    forecast's, which passed, and this block is the pictures' own.

    The directory is the one the RUN resolved, read off the progress
    object rather than off the arguments: a run that never got as far
    as opening its stream has no report to amend either.
    """

    report["products"] = dict(block)
    if progress.outdir is None:
        return
    _publish_report(report, Path(progress.outdir))


def _publish_report(report: dict, outdir: Path) -> None:
    """Write ``report.json`` through a rename, from its one writer.

    Strictly (:func:`_strict_json`), because this document is read by
    whatever a reader has: a blown-up child's report carrying the token
    ``NaN`` is refused by ``JSON.parse``, ``serde_json``,
    ``encoding/json`` and ``jq`` alike, and this is the only outcome that
    writes that document.
    """

    temporary = outdir / "report.json.tmp"
    temporary.write_text(
        _strict_json(report, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, outdir / "report.json")


def _publish_failure_report(progress: "_ChildProgress", capsule: dict, *,
                            kept: dict) -> dict:
    """``report.json`` for a child that did not finish.

    The same two-document rule the render lane keeps
    (:func:`_finish_child_render`): the refusal a reader is shown and the
    report a reader opens afterwards carry the SAME facts, because one
    run cannot have two accounts of why it stopped.  ``result`` is the
    forecast's verdict, ``failure`` is what stopped the run as
    :func:`_stop_capsule` states it -- the refusal's own capsule
    verbatim where there is one -- and
    ``products`` is the pictures' own outcome, which for a run that did
    not finish is that they are KEPT: the block names the count on disk
    and the banner that stands over them, from the dict
    :meth:`_ChildProgress.keep_early_render` returned, so the document
    and the folder cannot disagree about how many pictures there are.
    """

    from gpuwm.first_products import DID_NOT_FINISH_STATUS

    report = {
        "result": "FAIL",
        "pipeline": CHILD_REPORT_PIPELINE,
        "failure": dict(capsule),
    }
    # TWO fields, because they answer two questions, exactly as they do
    # on the arm holding a report whose result is not PASS: ``status``
    # is the PICTURES' own verdict beside DRAWN and FAILED, and
    # ``run_status`` is the RUN's state, the one string the banner and
    # the render summary carry too.
    _record_products(
        progress, report, status="KEPT",
        run_status=DID_NOT_FINISH_STATUS,
        reason=_did_not_finish_capsule(kept),
        pictures_on_disk=kept.get("pictures"),
        pictures_on_disk_error=kept.get("pictures_error"),
        banner=kept.get("banner"),
        render_command=(None if progress.render_plan is None
                        else _render_command_text(progress.render_plan)))
    return report


def _finish_child_render(progress: "_ChildProgress", *,
                         report: dict) -> None:
    """Draw a finished child's products through the shared render stage.

    :func:`gpuwm.runplan._finish_render` is the finalize render every
    other route runs: it opens the finalize stage, hands the plan to
    :func:`gpuwm.go_cli.draw_finished_run`, and returns what was not
    drawn.  A child gets that function, not a copy of it.

    A renderer that drew nothing, failed on one product or did not start
    leaves a finished child: the run says what is missing and the command
    that draws it, its record holds the same (:mod:`gpuwm.products_missing`)
    and the report's ``products`` block says ``FAILED`` with the reason.
    """

    if progress.render_plan is None:
        _say_missing(progress, None)
        return
    from gpuwm.go_cli import GoStageFailed
    from gpuwm.runplan import _finish_render

    try:
        undrawn = _finish_render(progress.render_plan, observer=progress,
                                 door="downscale")
    except GoStageFailed as failure:
        # The render answered the Ctrl-C its whole process group got
        # before this process observed its own: that is the user's
        # stop, not a render that failed.
        from gpuwm.go_cli import GoInterrupted

        raise GoInterrupted("render", None) from failure
    if undrawn is not None:
        command = _render_command_text(progress.render_plan)
        early = progress.early_pictures()
        drawn, uncounted = progress.pictures_drawn()
        # WHAT IS ON DISK, counted.  This sentence used to report the
        # early render's count and call everything after it undrawn,
        # which a series render makes false: the renderer fails at its
        # batch summary, after drawing every frame it could.
        #
        # THREE OUTCOMES, not two.  A tree that could not be listed says
        # so and names the error; it used to count zero and print as an
        # empty tree, which is the one sentence that tells a reader to
        # re-draw everything.
        if uncounted is not None:
            outcome = ("this run's picture tree could not be read "
                       f"({uncounted}), so what it holds is unknown")
        elif drawn:
            outcome = ("this run's pictures are incomplete: "
                       + (f"{drawn} pictures are" if drawn != 1
                          else "1 picture is") + " on disk"
                       + (f", {early} of them drawn early from the first "
                          "frame" if early else "")
                       + ", and at least one product was not drawn")
        else:
            outcome = "this run has no pictures"
        _record_products(
            progress, report, status="FAILED",
            reason=f"{undrawn['why']}; the forecast itself passed and its frames are on disk",
            render_command=command, drawn_early=early,
            pictures_on_disk=drawn, pictures_on_disk_error=uncounted,
            renderer_output=undrawn.get("said") or "")
        progress.finish_stage()
        _say_missing(progress, {**undrawn, "why": f"{undrawn['why']}; {outcome}"})
        return
    progress.finish_stage()
    _record_products(
        progress, report, status="DRAWN",
        render_products=str(progress.render_plan.get("render_products")),
        render_summary=progress._render_summary,
        render_command=_render_command_text(progress.render_plan))
    _say_missing(progress, None)


def _say_missing(progress, undrawn) -> None:
    """End the child's column store, then name what its drawing programs could not make.

    The child's forecast is complete either way (:mod:`gpuwm.products_missing`).
    """

    from gpuwm import products_missing

    progress.stop_columns()
    run = Path(progress.outdir)
    rows = [row for row in (undrawn, products_missing.columns_row(
        getattr(progress, "columns_summary", None), run)) if row]
    products_missing.write(run, rows)
    if rows:
        print(f"warning: {products_missing.sentence(rows)}", file=sys.stderr, flush=True)


#: Two-dimensional-looking names that start with Q and are not species.
_NON_SPECIES_Q = frozenset({"Q2", "QFX", "QSFC", "QKE", "QKE_ADV"})


def _interpolation_price(contract, placement, cfg, *, own_terrain=False, batch_levels=None):
    """The device price of interpolating this parent onto this child."""
    from gpuwm.ingest.preparation_price import price_downscale_interpolation

    frame = contract.frames[0]
    dimensions = dict(frame.dimensions)
    species = sum(1 for name in frame.variables
                  if name.startswith("Q") and name not in _NON_SPECIES_Q)
    nx, ny = int(placement.parent_nx), int(placement.parent_ny)
    nz = int(dimensions.get("bottom_top", cfg.nz))
    target_species = band_cells = 0
    if batch_levels is not None:
        from gpuwm.offline_child import _conversion_rows, _transported_source_fields

        target_species = len(_transported_source_fields(cfg.mp_physics))
        band_cells = _conversion_rows(nz, ny, nx) * nz * nx
    return price_downscale_interpolation(
        parent_nx=nx, parent_ny=ny, parent_nz=nz, parent_fields=8 + species,
        child_cfg=cfg, own_terrain=own_terrain,
        converts=int(cfg.mp_physics) != int(contract.source_mp_physics),
        batch_levels=batch_levels, target_species=target_species,
        conversion_band_cells=band_cells)


def _interpolation_backend(requested, contract, placement, cfg, *,
                           own_terrain, detached, whole, transport="linear", limit=None, donors=None):
    """Keep the whole interpolation when it fits, otherwise price level batches.

    ``limit`` is what the run's memory pool is held to (``--tiles-vram-gib``):
    the interpolation allocates from that pool, whatever else the card has free.
    ``donors`` is the placement on the part of the parent that is read, when it
    is not all of it.
    """
    from gpuwm.ingest.preprocess_backend import decide_preparation_device

    backend, selection = whole
    fit = (selection or {}).get("device_fit", {})
    if limit and fit.get("free_bytes") is not None:
        fit = dict(fit, free_bytes=min(int(fit["free_bytes"]), int(limit)))
    prior = require_child_motion_room(
        cfg, contract, placement, transport, fit.get("free_bytes"))
    if prior:
        fit = dict(fit, free_bytes=fit["free_bytes"] - prior)
    if fit.get("free_bytes") is None or fit["need_bytes"] <= fit["free_bytes"]:
        return backend, selection, None

    placement = donors or placement
    # Limit the coupled fields on the parent and the largest individual
    # output on the child to eight levels or about 8 million cells each.
    # Keep the same probe throughout: a second reading after planning
    # might otherwise select a different backend.
    largest = max(placement.parent_nx * placement.parent_ny, cfg.nx * cfg.ny)
    levels = min(8, max(1, (8 << 20) // largest))
    while True:
        price = _interpolation_price(
            contract, placement, cfg, own_terrain=own_terrain, batch_levels=levels)
        if price.need_bytes <= fit["free_bytes"] or levels == 1:
            break
        levels //= 2
    backend, selection = decide_preparation_device(
        requested, price, overflows=detached, probe=fit)
    selection.update(whole_need_bytes=fit["need_bytes"], batch_levels=levels)
    return backend, selection, levels


def _say_les_windows(cfg, stepper) -> None:
    """What the windows of a large-eddy nest run, once the tiles or slabs are built.

    ``child_les`` was asked for the nest, the steps ask for the window: this line
    shows that both run the same parts. A nest built straight into host memory has its tiles
    only later, so this is called where they are made.
    """
    if cfg.km_opt not in (2, 3) or cfg.bl_pbl_physics:
        return
    from gpuwm.core import les_fast, les_gate
    own = les_gate.window(stepper)
    if own is None:
        return
    _log("child_les_windows", window=[int(own.nx), int(own.ny)], **les_fast.selection_report(own))
    slow = les_gate.window_line(cfg, own)
    if slow:
        print(f"note: {slow}", file=sys.stderr, flush=True)


def _price_on_cold_card(args, cfg, tiles, devices, parent_top_pa):
    """The child priced and its ``[tiles]`` decided on the card as it is now.

    ``(card, pricing, machine)``: the card read before this process allocates
    on it, bounded by a declared capacity, the price and the decision taken
    on it, and the machine the run is admitted on.
    """
    from tilestream.autoplan import CannotPlan

    try:
        turn = getattr(args, "_following_turn", None)
        if turn is not None and turn.state is not None:
            card = turn.price_input(tiles, cfg)
        else:
            card = downscale_pricing.card_as_reviewed(
                downscale_pricing.cold_card(tiles, cfg=cfg), getattr(args, "reviewed_free_bytes", None))
            # The run asks twice, before the land data and before the work: one reading for both.
            if card.machine is not None:
                args.reviewed_free_bytes = int(card.machine.vram_bytes)
        # A capacity the door declared (``gpuwm downscale --vram-gib`` or
        # ``--card``) bounds the card the child is decided and admitted on:
        # the figure the review priced.  Nothing declared leaves it whole.
        card, card_basis = downscale_pricing.declared_card(
            card, getattr(args, "declared_vram_gib", None) if tiles.enabled else None)
        # The estimator's default forcing model, as the fitted sizing and
        # the review price it: the child's boundary intervals are streamed
        # from the host one at a time, so counting every archived interval
        # as retained on the device would price this child a third above
        # what it holds and stream a child that fits.
        pricing = downscale_pricing.price_child(
            cfg, tiles, machine=card.machine, profile=card.profile,
            basis=card_basis, parent_top_pa=parent_top_pa,
            restoring=getattr(args, "restart", None) is not None,
            rejoin_rates=downscale_pricing.verified_zero_rates(
                cfg, getattr(args, "restart", None), getattr(args, "outdir", None)),
            choose_road=not devices.enabled)
    except CannotPlan as error:
        raise OfflineChildContractError(str(error)) from error
    return card, pricing, streaming.cold_admission_machine(
        card.machine, options=pricing.options)


def admit_child_memory(cfg, pricing, machine) -> None:
    """Refuse, by name, a priced child this card or this computer cannot hold.

    ONE QUESTION, ASKED AT THREE PLACES: by ``gpuwm downscale``'s review,
    whose dry run has to answer as the run does; by the run before it fetches
    the child's land data; and by the run again on the memory that is free
    when the preparation starts.
    """
    from tilestream.autoplan import CannotPlan

    decision = pricing.decision
    try:
        # A pinned tiling, priced on this card before its buffers exist.
        streaming.admit_pinned_road(cfg, pricing.options, decision,
                                    machine=machine,
                                    resident_estimate=pricing.estimate)
    except CannotPlan as error:
        raise OfflineChildContractError(str(error)) from error
    if ("child_build" in (getattr(decision, "detail", None) or {})
            and decision.stream and str(decision.store) == "host"):
        # A child whose build the card holds is only warned about, by the run.
        try:
            streaming.require_store_room(
                pricing.pinned_host_bytes(cfg, machine), "this child")
        except HostStoreError as error:
            raise HostStoreError(
                f"{error}. {downscale_pricing.analysis_host_note(cfg)}") from error
    if pricing.estimate is not None:
        # THE RESIDENT CHILD, ADMITTED BEFORE ITS FIRST ALLOCATION.  With
        # [tiles] off the decision admits nothing, so the child state and
        # the physics driver attached after it (_initialize_child_physics)
        # went onto the card unpriced and a child too big for it died in
        # CUDA after interpolation.  The same estimate the plan review
        # printed, weighed against the card the decision was read on.
        streaming.admit_resident_road(
            None, decision, machine=machine, estimate=pricing.estimate,
            what="this downscaled child, held resident on the card")


@streaming.tile_pool_scope()
def _run(args: argparse.Namespace,
         progress: "_ChildProgress") -> dict[str, object]:
    import cupy as cp
    from gpuwm.ingest.preprocess_backend import decide_preparation_device
    from gpuwm.core.refl import consume_refl_10cm, refl_10cm_is_stashed
    from gpuwm.ingest.lateral_bc import (
        attach_streaming_lateral_boundaries,
        bind_lateral_boundary_clock,
        lateral_boundary_reload_count,
        lateral_boundary_resident_bytes,
    )
    from gpuwm.acoustic_adaptation import acoustic_receipt
    from gpuwm.terrain_clock import clock_receipt
    from gpuwm.io.restart import auto_epssm_header, prepare_restart
    from gpuwm.io.wrfout import wrfout_filename

    started = time.perf_counter()
    # Pictures are this route's default, so "this computer cannot draw"
    # is admitted HERE -- before the archived parent is read and the
    # child is integrated -- and not discovered after the forecast,
    # where the only outcome left is a completed child reported as a
    # failure.  `gpuwm go` refuses its own chain at the same point, for
    # the same reason, and names the same two ways out.
    from gpuwm.first_products import early_render_requested

    render_products = getattr(args, "render_products", None)
    if early_render_requested(render_products):
        from gpuwm.go_cli import render_extra_missing

        missing = render_extra_missing()
        from gpuwm.products_missing import DOES_NOT_LOAD, launch_check

        if missing is not None and DOES_NOT_LOAD in missing:
            for line in launch_check(render_products=render_products):
                print(f"warning: {line}", file=sys.stderr, flush=True)
        elif missing is not None:
            from gpuwm.explain import layered

            raise OfflineChildContractError(layered(
                renderer_missing_remedy(), missing))
    # ``outdir_reserved`` means the caller already applied the same
    # never-adopt reservation in this process (``gpuwm downscale`` does,
    # so the config it derives can live inside the run it describes).
    # Absent, this is the reservation.  A RESTART is the one exception to
    # never-adopt: it continues the stopped child already in the folder
    # (gpuwm.offline_child_resume), so it claims that folder's owner file
    # instead of creating a new one, and refuses a folder that holds no
    # stopped child.
    restart_spec = getattr(args, "restart", None)
    if getattr(args, "outdir_reserved", False):
        outdir = Path(args.outdir).resolve()
    elif restart_spec is not None:
        from gpuwm.offline_child_resume import claim_stopped_child

        claim_stopped_child(args.outdir, flag="--outdir")
        outdir = Path(args.outdir).resolve()
    else:
        outdir = _create_output_root(args.outdir)
    # The config the run is actually built on, resolved through the one
    # function `gpuwm downscale`'s plan review calls, so a --child-levels
    # ladder reaches this door with the same answer the review printed.
    cfg = resolve_child_run_config(
        args.child_config, child_levels=getattr(args, "child_levels", None),
        begun_with=getattr(args, "begun_with", None))
    cfg, _ = child_mixing_config(
        cfg, args.child_config, args.parent_history[0] if args.parent_history else None)
    child_mixing_operator(cfg, args.child_config)
    # Read at ADMISSION, beside the config it belongs to, and before any
    # parent frame is opened: mode = 'on' streams unconditionally and needs
    # no card to be knowable, so a malformed block fails here rather than
    # after the whole archive has been interpolated.  Resolved through the
    # same shared function for the same reason as the config above.
    tiles = resolve_child_streaming_options(
        args.child_config, getattr(args, "tiles", None), getattr(args, "tiles_vram_gib", None))
    # Read at ADMISSION as well, and for the same reason: an unknown
    # variable name or a history_vars/history_drop clash refuses HERE,
    # before a parent archive is opened, rather than at the first frame.
    from gpuwm.offline_child import resolve_child_device_options
    devices = resolve_child_device_options(
        args.child_config, getattr(args, "devices", None), tiles=tiles)
    if devices.enabled:
        from gpuwm.core.devices import (DevicesRefused, tiles_beside_split,
                                        validate_device_count,
                                        validate_ranked_physics)
        tiles, _ = tiles_beside_split(devices, tiles)
        try:
            validate_ranked_physics(cfg)
            validate_device_count(devices, cp.cuda.runtime.getDeviceCount())
        except DevicesRefused as error:
            raise OfflineChildContractError(str(error)) from error
    history_selection = load_history_selection(args.child_config)
    history_selection.warn_lost_products(
        HISTORY_VOCABULARY, where=f"child d{cfg.grid_id:02d}")
    from gpuwm.live_columns import StateFrames
    progress.columns_frames = StateFrames.for_selection(history_selection)
    require_offline_child_root_forcing(cfg)
    # WHICH GEOGRAPHY the child is built on, resolved at admission through
    # the one function plan review resolved it with, so the two doors
    # cannot answer differently; an own-geography child whose WPS_GEOG
    # tree was named and is not there is refused HERE, before a parent frame
    # is opened.  Tiles the default tree lacks are fetched once the child's
    # place is known (stage_child_geography).
    from gpuwm.offline_child_geography import (
        ChildGeographyError, build_child_geography,
        load_child_static_policy, require_geog_tree,
        surface_on_child_geography)

    try:
        static_policy = load_child_static_policy(
            args.child_config, cfg,
            terrain=getattr(args, "child_terrain", None),
            geog_root=getattr(args, "geog_root", None),
            highres_cache=getattr(args, "highres_cache", None),
            pressure=getattr(args, "child_pressure", None),
            moving=bool(getattr(args, "moving_child", False)))
        surface_from = getattr(args, "child_surface_from", None)
        supplied = None
        if surface_from is not None:
            supplied = read_child_surface_state(
                surface_from, child_ny=int(cfg.ny), child_nx=int(cfg.nx),
                num_soil_layers=soil_layer_count(cfg),
                mosaic=bool(cfg.sf_surface_mosaic))
        if (supplied is None or not supplied.geogrid) and not static_policy.may_fetch:
            require_geog_tree(static_policy, cfg=cfg)
    except (ChildGeographyError, ValueError) as error:
        raise OfflineChildContractError(str(error)) from error
    # The same radiation ladder rule plan review asks, asked again here on
    # the direct runner door, which no plan review stands in front of --
    # and asked BEFORE the archive is opened for interpolation rather than
    # after the whole of it has been read.
    parent_top_pa = require_runnable_child_radiation_from_archive(
        cfg, (args.parent_history[0] if args.parent_history else None),
        return_top=True)
    # How many checkpoint sets this child keeps, settled once: the door
    # hands its own answer on, and the runner door reads the same knob.
    keep_checkpoints = child_checkpoint_retention(
        getattr(args, "keep_checkpoints", None))
    if args.parent_restart is not None:
        binding = bind_parent_physics_from_gpuwm_restart(args.parent_restart)
    else:
        binding = bind_parent_physics_from_wrf_namelist(
            args.parent_namelist, domain_id=args.parent_domain_id)
    from gpuwm.parent_strip import (
        initial_strip_history, plan_boundary_source, select_strip, strip_boundaries, strip_output)
    choice = getattr(args, "parent_strip", "off")
    if len(args.parent_history) == 1 and choice != "off":
        contract = initial_strip_history(args.parent_history[0], binding, args.history_interval_seconds)
    else:
        contract = validate_parent_history(
            args.parent_history,
            max_boundary_interval_seconds=max(args.max_boundary_interval_seconds,
                                              getattr(args, "history_interval_seconds", 0)),
            physics_binding=binding)
        if getattr(args, "history_interval_seconds", 0) > contract.interval_seconds:
            # A part of a chain whose longest interval lies in another part.
            contract = replace(contract, interval_seconds=float(args.history_interval_seconds))
    # A segment of a following child counts its severe weather maxima from the
    # start of the whole chain, not from its own first step.
    cfg = replace(cfg, ran_before=_chain_seconds(args, contract.start_time))
    from gpuwm.offline_child import child_edge_config, child_lake_config, serve_child_edge
    from gpuwm.offline_child_bins import made_species, words as start_words
    cfg = child_edge_config(cfg, args.child_config, contract.interval_seconds,
                            edge_hold=getattr(args, "edge_hold", None))
    cfg = child_lake_config(cfg, lake_state=getattr(args, "lake_state", None),
                            lake_state_path=getattr(args, "lake_state_path", None))
    parent_file_receipts = _file_receipts([frame.path for frame in contract.frames], initial=True)
    dims = contract.frames[0].dimensions
    # A child at a DIFFERENT level count than its parent is now built by the
    # conservative vertical remap (gpuwm/vertical_remap.py), which requires
    # the child to name the ladder it wants.  A level count on its own is
    # refused rather than filled in: make_vertical_coord's default is a
    # UNIFORM ladder, so a child that asked only for "more levels" off a
    # stretched parent would silently get a different atmosphere, not a finer
    # sampling of the same one.
    if int(cfg.nz) != int(dims["bottom_top"]) and cfg.eta_levels is None:
        raise OfflineChildContractError(
            f"child nz={cfg.nz} differs from parent nz={dims['bottom_top']} "
            "but the child config names no eta_levels: a deeper child has to "
            "declare the ladder it wants, because a bare level count would "
            "be filled in with a uniform ladder and the child would start "
            "from a different atmosphere than its parent, not a finer "
            "sampling of it.  Add eta_levels to the child config (gpuwm "
            "downscale --child-levels writes one for you).")
    placement = OfflineChildPlacement(
        parent_nx=int(dims["west_east"]),
        parent_ny=int(dims["south_north"]),
        child_nx=int(cfg.nx), child_ny=int(cfg.ny),
        parent_grid_ratio=int(args.parent_grid_ratio),
        i_parent_start=int(args.i_parent_start),
        j_parent_start=int(args.j_parent_start))
    if getattr(args, "strip_run_seconds", None) is not None:
        # Pin the reviewed horizon even if more records have arrived.
        cfg = replace(cfg, run_seconds=args.strip_run_seconds)
    exact_step = getattr(args, "exact_child_step", None)
    strip = select_strip(choice, contract, placement, cfg,
                         parent_step=getattr(args, "parent_step", None), child_step=exact_step)
    if strip is None and float(cfg.run_seconds) > (
            contract.end_time - contract.start_time).total_seconds():
        raise OfflineChildContractError(
            "child run_seconds exceeds the archived parent forcing window")
    interval = contract.interval_seconds if strip is None else float(strip.interval)
    if interval > args.max_boundary_interval_seconds:
        raise OfflineChildContractError("parent cadence exceeds the declared forcing limit")
    from gpuwm.offline_edge import child_transport
    cfg, edge, edge_summary = plan_boundary_source(
        strip, cfg, contract.interval_seconds, child_transport(args, args.child_config),
        source_mp=contract.source_mp_physics, announce=True)
    if strip is not None and not strip.header.get("live"):
        parent_file_receipts.append(_file_receipt(strip.path, initial=True))
    parent_dx, parent_dy, projection_attrs = _parent_grid_metadata(
        contract.frames[0].path)
    expected_dx = parent_dx / placement.parent_grid_ratio
    expected_dy = parent_dy / placement.parent_grid_ratio
    if not np.isclose(cfg.dx, expected_dx, rtol=2e-7, atol=1e-6):
        raise OfflineChildContractError(
            f"child dx={cfg.dx} != parent DX/ratio={expected_dx}")
    if not np.isclose(cfg.dy, expected_dy, rtol=2e-7, atol=1e-6):
        raise OfflineChildContractError(
            f"child dy={cfg.dy} != parent DY/ratio={expected_dy}")
    # THE ACOUSTIC RULE the child's own ground needs (A181), read off the
    # terrain it integrates before a frame is interpolated: the
    # off-centering floor and the substep count every prepared door
    # applies.  The same function plan review called, so a chosen epssm
    # below the floor is refused here on the runner door too, and every
    # step below runs on the adapted config.
    cfg, acoustic = adapt_child_acoustics(
        cfg, child_config_path=args.child_config,
        frame_path=contract.frames[0].path, placement=placement)
    from gpuwm.offline_child_clock import clock_on_the_ground
    clock_asked = cfg
    cfg, ground_clock = clock_on_the_ground(cfg, acoustic, contract, placement)
    from gpuwm.core import arwen_plus, regional_speed
    arwen_plus.settle_child(cfg)
    _log("child_acoustics", **acoustic.receipt())
    # The sea, the stations and the level files the child took over from its
    # parent: what this child cannot keep is turned off here, with a line.
    from gpuwm import offline_child_keeps as keeps
    cfg = keeps.kept_settings(
        cfg, contract, split=devices.enabled, tell=keeps.say,
        following=bool(getattr(args, "moving_child", False)
                       or (getattr(args, "warm_start", None) or {}).get("whole")))
    # The child's clock, checked by the same function the plan review
    # checked it with (child_cadence), so a cadence that is not a whole
    # number of steps was refused when the child was reviewed and cannot
    # surface here for the first time.  The child's OWN restart cadence is
    # honoured: ``restart_interval_s`` rides into every derived child
    # config verbatim from the parent, and the door's own refusal tells a
    # user "the parent needs restart_interval_s inside its window to be
    # downscalable" -- yet the child wrote one final checkpoint under a
    # name no discovery recognised, so no downscaled run was ever
    # downscalable.  A setting accepted and silently dropped is a defect;
    # checkpoint_due is the cadence.
    cadence = child_cadence(
        cfg, health_interval_seconds=float(args.health_interval_seconds))
    # THE CHECKPOINT A RESTART CONTINUES FROM, located and held to this
    # child before the parent archive is interpolated: its configuration
    # echo against the config that will run, its clock against this
    # child's steps, and the frames it keeps against the folder.  The
    # fingerprints that need the prepared child are checked by the
    # restore below, before anything is overwritten.
    child_restart = None
    # Under the variable step the counts below are clock marks (gpuwm.offline_child_clock).
    from gpuwm.offline_child_clock import mark_seconds
    unit = mark_seconds(cfg)
    count_step = exact_step if unit is None else unit
    count_seconds = float(cfg.dt) if unit is None else float(unit)
    restart_frames: list[Path] = []
    if restart_spec is not None:
        from gpuwm.offline_child_resume import (
            admit_child_checkpoint, kept_frames, locate_child_checkpoint)

        # A child split across cards continues too: the checkpoint is the
        # whole child (the ranked road writes it through
        # refresh_streamed_state), it is restored into the child built whole
        # on the first card below, and the slabs are cut from that.
        from gpuwm.io.child_checkpoint_read import ChildCheckpointRead

        checkpoint_read = ChildCheckpointRead()
        restart_path, restart_skipped = locate_child_checkpoint(
            outdir, restart_spec, grid_id=int(cfg.grid_id),
            validate=checkpoint_read.validate)
        cfg = keeps.as_the_checkpoint(cfg, restart_path, tell=keeps.say)
        from gpuwm.io.restart_continuation import nest_settings
        cfg = replace(cfg, **nest_settings(restart_path, cfg, args.child_config))
        child_restart = admit_child_checkpoint(
            restart_path, cfg, steps=cadence.steps, exact_step=count_step,
            requested=str(restart_spec), skipped=restart_skipped,
            checkpoint_read=checkpoint_read)
        restart_frames = kept_frames(
            outdir, start=contract.start_time, grid_id=int(cfg.grid_id),
            output_steps=cadence.output_steps, dt=count_seconds,
            step=child_restart.step)
        for reason in restart_skipped:
            warn(f"--restart latest passed over a newer checkpoint: {reason}",
                 why="A checkpoint that does not read whole is never "
                     "continued from; the newest one that does is taken.")
    from gpuwm.ingest.start_maps import child_maps_refusal
    lacking_maps = child_maps_refusal(cfg)
    if lacking_maps is not None:
        raise OfflineChildContractError(lacking_maps)
    # Check the same source as plan review before interpolating the archive.
    mosaic_refusal = child_mosaic_refusal(
        cfg, own_geography=bool(static_policy.own),
        surface_from=getattr(args, "child_surface_from", None),
        parent_frame=contract.frames[0].path,
        parent_restart=args.parent_restart)
    if mosaic_refusal is not None:
        raise OfflineChildContractError(mosaic_refusal)
    # THE DISK, before the parent archive is interpolated and before the
    # child takes a step: the same projection the plan review refused on,
    # asked again here for the runner door, which no review stands in
    # front of.  A child that fills its disk stops partway with a torn
    # frame and can stop other work on that disk.
    disk = child_disk_projection(
        cfg, cadence, keep_checkpoints=keep_checkpoints,
        render_products=render_products, outdir=outdir,
        history_selection=history_selection)
    def refuse_disk(disk):
        if disk["refusal"] is not None:
            from gpuwm.explain import layered

            raise OfflineChildContractError(layered(
                disk["refusal"][0].upper() + disk["refusal"][1:] + ".",
                "Refused before the child started.  Bytes per cell: "
                f"{disk['basis']}.  Pictures: {disk['picture_basis']}."))

    refuse_disk(disk)
    # The parent tape's own level count, off the dimensions
    # ``validate_parent_history`` already read, so the regime statement in
    # a refusal costs no second open of the archive.  ``None`` from a tape
    # that does not name the dimension, which only makes the sentence
    # shorter.
    parent_levels = contract.frames[0].dimensions.get("bottom_top")
    parent_levels = None if parent_levels is None else int(parent_levels)
    steps = cadence.steps
    output_steps = cadence.output_steps
    health_steps = cadence.health_steps
    checkpoint_due = cadence.checkpoint_due
    # A SEGMENT OF A FOLLOWING CHILD WITH ITS OWN CONFIGURATION goes on with
    # the forecast's clock (gpuwm.offline_child_carry): its steps, alarms and
    # boundary intervals count from the first segment's start.
    warm = getattr(args, "warm_start", None)
    carry = None
    turn = getattr(args, "_following_turn", None)
    # The files of the segment before may still be written beside this start.
    segment_before = getattr(getattr(args, "_seam", None), "before", None)
    closing = getattr(getattr(args, "_seam", None), "after", None)
    if warm is not None and warm.get("whole"):
        from gpuwm.offline_child_carry import open_carry
        from gpuwm.offline_child_warm import WarmStartRefusal

        try:
            if turn is not None:
                carry = turn.carry(warm, cfg, contract.start_time, count_step)
            if carry is None:
                carry = open_carry(
                    warm, cfg, start_time=contract.start_time, step=count_step,
                    header=None if segment_before is None else segment_before.header(warm["checkpoint"]))
        except WarmStartRefusal as error:
            raise OfflineChildContractError(str(error)) from error
        if carry.steps % output_steps:
            raise OfflineChildContractError(
                f"the earlier segment ended at step {carry.steps}, between two history files")
        steps += carry.steps
        checkpoint_due = frozenset(carry.steps + due for due in checkpoint_due)
        cfg = replace(cfg, run_seconds=float(cfg.run_seconds) + carry.seconds)
    clock_origin = contract.start_time if carry is None else carry.origin
    segment_seconds = float(cfg.run_seconds) - (0.0 if carry is None else carry.seconds)
    if unit is not None:
        from gpuwm.offline_child_clock import tiles_for_the_step
        tiles = tiles_for_the_step(tiles, cfg, contract.frames[0].path, placement)
    from gpuwm.core.resident_admission import memory_gate_overridden
    if (static_policy.own and not memory_gate_overridden()
            and not (supplied is not None and supplied.geogrid)):
        # MEMORY BEFORE LAND DATA.  The first child at a place downloads its
        # terrain, land use and soil below, and one too big for the card was
        # refused only after the 3 minutes that took (28 Dec 2026).  Asked
        # again below, on the memory that is free when the work starts.
        _, asked, asked_machine = _price_on_cold_card(
            args, cfg, tiles, devices, parent_top_pa)
        try:
            admit_child_memory(cfg, asked, asked_machine)
        except HostStoreError as error:
            raise OfflineChildContractError(str(error)) from error
    def require_host_room():
        require_child_host_room(
            cfg, contract, placement, strip=strip, options=tiles,
            cpu_transport=edge.policy if args.preprocess_backend == "cpu" else None)

    try:
        require_host_room()
    except OfflineChildContractError:
        if segment_before is None or segment_before.settled:
            raise
        # The last frame and the checkpoint before still hold host memory.
        segment_before.settle()
        require_host_room()
    # Only this route asks for exactly the same fields, including THM
    # and the parent's aerosol records. Strip updates copy writable data.
    from gpuwm.offline_child import InitialDonors
    initial_donors = None
    if (strip is not None and static_policy.own
            and bool(strip.header["moist"]) == bool(cfg.use_theta_m)):
        initial_donors = InitialDonors(contract.frames[0].path)
        # This is lookahead, before the live host admission check. Keep the
        # child analysis allowance free while also decoding the parent.
        parent_cells = placement.parent_nx * placement.parent_ny * cfg.nz
        if (available_host_bytes() > downscale_pricing.analysis_host_bytes(cfg)
                + parent_cells * downscale_pricing.ANALYSIS_BYTES_PER_CELL):
            initial_donors.start(contract.frames[0].path, contract.source_mp_physics,
                                 int(cfg.use_theta_m))
    elif (strip is None and static_policy.own and supplied is None
          and child_restart is None and warm is None and getattr(args, "moving_child", False)):
        from gpuwm.moving_inputs import first_parent
        initial_donors = first_parent(contract, placement, cfg)
    # A nest that stands still reads the columns under it, each frame once.
    frames = None
    if strip is None and not getattr(args, "moving_child", False):
        from gpuwm.parent_window import ParentFrames
        frames = ParentFrames.of(contract, placement, cfg)
        if frames is not None:
            frames.start(contract.frames[0].path)
    surface = supplied
    geography = None
    land_geography = None
    if supplied is not None and supplied.geogrid:
        from gpuwm.offline_child_geography import ChildGeography, child_projected_grid
        grid = child_projected_grid(contract.frames[0].path, placement)[0]
        land_geography = ChildGeography(
            grid, supplied.fields, supplied.identity, static_policy,
            {**supplied.receipt, "source": "geo_em",
             "terrain_sha256": hashlib.sha256(supplied.fields["HGT_M"]).hexdigest()})
        if static_policy.own:
            geography = land_geography
        surface = None  # soil and skin state come from the parent below
    elif static_policy.own:
        # THE CHILD'S OWN STATIC GEOGRAPHY, built before the parent archive
        # is interpolated, so a footprint the static sources cannot cover
        # refuses before the minutes of preparation are spent.
        try:
            def build_geography():
                from gpuwm.moving_window import geography as prepared_geography
                return prepared_geography(
                    build_child_geography, contract.frames[0].path, placement, cfg, static_policy,
                    valid_time=clock_origin)

            try:
                geography = build_geography()
            except (MemoryError, OSError, RuntimeError) as exc:
                from gpuwm.child_inputs import resource_refusal
                if (initial_donors is None or not resource_refusal(exc)
                        or not initial_donors.discard_read()):
                    raise
                geography = None
            if geography is None:
                geography = build_geography()
        except ChildGeographyError as error:
            raise OfflineChildContractError(str(error)) from error
        _log("child_geography", **_jsonable(dict(geography.receipt)))
        static_policy = geography.policy    # with the tree it was read from
        land_geography = geography
    if geography is not None:
        cfg, own_clock = clock_on_the_ground(cfg, acoustic, contract, placement, geography=geography, asked=clock_asked)
        ground_clock = own_clock or ground_clock
    if (supplied is None and geography is None
            and child_surface_requirement(cfg) is not None):
        # RESOLVED HERE, before interpolate_parent_initial_state and
        # build_offline_lateral_boundaries spend minutes on the parent
        # archive.  The guard in _initialize_child_physics used to be the
        # only one on this route, and it fires AFTER that work -- so a
        # child that could never start still paid for the preprocessing
        # first.  Defect #275: derive the child surface from the
        # parent's own history (WRF's input_from_file = .false. route)
        # rather than refusing for a file no command in the product
        # could produce for a config-driven parent.
        try:
            surface = derive_child_surface_from_parent(
                contract.frames[0].path, placement=placement,
                num_soil_layers=soil_layer_count(cfg),
                ground_water=parent_ground_water(args, cfg))
        except OfflineChildContractError as error:
            raise OfflineChildContractError(
                f"{child_surface_requirement(cfg)}\n"
                f"  and this parent archive cannot supply one either: "
                f"{error}") from error
        warn("child surface state interpolated from the parent's own "
             "history rather than built on the child grid -- "
             + DERIVED_CHILD_SURFACE_CAVEAT,
             why="This is WRF's input_from_file = .false. route for a "
                 "nest with no wrfinput of its own (med_nest_initial's "
                 "med_interp_domain), run through the Registry's masked "
                 "land interpolator.")
    surface_file_receipts = ([_file_receipt(supplied.path, initial=True)] if supplied is not None
                             else [] if surface is None else [_file_receipt(surface.path, initial=True)])
    _log("contract_pass", frames=len(contract.frames),
         cadence_seconds=interval,
         geometry_sha256=contract.geometry_sha256,
         source_physics=dict(binding.receipt()),
         target_mp_physics=int(cfg.mp_physics),
         child_shape=[cfg.nz, cfg.ny, cfg.nx],
         child_spacing_m=[cfg.dy, cfg.dx])

    # THE [tiles] DECISION, taken HERE on a COLD card and never again.  The
    # same function ``gpuwm downscale`` reviewed this child with
    # (gpuwm.downscale_pricing.price_child): the configured envelope from
    # the itemized estimator, judged against a machine measured before this
    # process has allocated a byte on the device.  It used to be taken after
    # the initial state, the boundary tables and the physics driver had
    # filled the card, with no estimate and no machine, so the tile planner
    # measured what was LEFT and charged the whole rung's fixed cost against
    # it: a 138x138x49 child the review had admitted at 2.90 GiB against
    # 7.32 GiB free was refused at "no tile fits in 3.49 GiB" after the
    # whole archive had been interpolated.  A card that is genuinely too
    # small refuses here, before anything is interpolated or allocated on
    # the device, with the measured figure and the way out.
    #
    # The card is read on EVERY [tiles] setting, off included, because it
    # is what the child is priced on as well as what [tiles] is decided on.
    # With [tiles] off the runner used to price on no card at all, so the
    # estimator fell back to the 170-SM reference profile and report.json
    # carried an envelope larger than the card the child then ran on
    # (17,033,346,128 B for a 552x552x49 child on a 15.47 GiB card that the
    # review and a --tiles=auto run both priced at 14,922,267,728 B).
    card, pricing, admission_machine = _price_on_cold_card(
        args, cfg, tiles, devices, parent_top_pa)
    tiles = pricing.options
    streaming_decision = pricing.decision
    from gpuwm.tiles_flags import TilesUse
    tiles_use = TilesUse.of(cfg, tiles, streaming_decision, machine=admission_machine,
                            estimate=pricing.estimate)
    in_tiles = streaming.tiles_in_plain_words(
        {int(cfg.grid_id): streaming_decision}, tiles_use)
    if in_tiles and in_tiles != getattr(args, "tiles_said", None):
        print(f"gpuwm downscale: {in_tiles}", flush=True)
    slow = streaming.slow_tiles({int(cfg.grid_id): streaming_decision})
    if slow:
        print(f"warning: {slow}", flush=True)
    _log("child_streaming_decision", **pricing.plan_entry())
    if cfg.mp_physics in (8, 18) and not cfg.bl_pbl_physics and cfg.km_opt in (2, 3):
        from gpuwm.core import les_fast
        _log("child_les", **les_fast.selection_report(cfg))
    if cfg.km_opt in (2, 3) and not cfg.bl_pbl_physics:
        from gpuwm.core import les_gate
        slow = les_gate.line(les_gate.stopped_by(cfg), cfg)
        if slow:
            print(f"note: {slow}", file=sys.stderr, flush=True)
    if parent_top_pa:
        from gpuwm.core.rrtmgp import ordinary_solver_line
        deep = ordinary_solver_line(cfg, float(parent_top_pa))
        if deep:
            print(f"note: {deep}", file=sys.stderr, flush=True)
    pool_options = tiles
    if getattr(args, "declared_vram_gib", None) is not None and card.machine is not None:
        pool_options = streaming.with_vram_budget(tiles, int(card.machine.vram_bytes))
    pool_limit = streaming.limit_tile_pool(
        pool_options, streaming_decision,
        outside_bytes=None if tiles_use is None else tiles_use.outside_pool_bytes)
    try:
        try:
            admit_child_memory(cfg, pricing, admission_machine)
        except HostStoreError:
            if initial_donors is None or not initial_donors.discard_read():
                raise
            admit_child_memory(cfg, pricing, admission_machine)
    except HostStoreError as error:
        raise OfflineChildContractError(str(error)) from error
    detached = (not devices.enabled and bool(getattr(streaming_decision, "stream", False))
                and str(getattr(streaming_decision, "store", "")) == "host")
    # A child in tiles or split over cards is stepped from a host store: the
    # card it was built on gets it back behind the first frame.
    given_back = detached or devices.enabled
    spill = None
    if detached:
        # Include the pageable part too. A lookahead read can still
        # be released before refusing a store against current free RAM.
        forecast = streaming.streamed_envelope(
            cfg, tiles, machine=admission_machine, decision=streaming_decision,
            resident_estimate=pricing.estimate)

        def require_child_room():
            require_child_host_room(cfg, contract, placement, strip=strip,
                                    options=tiles, forecast=forecast)

        try:
            require_child_room()
        except OfflineChildContractError:
            if initial_donors is None or not initial_donors.discard_read():
                raise
            require_child_room()
        # Other programs may hold some of the computer's memory.  A child
        # whose build the card holds is only warned about.
        if "child_build" not in (streaming_decision.detail or {}):
            streaming.require_store_room(
                pricing.pinned_host_bytes(cfg, admission_machine), "this child",
                refuse=False)
        analysis, room = downscale_pricing.analysis_host_bytes(cfg), available_host_bytes()
        if analysis > room:
            from gpuwm.core.preflight import GIB
            warn(f"preparing this child takes about {analysis / GIB:.1f} GiB of host memory "
                 f"and {room / GIB:.1f} GiB is free",
                 why="The computer may swap while the parent is interpolated. "
                     "Close other programs, or run a smaller child.")

    def publish_start() -> None:
        args.run_accepted = True
        progress.start(
            outdir=outdir, child_config=Path(args.child_config),
            ratio=int(placement.parent_grid_ratio),
            start_time=contract.start_time,
            parent={
                # Absolute, because a run browser finds the parent run by
                # the folder names in this path; a relative one typed at
                # the command line names no run folder at all.  The
                # checkpoint the same way, so the record names one file
                # wherever read.
                "run_dir": os.path.abspath(
                    Path(contract.frames[0].path).parent),
                "restart": (None if args.parent_restart is None
                            else os.path.abspath(args.parent_restart)),
                "frames": len(contract.frames),
                "cadence_seconds": float(contract.interval_seconds),
            },
            name=child_run_name(
                Path(contract.frames[0].path), grid_id=int(cfg.grid_id),
                ratio=int(placement.parent_grid_ratio), dx=float(cfg.dx)))
        # Armed beside the manifest, so the analysis frame -- written
        # before a single step is integrated -- becomes a picture while the
        # child is still running, as it does on every other route.
        progress.arm_render(outdir=outdir, render_products=render_products,
                            parent_frame=Path(contract.frames[0].path))
        progress.emit("stage_started", stage="initialize", phase="preprocess")

    # PUBLISHED HERE: after every contract that can refuse this child has
    # passed and before the first minute of preprocessing is spent, so a
    # reader watching the directory sees a run it can trust, and sees it
    # from the beginning of the work rather than the end.  A RESTART
    # publishes after its checkpoint is restored instead: until then the
    # folder is the stopped run's, and a refused restart must leave its
    # manifest and report exactly as the stop left them.
    if child_restart is None:
        publish_start()
        from gpuwm.moving_window import after_admission
        after_admission(None if turn is not None and turn.state is not None else warm, cfg, segment_before)

    # THE HOST-STORE [tiles] ROAD GIVES THE CARD BACK.  The child is built
    # whole; frame zero is written from it before switching to a host view
    # of the store, and both the domain and its driver are dropped before
    # the tile buffers are allocated.  Later frames and checkpoints read the
    # store directly.  What of the interpolation and the build the card
    # cannot hold overflows into host memory (gpuwm.core.build_spill), so a
    # child is limited by its tiles and its store, not by what the card
    # holds once.
    if detached:
        # The build is planned inside the same share of the card, and what is over it goes to host memory.
        pool_limit = streaming.settle_tile_pool(cfg) or pool_limit
        spill = BuildSpill(refuse=OfflineChildContractError)
        streaming.at_pool_scope_exit(spill.close)
        from gpuwm.core import kernel_stack
        planned = streaming_decision.budget_bytes      # the stack is on the card by now
        spill.open(planned and planned - kernel_stack.held_bytes())
    # Even a resident child can come from a parent much larger than
    # the card. Probe the whole interpolation first, without waiting for
    # it, then price a smaller working set on the same device if needed.
    whole = decide_preparation_device(
        args.preprocess_backend,
        _interpolation_price(contract, placement if frames is None else frames.placement, cfg,
                             own_terrain=geography is not None),
        overflows=True)
    preprocess_backend, preprocess_selection, batch_levels = _interpolation_backend(
        args.preprocess_backend, contract, placement, cfg,
        own_terrain=geography is not None, detached=detached, whole=whole,
        transport=edge.policy, limit=pool_limit, donors=None if frames is None else frames.placement)
    if preprocess_selection is not None:
        _log("preprocess_backend_selection", **preprocess_selection)

    if (not detached and child_restart is None and getattr(args, "moving_child", False)
            and getattr(args, "warm_start", None) is None):
        from gpuwm.moving_compile import prepare_child
        prepare_child(cfg, preprocess_backend)

    from gpuwm import moving_analysis
    surface_for = None
    if (carry is not None and strip is None and surface is None
            and geography is not None and land_geography is geography
            and cfg.sf_surface_physics == 3 and child_surface_requirement(cfg) is not None):
        surface_for = soil_layer_count(cfg), takes_parent_ground(args, cfg)
    cached = (moving_analysis.take(contract, placement, cfg, preprocess_backend, geography, edge,
                                   clock_origin=None if carry is None else clock_origin,
                                   surface_for=surface_for, shift=None if carry is None else carry.shift)
              if strip is None else None)
    boundary_reads = None
    if cached is not None:
        if surface_for is None:
            initial, prepared = cached
        else:
            initial, prepared, surface = cached
    else:
        if (strip is None and geography is not None and edge.policy in ("linear", "fixed")
                and getattr(args, "moving_child", False) and child_restart is None
                and getattr(args, "warm_start", None) is None):
            from gpuwm.moving_terrain_boundaries import start_reads
            boundary_reads = start_reads(contract, placement, cfg, backend=preprocess_backend)
        initial = interpolate_parent_initial_state(
            contract.frames[0].path, placement,
            physics_binding=binding, target_mp_physics=cfg.mp_physics,
            backend=preprocess_backend,
            child_eta_levels=cfg.eta_levels, child_cfg=cfg,
            geography=geography, _initial_donors=initial_donors, batch_levels=batch_levels, _frames=frames,
            **({"_boundary_reads": boundary_reads} if boundary_reads is not None else {}))
    if geography is not None:
        from gpuwm.offline_child import check_fine_acoustics
        cfg, acoustic = check_fine_acoustics(cfg, initial, args.child_config)
        _log("child_fine_acoustics", **acoustic.receipt())
        _log("child_terrain", **_jsonable(dict(initial.receipt["terrain"])))
    if surface_for is not None and surface is not None:
        surface_file_receipts.append(_file_receipt(surface.path, initial=True))
    elif (surface is None and land_geography is not None
          and child_surface_requirement(cfg) is not None):
        surface = surface_on_child_geography(
            contract.frames[0].path, placement=placement,
            geography=land_geography, num_soil_layers=soil_layer_count(cfg),
            valid_time=clock_origin, terrain_child=initial.fields["HGT"],
            psfc=initial.fields["PSFC"],
            ground_water=parent_ground_water(args, cfg))
        surface_file_receipts.append(_file_receipt(surface.path, initial=True))
    # Noah mosaic's land-use fractions, from the source the child's
    # dominant category came from; None when mosaic is off.
    mosaic_landuse = child_mosaic_landuse(
        cfg, surface=supplied or surface, geography=land_geography,
        surface_from=surface_from, parent_frame=contract.frames[0].path,
        parent_restart=args.parent_restart,
        placement=placement)
    mosaic_receipt = {}
    if mosaic_landuse is not None:
        mosaic_receipt = dict(source=mosaic_landuse["source"],
                              mosaic_cat=int(cfg.mosaic_cat),
                              categories=int(mosaic_landuse["landusef"].shape[0]),
                              processed=bool(mosaic_landuse["processed"]))
        _log("child_noah_mosaic", **mosaic_receipt)
    conversion = initial.receipt.get("conversion")
    if conversion is not None:
        _log("microphysics_conversion",
             source_mp_physics=int(conversion["source_mp_physics"]),
             target_mp_physics=int(conversion["target_mp_physics"]),
             policy_id=conversion["policy_id"],
             species_action_counts=dict(conversion["species_action_counts"]),
             device=conversion["device"],
             host_chunked=bool(conversion["host_chunked"]))
    boundary_options = dict(target_mp_physics=cfg.mp_physics, backend=preprocess_backend,
                            batch_levels=batch_levels,
                            child_eta_levels=cfg.eta_levels, child_cfg=cfg, geography=geography)
    if strip is None and cached is None:
        if boundary_reads is not None:
            boundary_options["boundary_reads"] = boundary_reads
        prepared = build_offline_lateral_boundaries(
            contract, placement, edge_plan=edge, spec_bdy_width=cfg.spec_bdy_width,
            spec_zone=cfg.spec_zone, relax_zone=cfg.relax_zone,
            initial_state=initial, frames=frames, **boundary_options,
            **({} if carry is None else {"clock_origin": clock_origin}))
        if frames is not None:
            _log("parent_window", **frames.receipt())
        frames = None
    elif strip is not None:
        prepared, edge_report = strip_boundaries(
            strip, contract, placement, initial_donors=initial_donors, **boundary_options)
    if carry is not None:
        # From here every time is the clock's: origin plus elapsed.
        initial = replace(initial, valid_time=clock_origin)
    # A float32 SINT of a number moment can round across zero.  When it
    # does, say so with the numbers: the cells touched, the tolerance and
    # the most negative value are what tell a reader whether they watched
    # rounding get cleaned up or an interpolation start to go wrong.  An
    # empty account emits nothing, so silence here means it landed clean.
    initial_clamp = initial.receipt.get("positive_definite_clamp") or {}
    if initial_clamp:
        _log("initial_positive_definite_clamp",
             fields={name: dict(account)
                     for name, account in initial_clamp.items()})
    if detached and spill.spilled:
        # The interpolation is over: the build starts from an empty host pool.
        spill.host.free_all_blocks()
    asked_cfg = cfg
    if keeps.follows_parent_sea(cfg):
        cfg, sea_receipt = keeps.sea_from_the_parent(
            cfg, contract, placement, outdir, surface=supplied or surface, initial=initial)
        _log("child_sea", **sea_receipt)
    # Every run writes the series anew and a checkpoint binds its digest; the folder it lies in is no setting.
    checkpoint_cfg = replace(cfg, surface_analysis="") if cfg.surface_analysis and not asked_cfg.surface_analysis else cfg
    continuing = turn is not None and turn.accept(
        cfg, geography, initial, carry, not (devices.enabled or streaming_decision.stream
                                         or strip is not None or child_restart is not None))
    start_ground = initial.fields.get("START_HGT")
    child = turn.state.child if continuing else build_offline_child_domain_state(initial, cfg)
    # The domain owns the initialized fields now. Keep only what physics
    # setup, output, strip capture and the final report still read. Holding
    # the full host analysis through restore and the final checkpoint can
    # keep several GiB live alongside the checkpoint buffers.
    initial = replace(initial, microphysics={}, fields={
        key: initial.fields[key] for key in ("XLAT", "XLONG")})
    boundaries, edge_report = serve_child_edge(
        prepared.boundaries, cfg, contract.interval_seconds,
        prepared_report=prepared.edge_receipt if strip is None else edge_report)
    prepared = replace(prepared, boundaries=boundaries)
    if edge.policy == "auto":
        # An archive that already resolves the cores keeps its own linear
        # clock, and the prepared tables' report says so.
        edge_report = {**edge_summary, **edge_report}
        edge_seconds = edge_report["interval_seconds"]
    else:
        edge_report.update(edge_summary)
        edge_seconds = edge.seconds
    attach_streaming_lateral_boundaries(child, boundaries)
    # Davies clock bind (production semantics): boundary consumers take
    # WRF's post-increment dtbc recurrence from a bound integer-tick
    # clock, exactly like the experiment tree's root.
    from gpuwm.core.state import set_model_seconds
    from gpuwm.offline_child import uneven_seams
    seams = None if strip is not None else uneven_seams(boundaries, edge_seconds)
    clock = _child_boundary_clock(
        cfg, lbc_interval_seconds=edge_seconds if strip is None else strip.interval,
        steps=steps, output_steps=output_steps, exact_step=exact_step, seam_seconds=seams)
    bind_lateral_boundary_clock(child, clock)
    told = _SegmentCounts.of(args, carry, clock, contract.start_time, unit)
    count_ticks = clock.spec.step_ticks if unit is None else int(unit * clock.tick_den)

    def seek_clock(count, header):
        from gpuwm.offline_child_clock import set_clock
        from gpuwm.offline_child_resume import seek_child_clock
        if unit is None:
            seek_child_clock(clock, count)
        else:
            set_clock(clock, count * count_ticks, header)
    gsfc_setup = {}
    if radiation_scheme_ids(cfg)[1] == 2:
        # The ozone profile uses the child's domain center. The parent's
        # CEN_LAT and an area mean of XLAT describe different coordinates.
        from gpuwm.offline_child_geography import child_projected_grid
        gsfc_grid = (geography.grid if geography is not None else
                     child_projected_grid(contract.frames[0].path, placement)[0])
        gsfc_setup["radiation_center_lat"] = float(gsfc_grid.cen_lat)
    from gpuwm.ingest.lake_state import lakes_restored_from
    from gpuwm.static.orographic import required_static_fields_for
    # A restart restores its lakes over this driver, so it asks for no analysis.
    if continuing:
        driver = turn.state.driver
    else:
        with lakes_restored_from(None if child_restart is None else "the checkpoint"):
            driver = _initialize_child_physics(child, cfg, initial, surface,
                                               initial.valid_time,
                                               **gsfc_setup,
                                               **({"mosaic_landuse": mosaic_landuse}
                                                  if mosaic_landuse is not None
                                                  else {}),
                                               **({"terrain_drag_static": land_geography.fields}
                                                  if land_geography is not None and
                                                  (required_static_fields_for(cfg)
                                                   or cfg.mosaic_lu or cfg.mosaic_soil
                                                   or cfg.sf_lake_physics
                                                   or cfg.usemonalb
                                                   or cfg.rdlai2d) else {}))
    if start_words(cfg.mp_physics) and not continuing and child_restart is None and carry is None:
        from gpuwm.explain import tell
        tell(start_words(cfg.mp_physics))
    if made_species(cfg.mp_physics):
        # The parent's files hold no size bins. They are made before the first step
        # and before anything of an earlier segment or a checkpoint is laid over them.
        from gpuwm import offline_child_bins
        if not continuing and child_restart is None:
            _log("child_bins", **offline_child_bins.start(child, driver.fields["xland"]))
        boundaries = offline_child_bins.edge(boundaries, cfg, child, driver.fields["xland"])
        prepared = replace(prepared, boundaries=boundaries)
        attach_streaming_lateral_boundaries(child, boundaries)
        from gpuwm.core.scalar_pack import check_frame
        check_frame(child, cfg)
    ozone_routing = _child_ozone_routing(driver)
    # From here through the last file, only the coordinates, clock and
    # receipts are read from the interpolated fields. Release the large
    # initial volumes before reserving host storage for forecast frames.
    from gpuwm.offline_child import InterpolatedInitialState
    if isinstance(initial, InterpolatedInitialState):
        initial = replace(initial, microphysics={}, fields={
            name: initial.fields[name] for name in ("XLAT", "XLONG")})
    # A WARM START (gpuwm.offline_child_warm): an earlier child of this one,
    # at a nearby placement, carries what it integrated over the ground both
    # share.  Applied here -- after the cold-start child and its driver are
    # whole, before the stepper fills any store -- so a moving step-down's
    # segment continues the forecast instead of spinning up again.
    warm_receipt = None
    if carry is not None:
        try:
            if continuing:
                from gpuwm.moving_resident import resume
                warm_receipt = resume(child, driver, cfg, carry)
            else:
                warm_receipt = carry.apply(
                    child, cfg, driver,
                    None if segment_before is None else segment_before.state(carry.checkpoint))
        except WarmStartRefusal as error:
            raise OfflineChildContractError(str(error)) from error
        if segment_before is not None:
            segment_before.restored()
        seek_clock(carry.steps, carry.live_clock)
        set_model_seconds(child, clock.elapsed_seconds)
        from gpuwm.core.uh_diag import maxima_begin
        maxima_begin(child)     # the segment before wrote the frame of this moment
        _log("child_carried", **_jsonable(warm_receipt))
    elif warm is not None:
        from gpuwm.offline_child_warm import WarmStartRefusal, apply_warm_start

        try:
            warm_receipt = apply_warm_start(
                child, cfg, driver, checkpoint=warm["checkpoint"],
                shift=warm["shift"], strip=warm.get("strip"),
                ground=takes_parent_ground(args, cfg))
        except WarmStartRefusal as error:
            raise OfflineChildContractError(str(error)) from error
        _log("child_warm_start", **_jsonable(warm_receipt))
    # A resumed run has no analysis frame to prime history staging. Start
    # the host reservation alongside validation/restoration. This leaves
    # the stepping thread out of page faulting and registration.
    from gpuwm.core.regional_speed import strict_requested
    history = getattr(progress, "history", None)
    can_reserve = (not detached and not devices.enabled
                   and not getattr(child, "_moving_frame_velocity", None)
                   and not strict_requested()
                   and os.environ.get("GPUWM_FAST_DEFAULTS", "").strip() != "0")
    if history is not None:
        # Sub-second outputs may name the same whole second. Keep the
        # previous publication fence for the duplicate-path refusal.
        history.configure_output(
            cfg, history_selection,
            resident=can_reserve, distinct=output_steps * count_seconds >= 1.0)
    # A following chain releases the pinned pool between segments.
    # Reuse this reservation for the terminal checkpoint after publication.
    moving_download = (can_reserve and getattr(args, "moving_child", False)
                       and output_steps * count_seconds >= 1.0)
    if history is not None and can_reserve:
        if moving_download or (child_restart is not None and
                               (child_restart.step // output_steps + 1) * output_steps < steps):
            history.prepare_download(cfg, history_selection)

    def ranked_road():
        from gpuwm.core.adaptive_clock import maximum_map_factor
        return streaming.ranked_decision(cfg, devices, max_map_factor=maximum_map_factor(child))

    if child_restart is not None:
        # THE RESTART, restored into the child just prepared -- after its
        # driver is attached and before the stepper fills any store, so a
        # streamed child's store is filled from the restored state.  The
        # engine's own restore (gpuwm.io.restart.restore_restart): the
        # configuration echo, the setup fingerprint (base state,
        # coordinates, map factors and every lateral boundary interval
        # built from the parent files), the physics setup and every array
        # are checked before anything is overwritten, so a checkpoint of
        # another child, another parent archive or another physics is
        # refused here with the reason and the child is untouched.
        from gpuwm.io.restart import (RestartManifestError,
                                      RestartMismatchError, restore_restart)
        from gpuwm.offline_child_resume import checkpoint_step

        try:
            # A child that began with --warm-from has rain totals in its
            # outermost cells: the earlier child's, or the parent's.  No
            # step adds to them there, so the file is the only place that
            # still has them.  Any other child's are zero in the file.
            with checkpoint_read.restoring(child_restart.path):
                restored = restore_restart(child_restart.path, child, checkpoint_cfg,
                                           keep_ring_totals=True)
        except (RestartMismatchError, RestartManifestError) as error:
            raise OfflineChildContractError(
                f"--restart {child_restart.path} does not belong to this "
                f"child: {error}.  The child's boundary tables are part of "
                "that setup, so a parent file that changed since the child "
                "stopped is refused here too") from None
        from gpuwm.ingest.lake_state import mark_restored
        mark_restored([driver], checkpoint=child_restart.path)
        seek_clock(child_restart.step, restored.header)
        if (clock.ticks != child_restart.step * count_ticks
                or checkpoint_step(child.elapsed_seconds,
                                   Fraction(count_ticks, clock.tick_den))
                != child_restart.step):
            raise OfflineChildContractError(
                f"--restart {child_restart.path}: the restored child is at "
                f"model second {float(child.elapsed_seconds):g} and its "
                f"boundary clock at {float(clock.elapsed_seconds):g}")
        # A checkpoint of an older version carries the sum of its steps.
        set_model_seconds(child, clock.elapsed_seconds)
        # The ordinary checkpoint reader has restored every independent
        # rate. Wait until it finishes writing before sharing any views.
        if (not devices.enabled and not streaming_decision.stream
                and cfg.bl_pbl_physics == 11
                and getattr(pricing.estimate, "private_rate_bytes", None) == 0):
            from gpuwm.core.child_memory import rejoin_held_rates

            if not rejoin_held_rates(driver, cfg, cp):
                raise OfflineChildContractError(
                    "The restored child's inactive rates differ from its memory "
                    "review. Keep the same checkpoint through restore or use tiles.")
            cp.get_default_memory_pool().free_all_blocks()
        from types import SimpleNamespace

        from gpuwm.io import restart_continuation
        from gpuwm.offline_child_resume import maxima_begin_anew
        if maxima_begin_anew(restored.header, child_restart.step, output_steps):
            restart_continuation.note(restored.header, "the maxima in the next history file (updraft helicity, gusts, "
                                                       "hail, lightning) count from this checkpoint on")
        differs = restart_continuation.announce(
            {int(cfg.grid_id): restored.header},
            SimpleNamespace(root=SimpleNamespace(cfg=SimpleNamespace(run=cfg))),
            {int(cfg.grid_id): SimpleNamespace(decision=ranked_road() if devices.enabled else streaming_decision)})
        _log("child_restart", **child_restart.receipt(), **({"differs": differs} if differs else {}),
             frames_kept=[str(path) for path in restart_frames])
        publish_start()
    startup = None
    if cfg.nest_storm_start and warm is None and not continuing and carry is None:
        from gpuwm.core.nest_startup import RAMP_SECONDS, begin, resume
        from gpuwm import wrf_exact
        if wrf_exact.ENABLED or detached or devices.enabled or streaming_decision.stream:
            raise OfflineChildContractError(
                "nest_storm_start reconstructs columns across faces on one resident GPU. "
                "Use fast numerics, --tiles off and a single device.")
        lapse = getattr(surface, "terrain_lapse", None)
        if child_restart is None:
            depth = None if surface is None else surface.fields.get("PBLH")
            startup = begin(child, cfg, placement.parent_grid_ratio, pblh=depth,
                            terrain=start_ground, soil_lapse=lapse)
            _log("nest_storm_start", seconds=RAMP_SECONDS, boundary_layer=depth is not None,
                 terrain=start_ground is not None, soil=lapse is not None)
        elif clock.elapsed_seconds < RAMP_SECONDS:
            startup = resume(child, cfg, clock.elapsed_seconds, start_ground, lapse)
    start_ground = None
    # A restart, a move or a warm start is in the driver by now.  What it holds
    # that no window carries goes to the tiles or slabs made below.
    beside_the_store = {}
    if detached or devices.enabled or streaming_decision.stream:
        from gpuwm.io.restart import restart_only_members
        beside_the_store = restart_only_members(driver)
    # Read here for the report: a host-store child's driver is given back
    # with its state, long before the report is written.
    lake_receipt = getattr(driver, "lake_initialization_receipt", None)
    from gpuwm.io.side_files import SideFiles
    child_files = SideFiles.of(
        cfg, child, clock, outdir, initial.valid_time, attrs=projection_attrs, restored=child_restart is not None,
        metadata={name: initial.fields[name] for name in ("XLAT", "XLONG")},
        grid=lambda: (land_geography.grid if land_geography is not None else keeps.projected_grid(
            contract.frames[0].path, placement)))
    cp.cuda.runtime.deviceSynchronize()
    resident_nssl = False
    if not devices.enabled and not streaming_decision.stream and cfg.mp_physics == 18:
        from gpuwm.core.step_scratch import prepare_resident_nssl
        resident_nssl = prepare_resident_nssl(child, cfg)
        # Only the selected resident estimate grants these loans. Tiles
        # keep their domain builder and the unmodified scratch inventory.
        epilogue = getattr(pricing.estimate, "shin_epilogue", ())
        if epilogue:
            from gpuwm.core.step_scratch import bind_shin_epilogue
            bind_shin_epilogue(child, epilogue + pricing.estimate.shin_scalars)
            if pricing.estimate.shin_nssl:
                from gpuwm.core.step_scratch import bind_shin_nssl
                bind_shin_nssl(child, pricing.estimate.shin_nssl)
            cp.get_default_memory_pool().free_all_blocks()
    # ``[tiles]``, wired exactly the way the prepared front doors wire it
    # (gpuwm.prepared_single_domain_forecast: decide ONCE, hand the decision
    # to make_stepper, record it).  With no block this is
    # ``gpuwm.core.dycore.step`` ITSELF -- the same function object the loop
    # below has always called -- so a child that configures nothing is
    # byte-for-byte the run it was before this seam existed.
    #
    # The DECISION was taken above, before preprocessing, on the cold card.
    # The STEPPER is made here, AFTER the physics driver is attached, never
    # before: the builder fills the store from the PREPARED state and builds
    # every tile buffer with the domain's own physics selectors, so a
    # stepper made against a bare DomainState would carry a different
    # inventory than the domain it is meant to be.
    if devices.enabled:
        # THE RANKED ROAD (experimental, [devices] count > 1): the child was
        # built whole on the first card exactly as above.  Behind the first
        # frame its carriers and geography go once into a pinned host store,
        # the first card gets the child's memory back, and the ranked builder
        # every prepared forecast splits with steps it as slabs on the named
        # cards, windowing the child's own tabulated forcing per slab on the
        # same clock.  Frames, health and checkpoints read the slabs.
        streaming_decision = ranked_road()
        stepper = None
        gy, gx = devices.resolved_grid(cfg.nx, cfg.ny)
        _log("child_devices", count=int(devices.count),
             cards=list(devices.device_ids()), grid=[int(gy), int(gx)],
             halo=int(streaming_decision.halo),
             transport=str(devices.transport))
    elif detached:
        streaming.prepare_resident_store(child, cfg)
        stepper = None
    elif continuing:
        stepper = turn.state.stepper
    else:
        stepper = streaming.make_stepper(
            child, cfg, tiles, decision=streaming_decision,
            build=streaming.standalone_domain_builder(grid_id=int(cfg.grid_id)))
        if streaming.is_streaming(stepper):
            stepper.keep_restart_only(beside_the_store)
    streaming_report = streaming.streaming_receipt(
        tiles, {int(cfg.grid_id): streaming_decision})
    if streaming_report:
        _log("child_tiles", **streaming_report)
    _say_les_windows(cfg, stepper)
    # ``stability_report`` ITSELF when resident; the per-tile fold when
    # streamed.  The state is not where a streamed domain lives, so the
    # whole-field reduction would inspect the snapshot that filled the store
    # and pass forever.
    child_stability = streaming.stability_observer(stepper)
    boundary_bytes = lateral_boundary_resident_bytes(child)
    child_memory_initial = _memory_snapshot(cp)
    child_pool_reserved_peak = child_memory_initial["pool_reserved_bytes"]
    _log("child_launch", pid=os.getpid(), steps=told.step(steps),
         boundary_intervals=len(prepared.boundaries.intervals),
         boundary_device_resident_bytes=boundary_bytes,
         boundary_device_reload_count=lateral_boundary_reload_count(child),
         memory=child_memory_initial)

    # A restart's frames up to its checkpoint are the run's own record:
    # listed (and receipted in the report) as this run's, never rewritten.
    output_paths: list[Path] = list(restart_frames)
    child_statics = None
    released_uploads = 0
    live = None
    begun = clock.step_count

    def emit_output() -> bool:
        if carry is not None:
            from gpuwm.moving_window import finish_columns
            finish_columns()
        from gpuwm.offline_child_clock import mark_at
        elapsed, step = clock.elapsed_seconds, clock.step_count
        count = step if unit is None else mark_at(clock.ticks, count_ticks)
        told_seconds = told.seconds(clock)
        before_checkpoint = count in checkpoint_due
        if history is not None:
            # The thread that finishes this segment's files drains an
            # earlier one too, so its last frame need not wait for it here.
            history.before_frame(before_checkpoint and not (
                files_beside and parallel_final and history.checkpoint_buffer() is not None))
        valid = initial.valid_time + timedelta(seconds=elapsed)
        # THE HISTORY CADENCE, which is where StreamedDomain.refresh_state
        # says this belongs.  A streamed domain's forecast is in the pinned
        # host store and this DomainState is the snapshot that filled it, so
        # without the copy every frame after the cold-start one would be the
        # initial condition under a later timestamp -- correct inventory,
        # correct Times, no forecast.  Zero and a getattr when resident.
        # A resident analysis frame can use the same device-side surface
        # fill as later frames. Stage it now so the pool holds the first
        # pinned slab before steady-state output begins. The detached
        # builder needs the original allocation back immediately.
        from gpuwm.core.regional_speed import strict_requested
        synchronous = ((not clock.ticks and given_back) or strict_requested()
                       or os.environ.get("GPUWM_FAST_DEFAULTS", "").strip() == "0"
                       or getattr(child, "_moving_frame_velocity", None))
        store_frame = frozen = None
        if given_back and stepper is not None:
            if (history is not None and not synchronous and not before_checkpoint
                    and clock.ticks):
                refl = _history_refl_10cm(child, cfg, clock.ticks)
                began = getattr(args, "simulation_start", None) or initial.valid_time
                frozen = history.freeze_store(
                    stepper, cfg, refl,
                    history_selection.for_lead((valid - began).total_seconds()))
                if frozen is None:
                    store_frame = _store_frame(stepper)
            else:
                store_frame = _store_frame(stepper)
                refl = _history_refl_10cm(child, cfg, clock.ticks)
        else:
            streaming.refresh_streamed_state(stepper, child)
            refl = _history_refl_10cm(child, cfg, clock.ticks)
        if (not clock.ticks and cfg.bl_pbl_physics == 11
                and not devices.enabled and not streaming_decision.stream
                and getattr(pricing.estimate, "offline_workspace", False)):
            # Only the analysis frame calls state_reflectivity.diagnose.
            # analysis_refl_10cm handed off an independent copy, and the
            # two DA scratch volumes will not be read by any later step.
            # Release them on the same stream, before coupling and RK.
            child._scratch.pop("da_nssl_rho", None)
            child._scratch.pop("da_nssl_t", None)
        named = valid.replace(microsecond=0)
        path = outdir / wrfout_filename(named, domain_id=cfg.grid_id)
        if valid.microsecond and path in output_paths:
            raise OfflineChildContractError(f"history frame already published at {path}")

        # The analysis can be durable long before the solver finishes its
        # first step. Notify its readers at close. Leave the output inventory
        # on the solver as before. The next publication, checkpoint or
        # terminal event follows acknowledgement on the solver thread.
        # A streamed checkpoint can finish before the solver polls this
        # frame. Queue the final column job on the same close notification
        # so it overlaps the checkpoint and receipt checks. Only the path
        # crosses into LiveColumns, never a borrowed device or store view.
        final = count == steps
        announce_at_close = (step == 0 or final) and history is not None and not synchronous

        def announce():
            size = path.stat().st_size
            _log("child_output", elapsed_seconds=told_seconds, path=str(path), bytes=size)
            progress.output_committed(
                domain=int(cfg.grid_id), valid_time=valid.strftime("%Y-%m-%dT%H:%M:%SZ"),
                path=str(path), bytes=size, final=final)

        def landed():
            output_paths.append(path)
            if not announce_at_close:
                announce()

        store_checkpoint = (before_checkpoint and history is not None
                            and not synchronous and store_frame is not None
                            and getattr(stepper, "host_store", False)
                            and not getattr(stepper, "ranked", False))
        if before_checkpoint and store_frame is not None and not store_checkpoint:
            synchronous = True
        options = dict(surface=surface, history_selection=history_selection,
                       simulation_start=getattr(args, "simulation_start", None),
                       history_parent_start=getattr(args, "history_parent_start", None),
                       statics=child_statics, snapshot_clock=(elapsed, step))
        if frozen is not None:
            history.submit_frozen(
                _publish_later(path, child, cfg, initial, valid, projection_attrs, placement, frozen=frozen, **options),
                landed)
        else:
            from gpuwm.io.frame_box import step_waits
            with step_waits(synchronous or history is None):
                _write_frame(path, child, cfg, initial, valid, projection_attrs,
                             placement, refl_field=refl, store_frame=store_frame,
                             history=None if synchronous else history, landed=landed,
                             store_checkpoint=store_checkpoint,
                             published=announce if announce_at_close else None, **options)
        # Copies precede the reset on the solver stream. A host store's
        # mutable views have already been copied or consumed by the writer.
        # The last step's frame, where none is due, leaves the maxima to the
        # run that carries this one on.
        if count % output_steps == 0:
            from gpuwm.core.uh_diag import reset_up_heli_max
            reset_up_heli_max(child)
        return store_checkpoint

    # A DISCOVERABLE set (gpuwm.io.restart.restart_filename's instant
    # naming, the one gpuwm.resume.discover_checkpoint_sets recognises), so
    # this run can be the parent of the next downscale, and only the
    # newest ``keep_checkpoints`` of them stay on disk.
    # The scheme conversion this child was born through, source and target
    # named, so a record built from this restart carries both ends of the
    # seam; absent for a same-scheme child.  And whether its epssm was the
    # model's choice, so a grandchild derived from it inherits that label
    # (A181); absent for a written one.  A header with neither is what it
    # always was.
    from gpuwm.io.restart import fixed_step_header
    restart_header = {
        **(fixed_step_header(clock.step_ticks, clock.tick_den) if unit is None else {}),
        "domain_start_time": initial.valid_time.isoformat(),
        **({} if conversion is None else {
            "offline_microphysics_conversion": _jsonable(conversion)}),
        **auto_epssm_header(
            int(cfg.grid_id),
            (int(cfg.grid_id),) if child_epssm_is_auto(args.child_config)
            else ())}
    def checkpoint_landed(path, retired) -> None:
        if history is not None:
            # Publication has fenced the right frame. A newer one may
            # have started before we retire this set. Never wait for it.
            history.poll()
        _log("child_checkpoint", elapsed_seconds=checkpoint_seconds[path],
             path=str(path), bytes=path.stat().st_size,
             retired=[str(old) for old in retired])

    checkpoint_seconds: dict[Path, float] = {}

    store_checkpoint = False

    def snapshot_checkpoint(path):
        nonlocal checkpoint_cfg
        if unit is not None:
            from gpuwm.offline_child_clock import clock_block
            restart_header.update(clock_block(clock))
            checkpoint_cfg = replace(checkpoint_cfg, dt=cfg.dt, time_step_sound=cfg.time_step_sound)
        if given_back:
            buffer = None
            if history is not None and step_index != steps:
                buffer = history.take_store_checkpoint(
                    last=step_index == last_store_checkpoint)

            def prepare(destination):
                if buffer is not None:
                    from gpuwm.io import child_store_checkpoint
                    write = child_store_checkpoint.prepare(
                        stepper, destination, checkpoint_cfg, restart_header or None, buffer.data)
                    if write is not None:
                        return history.after_history(write), True
                if history is not None and not store_checkpoint:
                    history.wait()
                return stepper.prepare_restart(
                    destination, checkpoint_cfg, tree_header=restart_header or None)

            if store_checkpoint:
                return history.beside_checkpoint(path, prepare)
            return prepare(path)
        # Copy on the current stream before the next step. A reserved
        # checkpoint may share a boundary with an unpublished history.
        # Its storage remains independent of that frame.
        from gpuwm.io.checkpoint_staging import StagedSnapshot
        buffer = history.checkpoint_buffer() if history is not None else None
        staging = StagedSnapshot(reserved=buffer)

        def prepare(destination):
            write = prepare_restart(destination, child, checkpoint_cfg, tree_header=restart_header or None,
                                    staging=staging)
            if files_beside:
                closing.hold(*write.keep(), history.give_checkpoint_buffer())
            return write

        try:
            if parallel_final and step_index == steps and buffer is not None:
                publish = history.staged_checkpoint(path, prepare, drained_later=files_beside)
                staging.wait()
                return publish, True
            publish = prepare(path)
        except BaseException:
            staging.release()
            raise
        if buffer is not None:
            # Drop device array references as soon as the stream copy
            # completes. They must not survive the wait for NetCDF. The
            # ordinary writer still owns all its host views until release.
            staging.wait()
            publish = history.after_history(publish)
        return publish, True

    progress.checkpoints = checkpoints = ChildCheckpoints(
        outdir, grid_id=cfg.grid_id, keep=keep_checkpoints,
        prepare=snapshot_checkpoint, landed=checkpoint_landed)
    carriers_refreshed = 0

    def emit_checkpoint() -> None:
        # The streamed state is refreshed first, exactly as the history
        # writer does: a streamed domain's forecast lives in the pinned
        # host store and this DomainState is the snapshot that filled it,
        # so without the copy every checkpoint would be the initial
        # condition under a later clock.  Zero and a getattr when resident.
        nonlocal carriers_refreshed
        carriers_refreshed = (0 if given_back else
                              _refresh_child_checkpoint(stepper, child))
        valid = initial.valid_time + timedelta(
            seconds=float(clock.elapsed_seconds))
        from gpuwm.io.restart import restart_filename
        checkpoint_seconds[outdir / restart_filename(
            valid, domain=f"d{int(cfg.grid_id):02d}")] = told.seconds(clock)
        try:
            checkpoints.start(valid)
        except Exception:
            # A failed frame also fails its checkpoint's publication gate.
            # Surface the original history/tool exception, with its details,
            # rather than just the checkpoint worker's wrapper.
            if store_checkpoint:
                history.wait()
            raise

    files_beside = False

    def settle_before() -> None:
        # Nothing of this segment is published before the one before it is
        # whole, verified and recorded. Its files are on the disk now, so
        # the disk is asked again.
        nonlocal disk
        if segment_before is None or segment_before.settled:
            return
        segment_before.settle()
        disk = child_disk_projection(
            cfg, cadence, keep_checkpoints=keep_checkpoints,
            render_products=render_products, outdir=outdir,
            history_selection=history_selection)
        refuse_disk(disk)

    progress.emit("stage_started", stage="forecast", phase="integrate")
    boundary_upload = None
    if strip is not None:
        # start() also starts the ordinary strip producer for streamed
        # children. Only a resident child can upload the extra lookahead.
        from gpuwm.core import strip_prefetch
        resident_child = (None if devices.enabled or getattr(streaming_decision, "stream", False)
                          else child)
        boundary_upload = strip_prefetch.start(resident_child, boundaries.intervals, cfg)
    strip_cfg = replace(cfg, dt=Fraction(clock.spec.step_ticks, clock.tick_den))
    strips = strip_output(outdir, strip_cfg, initial.valid_time,
                          lambda: (initial.fields["XLAT"], initial.fields["XLONG"]),
                          **({"resume_step": None if child_restart is None else child_restart.step}
                             if unit is None else
                             {"variable": True, "resume_seconds": None if child_restart is None
                              else Fraction(clock.ticks, clock.tick_den)}))
    if strips is not None:
        # The next child needs evidence for native THM in its cold-start frame.
        projection_attrs = dict(projection_attrs, USE_THETA_M=np.int32(cfg.use_theta_m))
        if child_restart is None and unit is None:
            strips.capture(0, child, stepper)
        elif unit is not None:
            strips.end_step(clock, child, stepper)
    first_step = 1
    if carry is not None:
        # The segment before this one wrote the frame at this moment.
        first_step = carry.steps + 1
    elif child_restart is None:
        emit_output()
    else:
        # On from the step after the checkpoint; its own frame and every
        # earlier one, and their strip records, are already on disk.
        first_step = child_restart.step + 1
    if given_back:
        # The first frame above was written from the whole state, as on the
        # old road; from here on the state is given back.  The static map
        # rows every frame repeats are kept on the host.
        child_statics = _static_output_fields(child)
        # The analysis-frame health reading, taken here for the reason the
        # streamed observer takes it off the state before the first sweep:
        # the state still IS the initial condition.  Same call, same width.
        from gpuwm.core.dycore import stability_report
        initial_health = stability_report(
            child, cfg,
            boundary_width=int(getattr(cfg, "spec_bdy_width", 0) or 0) or None)
        import gc

        setup_thb = getattr(child, "_setup_thb", None)
        pool = cp.get_default_memory_pool()
        before = int(pool.used_bytes())
        released_uploads = lateral_boundary_reload_count(child)
        # Drop the caller's extra reference to driver so resident_store_bundle
        # can release non-carrier workspaces before allocating the pinned store.
        del driver
        try:
            if devices.enabled:
                bundle = streaming.resident_ranked_bundle(
                    child, cfg, boundaries=prepared.boundaries)
            else:
                bundle = streaming.resident_store_bundle(
                    child, cfg, boundaries=prepared.boundaries, release_source=True)
        except HostStoreError as error:
            raise OfflineChildContractError(str(error)) from error
        template_rows = bundle.template.p.shape[-2]
        from gpuwm.core.uh_diag import maxima_since, set_maxima_since
        since = maxima_since(child)
        child = streaming.canonical_store_state(bundle, cfg)
        if strip is not None and boundaries.intervals.pending is not None:
            # The prefetch thread allocates too: let its interval finish.
            # One that failed for want of memory is made again when it is due.
            if boundaries.intervals.pending[1].exception() is not None:
                boundaries.intervals.pending = None
        gc.collect()
        cp.cuda.runtime.deviceSynchronize()
        pool.free_all_blocks()
        spill_report = None if spill is None else spill.settle()
        released = dict(pool_used_before=before, pool_used_after=int(pool.used_bytes()),
                        pool_held_after=int(pool.total_bytes()))
        stepper = streaming.make_stepper(
            child, cfg, tiles, decision=streaming_decision,
            build=(streaming.ranked_domain_builder(bundle, clock=clock, options=devices)
                   if devices.enabled else streaming.store_domain_builder(bundle, clock=clock)))
        stepper.keep_restart_only(beside_the_store)
        beside_the_store = None
        _say_les_windows(cfg, stepper)
        if setup_thb is not None and getattr(bundle.template, "_setup_thb", None) is not None:
            stepper._original_setup_thb = np.asarray(setup_thb, dtype=np.float32)
        # The run loop's readers that reset a whole-domain accumulator
        # (uh_diag.reset_up_heli_max) find the store through these.  Unbound,
        # a split child's resets missed its slabs: on a 500 m child
        # UP_HELI_MAX01/02/03 at 14Z were the maxima since 12Z, not since
        # 13Z, in 41 per cent of the cells.
        child._streamed_domain = stepper
        set_maxima_since(child, since)
        if detached:
            setattr(child, streaming.STREAMED_SCRATCH_ATTR,
                    {key.split("/", 1)[1]: value for key, value in stepper.store.items()
                     if key.startswith("scratch/")})
        child_stability = streaming.stability_observer(stepper)
        del bundle
        _log("child_snapshot_released", **released,
             template_rows=1 if detached else int(template_rows), memory=_memory_snapshot(cp))
        if spill is not None:
            if spill.spilled:
                _log("child_build_spill", **spill_report)
            # The report states what the build held beside what it was priced at.
            streaming_report["child_build_held"] = spill_report
    if child_files is not None:
        child_files.bind(child, stepper)
    parallel_final = False
    if moving_download and history is not None and progress.render_plan is None:
        from gpuwm.moving_window import has_successor
        from gpuwm.hydro.runtime import ENV_SETTINGS
        # Hydro pins its checkpoint by name. External compressors also
        # expect the public destination. Leave both on the original path.
        parallel_final = (has_successor() and not os.environ.get(ENV_SETTINGS)
                          and not os.environ.get("GPUWM_RESTART_ZIP_TOOL"))
    if (history is not None and can_reserve and not detached and cfg.mp_physics == 18
            and (parallel_final or any(first_step <= due < steps for due in checkpoint_due))):
        history.prepare_checkpoint(cfg)
    mirror_tile_time = (cfg.mp_physics == 18 and not devices.enabled
                        and streaming.is_streaming(stepper) and not strict_requested()
                        and os.environ.get("GPUWM_FAST_DEFAULTS", "").strip() != "0")
    if (history is not None and detached and mirror_tile_time and stepper.template is not None
            and not getattr(child, "_moving_frame_velocity", None)
            and any(i not in checkpoint_due for i in range(
                (first_step + output_steps - 1) // output_steps * output_steps,
                steps, output_steps))):
        history.prepare_store(cfg, history_selection)
    last_store_checkpoint = max(
        (i for i in checkpoint_due if first_step <= i < steps), default=None)
    if (last_store_checkpoint is not None and history is not None
            and detached and mirror_tile_time
            and not getattr(child, "_moving_frame_velocity", None)):
        history.prepare_store_checkpoint(stepper)
    step_seconds = []
    child_health = (initial_health if given_back else
                    _read_child_health(child_stability, child, cfg))
    # THE HEALTH RECORD'S OWN HISTORY, kept because the capsule reads it
    # back.  The per-step line already carried w_max and the CFL and then
    # dropped them on the floor, so the refusal at the end of a blow-up
    # could say nothing about the climb that produced it.  Bounded by the
    # window the capsule quotes, so a 69,120-step run holds a dozen rows
    # and not 480.
    trend: list[dict] = []
    trend_depth = nonfinite_trend_checks(
        None if health_steps is None else health_steps * count_seconds)
    from contextlib import nullcontext
    radiation_scope = nullcontext
    if not devices.enabled and not streaming_decision.stream and cfg.mp_physics == 18:
        from gpuwm.core.rrtmgp import resident_step
        radiation_scope = resident_step
        if getattr(pricing.estimate, "shin_air_bytes", 0):
            from functools import partial
            from gpuwm.core.step_scratch import bind_shin_air, shin_step
            radiation_scope = partial(shin_step, air=bind_shin_air(child))
    if (not devices.enabled and not streaming_decision.stream
            and getattr(pricing.estimate, "aerosol_layout", None) is not None):
        from functools import partial
        from gpuwm.core import aerosol_resident
        air = aerosol_resident.bind(child, pricing.estimate)
        radiation_scope = partial(aerosol_resident.step, air=air)
        cp.get_default_memory_pool().free_all_blocks()
    if (not devices.enabled and not streaming_decision.stream
            and getattr(pricing.estimate, "mynn_layout", None) is not None):
        from functools import partial
        from gpuwm.core import resident_workspace
        air = resident_workspace.bind(child, pricing.estimate.mynn_layout)
        radiation_scope = partial(resident_workspace.step, air=air)
        cp.get_default_memory_pool().free_all_blocks()
    from gpuwm.core.nwp_diagnostics import reflectivity_beside, reflectivity_due
    from gpuwm.core.rrtmgp import card_budget
    # Only permit lookahead with no reader or publication on this step.
    # A health row includes progress and the trend used by a failure report.
    flags_run, may_defer = _child_sweep_policy(
        stepper, cfg, detached=detached, strips=strips, boundary_upload=boundary_upload)
    # The next step's length waits for this step's Courant numbers.
    may_defer = may_defer and child_files is None and unit is None
    lead = (None if (devices.enabled or streaming.is_streaming(stepper) or strips is not None
                     or child_files is not None or unit is not None)
            else _StepLead(cp, f"child d{int(cfg.grid_id):02d}"))
    if unit is not None:
        from gpuwm.offline_child_clock import LiveSteps
        live = LiveSteps(clock, child, cfg, stepper, unit=unit, dates=checkpoint_due)
        told = replace(told, live=live)
    configured = cfg
    try:
        from gpuwm import signal_report
        if startup is not None:
            def restore_solver(original):
                nonlocal stepper
                stepper = original
            stepper = startup.wrap(stepper, restore_solver)
            startup = None
        for step_index in range(first_step, steps + 1) if live is None else live.numbers():
            if signal_report.ASKED is not None:
                signal_report.stop_now()
            if live is not None:
                cfg = live.cfg
            health_due = step_index % health_steps == 0 if live is None else live.passes(health_steps)
            if flags_run is not None:
                # After a restart the local sweep count starts again at one.
                flags_run._child_step = clock.step_count + 1
                ordinary = (may_defer and step_index < steps and not health_due
                            and step_index % output_steps and step_index not in checkpoint_due)
                flags_run._defer_check = (
                    _ChildSweep.before(clock, child, stepper, step_seconds) if ordinary else False)
            # The executor's exact per-step recurrence (core/clock.py
            # execute_schedule): dtbc zeroes at every external interval seam
            # including t=0, prepare_step applies WRF's post-increment
            # ``grid%dtbc = grid%dtbc + grid%dt`` before the solve, and the
            # calendar advances after it.
            if clock.lbc_reset_due():
                clock.mark_force()
            if history is not None:
                history.poll()
            clock.prepare_step()
            output_due = step_index % output_steps == 0 or step_index == steps
            refl_due = reflectivity_due(cfg, output_due, step_index % output_steps == 0)
            put_reflectivity_back = reflectivity_beside(child, refl_due)
            step_started = time.perf_counter()
            if boundary_upload is not None:
                boundary_upload.enter(child, clock.elapsed_seconds)
            if strips is not None and live is not None:
                strips.begin_step(clock, child, stepper)
            if child_files is not None:
                child_files.begin_step()
            with (card_budget(pool_options.vram_budget_bytes), radiation_scope(child),
                  nullcontext() if lead is None else lead.step()):
                if streaming.is_streaming(stepper):
                    stepper(child, cfg, refl_10cm_due=refl_due,
                            _defer_ephemeral_outputs=(not output_due
                                                      # A failed health check surveys the store.
                                                      and not health_due and live is None
                                                      and step_index not in checkpoint_due
                                                      and strips is None and child_files is None
                                                      and step_index < steps))
                else:
                    stepper(child, cfg, refl_10cm_due=refl_due)
            if lead is not None:
                lead.finish(output_due or step_index == first_step or step_index % health_steps == 0
                            or step_index in checkpoint_due)
            elif not (streaming.is_streaming(stepper)
                    and getattr(getattr(stepper, "_run", None), "deferred_seam", False)
                    and boundary_upload is None
                    and step_index < steps):
                cp.cuda.runtime.deviceSynchronize()
            if child_files is not None:
                child_files.end_step()
            if boundary_upload is not None:
                boundary_upload.schedule()
            step_seconds.append(time.perf_counter() - step_started)
            clock.advance()
            if (clock.step_count == begun + 1 and step_index < steps and not detached
                    and not devices.enabled and strip is None and geography is not None):
                moving_analysis.begin(
                    contract, placement, cfg, preprocess_backend, edge,
                    streaming_decision.resident_bytes if streaming_decision.stream
                    else pricing.peak_envelope_bytes,
                    clock_origin=clock_origin, card_free=pricing.machine_free_bytes)
            moving_analysis.service()
            set_model_seconds(child, clock.elapsed_seconds, stepper)
            if strips is not None:
                if live is None:
                    strips.capture(step_index, child, stepper)
                else:
                    strips.end_step(clock, child, stepper)
            if health_due or step_index == steps:
                child_health = _read_child_health(child_stability, child, cfg)
                health_fields = child_health_log_fields(child_health)
                # Both readings in the carrying shape the health decoder
                # produced them in, state words included, and WHERE the |w|
                # maximum was: the row goes into the capsule and from there
                # into report.json, a number that went is null with its state
                # beside it, and the last measured maximum's place is the one
                # location the capsule can offer as near an origin.
                health_row = child_health_trend_row(
                    step=told.step(step_index), model_seconds=told.seconds(clock),
                    record=child_health, cfg=cfg)
                trend.append(health_row)
                del trend[:-(trend_depth + 1)]
                memory = _memory_snapshot(cp)
                child_pool_reserved_peak = max(
                    child_pool_reserved_peak, memory["pool_reserved_bytes"])
                say = _say_now if segment_before is None else segment_before.say
                say(_log, "child_step", step=told.step(step_index), total_steps=told.step(steps),
                    elapsed_seconds=told.seconds(clock),
                    **health_fields,
                    **({} if live is None else {"time_step_seconds": clock.step_ticks / clock.tick_den}),
                    w_max_cell=health_row["w_max_cell"],
                    w_max_edge=health_row["w_max_edge"],
                    boundary_device_reload_count=released_uploads + lateral_boundary_reload_count(child),
                    memory=memory,
                    wall_seconds=time.perf_counter() - started)
                sample = dict(domain=int(cfg.grid_id),
                              model_seconds=told.seconds(clock),
                              run_seconds=segment_seconds,
                              outer_step=told.step(step_index), total_steps=told.step(steps),
                              **told.nest(clock),
                              wall_seconds=time.perf_counter() - started,
                              # The reader that offers "downscale from this
                              # run" takes its checkpoint directory from here,
                              # as it does for every other route.
                              **({"last_checkpoint": str(checkpoints.last)}
                                 if checkpoints.last is not None else {}))
                progress._note_progress(sample)     # a stop names this step, said already or not
                say(progress.emit, "model_progress", **sample)
                if child_health["nan"]:
                    # WHICH field, WHERE, and the climb that got there -- the
                    # survey taken once, here, on the way out.  A streamed
                    # child's forecast lives in the pinned host store and this
                    # DomainState is the snapshot that filled it, so the
                    # refresh comes first for exactly the reason the history
                    # writer does it: without it the survey would read the
                    # initial condition and report a perfectly finite field
                    # over a run that had just gone non-finite.
                    survey = (_survey_nonfinite_store(stepper) if given_back else
                              _survey_nonfinite_child(streaming, stepper, child))
                    raise OfflineChildNonFinite(describe_nonfinite_child(
                        step=told.step(step_index), total_steps=told.step(steps),
                        model_seconds=told.seconds(clock),
                        run_seconds=segment_seconds,
                        cadence_seconds=(None if health_steps is None
                                         else health_steps * count_seconds),
                        trend=trend, survey=survey,
                        regime=les_child_regime(
                            cfg,
                            inherits_parent_levels=child_inherits_parent_levels(
                                cfg,
                                child_levels_spec=getattr(
                                    args, "child_levels", None),
                                parent_levels=parent_levels),
                            parent_levels=parent_levels),
                        render_command=(
                            None if progress.render_plan is None
                            else _render_command_text(progress.render_plan))))
            if step_index == steps:
                files_beside = (
                    closing is not None and history is not None and not detached
                    and not devices.enabled and strip is None and strips is None
                    and progress.render_plan is None
                    and child_restart is None and closing.admits(cfg))
                if not files_beside:
                    _start_final_receipts(parent_file_receipts, surface_file_receipts, output_paths)
            store_checkpoint = False
            if (output_due or step_index in checkpoint_due
                    or segment_before is not None and segment_before.finished):
                settle_before()     # into the record as soon as its files are done
            if output_due:
                store_checkpoint = emit_output()
                if put_reflectivity_back is not None:
                    put_reflectivity_back()
            if step_index in checkpoint_due:
                # The final step is always due, so the run's last checkpoint
                # is the instant-named set the next downscale discovers.  The
                # refresh inside emit_checkpoint is what keeps a streamed
                # child's checkpoint from being the analysis under a later
                # clock, stated there rather than inferred from the output
                # cadence happening to coincide.
                if strips is not None:
                    strips.flush()
                # Checkpoint steps read their flags in the sweep. Freeze
                # the post-reset store here, before the next sweep. An
                # owned checkpoint fences its own history on the worker.
                if history is not None and not store_checkpoint:
                    if moving_download and step_index == steps:
                        # Only independent storage may race the final frame.
                        if not parallel_final or history.checkpoint_buffer() is None:
                            parallel_final = False
                            history.finish_downloads()
                    elif step_index == steps or history.checkpoint_buffer() is None:
                        history.wait()
                emit_checkpoint()
    except Exception as failure:
        if lead is None:
            raise
        # A scheme that refused its columns a step ago left a broken state, and this may be what refused that state next.
        from gpuwm.core.health_ledger import first_cause
        named = first_cause(failure, (lead.ledger,))
        if named is failure:
            raise
        raise named from named.__cause__ or failure
    finally:
        # A signal, writer failure, clock error or allocation refusal may
        # arrive before the next sweep even starts. An older refusal wins.
        if flags_run is not None:
            flags_run._defer_check = False
            flags_run._child_step = None
            flags_run.finish_pending_checks()
        if child_files is not None:
            child_files.close()
    if live is not None:
        # From here on the child is the one its file describes, whatever its last step was.
        live.close()
        cfg = configured
    if not files_beside:
        checkpoints.wait()
    sample = np.asarray(step_seconds, dtype=np.float64)
    warm = sample[1:] if sample.size > 1 else sample
    if strips is not None:
        strips.close()
    if strip is not None:
        boundaries.intervals.close()
        if strip.header.get("live"):
            strip.verify_records()
    # The entries that wait for the files are None until finish_files below.
    report = {
        **regional_speed.report_fields(),
        "result": "PASS" if not child_health["nan"] else "FAIL",
        "pipeline": CHILD_REPORT_PIPELINE,
        "online_parent_present_during_child": False,
        "parent_frames": [str(frame.path) for frame in contract.frames],
        "parent_frame_receipts": parent_file_receipts,
        "parent_geometry_sha256": contract.geometry_sha256,
        **({} if contract.nest_ground is None else {"parent_nest_ground": contract.nest_ground.receipt()}),
        "parent_physics_binding": dict(binding.receipt()),
        "child_config": str(args.child_config.resolve()),
        "child_config_sha256": _sha256(args.child_config.resolve()),
        # The file hash AND the ladder actually integrated, side by side:
        # `--child-levels` can replace the supplied file's eta_levels, so
        # the hash alone no longer answers "which grid was this run on?".
        "child_levels_override": (
            None if getattr(args, "child_levels", None) is None
            else str(args.child_levels)),
        "lateral_boundary_hydrometeors": edge_report,
        **({"parent_strip": strip.receipt()} if strip is not None else {}),
        "effective_nz": int(cfg.nz),
        "effective_eta_levels": (
            None if cfg.eta_levels is None
            else [float(value) for value in cfg.eta_levels]),
        "target_mp_physics": int(cfg.mp_physics),
        # The acoustic rule read off the child's own ground (A181): the
        # epssm and substep count it ran, and why, as the prepared doors
        # record theirs.
        "acoustic_substeps": acoustic_receipt([acoustic]),
        **({"terrain_clock": clock_receipt(ground_clock)} if ground_clock else {}),
        "placement": {
            "parent_grid_ratio": placement.parent_grid_ratio,
            "i_parent_start": placement.i_parent_start,
            "j_parent_start": placement.j_parent_start,
            "child_nx": placement.child_nx,
            "child_ny": placement.child_ny,
        },
        "preprocess_backend": preprocess_backend,
        "preprocess_backend_selection": preprocess_selection,
        # Which cadence flag the invoker gave (audit finding 5): True
        # means the ceiling was the archive's own cadence, accepted via
        # --accept-parent-cadence; False means an explicit
        # --max-boundary-interval-seconds.  The effective interval the
        # child was forced at is boundary_clock.lbc_interval_seconds.
        "boundary_cadence_provenance": {
            "accepted_parent_cadence": bool(
                getattr(args, "accepted_parent_cadence", False)),
            "max_boundary_interval_seconds": float(
                args.max_boundary_interval_seconds),
            "effective_interval_seconds": edge_seconds,
        },
        "boundary_clock": {
            "semantics": "wrf-dtbc-bound",
            "tick_den": int(clock.tick_den),
            "step_ticks": int(clock.spec.step_ticks),
            "lbc_interval_seconds": edge_seconds,
            **({} if seams is None else {"lbc_seam_seconds": list(seams)}),
            "final_ticks": int(clock.ticks) - told.ticks,
        },
        # WHERE THE OZONE CAME FROM, said rather than inferred.  Under
        # o3input = 2 this route evaluates the packaged CAM climatology on
        # the CHILD's own grid (WRF's own answer for a domain configured as
        # a root, which is what an offline child is), so a reader never has
        # to work out from parent_id whether a parent field was involved.
        # None means the child's radiation carries no ozone routing.
        "child_ozone_routing": ozone_routing,
        # A segment of a moving step-down: the earlier child it continued
        # and what was carried.  None for a cold start.
        "warm_start": _jsonable(warm_receipt),
        "child_surface_source": (
            None if surface is None else dict(surface.receipt)),
        # WHICH TERRAIN the child ran on: its own static geography (the
        # default) or its parent's, with the static build and the blend
        # and rebalance receipts when it was its own.
        "child_terrain": {
            "policy": dict(static_policy.receipt()),
            "geography": (None if geography is None
                          else _jsonable(dict(geography.receipt))),
            "initial": _jsonable(initial.receipt.get("terrain")),
        },
        "child_surface_file_receipts": surface_file_receipts,
        **({"child_noah_mosaic": mosaic_receipt} if mosaic_receipt else {}),
        # The online nest edge's own contract receipt for a child of a
        # different scheme (species actions, closure constants, source and
        # target identity), plus where this lane ran it; None when the
        # child inherited its parent's scheme.
        "microphysics_conversion": _jsonable(conversion),
        "boundary_conversion_frames": (
            0 if conversion is None else strip.count + 1 if strip is not None else sum(
                1 for receipt in prepared.frame_receipts
                if receipt.get("conversion") is not None)),
        "preparation_seconds": prepared.preparation_seconds,
        # ``{}`` for a child that configures no [tiles], which is what keeps
        # every report written before this seam existed byte-identical.  A
        # configured child gets the per-grid verdict, and ``streamed_any``
        # is the field to assert on: a mode='auto' child that declined and
        # an unconfigured one are otherwise indistinguishable.
        "tiles": streaming_report,
        # The decision the run was integrated with, and what it was judged
        # on: the same block the plan review wrote, so a reader can hold
        # the two documents side by side and find one answer.
        "streaming": pricing.plan_entry(),
        "streamed_carriers_refreshed": carriers_refreshed,
        # The checkpoints this run leaves on disk, written on the child's
        # own restart_interval_s under the instant naming the next
        # downscale discovers; the last one is the run's end state.  How
        # many it wrote and how many it keeps are beside them, and the
        # disk block is the projection the run was admitted on.
        "restart_interval_s": float(cfg.restart_interval_s),
        "checkpoints": None,
        "checkpoints_written": None,
        "keep_checkpoints": int(keep_checkpoints or 0),
        "disk": disk,
        "boundary_intervals": len(prepared.boundaries.intervals),
        "boundary_device_resident_bytes": boundary_bytes,
        "boundary_device_reload_count": released_uploads + lateral_boundary_reload_count(child),
        "child_steps": told.step(steps),
        # The child's own clock, read back: any difference from the loop's shows.
        "child_simulated_seconds": told.seconds(clock) + (float(
            stepper.elapsed_seconds if given_back else child.elapsed_seconds) - float(clock.elapsed_seconds)),
        "child_step_warm_mean_seconds": float(warm.mean()),
        "child_memory_initial": child_memory_initial,
        "child_pool_reserved_peak_bytes": child_pool_reserved_peak,
        "child_health": child_health,
        "outputs": None,
        "output_receipts": None,
        "final_restart": None,
        "final_restart_sha256": None,
        "final_restart_receipt": None,
        "wall_seconds": None,
    }
    # THE AEROSOL SOURCE, on the one route that cannot name a dataset.
    # This child is not a real-data initialization: every transported
    # aerosol scalar (QNWFA/QNIFA) and both surface emission fields
    # (QNWFA2D/QNIFA2D) are interpolated out of the archived PARENT
    # history frame, so this run never resolves a climatology and has no
    # ``RealInitResult.aerosol_initialization`` to publish.  Saying
    # nothing would leave an mp=28 child's report looking exactly like a
    # wsm6 child's; saying "no dataset" would be a claim this process
    # cannot make.  So it reports the third state -- applicable, not
    # recorded here -- and names the report that does hold the answer.
    report.update(aerosol_source_report_entry(
        {}, mp_physics=cfg.mp_physics,
        when_unrecorded=(
            "this child's aerosol state is INHERITED, not initialized: "
            "QNWFA/QNIFA and the QNWFA2D/QNIFA2D surface emission fields "
            "are interpolated from the archived parent history frames "
            "listed under parent_frames, and this process runs no aerosol "
            "dataset resolution of its own. Which source filled the "
            "parent's fields -- WRF's monthly WIF climatology or "
            "thompson_init's synthetic profile -- is recorded in the "
            "PARENT run's report, and is the answer for this child too")))
    if child_restart is not None:
        # Only a continued child carries this block, so the report of a
        # child run from its start is the document it always was.
        report["restart"] = dict(
            child_restart.receipt(),
            frames_kept=[str(path) for path in restart_frames])
    if lake_receipt is not None:
        report["lake_initialization"] = dict(lake_receipt)

    def finish_files():
        # Files only: nothing in here may name the child, its stepper or its
        # driver, which leave the card while a thread runs this.
        if files_beside:
            history.finish()
            _start_final_receipts(parent_file_receipts, surface_file_receipts, output_paths)
        checkpoints.wait()
        restart = checkpoints.last
        if files_beside:
            # The successor started from the arrays this file was written
            # from. Read it back as that restore did.
            from gpuwm.supervisor import validate_manifest_checkpoint
            validate_manifest_checkpoint(restart)
        _verify_file_receipts(
            parent_file_receipts, label="parent history input")
        _verify_file_receipts(
            surface_file_receipts, label="child surface source")
        # All files have landed. Both restart fields describe the same bytes.
        files = _file_receipts([*output_paths, restart], final=True)
        final_receipt = files.pop()
        report.update({
            "checkpoints": [str(path) for path in checkpoints.on_disk()],
            "checkpoints_written": len(checkpoints.written),
            "outputs": [str(path) for path in output_paths],
            "output_receipts": files,
            "final_restart": str(restart),
            "final_restart_sha256": final_receipt["sha256"],
            "final_restart_receipt": final_receipt,
            "wall_seconds": time.perf_counter() - started,
        })
        _publish_report(report, outdir)
        _log("complete", **report)
        return report

    if not files_beside:
        report = finish_files()
        if turn is not None:
            turn.save(child, driver, stepper, cfg, clock_origin, steps, clock, checkpoints.last,
                      None if warm_receipt is None else warm_receipt.get("physics_epoch_seconds"),
                      streaming_decision.resident_bytes or 0, card.profile)
        return report
    from gpuwm.io.restart import restart_filename
    checkpoints.release_child()
    history.leave_the_card()
    closing.take(
        finish_files, report=report, checkpoint=outdir / restart_filename(
            initial.valid_time + timedelta(seconds=float(clock.elapsed_seconds)),
            domain=f"d{int(cfg.grid_id):02d}"))
    return report


def _parser() -> argparse.ArgumentParser:
    from gpuwm.resume import checkpoint_sets_argument

    parser = argparse.ArgumentParser(description=__doc__)
    from gpuwm.offline_edge import add_transport_argument
    add_transport_argument(parser)
    parser.add_argument("--parent-history", type=Path, nargs="+", required=True)
    evidence = parser.add_mutually_exclusive_group(required=True)
    evidence.add_argument("--parent-restart", type=Path)
    evidence.add_argument("--parent-namelist", type=Path)
    parser.add_argument("--parent-domain-id", type=int, default=1)
    parser.add_argument("--child-config", type=Path, required=True)
    parser.add_argument("--parent-grid-ratio", type=int, required=True)
    parser.add_argument("--i-parent-start", type=int, required=True)
    parser.add_argument("--j-parent-start", type=int, required=True)
    parser.add_argument("--max-boundary-interval-seconds", type=float,
                        required=True)
    parser.add_argument("--accepted-parent-cadence", action="store_true",
                        help="provenance marker: the ceiling above was "
                             "taken from the parent archive's own cadence "
                             "(gpuwm downscale --accept-parent-cadence) "
                             "rather than chosen explicitly; recorded in "
                             "report.json")
    parser.add_argument("--child-surface-from", type=Path, default=None,
                        help="child-grid wrfinput/history file supplying "
                             "land identity and soil warm-start state "
                             "(required for surface-physics children)")
    parser.add_argument("--preprocess-backend", choices=("cuda", "cpu", "auto"),
                        default="auto")
    parser.add_argument("--parent-pressure", action="store_const",
                        const="parent", default=None, dest="child_pressure",
                        help="retain the parent's storm pressure on the child's "
                             "own terrain. This is the default for fixed moist "
                             "children at 1 km or finer in fast mode.")
    parser.add_argument("--all-water-pressure", action="store_const",
                        const="all-water", default=None, dest="child_pressure",
                        help="weigh rain, ice and cloud beside dry air and "
                             "vapour in the child's balanced columns")
    parser.add_argument("--parent-terrain", action="store_const",
                        const="parent", default=None, dest="child_terrain",
                        help="run the child on its parent's interpolated "
                             "terrain, land use and soil instead of its own "
                             "static geography (the default)")
    parser.add_argument("--geog-root", type=Path, default=None,
                        help="the WPS_GEOG tree the child's own static "
                             "geography is built from (default: the child "
                             "config's [static] geog_root, else the staged "
                             "tree, and the tiles it lacks are fetched)")
    parser.add_argument("--highres-cache", type=Path, default=None,
                        help="the folder the child's high-resolution terrain "
                             "tiles and land-cover rasters are read from and "
                             "cached in (default: the child config's "
                             "[static.highres] cache_root, else the engine's "
                             "per-user cache)")
    parser.add_argument("--health-interval-seconds", type=float, default=60.0)
    parser.add_argument("--render-products", default=None, metavar="LIST",
                        dest="render_products",
                        help="which products this child's frames are drawn "
                             "into <outdir>/png: a comma-separated list of "
                             "catalog slugs, 'all', or 'none'.  Absent draws "
                             "nothing, because this runner is the engine "
                             "door; `gpuwm downscale` is the door that "
                             "defaults to drawing")
    parser.add_argument("--keep-checkpoints", type=checkpoint_sets_argument,
                        default=None, dest="keep_checkpoints", metavar="N",
                        help="how many complete checkpoint sets the child "
                             "keeps in --outdir (default 1, the newest, "
                             "which a downscale from this child binds to); "
                             "0 keeps every set")
    parser.add_argument("--no-memory-gate", action="store_true",
                        dest="no_memory_gate",
                        help="run a child whose priced peak envelope exceeds "
                             "this card's free memory anyway: the envelope "
                             "is an upper bound and the card's own "
                             "allocation then decides; a child state too big "
                             "to build at all is still refused")
    parser.add_argument("--warm-from", type=Path, default=None,
                        dest="warm_from", metavar="CHECKPOINT",
                        help="carry this earlier child's state onto the "
                             "ground it shares with this one "
                             "(gpuwm.offline_child_warm); needs --warm-shift")
    parser.add_argument("--warm-shift", default=None, dest="warm_shift",
                        metavar="DI,DJ",
                        help="this child's placement minus the earlier "
                             "one's, in child cells")
    parser.add_argument("--warm-strip", type=Path, default=None,
                        dest="warm_strip", metavar="NPZ",
                        help="accumulated precipitation for the freshly "
                             "covered strip, per slot")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--restart", default=None, metavar="CHECKPOINT|latest",
                        help="continue the stopped child in --outdir from "
                             "its own checkpoint (a gpuwmrst_d0N_*.npz it "
                             "wrote there, or 'latest' for the newest that "
                             "reads whole) instead of starting a new child; "
                             "every other flag must be the stopped run's")
    return parser


def warm_start_argument(warm_from, warm_shift, warm_strip=None):
    """The runner's ``warm_start`` entry from the three flags, or None."""
    if warm_from is None and warm_shift is None:
        if warm_strip is not None:
            raise OfflineChildContractError(
                "--warm-strip belongs to a warm start: pass --warm-from and "
                "--warm-shift with it")
        return None
    if warm_from is None or warm_shift is None:
        raise OfflineChildContractError(
            "a warm start needs both --warm-from CHECKPOINT and --warm-shift "
            "DI,DJ (the move in child cells)")
    from gpuwm.offline_child_warm import parse_warm_shift

    try:
        shift = parse_warm_shift(warm_shift)
    except ValueError as error:
        raise OfflineChildContractError(str(error)) from None
    return {"checkpoint": Path(warm_from), "shift": shift,
            "strip": None if warm_strip is None else Path(warm_strip)}


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments == ["--show-capabilities"]:
        print(json.dumps(_CAPABILITIES, sort_keys=True))
        return 0
    args = _parser().parse_args(arguments)
    args.warm_start = warm_start_argument(
        args.warm_from, args.warm_shift, args.warm_strip)
    from gpuwm.core.resident_admission import memory_gate_override

    try:
        with memory_gate_override(args.no_memory_gate):
            report = run(args)
    except KeyboardInterrupt:
        # The contract `gpuwm.cli.main` keeps for every subcommand: one
        # line and exit 130, not a traceback.  The stop itself is already
        # written into the run's own records.
        print("gpuwm.offline_child_run: stopped by request (SIGINT); the "
              "run folder records the stop.", file=sys.stderr)
        return 130
    return 0 if report["result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
