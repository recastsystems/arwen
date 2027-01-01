"""Resident native auxinput9 endpoints for PX's independent soil nudging.

Rust reads stored words once. CUDA selects OLD/NEW records on every domain
step; PX performs its native humidity and time interpolation in its column.
The clock is rebuilt from checkpoint elapsed time, independently per member.
On the adaptive time step the host writes each step's start into it instead.
"""
from pathlib import Path
import numpy as np


NAMES = ("t2_ndg_old", "t2_ndg_new", "q2_ndg_old", "q2_ndg_new", "sn_ndg_old", "sn_ndg_new")


class PxRecords:
    """The records of one domain's auxinput9 file that a run asks for, read one at a time."""

    def __init__(self, cfg, path, start_time, run_seconds):
        from gpuwm.file_digest import sha256_file
        from .surface_forecast import _record_offsets
        self.path, self.shape = Path(path), (int(cfg.ny), int(cfg.nx))
        self.sha256 = sha256_file(self.path)
        interval = cfg.sgfdda_interval_m * 60.
        offsets = _record_offsets(path, start_time)
        if (not offsets or offsets[0] != 0 or
                any(abs(b-a-interval)>1.e-6 for a,b in zip(offsets, offsets[1:])) or
                offsets[-1]+interval < run_seconds):
            raise ValueError("PX_ANALYSIS_COVERAGE: native auxinput9 OLD/NEW records must bracket the whole soil-nudging run")
        self.selected = [i for i,t in enumerate(offsets) if t < max(run_seconds, 1.)]
        self.times = [offsets[i] for i in self.selected]

    def planes(self, index):
        """The six planes of one selected record, in the order of ``NAMES``."""
        from .surface_inputs import read_native_surface
        fields = read_native_surface(self.path, record=self.selected[index], surface=False, px=True).fields
        for name in NAMES:
            if fields[name.upper()].shape != self.shape:
                raise ValueError(f"PX native {name} shape differs from its domain")
        return [fields[name.upper()] for name in NAMES]


class PxInputs:
    """The owner of one domain; with ``window``, of one buffer of a domain in tiles, whose record and clock come
    from outside before every step (tilestream.surface_windows)."""

    def __init__(self, state, cfg, path, start_time, run_seconds, *, window=None):
        import cupy as cp
        self.state, self.cfg = state, cfg
        self.part = "px_auxinput9"  # of the domain's receipt
        records = window or PxRecords(cfg, path, start_time, run_seconds)
        self.path, self.sha256 = records.path, records.sha256
        self.live = bool(getattr(cfg, "use_adaptive_time_step", False))
        self.names = NAMES
        count = 1 if window is not None else len(records.times)
        self.records = cp.zeros((count, 6, cfg.ny, cfg.nx), cp.float32)
        for out in range(0 if window is not None else count):
            for n, value in enumerate(records.planes(out)):
                self.records[out,n] = cp.asarray(value)
        self._record_times = records.times
        self.offsets = cp.asarray([0.] if window is not None else self._record_times, dtype=cp.float64)
        self.clock = cp.asarray([state.elapsed_seconds, state.elapsed_seconds], dtype=cp.float64)
        self.current = self.clock[1:]
        source = Path(__file__).with_suffix(".cu").read_text(encoding="utf-8")
        self.module = cp.RawModule(code=source, options=("--std=c++17",))
        self.kernel = self.module.get_function("px_select")
        self.advance = self.module.get_function("px_advance")
        from gpuwm.certify.kernel_manifest import record_module
        record_module("gpuwm.spectral_nudging.px_inputs",source=source,options=("--std=c++17",),module=self.module)
        f = state.physics.fields
        self.args = (self.clock, self.offsets, self.records,
                     *(f[name] for name in self.names), np.int32(count),
                     np.int32(cfg.ny*cfg.nx), np.float64(cfg.dt))
        self.grid = ((cfg.ny*cfg.nx+127)//128,)
        state._px_inputs_owner = self

    def before_step(self, cfg=None):
        # Clock update and copies share one kernel; every block calculates
        # its time from the same pre-step counter. A second kernel advances
        # the counter after every reader, avoiding any inter-block race.
        dt = np.float64(self.cfg.dt)
        if self.live:
            # The adaptive time step: the counter is this step's own start, and
            # the advance its own length (``cfg`` is the step's configuration).
            from .live_clock import on_record, write_clock
            dt = np.float64((cfg or self.cfg).dt)
            now = on_record(float(self.state.elapsed_seconds), self._record_times)
            write_clock(self.clock, (now, now))
        self.kernel(self.grid, (128,), self.args)
        self.advance((1,), (1,), (self.clock, dt))

    def check_at_seam(self):
        if not np.isfinite(self.clock.get()).all():
            raise RuntimeError("PX analysis clock became nonfinite")

    def receipt(self):
        return dict(input=str(self.path), input_sha256=self.sha256,
                    records=len(self.offsets), data_path="Rust stored words; CUDA device clock and record selection")

    def detach(self):
        self.state._px_inputs_owner = None
