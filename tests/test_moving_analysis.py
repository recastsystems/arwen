"""Precomputed inputs are private and conditional on the actual admitted run."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from gpuwm import moving_analysis as analysis, moving_window as window


@dataclass
class Initial:
    receipt: dict


@dataclass
class Tables:
    frame_receipts: tuple


@pytest.mark.parametrize("change", ["none", "ground", "input", "shape", "edge",
                                    "backend", "binding", "timing", "cfg", "clock"])
def test_consume_only_correctly_bound_inputs(tmp_path, change):
    path = tmp_path / "frame"
    path.write_bytes(b"parent")
    frame = SimpleNamespace(path=path, valid_time=1)
    binding = SimpleNamespace(evidence_sha256="a", domain_id=2, mp_physics=18,
                              morr_rimed_ice=None, hail_opt=None,
                              receipt=lambda: {"file": "current"})
    contract = SimpleNamespace(physics_binding=binding, frames=[frame],
                               geometry_sha256="g", interval_seconds=3)
    place = SimpleNamespace(nx=50)
    cfg = SimpleNamespace(nz=40)
    edge = SimpleNamespace(policy="linear")
    ground, backend = object(), "cuda"
    receipt = {"path": "private", "source_physics_binding": {"file": "old"}}
    identity = analysis._identity(contract, repr(place), cfg, backend, None)
    with window.window_scope(True):
        slot = window._current.get()
        slot.ready = (identity, ground, (window._stamp(path),),
                      Initial(receipt), Tables((receipt,)))
        if change == "ground":
            ground = object()
        if change == "input":
            path.rename(tmp_path / "old")
            path.write_bytes(b"change")
        if change == "shape":
            place.nx = 51
        if change == "edge":
            edge.policy = "auto"
        if change == "backend":
            backend = "cpu"
        if change == "binding":
            binding.evidence_sha256 = "b"
        if change == "timing":
            frame.valid_time = 2
        if change == "cfg":
            cfg.nz = 45
        args = (contract, repr(place), cfg, backend, ground, edge, 7 if change == "clock" else None)
        result = analysis.take(*args)
        assert analysis.take(*args) is None
        if change != "none":
            assert result is None
        else:
            state, tables = result
            assert state.receipt == tables.frame_receipts[0]
            assert state.receipt["path"] == str(path.resolve())
            assert state.receipt["source_physics_binding"] == {"file": "current"}


def test_solver_runs_horizontal_requests_outside_steps(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, get_ident

    stop = Event()
    jobs = analysis._DeviceWork(stop, 1024)
    solver = get_ident()
    monkeypatch.setattr(jobs, "_execute", lambda run: run())

    def submit():
        token = analysis._worker.set(SimpleNamespace(stop=stop, jobs=jobs))
        try:
            return analysis.horizontal(get_ident)
        finally:
            analysis._worker.reset(token)

    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(submit)
        try:
            jobs.service(timeout=3)
            assert task.result(timeout=3) == solver
        finally:
            stop.set()
        with pytest.raises(RuntimeError, match="moving child stopped"):
            pool.submit(submit).result(timeout=2)


def test_abandoned_device_work_releases_worker_without_servicing():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    stop = Event()
    jobs = analysis._DeviceWork(stop, 1024)
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(jobs.request, lambda: 9)
        stop.set()
        with pytest.raises(RuntimeError, match="moving child stopped"):
            task.result(timeout=3)


@pytest.mark.parametrize("fails", (False, True))
def test_the_running_child_has_the_card_back_after_every_job(monkeypatch, fails):
    """The extra pool kept its blocks to the segment's end: memory the child was refused later."""
    from threading import Event

    jobs = analysis._DeviceWork(Event(), 1024)
    emptied = []

    def run(function):
        jobs.pool = SimpleNamespace(free_all_blocks=lambda: emptied.append(True))
        return function()
    monkeypatch.setattr(jobs, "_execute", run)
    from concurrent.futures import Future
    for _ in range(2):
        jobs.queue.put((lambda: 1 // 0 if fails else 4, Future()))
        jobs.service()
    assert emptied == [True, True]


def test_output_cadence_is_independent_of_remap_settings():
    @dataclass
    class Grid:
        output_interval_s: int
        nz: int

    binding = SimpleNamespace(evidence_sha256="a", domain_id=2, mp_physics=18,
                              morr_rimed_ice=None, hail_opt=None)
    contract = SimpleNamespace(physics_binding=binding, frames=[],
                               geometry_sha256="g", interval_seconds=300)

    def key(seconds, levels):
        return analysis._identity(contract, None, Grid(seconds, levels), "cuda", None)

    assert key(30, 64) == key(60, 64)
    assert key(60, 63) != key(60, 64)


def _card(monkeypatch, *, free, held):
    import sys
    pool = SimpleNamespace(total_bytes=lambda: held)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        get_default_memory_pool=lambda: pool,
        cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (free, 24)))))


@pytest.mark.parametrize("free, held, levels, starts, card_free", [
    (13, 10, None, True, None),   # the child of 11 is resident: 1 more for it and 1 for others, the whole 9 fits
    (11, 10, 8, True, None),      # without the 1 for others it would have been the whole 9
    (13, 2, 8, True, None),       # it may still take 9: 3 are left, eight levels at a time need 2
    (3, 10, None, False, None),   # one level at a time needs 1 and nothing is left
    (90, 10, None, True, 100),    # a declared card with room to spare
    (90, 10, 8, True, 15),        # a declared card of 15: 5 beside the 10, the same two kept back
    (90, 10, None, False, 12)])   # and one the child fills
def test_the_next_piece_is_prepared_in_the_room_the_running_child_leaves(
        monkeypatch, free, held, levels, starts, card_free):
    from gpuwm import downscale_pricing, offline_child_run
    from gpuwm.core import build_spill, preflight
    from gpuwm.io import history_layout

    began = SimpleNamespace(done=lambda: True)
    monkeypatch.setattr(preflight, "EXTERNAL_MARGIN_BYTES", 1)
    _card(monkeypatch, free=free, held=held)
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 100)
    monkeypatch.setattr(downscale_pricing, "analysis_host_bytes", lambda cfg: 1)
    monkeypatch.setattr(history_layout, "history_frame_bytes", lambda cfg: 1)
    monkeypatch.setattr(offline_child_run, "_interpolation_price",
                        lambda *a, own_terrain, batch_levels=None: SimpleNamespace(
                            need_bytes=100 + (9 if batch_levels is None else 2 if batch_levels > 1 else 1),
                            terms={"cuda_context": 100}))      # held already by the running child
    cfg = SimpleNamespace(mp_physics=18, eta_levels=(1, 0), nx=90, ny=90)
    place = SimpleNamespace(parent_nx=40, parent_ny=40)
    with window.window_scope(True):
        slot = window._current.get()
        slot.build, slot.pending = object(), SimpleNamespace(done=lambda: True)
        slot.staging = SimpleNamespace(name="staged", cleanup=lambda: None)
        slot.executor.shutdown()
        slot.executor = SimpleNamespace(submit=lambda *a: began, shutdown=lambda **k: None)
        analysis.begin(SimpleNamespace(source_mp_physics=18), place, cfg, "cuda",
                       SimpleNamespace(policy="linear"), 11, card_free=card_free)
        assert (slot.analysis is began) is starts
        if starts:
            assert slot.levels == levels and slot.jobs.limit == (9 if levels is None else 2)


def test_batches_shrink_until_they_fit(monkeypatch):
    from gpuwm import offline_child_run
    asked = []

    def price(*a, own_terrain, batch_levels=None):
        asked.append(batch_levels)
        return SimpleNamespace(need_bytes=7 + (100 if batch_levels is None else 10 * batch_levels),
                               terms={"cuda_context": 7})
    monkeypatch.setattr(offline_child_run, "_interpolation_price", price)
    cfg, place = SimpleNamespace(nx=900, ny=900), SimpleNamespace(parent_nx=300, parent_ny=300)
    assert analysis._beside(None, place, cfg, 25) == (20, 2)
    assert asked == [None, 8, 4, 2]
    assert analysis._beside(None, place, cfg, 10) is None


@pytest.mark.parametrize("whole", [False, True])
def test_the_next_segment_counts_from_the_chains_start_only_when_it_goes_on_whole(tmp_path, monkeypatch, whole):
    from gpuwm.core import build_spill
    from gpuwm import downscale_pricing
    from gpuwm.io import history_layout

    seen = []
    monkeypatch.setattr(analysis, "_prepare", lambda *args: seen.append(args[-1]))
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 1 << 40)
    monkeypatch.setattr(downscale_pricing, "analysis_host_bytes", lambda cfg: 1)
    monkeypatch.setattr(history_layout, "history_frame_bytes", lambda cfg: 1)
    segment = SimpleNamespace(frames=[SimpleNamespace(path=tmp_path / "frame")])
    with window.window_scope(True):
        window.cut(lambda *args, **options: {}, segment, tmp_path, None, None, one_ground=whole or None)
        slot = window._current.get()
        slot.pending, slot.build = SimpleNamespace(done=lambda: True), ()
        slot.staging = SimpleNamespace(name=str(tmp_path), cleanup=lambda: None)
        analysis.begin(SimpleNamespace(source_mp_physics=8), None, SimpleNamespace(mp_physics=8, eta_levels=(1, 0)), "cpu",
                       SimpleNamespace(policy="linear"), 1, clock_origin="start")
        slot.analysis.result(timeout=5)
    assert seen == ["start" if whole else None]


@pytest.mark.parametrize("end_seconds", [600, 720])
def test_prepared_whole_move_uses_next_end_but_keeps_guard(tmp_path, monkeypatch, end_seconds):
    from dataclasses import replace
    from datetime import datetime, timedelta
    from threading import Event
    from gpuwm import offline_child

    @dataclass
    class Settings:
        run_seconds: float
        mp_physics: int = 18
        eta_levels: tuple = ()
        spec_bdy_width: int = 5
        spec_zone: int = 1
        relax_zone: int = 4

    @dataclass
    class Place:
        parent_nx: int = 37
        parent_ny: int = 39
        i_parent_start: int = 7
        j_parent_start: int = 7

    origin = datetime(2001, 1, 1)
    end = origin + timedelta(seconds=end_seconds)
    path = tmp_path / "parent"
    path.write_bytes(b"input")
    frame = SimpleNamespace(path=path, valid_time=end)
    segment = SimpleNamespace(frames=[frame], child_i=16, child_j=18, window_i=10,
                              window_j=12, window_nx=37, window_ny=39)
    binding = SimpleNamespace(evidence_sha256="a", domain_id=2, mp_physics=18,
                              morr_rimed_ice=None, hail_opt=None)
    contract = SimpleNamespace(physics_binding=binding, frames=[frame], end_time=end,
                               geometry_sha256="g", interval_seconds=60,
                               max_boundary_interval_seconds=60)
    ground, place, edge = object(), Place(), SimpleNamespace(policy="linear")
    seen = []
    monkeypatch.setattr(offline_child, "validate_parent_history", lambda *a, **kw: contract)

    def state(*a, **kw):
        seen.append(kw["child_cfg"])
        return Initial({})

    def tables(*a, **kw):
        assert kw["clock_origin"] == origin
        seen.append(kw["child_cfg"])
        return Tables(({},))

    monkeypatch.setattr(offline_child, "interpolate_parent_initial_state", state)
    monkeypatch.setattr(offline_child, "build_offline_lateral_boundaries", tables)
    old = Settings(300.)
    expected = replace(old, run_seconds=float(end_seconds))
    cut = (segment, (), (window._stamp(path),))
    with window.window_scope(True):
        slot = window._current.get()
        ready = analysis._build(slot, tmp_path, (cut, (None, ground)), contract,
                                old, "cpu", place, origin)
        assert seen == [expected, expected] and old.run_seconds == 300.
        for requested in [old, replace(expected, run_seconds=end_seconds + 60.), expected]:
            slot.ready = ready
            got = analysis.take(contract, place, requested, "cpu", ground, edge, origin)
            assert (got is not None) == (requested == expected)


@pytest.mark.parametrize("different", ("none", "water", "layers", "terrain", "cut", "clock"))
def test_moving_ruc_surface_must_belong_to_accepted_analysis(tmp_path, different, monkeypatch):
    from gpuwm.offline_child import ChildSurfaceState
    path = tmp_path / "cut"
    path.write_bytes(b"archive")
    binding = SimpleNamespace(evidence_sha256="a", domain_id=2, mp_physics=18,
                              morr_rimed_ice=None, hail_opt=None)
    frame = SimpleNamespace(path=path, valid_time=1)
    contract = SimpleNamespace(physics_binding=binding, frames=[frame],
                               geometry_sha256="g", interval_seconds=3)
    cfg, place, ground = SimpleNamespace(nz=40, sf_surface_physics=3), object(), object()
    identity = analysis._identity(contract, place, cfg, "cuda", 1)
    from gpuwm import offline_child_run, wrf_exact
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    key = 9, offline_child_run.takes_parent_ground(SimpleNamespace(moving_child=True), cfg)
    assert key[1] is True
    soil = ChildSurfaceState(path=tmp_path / "private", fields={"T2": 3},
                             identity={}, receipt={"path": "private", "land": 1})
    with window.window_scope(True):
        slot = window._current.get()
        slot.ready = (identity, ground, (window._stamp(path),),
                      Initial({}), Tables(({},)), (key, soil))
        if different == "cut":
            path.write_bytes(b"replacement")
        wanted = {"water": (9, False), "layers": (4, key[1])}.get(different, key)
        got = analysis.take(contract, place, cfg, "cuda",
                            object() if different == "terrain" else ground,
                            SimpleNamespace(policy="linear"),
                            2 if different == "clock" else 1, surface_for=wanted)
        if different in ("cut", "terrain", "clock"):
            assert got is None
        elif different == "none":
            assert got[2].path == path and got[2].fields == soil.fields
            assert got[2].receipt == {"path": str(path), "land": 1}
            assert soil.receipt["path"] == "private"
        else:
            assert got[2] is None
        assert slot.ready is None


def test_moving_ruc_prepares_the_same_water_fields_as_the_foreground(monkeypatch):
    from gpuwm import config, offline_child, offline_child_geography, offline_child_run, wrf_exact
    from gpuwm.core import build_spill, regional_speed

    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    monkeypatch.setattr(regional_speed, "strict_requested", lambda: False)
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr(config, "soil_layer_count", lambda cfg: 9)
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 4 << 30)
    cfg = SimpleNamespace(sf_surface_physics=3, nx=40, ny=35)
    expected = offline_child_run.parent_ground_water(SimpleNamespace(moving_child=True), cfg)
    assert expected == offline_child.GROUND_WATER_FIELDS
    requested = []

    def prepare(frame, *, ground_water, **kw):
        requested.append(ground_water)
        return tuple(ground_water)

    monkeypatch.setattr(offline_child_geography, "surface_on_child_geography", prepare)
    initial = SimpleNamespace(fields={"HGT": object(), "PSFC": object()})
    prepared = analysis._prepare_surface(None, None, None, cfg, None, initial)
    assert requested == [expected]
    assert prepared == ((9, True), expected)
