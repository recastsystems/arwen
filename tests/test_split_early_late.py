"""Processor checks for the split RK and post-step copy schedules."""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from threading import Barrier, local
from types import SimpleNamespace as NS

import numpy as np
import pytest

import tilestream
from tilestream import stage_exchange as stage

ROOT = Path(__file__).resolve().parents[1]
DRY = "u v w php thp".split()
WATER = "qv qc qr qi qs qg".split()
LATE = {8: ["nr", "ni"], 18: "qndrop qnr qni qns qng qnh qnn qvolg qvolh".split()}


def keys(names):
    return {"state/" + n for n in names}


@pytest.mark.parametrize("mp", [8, 18])
@pytest.mark.parametrize("mudf", [False, True])
def test_inventory(mp, mudf, monkeypatch):
    water = WATER + (["qh"] if mp == 18 else [])
    scalars = water + LATE[mp] + ["qke_adv", "tracer"]
    monkeypatch.setitem(sys.modules, "gpuwm.core.moist", NS(moist_species=lambda s: scalars))
    scratch = {"acoustic_mudf": object()} if mudf else {}
    tile = NS(**dict.fromkeys(DRY + ["mup"] + scalars, object()), _scratch=scratch)
    arrays = stage.stage_arrays(tile)
    dry, mass, late = stage.stage_groups(NS(mp_physics=mp), arrays)
    assert dry == keys(DRY)
    assert late == keys(LATE[mp])
    assert mass == keys(water + ["mup", "qke_adv", "tracer"]) | {
        "scratch/" + n for n in scratch}
    assert dry | mass | late == set(arrays)
    assert len(dry) + len(mass) + len(late) == len(arrays)
    assert not stage.stage_groups(NS(mp_physics=28), arrays)[2]


@pytest.mark.parametrize("reason", [
    "strict", "hosts", "sequential", "tke", "rk2", "open_x", "open_y", "dfi_opt",
    "ifire", "chem_sets", "polar", "_dfi_diagnostics", "chem",
])
def test_whole_packets(reason):
    run = NS(cfg=NS(specified=True), tiles=[NS(qv=1), NS(qv=1)])
    if reason == "hosts":
        run.hosts = (0, 1)
    elif reason == "sequential":
        run.step_mode = reason
    elif reason in ("tke", "chem", "_dfi_diagnostics"):
        setattr(run.tiles[1], reason, object())
    elif reason == "rk2":
        run.cfg.rk_ord = 2
    elif reason != "strict":
        setattr(run.cfg, reason, 1)
    assert not stage.can_group(run, strict=reason == "strict")
    assert not stage.can_send_early(run, strict=reason == "strict")


@pytest.mark.parametrize("reason", [
    "periodic", "post_step_hook", "obs_nudge_opt", "madwrf_opt", "traj_opt", "dm_has_traj",
    "_ensemble_stochastic_lease", "_iau_sweep_lease", "_ensemble_stochastic",
    "_iau_forcing", "_iau_after_step", "radar_tten_forcing", "_surface_fdda_owner", "_fddaobs_graph",
    "_spectral_nudging_graph", "_spectral_nudging_owner", "_trajectory", "fire",
])
def test_early_requires_a_final_field(reason):
    run = NS(cfg=NS(nested=True), tiles=[NS(qv=1), NS(qv=1)])
    assert stage.can_send_early(run, strict=False)
    if reason == "periodic":
        run.cfg.nested = False
    elif reason == "post_step_hook" or reason.endswith("_lease"):
        setattr(run, reason, object())
    elif reason == "fire":
        run.tiles[1].physics = NS(fire=object())
    elif reason.startswith("_") or reason == "radar_tten_forcing":
        setattr(run.tiles[1], reason, object())
    else:
        setattr(run.cfg, reason, 1)
    assert not stage.can_send_early(run, strict=False)


def test_dycore_hook_order_and_plain_callback():
    # Run the actual scalar dispatch without importing device dependencies.
    tree = ast.parse((ROOT / "gpuwm/core/dycore.py").read_text(encoding="utf8"))
    defs = {n.name: n for n in tree.body if hasattr(n, "name")}
    helper = [defs[n] for n in ("stage_boundaries", "_stage_boundary",
                                "_stage_exchange_after", "_seam_hook")]
    scope = dict(_STAGE_BOUNDARY=local(), state=object(), stages=range(3))
    exec(compile(ast.Module(helper, []), "dycore.py", "exec"), scope)
    loop, = [n for n in ast.walk(defs["step"]) if isinstance(n, ast.For)
             and "enumerate(stages)" == ast.unparse(n.iter)]
    dispatch, = [n for n in ast.walk(loop) if isinstance(n, ast.If)
                 and ast.unparse(n.test).startswith("moist or ")]
    check, transport = dispatch.body
    assert ast.unparse(transport.value.func) == "advance_scalars_stage"
    assert next(n for n in loop.body if "small_step_finishes[istage]()" in ast.unparse(n)
                ).end_lineno < check.lineno
    assert "_stage_boundary(state, istage)" in ast.unparse(loop.body[-1])
    epilogue = ast.unparse(defs["_step_epilogue"])
    assert (epilogue.index("apply_state_boundary_values(") < epilogue.index("set_w_surface(")
            < epilogue.index("_seam_hook('winds_ready'") < epilogue.index("update_diagnostics(")
            < epilogue.index("apply_microphysics("))
    calls = []

    def hook(state, i):
        calls.append(("boundary", i))

    hook.exchanges_after = lambda i: i == 1
    hook.dry_ready = lambda state, i: calls.append(("dry", i))
    hook.before_final_scalars = lambda state: calls.append(("late", 2))
    with scope["stage_boundaries"](hook):
        for i in range(3):
            scope["istage"] = i
            exec(compile(ast.Module([check], []), "dycore.py", "exec"), scope)
            calls.append(("transport", i))
            if i < 2:
                scope["_stage_boundary"](scope["state"], i)
    assert calls == [("transport", 0), ("boundary", 0), ("dry", 1), ("transport", 1),
                     ("boundary", 1), ("late", 2), ("transport", 2)]
    for plain in (None, lambda s, i: None):
        with scope["stage_boundaries"](plain):
            for name in ("dry_ready", "before_final_scalars", "winds_ready"):
                scope["_seam_hook"](name, scope["state"])


class Event:
    def __init__(self, **kwargs):
        self.history = None

    def record(self, stream):
        self.mark = object()
        stream.history.add(self.mark)
        self.history = stream.history.copy()


class Stream:
    def __init__(self):
        self.ptr = self
        self.history = set()
        self.log = []

    def wait_event(self, event):
        assert event.history is not None, "wait before record"
        self.history.update(event.history)


def tile_spec(**kw):
    t = NS(**kw)
    t.halo_left, t.halo_south = t.i0 - t.ci0, t.j0 - t.cj0
    t.halo_right, t.halo_north = t.ci0 + t.cnx - t.i1, t.cj0 + t.cny - t.j1
    t.interior_nx, t.interior_ny = t.tile_nx, t.tile_ny
    return t


@pytest.fixture
def engine(monkeypatch):
    # Only omitted imports and device operations are stand-ins. Use the real
    # seam geometry, split buffer views, tables, schedules and rank hooks.
    def load(name):
        spec = spec_from_file_location("tilestream." + name, ROOT / "tilestream" / (name + ".py"))
        mod = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, mod)
        monkeypatch.setattr(tilestream, name, mod, raising=False)
        spec.loader.exec_module(mod)
        return mod

    def classify(shape, nz, ny, nx, **kw):
        return "u" if shape[-1] > nx else "v" if shape[-2] > ny else "mass"

    variants = {"mass": (0, 0), "u": (0, 1), "v": (1, 0)}
    deps = dict(driver=NS(TiledRunError=RuntimeError), physics_inventory=NS(),
                radiation_halo=NS(), cloud_shadow_gather=NS(),
                spec=NS(TileSpec=tile_spec, VARIANTS=variants, stagger=variants.get),
                gather=NS(classify=classify, pinned_empty=lambda n, d, **kw: np.empty(n, d)))
    for name, mod in deps.items():
        monkeypatch.setattr(tilestream, name, mod, raising=False)
    mg = load("multigpu")
    ranks = load("ranks")
    buffers = {}

    class Array(np.ndarray):
        @property
        def data(self):
            buffers[id(self)] = self
            return NS(ptr=id(self))

    cp = NS(empty=lambda n, dtype: np.empty(n, dtype).view(Array), uint8=np.uint8, int64=np.int64,
            cuda=NS(Device=nullcontext, Event=Event, runtime=NS(deviceSynchronize=lambda: None)))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setitem(sys.modules, "gpuwm", NS(numerics=NS(mode=lambda: "fast", peek=lambda: "fast")))
    monkeypatch.setitem(sys.modules, "gpuwm.core", NS(dycore=NS(WRF_EXACT=False, step=object())))
    monkeypatch.setitem(sys.modules, "gpuwm.core.moist", NS(moist_species=lambda s: s.species))

    def launch(table, live, ptr, stream):
        op = "pack" if table.live_is_source else "unpack"
        if isinstance(table.names[0], int):
            op = "corners"
        stream.log.append((op, set(table.names), stream.history.copy()))
        for i, name in enumerate(table.names):
            shape = (table.rows[i], table.width[i])
            a = np.ndarray(shape, np.uint8, live[name], table.live_off[i], (table.live_pitch[i], 1))
            b = np.ndarray(shape, np.uint8, buffers[ptr], table.buf_off[i], (table.buf_pitch[i], 1))
            if table.live_is_source:
                b[:] = a
            else:
                a[:] = b

    def transfer(ch, stream):
        (ch.recv if ch.host is None else ch.host)[:] = ch.send

    def receive(ch, stream):
        if ch.host is not None:
            ch.recv[:] = ch.host

    monkeypatch.setattr(mg._BandTable, "launch", launch)
    monkeypatch.setattr(mg._SeamChannel, "transfer", transfer)
    monkeypatch.setattr(mg._SeamChannel, "transfer_finish", receive)
    return mg, ranks.RankedRun


def domain(engine, grid, mp):
    mg, cls = engine
    run = cls.__new__(cls)
    run.cfg = NS(mp_physics=mp, specified=True, time_step_sound=4)
    run.devices = list(range(grid[0] * grid[1]))
    run.halo, run.nz = 10, 3
    run.specs = mg.plan_split(111, 67, run.halo, *grid, periodic=False)
    run.seams = mg.seam_plan(run.specs, run.halo)
    run._paths = {(s, d): "host" if s % 2 else "peer" for s in run.devices for d in run.devices}
    run.compute_streams, run.copy_streams, run.unpack_streams = (
        [Stream() for _ in run.devices] for _ in range(3))
    run.tiles, run.arrays = [], []
    species = WATER + LATE[mp] + (["qh"] if mp == 18 else [])
    for t in run.specs:
        tile = NS(species=species, _scratch={"acoustic_mudf": np.zeros((t.cny, t.cnx), "i")})
        for key in DRY + ["mup"] + species:
            shape = (run.nz + (key in ("w", "php")), t.cny + (key == "v"), t.cnx + (key == "u"))
            setattr(tile, key, np.zeros(shape[1:] if key == "mup" else shape, "i"))
        run.tiles.append(tile)
        run.arrays.append(stage.stage_arrays(tile))
    run.exchange_names = list(run.arrays[0])
    run.volatile_inventory = True
    run.refresh_rank = lambda g: run.arrays.__setitem__(g, stage.stage_arrays(run.tiles[g]))
    run._build_channels()
    run._stage = stage.StageExchange(run)
    run._stage._pre, run._stage._post = (Barrier(len(run.devices), timeout=5) for _ in range(2))
    return run


def window(t, field, *, fill=False):
    # Encode every logical coordinate, with a distinct value for each
    # level. Poison every halo, including the extra staggered faces.
    y, x = np.indices(field.shape[-2:])
    expected = (y + t.cj0) * 1000 + x + t.ci0
    if field.ndim == 3:
        expected = expected + np.arange(len(field))[:, None, None] * 100000
    if fill:
        field[:] = expected
        if t.halo_left:
            field[..., :t.halo_left] = -1
        if t.halo_right:
            field[..., t.i1 - t.ci0:] = -1
        if t.halo_south:
            field[..., :t.halo_south, :] = -1
        if t.halo_north:
            field[..., t.j1 - t.cj0:, :] = -1
    else:
        np.testing.assert_array_equal(field, expected)


def parallel(run, work):
    with ThreadPoolExecutor(len(run.devices)) as pool:
        list(pool.map(work, run.devices))


@pytest.mark.parametrize("mp, grid", [(8, (2, 1)), (18, (1, 2)), (8, (2, 2)), (18, (4, 2))])
def test_rk_events_and_rotated_scalars(engine, mp, grid):
    run = domain(engine, grid, mp)
    exchange = run._stage
    for ns in (4, 6):
        run.cfg.time_step_sound = ns
        exchange.reset(strict=False)
        assert exchange.skip_first == (ns == 4)
        for stream in run.copy_streams + run.unpack_streams:
            stream.log.clear()

        def work(rank):
            tile = run.tiles[rank]
            compute = run.compute_streams[rank]
            hook = exchange.for_rank(rank)
            hook(tile, 0)
            for name in DRY:
                window(run.specs[rank], getattr(tile, name), fill=True)
            hook.dry_ready(tile, 1)
            # RK2 transport exposes new scalar arrays and writes the ring.
            for name in tile.species:
                setattr(tile, name, getattr(tile, name).copy())
            for name, a in stage.stage_arrays(tile).items():
                if name not in keys(DRY):
                    window(run.specs[rank], a, fill=True)
            hook(tile, 1)
            for batch in (exchange.dry, exchange.mass):
                assert batch.packed[rank].mark in compute.history
                assert all(e.mark in compute.history for e in batch.unpacked)
            assert exchange.late.packed[rank].mark not in compute.history
            assert all(e.mark not in compute.history for e in exchange.late.unpacked)
            hook.before_final_scalars(tile)
            assert exchange.late.packed[rank].mark in compute.history
            assert all(e.mark in compute.history for e in exchange.late.unpacked)

        parallel(run, work)
        groups = (exchange.dry, exchange.mass, exchange.late)
        assert sum(ch.nbytes for b in groups for ch in b.channels) == exchange.seam_bytes
        for g in run.devices:
            for a in stage.stage_arrays(run.tiles[g]).values():
                window(run.specs[g], a)
            packs = [row for row in run.copy_streams[g].log if row[0] == "pack"]
            count = sum(ch.seam.src_gpu == g for ch in run.channels)
            for i, batch in enumerate(groups):
                rows = packs[-3 * count:][i * count:(i + 1) * count]
                assert len(rows) == count
                for _, names, deps in rows:
                    assert names == stage.stage_groups(run.cfg, run.exchange_names)[i]
                    assert batch.stepped[g].mark in deps
                if len(batch.phases) == 2:
                    assert batch.round_done[0][g].mark in rows[-1][2]
                    assert batch.x_sent[g].mark in batch.round_done[0][g].history
            for i, batch in enumerate(groups):
                rows = run.unpack_streams[g].log[-3 * count:][i * count:(i + 1) * count]
                inbound = [k for phase in batch.phases for k, ch in phase if ch.seam.dst_gpu == g]
                for k, (_, names, deps) in zip(inbound, rows, strict=True):
                    assert names == stage.stage_groups(run.cfg, run.exchange_names)[i]
                    assert batch.arrived[k].mark in deps
                    assert batch.stepped[g].mark in deps
    assert exchange.exchanges == 3 and exchange.exchanges_skipped == 1


@pytest.mark.parametrize("grid", [(1, 1), (1, 2), (2, 1), (2, 2), (4, 2)])
def test_early_two_rounds_and_full_exchange(engine, grid):
    run = domain(engine, grid, 18)
    run.exchange_names.remove("state/mup")
    run._build_channels()
    schedule = run._prepare_exchange({}, None, whole=False, sample=None)
    assert (schedule.early is not None) == bool(run.channels)
    early = schedule.early
    if early is not None:
        assert run._transfers_per_exchange == 2 * run._whole_transfers
        assert sum(ch.nbytes for phase in early.phases + early.remaining
                   for _, ch in phase) == run.seam_bytes == run._seam_bytes
    readers = [Event() for _ in run.devices]

    def epilogue(g):
        tile, t = run.tiles[g], run.specs[g]
        # The inventory still points to the old u until refresh_rank.
        tile.u = tile.u.copy()
        for a in stage.stage_arrays(tile).values():
            window(t, a, fill=True)
        before = tile.u.copy()
        hook = run._stage.for_rank(g)
        if early is not None:
            hook.winds_ready(tile)
            assert not run.unpack_streams[g].log
            assert not any(e.mark in run.compute_streams[g].history
                           for e in early.events["packed"])
            np.testing.assert_array_equal(tile.u, before)
        # A volatile remaining carrier moves during microphysics.
        tile.qv = tile.qv.copy()
        readers[g].record(run.compute_streams[g])

    parallel(run, epilogue)
    for g in reversed(run.devices):
        schedule.rank_ready(g)
    schedule.finish()
    for g in run.devices:
        t = run.specs[g]
        for name in run.exchange_names:
            window(t, run.arrays[g][name])
        if early is None:
            continue
        assert -1 in run.tiles[g].mup
        count = sum(ch.seam.src_gpu == g for ch in run.channels)
        packs = [row for row in run.copy_streams[g].log if row[0] == "pack"]
        assert len(packs) == count * 2
        for _, names, deps in packs[:count]:
            assert names == keys(["u", "v", "w", "php"])
            assert early.events["stepped"][g].mark in deps
            assert readers[g].mark not in deps
        if len(early.phases) == 2:
            assert early.events["round_done"][0][g].mark in packs[count - 1][2]
        for _, names, deps in packs[count:]:
            assert names == set(run.exchange_names) - stage.EARLY
            assert readers[g].mark in deps
        unpacks = run.unpack_streams[g].log
        assert len(unpacks) == count * 2
        for _, names, deps in unpacks[:count]:
            assert names == stage.EARLY
            assert readers[g].mark in deps
            assert early.events["packed"][g].mark in deps
        assert schedule.ev["packed"][g].mark in run.compute_streams[g].history
        assert all(e.mark in run.compute_streams[g].history for e in schedule.ev["unpacked"])

    # A caller outside sweep, e.g. couple_round_trip, must still transfer
    # the four early fields and see fresh bindings in the other carriers.
    for t, tile in zip(run.specs, run.tiles):
        tile.w = tile.w.copy()
        for a in stage.stage_arrays(tile).values():
            window(t, a, fill=True)
    run.exchange_events()
    for t, row in zip(run.specs, run.arrays):
        for name in run.exchange_names:
            window(t, row[name])


def test_step_controls_and_rebuild(engine):
    run = domain(engine, (2, 1), 8)
    assert run._prepare_exchange({}, None, whole=False, sample=None).early is not None
    assert run._prepare_exchange({}, None, whole=True, sample=None) is None
    assert not hasattr(run._stage.for_rank(0), "winds_ready")
    for kwargs, function in (({"acoustic": False}, None), ({}, object())):
        schedule = run._prepare_exchange(kwargs, function, whole=False, sample=None)
        assert schedule.early is None and not run._stage.grouped
    run.exchange_names.remove("state/w")
    run._build_channels()
    schedule = run._prepare_exchange({}, None, whole=False, sample=None)
    assert schedule.early.names == stage.EARLY - {"state/w"}
    run.post_step_hook = object()
    assert run._prepare_exchange({}, None, whole=False, sample=None).early is None
    assert run._transfers_per_exchange == run._whole_transfers


def test_abort_and_rearm(engine):
    run = domain(engine, (2, 1), 8)
    exchange = run._stage
    exchange.reset(strict=False)

    def fail():
        raise RuntimeError("copy failure")

    with pytest.raises(RuntimeError, match="copy failure"):
        parallel(run, lambda rank: exchange._meet(rank, fail))
    assert exchange._pre.broken and exchange._post.broken
    exchange.reset(strict=False)
    parallel(run, lambda rank: exchange._meet(rank, lambda: None))
