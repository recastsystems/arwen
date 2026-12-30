"""Native WRF station output at the committed domain-step boundary.

Only setup metadata and CUDA launch orchestration live here. Rust reads the
station file, rounds placement, formats output and validates durable prefixes;
CUDA samples weather. No weather word returns to the stepping host thread.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes as ct
import hashlib
from pathlib import Path
import sys

import numpy as np

#: ``max_ts_locs`` with no limit set: every station the file lists.
EVERY_STATION = -1

DEFAULTS = {"tslist": "", "ts_buf_size": 200, "max_ts_locs": EVERY_STATION,
            "max_ts_level": 15, "tslist_unstagger_winds": False}


def validate_config(cfg):
    if not isinstance(cfg.tslist, str):
        raise ValueError("tslist must name the WRF station file")
    for name, lower, upper in (("ts_buf_size", 1, None), ("max_ts_locs", EVERY_STATION, None),
                               ("max_ts_level", 1, 999)):
        value = getattr(cfg, name)
        if type(value) is not int or value < lower or (upper is not None and value > upper):
            raise ValueError(f"{name} must be an integer from {lower}" +
                             (f" through {upper}" if upper else ""))
    if type(cfg.tslist_unstagger_winds) is not bool:
        raise ValueError("tslist_unstagger_winds must be boolean")
    if cfg.tslist and cfg.max_ts_locs and cfg.max_ts_level > cfg.nz:
        raise ValueError("max_ts_level exceeds the domain's mass levels; native WRF reads beyond its profile carrier")


def enabled(cfg):
    return bool(cfg.tslist and cfg.max_ts_locs)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _transform(grid, first, second, direction):
    from gpuwm.static import rust_bridge
    library = rust_bridge.load()
    code = library.gpuwm_static_grid_transform(grid._rust_handle(rust_bridge), direction,
        first.ctypes.data_as(ct.POINTER(ct.c_double)),
        second.ctypes.data_as(ct.POINTER(ct.c_double)), first.size)
    if code:
        raise RuntimeError(rust_bridge.last_error(library))


def _names(rows, most=12):
    """Prefix and station name of plan rows, the first ``most`` of them."""
    words = [f"{row[9]} ({row[10].strip()})" if row[10].strip() else row[9] for row in rows]
    return ", ".join(words[:most]) + (
        f" and {len(words) - most} more" if len(words) > most else "")


def skipped_stations(cfg, source, placed):
    """Name every listed station that gets no file, or None when all do.

    WRF drops both kinds without a word: a station past ``max_ts_locs`` and
    one whose nearest cell is off the grid. Files exist only for the rest, so
    a reader who listed twenty stations is told which ones to look for.
    """
    from gpuwm.tslist_bridge import read_stations
    rows = [row.split("\t") for row in source.splitlines()]
    kept = {row.split("\t")[0] for row in placed.splitlines()}
    outside = [row for row in rows if row[0] not in kept]
    beyond = []
    if cfg.max_ts_locs != EVERY_STATION:
        read = {row[0] for row in rows}
        _, everything = read_stations(cfg.tslist, EVERY_STATION, ideal=cfg.map_proj == 0)
        beyond = [row for row in (line.split("\t") for line in everything.splitlines())
                  if row[0] not in read]
    if not outside and not beyond:
        return None
    total = len(rows) + len(beyond)
    words = [f"station time series on domain {cfg.grid_id}: {len(kept)} of "
             f"{total} listed station(s) get files"]
    if outside:
        words.append(f"off this domain: {_names(outside)}")
    if beyond:
        words.append(f"past max_ts_locs = {cfg.max_ts_locs}: {_names(beyond)}; "
                     "leave max_ts_locs out to read them all")
    return ". ".join(words)


def _coordinates(fields, streamed):
    """The input's XLAT and XLONG over the whole grid, or None where the run has none.

    A tiled run's own fields are one window's. Read by the domain's indices they gave the header of a station the
    coordinates of another cell; its geography, or else its store, holds the planes of the whole grid.
    """
    if streamed is None:
        return (fields["tslist_lat"], fields["tslist_lon"]) if "tslist_lat" in fields else None
    geography, store = getattr(streamed, "_geography", None) or {}, getattr(streamed, "store", None) or {}
    for key in sorted(geography):
        if key.endswith("/latitude_deg"):
            return geography[key], geography[key[:-len("latitude_deg")] + "longitude_deg"]
    if "fields/tslist_lat" in store:
        return store["fields/tslist_lat"], store["fields/tslist_lon"]
    return None


def placement(node, streamed=None):
    """One setup readback of selected static header metadata, never per step."""
    import cupy as cp
    from gpuwm.tslist_bridge import read_stations, place_stations
    cfg, state = node.cfg.run, node.state
    geographic, source = read_stations(cfg.tslist, cfg.max_ts_locs, ideal=cfg.map_proj == 0)
    rows = [row.split("\t") for row in source.splitlines()]
    first = np.array([int(row[7], 16) for row in rows], dtype=np.uint32).view(np.float32).astype(np.float64)
    second = np.array([int(row[8], 16) for row in rows], dtype=np.uint32).view(np.float32).astype(np.float64)
    if geographic and cfg.map_proj != 0:
        _transform(node.grid, first, second, 1)
    placed = place_stations(source, first, second, cfg.nx, cfg.ny)
    skipped = skipped_stations(cfg, source, placed)
    if skipped is not None:
        print(f"note: {skipped}", file=sys.stderr, flush=True)
    rows = [row.split("\t") for row in placed.splitlines()]
    ij = np.array([(int(row[1]) - 1, int(row[2]) - 1) for row in rows], dtype=np.int32).reshape(-1, 2)
    if not rows:
        return geographic, placed, ij
    # Use the input's XLAT/XLONG when present. A synthetic grid has no such
    # input, so its authoritative Rust projection generates those coordinates.
    f = state.physics.fields
    x, y = cp.asarray(ij[:, 0]), cp.asarray(ij[:, 1])
    geography = None if streamed is None else streamed._geography
    if geography is not None:
        height = geography["setup/ht"][ij[:, 1], ij[:, 0]]
        if isinstance(height, cp.ndarray):
            height = height.get()
    else:
        height = state.ht[y, x] if isinstance(state.ht, cp.ndarray) else state.ht[ij[:, 1], ij[:, 0]]
        if isinstance(height, cp.ndarray):
            height = height.get()
    coordinates = _coordinates(f, streamed)
    if coordinates is not None:
        lat, lon = coordinates
        lat = lat[y, x].get() if isinstance(lat, cp.ndarray) else lat[ij[:, 1], ij[:, 0]]
        lon = lon[y, x].get() if isinstance(lon, cp.ndarray) else lon[ij[:, 1], ij[:, 0]]
    else:
        lat, lon = ij[:, 0].astype(np.float64) + 1, ij[:, 1].astype(np.float64) + 1
        _transform(node.grid, lat, lon, 0)
    bits = np.column_stack((lat, lon, height)).astype(np.float32).view(np.uint32)
    for row, values in zip(rows, bits, strict=True):
        row[3:6] = [f"{int(value):08x}" for value in values]
    return geographic, "".join("\t".join(row) + "\n" for row in rows), ij


def validate_saved(saved, cfg):
    """Read-only validation before any member of a model restart mutates."""
    from gpuwm.tslist_bridge import validate_files
    if not enabled(cfg):
        if saved is not None:
            raise ValueError("checkpoint has active tslist output but this configuration disabled it")
        return
    if saved is None:
        # Up to 3.1.3 `gpuwm run` of one domain on a fixed step wrote no station files, and its checkpoints were refused
        # here.
        print(f"tslist: d{int(cfg.grid_id):02d}: the checkpoint is of a run that wrote no station files; they begin "
              "at its time", flush=True)
        return
    if (not isinstance(saved, dict) or saved.get("schema") != "gpuwm.tslist/v1"
            or saved.get("station_sha256") != _sha(cfg.tslist)
            or saved.get("levels") != cfg.max_ts_level
            or saved.get("unstagger") != cfg.tslist_unstagger_winds
            or saved.get("domain") != cfg.grid_id):
        raise ValueError("tslist checkpoint station file, levels, wind sampling or domain differs")
    validate_files(saved)


def _lanes_of(run):
    """The cards a tiled run's stations are sampled on, and which of them steps each tile.

    A domain split over cards has a lane for each part, one streamed over cards a lane for each card. A domain
    streamed through one card has one lane without a card of its own: it works on the caller's stream.
    """
    if getattr(run, "ranked", False):
        return list(run.devices), list(range(len(run.specs)))
    cards = getattr(run, "tile_devices", None)
    if cards is None:
        return [None], [0] * len(run.specs)
    lanes = sorted(set(cards.values()))
    return lanes, [lanes.index(cards[index]) for index in range(len(run.specs))]


def _owning_tile(specs, points):
    """The tile that owns the cell of each point ``[i, j, ...]``; redundant halo cells own nothing."""
    found = np.full(len(points), -1, dtype=np.int64)
    for index, spec in enumerate(specs):
        found[(points[:, 0] >= spec.i0) & (points[:, 0] < spec.i1)
              & (points[:, 1] >= spec.j0) & (points[:, 1] < spec.j1)] = index
    if (found < 0).any():
        raise RuntimeError("a tslist station cell belongs to no tile")
    return found


class _Lane:
    """What one card holds of a domain's stations.

    ``part`` samples the stations whose cells the card owns. ``ghosts`` and ``neighbors`` are the wind packets of
    those stations; rows behind them are neighbors that the card owns and a station of another card averages with.
    ``stream`` orders the work after a step; without one it is the caller's.
    """
    def __init__(self, part, card=None, stream=None):
        self.part, self.card, self.stream = part, card, stream
        self.tiles = []

    @contextmanager
    def current(self):
        import cupy as cp
        if self.stream is None:
            yield cp.cuda.get_current_stream()
        else:
            with cp.cuda.Device(self.card), self.stream:
                yield self.stream

    def hold_winds(self, rows, levels):
        import cupy as cp
        from gpuwm.core.kernels import get_kernel
        with self.current():
            self.ghosts, self.neighbors = (cp.empty((rows, 2, levels), dtype=cp.float32) for _ in range(2))
            self.wind_boundary = get_kernel("tslist", "tslist_wind_boundary")
            self.wind_neighbors = get_kernel("tslist", "tslist_wind_neighbors")
            self.wind_finish = get_kernel("tslist", "tslist_wind_finish")
            self.consumed = cp.cuda.Event(disable_timing=True)
            self.consumed.record()


class _WindMove:
    """Wind neighbors that one card owns and a station of another averages with.

    They go by way of pinned host memory. The cards' streams wait for each other; the forecast thread does not.
    """
    def __init__(self, source, target, first, slots, directions):
        import cupy as cp
        self.source, self.target = source, target
        self.block = source.neighbors[first:first + len(slots)]
        self.pinned = cp.cuda.alloc_pinned_memory(self.block.nbytes)
        with source.current():
            self.sent = cp.cuda.Event(disable_timing=True)
        with target.current():
            self.arrived = cp.empty(self.block.shape, dtype=cp.float32)
            self.taken = cp.cuda.Event(disable_timing=True)
            self.rows = cp.asarray(np.arange(len(slots)) * 2 + directions)
            self.slots = cp.asarray(slots * 2 + directions)

    def send(self):
        import cupy as cp
        with self.source.current() as stream:
            stream.wait_event(self.taken)
            cp.cuda.runtime.memcpyAsync(self.pinned.ptr, self.block.data.ptr, self.block.nbytes,
                                        cp.cuda.runtime.memcpyDeviceToHost, stream.ptr)
            self.sent.record(stream)

    def receive(self):
        import cupy as cp
        with self.target.current() as stream:
            stream.wait_event(self.sent)
            cp.cuda.runtime.memcpyAsync(self.arrived.data.ptr, self.pinned.ptr, self.block.nbytes,
                                        cp.cuda.runtime.memcpyHostToDevice, stream.ptr)
            self.taken.record(stream)
            levels = self.block.shape[2]
            self.target.neighbors.reshape(-1, levels)[self.slots] = self.arrived.reshape(-1, levels)[self.rows]


class _HostWinds:
    """Wind neighbors that a card of one machine owns and a station on another machine averages with.

    Every machine of the split makes one, whether or not it has a part in them, because all of them exchange at once.
    ``out`` lists ``(lane, first row, rows)`` of this machine; ``into`` lists ``(machine, its byte offset, lane, slots,
    directions)``. The forecast thread waits for the few levels to arrive, only in a split whose machines meet beside a
    station.
    """
    def __init__(self, session, out, into, levels):
        self.session, self.out, self.into, self.levels = session, out, into, levels

    def exchange(self):
        import cupy as cp
        packets = []
        for lane, first, rows in self.out:
            with lane.current():
                packets.append(cp.asnumpy(lane.neighbors[first:first + rows]).tobytes())
        arrived = self.session.allgather("step", "tslist winds", b"".join(packets))
        for host, offset, lane, slots, directions in self.into:
            block = np.frombuffer(arrived[host][1], dtype=np.float32, offset=offset,
                                  count=len(slots) * 2 * self.levels).reshape(-1, self.levels)
            with lane.current():
                lane.neighbors.reshape(-1, self.levels)[cp.asarray(slots * 2 + directions)] = cp.asarray(
                    block[np.arange(len(slots)) * 2 + directions])


class StationOutput:
    def __init__(self, node, directory, start, streamed=None):
        from gpuwm.tslist_bridge import RustTslistWriter
        from gpuwm.core.tslist_sampler import TslistSampler
        import cupy as cp
        cfg, state = node.cfg.run, node.state
        self.state = state
        self.grid = node.grid
        self.domain = cfg.grid_id
        self.closed = False
        self.streamed = streamed
        saved = state._tslist_resume
        if saved is None:
            geographic, plan, ij = placement(node, streamed)
            directory = str(Path(directory).resolve())
            self.metadata = dict(schema="gpuwm.tslist/v1", directory=directory,
                plan=plan, geographic=geographic, domain=int(cfg.grid_id),
                levels=cfg.max_ts_level, start=start,
                station_sha256=_sha(cfg.tslist), unstagger=cfg.tslist_unstagger_winds)
        else:
            validate_saved(saved, cfg)
            self.metadata = {key: value for key, value in saved.items() if key != "files"}
            plan = saved["plan"]
            geographic = saved["geographic"]
            directory = saved["directory"]
            ij = np.array([(int(p[1]) - 1, int(p[2]) - 1)
                for p in (line.split("\t") for line in plan.splitlines())], dtype=np.int32).reshape(-1, 2)
        self.unstagger = cfg.tslist_unstagger_winds
        from gpuwm.ensemble.runtime_context import current_capture
        capture = current_capture()
        rewind_initial = (saved is None and
                          bool(getattr(capture, "restart_pending", False)))
        writer = RustTslistWriter(directory, plan, geographic=geographic,
            domain=int(cfg.grid_id), levels=cfg.max_ts_level, start=self.metadata["start"],
            saved=None if saved is None else saved["files"], rewind_initial=rewind_initial)
        try:
            if streamed is None:
                surface, moisture = _weather(state)
                self.sampler = TslistSampler(ij=ij, surface=surface, moisture=moisture,
                    u=state.u, v=state.v, w=state.w, phb=state.phb, ph=state.php,
                    theta=state.thp, theta_base=state.thb, pressure=state.p,
                    cosa=state.cosa, sina=state.sina, fnm=state.fnm, fnp=state.fnp,
                    levels=cfg.max_ts_level, buffer_size=cfg.ts_buf_size,
                    unstagger=cfg.tslist_unstagger_winds,
                    theta_m=bool(getattr(cfg, "use_theta_m", 0)), writer=writer,
                    staged_winds=True)
                self.lanes = [_Lane(self.sampler)]
                self._plan_winds(ij, cfg)
                if self.unstagger:
                    self.lanes[0].hold_winds(len(ij), cfg.max_ts_level)
                    self.wind_jobs = cp.asarray(self.wind_plan)
                    self.edge_jobs = cp.asarray(self.wind_plan[self.wind_plan[:, 4] != 0])
            else:
                self._plan_winds(ij, cfg)
                self._bind_tiles(ij, cfg, writer)
        except BaseException:
            if hasattr(self, "sampler"):
                self.sampler.close()
            else:
                writer.close()
            raise

    def prepare(self, clock):
        self.sampler.begin_sample()
        if self.streamed is not None:
            self.hour = _hour(clock)
            self.seen.clear()

    def sample(self, clock):
        # WRF converts elapsed minutes to REAL before dividing by REAL 60.
        if self.streamed is None:
            self.sampler.gather(_hour(clock))
            if self.unstagger:
                self._wind_neighbors(self.lanes[0], self.wind_jobs, self.state)
                self._finish_winds()
            self.sampler.end_sample()
        else:
            if self.seen != set(self.events):
                raise RuntimeError("tslist sweep omitted a station-owning tile")
            for lane in self.lanes:
                with lane.current() as stream:
                    for index in lane.tiles:
                        stream.wait_event(self.events[index])
            if self.unstagger:
                for move in self.moves:
                    move.send()
                for move in self.moves:
                    move.receive()
                if self.host_winds is not None:
                    self.host_winds.exchange()
                self._finish_winds()
            self.sampler.end_sample()

    def _plan_winds(self, ij, cfg):
        """GPU packets are per-step output work, drained before checkpointing.

        No packet is a prognostic carrier: each new step overwrites all jobs
        before finish. A restart reconstructs this bounded workspace and its
        static jobs from the saved plan, just like the output batch slots.
        """
        self.wind_plan = np.empty((0, 5), dtype=np.int32)
        if not self.unstagger:
            return
        jobs = []
        for station, (i, j) in enumerate(ij):
            for direction, (x, y) in enumerate(((i+1, j), (i, j+1))):
                physical = False
                if x == cfg.nx:
                    physical = bool(cfg.open_x or cfg.specified or cfg.nested)
                    x = cfg.nx-1 if physical else 0
                if y == cfg.ny:
                    physical = bool(cfg.open_y or cfg.specified or cfg.nested)
                    y = cfg.ny-1 if physical else 0
                jobs.append((x, y, station, direction, int(physical)))
        self.wind_plan = np.asarray(jobs, dtype=np.int32).reshape(-1, 5)

    def _launch_wind(self, lane, kernel, jobs, arguments):
        import cupy as cp
        part = lane.part
        if part.measure:
            begin, end = cp.cuda.Event(), cp.cuda.Event()
            begin.record()
        kernel((jobs,), (128,), arguments)
        if part.measure:
            end.record()
            part.timings[part.slot].append((begin, end))

    def capture_boundary(self, tile):
        """Native physical halo copy, before the final forced edge reset."""
        if not self.unstagger:
            return
        lane, jobs = ((self.lanes[0], self.edge_jobs) if self.streamed is None
                      else (self.tile_lanes[id(tile)], self.active_edges[id(tile)]))
        if jobs.shape[0]:
            nz, ny, nx = tile.p.shape
            self._launch_wind(lane, lane.wind_boundary, jobs.shape[0], (jobs, np.int32(jobs.shape[0]),
                tile.u, tile.v, lane.ghosts, np.int32(nx), np.int32(ny),
                np.int32(self.sampler.levels)))

    def _wind_neighbors(self, lane, jobs, tile):
        if jobs.shape[0]:
            nz, ny, nx = tile.p.shape
            self._launch_wind(lane, lane.wind_neighbors, jobs.shape[0], (jobs, np.int32(jobs.shape[0]),
                tile.u, tile.v, tile.cosa, tile.sina, lane.ghosts, lane.neighbors,
                np.int32(nx), np.int32(ny), np.int32(self.sampler.levels)))

    def _finish_winds(self):
        for lane in self.lanes:
            part = lane.part
            with lane.current():
                if part.points:
                    self._launch_wind(lane, lane.wind_finish, part.points, (part.slots[part.slot][0],
                        lane.neighbors, np.int32(part.points), np.int32(part.levels), np.int32(part.count)))
                lane.consumed.record()

    def _bind_tiles(self, ij, cfg, writer):
        import cupy as cp
        from gpuwm.core.tslist_sampler import JoinedSampler, TslistSampler
        run = self.streamed.tiled_run
        self.ranked = bool(getattr(run, "ranked", False))
        # Over several machines a machine holds some of the parts; the plan of stations and winds is made for all of
        # them, the same on every machine, and each takes its own share of it.
        hosts = getattr(run, "hosts", None) or None
        if hosts:
            from gpuwm.core.multihost import session as host_session
            session = host_session()
            specs, here = run.all_specs, [int(g) for g in run.global_ranks]
            host_of = [int(h) for h in run.options.host_of_rank()]
            cards, lane_of_tile = [None] * len(specs), list(range(len(specs)))
            for card, part in zip(run.devices, here, strict=True):
                cards[part] = card
        else:
            session, specs, here, host_of = None, run.specs, None, None
            cards, lane_of_tile = _lanes_of(run)
        lane_of_tile = np.asarray(lane_of_tile, dtype=np.int64)
        station_tile = _owning_tile(specs, ij)
        home = lane_of_tile[station_tile]
        everyone = range(len(cards))
        mine_here = everyone if here is None else here
        shape = (cfg.nz, cfg.ny, cfg.nx)
        sizes = dict(shape=shape, levels=cfg.max_ts_level, buffer_size=cfg.ts_buf_size, writer=writer)
        if cards == [None]:
            self.sampler = TslistSampler.output_only(points=len(ij), **sizes)
            self.lanes = [_Lane(self.sampler)]
        else:
            shares = []
            for lane in mine_here:
                with cp.cuda.Device(cards[lane]):
                    shares.append((cards[lane], cp.cuda.Stream(non_blocking=True), np.flatnonzero(home == lane)))
            away = None if session is None else [
                np.concatenate([np.flatnonzero(home == lane) for lane in everyone if host_of[lane] == host])
                for host in range(session.nhosts)]
            self.sampler = JoinedSampler(shares=shares, session=session, hosts_stations=away, **sizes)
            self.lanes = [_Lane(part, part.device, stream) for part, stream, _stations in self.sampler.shares]
        # The row of each station on its own card, and the row in which the card that owns a wind neighbor puts it:
        # the station's row where they are one card, else a row of its own behind that card's stations.
        row = np.empty(len(ij), dtype=np.int32)
        held = []
        for lane in everyone:
            mine = np.flatnonzero(home == lane)
            row[mine] = np.arange(len(mine))
            held.append(len(mine))
        jobs = self.wind_plan.copy()
        stations, directions = self.wind_plan[:, 2], self.wind_plan[:, 3]
        job_tile = _owning_tile(specs, jobs)
        owner, wanted = lane_of_tile[job_tile], home[stations]
        jobs[:, 2] = row[stations]
        moves = []
        for source, target in sorted(set(zip(owner.tolist(), wanted.tolist()))):
            if source != target:
                away = np.flatnonzero((owner == source) & (wanted == target))
                moves.append((source, target, held[source], away))
                jobs[away, 2] = held[source] + np.arange(len(away))
                held[source] += len(away)
        self.moves, self.host_winds = [], None
        if self.unstagger:
            for lane, number in zip(self.lanes, mine_here, strict=True):
                lane.hold_winds(held[number], cfg.max_ts_level)
            local = dict(zip(mine_here, self.lanes, strict=True))
            out, into, sent = [], [], {}
            for source, target, first, away in moves:
                slots, sides = row[stations[away]].astype(np.int64), directions[away].astype(np.int64)
                if session is None or host_of[source] == host_of[target]:
                    if source in local:
                        self.moves.append(_WindMove(local[source], local[target], first, slots, sides))
                    continue
                offset = sent.get(host_of[source], 0)
                sent[host_of[source]] = offset + len(away) * 2 * cfg.max_ts_level * 4
                if source in local:
                    out.append((local[source], first, len(away)))
                if target in local:
                    into.append((host_of[source], offset, local[target], slots, sides))
            if sent:
                self.host_winds = _HostWinds(session, out, into, cfg.max_ts_level)
        self.tile_points, self.bindings, self.events = {}, {}, {}
        self.tile_winds, self.tile_edges = {}, {}
        self.active_edges, self.tile_lanes = {}, {}
        self.graph_edges = not self.ranked and bool(run.graph_steppers)
        self.seen = set()
        for index, spec in enumerate(run.specs):
            part = index if here is None else here[index]
            lane = self.lanes[lane_of_tile[index] if here is None else index]
            offset = np.array((spec.ci0, spec.cj0), dtype=np.int32)
            owned = np.flatnonzero(station_tile == part)
            selected = jobs[job_tile == part]
            selected[:, :2] -= offset
            edges = selected[selected[:, 4] != 0]
            if self.unstagger and self.graph_edges:
                # Captured boundary kernels must keep one address and launch
                # shape per reusable buffer, even when it changes tile.
                padded = np.full((len(self.wind_plan), 5), -1, dtype=np.int32)
                padded[:len(edges)] = edges
                edges = padded
            with lane.current():
                if owned.size:
                    self.tile_points[index] = cp.asarray(ij[owned] - offset), cp.asarray(row[owned])
                self.tile_winds[index] = cp.asarray(selected)
                self.tile_edges[index] = cp.asarray(edges)
                if owned.size or len(selected):
                    lane.tiles.append(index)
                    self.events[index] = cp.cuda.Event(disable_timing=True)
        by_card = {lane.card: lane for lane in self.lanes}
        for number, tile in enumerate(run.tiles):
            lane = self.lanes[number] if self.ranked else by_card.get(tile.p.device.id, self.lanes[0])
            self.tile_lanes[id(tile)] = lane
            with lane.current():
                surface, moisture = _weather(tile)
                refs = [*surface, *moisture]
                self.bindings[id(tile)] = dict(
                    surface_ptrs=cp.asarray([a.data.ptr for a in surface], dtype=cp.uint64),
                    moisture_ptrs=cp.asarray([a.data.ptr for a in moisture], dtype=cp.uint64),
                    carriers=(tile.u, tile.v, tile.w, tile.phb, tile.php, tile.thp,
                        tile.p, tile.cosa, tile.sina, tile.fnm, tile.fnp),
                    theta_base=tile.thb, theta_base_column=np.int32(tile.thb.ndim == 1),
                    shape=(tile.p.shape[2], tile.p.shape[1], tile.p.shape[0]),
                    selectors=tuple(np.int32(x) for x in (0, tile.phb.ndim == 1,
                                                          bool(getattr(cfg, "use_theta_m", 0)))))
                # Keep absent-species zero storage and all pointer targets alive.
                self.bindings[id(tile)]["references"] = refs
                tile._tslist_output = self
                if self.ranked:
                    # A part of a split domain stays on its card: its edge jobs never change.
                    self.active_edges[id(tile)] = self.tile_edges[number]
                elif self.unstagger and self.graph_edges:
                    self.active_edges[id(tile)] = cp.empty((len(self.wind_plan), 5), dtype=cp.int32)
        for lane in self.lanes:
            if lane.stream is not None:
                # The parts read these small tables on streams of their own.
                lane.stream.synchronize()
        if self.ranked:
            self.previous_hook = self.previous_pre_hook = None
            run.station_hook = self._sample_tile
            return
        self.previous_hook = run.post_step_hook
        self.previous_pre_hook = run.pre_step_hook
        def pre_hook(tile, spec, index, stream):
            if self.previous_pre_hook is not None:
                self.previous_pre_hook(tile, spec, index, stream)
            if self.unstagger:
                stream.wait_event(self.tile_lanes[id(tile)].consumed)
                if self.graph_edges:
                    cp.copyto(self.active_edges[id(tile)], self.tile_edges[index])
                else:
                    self.active_edges[id(tile)] = self.tile_edges[index]
        run.pre_step_hook = pre_hook
        run.post_step_hook = self._sample_tile

    def _sample_tile(self, tile, spec, index, stream):
        """The stations of one tile at the end of its step, read from cells the tile owns."""
        if self.previous_hook is not None:
            self.previous_hook(tile, spec, index, stream)
        lane = self.tile_lanes[id(tile)]
        if index in self.tile_points:
            points, rows = self.tile_points[index]
            binding = self.bindings[id(tile)]
            lane.part.gather(self.hour, ij=points, output_indices=rows,
                **{key: value for key, value in binding.items() if key != "references"})
        if self.unstagger:
            if self.ranked:
                stream.wait_event(lane.consumed)
            self._wind_neighbors(lane, self.tile_winds[index], tile)
        if index in self.events:
            self.events[index].record(stream)
            self.seen.add(index)

    def checkpoint(self):
        return {**self.metadata, "files": self.sampler.checkpoint()}

    def close(self):
        if self.closed:
            return
        try:
            self.state._tslist_resume = self.checkpoint()
        finally:
            try:
                self.sampler.close()
            finally:
                if self.streamed is not None:
                    run = self.streamed.tiled_run
                    if self.ranked:
                        run.station_hook = None
                    else:
                        run.post_step_hook = self.previous_hook
                        run.pre_step_hook = self.previous_pre_hook
                    for tile in run.tiles:
                        tile._tslist_output = None
                    self.bindings.clear()
                    self.tile_points.clear()
                    self.tile_winds.clear()
                    self.tile_edges.clear()
                    self.tile_lanes.clear()
                    self.active_edges.clear()
                    self.moves.clear()
                elif self.unstagger:
                    self.wind_jobs = self.edge_jobs = None
                self.lanes.clear()
                self.state._tslist_output = None
                self.closed = True


def attach(node, directory, start, *, streamed=None):
    if not enabled(node.cfg.run):
        return None
    if directory is None:
        raise ValueError("active tslist output needs the forecast output directory")
    output = node.state._tslist_output
    if output is None:
        output = node.state._tslist_output = StationOutput(node, directory, start, streamed)
    return output


def checkpoint(state):
    output = state._tslist_output
    return output.checkpoint() if output is not None else state._tslist_resume


def _hour(clock):
    minute = np.float32((clock.ticks + clock.step_ticks) / (clock.tick_den * 60))
    return np.float32(minute / np.float32(60))


def _weather(state):
    import cupy as cp
    f, driver = state.physics.fields, state.physics
    shape = state.p.shape
    rainc = driver.rainc
    if rainc is None:
        rainc = cp.zeros(shape[1:], dtype=cp.float32)
    surface = [f[name] for name in ("t2", "q2", "u10", "v10", "psfc", "glw", "gsw", "hfx", "lh", "tsk")]
    surface.extend((f["tslb"][0], rainc, driver.microphysics.rainnc))
    moisture = [getattr(state, name, None) for name in ("qv", "qc", "qr", "qi", "qs", "qg")]
    if any(a is None for a in moisture):
        zero = cp.zeros(shape, dtype=cp.float32)
        moisture = [zero if a is None else a for a in moisture]
    return surface, moisture
