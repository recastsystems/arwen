"""The station files of a domain in parts, on a card: byte for byte those of the domain whole on one card.

No forecast runs here. Every part is given the whole domain's words on its own cells and not-a-number in its halo, so
a station that read one cell its card does not own would write it into its file.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import tslist

NX, NY, NZ = 22, 17, 6
#: Inside a part, beside a seam on either side, in its corner, at the edges and corners of the domain, and off it.
STATIONS = [(4, 4), (11, 5), (12, 5), (10, 9), (11, 9), (12, 9), (13, 9), (11, 10), (12, 10), (22, 17), (22, 3),
            (7, 17), (1, 1), (11, 17), (22, 9), (90, 90)]
HEAD = "# stations by grid index\n" + " " * 38 + "I        J\n# fixed format A25,1X,A5,1X,I7,1X,I8\n"


def _plan(cuts_x, cuts_y, halo=3):
    """Parts of the grid with their own cells ``i0:i1, j0:j1`` and the window around them."""
    out = []
    for j0, j1 in zip(cuts_y, cuts_y[1:]):
        for i0, i1 in zip(cuts_x, cuts_x[1:]):
            out.append(SimpleNamespace(i0=i0, i1=i1, j0=j0, j1=j1, ci0=max(0, i0 - halo), ci1=min(NX, i1 + halo),
                                       cj0=max(0, j0 - halo), cj1=min(NY, j1 + halo)))
    return out


SURFACE = ("t2", "q2", "u10", "v10", "psfc", "glw", "gsw", "hfx", "lh", "tsk")


def _weather_at(step):
    """The whole domain's arrays at one step: words of no pattern, the same for every run."""
    rng = np.random.default_rng(100 + step)

    def draw(*shape):
        return rng.uniform(0.5, 1.5, shape).astype(np.float32)
    angle = np.random.default_rng(7).uniform(-0.4, 0.4, (NY, NX))
    return dict(
        u=draw(NZ, NY, NX + 1), v=draw(NZ, NY + 1, NX), w=draw(NZ + 1, NY, NX),
        phb=np.cumsum(np.full((NZ + 1, NY, NX), 900.0, np.float32), axis=0) + draw(NZ + 1, NY, NX),
        php=draw(NZ + 1, NY, NX), thp=draw(NZ, NY, NX), p=draw(NZ, NY, NX) + np.arange(9, 9 - NZ, -1, np.float32)[:, None, None],
        cosa=np.cos(angle).astype(np.float32), sina=np.sin(angle).astype(np.float32),
        fnm=np.full(NZ, 0.5, np.float32), fnp=np.full(NZ, 0.5, np.float32), thb=np.linspace(300, 330, NZ, dtype=np.float32),
        rainc=draw(NY, NX), rainnc=draw(NY, NX), tslb=draw(3, NY, NX),
        **{name: draw(NZ, NY, NX) for name in ("qv", "qc", "qr", "qi", "qs", "qg")},
        **{name: draw(NY, NX) for name in SURFACE})


def _cut(array, part, *, own_only):
    """A part's window of one array; ``own_only`` puts not-a-number where the part owns nothing."""
    if array.ndim == 1 or part is None:
        return array.copy()
    x = array.shape[-1] - NX
    y = array.shape[-2] - NY
    out = array[..., part.cj0:part.cj1 + y, part.ci0:part.ci1 + x].copy()
    if own_only:
        keep = np.zeros(out.shape[-2:], bool)
        keep[part.j0 - part.cj0:part.j1 - part.cj0 + (y if part.j1 == NY else 0),
             part.i0 - part.ci0:part.i1 - part.ci0 + (x if part.i1 == NX else 0)] = True
        out[..., ~keep] = np.nan
    return out


def _planes(part):
    """Terrain, latitude and longitude of the whole grid, or a part's window of them."""
    j, i = np.mgrid[:NY, :NX].astype(np.float32)
    return [_cut(plane, part, own_only=False) for plane in (100.0 + 10 * i + j, 30.0 + 0.1 * j, -90.0 + 0.1 * i)]


def _state(part):
    import cupy as cp
    a = {name: cp.asarray(_cut(value, part, own_only=False)) for name, value in _weather_at(0).items()}
    fields = {name: a[name] for name in (*SURFACE, "tslb")}
    height, fields["tslist_lat"], fields["tslist_lon"] = (cp.asarray(plane) for plane in _planes(part))
    physics = SimpleNamespace(fields=fields, rainc=a["rainc"], microphysics=SimpleNamespace(rainnc=a["rainnc"]))
    return SimpleNamespace(physics=physics, ht=height, arrays=a, _tslist_output=None,
                           _tslist_resume=None, **{k: v for k, v in a.items() if k not in fields})


def _advance(state, part, step):
    import cupy as cp
    for name, value in _weather_at(step).items():
        state.arrays[name][...] = cp.asarray(_cut(value, part, own_only=part is not None))


class _Run:
    """The hooks of a tiled run, without a forecast: each part's words come from the whole domain's."""
    def __init__(self, kind, parts, cards):
        import cupy as cp
        self.specs, self.kind = parts, kind
        self.ranked = kind == "split"
        self.where = [cards[k % len(cards)] for k in range(len(parts))]
        self.tiles, self.streams = [], []
        for part, card in zip(parts, self.where):
            with cp.cuda.Device(card):
                self.tiles.append(_state(part))
                self.streams.append(cp.cuda.Stream(non_blocking=True))
        self.graph_steppers = [object()] if kind == "recorded" else None
        self.pre_step_hook = self.post_step_hook = self.station_hook = None
        if self.ranked:
            self.devices = list(self.where)
        elif kind != "one card":
            self.tile_devices = dict(enumerate(self.where))

    def step(self, number):
        import cupy as cp
        for index, (tile, part) in enumerate(zip(self.tiles, self.specs)):
            stream = self.streams[index]
            with cp.cuda.Device(self.where[index]), stream:
                if self.pre_step_hook is not None:
                    self.pre_step_hook(tile, part, index, stream)
                _advance(tile, part, number)
                tile._tslist_output.capture_boundary(tile)
                hook = self.station_hook if self.ranked else self.post_step_hook
                hook(tile, part, index, stream)


def _forecast(folder, stations, kind=None, parts=None, cards=(0,), *, steps=9, stop_after=None, resume=None, split=None):
    """The station files of one run, whole on a card (``kind`` None) or in parts; ``resume``: its checkpoint; ``split``:
    what a split over several machines knows of the parts of the others."""
    cfg = SimpleNamespace(grid_id=1, nx=NX, ny=NY, nz=NZ, tslist=str(stations), max_ts_locs=-1, max_ts_level=4,
                          ts_buf_size=4, tslist_unstagger_winds=True, map_proj=1, use_theta_m=1, open_x=False,
                          open_y=False, specified=True, nested=False)
    # Behind the parts there is one window of the domain; the whole grid's planes are in the run's geography.
    state = _state(None if kind is None else parts[0])
    state._tslist_resume = resume
    run = None if kind is None else _Run(kind, parts, cards)
    for name, value in (split or {}).items():
        setattr(run, name, value)
    streamed = None if run is None else SimpleNamespace(tiled_run=run, _geography=dict(zip(
        ("setup/ht", "radiation/latitude_deg", "radiation/longitude_deg"), _planes(None))))
    folder.mkdir(exist_ok=True)
    node = SimpleNamespace(cfg=SimpleNamespace(run=cfg), state=state, grid=None)
    output = tslist.attach(node, folder, "2000-01-24_12:00:00", streamed=streamed)
    first = 0 if resume is None else stop_after
    last = steps if resume is not None or stop_after is None else stop_after
    for number in range(first, last):
        clock = SimpleNamespace(ticks=number * 60, step_ticks=60, tick_den=1)
        output.prepare(clock)
        if run is None:
            _advance(state, None, number)
            output.capture_boundary(state)
        else:
            run.step(number)
        output.sample(clock)
    saved = output.checkpoint()
    output.close()
    return saved


@pytest.fixture
def whole(tmp_path):
    pytest.importorskip("cupy")
    stations = tmp_path / "tslist"
    stations.write_text(HEAD + "".join(f"{f'Station {n}':<25} s{n:<4} {i:>7d} {j:>8d}\n"
                                       for n, (i, j) in enumerate(STATIONS, start=1)))
    _forecast(tmp_path / "whole", stations)
    files = _files(tmp_path / "whole")
    assert len(files) == 8 * (len(STATIONS) - 1)
    assert not any(b"nan" in text.lower() for text in files.values())
    return stations, files


def _files(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir()}


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["one card", "split", "streamed", "recorded"])
@pytest.mark.parametrize("cuts", [((0, 11, NX), (0, NY)), ((0, 11, NX), (0, 9, NY))])
def test_the_files_of_a_domain_on_several_cards_are_those_of_one(tmp_path, whole, kind, cuts):
    import cupy as cp
    stations, files = whole
    cards = (0,) if kind == "one card" else tuple(range(min(4, cp.cuda.runtime.getDeviceCount())))
    _forecast(tmp_path / "parts", stations, kind, _plan(*cuts), cards)
    assert _files(tmp_path / "parts") == files


@pytest.mark.gpu
def test_stopped_on_one_card_and_carried_on_over_several(tmp_path, whole):
    import cupy as cp
    stations, files = whole
    parts, cards = _plan((0, 11, NX), (0, 9, NY)), tuple(range(min(4, cp.cuda.runtime.getDeviceCount())))
    saved = _forecast(tmp_path / "there", stations, stop_after=5)
    _forecast(tmp_path / "there", stations, "split", parts, cards, stop_after=5, resume=saved)
    assert _files(tmp_path / "there") == files
    saved = _forecast(tmp_path / "back", stations, "split", parts, cards, stop_after=6)
    _forecast(tmp_path / "back", stations, stop_after=6, resume=saved)
    assert _files(tmp_path / "back") == files


@pytest.mark.gpu
@pytest.mark.parametrize("machine_of", [(0, 0, 1, 1), (0, 1, 1, 0)])
def test_every_machine_of_a_split_writes_the_files_of_one_card(tmp_path, whole, machine_of, monkeypatch):
    """Two threads stand for two machines: each steps its own parts, and they meet only through ``allgather``."""
    from threading import Barrier, Lock, Thread, local

    from gpuwm.core import multihost
    stations, files = whole
    parts, here = _plan((0, 11, NX), (0, 9, NY)), local()
    lock, gates, failed = Lock(), {}, []

    class _Session:
        nhosts = 2

        def __init__(self, host):
            self.host_index, self.count = host, {}

        def allgather(self, channel, tag, payload):
            number = self.count[channel] = self.count.get(channel, -1) + 1
            with lock:
                gate, rows = gates.setdefault((channel, tag, number), (Barrier(2, timeout=60), [None, None]))
            rows[self.host_index] = (None, bytes(payload))
            gate.wait()
            return list(rows)

    monkeypatch.setattr(multihost, "session", lambda: here.session)

    def machine(host):
        try:
            here.session = _Session(host)
            mine = [rank for rank, owner in enumerate(machine_of) if owner == host]
            _forecast(tmp_path / f"machine{host}", stations, "split", [parts[rank] for rank in mine],
                      split=dict(hosts=("a", "b"), all_specs=parts, global_ranks=mine,
                                 options=SimpleNamespace(host_of_rank=lambda: machine_of)))
        except BaseException as error:  # noqa: BLE001 - raised in the test's thread
            failed.append(error)
            for gate, _rows in list(gates.values()):
                gate.abort()

    threads = [Thread(target=machine, args=(host,)) for host in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failed:
        raise failed[0]
    assert any(channel == "step" for channel, _tag, _number in gates)
    assert _files(tmp_path / "machine0") == files
    assert _files(tmp_path / "machine1") == files
