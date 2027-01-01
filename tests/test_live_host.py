"""gpuwm.live without a card: worlds, air columns, presets, frames, steering and the link."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys

import numpy as np
import pytest

from gpuwm.live import Frame, Frames, Session, Weather, World, flat, hills, kinds, pick_preset, presets
from gpuwm.live import link
from gpuwm.live.air import Steering, table
from gpuwm.live.frames import GROUND, VOLUME, _entry, _Sums, decode, height_law
from gpuwm.live.presets import may_hold_mib
from gpuwm.live.world import Ground, saturation


def test_importing_the_package_loads_neither_card_nor_engine():
    code = ("import sys, gpuwm.live; "
            "bad = [m for m in ('cupy', 'gpuwm.core.model', 'gpuwm.config') if m in sys.modules]; sys.exit(str(bad) if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[1]).returncode == 0


# ------------------------------------------------------------------ the ground
def test_a_world_from_arrays_is_read_at_cell_centres_and_ends_in_its_edge():
    h = np.add.outer(np.arange(40.0) * 10, np.arange(50.0))
    w = World(h, 100.0, east0_m=-2000.0, north0_m=1000.0)
    got = w.sample(-1950.0, 1100.0, 3, 2, 100.0)["heights"]
    assert np.allclose(got, [[10.5, 11.5, 12.5], [20.5, 21.5, 22.5]])
    assert np.allclose(w.sample(-90000.0, -90000.0, 2, 2, 100.0)["heights"], 0.0)


@pytest.mark.parametrize("bad", [dict(heights=np.zeros((3, 3))), dict(heights=np.full((3, 3), np.nan), spacing_m=1.0),
                                 dict(), dict(heights=np.zeros(9), spacing_m=1.0)])
def test_a_world_refuses_what_it_cannot_use(bad):
    with pytest.raises(ValueError):
        World(**bad)


@pytest.mark.parametrize("di,dj", [(5, 0), (-7, 3), (0, -11), (30, 30)])
def test_the_ground_of_a_moved_domain_is_the_same_ground_to_the_last_bit(di, dj):
    world, asked = hills(3), []

    def source(east0, north0, nx, ny, d):
        asked.append(nx * ny)
        return world.source(east0, north0, nx, ny, d)

    a = Ground(World(source=source), -14400.0, 7200.0, 24, 900.0)
    whole = asked[-1]
    b = a.shifted(di, dj)
    c = Ground(world, -14400.0 + di * 900.0, 7200.0 + dj * 900.0, 24, 900.0)
    for name in ("heights", "land", "soil_wet"):
        assert np.array_equal(b.coarse[name], c.coarse[name]) and np.array_equal(b.fine[name], c.fine[name])
    if abs(di) < 24 and abs(dj) < 24:
        assert sum(asked[1:]) < whole                                        # only the new strips were asked for
        from gpuwm.live._model import overlap
        from gpuwm.live.frames import Place
        i = overlap(Place(0, 0, 900, di, dj), Place(0, 0, 900, 0, 0), 24, 24, "i")
        j = overlap(Place(0, 0, 900, di, dj), Place(0, 0, 900, 0, 0), 24, 24, "j")
        assert np.array_equal(b.coarse["heights"][j[0], i[0]], a.coarse["heights"][j[1], i[1]])


def test_an_outer_cell_is_the_mean_of_its_nine_and_a_nest_reads_the_same_ones():
    g = Ground(hills(1), 0.0, 0.0, 20, 900.0)
    w = g.window(4, 6, 9)
    assert np.allclose(w["heights"].reshape(3, 3, 3, 3).mean(axis=(1, 3)), g.coarse["heights"][6:9, 4:7])


def test_steep_ground_is_smoothed_until_the_model_can_stand_on_it():
    h = np.zeros((90, 90), np.float32); h[45:] = 2500.0
    g = Ground(World(h, 300.0), 0.0, 0.0, 20, 900.0)
    assert np.abs(np.diff(g.fine["heights"], axis=0)).max() / 300.0 < 1.2


# ------------------------------------------------------------------ the air
@pytest.mark.parametrize("kind", kinds())
def test_every_kind_of_weather_is_air_that_can_exist(kind):
    c = Weather(kind).column
    p, dry = c.pressure()
    t, z = c.temperature(), c.z
    low = z <= 15000
    assert (np.diff(p) < 0).all() and (np.diff(dry) < 0).all() and dry[0] == c.p_surf
    assert 180 < t[low].min() and t.max() < 320
    assert (c.qv[low] <= 1.02 * saturation(t, p)[low]).all() and (c.qv > 0).all()
    assert (np.diff(c.theta) > -0.2).all()                                      # nothing overturns by itself
    # The weight of the vapour is what the full pressure has on top of the dry one.
    rho = p / (287.0 * t * (1 + 461.6 / 287.0 * c.qv))
    mid = lambda a: 0.5 * (a[1:] + a[:-1])
    vapour = float((mid(rho * c.qv) * 9.81 * np.diff(z)).sum())
    assert p[0] - dry[0] == pytest.approx(vapour, rel=0.03, abs=3.0)


def test_a_profile_of_ones_own_is_taken_and_a_bad_one_refused():
    w = Weather(profile=dict(z_m=[0, 5000, 20000], theta_k=[300, 320, 480], rh=[0.8, 0.3, 0.1], u=[0, 10, 20], v=0.0))
    assert w.column.at("u", 2500.0) == pytest.approx(5.0) and w.column.qv[0] > 0.012
    with pytest.raises(ValueError):
        Weather(profile=dict(z_m=[0, 5, 5], theta_k=300, rh=0, u=0, v=0))
    with pytest.raises(ValueError):
        Weather("frogs")


def test_steering_reaches_its_aim_in_time_and_goes_on_from_where_it_is():
    s = Steering(Weather("fair").column)
    s.aim(0.0, wind=(10.0, 0.0), over_s=1000.0)
    assert s.at(500.0)[0][0] == pytest.approx(5.0)
    s.aim(500.0, warmer_k=2.0, over_s=100.0)
    assert s.at(500.0)[0][0] == pytest.approx(5.0) and s.at(600.0)[0][0] == pytest.approx(10.0)
    mean = dict(z=np.linspace(50, 14000, 40), **{k: np.interp(np.linspace(50, 14000, 40), s.start.z, getattr(s.start, k))
                                                  for k in ("theta", "qv", "u", "v")})
    total = sum(s.between(t, t + 5.0, mean)[2] for t in np.arange(500.0, 600.0, 5.0))
    assert np.allclose(total, 2.0)
    assert s.between(700.0, 705.0, mean) is None
    again = Steering(Weather("fair").column); again.set_state(json.loads(json.dumps(s.get_state())))
    assert np.allclose(again.at(530.0), s.at(530.0))


@pytest.mark.parametrize("bad", [dict(wind=(90.0, 0.0)), dict(warmer_k=60.0), dict(moister=0.0), dict(lift_ms=3.0),
                                 dict(edges="wild"), dict(wind=([0, 0], [1, 1], [1, 1])), dict(warmer_k=float("nan"))])
def test_steering_refuses_what_would_break_the_weather(bad):
    with pytest.raises(ValueError):
        Session(flat()).steer(**bad)


def test_edges_take_the_air_inside_and_lean_towards_the_wanted_air():
    c = Weather("fair").column
    s = Steering(c)
    z = np.linspace(100, 14000, 40)
    ring = dict(z=z, theta=np.interp(z, c.z, c.theta) + 4.0, qv=np.interp(z, c.z, c.qv), u=np.interp(z, c.z, c.u), v=np.interp(z, c.z, c.v))
    follow, u, v = s.edge_air(0.0, ring)
    warm = np.interp(z, c.z, follow.theta - c.theta)
    assert 3.0 < warm[0] < 4.0 and 1.5 < warm[-1] < 2.5
    s.follow = False
    assert np.array_equal(s.edge_air(0.0, ring)[0].theta, c.theta)
    assert table(c, c)[3] == pytest.approx(np.zeros(c.z.size))


# ------------------------------------------------------------------ presets
def test_the_preset_follows_the_memory_and_says_why():
    for gib, free, name in ((6, 5.5, "card6"), (8, 7.5, "card8"), (12, 11.0, "card12"), (16, 15.0, "card16"), (24, 23.0, "card24")):
        p, why = pick_preset(card_mib=gib * 1024 - 60, free_mib=free * 1024)
        assert p.name == name and name in why and why.endswith(".")
    p, why = pick_preset(card_mib=16 * 1024, free_mib=4 * 1024)
    assert (p.peak_mib or 0) <= 4 * 1024 - 700 and "free" in why
    p, why = pick_preset(card_mib=8 * 1024, free_mib=900)
    assert p.name == "card6" and "refused" in why


def test_a_card_is_known_by_its_class_though_it_reports_less():
    """A 16 GB card was seen to report 15841 MiB, 3.3 % less than its name says."""
    for gib, name in ((6, "card6"), (8, "card8"), (12, "card12"), (16, "card16"), (24, "card24")):
        for told in (1.0, 15841 / 16384, 0.93):
            p, why = pick_preset(card_mib=gib * 1024 * told, free_mib=gib * 1024 * told - 500)
            assert p.name == name and f"your card has {gib} GB" in why, (gib, told, why)
            assert p.peak_mib <= may_hold_mib(gib * 1024 * told)
    assert pick_preset(card_mib=11 * 1024, free_mib=10500)[0].name == "card8"            # no 12 GB card


def test_the_clock_first_choice_takes_a_coarser_grid_on_a_slow_card(monkeypatch):
    monkeypatch.setenv("GPUWM_LIVE_CARD_FACTOR", "0.33")
    a, _ = pick_preset(card_mib=16384, free_mib=15000, prefer="grid")
    b, why = pick_preset(card_mib=16384, free_mib=15000, prefer="clock", rate=20.0)
    assert a.name == "card16" and b.cells < a.cells and "times real time" in why


def test_what_a_model_may_hold_grows_with_the_card_and_leaves_room():
    mib = [may_hold_mib(g * 1024 - 50) for g in (4, 6, 8, 10, 12, 16, 24)]
    assert mib == sorted(mib) and all(m < 0.7 * g * 1024 for m, g in zip(mib, (4, 6, 8, 10, 12, 16, 24)))
    assert all((p.peak_mib or 0) <= may_hold_mib(p.card_gib * 1024 - 50) for p in presets().values())


# ------------------------------------------------------------------ frames
def test_a_frame_gives_back_what_was_packed():
    ny, nx = 3, 5
    entry = dict(_entry("t2"), grid="inner", off=0)
    cloud = dict(_entry("cloud"), grid="inner3", off=32)
    raw = np.arange(15, dtype="<u2").reshape(ny, nx)
    body = raw.tobytes() + b"\0" * 2 + bytes(range(8))
    grids = dict(inner=dict(nx=nx, ny=ny, d_m=1, east0_m=0, north0_m=0), inner3=dict(nx=2, ny=2, nz=2, d_m=2, east0_m=0, north0_m=0))
    f = Frame(dict(seq=1, t=0.0, step=4, grids=grids, arrays=[entry, cloud]), body)
    assert np.allclose(f.value("t2"), -100 + 0.005 * raw)
    assert f.raw("cloud", "inner3").shape == (2, 2, 2) and f.value("cloud", "inner3").flat[0] == 0
    head, rest = f.payload()
    n, = struct.unpack_from("<I", head)
    assert (4 + n) % 16 == 0 and json.loads(head[4:])["seq"] == 1 and bytes(rest) == body


def test_the_law_of_masses_reaches_its_ends():
    e = _entry("precip")
    assert decode(e, np.array([0, 255]))[0] == 0 and decode(e, np.array([255]))[0] == pytest.approx(20.0, rel=1e-3)


def test_the_height_law_starts_and_ends_where_it_is_told():
    z0, a, c = height_law(0.0, 14500.0, 64)
    z = z0 + a * np.arange(64) + c * np.arange(64) ** 2
    assert z[0] == 0 and z[-1] == pytest.approx(14500) and (np.diff(z) > 0).all() and z[1] < 100


@pytest.mark.parametrize("bad", [dict(ground=("t3",)), dict(volume=("fog",)), dict(inner_stride=9), dict(levels=50), dict(every_s=0)])
def test_frames_refuse_unknown_wishes(bad):
    with pytest.raises(ValueError):
        Frames(**bad)
    assert Frames.of(dict(every_s=2, unknown=1)).every_s == 2


# ------------------------------------------------------------------ the link
def _stream(*parts):
    data = b"".join(bytes(p) for p in parts)
    file = io.BytesIO(data)
    return lambda n: (lambda got: got if len(got) == n else None)(file.read(n))


def test_messages_come_through_as_they_went_in():
    terrain = link.pack_terrain(7, np.arange(12.0).reshape(3, 4), np.ones((3, 4)), sea_c=np.zeros((3, 4)))
    read = _stream(link.MAGIC, *link.message(link.PLAYER, dict(east_m=1.5)), *link.message(link.TERRAIN, terrain), *link.message(99, {}))
    got = list(link.messages(read))
    assert [k for k, _ in got] == [link.PLAYER, link.TERRAIN, 99] and got[0][1] == dict(east_m=1.5)
    head, arrays = link.split(got[1][1])
    assert head["id"] == 7 and np.array_equal(arrays["tile", "heights"], np.arange(12.0).reshape(3, 4))
    assert arrays["tile", "land"].dtype == np.uint8


@pytest.mark.parametrize("change", [dict(off=1 << 30), dict(off=-16), dict(grid="nowhere"), dict(dtype="f64")])
def test_a_lying_header_is_refused(change):
    parts = link.pack_terrain(1, np.zeros((2, 2)))
    n, = struct.unpack_from("<I", parts[0])
    head = json.loads(parts[0][4:4 + n]); head["arrays"][0].update(change)
    text = json.dumps(head).encode(); text += b" " * (-(4 + len(text)) % 16)
    with pytest.raises((ValueError, KeyError)):
        link.split(struct.pack("<I", len(text)) + text + b"".join(parts[1:]))


def test_a_stream_of_something_else_is_refused():
    with pytest.raises(ValueError):
        list(link.messages(_stream(b"GET / HTTP/1.1\r\n\r\n")))
    with pytest.raises(ValueError):
        list(link.messages(_stream(link.MAGIC, struct.pack("<IB3x", 0xFFFFFFFF, 3))))


def test_only_the_newest_frame_waits_for_a_slow_reader():
    import threading
    gate, seen = threading.Event(), []

    def write(parts):
        gate.wait(5)
        seen.append(parts)

    out = link.Outlet(write)
    for n in range(5):
        out.send(link.FRAME, [struct.pack("<I", 0), bytes([n])])
    out.send(link.EVENT, dict(kind="saved"))
    gate.set(); out.close()
    frames = [p for p in seen[1:] if p[0][4] == link.FRAME]
    assert len(frames) == 1 and frames[0][-1] == b"\x04" and len(seen) == 3


def test_the_engine_answers_on_the_link_without_a_run(tmp_path):
    """The bridge listens, the engine connects, says who it is, refuses what it cannot do and leaves when the link closes."""
    server = socket.create_server(("127.0.0.1", 0))
    env = dict(os.environ, WOOF_LINK_TOKEN="abc", CUDA_VISIBLE_DEVICES="")
    engine = subprocess.Popen([sys.executable, "-m", "gpuwm.live", "--link", f"127.0.0.1:{server.getsockname()[1]}",
                               "--save-dir", str(tmp_path)], cwd=Path(__file__).parents[1], env=env)
    try:
        server.settimeout(60)
        sock, _ = server.accept()
        sock.settimeout(60)
        for parts in ([link.MAGIC], link.message(link.WELCOME, dict(proto=1, id=1)), link.message(link.SAVE, dict(id=2, name="../x")),
                      link.message(link.START, dict(id=3, world=dict(kind="cheese"))),
                      link.message(link.START, dict(id=4, world=dict(kind="flat"), carry_on="../../etc/passwd"))):
            sock.sendall(b"".join(bytes(p) for p in parts))
        got, replies = link.messages(link._reader(sock)), {}
        kind, hello = next(got)
        assert kind == link.HELLO and hello["proto"] == 1 and hello["token"] == "abc" and hello["role"] == "engine"
        while len(replies) < 4:
            kind, body = next(got)
            if kind == link.REPLY:
                replies[body["id"]] = body
        assert replies[1]["ok"] and not any(replies[n]["ok"] for n in (2, 3, 4))
        assert "cheese" in replies[3]["error"] and "name" in replies[4]["error"]
        sock.close()
        assert engine.wait(60) == 0
    finally:
        engine.kill()
        server.close()


class _Said:
    """An outlet that keeps what is said."""

    def __init__(self):
        self.said = []

    def send(self, kind, payload):
        self.said.append((kind, payload))


class _Running:
    state, detail, clock, session_id = "running", "", dict(t=60.0), "abc"

    def __init__(self):
        self.stopped, self.asked = 0, []

    def stop(self):
        self.stopped += 1

    def steer(self, **what):
        self.asked.append(what)


@pytest.mark.parametrize("bad", [
    dict(weather=dict(kind="rian")), dict(preset="card99"), dict(rate=0), dict(memory_mib=1), dict(weather=dict(when="yesterday")),
    dict(world=dict(kind="cheese")), dict(frames=dict(volume=["cheese"])), dict(carry_on="not-there"), dict(rate=float("nan"))])
def test_a_start_that_is_refused_leaves_the_weather_that_runs(tmp_path, bad):
    desk = link.Desk(_Said(), save_dir=tmp_path)
    desk.session = old = _Running()
    desk.hear(link.START, dict(dict(id=7, world=dict(kind="flat")), **bad))
    kind, reply = desk.out.said[-1]
    assert kind == link.REPLY and not reply["ok"] and reply["error"] and "Errno" not in reply["error"]
    assert desk.session is old and not old.stopped


def test_a_wish_is_judged_with_and_without_a_run(tmp_path):
    desk = link.Desk(_Said(), save_dir=tmp_path)
    desk.hear(link.WISH, dict(id=1, frames=dict(volume=["cloud"])))
    desk.hear(link.WISH, dict(id=2, frames=dict(volume=["cheese"])))
    assert [(kind, body["ok"]) for kind, body in desk.out.said] == [(link.REPLY, True), (link.REPLY, False)]


def test_a_word_with_a_typing_mistake_is_told(tmp_path):
    desk = link.Desk(_Said(), save_dir=tmp_path)
    desk.session = running = _Running()
    desk.hear(link.STEER, dict(id=1, warmer_k=2.0, wetter=1.2))
    assert running.asked == [dict(warmer_k=2.0)] and desk.out.said[-1][1]["ok"]
    assert any(kind == link.EVENT and "'wetter'" in body["text"] and "moister" in body["text"] for kind, body in desk.out.said)


@pytest.mark.parametrize("bad,word", [(np.zeros((3, 3), np.uint8), "shape"), (200, "classes")])
def test_ground_with_a_wrong_land_is_refused_in_words(bad, word):
    def source(east0, north0, nx, ny, d):
        return dict(heights=np.full((ny, nx), 50.0, np.float32), land=np.full((ny, nx), bad, np.uint8) if np.isscalar(bad) else bad)
    with pytest.raises(ValueError, match=word):
        Ground(World(source=source), 0.0, 0.0, 12, 900.0)


# ------------------------------------------------------------------ the session without a card
def test_a_session_refuses_nonsense_before_anything_starts(tmp_path):
    for bad in (dict(rate=0), dict(card_share=2.0), dict(preset="huge"), dict(memory_mib=900), dict(memory_mib=float("nan"))):
        with pytest.raises(ValueError):
            Session(flat(), **bad)
    s = Session(flat())
    assert s.state == "new" and s.clock["t"] == 0 and s.frame() is None
    with pytest.raises(ValueError):
        s.save("x")
    with pytest.raises(ValueError):
        Session(flat(), save_dir=tmp_path).save("../x")
    with pytest.raises(ValueError):
        s.move_to(float("nan"), 0)
    with pytest.raises(ValueError):
        s.trigger(0, 0, strength_k=99)
    for nowhere in ((float("nan"), 0.0), (0.0, float("inf"))):
        for ask in (s.trigger, s.column):
            with pytest.raises(ValueError, match="finite"):
                ask(*nowhere)
    s.stop()
    assert s.state == "stopped"


def test_the_time_step_gets_shorter_in_strong_wind():
    from gpuwm.live._model import eta_levels, longest_step
    p = presets()["card6"]
    c = Weather("fair").column
    assert longest_step(p, c) == 8.0 and longest_step(p, c, 1) == 6.0 and longest_step(p, c, 2) == 5.0
    assert longest_step(p, c.with_(u=c.u * 0 + 85.0)) == 6.0 and longest_step(p, c.with_(u=c.u * 0 + 130.0)) < 6.0
    for preset in presets().values():
        eta = np.array(eta_levels(c, preset.levels, preset.top_m))
        assert eta[0] == 1 and eta[-1] == 0 and (np.diff(eta) < 0).all() and eta.size == preset.levels + 1


@pytest.mark.parametrize("name", list(presets()))
def test_the_engine_takes_every_step_a_run_may_come_down_to(name):
    from datetime import datetime
    from gpuwm.core.clock import resolve_clock
    from gpuwm.live._model import eta_levels, experiment, nest_bounds
    preset, column = presets()[name], Weather("fair").column
    for dt in preset.steps():
        made = experiment(preset, start=datetime(2026, 7, 1, 12), dt=dt, p_surf=column.p_surf,
                          eta=eta_levels(column, preset.levels, preset.top_m), nest_i0=nest_bounds(preset)[0],
                          nest_j0=nest_bounds(preset)[1], latitude=45.0)
        clock = resolve_clock(made)
        assert clock is not None and abs(made.run_seconds - 400 * 86400) < 3600


def test_rates_are_taken_over_a_minute_and_across_a_move():
    pytest.importorskip("cupy")
    assert _Sums.LEAST_S >= 60.0 and set(VOLUME) & {"cloud", "precip"} and len(GROUND) == 33


def test_a_player_who_starts_at_the_origin_of_the_hills_stands_on_land():
    for seed in range(30):
        near = hills(seed).sample(-3000.0, -3000.0, 7, 7, 1000.0)
        assert (near["land"] != 0).all() and (near["heights"] > 0).all(), seed
    # Seeds that began on land are the worlds they were.
    assert [round(float(hills(k).sample(0.0, 0.0, 1, 1, 100.0)["heights"][0, 0])) for k in (1, 2, 4, 5)] == [649, 826, 452, 92]


def test_a_save_goes_on_only_over_the_ground_it_was_made_on():
    from gpuwm.live import presets
    from gpuwm.live._model import spot_around
    p = presets()["card6"]
    spot = spot_around(p, 0.0, 0.0)
    ground = Ground(hills(2), spot.west * p.spacing_m, spot.south * p.spacing_m, p.outer, p.spacing_m).coarse["heights"]

    def goes_on(world, was):
        s = Session(world, Weather("fair"), preset="card6", _saved=dict(spot=vars(spot), kept={}, ground=was, t=60.0, steering=None))
        s.preset = p
        return s._first()
    assert goes_on(hills(2), ground).t == 60.0
    assert goes_on(hills(2), ground + 5.0).t == 60.0                  # a hole dug, a hill built: small beside a 900 m cell
    assert goes_on(flat(), None).t == 60.0                            # a save from before the ground was written down
    with pytest.raises(ValueError, match="not the one this save was made on: up to [0-9]+ m apart"):
        goes_on(flat(), ground)


# ------------------------------------------------------------------ what a break must not lose
def _with_things_on_their_way():
    """A session without a card, a frame, a kept state and a request waiting for the verdict on their state."""
    from collections import deque
    from types import SimpleNamespace
    from gpuwm.live.frames import Pinned
    s, pool, asked = Session(flat(), Weather("fair")), Pinned(), []
    s._packer, s._pending, s._fences, s._scan, s._t = pool, deque(), deque(), 7, 100.0
    s._next_frame, s._next_keep, s._good = float("inf"), 0.0, None
    s._keep = lambda moving=False: SimpleNamespace(ticket=SimpleNamespace(release=lambda: None), t=s._t)
    s._known_good = lambda scan: False
    s._state = "running"
    promise = s._ask(lambda: asked.append(s._t) or s._t, read=True, then=lambda t: ("written", t))
    buffer = np.empty(100, np.uint8)
    s._flying = 1
    s._pending.append((7, "frame", ("event", buffer, 100, {}, pool), buffer))
    s._read_things(1)
    assert [row[1] for row in s._pending] == ["frame", "kept", "copy"] and asked == [100.0]
    return s, pool, promise, buffer


def test_a_break_puts_only_real_buffers_back():
    pytest.importorskip("cupyx")                        # the buffers are its pinned memory; a card is not needed
    s, pool, _, buffer = _with_things_on_their_way()
    s._leave()
    assert s._flying == 0
    assert pool.take(100) is buffer                     # and not a None that stood for "has no buffer"
    assert not pool._free


def test_what_was_asked_when_the_weather_broke_is_asked_again():
    s, _, promise, _ = _with_things_on_their_way()
    s._leave()
    assert not promise.ready
    s._t, s._next_keep, s._known_good = 40.0, float("inf"), lambda scan: True
    s._read_things(2)
    kind, (given, result, *rest) = s._hand.get(timeout=1)
    assert kind == "copy" and given is promise and result == 40.0


def test_a_session_that_ends_answers_everybody():
    s, _, promise, _ = _with_things_on_their_way()
    late = []
    s._free = lambda: late.append(s._ask(lambda: None))           # asked while the session is closing
    s._close("failed", "for this test")
    for asked in (promise, *late, s._ask(lambda: None)):
        with pytest.raises(RuntimeError, match="the session is failed"):
            asked.result(1)


def test_what_other_programs_hold_on_the_card_counts(monkeypatch):
    """In Windows CUDA leaves it out; the driver does not."""
    import ctypes
    import importlib
    import sys
    from types import SimpleNamespace
    presets = importlib.import_module("gpuwm.live.presets")      # the package has a function of that name

    class Driver:
        nvmlInit_v2 = staticmethod(lambda: 0)
        nvmlDeviceGetHandleByPciBusId_v2 = staticmethod(lambda bus, card: 0)

        @staticmethod
        def nvmlDeviceGetMemoryInfo(card, memory):
            memory[0], memory[1] = 10240 << 20, 3100 << 20
            return 0

    def none_here(name):
        raise OSError(name)

    cuda = SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (9000 << 20, 10240 << 20)),
                           Device=lambda: SimpleNamespace(pci_bus_id="0000:01:00.0"))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=cuda))
    monkeypatch.delenv("GPUWM_LIVE_CARD_MIB", raising=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: Driver)
    assert presets.card_memory() == (10240, 3100)
    monkeypatch.setattr(ctypes, "CDLL", none_here)
    assert presets.card_memory() == (10240, 9000)
