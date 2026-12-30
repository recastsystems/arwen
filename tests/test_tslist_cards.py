"""Station time series (tslist) of a domain that lies on several cards.

A split domain and one streamed over cards were refused by name: the stations were sampled on one card's stream. Each
card now samples the stations whose cells it owns and one writer joins them, so the files are those of the domain on
one card, byte for byte.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import tslist
from gpuwm.core.tslist_sampler import JoinedSampler

NX, NY = 22, 17


def _plan(cuts_x, cuts_y, halo=3):
    """Parts of the grid with their own cells ``i0:i1, j0:j1`` and the window around them."""
    out = []
    for j0, j1 in zip(cuts_y, cuts_y[1:]):
        for i0, i1 in zip(cuts_x, cuts_x[1:]):
            out.append(SimpleNamespace(i0=i0, i1=i1, j0=j0, j1=j1, ci0=max(0, i0 - halo), ci1=min(NX, i1 + halo),
                                       cj0=max(0, j0 - halo), cj1=min(NY, j1 + halo)))
    return out


def test_the_batch_of_every_card_goes_to_its_stations_places():
    written = []
    joined = JoinedSampler.__new__(JoinedSampler)
    joined.measure = False
    joined.rows = np.full((4, 5, 3), -1.0, np.float32)
    joined.writer = SimpleNamespace(write_batch=lambda rows, count: written.append((rows.copy(), count)))
    truth = np.arange(3 * 5 * 3, dtype=np.float32).reshape(3, 5, 3)
    joined.shares = []
    for stations in ([3, 0], [], [1, 2, 4]):
        rows = truth[:, stations]
        joined.shares.append((SimpleNamespace(points=len(stations), _fetch=lambda slot, count, ready, rows=rows: rows[:count]),
                              None, np.asarray(stations, dtype=np.int64)))
    joined._write(0, 3, [None] * 3)
    (rows, count), = written
    assert count == 3 and np.array_equal(rows, truth)


def test_every_machine_writes_the_stations_of_all_of_them():
    """Two machines, each with the samples of its own cards: both writers get the whole batch."""
    from threading import Barrier, Thread

    truth = np.arange(2 * 5 * 3, dtype=np.float32).reshape(2, 5, 3)
    stations = [np.array([3, 0, 4]), np.array([1, 2])]
    meet, sent, written = Barrier(2, timeout=30), [None, None], [None, None]

    def machine(host):
        def allgather(channel, tag, payload):
            sent[host] = payload
            meet.wait()
            return [(None, bytes(row)) for row in sent]
        joined = JoinedSampler.__new__(JoinedSampler)
        joined.measure = False
        joined.stride = 3
        joined.session = SimpleNamespace(host_index=host, allgather=allgather)
        joined.hosts_stations = stations
        joined.rows = np.full((4, 5, 3), -1.0, np.float32)
        joined.writer = SimpleNamespace(write_batch=lambda rows, count: written.__setitem__(host, rows.copy()))
        joined.shares = [(SimpleNamespace(points=len(stations[host]), _fetch=lambda slot, count, ready:
                                          truth[:, stations[host]]), None, stations[host])]
        joined._write(0, 2, [None])

    threads = [Thread(target=machine, args=(host,)) for host in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert np.array_equal(written[0], truth) and np.array_equal(written[1], truth)


def test_every_part_or_card_has_its_own_lane():
    parts = _plan((0, 11, NX), (0, 9, NY))
    split = SimpleNamespace(ranked=True, devices=[2, 5, 2, 5], specs=parts)
    assert tslist._lanes_of(split) == ([2, 5, 2, 5], [0, 1, 2, 3])
    streamed = SimpleNamespace(ranked=False, tile_devices={0: 3, 1: 3, 2: 1, 3: 1}, specs=parts)
    assert tslist._lanes_of(streamed) == ([1, 3], [1, 1, 0, 0])
    assert tslist._lanes_of(SimpleNamespace(ranked=False, specs=parts)) == ([None], [0, 0, 0, 0])
    points = np.array([(i, j) for j in range(NY) for i in range(NX)])
    owner = tslist._owning_tile(parts, points).reshape(NY, NX)
    assert owner[8, 10] == 0 and owner[8, 11] == 1 and owner[9, 10] == 2 and owner[9, 11] == 3
    with pytest.raises(RuntimeError, match="belongs to no tile"):
        tslist._owning_tile(parts, np.array([(NX, 0)]))
