"""Every column of a group is computed once and arrives in every window that holds it."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import window_share
from tilestream import window_bands as wb
from tilestream.spec import plan_tiles

PLANS = {
    "even": dict(nx=96, ny=80, tile_nx=32, tile_ny=40, halo=8, periodic=False),
    "last ones short": dict(nx=110, ny=95, tile_nx=32, tile_ny=40, halo=8, periodic=False),
    "nothing left for the last": dict(nx=101, ny=64, tile_nx=32, tile_ny=32, halo=8, periodic=False),
    "balanced": dict(nx=150, ny=131, tile_nx=50, tile_ny=44, halo=18, periodic=False, balance_edges=True),
    "aligned": dict(nx=210, ny=131, tile_nx=70, tile_ny=66, halo=18, periodic=False, balance_edges=True,
                    align_writeback=True),
    "one row": dict(nx=150, ny=70, tile_nx=50, tile_ny=34, halo=18, periodic=False, balance_edges=True),
    "one column": dict(nx=70, ny=150, tile_nx=34, tile_ny=50, halo=18, periodic=False, balance_edges=True),
    "wraps in x": dict(nx=96, ny=80, tile_nx=32, tile_ny=40, halo=8, periodic_x=True, periodic_y=False),
    "wraps": dict(nx=96, ny=80, tile_nx=32, tile_ny=40, halo=8, periodic=True),
}
FIELDS = {"surface": ((), "", np.float32), "mass": ((3,), "", np.float32), "soil": ((4,), "", np.float32),
          "kind": ((), "", np.int32), "u": ((3,), "x", np.float32), "v": ((3,), "y", np.float32)}


def plan(name):
    return plan_tiles(**PLANS[name])


def truth(spec, field, step=0):
    """The field's own value in every cell of a window, from where the cell lies in the domain."""
    lead, face, dtype = field
    y = (spec.cj0 + np.arange(spec.cny + (face == "y"))) % (spec.ny + (face == "y"))
    x = (spec.ci0 + np.arange(spec.cnx + (face == "x"))) % (spec.nx + (face == "x"))
    value = 1 + step + 7 * (y[:, None] * 1000 + x[None, :])
    levels = np.arange(int(np.prod(lead, dtype=int))).reshape(lead + (1, 1))
    return (value + 1_000_000 * levels).astype(dtype)


def part_of(array, spec, box):
    """The cells of ``box`` with their closing faces."""
    x, y, width, height = box
    ny, nx = array.shape[-2:]
    return array[..., y:y + height + ny - spec.cny, x:x + width + nx - spec.cnx]


RIM = 12345


def spoil_rim(array, spec, box, edge):
    """What a scheme makes of its window's rim along a seam; returns where the values are right."""
    x, y, width, height = box
    right = np.ones(array.shape[-2:], bool)
    if edge:
        for seam, cells in ((spec.ci0 > 0, np.s_[:, :x + edge]), (spec.cj0 > 0, np.s_[:y + edge]),
                            (spec.ci0 + spec.cnx < spec.nx, np.s_[:, x + width - edge + array.shape[-1] - spec.cnx:]),
                            (spec.cj0 + spec.cny < spec.ny, np.s_[y + height - edge + array.shape[-2] - spec.cny:])):
            right[cells] &= not seam
    array[..., ~right] = RIM
    return right


def step(bands, group, n=0, *, skip=(), key=None, edge=0):
    """One step: every window computes its part, spoils the rest, pastes, checks its need, keeps."""
    computed = 0
    bands.begin()
    for k, spec in enumerate(bands.specs):
        with bands.window(k):
            part = group.part(key)
            computed += part.width * part.height
            arrays = {}
            for name, field in FIELDS.items():
                whole = truth(spec, field, n)
                arrays[name] = np.full_like(whole, -1 if field[2] is np.int32 else np.nan)
                part_of(arrays[name], spec, (part.x, part.y, part.width, part.height))[...] = part_of(
                    whole, spec, (part.x, part.y, part.width, part.height))
            rims = {name: spoil_rim(array, spec, part.need, edge) for name, array in arrays.items()}
            group.paste(arrays)
            for name, field in FIELDS.items():
                here, right = part_of(arrays[name], spec, part.need), part_of(rims[name], spec, part.need)
                there = part_of(truth(spec, field, n), spec, part.need)
                np.testing.assert_array_equal(here[..., right], there[..., right], err_msg=f"{k} {name}")
            if k not in skip:
                group.keep(arrays)
    return computed


@pytest.fixture(autouse=True)
def proof(monkeypatch):
    monkeypatch.setattr(wb, "PROOF", True)


@pytest.mark.parametrize("name", PLANS)
@pytest.mark.parametrize("reach", [None, 8, 5, 1])
def test_every_window_gets_its_columns_and_each_is_computed_once(name, reach):
    specs = plan(name)
    bands = wb.WindowBands(specs, {"g": (reach,)}, xp=np)
    group = bands.groups["g"]
    assert group.layout.useful
    computed = step(bands, group)
    assert computed == group.layout.computed()
    assert step(bands, group, 1) == computed
    if not (specs[0].periodic_x or specs[0].periodic_y) and name != "nothing left for the last":
        assert computed == specs[0].nx * specs[0].ny
    fields = [wb.Field(int(np.prod(lead, dtype=int)), face, 4) for lead, face, _ in FIELDS.values()]
    assert group.nbytes() == group.layout.nbytes(fields) > 0


@pytest.mark.parametrize("name", PLANS)
def test_a_window_that_keeps_nothing_costs_its_neighbours_time_only(name):
    specs = plan(name)
    bands = wb.WindowBands(specs, {"g": (None,)}, xp=np)
    group = bands.groups["g"]
    for k in range(len(specs)):
        assert step(bands, group, k, skip={k}) >= group.layout.computed()
    assert step(bands, group, 9, skip=set(range(len(specs)))) == sum(s.cnx * s.cny for s in specs)


@pytest.mark.parametrize("name", [name for name in PLANS if "wraps" not in name])
@pytest.mark.parametrize("edge", [1, 3])
def test_a_rim_that_is_not_right_stays_where_it_was_made(name, edge):
    specs = plan(name)
    bands = wb.WindowBands(specs, {"g": (None, edge)}, xp=np)
    group = bands.groups["g"]
    assert group.layout.useful
    assert step(bands, group, edge=edge) == group.layout.computed() < sum(s.cnx * s.cny for s in specs)
    for k in range(len(specs)):
        step(bands, group, k, skip={k}, edge=edge)


@pytest.mark.parametrize("name", PLANS)
@pytest.mark.parametrize("how", [(None, 0), (5, 0), (None, 2)])
def test_a_scheme_of_whole_rows_takes_rows_only(name, how):
    specs = plan(name)
    if how[1] and "wraps" in name:
        return
    bands = wb.WindowBands(specs, {"g": (*how, True)}, xp=np)
    group, both = bands.groups["g"], wb.Layout(specs, *how)
    parts = [group.layout.part(k) for k in range(len(specs))]
    assert all(p.left == 0 and p.width == p.need[2] for p in parts) and any(p.top for p in parts) == (specs[-1].ty > 0)
    assert step(bands, group, edge=how[1]) == group.layout.computed() >= both.computed()
    fields = [wb.Field(int(np.prod(lead, dtype=int)), face, 4) for lead, face, _ in FIELDS.values()]
    assert group.nbytes() == group.layout.nbytes(fields) <= both.nbytes(fields)
    for k in range(len(specs)):
        step(bands, group, k + 1, skip={k}, edge=how[1])


@pytest.mark.parametrize("whole_rows", [False, True])
def test_the_price_covers_what_the_bands_hold(monkeypatch, whole_rows):
    fields = [wb.Field(int(np.prod(lead, dtype=int)), face, 4) for lead, face, _ in FIELDS.values()]
    row = wb.Row("g", lambda cfg: cfg.on, lambda cfg, halo: cfg.reach, lambda cfg: 0, lambda cfg: fields, whole_rows)
    monkeypatch.setattr(wb, "ROWS", (row,))
    for name in ("even", "balanced", "aligned", "one row", "one column"):
        specs = plan(name)
        first = specs[0]
        for reach in (None, 5):
            cfg = SimpleNamespace(on=True, reach=reach, nx=first.nx, ny=first.ny)
            held = wb.Layout(specs, reach, 0, whole_rows).nbytes(fields)
            priced = wb.price(cfg, first.halo, first.cnx, first.cny)
            assert held <= priced <= (1.01 if reach is None else 1.3) * held, (name, reach)
            assert priced <= wb.price(cfg, first.halo) or name == "even"
            assert wb.for_run(cfg, specs, np).groups["g"].layout.useful
        assert wb.price(cfg, first.halo, first.nx, first.ny) == 0
        assert wb.for_run(cfg, specs[:1], np) is None
        assert wb.price(SimpleNamespace(on=False, nx=90, ny=90), first.halo, 60, 60) == 0
    # Its last windows lie almost wholly over their neighbours: more than the price, so no bands.
    specs = plan("last ones short")
    assert wb.for_run(SimpleNamespace(on=True, reach=None, nx=specs[0].nx, ny=specs[0].ny), specs, np) is None


def test_the_groups_are_found_for_the_window_s_own_buffer_only():
    bands = wb.WindowBands(plan("balanced"), {"g": (None,)}, xp=np)
    mine, other = object(), object()
    assert window_share.group("g", mine) is None
    with bands.window(0, mine):
        assert window_share.group("g", mine) is bands.groups["g"]
        assert window_share.group("g", other) is None and window_share.group("another", mine) is None
    assert window_share.group("g", mine) is None


def test_an_older_step_or_another_call_is_never_read():
    bands = wb.WindowBands(plan("balanced"), {"g": (None,)}, xp=np)
    group = bands.groups["g"]
    step(bands, group)
    bands.begin()
    with bands.window(4):
        assert group.part().whole
    with bands.window(0):
        arrays = {"mass": truth(bands.specs[0], FIELDS["mass"])}
        group.part("due")
        group.paste(arrays)
        group.keep(arrays)
        # A second call of the same window has no bands: the ones there are the first call's.
        assert group.part("due").whole
        group.keep({"mass": arrays["mass"] * 0})
    with bands.window(1):
        assert group.part("refresh").whole
    with bands.window(1):
        assert group.part("due").left == 36
        group.paste(arrays)
        assert arrays["mass"][0, 0, 0] == truth(bands.specs[1], FIELDS["mass"])[0, 0, 0]


def test_a_step_that_stops_leaves_nothing_behind():
    bands = wb.WindowBands(plan("balanced"), {"g": (None,)}, xp=np)
    group = bands.groups["g"]
    arrays = {"mass": truth(bands.specs[0], FIELDS["mass"])}
    with bands.window(0):
        group.part()
        group.keep(arrays)
    with pytest.raises(KeyError), bands.window(1):
        raise KeyError
    with bands.window(1):
        assert group.part().whole


def test_calls_out_of_order_are_named():
    bands = wb.WindowBands(plan("balanced"), {"g": (None,)}, xp=np)
    group = bands.groups["g"]
    arrays = {"mass": truth(bands.specs[0], FIELDS["mass"])}
    with pytest.raises(wb.BandError, match="no window"):
        group.part()
    with bands.window(0):
        with pytest.raises(wb.BandError, match="part"):
            group.keep(arrays)
        group.part()
        group.keep(arrays)
    with bands.window(1):
        group.part()
        with pytest.raises(wb.BandError, match="keep before paste"):
            group.keep(arrays)
        with pytest.raises(wb.BandError, match="no earlier window kept other"):
            group.paste({"other": arrays["mass"]})
        with pytest.raises(wb.BandError, match="no field of a window"):
            group.paste({"mass": arrays["mass"][:, 1:]})


def test_the_columns_left_out_are_spoiled_until_they_arrive():
    bands = wb.WindowBands(plan("balanced"), {"g": (None,)}, xp=np)
    group = bands.groups["g"]
    first, second = (truth(s, FIELDS["mass"]) for s in bands.specs[:2])
    with bands.window(0):
        group.part()
        group.blank({"mass": first})
        assert np.isfinite(first).all()
        group.keep({"mass": first})
    with bands.window(1):
        part = group.part()
        group.blank({"mass": second})
        assert np.isnan(second[..., :part.left]).all() and np.isfinite(second[..., part.left:]).all()
        group.paste({"mass": second})
        np.testing.assert_array_equal(second, truth(bands.specs[1], FIELDS["mass"]))


def test_a_plan_that_is_no_lattice_is_stepped_without_bands():
    specs = plan("balanced")
    for odd in (specs[::-1], specs[1:], specs[:1]):
        bands = wb.WindowBands(odd, {"g": (None,)}, xp=np)
        group = bands.groups["g"]
        assert not group.layout.useful and group.layout.nbytes([wb.Field()]) == 0
        assert step(bands, group) == sum(s.cnx * s.cny for s in odd)


def test_each_window_waits_for_the_copies_of_the_window_before_it():
    """Two buffers have two streams. Without the wait a band is read before it is written, or written over too early."""
    said, now = [], {}

    class Stream:
        def __init__(self, name):
            self.name = name

        def record(self):
            said.append(("record", self.name))
            return len(said)

        def wait_event(self, event):
            said.append(("wait", self.name, event))

    streams = Stream("a"), Stream("b")
    xp = SimpleNamespace(empty=np.empty, cuda=SimpleNamespace(get_current_stream=lambda: now["stream"]))
    bands = wb.WindowBands(plan("balanced"), {"g": (None,), "h": (None,)}, xp=xp)
    windows = len(bands.specs)
    for turn in range(2):
        bands.begin()
        for k in range(windows):
            now["stream"] = streams[(turn * windows + k) % 2]
            with bands.window(k):
                for name in ("g", "h"):
                    arrays = {"mass": truth(bands.specs[k], FIELDS["mass"])}
                    group = bands.groups[name]
                    group.part()
                    group.paste(arrays)
                    group.keep(arrays)
    # One record a group and window. Each is waited for once, by the next window, in the other stream.
    records = {at + 1: s for at, s in enumerate(said) if s[0] == "record"}
    waits = [s for s in said if s[0] == "wait"]
    assert len(records) == 2 * 2 * windows and len(waits) == len(records) - 2
    assert len({s[2] for s in waits}) == len(waits)
    assert all(records[event][1] != name for _, name, event in waits)


@pytest.mark.parametrize("spec_zone", [0, 1, 6])
def test_no_group_hands_on_the_rim_radiation_leaves_out(spec_zone):
    """Every other group runs after radiation and reads its fluxes, so it is as wrong on a window's rim."""
    cfg = SimpleNamespace(specified=True, nested=False, open_x=False, open_y=False, spec_zone=spec_zone)
    rim = {row.name: row.edge(cfg) for row in wb.ROWS}
    assert min(rim.values()) >= rim["radiation"] == max(1, spec_zone)
