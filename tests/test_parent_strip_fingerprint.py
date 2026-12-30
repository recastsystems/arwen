"""The setup fingerprint of a child on a parent strip: quick to make, and as strict as before.

Breakage it prevents: a run's first checkpoint rebuilt every edge table of the
run to fingerprint it, and the card stood still for three minutes on 1040 of
them. A fingerprint of the strip's own checksums is quick, but it must refuse
what the old one refused, and a run stopped by 3.1.1 must still go on.
"""
from dataclasses import replace
from datetime import datetime
from functools import partial
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import offline_child as oc
from gpuwm import parent_strip as ps
from gpuwm.io import restart
from gpuwm.state_serialization_contract import STRIP_RECORDS_FINGERPRINT, setup_fingerprint
from test_offline_child import _history, _mp28_child_config, _physics_binding
from test_restart import _external_mirror, _fill_setup, _shim_state

RECORDS, WIDTH = 6, 5
every_table = partial(setup_fingerprint, every_table=True)  # the one 3.1.1 wrote


def _parts(folder, *, mp=10, stride=60, corner=(6, 5), frame=None):
    """A start frame and the strip beside it. Rain without a drop count comes with record 4."""
    folder.mkdir()
    cfg = replace(_mp28_child_config(mp=mp), nx=36, ny=30, run_seconds=(RECORDS - 1) * stride * 5.)
    placement = oc.OfflineChildPlacement(28, 26, 36, 30, 3, *corner)
    start = datetime(2023, 3, 31, 21)
    path = folder / "wrfout_d01"
    _history(path, start, ny=26, nx=28, mp=mp)
    import netCDF4
    with netCDF4.Dataset(path, "a") as data:
        data["T"][:] = data["T"][:] + .1 * np.arange(28) + .07 * np.arange(26)[:, None]
        if frame is not None:
            frame(data)
    writer = ps._Writer(folder, cfg, placement, WIDTH, start, 0, stride)
    with oc._ParentHistory(path) as data:
        first = {name: oc._read_record(data, name) for name, *_ in writer.layout}
    for number in range(RECORDS):
        fields = {name: value + np.float32(number if name in ("T", "U", "V", "MU") else
                                           1e-3 if name == "QRAIN" and number > 3 else 0)
                  for name, value in first.items()}
        writer.capture(fields, number * stride)
    writer.close(True)
    contract = ps.initial_strip_history(path, _physics_binding(folder, mp=mp), stride * 5.)
    return cfg, placement, contract, writer.path


def _state(parts, monkeypatch, cfg=None, geography=None):
    base, placement, contract, _ = parts
    cfg = cfg or base
    state = _shim_state(cfg, monkeypatch)
    _fill_setup(state)
    state._lateral_boundary_device = _external_mirror(bound=True)
    strip = ps.select_strip("auto", contract, placement, cfg)
    state.lateral_boundaries = ps.strip_boundaries(
        strip, contract, placement, backend="cpu", child_cfg=cfg, geography=geography,
        target_mp_physics=cfg.mp_physics)[0].boundaries
    return state


def _write(path, state, cfg, *, old=False):
    state.elapsed_seconds, state.thp[...] = 300., 3.
    with pytest.MonkeyPatch.context() as patch:
        if old:
            patch.setattr(restart, "setup_fingerprint", every_table)
        restart.write_restart(path, state, cfg)
    return path


def _stored(path):
    return restart.read_restart_header(path)["setup_fingerprint"]


def _change(path, number, *, index):
    """Warm the lowest level of one record, or damage it and leave the file's index alone."""
    header, data = ps._header(path), path.read_bytes()
    packed = [data[pos:pos + size] for _, pos, size, _ in header["index"]]
    if not index:
        end = header["index"][number][1] + len(packed[number])
        path.write_bytes(data[:end - 1] + bytes([data[end - 1] ^ 1]) + data[end:])
        return
    coords = ps._coordinates(oc.OfflineChildPlacement(**header["placement"]), header["width"])
    layout = list(ps._layout(ps._inventory(header["mp"], header["moist"]), coords, header["nz"]))
    assert layout[0][0] == "T"
    values = ps._decode(packed[number], layout[-1][-1].stop).copy()
    values[:len(coords[""])] += np.float32(.01)
    packed[number] = ps._encode(values)
    rows, at = [], 0
    for row, payload in zip(header["index"], packed):
        rows.append([row[0], at, len(payload), hashlib.sha256(payload).hexdigest()])
        at += len(payload)
    text = json.dumps(dict(header, index=rows), separators=(",", ":")).encode()
    path.write_bytes(b"".join(packed) + text + ps._TRAILER.pack(
        len(text), hashlib.sha256(text).digest(), ps._MAGIC))


@pytest.fixture
def built(monkeypatch):
    """The numbers of the edge tables built, in order."""
    numbers, build = [], ps._Intervals._build
    monkeypatch.setattr(ps._Intervals, "_build",
                        lambda self, i: numbers.append(i) or build(self, i))
    return numbers


def test_a_checkpoint_of_3_1_1_goes_on_and_so_does_the_next_one(tmp_path, monkeypatch, built):
    parts = _parts(tmp_path / "parent")
    cfg = parts[0]
    old = _write(tmp_path / "old.npz", _state(parts, monkeypatch), cfg, old=True)
    assert len(_stored(old)) == 64

    live = _state(parts, monkeypatch)
    built.clear()
    restart.restore_restart(old, live, cfg)
    assert live.elapsed_seconds == 300. and (live.thp == 3.).all()
    # Table 0 is still held, and the run goes on in table 1.
    assert sorted(built) == [1, 1, 2, 3, 4], "each table once"

    built.clear()
    second = _write(tmp_path / "second.npz", live, cfg)
    assert _stored(second).startswith(STRIP_RECORDS_FINGERPRINT)
    again = _state(parts, monkeypatch)
    assert built == [0], "a checkpoint builds no table"
    restart.restore_restart(second, again, cfg)
    assert built == [0, 1], "a restart from it builds only the one the run goes on in"
    assert (again.thp == 3.).all()


@pytest.mark.parametrize("index", [True, False], ids=["index-follows", "index-left"])
@pytest.mark.parametrize("old", [True, False], ids=["checkpoint-3.1.1", "checkpoint-now"])
def test_a_strip_that_differs_late_is_refused(tmp_path, monkeypatch, old, index):
    parts = _parts(tmp_path / "parent")
    cfg, strip = parts[0], parts[-1]
    path = _write(tmp_path / "state.npz", _state(parts, monkeypatch), cfg, old=old)
    _change(strip, RECORDS - 1, index=index)
    live = _state(parts, monkeypatch)
    live.thp[...] = -2.
    with pytest.raises(restart.RestartMismatchError,
                       match="different model setup" if index else "corrupt parent strip record"):
        restart.restore_restart(path, live, cfg)
    assert (live.thp == -2.).all(), "refused before anything was overwritten"


def _peak(data):
    data["QCLOUD"][0, 0, 24, 26] = 2e-3  # far from the child


def _ground(data):
    data["MUB"][:] = data["MUB"][:] + 8.


@pytest.mark.parametrize("change", [
    dict(strip=dict(stride=48)), dict(strip=dict(corner=(7, 5))), dict(strip=dict(frame=_ground)),
    dict(cfg=dict(hydrometeor_handover_numbers=False)), dict(cfg=dict(run_seconds=1200.)),
    dict(zone=dict(relax_zone=3)), dict(zone=dict(spec_zone=2))],
    ids=["times", "place", "start-frame", "setting-of-late-rain", "length", "relax", "specified"])
def test_both_fingerprints_notice(tmp_path, monkeypatch, change):
    def prints(name, *, strip={}, cfg={}, zone={}):
        parts = _parts(tmp_path / name, **strip)
        state = _state(parts, monkeypatch, replace(parts[0], **cfg))
        state.lateral_boundaries = replace(state.lateral_boundaries, **zone)
        return setup_fingerprint(state), every_table(state), state.lateral_boundaries.intervals

    now, before, tables = prints("one")
    same = prints("two")
    assert (now, before) == same[:2], "the same files made twice have the same fingerprints"
    other = prints("three", **change)
    assert other[0] != now and other[1] != before
    if "hydrometeor_handover_numbers" in change.get("cfg", {}):
        assert other[2].first_table == tables.first_table, "only a later table shows it"


def test_a_peak_outside_the_donor_columns_counts(tmp_path, monkeypatch):
    # The clip of interpolation undershoot is scaled by it, in every table.
    plain, peak = (_state(_parts(tmp_path / name, frame=frame), monkeypatch)
                   for name, frame in (("plain", None), ("peak", _peak)))
    one, two = (state.lateral_boundaries.intervals for state in (plain, peak))
    assert one.first_table == two.first_table
    assert [row[3] for row in one.donors.strip.header["index"]] == [
        row[3] for row in two.donors.strip.header["index"]]
    assert setup_fingerprint(plain) != setup_fingerprint(peak)


def test_tables_made_on_a_card_are_told_from_those_made_on_a_processor(tmp_path, monkeypatch):
    parts = _parts(tmp_path / "parent")
    donors = _state(parts, monkeypatch).lateral_boundaries.intervals.donors
    here = donors._identity(parts[1])
    assert donors._identity(parts[1]) == here
    donors.options["backend"] = "cuda"
    assert donors._identity(parts[1]) != here


@pytest.mark.parametrize("old", [True, False], ids=["checkpoint-3.1.1", "checkpoint-now"])
def test_a_longer_run_goes_on_from_a_shorter_one(tmp_path, monkeypatch, built, old):
    parts = _parts(tmp_path / "parent")
    short = replace(parts[0], run_seconds=900.)
    path = _write(tmp_path / "state.npz", _state(parts, monkeypatch, short), short, old=old)
    live = _state(parts, monkeypatch)
    built.clear()
    restart.restore_restart(path, live, parts[0])
    assert (live.thp == 3.).all()
    # Table 1 is the one the run goes on in.
    assert sorted(built) == ([1, 2] if old else [1])
    _change(parts[-1], 2, index=True)
    with pytest.raises(restart.RestartMismatchError, match="different model setup"):
        restart.restore_restart(path, _state(parts, monkeypatch), parts[0])


@pytest.mark.parametrize("ground", [False, True], ids=["parent-ground", "own-ground"])
@pytest.mark.parametrize("mp", [6, 8, 10, 16, 28])
def test_every_setting_the_tables_are_made_with_is_named(tmp_path, monkeypatch, mp, ground):
    parts = _parts(tmp_path / "parent", mp=mp)
    cfg = parts[0]
    state = _state(parts, monkeypatch, cfg, SimpleNamespace(receipt={}) if ground else None)
    donors, read = state.lateral_boundaries.intervals.donors, set()

    class Noted:
        def __getattr__(self, name):
            read.add(name)
            return getattr(cfg, name)

    donors.options["child_cfg"] = Noted()
    for number in range(RECORDS):
        donors.sides(number)
    # A child of another scheme: the conversion itself needs a card, its settings do not.
    oc._offline_transition_contract(6 if mp != 6 else 10, mp, morr_rimed_ice=1 if mp == 6 else None,
                                    hail_opt=None, child_cfg=Noted())
    assert {"hypsometric_opt", "mp_physics", "wdm6_ccn_conc"} <= read
    # The closure's own key counts as its answer, which an exact run changes too; so does the child's vertical
    # coordinate, which is named only where it is not the parent's.
    assert read - set(ps._TABLE_SETTINGS) <= {"hydrometeor_handover_numbers", "hybrid_opt", "etac"}


def test_a_childs_own_vertical_coordinate_is_named(tmp_path, monkeypatch):
    parts = _parts(tmp_path / "parent")
    path = _write(tmp_path / "state.npz", _state(parts, monkeypatch), parts[0])
    other = replace(parts[0], etac=0.3)
    with pytest.raises(restart.RestartMismatchError):
        restart.restore_restart(path, _state(parts, monkeypatch, other), other)
    # The tables' own name for it, apart from the checkpoint's list of settings.
    donors = [_state(parts, monkeypatch, cfg).lateral_boundaries.intervals.donors for cfg in (parts[0], other)]
    assert donors[0].identity != donors[1].identity


@pytest.mark.parametrize("mp", [5, 95])
def test_a_rimed_start_goes_on_whether_or_not_its_first_frame_was_held(tmp_path, monkeypatch, mp):
    """The rime factor belongs to the start. In the tables' identity it stood only where the frame was held (over 2 s old)."""
    from gpuwm import child_inputs

    monkeypatch.setattr(child_inputs, "_settled", lambda info: True)

    def rimed(data):
        for name, value in {"F_RIMEF_PHY": 1.5, **({"CWM": 1e-3} if mp == 95 else {})}.items():
            if name not in data.variables:
                data.createVariable(name, "f4", data["T"].dimensions)
            data[name][:] = value

    parts = _parts(tmp_path / "parent", mp=mp, frame=rimed)
    cfg, placement, contract, _ = parts
    ground = SimpleNamespace(terrain=np.zeros((cfg.ny, cfg.nx)), receipt={})
    options = dict(backend="cpu", child_cfg=cfg, geography=ground, target_mp_physics=mp)
    held = oc.InitialDonors(contract.frames[0].path)
    oc.interpolate_parent_initial_state(contract.frames[0].path, placement, physics_binding=contract.physics_binding,
                                        _initial_donors=held, **options)
    assert oc._RIME in held.state[0]

    def state(donors):
        live = _state(parts, monkeypatch, cfg, ground)
        live.lateral_boundaries = ps.strip_boundaries(
            ps.select_strip("auto", contract, placement, cfg), contract, placement, initial_donors=donors,
            **options)[0].boundaries
        return live

    path = _write(tmp_path / "state.npz", state(None), cfg)
    again = state(held)
    restart.restore_restart(path, again, cfg)
    assert (again.thp == 3.).all()
