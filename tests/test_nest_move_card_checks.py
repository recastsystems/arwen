"""The checks of a nest move on the card: the same answers as on the host.

A move copied parent and child to the host and hashed them there four times,
and copied both children's base fields there to compare them, with the card
idle: about half of what a move stopped the model for.
"""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu

from gpuwm.core import nest_relocation as nr
from gpuwm.core import state_tree_digest as tree


def _arrays(seed=3):
    rng = np.random.default_rng(seed)
    return [("u", rng.random((3, 17, 19), dtype=np.float32)),
            ("exact", rng.random((2, 32, 64), dtype=np.float32)),   # two whole leaves
            ("flags", rng.integers(0, 2, (5, 7)).astype(np.bool_)),
            ("tiny", np.arange(3, dtype=np.int8)),
            ("empty", np.empty((0, 4), dtype=np.float32)),
            ("wide", rng.random((41, 53), dtype=np.float64))]


def test_the_reduction_is_plain_sha256_over_leaves_and_headers():
    value = np.arange(5000, dtype=np.float32)
    data = value.tobytes()
    leaves = b"".join(hashlib.sha256(data[at:at + 8192]).digest()
                      for at in range(0, len(data), 8192))
    expected = hashlib.sha256(
        b"sha256-tree-8KiB.v1\0" + b"thp\0float32\0(5000,)\0" + leaves + b"\0")
    assert tree.host_tree_sha256([("thp", value)]) == expected.hexdigest()


def test_a_name_a_shape_an_order_and_one_bit_each_change_the_value():
    arrays = _arrays()
    seen = {tree.host_tree_sha256(arrays)}
    seen.add(tree.host_tree_sha256(arrays[1:] + arrays[:1]))
    seen.add(tree.host_tree_sha256([("v", arrays[0][1])] + arrays[1:]))
    seen.add(tree.host_tree_sha256(
        [("u", arrays[0][1].reshape(17, 3, 19))] + arrays[1:]))
    flipped = arrays[0][1].copy()
    flipped.view(np.uint32)[-1, -1, -1] ^= 1
    seen.add(tree.host_tree_sha256([("u", flipped)] + arrays[1:]))
    assert len(seen) == 5


def test_states_in_host_memory_keep_the_host_digest():
    from gpuwm.ensemble.state_sha import live_state_sha256

    state = SimpleNamespace(u=np.ones((2, 3, 4), np.float32))
    assert tree.digest_for(state) == (live_state_sha256, tree.LEGACY_METHOD)


def _record(**extra):
    return nr.RelocationRecord(
        placement_from=nr.Placement(2, 10, 12, 0),
        placement_to=nr.Placement(2, 11, 12, 1), parent_grid_ratio=3,
        shift_i=3, shift_j=0, overlap_cells=90, child_cells=100,
        null_move=False, parent_state_sha256="a" * 64,
        child_state_sha256_before="b" * 64, child_state_sha256_after="c" * 64,
        donor_alignment={"pass": True}, **extra)


def test_a_record_written_before_the_method_had_a_name_keeps_its_address():
    # Taken from the record as 3.1.4 serialises it.
    old = {
        "contract": "gpuwm-nest-relocation.v1",
        "placement_from": nr.Placement(2, 10, 12, 0).to_json(),
        "placement_to": nr.Placement(2, 11, 12, 1).to_json(),
        "parent_grid_ratio": 3, "shift_child_cells": [3, 0],
        "overlap_cells": 90, "child_cells": 100, "overlap_fraction": 0.9,
        "spin_up_cells": 10, "null_move": False,
        "parent_state_sha256": "a" * 64, "child_state_sha256_before": "b" * 64,
        "child_state_sha256_after": "c" * 64, "donor_alignment": {"pass": True},
        "predecessor_sha256": None}
    read = nr.RelocationRecord.from_json(json.loads(json.dumps(old)))
    assert read.to_json() == old
    assert read.sha256 == _record().sha256
    assert read.sha256 == hashlib.sha256(nr._canonical(old)).hexdigest()


def test_a_record_names_its_method_and_an_unknown_key_is_still_refused():
    named = _record(state_digest_method=tree.METHOD)
    assert named.to_json()["state_digest_method"] == "sha256-tree-8KiB.v1"
    assert named.sha256 != _record().sha256
    assert nr.RelocationRecord.from_json(named.to_json()) == named
    with pytest.raises(nr.RelocationRefusal, match="does not know"):
        nr.RelocationRecord.from_json({**named.to_json(), "other": 1})


@requires_gpu
def test_the_card_gives_the_hosts_value():
    import cupy as cp

    arrays = _arrays()
    on_card = [(name, cp.asarray(value)) for name, value in arrays]
    assert tree.card_tree_sha256(on_card) == tree.host_tree_sha256(arrays)
    # A byte address that is no word address, and a view with gaps.
    raw = np.arange(20001, dtype=np.uint8)
    base = cp.asarray(raw)
    odd = [("odd", base[3:]), ("gaps", base[:20000].reshape(100, 200)[:, 5:50])]
    assert tree.card_tree_sha256(odd) == tree.host_tree_sha256(
        [("odd", raw[3:]), ("gaps", raw[:20000].reshape(100, 200)[:, 5:50])])
    for nbytes in (1, 54, 55, 56, 57, 63, 64, 65, 8191, 8192, 8193, 16384):
        assert tree.card_tree_sha256([("n", base[:nbytes])]) == \
            tree.host_tree_sha256([("n", raw[:nbytes])]), nbytes


@requires_gpu
def test_the_card_sees_one_written_bit_of_a_state():
    import cupy as cp

    state = SimpleNamespace(u=cp.ones((4, 50, 61), np.float32),
                            thp=cp.zeros((4, 50, 60), np.float32))
    digest, method = tree.digest_for(state)
    assert method == tree.METHOD
    before = digest(state)
    assert digest(state) == before
    state.thp.view(cp.uint32)[3, 49, 59] = 0x80000000   # -0.0 equals 0.0
    assert digest(state) != before


@requires_gpu
def test_window_counts_equal_the_hosts():
    import cupy as cp

    from gpuwm.core.card_compare import comparable, window_mismatches

    rng = np.random.default_rng(5)
    pairs, expected = [], []
    for shape in ((6, 40, 31), (40, 32), (7, 41, 31)):
        a = rng.random(shape, dtype=np.float32)
        window_a = (slice(9, shape[-2]), slice(0, shape[-1] - 3))
        window_b = (slice(0, shape[-2] - 9), slice(3, shape[-1]))
        b = rng.random(shape, dtype=np.float32)
        b[(..., *window_b)] = a[(..., *window_a)]
        changed = rng.random(shape) < 0.01
        b[changed] = -b[changed]
        b[(..., 0, 3)] = np.nan
        x = cp.asarray(a), cp.asarray(b)
        assert comparable(*x)
        pairs.append((*x, window_a, window_b))
        expected.append(int(np.count_nonzero(
            a[(..., *window_a)].view(np.uint32) != b[(..., *window_b)].view(np.uint32))))
    assert min(expected) > 0
    assert window_mismatches(pairs) == expected


@requires_gpu
def test_alignment_and_changed_base_read_the_same_on_card_and_host():
    import cupy as cp

    from gpuwm.ingest.relocation_init import relocation_base_changed_cells

    ny, nx = 48, 45
    plan = nr.plan_relocation(
        placement_from=nr.Placement(2, 10, 12, 0),
        placement_to=nr.Placement(2, 12, 11, 1), parent_grid_ratio=3,
        child_nx=nx, child_ny=ny)
    ground = np.random.default_rng(9).random((5, ny + 20, nx + 20), np.float32)

    def child(j, i):
        cut = ground[:, j:j + ny, i:i + nx]
        return {**{name: cut[:4].copy() for name in ("pb", "alb", "thb", "thp")},
                "phb": cut.copy(), "php": cut.copy(),
                "mub2d": cut[0].copy(), "mup": cut[0].copy()}

    old, new = child(10, 10), child(10 + plan.shift_j, 10 + plan.shift_i)
    for planted in (False, True):
        if planted:
            new["phb"][4, 20, 20] = np.nextafter(new["phb"][4, 20, 20], 2, dtype=np.float32)
        verdicts = []
        for put in (np.asarray, cp.asarray):
            source, target = (SimpleNamespace(**{k: put(v) for k, v in fields.items()})
                              for fields in (old, new))
            verdicts.append([nr.donor_alignment_check(
                source_state=source, target_state=target, plan=plan, frame_width=width)
                for width in (0, 10)] + [relocation_base_changed_cells(source, target, plan)])
        assert verdicts[0] == verdicts[1]
        assert verdicts[0][0]["pass"] is not planted
        assert verdicts[0][2]["php"] == int(planted)


def test_the_base_state_of_a_move_is_the_same_on_one_core_and_on_all():
    from gpuwm.ingest.real import _make_real_base
    from gpuwm.core.grid import make_vertical_coord

    coord = make_vertical_coord(12, eta_levels=np.linspace(1.0, 0.0, 13) ** 1.2, hybrid_opt=2, etac=0.2)
    terrain = 900.0 * np.random.default_rng(2).random((61, 47))
    one, many = (_make_real_base(coord, terrain, 5000.0, 290.0, 2,
                                 column_workers=workers) for workers in (1, 5))
    for name in ("mub", "pb", "alb", "thb", "phb"):
        assert getattr(one, name).tobytes() == getattr(many, name).tobytes(), name
