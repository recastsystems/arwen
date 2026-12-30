"""Two-way nests with ``bucket_mm``: the child feeds back the rain that fell, on the card and from a streamed store."""
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from gpuwm import numerics
from gpuwm.core.nest_interp import register_nest
from gpuwm.core.nest_physics_feedback import feedback_physics

MM = 10.0


def emptied(total):
    counts = np.floor(total / MM).astype(np.int32)
    return (total - counts * np.float32(MM)).astype(np.float32), counts


def feedback(monkeypatch, *, strict, streamed):
    monkeypatch.setattr(numerics, "is_strict", lambda: strict)
    reg = register_nest(nri=3, nrj=3, i_parent_start=5, j_parent_start=5, child_nx=36, child_ny=33, parent_nx=24,
                        parent_ny=23)
    fell = np.random.default_rng(7).uniform(0, 60, (33, 36)).astype(np.float32)

    def node(total):
        amount, counts = emptied(total)
        run = SimpleNamespace(bucket_mm=MM, spec_zone=1)
        slots = {"mp_rainnc": amount, "i_rainnc": counts}
        if streamed:
            state = SimpleNamespace(_streamed_domain=SimpleNamespace(
                store={"scratch/" + name: value.copy() for name, value in slots.items()}))
        else:
            state = SimpleNamespace(physics=None, _scratch={name: cp.asarray(value) for name, value in slots.items()})
        return SimpleNamespace(cfg=SimpleNamespace(run=run), state=state)

    parent, child = node(np.full((23, 24), 25.0, np.float32)), node(fell)
    child.parent = parent
    coupler = SimpleNamespace(registrations={"m": reg}, feedback_sync_bytes=0, _transaction_chunk_shape=lambda: (8, 9))
    assert feedback_physics(coupler, child) == (("rainnc", "i_rainnc") if strict else ("rainnc",))
    if streamed:
        store = parent.state._streamed_domain.store
        return store["scratch/mp_rainnc"], store["scratch/i_rainnc"], fell
    slots = parent.state._scratch
    return cp.asnumpy(slots["mp_rainnc"]), cp.asnumpy(slots["i_rainnc"]), fell


@pytest.mark.parametrize("streamed", [False, True])
def test_a_two_way_child_feeds_back_the_rain_that_fell(monkeypatch, streamed):
    amount, counts, fell = feedback(monkeypatch, strict=False, streamed=streamed)
    want = fell.reshape(11, 3, 12, 3).mean(axis=(1, 3))
    got = amount + MM * counts
    np.testing.assert_allclose(got[5:14, 5:15], want[1:10, 1:11], atol=1e-4)
    assert amount[5:14, 5:15].max() < MM and counts.dtype == np.int32
    np.testing.assert_array_equal(got[:4], 25.0)


@pytest.mark.parametrize("streamed", [False, True])
def test_strict_numerics_keep_wrfs_mean_of_the_emptied_amounts(monkeypatch, streamed):
    amount, counts, fell = feedback(monkeypatch, strict=True, streamed=streamed)
    want = emptied(fell)[0].reshape(11, 3, 12, 3).mean(axis=(1, 3))
    np.testing.assert_allclose(amount[5:14, 5:15], want[1:10, 1:11], atol=1e-4)
    # Registry.EM_COMMON:1583 gives I_RAINNC copy_fcni, the middle one of the nest's nine cells.
    np.testing.assert_array_equal(counts[5:14, 5:15], emptied(fell)[1].reshape(11, 3, 12, 3)[1:10, 1, 1:11, 1])
    np.testing.assert_array_equal(counts[:4], 2)


@pytest.mark.parametrize("streamed", [False, True])
def test_a_two_way_child_feeds_back_the_radiation_that_arrived(monkeypatch, streamed):
    """``bucket_j``: the parent took the mean of the child's emptied ACSWDNB and kept its own counter."""
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    joule = 1000.0
    reg = register_nest(nri=3, nrj=3, i_parent_start=5, j_parent_start=5, child_nx=36, child_ny=33, parent_nx=24,
                        parent_ny=23)
    arrived = np.random.default_rng(7).uniform(0, 6000, (33, 36)).astype(np.float32)

    def node(total):
        counts = np.floor(total / joule).astype(np.int32)
        amount = (total - counts * np.float32(joule)).astype(np.float32)
        run = SimpleNamespace(bucket_mm=MM, bucket_j=joule, spec_zone=1)
        if streamed:
            state = SimpleNamespace(_streamed_domain=SimpleNamespace(
                store={"fields/acswdnb": amount, "scratch/i_acswdnb": counts}))
        else:
            state = SimpleNamespace(physics=SimpleNamespace(fields={"acswdnb": cp.asarray(amount)}),
                                    _scratch={"i_acswdnb": cp.asarray(counts)})
        return SimpleNamespace(cfg=SimpleNamespace(run=run), state=state)

    parent, child = node(np.full((23, 24), 2500.0, np.float32)), node(arrived)
    child.parent = parent
    coupler = SimpleNamespace(registrations={"m": reg}, feedback_sync_bytes=0, _transaction_chunk_shape=lambda: (8, 9))
    assert feedback_physics(coupler, child) == ("acswdnb",)
    if streamed:
        store = parent.state._streamed_domain.store
        amount, counts = store["fields/acswdnb"], store["scratch/i_acswdnb"]
    else:
        amount, counts = (cp.asnumpy(value) for value in (
            parent.state.physics.fields["acswdnb"], parent.state._scratch["i_acswdnb"]))
    want = arrived.reshape(11, 3, 12, 3).mean(axis=(1, 3))
    got = amount + joule * counts
    np.testing.assert_allclose(got[5:14, 5:15], want[1:10, 1:11], atol=1e-2)
    assert amount[5:14, 5:15].max() < joule and counts.dtype == np.int32
    np.testing.assert_array_equal(got[:4], 2500.0)
