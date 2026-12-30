"""The rain totals of ground a nest reaches after the run began: the parent's, as WRF fills it.

WRF 4.6.1 Registry.EM_COMMON gives RAINC, RAINSH and RAINNC ``rh01du``, SNOWNC, GRAUPELNC, HAILNC and the
``prec_acc_dt`` totals ``rhdu``: the ``d`` is the interpolation from the parent at a move and at a nest's start inside
the run, with feedback or without.
"""
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.core.nest_relocation import Placement, plan_relocation

NEST, PARENT = 12, 20


def _run(**keys):
    return RunConfig(nx=NEST, ny=NEST, nz=4, dx=3000., dy=3000., ztop=20000., dt=10., run_seconds=3600., nested=True,
                     **keys)


@dataclass(frozen=True)
class _Domain:
    run: RunConfig
    grid_id: int = 2
    parent_grid_ratio: int = 3
    i_parent_start: int = 7
    j_parent_start: int = 6


def _plane(seed, n=PARENT):
    return np.random.default_rng(seed).random((n, n), np.float32) * 10 + 1


def _parent(road, totals, rainsh=None):
    """A parent whole, or in tiles: there its state still holds the arrays of the run's start."""
    cfg = SimpleNamespace(run=SimpleNamespace(nx=PARENT, ny=PARENT))
    fields = {} if rainsh is None else {"rainsh": rainsh}
    if road == "whole":
        return SimpleNamespace(cfg=cfg, state=SimpleNamespace(
            existing_scratch=totals.get, physics=SimpleNamespace(fields=fields)))
    store = {**{"scratch/" + name: value for name, value in totals.items()},
             **{"fields/" + name: value for name, value in fields.items()}}
    old = {name: np.zeros_like(value) for name, value in totals.items()}
    state = SimpleNamespace(existing_scratch=old.get, physics=SimpleNamespace(fields={}))
    if road == "facade":
        state._canonical_store = store
    else:
        state._streamed_domain = SimpleNamespace(read_store=lambda: store, store=store)
    return SimpleNamespace(cfg=cfg, state=state)


def _on_the_nest(parent, domain, value):
    from gpuwm.core.nest_interp import register_nest, sint
    return sint(value, register_nest(
        nri=3, nrj=3, i_parent_start=domain.i_parent_start, j_parent_start=domain.j_parent_start,
        child_nx=NEST, child_ny=NEST, parent_nx=PARENT, parent_ny=PARENT, stagger="", wrapper="interp"))


def _move():
    return plan_relocation(placement_from=Placement(2, 5, 6), placement_to=Placement(2, 7, 6), parent_grid_ratio=3,
                           child_nx=NEST, child_ny=NEST)


@pytest.mark.parametrize("road", ["whole", "tiles", "facade"])
def test_a_moved_nest_holds_the_parents_rain_on_new_ground(road):
    """THE DEFECT: the default started new ground at zero, and a parent in tiles was read off the arrays of its start."""
    from gpuwm.core.nest_accumulation import relocate
    from gpuwm.core.physics_continuation import shift_continuation
    totals = {"mp_rainnc": _plane(1), "mp_snownc": _plane(2), "prec_acc_nc": _plane(3)}
    parent, domain = _parent(road, totals), _Domain(_run())
    own = {name: _plane(9, NEST) for name in totals}
    archive, strip, receipt = relocate({}, own, _move(), 1, parent, domain)
    assert archive == {} and receipt["seeded"] == sorted(totals)
    moved = shift_continuation(own, _move(), strip=strip, ring=1)
    for name, value in totals.items():
        want = _on_the_nest(parent, domain, value)
        np.testing.assert_array_equal(moved[name][:, NEST - 6:], want[:, NEST - 6:])
        # The kept ground keeps its own but for the old rim, where no rain was made.
        np.testing.assert_array_equal(moved[name][1:-1, :NEST - 7], own[name][1:-1, 6:NEST - 1])
        np.testing.assert_array_equal(moved[name][1:-1, NEST - 7], want[1:-1, NEST - 7])


@pytest.mark.parametrize("road", ["whole", "tiles"])
def test_rain_of_a_scheme_the_nest_does_not_run_is_in_its_rainnc(road):
    from gpuwm.core.physics_continuation import SHALLOW_RAIN, parent_strip_accumulations
    totals, shallow, domain = {"mp_rainnc": _plane(1), "cu_rainc": _plane(2)}, _plane(3), _Domain(_run())
    parent = _parent(road, totals, rainsh=shallow)
    grid, deep, thin = (_on_the_nest(parent, domain, value) for value in (*totals.values(), shallow))
    strip, receipt = parent_strip_accumulations(parent, domain, ["mp_rainnc"])
    np.testing.assert_array_equal(strip["mp_rainnc"], grid + deep + thin)
    assert receipt["convective_in_rainnc"] and receipt["shallow_in_rainnc"]
    strip, receipt = parent_strip_accumulations(parent, domain, ["mp_rainnc", "cu_rainc", SHALLOW_RAIN])
    for name, want in (("mp_rainnc", grid), ("cu_rainc", deep), (SHALLOW_RAIN, thin)):
        np.testing.assert_array_equal(strip[name], want)
    assert not receipt["convective_in_rainnc"] and not receipt["shallow_in_rainnc"]


@pytest.mark.parametrize("nest_road", ["whole", "tiles"])
@pytest.mark.parametrize("nest_only", [False, True])
def test_a_nest_that_starts_inside_the_run_takes_the_parents_rain(nest_road, nest_only):
    from gpuwm.core.physics_continuation import seed_birth_accumulations
    totals, domain = {"mp_rainnc": _plane(1)}, _Domain(_run(nest_accumulation_archive=nest_only))
    parent, rain = _parent("whole", totals), np.zeros((NEST, NEST), np.float32)
    if nest_road == "whole":
        state = SimpleNamespace(existing_scratch={"mp_rainnc": rain}.get)
    else:
        def read_only():
            raise AssertionError("the nest's next step does not take up what is written there")
        state = SimpleNamespace(existing_scratch={"mp_rainnc": np.zeros_like(rain)}.get, _streamed_domain=SimpleNamespace(
            store={"scratch/mp_rainnc": rain}, read_store=read_only))
    receipt = seed_birth_accumulations(state, parent, domain)
    assert receipt["event"] == "birth"
    np.testing.assert_array_equal(rain, 0. if nest_only else _on_the_nest(parent, domain, totals["mp_rainnc"]))


def test_feedback_after_a_move_leaves_the_parents_rain(monkeypatch):
    """A 1:3 nest moves by two cells of its parent. The mean of the filled cells goes back over the parent's own total:
    with the parent's rain on the new ground it stays what it was, from zero it fell by all of it."""
    from gpuwm.core.nest_accumulation import relocate
    from gpuwm.core.physics_continuation import shift_continuation
    # A linear field is given back exactly by the interpolation and its mean.
    rain = np.broadcast_to(np.arange(PARENT, dtype=np.float32) + 4, (PARENT, PARENT)).copy()
    parent, own = _parent("whole", {"mp_rainnc": rain}), {"mp_rainnc": np.zeros((NEST, NEST), np.float32)}
    fell = {}
    for nest_only in (False, True):
        domain = _Domain(_run(nest_accumulation_archive=nest_only))
        _, strip, _ = relocate({}, own, _move(), 1, parent, domain)
        nest = shift_continuation(own, _move(), strip=strip, ring=1)["mp_rainnc"]
        mean = nest.reshape(4, 3, 4, 3).mean(axis=(1, 3))
        # Parent column 9 (0-based 8) is new ground inside the feedback window.
        fell[nest_only] = float(np.abs(rain[6, 8] - mean[1, 2]))
    assert fell[False] < 1e-4 and fell[True] == rain[6, 8]


def test_tiles_take_another_rain_rule_between_two_steps():
    from gpuwm.core.adaptive_clock import live_changes
    for before in (False, True):
        run = _run(nest_accumulation_archive=before)
        now = replace(run, nest_accumulation_archive=not before)
        assert live_changes(run, now) == ({"nest_accumulation_archive"}, set()) and live_changes(run, run) == (set(), set())
        assert live_changes(run, replace(now, dt=run.dt / 2, dx=1.0))[1] == {"dx"}


@pytest.mark.gpu
@pytest.mark.parametrize("size", [1.0, 1e-12, 1e-31, 1e-37])
def test_a_parent_in_tiles_gives_the_words_of_one_on_the_card(size):
    """Down to totals of which the card drops the last part: a snow total is often a leftover far below 1e-30 mm."""
    cp = pytest.importorskip("cupy")
    from gpuwm.core.physics_continuation import parent_strip_accumulations
    snow = (_plane(3) * np.float64(size)).astype(np.float32)
    snow[::3, ::2] = 0.0
    snow[4, 5] *= np.float32(1e6)
    domain = _Domain(_run())
    words = [parent_strip_accumulations(_parent(road, {"mp_snownc": value}), domain, ["mp_snownc"])[0]["mp_snownc"]
             for road, value in (("whole", cp.asarray(snow)), ("tiles", snow))]
    assert words[0].any()
    assert words[0].tobytes() == words[1].tobytes()


def _other_totals(road, *, bucket_j=-1.0, counts=None, strict=False, window=None, monkeypatch=None):
    """A nest's radiation and melted-snow totals after its start, beside the parent's on its ground."""
    import gpuwm.numerics
    from gpuwm.core.physics_continuation import seed_other_totals
    if monkeypatch is not None:
        monkeypatch.setattr(gpuwm.numerics, "is_strict", lambda: strict)
    domain = _Domain(_run(bucket_mm=1.0, bucket_j=bucket_j) if bucket_j > 0 else _run())
    longwave, melted = _plane(5) * 1e6, _plane(6)
    land = np.ones((PARENT, PARENT), np.float32)
    parent = _parent("whole", {} if counts is None else {"i_aclwdnb": counts})
    parent.cfg.run = SimpleNamespace(nx=PARENT, ny=PARENT, bucket_mm=domain.run.bucket_mm, bucket_j=domain.run.bucket_j)
    parent.state.physics.fields.update(aclwdnb=longwave, acsnom=melted, xland=land)
    shape = (NEST, NEST) if window is None else tuple(part.stop - part.start for part in window)
    fields = {"aclwdnb": np.zeros(shape, np.float32), "acsnom": np.zeros(shape, np.float32),
              "achfx": np.zeros(shape, np.float32), "xland": np.ones(shape, np.float32)}
    counter = np.zeros(shape, np.int32)
    if road == "whole":
        state = SimpleNamespace(existing_scratch={"i_aclwdnb": counter}.get, physics=SimpleNamespace(fields=fields))
    else:
        state = SimpleNamespace(existing_scratch={}.get, _streamed_domain=SimpleNamespace(store={
            "scratch/i_aclwdnb": counter, **{"fields/" + name: value for name, value in fields.items()}}))
    seed_other_totals(state, parent, domain, window=window)
    return domain, parent, longwave, fields, counter


@pytest.mark.parametrize("road", ["whole", "tiles"])
def test_a_nest_that_starts_inside_the_run_takes_the_parents_radiation_and_melted_snow(road):
    domain, parent, longwave, fields, counter = _other_totals(road)
    np.testing.assert_array_equal(fields["aclwdnb"], _on_the_nest(parent, domain, longwave))
    assert fields["acsnom"].min() >= 1 and not fields["achfx"].any() and not counter.any()


def test_a_slab_of_the_nest_takes_the_words_of_the_whole_nest():
    window = slice(2, 9), slice(0, NEST)
    whole, slab = _other_totals("whole")[3], _other_totals("whole", window=window)[3]
    for name in ("aclwdnb", "acsnom"):
        assert slab[name].tobytes() == whole[name][window].tobytes()


def test_radiation_the_parent_emptied_into_its_counter_is_the_nests_too(monkeypatch):
    """Default numerics put the whole total in the amount; strict numerics keep the counter apart, as WRF does."""
    counts = np.arange(PARENT * PARENT, dtype=np.int32).reshape(PARENT, PARENT) % 7
    domain, parent, longwave, fields, counter = _other_totals("whole", bucket_j=1e6, counts=counts, monkeypatch=monkeypatch)
    np.testing.assert_array_equal(fields["aclwdnb"], _on_the_nest(
        parent, domain, longwave + counts.astype(np.float32) * np.float32(1e6)))
    assert not counter.any()
    domain, parent, longwave, fields, counter = _other_totals(
        "whole", bucket_j=1e6, counts=counts, strict=True, monkeypatch=monkeypatch)
    np.testing.assert_array_equal(fields["aclwdnb"], _on_the_nest(parent, domain, longwave))
    assert counter[0, 0] == counts[5, 6] and counter[5, 7] == counts[6, 8]


def test_strict_numerics_move_the_rain_counter_with_the_amount(monkeypatch):
    import gpuwm.numerics
    from gpuwm.core.nest_accumulation import relocate
    from gpuwm.core.physics_continuation import shift_continuation
    monkeypatch.setattr(gpuwm.numerics, "is_strict", lambda: True)
    counts = np.arange(PARENT * PARENT, dtype=np.int32).reshape(PARENT, PARENT) % 5 + 1
    parent, domain = _parent("whole", {"mp_rainnc": _plane(1), "i_rainnc": counts}), _Domain(_run(bucket_mm=2.0))
    parent.cfg.run = SimpleNamespace(nx=PARENT, ny=PARENT, bucket_mm=2.0, bucket_j=-1.0)
    own = {"mp_rainnc": np.zeros((NEST, NEST), np.float32), "i_rainnc": np.full((NEST, NEST), 9, np.int32)}
    _, strip, _ = relocate({}, own, _move(), 1, parent, domain)
    moved = shift_continuation(own, _move(), strip=strip, ring=1)["i_rainnc"]
    assert moved.dtype == np.int32 and moved[4, 2] == 9          # kept ground
    assert moved[4, 10] == counts[6, 9]                          # new ground: the parent cell it lies in
    # A nest without a cumulus scheme has no counter for the parent's RAINC: its buckets are in the amount.
    convective = _parent("whole", {"cu_rainc": _plane(2), "i_rainc": counts})
    convective.cfg.run = parent.cfg.run
    _, strip, receipt = relocate({}, own, _move(), 1, convective, domain)
    assert receipt["convective_in_rainnc"] and "i_rainnc" not in strip
    np.testing.assert_array_equal(strip["mp_rainnc"], _on_the_nest(
        convective, domain, _plane(2) + counts.astype(np.float32) * np.float32(2.0)))


def test_a_move_takes_the_parents_radiation_with_its_emptied_buckets(monkeypatch):
    import gpuwm.numerics
    from gpuwm.ingest.moved_ground import ParentGround
    monkeypatch.setattr(gpuwm.numerics, "is_strict", lambda: False)
    use = np.full((PARENT, PARENT), 5, np.int32)
    counts = np.full((PARENT, PARENT), 3, np.int32)
    parent = _parent("whole", {"i_aclwdnb": counts})
    parent.state.physics.fields.update(aclwdnb=np.full((PARENT, PARENT), 4e5, np.float32))
    parent.state.ht = np.zeros((PARENT, PARENT), np.float32)
    ground = ParentGround(_Domain(_run(bucket_mm=1.0, bucket_j=1e6)), parent, {"LU_INDEX": np.full((NEST, NEST), 5, np.int32),
        "HGT_M": np.zeros((NEST, NEST), np.float32)}, {"LU_INDEX": use, "HGT_M": np.zeros((PARENT, PARENT), np.float32)},
        {"ISWATER": 17, "ISLAKE": 21, "ISICE": 15}, new=np.ones((NEST, NEST), bool))
    target = np.zeros((NEST, NEST), np.float32)
    assert ground.fill("aclwdnb", target)
    np.testing.assert_allclose(target, 3.4e6, rtol=1e-6)
