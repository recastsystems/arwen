"""Two-way feedback across a MIXED microphysics edge, on the CPU.

Three refusals stood at coupler construction and two of them are retired
here.  The first said two-way feedback "has no ratified reverse mass/moment
mapping"; the second said it "requires identical active parent/child
prognostic field inventories", which is the same predicate restated, a
mixed pair being exactly a pair whose inventories differ.  Neither was a
missing mapping: ``resolve_microphysics_transition`` resolves ordered edges
over the whole ported matrix, so the reverse edge of any accepted forward
edge resolves too, and the CUDA entry is parameterized by
``(source_mp, target_mp)``, is column-local and already takes
``coupled=False``, which is what a restriction reads.  Only the wiring was
missing.  The THIRD refusal, unequal parent/child nz, is a different item
and still stands: the reverse operator has no vertical mapping.

Why a new file rather than tests/test_feedback.py: that module is marked
``gpu`` in its entirety, because its ``_seed_state`` helper imports cupy at
helper scope and tests/conftest.py's ``_cupy_scope`` marks the whole module
when a non-test helper opens a device (verified: 12 deselected, 0
collected under ``-m "not gpu"``).  A test added there would never run in
the CPU gate.  Nothing in this file imports cupy at any scope.
"""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.core import nest as nest_mod
from gpuwm.core import streaming
from gpuwm.core.clock import DomainClock, DomainTicks
from gpuwm.core.microphysics_transition import (
    MP8_TO_MP18_POLICY, transition_handles_field)
from gpuwm.core.model import FeedbackScratch
from gpuwm.core.nest import NestCoupler
from gpuwm.core.nest_fields import nest_field_kinds
from gpuwm.experiment import DomainConfig


# --------------------------------------------------------------------------
# configuration-only fixtures: the coupler resolves both edges from cfg
# --------------------------------------------------------------------------

def _domain(grid_id, parent_id, *, nx, ny, ratio=1, nz=2, **run_kwargs):
    root = parent_id == 0
    run = RunConfig(
        nx=nx, ny=ny, nz=nz, dx=3000.0 if root else 3000.0 / ratio,
        dy=3000.0 if root else 3000.0 / ratio, ztop=12000.0,
        dt=30.0 if root else 30.0 / ratio, run_seconds=30.0,
        output_interval_s=30.0, grid_id=grid_id,
        specified=root, nested=not root,
        spec_bdy_width=5, spec_zone=1, relax_zone=4, **run_kwargs)
    return DomainConfig(
        grid_id=grid_id, parent_id=parent_id,
        i_parent_start=1 if root else 4,
        j_parent_start=1 if root else 4,
        parent_grid_ratio=1 if root else ratio,
        parent_time_step_ratio=1 if root else ratio,
        history_interval_s=30.0, run=run,
        time_step=30 if root else None)


def _mixed_pair(nx=9, ny=9):
    """An mp=8 parent under an mp=18 child: the pair the first raise named."""
    parent_cfg = _domain(1, 0, nx=14, ny=14, moist=True, moist_cq=True,
                         mp_physics=8)
    child_cfg = _domain(2, 1, nx=nx, ny=ny, ratio=3, moist=True, moist_cq=True,
                        mp_physics=18,
                        nest_microphysics_transition=MP8_TO_MP18_POLICY)
    parent = SimpleNamespace(cfg=parent_cfg)
    return parent, SimpleNamespace(cfg=child_cfg, parent=parent, state=None)


def test_mixed_scheme_feedback_maps_instead_of_refusing():
    """``NestCoupler(child, feedback=1)`` CONSTRUCTS and carries the edge.

    RED before: ValueError matching
    'cross-scheme-feedback-reverse-mapping-unimplemented-v1'.
    """
    from gpuwm.core.microphysics_transition import REVERSE_EDGE_POLICY

    parent, child = _mixed_pair()

    NestCoupler(child, feedback=0)                      # never refused
    coupler = NestCoupler(child, feedback=1)

    reverse = coupler.microphysics_reverse_transition
    assert reverse is not None
    assert reverse.mixed is True
    assert reverse.policy_id == REVERSE_EDGE_POLICY
    # The FORWARD edge is unchanged and still points the other way, so the
    # two are not one contract read twice.
    assert (coupler.microphysics_transition.source_mp_physics,
            coupler.microphysics_transition.target_mp_physics) == (8, 18)
    assert (reverse.source_mp_physics, reverse.target_mp_physics) == (18, 8)


def test_feedback_zero_resolves_no_reverse_edge():
    """The OFF control: a one-way tree pays for no reverse resolution."""
    _parent, child = _mixed_pair()
    assert NestCoupler(child, feedback=0).microphysics_reverse_transition \
        is None


def test_mismatched_inventories_no_longer_refuse_two_way():
    """Different ``nest_field_kinds`` on the two domains is not a refusal.

    RED before: ValueError 'requires identical active parent/child
    prognostic field inventories'.  A dry child under a moist parent is the
    cleanest witness, because the schemes MATCH there -- so this is the
    inventory predicate alone, with the microphysics predicate held out.
    """
    parent_cfg = _domain(1, 0, nx=14, ny=14, moist=True, mp_physics=6)
    child_cfg = _domain(2, 1, nx=9, ny=9, ratio=3, moist=False, mp_physics=6)
    parent = SimpleNamespace(cfg=parent_cfg)
    child = SimpleNamespace(cfg=child_cfg, parent=parent, state=None)

    assert nest_field_kinds(parent_cfg.run) != nest_field_kinds(child_cfg.run)
    coupler = NestCoupler(child, feedback=1)
    assert coupler.microphysics_reverse_transition.mixed is False


def test_unequal_vertical_levels_are_still_refused():
    """The third refusal is a DIFFERENT item and must survive this one.

    The reverse operator averages child cells onto parent cells with no
    vertical mapping, so a mismatched ladder would feed the parent values
    from the wrong levels.  That is a missing capability, not a missing
    measurement.
    """
    parent_cfg = _domain(1, 0, nx=14, ny=14, nz=2, moist=True, mp_physics=6)
    child_cfg = _domain(2, 1, nx=9, ny=9, ratio=3, nz=3, moist=True,
                        mp_physics=6)
    parent = SimpleNamespace(cfg=parent_cfg)
    child = SimpleNamespace(cfg=child_cfg, parent=parent, state=None)
    with pytest.raises(ValueError, match="horizontal-only.*vertical level"):
        NestCoupler(child, feedback=1)


# --------------------------------------------------------------------------
# the wiring itself: prepare admits the pair, commit diagnoses before it
# restricts
# --------------------------------------------------------------------------

def _clock(grid_id, parent_id, *, step_ticks, dt):
    spec = DomainTicks(
        grid_id=grid_id, parent_id=parent_id, parent_time_step_ratio=3,
        step_ticks=step_ticks, dt_fp32=np.float32(dt), history_ticks=100,
        restart_ticks=None, radt_ticks=None, stepra=None, cudt_ticks=None,
        stepcu=None, bldt_ticks=None, stepbl=None)
    return DomainClock(spec, tick_den=1, run_ticks=1000)


class _State:
    """Plain numpy, carrying the SCHEME's own species and nothing else."""

    def __init__(self, run, species):
        nz, ny, nx = run.nz, run.ny, run.nx
        self.mub2d = np.full((ny, nx), np.float32(90000.0))
        self.mup = np.full((ny, nx), np.float32(0.25))
        self.u = np.full((nz, ny, nx + 1), np.float32(2.0))
        self.v = np.full((nz, ny + 1, nx), np.float32(-1.5))
        self.w = np.full((nz + 1, ny, nx), np.float32(0.75))
        self.thp = np.full((nz, ny, nx), np.float32(1.25))
        self.php = np.full((nz + 1, ny, nx), np.float32(3.0))
        self.phb = np.zeros((nz + 1,), np.float32)
        self.thb = np.full((nz,), np.float32(300.0))
        self.c1h = np.full((nz,), np.float32(1.0))
        self.c2h = np.zeros((nz,), dtype=np.float32)
        self.p = np.full((nz, ny, nx), np.float32(9.0e4))
        self.alt = np.full((nz, ny, nx), np.float32(0.9))
        for index, name in enumerate(species, start=1):
            setattr(self, name, np.full(
                (nz, ny, nx), np.float32(index / 100.0)))
        self._scratch = {}
        self.lateral_boundaries = None

    def scratch(self, shape, slot, dtype=None):
        dtype = np.dtype(np.float32 if dtype is None else dtype)
        shape = tuple(shape)
        if slot not in self._scratch:
            self._scratch[slot] = np.zeros(shape, dtype=dtype)
        result = self._scratch[slot]
        assert result.shape == shape and result.dtype == dtype
        return result


_MP8_SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni")
_MP18_SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "qh", "qndrop", "qnr",
                 "qni", "qns", "qng", "qnh", "qnn", "qvolg", "qvolh")


def _live_mixed_pair(**size):
    """The same mixed pair, with states, clocks and a matched tick."""
    parent_cfg, child_cfg = _mixed_pair(**size)[1].parent.cfg, _mixed_pair(**size)[1].cfg
    parent = SimpleNamespace(
        cfg=parent_cfg, state=_State(parent_cfg.run, _MP8_SPECIES),
        clock=_clock(1, 0, step_ticks=3, dt=30.0))
    child = SimpleNamespace(
        cfg=child_cfg, state=_State(child_cfg.run, _MP18_SPECIES),
        parent=parent, clock=_clock(2, 1, step_ticks=1, dt=10.0))
    return parent, child


def _prepared(coupler, child):
    out = FeedbackScratch()
    coupler.feedback_prepare(child, out)
    return out.payload


def test_prepare_admits_a_parent_species_the_child_cannot_name():
    """The inventory test asks what the child can SUPPLY, not what it holds.

    The parent runs mp=8 and the child mp=18, so the parent's ``nr``/``ni``
    have no same-named child array at all.  The reverse contract diagnoses
    them from the child's own moments, so they stay in the transaction;
    before this they were 'child state lacks parent feedback fields'.
    """
    parent, child = _live_mixed_pair()
    coupler = NestCoupler(child, feedback=1)
    payload = _prepared(coupler, child)

    assert "nr" in payload["kinds"] and "ni" in payload["kinds"]
    for kind in ("nr", "ni"):
        assert getattr(child.state, kind, None) is None, (
            "the fixture's child carries the species by name, so this "
            "proves nothing about the diagnosed route")
    assert set(payload["kinds"]) <= set(nest_field_kinds(parent.cfg.run))


def test_a_mixed_pair_drops_nothing_and_warns_about_nothing():
    """Every parent microphysics kind is a target field of its own scheme.

    Held explicitly so the drop branch below is not read as the mixed
    case's normal outcome: this mixed edge diagnoses the whole parent
    inventory, so the transaction is complete and silent.
    """
    parent, child = _live_mixed_pair()
    coupler = NestCoupler(child, feedback=1)

    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("error")
        payload = _prepared(coupler, child)
    assert payload["dropped_kinds"] == ()
    assert set(payload["kinds"]) == set(nest_field_kinds(parent.cfg.run))


def test_a_parent_species_nothing_can_supply_is_dropped_and_warned_once():
    """Run what can run, say what did not, do not refuse the step.

    A DRY child under a moist parent: same scheme, so nothing is
    diagnosed, and the child has no moisture array to restrict.  Before
    this that pair was refused outright at coupler construction; the
    dynamics it CAN feed back are fed back, the moisture is dropped, and
    the omission is stated once per coupler rather than once per step.
    """
    parent_cfg = _domain(1, 0, nx=14, ny=14, moist=True, mp_physics=6)
    child_cfg = _domain(2, 1, nx=9, ny=9, ratio=3, moist=False, mp_physics=6)
    parent = SimpleNamespace(
        cfg=parent_cfg, state=_State(parent_cfg.run, ("qv", "qc", "qr",
                                                      "qi", "qs", "qg")),
        clock=_clock(1, 0, step_ticks=3, dt=30.0))
    child = SimpleNamespace(
        cfg=child_cfg, state=_State(child_cfg.run, ()), parent=parent,
        clock=_clock(2, 1, step_ticks=1, dt=10.0))
    coupler = NestCoupler(child, feedback=1)

    out = FeedbackScratch()
    with pytest.warns(RuntimeWarning, match="restricts"):
        coupler.feedback_prepare(child, out)
    payload = out.payload

    dropped = set(payload["dropped_kinds"])
    assert dropped == {"qv", "qc", "qr", "qi", "qs", "qg"}
    assert dropped.isdisjoint(payload["kinds"])
    assert set(payload["kinds"]) | dropped == set(
        nest_field_kinds(parent_cfg.run))
    assert set(payload["kinds"]) == {"u", "v", "w", "t", "ph", "mu"}

    # Once per coupler, not once per parent step.
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("error")
        coupler.feedback_prepare(child, FeedbackScratch())


@pytest.mark.parametrize("parent_mp, reservoirs", [
    (28, {"nwfa", "nifa"}), (16, {"nn"}), (18, {"qnn"})])
def test_a_nest_without_aerosols_leaves_the_parents_aerosol_alone(parent_mp, reservoirs):
    """An mp=8 nest predicts no aerosol and no CCN. The reverse edge wrote the constant of an inflow face over the
    parent's own reservoir inside the nest at every parent step (28: 11 particles per cm3)."""
    import warnings as _w
    parent_cfg = _domain(1, 0, nx=14, ny=14, moist=True, moist_cq=True, mp_physics=parent_mp)
    child_cfg = _domain(2, 1, nx=9, ny=9, ratio=3, moist=True, moist_cq=True, mp_physics=8)
    species = tuple(kind for kind in nest_field_kinds(parent_cfg.run)
                    if kind not in ("u", "v", "w", "t", "ph", "mu"))
    assert reservoirs <= set(species)
    parent = SimpleNamespace(cfg=parent_cfg, state=_State(parent_cfg.run, species),
                             clock=_clock(1, 0, step_ticks=3, dt=30.0))
    child = SimpleNamespace(cfg=child_cfg, state=_State(child_cfg.run, _MP8_SPECIES), parent=parent,
                            clock=_clock(2, 1, step_ticks=1, dt=10.0))
    coupler = NestCoupler(child, feedback=1)
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        payload = _prepared(coupler, child)
    assert set(payload["dropped_kinds"]) == reservoirs
    # Everything the nest does say something about still goes back.
    assert set(payload["kinds"]) == set(nest_field_kinds(parent_cfg.run)) - reservoirs


def test_commit_diagnoses_the_parents_species_before_it_restricts(monkeypatch):
    """The mirror of the FORCE path's mapped_parent branch.

    A species the reverse edge handles must reach ``copy_fcn`` as the
    DIAGNOSIS of the child's own moments, never as a same-named copy.  The
    launcher is stubbed because the real one is a CUDA kernel; what is
    under test is the wiring around it -- that it is called at all, with
    the child as the source, with ``coupled=False``, and that its output is
    what the restriction consumes.
    """
    from gpuwm.core.microphysics_transition import REVERSE_EDGE_POLICY

    parent, child = _live_mixed_pair()
    coupler = NestCoupler(child, feedback=1)
    monkeypatch.setattr(coupler, "_bind_geometry", lambda: None)
    payload = _prepared(coupler, child)

    diagnosed = []

    def _fake_edge(contract, state, field_name, *, out, coupled):
        diagnosed.append((field_name, state is child.state, coupled,
                          contract.policy_id))
        out[...] = np.float32(7.0 + len(diagnosed))
        return out

    restricted = []
    monkeypatch.setattr(nest_mod, "launch_microphysics_edge_field", _fake_edge)
    monkeypatch.setattr(
        nest_mod, "copy_fcn",
        lambda parent_field, child_field, reg, *, spec_zone: restricted.append(
            (tuple(parent_field.shape), float(np.asarray(child_field).ravel()[0]))))
    monkeypatch.setattr(nest_mod, "smoother", lambda *a, **k: None)
    monkeypatch.setattr(coupler, "_feedback_surface", lambda plan: None)

    coupler.feedback_commit(child)

    handled = [name for name, *_ in diagnosed]
    assert handled, "no parent species was diagnosed; the wiring is not there"
    for name, is_child, coupled, policy in diagnosed:
        assert is_child, f"{name} was diagnosed off the wrong grid"
        assert coupled is False, (
            f"{name} was diagnosed COUPLED; a restriction reads the "
            "uncoupled field")
        assert policy == REVERSE_EDGE_POLICY

    # Every diagnosed value reached the restriction, in order.
    values = [value for _shape, value in restricted]
    for index in range(len(diagnosed)):
        assert pytest.approx(7.0 + index + 1) in values


# --------------------------------------------------------------------------
# a child served through its store: tiles, windows, several cards
# --------------------------------------------------------------------------

def _bounded(state, tile=(4, 6)):
    """Serve this state's arrays the way a canonically streamed domain does."""
    store, setup, rest = {}, {}, {}
    for name, value in vars(state).items():
        if not isinstance(value, np.ndarray) or value.ndim < 2:
            rest[name] = value
        elif name in ("mub2d", "phb"):
            setup[f"setup/{name}"] = value
        else:
            store[f"state/{name}"] = value
    state._streamed_domain = SimpleNamespace(
        store=store, _geography=setup, template_state=SimpleNamespace(**rest),
        decision=SimpleNamespace(tile_ny=tile[0], tile_nx=tile[1]))
    return state


def test_a_streamed_child_supplies_what_a_resident_one_supplies():
    """WHAT is restricted does not depend on where the child is held.

    RED before: every species of the parent's scheme was dropped from a
    child in tiles, the parent kept its own there, and one warning said so.
    """
    import warnings as _w

    parent, resident = _live_mixed_pair()
    control = _prepared(NestCoupler(resident, feedback=1), resident)
    _parent, child = _live_mixed_pair()
    _bounded(child.state)
    with _w.catch_warnings():
        _w.simplefilter("error")
        payload = _prepared(NestCoupler(child, feedback=1), child)
    assert payload["kinds"] == control["kinds"]
    assert payload["dropped_kinds"] == ()
    assert set(payload["kinds"]) == set(nest_field_kinds(parent.cfg.run))


def test_a_streamed_childs_species_are_converted_window_by_window(monkeypatch):
    """The parent gets the same words from a child in windows as from a whole one.

    The edge kernel and the restriction are stand-ins on the processor: the
    first a column-local mix of what the real one reads, the second the mean
    over a parent cell's child cells.  Under test are the windows: each read
    once for all species, none larger than a tile, all of them converted.
    """
    import sys

    from gpuwm.core.nest_interp import feedback_child_window, feedback_parent_bounds

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        ndarray=np.ndarray, float32=np.float32, asarray=np.asarray, empty=np.empty,
        ascontiguousarray=np.ascontiguousarray, asnumpy=np.asarray))
    seen, held = [], []

    def edge(contract, state, name, *, out, coupled):
        assert coupled is False
        held.append(state)      # a window's id must not be given to the next one
        seen.append((name, id(state), state.qv.shape[-2:]))
        weight = np.float32(1 + sum(map(ord, name)) % 7)
        out[...] = (state.qs * weight + state.qr * state.alt + state.qh
                    + state.thb[:, None, None] * np.float32(1.e-3))
        return out

    def restrict(target, child, reg, *, spec_zone, parent_window=None, child_window=None):
        if reg.xstag or reg.ystag:
            return
        if parent_window is None:
            ilo, ihi, jlo, jhi = feedback_parent_bounds(reg, spec_zone=spec_zone)
            parent_window = slice(jlo, jhi + 1), slice(ilo, ihi + 1)
            child = child[(...,) + feedback_child_window(reg, parent_window, spec_zone=spec_zone)]
            target = target[(...,) + parent_window]
        nz, ny, nx = target.shape
        target[...] = child.reshape(nz, ny, 3, nx, 3).astype(np.float64).mean((2, 4))

    monkeypatch.setattr(nest_mod, "launch_microphysics_edge_field", edge)
    monkeypatch.setattr(nest_mod, "copy_fcn", restrict)

    results = {}
    for road in ("whole", "windows"):
        parent, child = _live_mixed_pair(nx=24, ny=21)
        rng = np.random.default_rng(5)
        for name in _MP18_SPECIES + ("alt", "p", "thp"):
            value = getattr(child.state, name)
            value *= rng.uniform(.5, 2., value.shape).astype(np.float32)
        if road == "windows":
            _bounded(child.state)
        coupler = NestCoupler(child, feedback=1, smooth_option=0)
        monkeypatch.setattr(coupler, "_bind_geometry", lambda: None)
        monkeypatch.setattr(coupler, "_feedback_surface", lambda plan: None)
        _prepared(coupler, child)
        seen.clear()
        coupler.feedback_commit(child)
        results[road] = {name: getattr(parent.state, name).copy() for name in _MP8_SPECIES}
        diagnosed = [name for name, *_ in seen]
    before = _live_mixed_pair()[0].state
    assert {"qr", "qi", "qs", "qg", "nr", "ni"} <= set(diagnosed)
    for name, value in results["whole"].items():
        np.testing.assert_array_equal(value, results["windows"][name], err_msg=name)
        assert not np.array_equal(value, getattr(before, name)), name
    # More than one window; each read once and handed to every species.
    windows = {}
    for name, operands, shape in seen:
        windows.setdefault(operands, []).append(name)
        assert shape[0] <= 4 and shape[1] <= 6
    assert len(windows) > 1
    assert len({tuple(names) for names in windows.values()}) == 1
