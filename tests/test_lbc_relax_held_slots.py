"""The held lateral relaxation slots are held and priced only where the held form runs.

THE BREAKAGE (3.0.20): every specified domain declared ``lbc_relax_u``, ``_v``,
``_theta`` and ``_phi`` (and ``_w`` with ``relax_w``) in the scratch registry,
so the shared arena held, and the estimate priced, four full 3-D fields that a
fast-numerics run never writes: fast numerics form the relaxation in the same
pass that applies it (:func:`gpuwm.ingest.lateral_bc.fused_relaxation_enabled`).
0.316 GiB of the estimate at 690 x 552 x 49.  Strict numerics, WRF-exact, an
attached adjoint tape and the batched ensemble take the held two-call form and
keep the slots.
"""
from __future__ import annotations

import math

import pytest

import gpuwm.core.preflight as pf
from gpuwm.config import RunConfig

HELD = ("lbc_relax_u", "lbc_relax_v", "lbc_relax_theta", "lbc_relax_phi")


def _cfg(**overrides):
    base = dict(nx=690, ny=552, nz=49, dx=3000.0, dy=3000.0, ztop=20000.0,
                dt=15.0, run_seconds=60.0, specified=True)
    base.update(overrides)
    return RunConfig(**base)


@pytest.fixture
def mode(monkeypatch):
    """Set the process's numerics as the registry reads it, without fixing it."""
    from gpuwm import numerics
    from gpuwm.core import launch_observer

    monkeypatch.setattr(pf, "WRF_EXACT", False)
    monkeypatch.setattr(launch_observer, "OBSERVER", None)

    def select(name):
        monkeypatch.setattr(numerics, "peek", lambda: name)
        monkeypatch.setattr(numerics, "is_strict", lambda: name == "strict")
    select("fast")
    return select


def test_a_fast_specified_domain_holds_no_relaxation_slot(mode):
    registry = pf.scratch_slot_registry(_cfg())
    assert not [slot for slot in registry if slot.startswith("lbc_relax_")]
    # The rest of the boundary inventory is unchanged.
    assert "lbc_weights_0" in registry
    assert not [slot for slot in pf.scratch_slot_registry(_cfg(relax_w=True))
                if slot.startswith("lbc_relax_")]


def test_strict_wrf_exact_and_an_attached_tape_keep_them(mode, monkeypatch):
    from gpuwm.core import launch_observer

    mode("strict")
    assert set(HELD) <= set(pf.scratch_slot_registry(_cfg()))
    assert "lbc_relax_w" in pf.scratch_slot_registry(_cfg(relax_w=True))
    mode("fast")
    monkeypatch.setattr(pf, "WRF_EXACT", True)
    assert set(HELD) <= set(pf.scratch_slot_registry(_cfg()))
    monkeypatch.setattr(pf, "WRF_EXACT", False)
    monkeypatch.setattr(launch_observer, "OBSERVER", lambda *args: None)
    assert set(HELD) <= set(pf.scratch_slot_registry(_cfg()))


def test_the_registry_follows_the_relaxation_form(mode, monkeypatch):
    """The slots are declared exactly where lateral_bc takes the held form."""
    from gpuwm.core import launch_observer
    from gpuwm.ingest import lateral_bc

    for name in ("fast", "strict"):
        mode(name)
        for observer in (None, lambda *args: None):
            monkeypatch.setattr(launch_observer, "OBSERVER", observer)
            assert pf.held_lateral_relaxation() is (not lateral_bc.fused_relaxation_enabled())


def test_the_batched_ensemble_keeps_them(mode):
    """ensemble/batch_boundaries.py always takes the held form."""
    from gpuwm.ensemble.batch_moist_dycore import required_scratch_slots

    cfg = _cfg(nx=40, ny=30, nz=10)
    assert set(HELD) <= set(required_scratch_slots(cfg))
    assert set(HELD) <= set(pf.scratch_slot_registry(cfg, held_relaxation=True))


def test_the_estimate_frees_exactly_the_four_fields(mode, monkeypatch):
    """A fast run's estimate, against the same run priced as the registry did
    before (the held slots on every specified domain)."""
    from gpuwm.experiment import DomainConfig

    cfg = _cfg()

    def estimate():
        return pf.estimate_domain(DomainConfig(
            grid_id=1, parent_id=0, i_parent_start=1, j_parent_start=1,
            parent_grid_ratio=1, parent_time_step_ratio=1,
            history_interval_s=3600.0, run=cfg, time_step=15), n_lbc_intervals=1)

    fast = estimate()
    monkeypatch.setattr(pf, "held_lateral_relaxation", lambda: True)
    before = estimate()
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    four = 4 * (math.prod((nz, ny, nx + 1)) + math.prod((nz, ny + 1, nx))
                + math.prod((nz, ny, nx)) + math.prod((nz + 1, ny, nx)))
    assert four == 300_376_872  # 0.28 GiB at 690 x 552 x 49
    assert sorted(item.name for item in before.items if item.name not in
                  {kept.name for kept in fast.items}) == sorted(HELD)
    assert sum(item.nbytes for item in before.items) - sum(item.nbytes for item in fast.items) == four
