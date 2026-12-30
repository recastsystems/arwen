"""Strict numerics holds water vapour alone at a specified root's edges, as wrf.exe does by default.

No namelist this port reads sets ``have_bcs_moist`` or ``have_bcs_scalar``, so both are WRF's default .false.
(Registry.EM_COMMON:2997; tests/data/hrrr_wrf_v4_1_21.nl states neither).  wrf.exe then relaxes and specifies
water vapour alone (dyn_em/solve_em.F:2312-2331) and gives every other moist species and scalar flow_dep_bdy
on the outer row (solve_em.F:2498-2500; share/module_bc.F:2388), whatever hydrometeor arrays wrfbdy carries.
The fast numerics keep the analysed hydrometeors on the ring (gpuwm.boundary_fields).

Breakage this prevents: a strict run from HRRR, whose edges carry qc, qr, qi, qs and qg, relaxed and specified
all five toward the frames, where wrf.exe on the same namelist and files lets them flow out and brings none in.
"""
import inspect
from types import SimpleNamespace

import pytest

SUPPLIED = ("qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni", "nwfa", "nifa")


@pytest.fixture
def mode(monkeypatch):
    from gpuwm import numerics

    def set_mode(name):
        monkeypatch.setattr(numerics, "peek", lambda: name)
    return set_mode


def test_strict_holds_water_vapour_alone_on_a_specified_root(mode):
    from gpuwm.boundary_fields import ring_scalar_names, vapour_only_ring
    root = SimpleNamespace(specified=True, nested=False)
    mode("strict")
    assert vapour_only_ring(root)
    assert ring_scalar_names(root, SUPPLIED) == ("qv", "nwfa", "nifa")
    mode("fast")
    assert not vapour_only_ring(root)
    assert ring_scalar_names(root, SUPPLIED) == SUPPLIED, "the fast numerics keep the analysed ring"


def test_a_nest_keeps_its_parents_fields_under_strict(mode):
    """wrf.exe forces a nest's every moist field from its parent (solve_em.F:2312 ``config_flags%nested``)."""
    from gpuwm.boundary_fields import ring_scalar_names
    mode("strict")
    nest = SimpleNamespace(specified=False, nested=True)
    assert ring_scalar_names(nest, SUPPLIED) == SUPPLIED


def test_the_step_reads_the_ring_through_it():
    """The RK scalar stage (relaxed and specified tendencies, then flow_dep_bdy on the rest), the step's
    force-back of the specified rows and the run record all take their names from ``ring_scalar_names``."""
    from gpuwm import prepared_single_domain_forecast
    from gpuwm.core import moist
    from gpuwm.ingest import lateral_bc
    stage = inspect.getsource(moist.advance_scalars_stage)
    assert "recomputed_lbc = frozenset(ring_scalar_names(cfg," in stage
    assert "_apply_specified_scalar_flow_boundaries(\n            state, cfg, ru, rv, {*held_lbc, *recomputed_lbc})" in stage
    final = inspect.getsource(lateral_bc.apply_state_boundary_values)
    assert "scalars = ring_scalar_names(cfg," in final
    assert "closure_active(cfg) and not vapour_only_ring(cfg)" in final
    assert "ring_scalar_names(cfg," in inspect.getsource(prepared_single_domain_forecast._ring_hydrometeor_record)


FIELDS = ("u", "v", "theta", "phi", "mu", "qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni")


def _lone_force_back(monkeypatch, cfg):
    """The names the lone member's step forces back (lateral_bc.apply_state_boundary_values)."""
    from gpuwm.ingest import lateral_bc
    calls = []
    interval = SimpleNamespace(fields=dict.fromkeys(FIELDS, 0))
    monkeypatch.setattr(lateral_bc, "_active_device_interval", lambda *a: (interval, 0., None, None))
    monkeypatch.setattr(lateral_bc, "_launch_mu_boundary_values", lambda *a: None)
    monkeypatch.setattr(lateral_bc, "_launch_finalize_field", lambda s, name, *a: calls.append(name))
    monkeypatch.setattr(lateral_bc, "specified_relaxes_w", lambda c: False)
    monkeypatch.setattr(lateral_bc, "_ring_at_record_end", lambda s, c: False)
    state = SimpleNamespace(qv=object(), lateral_boundaries=object(),
                            _lateral_boundary_device=SimpleNamespace(clock=object()))
    lateral_bc.apply_state_boundary_values(state, cfg)
    return [name for name in calls if name not in ("u", "v", "theta", "phi")]


def test_a_packed_member_takes_the_edges_it_takes_alone_under_strict(mode, monkeypatch):
    """Breakage this prevents: under strict numerics packed ensemble members forced their hydrometeors back
    on the specified rows and relaxed them (batch_boundaries, batch_moist), where the same member run alone
    holds water vapour alone and lets the rest flow (wrf.exe, have_bcs_moist off)."""
    from gpuwm.ensemble.batch_boundaries import force_back_scalars
    from gpuwm.ensemble.batch_moist import supplied_ring
    root = SimpleNamespace(specified=True, nested=False, spec_zone=1, mp_physics=8)
    mode("strict")
    lone = _lone_force_back(monkeypatch, root)
    assert lone == ["qv"]
    assert force_back_scalars(root, FIELDS) == lone
    assert supplied_ring(root, FIELDS) == frozenset({"u", "v", "theta", "phi", "mu", "qv"})
    mode("fast")
    lone = _lone_force_back(monkeypatch, root)
    assert lone == ["qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni"], "fast keeps the analysed ring"
    assert force_back_scalars(root, FIELDS) == lone, "a number goes back with its mass, packed or alone"
    assert supplied_ring(root, FIELDS) == frozenset(FIELDS)


@pytest.mark.parametrize("dtbc, closes", [(1797., False), (3600., True)])
def test_a_packed_member_closes_its_edge_numbers_at_the_end_of_a_record(mode, dtbc, closes):
    """Breakage this prevents: rain at number 0, which a scheme sizes at its largest drops, stood on a packed
    member's outermost row after a forcing time; the member run alone numbers it there."""
    import numpy as np
    from gpuwm.ensemble.batch_boundaries import _ring_number_closure

    mode("fast")
    shape = (2, 3, 6, 7)
    member = {name: np.zeros(shape, np.float32) for name in ("qc", "qr", "qi", "qs", "qg", "nr", "ni", "thp")}
    member["qr"][...] = 1.0e-3
    member.update(qv=np.full(shape, 0.01, np.float32), alt=np.full(shape, 0.9, np.float32),
                  p=np.full(shape, 9.0e4, np.float32))
    member["qr"][1] *= 2.0                                   # each member's own rain
    arrays = {**member, "thb": np.full(3, 300., np.float32)}
    state = SimpleNamespace(members=2, use_theta_m=0, storage=SimpleNamespace(arrays=arrays),
                            member_view=lambda name, m: arrays[name][m] if name in member else arrays[name])
    root = SimpleNamespace(specified=True, nested=False, spec_zone=1, mp_physics=8, dt=18.)
    tables = SimpleNamespace(
        boundaries=[SimpleNamespace(intervals=[SimpleNamespace(start_seconds=0., end_seconds=3600.)])],
        select=lambda clock: SimpleNamespace(interval=0, offset=np.float32(dtbc)))
    _ring_number_closure(state, root, tables, None, ["qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni"])()
    number = member["nr"]
    assert not number[:, :, 1:-1, 1:-1].any()
    rim = np.concatenate((number[:, :, 0], number[:, :, -1], number[:, :, :, 0], number[:, :, :, -1]), axis=2)
    assert (rim > 0.).all() == closes and rim.any() == closes
    if closes:
        assert rim[0].max() < rim[1].min()
