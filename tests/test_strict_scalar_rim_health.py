"""Strict scalar residuals keep a floor in every non-forced cell."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import health
from gpuwm.core.nest_relocation import (
    Placement, note_carried_rim, plan_relocation, transplant_overlap)
from gpuwm.core.state import DomainState
from gpuwm.wrf_exact import ENABLED
from test_health import _GPUState, _inventory_config


@pytest.mark.parametrize("specified,nested,width", [
    (True, False, 1), (False, True, 2), (False, False, 2)])
def test_geometry_uses_actual_boundary_configuration(specified, nested, width):
    from gpuwm.core.acoustic import _spec_zone
    from gpuwm.io.restart import classify_state_attr
    cfg = replace(_inventory_config(), specified=specified, nested=nested,
                  spec_zone=width)
    state = DomainState(cfg, array_module=np)
    assert state._health_spec_zone == _spec_zone(cfg)
    assert classify_state_attr("_health_spec_zone") == "infra"
    rule = next(f.rule for f in health.collect_state_fields(state) if f.name == "nr")
    assert rule.rim_width == (_spec_zone(cfg) if ENABLED else 0)


@pytest.mark.parametrize("name", ["nc", "nr", "ni", "ns", "ng", "qndrop",
    "qnr", "qni", "qns", "qng", "qnh", "qnn", "qvolg", "qvolh"])
@pytest.mark.parametrize("width", [0, 1, 2])
def test_numpy_and_native_rim_floors(name, width):
    values = np.zeros((2, 7, 9), np.float32)
    for j, i in [(0, 4), (6, 4), (3, 0), (3, 8), (1, 4), (3, 4)]:
        values.fill(0)
        values[1, j, i] = -1.0e-7
        fields = health.collect_state_fields(SimpleNamespace(
            **{name: values}, _health_spec_zone=width))
        distance = min(j, 6-j, i, 8-i)
        before = values.tobytes()
        for scan in (health._validate_fields_numpy, health.validate_fields_cpu):
            report = scan(fields)
            assert report.ok == (ENABLED and distance < width)
            assert values.tobytes() == before
            if not report.ok:
                assert report.first_bad_index == (1, j, i)
        for bad in (np.nan, np.inf, fields[0].rule.upper * 2):
            values[1, j, i] = bad
            assert not health._validate_fields_numpy(fields).ok
            assert not health.validate_fields_cpu(fields).ok


def test_missing_geometry_keeps_floor_and_strided_arrays_keep_shape():
    values = np.zeros((2, 7, 9), np.float32)
    values[1, 0, 4] = -1.0e-7
    assert not health.validate_state_cpu(SimpleNamespace(nr=values)).ok
    assert not health.validate_fields_cpu({"nr": np.array([-1.0e-7], np.float32)}).ok
    fields = health.collect_state_fields(SimpleNamespace(
        nr=values.transpose(0, 2, 1), _health_spec_zone=1))
    assert health.validate_fields_cpu(fields).ok == ENABLED


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["nr", "ni", "qvolg"])
@pytest.mark.parametrize("width", [0, 1, 2])
def test_cuda_rim_floor_finiteness_and_ceiling(name, width):
    import cupy as cp
    state = _GPUState(cp, name, 0.0)
    state._health_spec_zone = width
    values = cp.zeros((3, 7, 9), cp.float32)
    setattr(state, name, values)
    validator = health.StateHealthValidator(state)
    for j, i in [(0, 4), (6, 4), (3, 0), (3, 8), (1, 4), (3, 4)]:
        values.fill(0)
        values[2, j, i] = -7.607106878081259e-23
        before = cp.asnumpy(values).tobytes()
        report = validator.validate()
        assert report.ok == (ENABLED and min(j, 6-j, i, 8-i) < width)
        assert cp.asnumpy(values).tobytes() == before
        if not report.ok:
            assert report.first_bad_index == (2, j, i)
        for bad in (np.nan, np.inf, 2*health.rule_for_field(name).upper):
            values[2, j, i] = bad
            assert not validator.validate().ok


def test_member_gate_prices_private_rim_metadata():
    from gpuwm.ensemble.batch_health import state_health_memory_plan
    plan = state_health_memory_plan()
    rows = {r['name']: r for r in plan.inventory(3)}
    assert rows['health:validate:rim']['shape'] == (3, health.MAX_HEALTH_FIELDS, 3)
    assert rows['health:validate:rim']['ownership'] == 'member'


@pytest.mark.gpu
@pytest.mark.parametrize('members', [1, 3])
def test_member_gate_uses_each_fields_logical_rim(members):
    import cupy as cp
    from gpuwm.ensemble.batch_health import PreparedBatchStateHealth
    from gpuwm.ensemble.batch_diagnostics import diagnostics_specs
    from gpuwm.ensemble.batch_state import BatchedDomainState
    from test_ensemble_batch_bigstep_gpu import _inputs
    inputs = _inputs(members, terrain=True, mapped=True)
    batch = BatchedDomainState.from_prepared(inputs, array_module=cp,
                                            available_bytes=1 << 28,
                                            extra_specs=diagnostics_specs(inputs[0].cfg))
    values = cp.zeros((2, members * 7, 9), cp.float32)
    validator = PreparedBatchStateHealth(batch, available_bytes=1 << 26)
    validator.field_provider = lambda m: health.collect_state_fields(SimpleNamespace(
        ni=values[:, m*7:(m+1)*7], _health_spec_zone=1), backend='gpu')
    for j, value in [(0, -7.607106878081259e-23), (3, -1.0e-7),
                     (0, np.nan), (0, np.inf), (0, 2.0e15)]:
        values.fill(0)
        values[1, (members-1)*7+j, 4] = value
        reports = validator.validate()
        assert all(r.ok for r in reports[:-1])
        assert reports[-1].ok == (ENABLED and j == 0 and value < 0)
        if not reports[-1].ok:
            assert reports[-1].first_bad_index == (1, j, 4)


@pytest.mark.parametrize("name", ["nwfa", "nifa"])
@pytest.mark.parametrize("strict", [False, True])
def test_strict_aerosol_numbers_keep_wrfs_interior_residual(monkeypatch,
                                                            name, strict):
    """The two-domain strict nested-domain mp=28 case (2026-10-28): stock WRF 4.6.1
    writes QNIFA -3.70e-6 at an interior top-layer point at +1 h, and strict
    ArWen stopped at nifa(43, 94, 47) = -7.236842e-6, edge distance 5,
    under the rim-only floor.  Strict mode admits that word; the default
    route keeps its floor, and both keep finiteness and the ceiling."""
    monkeypatch.setattr(health, "WRF_EXACT", strict)
    values = np.full((44, 100, 120), 1343.0, np.float32)
    values[43, 94, 47] = np.float32(-7.236842066049576e-06)
    fields = (health.HealthField(name, values, health.rule_for_field(name)),)
    for scan in (health._validate_fields_numpy, health.validate_fields_cpu):
        report = scan(fields)
        assert report.ok == strict
        if not strict:
            assert report.first_bad_index == (43, 94, 47)
    for bad in (np.nan, np.inf, 2.0e15):
        values[43, 94, 47] = bad
        for scan in (health._validate_fields_numpy, health.validate_fields_cpu):
            assert not scan(fields).ok


NZ, NY, NX, RATIO = 2, 13, 16, 3
MOVES = [(1, 1), (-2, 1), (0, -1), (2, 0), (5, -4), (-9, 9)]


def _move(di, dj):
    at = Placement(grid_id=2, i_parent_start=20, j_parent_start=20)
    return plan_relocation(
        placement_from=at, placement_to=replace(
            at, i_parent_start=20 + di, j_parent_start=20 + dj, generation=1),
        parent_grid_ratio=RATIO, child_nx=NX, child_ny=NY)


def _nest(ticks=0):
    return SimpleNamespace(clock=SimpleNamespace(ticks=ticks), state=SimpleNamespace())


def _on_rim(j, i, width):
    return (0 <= j < NY and 0 <= i < NX
            and min(j, NY - 1 - j, i, NX - 1 - i) < width)


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("move", MOVES)
def test_after_a_move_only_the_carried_rim_keeps_its_allowance(monkeypatch, move, width):
    """Every cell in turn: the rim, the cells that were the rim, no other."""
    monkeypatch.setattr(health, "WRF_EXACT", True)
    node, plan = _nest(), _move(*move)
    note_carried_rim(node, plan)
    values = np.zeros((NZ, NY, NX), np.float32)
    fields = health._with_carried_rim(health.collect_state_fields(SimpleNamespace(
        nr=values, _health_spec_zone=width)), health.carried_rim(node))
    for j in range(NY):
        for i in range(NX):
            values.fill(0)
            values[1, j, i] = -1.0e-7
            allowed = (_on_rim(j, i, width)
                       or _on_rim(j + plan.shift_j, i + plan.shift_i, width))
            for scan in (health._validate_fields_numpy, health.validate_fields_cpu):
                report = scan(fields)
                assert report.ok == allowed, (j, i)
                if not allowed:
                    assert report.first_bad_index == (1, j, i)
    for bad in (np.nan, np.inf, 2.0e15):
        values.fill(0)
        values[1, :, :] = bad
        assert not health.validate_fields_cpu(fields).ok


def test_the_allowance_ends_with_the_nests_next_step_and_adds_up_before_it():
    node = _nest(ticks=8)
    assert health.carried_rim(node) is None
    note_carried_rim(node, _move(1, 0))
    assert health.carried_rim(node) == (3, 0)
    note_carried_rim(node, _move(1, -2))
    assert health.carried_rim(node) == (6, -6)
    node.clock.ticks += 1
    assert health.carried_rim(node) is None
    note_carried_rim(node, _move(0, 1))
    assert health.carried_rim(node) == (0, 3)


def _wrf_shift(field, plan):
    """shift_domain_em on one plane: the moved field and where WRF interpolates.

    dyn_em/shift_domain_em.F:65-85 and frame/loop_based_[xy]_shift_code.h:
    the mask is 0 on the whole old domain and moves with the field.
    """
    pad = 3 * RATIO * 9
    big = np.full((NY + 2*pad, NX + 2*pad), np.nan, np.float32)
    mask = np.ones(big.shape, np.int32)
    big[pad:pad+NY, pad:pad+NX] = field
    mask[pad:pad+NY, pad:pad+NX] = 0
    shift = (-plan.shift_j, -plan.shift_i)
    return (np.roll(big, shift, (0, 1))[pad:pad+NY, pad:pad+NX],
            np.roll(mask, shift, (0, 1))[pad:pad+NY, pad:pad+NX])


@pytest.mark.parametrize("move", MOVES)
def test_a_move_carries_the_old_rim_as_wrfs_shift_does(monkeypatch, move):
    """The rounding of the edge tables goes inward with its bits, and passes."""
    monkeypatch.setattr(health, "WRF_EXACT", True)
    old = np.random.default_rng(3).uniform(1.0, 9.0, (NY, NX)).astype(np.float32)
    old[[0, -1], :] = np.float32(-1.0e-8)
    old[:, [0, -1]] = np.float32(-3.0e-7)
    plan = _move(*move)
    parent = np.full((1, NY, NX), 5.0, np.float32)
    moved = SimpleNamespace(nr=parent.copy(), _health_spec_zone=1)
    transplant_overlap(source_state=SimpleNamespace(nr=old[None].copy()),
                       target_state=moved, plan=plan, attrs=("nr",))
    shifted, interpolated = _wrf_shift(old, plan)
    expected = np.where(interpolated == 1, parent[0], shifted)
    assert moved.nr[0].tobytes() == expected.astype(np.float32).tobytes()
    node = _nest()
    note_carried_rim(node, plan)
    fields = health.collect_state_fields(moved)
    assert health.validate_fields_cpu(
        health._with_carried_rim(fields, health.carried_rim(node))).ok
    inside = moved.nr[0, 1:-1, 1:-1]
    assert health.validate_fields_cpu(fields).ok == (not bool((inside < 0).any()))


@pytest.mark.gpu
@pytest.mark.parametrize("move", [(1, 1), (-2, 1), (5, -4)])
def test_cuda_scan_follows_the_carried_rim(monkeypatch, move):
    import cupy as cp
    monkeypatch.setattr(health, "WRF_EXACT", True)
    node, plan = _nest(), _move(*move)
    note_carried_rim(node, plan)
    values = cp.zeros((NZ, NY, NX), cp.float32)
    state = _GPUState(cp, "nr", 0.0)
    state._health_spec_zone = 1
    state.nr = values
    node.state, node.cfg = state, SimpleNamespace(grid_id=2)
    gate = health.health_validator_for_domain(SimpleNamespace(), node)
    for j in range(NY):
        for i in range(NX):
            values.fill(0)
            values[1, j, i] = -1.0e-7
            report = gate.validate()
            assert report.ok == (_on_rim(j, i, 1) or _on_rim(
                j + plan.shift_j, i + plan.shift_i, 1)), (j, i)
            if not report.ok:
                assert report.first_bad_field == "nr"
                assert report.first_bad_index == (1, j, i)
                assert report.first_bad_value == np.float32(-1.0e-7)
    for bad in (cp.nan, cp.inf, 2.0e15):
        values.fill(0)
        values[1, 0, 4] = bad
        assert not gate.validate().ok
    # The nest has stepped: the interior floor is whole again.
    values.fill(0)
    values[1, 4, 4] = -1.0e-7
    node.clock.ticks += 1
    assert not gate.validate().ok
