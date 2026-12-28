"""Step scratch uses distinct, audited backings within each active phase."""
from types import SimpleNamespace
import numpy as np
import pytest

from gpuwm.core import step_scratch as slots
from gpuwm.core import regional_speed
from gpuwm.core.preflight import scratch_slot_uses_arena


def test_both_sides_are_written_before_their_first_read():
    for group in (slots._SCALARS, slots._MICROPHYSICS, slots._MIXING):
        assert len(set(group.values())) == len(group)
        assert all(scratch_slot_uses_arena(key) for key in (*group, *group.values()))
    assert scratch_slot_uses_arena("nssl2_driver_state")
    assert all(map(scratch_slot_uses_arena, slots._NSSL_TENDENCIES))


@pytest.mark.parametrize("mp", (8, 18))
def test_reuse_only_contiguous_float32_capacity(monkeypatch, mp):
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    src = np.arange(5 * 4 * 6, dtype=np.float32).reshape(5, 4, 6)
    state = SimpleNamespace(physics=SimpleNamespace(mp_physics=mp),
                            _scratch={"acoustic_alpha": src})
    borrow = slots.borrow_step_scratch
    dst = borrow(state, "pd_fxc", (4, 4, 7), np.float32)
    assert dst.flags.c_contiguous and np.shares_memory(dst, src)
    assert borrow(state, "pd_fxc", (4, 4, 8), np.float32) is None
    assert borrow(state, "pd_fxc", dst.shape, np.int32) is None
    assert borrow(state, "mp_rainnc", (4, 6), np.float32) is None
    assert borrow(state, "pd_fyl", dst.shape, np.float32) is None
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: False)
    assert borrow(state, "pd_fxc", dst.shape, np.float32) is None


def test_nssl_rows_do_not_overlap_each_other(monkeypatch):
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    arr = np.empty((16, 4, 5, 6), dtype=np.float32)
    state = SimpleNamespace(physics=SimpleNamespace(mp_physics=18),
                            _scratch={"nssl2_driver_state": arr})
    for row, name in enumerate(slots._NSSL_TENDENCIES):
        slots.borrow_step_scratch(state, name, arr.shape[1:], np.float32).fill(row)
    for row, a in enumerate(arr):
        assert np.all(a == row)


def test_unused_tail_and_active_lease_are_not_lent(monkeypatch):
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    storage = np.empty(1024, np.uint8)
    block = SimpleNamespace(buffer=storage, capacity=storage.nbytes, active=None)
    state = SimpleNamespace(p=np.empty((4, 4, 5)), physics=SimpleNamespace(mp_physics=18),
                            _scratch={}, _transient_block=block)
    assert all(map(scratch_slot_uses_arena, slots._AFTER_PHYSICS))
    def take(name):
        return slots.borrow_step_scratch(state, name, (4, 4, 5), np.float32)
    a = take("acoustic_cqu")
    b = take("acoustic_cqv")
    assert np.shares_memory(a, storage) and np.shares_memory(b, storage)
    assert not np.shares_memory(a, b)
    assert take("acoustic_cqw") is None
    block.active = object()
    assert take("acoustic_cqu") is None


def test_outside_rk_has_separate_audited_temporaries(monkeypatch):
    from gpuwm.core.preflight import shared_dycore_state_symbols
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    assert all(map(scratch_slot_uses_arena, slots._OUTSIDE_RK))
    assert set(slots._OUTSIDE_RK.values()) <= shared_dycore_state_symbols()
    state = SimpleNamespace(physics=SimpleNamespace(mp_physics=18), _scratch={},
                            ru_t=np.empty((4, 5, 7), np.float32))
    work = slots.borrow_step_scratch(state, "hail_temperature", (4, 5, 6), np.float32)
    assert np.shares_memory(work, state.ru_t)
    assert slots.borrow_step_scratch(state, "hail_height", work.shape, work.dtype) is None
    assert slots.borrow_step_scratch(state, "hail_zero", work.shape, work.dtype) is None
    assert len(set(slots._NSSL_PBL.values())) == len(slots._NSSL_PBL)


@pytest.mark.parametrize("env,setting", [
    ("GPUWM_FAST_DEFAULTS", "0"),
    ("GPUWM_WRF_EXACT", "1"),
    ("GPUWM_NUMERICS", "strict"),
])
def test_numerics_opt_out_retains_private_storage(monkeypatch, env, setting):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv(env, setting)
    a = np.zeros((12, 35, 31), np.float32)
    state = SimpleNamespace(physics=SimpleNamespace(mp_physics=8),
                            _scratch={"acoustic_alpha": a})
    assert slots.borrow_step_scratch(state, "pd_fxc", a.shape, a.dtype) is None


def test_joint_land_and_mynn_workspace_is_not_borrowed_twice():
    def block(ptr, size):
        return SimpleNamespace(data=SimpleNamespace(ptr=ptr), nbytes=size)
    a = block(2048, 4096)
    for b in [block(2048, 8192), block(1024, 1025), block(6143, 2), block(2049, 1)]:
        assert not slots._disjoint(a, b)
        assert not slots._disjoint(b, a)
    assert slots._disjoint(a, block(6144, 100))
    assert slots._disjoint(a, block(0, 2048))
    assert len(set(slots._LAND_WORK.values())) == len(slots._LAND_WORK)
