"""Sixth-order scalar transport with diagnostic CCN, including partial blocks."""
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import arwen_plus, les_diff6, les_fast, moist, nssl2_contract, preflight
from les_tiny import tiny_words
from test_les_diff6 import case, _array


def test_diagnostic_filter_admission(case, monkeypatch):
    state, cfg, rows, mass = case
    cfg = replace(cfg, whole_nest=None, nx=216, ny=216, km_opt=2, h_sca_adv_order=5, nssl_ccn_on=0,
                  dt=5./3, dx=1000./3, dy=1000./3, radt=1., diff_6th_factor=.12)
    assert len(nssl2_contract.resolve_nssl2_mode_for_config(cfg).transported_fields) == 15
    device = SimpleNamespace(backend="cuda", compile_platform=("120", "13.4.92"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: device)
    part = "DIFF6_PACK"
    for key in ("GPUWM_LES_FAST", "GPUWM_LES_" + part):
        monkeypatch.delenv(key, raising=False)
    assert not les_fast.selected(part, cfg)
    state.qnn0.view("u4")[:] = tiny_words(state.qnn0.shape, 402)
    # Admission never makes a content-based decision on the diagnostic slot.
    batch = les_diff6.plan(state, cfg, rows, mass)
    assert batch[1][batch[0].index("smag_rqnn")][0] is state.qnn0
    with arwen_plus.offline_child_scope():
        for nz in (*range(49, 130), 160, 256, 300, 320):
            live = replace(cfg, whole_nest=None, nz=nz, nx=460-(nz-49)//2, radt=1. if nz % 2 else 9.)
            assert les_fast.selected(part, live)
        for delta in (dict(nz=48), dict(nz=321), dict(nx=6), dict(ny=les_fast.MOST_SIDE + 1),
                      dict(km_opt=4), dict(mp_physics=8), dict(nssl_hail_on=0),
                      dict(diff_6th_opt=1), dict(open_x=True),
                      dict(moist_mix6_off=True), dict(rain_mix6_off=True)):
            assert not les_fast.selected(part, replace(cfg, **delta, whole_nest=None)), delta
        tapered = replace(cfg, diff_6th_slopeopt=1, whole_nest=None)
        assert les_fast.selected(part, tapered)
        for env, value in (("GPUWM_LES_FAST", "0"), ("GPUWM_LES_DIFF6_PACK", "0"),
                           ("GPUWM_FAST_DEFAULTS", "0"), ("GPUWM_NUMERICS", "strict"),
                           ("GPUWM_WRF_EXACT", "1")):
            with monkeypatch.context() as m:
                m.setenv(env, value)
                assert not les_fast.selected(part, cfg)
        device.compile_platform = ("89", "13.4.92")
        # Check the real row and the refusal independently, even when this
        # generation gains approval for one part before the others.
        from gpuwm.core import settled, storm_platform
        audit = "LES_MIXING" if part == "SCALAR_TILE" else "LES_" + part
        assert les_fast.selected(part, cfg) is storm_platform.checked(device.compile_platform, audit)
        assert les_fast.selected(part, tapered) is storm_platform.checked(device.compile_platform, storm_platform.FILTER_ROWS)
        with monkeypatch.context() as unverified:
            unverified.delitem(storm_platform.AUDITED_PLATFORMS, device.compile_platform, raising=False)
            settled.forget()          # the table changes under a run only here
            assert not les_fast.selected(part, cfg)


@pytest.mark.parametrize("compact", [False, True])
def test_all_depths_and_block_tails_keep_actual_registry_fields(case, monkeypatch, compact):
    state, cfg, rows, mass = case
    cfg = replace(cfg, whole_nest=None, nx=405, ny=405, h_sca_adv_order=5, km_opt=2, nssl_ccn_on=0)
    names = moist.SPECIES + moist.NSSL_SPECIES
    if compact:
        names = tuple(n for n in names if n != "qnn")
    log = []
    device = SimpleNamespace(Device=lambda: SimpleNamespace(id=0))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=device))
    monkeypatch.setattr(les_diff6, "_kernel", lambda _, nz: lambda *args: log.append((nz, *args)))
    for tail in range(32):
        nz, ny, nx = shape = 49 + tail, 7 + tail % 8, 36 + tail
        run = replace(cfg, nz=nz)
        slots = {}
        state = SimpleNamespace(p=_array(shape), _tile_buffer=True, has_msf=True,
                                c1h=_array(nz), c2h=_array(nz), msft=_array((ny, nx)),
                                existing_scratch=slots.get)
        rows = []
        mu = _array((ny, nx))
        for i, name in enumerate(names):
            src, dst = _array(shape), _array(shape)
            src.view("u4")[...] = tiny_words(shape, i)
            dst.view("u4")[...] = tiny_words(shape, i+17)
            setattr(state, name + "0", src)
            slot = "smag_r" + name
            slots[slot] = dst
            rows.append((src, None, None, state.c1h, state.c2h, slot, ""))
        assert les_diff6.measured_rows(state, rows, run)
        assert not les_diff6.measured_rows(state, rows[:-1], run)
        if not compact:
            assert not les_diff6.measured_rows(state, [r for r in rows if r[5] != "smag_rqnn"], run)
        plan = les_diff6.plan(state, run, rows, mu)
        assert plan[0] == [r[5] for r in rows]
        les_diff6.launch(state, run, mu, plan)
        depth, grid, block, args = log.pop()
        assert depth == nz and grid == (2, 1, nz*8) and block == (32, 8, 1)
        table = args[0].view(np.uint64).reshape(2, 16)
        for i, key in enumerate(names):
            assert tuple(table[:, i]) == (getattr(state, key+"0").data.ptr,
                                           slots["smag_r"+key].data.ptr)
        if compact:
            assert tuple(table[:, -1]) == (0, 0)
        if nz == 64:
            assert les_diff6._source(nz) == les_diff6._CUDA
        else:
            assert f"blockIdx.z % {nz}" in les_diff6._source(nz)
            assert f"blockIdx.z / {nz}" in les_diff6._source(nz)


def test_thompson_uses_eight_physical_rows_and_keeps_signed_words(case, monkeypatch):
    s, cfg, rows, mass = case
    cfg = replace(cfg, km_opt=2, mp_physics=8, sf_surface_physics=3, sf_sfclay_physics=5,
                  ra_physics=4, ra_rrtmg_variant="rte-rrtmgp", h_sca_adv_order=5, radt=1.)
    monkeypatch.delenv("GPUWM_LES_DIFF6_PACK", raising=False)
    device = SimpleNamespace(backend="cuda", compile_platform=("120", "13.4.92"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: device)
    selected = list(rows[:4])
    for i, name in enumerate(("qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni")):
        a = _array(s.p.shape)
        a.view("u4")[...] = tiny_words(a.shape, 601+i)
        setattr(s, name+"0", a)
        s.scratch(a.shape, "smag_r"+name)
        selected.append((a, None, None, s.c1h, s.c2h, "smag_r"+name, ""))
    with arwen_plus.offline_child_scope():
        assert les_fast.selected("DIFF6_PACK", cfg)
        assert les_diff6.measured_rows(s, selected, cfg)
        assert not les_diff6.measured_rows(s, selected[:-1], cfg)
        batch = les_diff6.plan(s, cfg, selected, mass)
        assert len(batch[1]) == 8
        for i, (src, _) in enumerate(batch[1]):
            np.testing.assert_array_equal(src.view("u4"), tiny_words(src.shape, 601+i))
