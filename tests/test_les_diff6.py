"""Check the LES filter dispatch without opening a device."""
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import numerics
from gpuwm.config import RunConfig
from gpuwm.core import ad_seams, dycore, launch_observer, les_diff6, moist, tke_budget


class _Array(np.ndarray):
    """Expose an address for the same span checks as a device array."""
    @property
    def data(self):
        return SimpleNamespace(ptr=self.ctypes.data)


def _array(shape):
    return np.zeros(shape, dtype=np.float32).view(_Array)


@pytest.fixture
def case(monkeypatch):
    monkeypatch.setenv("GPUWM_LES_DIFF6_PACK", "1")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_BACKEND", "cuda")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(dycore, "WRF_EXACT", False)
    monkeypatch.setattr(dycore, "BIGSTEP_ENABLED", False)
    shape = nz, ny, nx = 64, 15, 36
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=100., dy=100., dt=.4, ztop=20000., run_seconds=60.,
                    mp_physics=18, moist=True, use_theta_m=1, specified=True, nested=False,
                    km_opt=3, diff_opt=2, bl_pbl_physics=0, diff_6th_opt=2, diff_6th_slopeopt=0,
                    diff_6th_factor=.17)
    slots = {}

    def scratch(dims, slot):
        if slot not in slots:
            slots[slot] = _array(dims)
        assert slots[slot].shape == dims
        return slots[slot]

    s = SimpleNamespace(p=_array(shape), has_msf=True, msft=_array((ny, nx)),
                        msfu=_array((ny, nx + 1)), msfv=_array((ny + 1, nx)),
                        c1h=_array(nz), c2h=_array(nz), c1f=_array(nz + 1), c2f=_array(nz + 1),
                        thb=_array(nz), phb=_array(nz + 1), thp0=_array(shape), rth_t=_array(shape),
                        mub2d=_array((ny, nx)), mup0=_array((ny, nx)), tke0=_array(shape),
                        scratch=scratch, existing_scratch=slots.get)
    for name, dims in (("u", (nz, ny, nx + 1)), ("v", (nz, ny + 1, nx)), ("w", (nz + 1, ny, nx))):
        setattr(s, name + "0", _array(dims))
        setattr(s, "r" + name + "_t", _array(dims))
    for name in moist.SPECIES + moist.NSSL_SPECIES:
        setattr(s, name, _array(shape))
        setattr(s, name + "0", _array(shape))
        scratch(shape, "smag_r" + name)
    rows = dycore._smag2d_specs(s, None, None, time_t=True)
    return s, cfg, rows, s.mub2d + s.mup0


@pytest.mark.parametrize("form", ["wrf_461", "wrf_461_whole_step"])
def test_selected_rows_keep_their_sources_and_scalar_coefficient(case, form):
    s, cfg, rows, mut = case
    cfg = replace(cfg, diff_6th_form=form)
    # An odd batch ending in a partial pair, with a hole in Registry order.
    selected = [r for r in rows if r[5] != "smag_rqi"]
    names, pairs, coef = les_diff6.plan(s, cfg, selected, mut)
    assert names == ["smag_r" + n for n in moist.SPECIES + moist.NSSL_SPECIES if n != "qi"]
    assert len(pairs) == 15
    for slot, (q, t) in zip(names, pairs):
        assert q is getattr(s, slot[6:] + "0")
        assert t is s.existing_scratch(slot)
    dt = cfg.dt / cfg.rk_ord if form == "wrf_461" else cfg.dt
    want = np.float32(cfg.diff_6th_factor) * np.float32(.015625) / (np.float32(2) * np.float32(dt))
    assert coef.tobytes() == want.tobytes()


def test_plan_refuses_unsupported_modes_and_geometry(case, monkeypatch):
    s, cfg, rows, mut = case
    assert les_diff6.plan(s, cfg, rows, mut) is not None
    for key, value in (("GPUWM_NUMERICS", "strict"), ("GPUWM_WRF_EXACT", "1"),
                       ("GPUWM_FAST_DEFAULTS", "0"), ("GPUWM_BACKEND", "hip")):
        with monkeypatch.context() as m:
            m.setenv(key, value)
            assert les_diff6.plan(s, cfg, rows, mut) is None, key
    for module, key in ((dycore, "BIGSTEP_ENABLED"), (dycore, "WRF_EXACT"),
                        (ad_seams, "HANDLER"), (launch_observer, "OBSERVER")):
        with monkeypatch.context() as m:
            m.setattr(module, key, True)
            assert les_diff6.plan(s, cfg, rows, mut) is None, key
    for change in (dict(mp_physics=8), dict(km_opt=4), dict(diff_opt=1), dict(bl_pbl_physics=5),
                   dict(nested=True), dict(open_y=True), dict(use_theta_m=0), dict(diff_6th_opt=1),
                   dict(diff_6th_slopeopt=1), dict(diff_6th_form="noaa_wrf39"), dict(dt=-.4)):
        assert les_diff6.plan(s, replace(cfg, **change), rows, mut) is None, change
    for shape in ((63, 15, 36), (64, 6, 36), (64, 15, 6), (64, 65536, 36), (64, 4096, 4096)):
        s.p = SimpleNamespace(shape=shape)
        assert les_diff6.plan(s, cfg, rows, mut) is None, shape


def test_plan_refuses_partial_aliases_and_nonconsecutive_rows(case):
    s, cfg, rows, mut = case
    assert les_diff6.plan(s, cfg, rows[:4], mut) is None
    interleaved = rows[4:6] + rows[:1] + rows[6:]
    assert les_diff6.plan(s, cfg, interleaved, mut) is None
    for col, wrong in ((0, s.qv), (1, s.qc), (3, s.c1h.copy()), (6, "z")):
        invalid = list(rows[4])
        invalid[col] = wrong
        assert les_diff6.plan(s, cfg, [tuple(invalid)], mut) is None
    assert les_diff6.plan(s, cfg, rows, s.msft) is None
    assert les_diff6.plan(s, cfg, rows, mut[:, ::-1]) is None
    assert les_diff6.plan(s, cfg, rows, mut.astype('f8')) is None
    s.existing_scratch = dict().get
    assert les_diff6.plan(s, cfg, rows, mut) is None


def test_partial_overlap_refuses_the_entire_batch(case):
    s, cfg, rows, mut = case
    buf = _array(s.p.size + 1)
    s.qv0 = buf[:-1].reshape(s.p.shape)
    old = s.existing_scratch
    s.existing_scratch = lambda key: buf[1:].reshape(s.p.shape) if key == "smag_rqc" else old(key)
    rows = dycore._smag2d_specs(s, None, None, time_t=True)
    assert les_diff6.plan(s, cfg, rows, mut) is None


def test_descriptor_and_last_block_cover_the_odd_tail(case, monkeypatch):
    s, cfg, rows, mut = case
    plan = les_diff6.plan(s, cfg, rows[:-1], mut)
    launches = []
    device = SimpleNamespace(Device=lambda: SimpleNamespace(id=0))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=device))
    monkeypatch.setattr(les_diff6, "_kernel", lambda _, nz: lambda *args: launches.append(args))
    les_diff6.launch(s, cfg, mut, plan)
    (grid, block, args), = launches
    # nx=36 leaves only i=32 in the second block, ny=15 only j=11.
    assert grid == (2, 2, 64 * 8)
    assert block == (32, 8, 1)
    assert args[-3:] == (15, 15, 36)
    table = args[0].view(np.uint64).reshape(2, 16)
    for i, (src, target) in enumerate(plan[1]):
        assert tuple(table[:, i]) == (src.data.ptr, target.data.ptr)
    assert tuple(table[:, 15]) == (0, 0)


@pytest.mark.parametrize("mode", ["batch", "off", "seam", "alias", "no_tke", "moist_off", "exact", "edge"])
def test_fixed_tendency_order_and_tke_budget(case, monkeypatch, mode):
    # Exercise the low-level ordering contract on tiny and exempt batches
    # independently of the narrower combined-run admission checked below.
    from gpuwm.core import les_fast
    monkeypatch.setattr(les_fast, "_qualified", lambda cfg: frozenset({"DIFF6_PACK"}))
    monkeypatch.setattr(les_diff6, "measured_rows", lambda state, rows, cfg: True)
    s, cfg, _, _ = case
    cfg = replace(cfg, km_opt=2, rain_mix6_off=True, moist_mix6_off=mode == "moist_off",
                  tke_budget=1, tke_mix6_off=mode == "no_tke")
    s.qke_adv = _array(s.p.shape)
    s.qke_adv0 = _array(s.p.shape)
    if mode == "off":
        monkeypatch.setenv("GPUWM_LES_DIFF6_PACK", "0")
    if mode == "alias":
        s.qv0 = s.qi0
    if mode == "exact":
        monkeypatch.setattr(dycore, "WRF_EXACT", True)
    if mode == "edge":
        cfg = replace(cfg, diff_6th_form="noaa_wrf39")
        monkeypatch.setattr(dycore, "_diff6_edge_work", lambda *a: None)
    events, seams = [], []

    def seam(name, fn, args, kwargs):
        if name == "dycore.add_diff6_row":
            seams.append(args[1])
        return fn(*args, **kwargs)

    if mode == "seam":
        monkeypatch.setattr(ad_seams, "HANDLER", seam)

    def mix(state, cfg, km, kh, specs, **kw):
        events.append("mix")
        for q, _, _, _, _, slot, _ in specs:
            state.scratch(q.shape, slot).fill(5)
        return {"smag_rqc", "smag_rqni"}

    def batch(state, cfg, mut, plan):
        events.append(tuple(plan[0]))
        for name, (src, dst) in zip(*plan[:2]):
            assert src is getattr(state, name[6:] + "0")
            assert dst is state.existing_scratch(name)
            assert dst.flat[0] == 5
            dst[...] += 1

    def single(q, out, *args, **kw):
        assert ("work" in kw) == (mode == "edge")
        slot = next(k for k in slots if s.existing_scratch(k) is out)
        events.append(slot)
        out[...] += 1

    monkeypatch.setattr(dycore, "_compute_wrf_smag_tendencies", mix)
    monkeypatch.setattr(dycore, "launch_diff6", single)
    monkeypatch.setattr(dycore, "launch_diff6_to_edge", single)
    monkeypatch.setattr(les_diff6, "launch", batch)
    monkeypatch.setattr(dycore, "_couple_dry_mixing_map_factor", lambda *_: events.append("couple"))
    dry = ["smag_ru", "smag_rv", "smag_rw", "smag_rth"]
    species = moist.SPECIES + moist.NSSL_SPECIES
    slots = dry + ["smag_r" + n for n in species] + ["smag_rqke_adv", "diff6_m", "smag_rtke"]
    dycore.prepare_fixed_tendencies(s, cfg)
    if mode == "exact":
        # Strict forcing folds relaxation later and defers the scalar filters.
        assert events == ["mix", *dry]
        assert all(s.existing_scratch("smag_r" + n).flat[0] == 5 for n in species)
        return
    remaining = [n for n in species if n not in ("qr", "qnr", "qc", "qni")
                 and (not cfg.moist_mix6_off or n not in moist.WRF_MOIST_ARRAY_SPECIES)]
    selected = ["smag_r" + n for n in remaining]
    middle = selected if mode in ("off", "seam", "alias", "edge") else [tuple(selected)]
    tail = [] if cfg.tke_mix6_off else ["diff6_m", "smag_rtke"]
    assert events == ["mix", *dry, *middle, "smag_rqke_adv", *tail, "couple"]
    if mode == "seam":
        assert seams == dry + selected + ["smag_rqke_adv", "smag_rtke", "smag_rtke"]
    for name in species:
        assert s.existing_scratch("smag_r" + name).flat[0] == 5 + (name in remaining)
    assert tke_budget.term(s, cfg, "diffusion_6th").flat[0] == int(not cfg.tke_mix6_off)


@pytest.mark.parametrize("common,explicit,selected", [
    (None, None, False), ("0", None, False), ("1", None, True),
    ("1", "0", False), ("1", "bad", False), ("0", "1", True), ("1", "1", True),
])
def test_diff6_switch_is_independent_and_only_selects_the_replay(
        case, monkeypatch, common, explicit, selected):
    from gpuwm.core import les_fast
    _, cfg, _, _ = case
    cfg = replace(cfg, whole_nest=None, nx=450, ny=450, spec_zone=1, h_sca_adv_order=5, diff_6th_factor=.12)
    for name, value in [("GPUWM_LES_FAST", common), ("GPUWM_LES_DIFF6_PACK", explicit)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert les_fast.selected("DIFF6_PACK", cfg) is selected
    for other in ("ROUTES", "THERMAL", "MOMENTUM", "SCALAR_TILE", "SCALAR_STRESS"):
        monkeypatch.delenv("GPUWM_LES_" + other, raising=False)
        assert not les_fast.selected(other, cfg)
    for nz in (49, 64, 80):
        assert les_fast.selected("DIFF6_PACK", replace(cfg, km_opt=2, nz=nz)) is selected
    for delta in (dict(nx=449), dict(ny=451), dict(nz=49), dict(nz=80),
                  dict(dx=300.), dict(dt=.5), dict(rk_ord=2), dict(mp_physics=8),
                  dict(diff_opt=1), dict(bl_pbl_physics=5), dict(use_theta_m=0), dict(moist=False),
                  dict(diff_6th_opt=1), dict(diff_6th_factor=.17), dict(diff_6th_slopeopt=1),
                  dict(diff_6th_form="wrf_461_whole_step"), dict(moist_mix6_off=True),
                  dict(rain_mix6_off=True), dict(specified=False), dict(nested=True), dict(open_x=True),
                  dict(open_y=True), dict(h_mom_adv_order=3), dict(h_sca_adv_order=2), dict(v_sca_adv_order=5),
                  dict(moist_adv_opt=4), dict(scalar_adv_opt=3), dict(zadvect_implicit=1),
                  dict(time_step_sound=6), dict(use_adaptive_time_step=True), dict(tke_budget=1),
                  dict(enable_severe_diagnostics=True), dict(nwp_diagnostics=1)):
        assert not les_fast.selected("DIFF6_PACK", replace(cfg, **delta)), delta


def test_diff6_joint_excludes_tiles_and_partial_inventories(case):
    s, cfg, rows, _ = case
    cfg = replace(cfg, whole_nest=None, nx=450, ny=450)
    assert not les_diff6.measured_rows(s, rows, cfg)
    s.p = SimpleNamespace(shape=(64, 450, 450))
    assert les_diff6.measured_rows(s, rows, cfg)
    assert not les_diff6.measured_rows(s, rows[:-1], cfg)
    assert not les_diff6.measured_rows(s, rows + [rows[-1]], cfg)
    assert not les_diff6.measured_rows(s, rows[:-1] + [rows[-2]], cfg)
    assert not les_diff6.measured_rows(s, rows[::-1], cfg)


@pytest.mark.parametrize("mode", ["enabled", "explicit_off", "thin", "missing", "alias", "strict"])
@pytest.mark.parametrize("km,width", [(3, 450), (2, 405), (2, 243)])
def test_fixed_tendencies_diff6_joint_calls(case, monkeypatch, mode, km, width):
    # Only metadata is needed to drive the full 450 x 450 x 64 dispatch.
    from itertools import count
    from gpuwm.core import les_fast
    s, cfg, _, _ = case
    cfg = replace(cfg, whole_nest=None, nx=width, ny=width, km_opt=km, spec_zone=1, h_sca_adv_order=5,
                  diff_6th_factor=.12, enable_severe_diagnostics=km == 2, nwp_diagnostics=int(km == 2))
    monkeypatch.setenv("GPUWM_LES_FAST", "1")
    monkeypatch.delenv("GPUWM_LES_DIFF6_PACK")
    if mode == "explicit_off":
        monkeypatch.setenv("GPUWM_LES_DIFF6_PACK", "0")
    if mode == "strict":
        monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    shape = (64, width, width - 1 if mode == "thin" else width)
    ptr = count(2**28, 2**28)

    class Metadata(SimpleNamespace):
        def __setitem__(self, key, value):
            assert key is Ellipsis and value == 0

    def array(dims):
        return Metadata(shape=dims, dtype=np.float32, flags=SimpleNamespace(c_contiguous=True),
                        data=SimpleNamespace(ptr=next(ptr)), nbytes=int(np.prod(dims))*4)

    class BaseMass:
        def __add__(self, other):
            return array(shape[1:])

    s.p, s.mub2d, s.msft = array(shape), BaseMass(), array(shape[1:])
    # The two host coefficient addresses can otherwise alias a simulated field.
    s.c1h, s.c2h = array((shape[0],)), array((shape[0],))
    slots = {}
    s.scratch = lambda dims, name: slots.setdefault(name, array(dims))
    s.existing_scratch = slots.get
    for k in moist.SPECIES + moist.NSSL_SPECIES:
        setattr(s, k+"0", array(shape))
        s.scratch(shape, "smag_r"+k)
    if mode == "alias":
        s.qc0 = s.qv0
    launches = []
    monkeypatch.setattr(dycore, "_compute_wrf_smag_tendencies",
                        lambda *a, **kw: {"smag_rqc"} if mode == "missing" else set())
    monkeypatch.setattr(dycore, "_can_filter_and_couple", lambda *a: False)
    monkeypatch.setattr(dycore, "_couple_dry_mixing_map_factor", lambda *a: None)
    monkeypatch.setattr(dycore, "launch_diff6", lambda *a, **kw: launches.append("row"))
    monkeypatch.setattr(les_diff6, "launch",
                        lambda state, cfg, mu, batch: launches.append(("batch", len(batch[1]))))
    assert les_fast.selected("DIFF6_PACK", cfg) == (mode != "explicit_off")
    dycore.prepare_fixed_tendencies(s, cfg)
    tke = ["row"] if km == 2 else []
    if mode == "enabled":
        assert launches == ["row"] * 4 + [("batch", 16)] + tke
    else:
        assert launches == ["row"] * (19 if mode == "missing" else 20) + tke


@pytest.mark.parametrize("explicit", [None, "1", "0"])
def test_moving_storm_diff6_scope(case, monkeypatch, explicit):
    from gpuwm.core import les_fast

    _, cfg, _, _ = case
    cfg = replace(cfg, whole_nest=None, km_opt=2, nx=405, ny=405, dx=111.1111145, dy=111.1111145,
                  dt=5./9., h_sca_adv_order=5, diff_6th_factor=.12,
                  uh_layers=1, enable_severe_diagnostics=True, nwp_diagnostics=1)
    monkeypatch.setenv("GPUWM_LES_FAST", "1")
    if explicit is None:
        monkeypatch.delenv("GPUWM_LES_DIFF6_PACK")
    else:
        monkeypatch.setenv("GPUWM_LES_DIFF6_PACK", explicit)
    top = les_fast.MOST_SIDE
    for nx in (*range(7, 461), 500, top):
        c = replace(cfg, whole_nest=None, nx=nx, ny=max(7, 467-nx), nssl_ccn_on=-(nx % 2), dx=10.+nx, dt=.05*nx)
        assert les_fast.selected("DIFF6_PACK", c) == (explicit != "0")
        assert les_fast._qualified(c) == frozenset({"DIFF6_PACK"})
    for d in (dict(nx=6), dict(ny=6), dict(nx=top+1), dict(ny=top+1), dict(nz=48), dict(nz=321),
              dict(km_opt=3), dict(km_opt=5), dict(dt=-.1), dict(diff_6th_slopeopt=1),
              dict(rain_mix6_off=True), dict(nssl_ccn_on=1), dict(use_adaptive_time_step=True)):
        assert not les_fast.selected("DIFF6_PACK", replace(cfg, **d, whole_nest=None)), d


def test_joint_storm_parts_compose_without_widening_mixing(monkeypatch):
    from gpuwm.core import arwen_plus, les_fast
    from test_downscale_arwen_plus import les_config

    cfg = les_config(km_opt=2, nz=64, nx=405, ny=405,
                     dx=111.11111450195312, dy=111.11111450195312,
                     dt=5./9., radt=9., diff_6th_factor=.12, nwp_diagnostics=1,
                     uh_layers=1, enable_severe_diagnostics=True, severe_diagnostics_start_minutes=0.)
    monkeypatch.setenv("GPUWM_LES_FAST", "1")
    monkeypatch.delenv("GPUWM_LES_DIFF6_PACK", raising=False)
    mixing = {"SCALAR_STRESS", "MOMENTUM", "ROUTES", "SCALAR_TILE"}
    for name in mixing | {"THERMAL"}:
        monkeypatch.delenv("GPUWM_LES_" + name, raising=False)
    with arwen_plus.offline_child_scope():
        assert les_fast._qualified(cfg) == mixing | {"DIFF6_PACK"}
        assert les_fast._qualified(replace(cfg, whole_nest=None, nx=243)) == mixing | {"DIFF6_PACK"}
        assert les_fast._qualified(replace(cfg, whole_nest=None, nx=47)) == {"DIFF6_PACK"}
        assert les_fast._qualified(replace(cfg, whole_nest=None, nx=461)) == mixing | {"DIFF6_PACK"}
        assert les_fast._qualified(replace(cfg, whole_nest=None, nx=les_fast.MOST_SIDE + 1)) == set()
        monkeypatch.setenv("GPUWM_LES_DIFF6_PACK", "0")
        assert not les_fast.selected("DIFF6_PACK", cfg)
        assert all(les_fast.selected(k, cfg) for k in mixing)
        assert not les_fast.selected("THERMAL", cfg)


@pytest.fixture
def joined(case, monkeypatch):
    from gpuwm.core import preflight
    s, cfg, _, mut = case
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: SimpleNamespace(compile_platform=("120", "13.4.92")))
    cfg = replace(cfg, km_opt=2)
    rows = dycore._smag2d_specs(s, None, None, time_t=True)
    return s, cfg, rows + [(s.tke0, None, None, s.c1h, s.c2h, "smag_rtke", "")], mut


def test_joined_rows_keep_their_sources_tendencies_and_coefficients(joined, monkeypatch):
    s, cfg, rows, mut = joined
    # Another factor for one row must reach that row alone.
    factor = dycore._diff6_factor
    monkeypatch.setattr(dycore, "_diff6_factor", lambda c, slot: .5 if slot == "smag_rw" else factor(c, slot))
    pairs, coefs = les_diff6.plan_rows(s, cfg, rows[::-1], mut)
    slots = ["smag_ru", "smag_rv", "smag_rw", "smag_rth", "smag_rtke"]
    source = {row[5]: row[0] for row in rows}
    assert len(pairs) == len(coefs) == 5
    for slot, (q, t), coef in zip(slots, pairs, coefs):
        assert q is source[slot] and t is s.existing_scratch(slot) and t.shape == q.shape
        want = (np.float32(dycore._diff6_factor(cfg, slot)) * np.float32(.015625)
                / (np.float32(2) * np.float32(dycore._diff6_dt(cfg, slot))))
        assert coef.tobytes() == want.tobytes(), slot


def test_joined_rows_refuse_what_the_one_launch_does_not_do(joined, monkeypatch):
    s, cfg, rows, mut = joined
    assert les_diff6.plan_rows(s, cfg, rows, mut) is not None
    for change in (dict(km_opt=4), dict(diff_opt=1), dict(bl_pbl_physics=5), dict(nested=True), dict(diff_6th_opt=1),
                   dict(tke_budget=1), dict(dt=-.4)):
        assert les_diff6.plan_rows(s, replace(cfg, **change), rows, mut) is None, change
    with monkeypatch.context() as m:
        m.setenv("GPUWM_NUMERICS", "strict")
        assert les_diff6.plan_rows(s, cfg, rows, mut) is None
    from gpuwm.core import preflight
    for card in (None, SimpleNamespace(compile_platform=None), SimpleNamespace(compile_platform=("86", "13.4.92"))):
        with monkeypatch.context() as m:
            m.setattr(preflight, "live_device_local_memory_profile", lambda: card)
            assert les_diff6.plan_rows(s, cfg, rows, mut) is None
    dry = ("smag_ru", "smag_rv", "smag_rw", "smag_rth", "smag_rtke")
    for slot in dry:
        assert les_diff6.plan_rows(s, cfg, [r for r in rows if r[5] != slot], mut) is None, slot
        wrong = [(*r[:3], r[3].copy(), *r[4:]) if r[5] == slot else r for r in rows]
        assert les_diff6.plan_rows(s, cfg, wrong, mut) is None, slot
    over = [(s.existing_scratch("smag_ru"), *r[1:]) if r[5] == "smag_ru" else r for r in rows]
    assert les_diff6.plan_rows(s, cfg, over, mut) is None
    assert les_diff6.plan_rows(s, cfg, rows, mut[:, ::-1]) is None


def test_the_log_says_why_the_five_rows_stay_apart(monkeypatch):
    from gpuwm.core import les_fast, preflight, storm_platform
    card = SimpleNamespace(backend="cuda", compile_platform=("120", "13.2.86"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: card)
    monkeypatch.setattr(les_fast, "_qualified", lambda cfg: frozenset({"DIFF6_PACK"}))
    monkeypatch.setattr(les_fast, "selected", lambda part, cfg: True)
    report = lambda km: les_fast.selection_report(SimpleNamespace(km_opt=km, nz=64)).get("wind_theta_tke_filter", "")
    assert "13.2.86 on RTX 50" in report(2) and "13.4.92" in report(2)
    assert not report(3)            # no row of turbulence energy: the one launch never takes such a nest
    card.compile_platform = ("86", "13.4.92")
    assert report(2).endswith("not compared on RTX 30")
    card.compile_platform = ("120", "13.4.92")
    assert not report(2)
    assert not storm_platform.filter_rows_off(None)


def test_joined_descriptor_and_last_block(joined, monkeypatch):
    s, cfg, rows, mut = joined
    batch = les_diff6.plan_rows(s, cfg, rows, mut)
    launches = []
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0))))
    monkeypatch.setattr(les_diff6, "_wide_kernel", lambda _, taper, edge, name: lambda *args: launches.append((taper, name, *args)))
    les_diff6.launch_rows(s, cfg, mut, batch)
    (taper, name, grid, block, args), = launches
    # Cells 3 to 32 and 3 to 11: one column of the second block, one row of its second.
    assert (taper, name) == (False, "les_diff6_rows")
    assert (grid, block, args[-2:]) == ((2, 2, 64 * 3), (32, 8, 1), (15, 36))
    assert args[9] is mut and args[10:12] == (0, 0)         # no taper: the mass stands in for the base geopotential
    raw = args[0].tobytes()
    assert len(raw) == 104          # struct Rows: ten addresses, five coefficients, one word to fill
    assert np.frombuffer(raw[:80], np.uint64).tolist() == [a.data.ptr for i in (0, 1) for a in (p[i] for p in batch[0])]
    assert raw[80:100] == np.array(batch[1], np.float32).tobytes()


@pytest.mark.parametrize("coupled", [False, True])
def test_joined_rows_take_the_place_of_the_five_launches(joined, monkeypatch, coupled):
    from gpuwm.core import les_fast
    s, cfg, _, _ = joined
    s.qke_adv, s.qke_adv0 = _array(s.p.shape), _array(s.p.shape)
    events = []
    monkeypatch.setattr(les_fast, "_qualified", lambda cfg: frozenset({"DIFF6_PACK"}))
    monkeypatch.setattr(les_diff6, "measured_rows", lambda state, rows, cfg: True)
    monkeypatch.setattr(dycore, "_can_filter_and_couple", lambda *a: coupled)
    monkeypatch.setattr(dycore, "_compute_wrf_smag_tendencies", lambda *a, **kw: events.append("mix"))
    monkeypatch.setattr(dycore, "_couple_dry_mixing_map_factor", lambda *a: events.append("couple"))
    monkeypatch.setattr(dycore, "_filter_and_couple", lambda state, cfg, slot, *a: events.append(slot + " coupled"))
    monkeypatch.setattr(dycore, "diff6_high_face", lambda state, cfg, slot, *a: events.append(slot + " face"))
    monkeypatch.setattr(dycore, "add_diff6_row", lambda cfg, slot, *a, **kw: events.append(slot))
    monkeypatch.setattr(les_diff6, "launch_rows", lambda *a: events.append("five"))
    monkeypatch.setattr(les_diff6, "launch", lambda *a: events.append("scalars"))
    dycore.prepare_fixed_tendencies(s, cfg)
    if coupled:
        dry = [slot + " coupled" for slot in ("smag_ru", "smag_rv", "smag_rw", "smag_rth")]
        assert events == ["mix", *dry, "scalars", "smag_rqke_adv", "smag_rtke"]
    else:
        assert events == ["mix", "five", "smag_ru face", "smag_rv face", "scalars", "smag_rqke_adv", "couple"]


def test_noaas_form_filters_up_to_the_edge_without_padded_copies(joined, monkeypatch):
    from gpuwm.core import les_fast, preflight
    s, cfg, rows, mut = joined
    noaa = replace(cfg, diff_6th_form="noaa_wrf39", diff_6th_factor=.12, diff_6th_factor2=.04)
    batch, five = les_diff6.plan(s, noaa, rows[:-1], mut), les_diff6.plan_rows(s, noaa, rows, mut)
    # NOAA's scalars have a factor of their own and the whole step; TKE keeps the first factor.
    for slot, coef in (("smag_rqv", batch[2]), ("smag_rtke", five[1][4]), ("smag_ru", five[1][0])):
        factor = .04 if slot == "smag_rqv" else .12
        assert coef == np.float32(factor) * np.float32(.015625) / (np.float32(2) * np.float32(dycore._diff6_dt(noaa, slot)))
    launches = []
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0))))
        m.setattr(les_diff6, "_wide_kernel", lambda _, taper, edge, name: lambda *args: launches.append((edge, name, *args[:2])))
        for c in (noaa, cfg):
            les_diff6.launch(s, c, mut, batch)
            les_diff6.launch_rows(s, c, mut, five)
    # 15 rows and 36 columns of cells; u and v have one more. The other form keeps three cells of distance.
    assert launches == [(True, "les_diff6_wide", (2, 2, 64 * 4), (32, 8, 1)), (True, "les_diff6_rows", (2, 2, 64 * 3), (32, 8, 1)),
                        (False, "les_diff6_wide", (2, 2, 64 * 4), (32, 8, 1)), (False, "les_diff6_rows", (2, 2, 64 * 3), (32, 8, 1))]
    events = []
    monkeypatch.setattr(les_fast, "_qualified", lambda cfg: frozenset({"DIFF6_PACK"}))
    monkeypatch.setattr(les_diff6, "measured_rows", lambda state, rows, cfg: True)
    monkeypatch.setattr(dycore, "_can_filter_and_couple", lambda *a: False)
    monkeypatch.setattr(dycore, "_compute_wrf_smag_tendencies", lambda *a, **kw: None)
    monkeypatch.setattr(dycore, "_couple_dry_mixing_map_factor", lambda *a: None)
    monkeypatch.setattr(dycore, "_diff6_edge_work", lambda *a: events.append("padded buffers"))
    monkeypatch.setattr(dycore, "diff6_high_face", lambda *a: events.append("face"))
    monkeypatch.setattr(dycore, "add_diff6_row", lambda cfg, slot, *a, **kw: events.append(slot))
    monkeypatch.setattr(les_diff6, "launch_rows", lambda *a: events.append("five"))
    monkeypatch.setattr(les_diff6, "launch", lambda *a: events.append("scalars"))
    dycore.prepare_fixed_tendencies(s, noaa)
    assert events == ["five", "scalars"]
    # Where the form was not compared, every row goes through its padded copies as before.
    events.clear()
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: SimpleNamespace(compile_platform=("86", "13.4.92")))
    dycore.prepare_fixed_tendencies(s, noaa)
    assert events[0] == "padded buffers" and not {"five", "scalars", "face"} & set(events) and len(events) == 22


def test_the_slope_taper_reaches_both_launches(joined, monkeypatch):
    """The base geopotential and WRF's limits along x and y, and only where the wide form was compared."""
    from gpuwm.core import preflight
    s, cfg, rows, mut = joined
    flat = replace(cfg, dx=250., dy=125.)
    steep = replace(flat, diff_6th_slopeopt=1, diff_6th_thresh=.2)
    base, s.phb = s.phb, _array((64 + 1, 15, 36))
    batch, five = les_diff6.plan(s, steep, rows[:-1], mut), les_diff6.plan_rows(s, steep, rows, mut)
    assert batch is not None and five is not None
    launches = []
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0))))
    monkeypatch.setattr(les_diff6, "_wide_kernel", lambda _, taper, edge, name: lambda *args: launches.append((taper, name, *args)))
    les_diff6.launch(s, steep, mut, batch)
    les_diff6.launch_rows(s, steep, mut, five)
    les_diff6.launch(s, flat, mut, batch)
    s.phb = base                    # a base state without terrain has one column: the ordinary launches do not taper there
    les_diff6.launch(s, steep, mut, batch)
    s.phb = _array((64 + 1, 15, 36))
    limits = tuple(np.float32(.2) * np.float32(9.81) * (np.float32(1) / np.float32(1 / d)) for d in (250., 125.))
    (scalars, five_rows, untapered, level) = launches
    assert scalars[:4] == (True, "les_diff6_wide", (2, 2, 64 * 8), (32, 8, 1))
    assert scalars[4][5].shape == (65, 15, 36) and scalars[4][9:11] == limits and scalars[4][-3:] == (16, 15, 36)
    assert five_rows[:3] == (True, "les_diff6_rows", (2, 2, 64 * 3))
    assert five_rows[4][9].shape == (65, 15, 36) and five_rows[4][10:12] == limits
    for launch in (untapered, level):
        assert launch[:3] == (False, "les_diff6_wide", (2, 2, 64 * 4)) and launch[4][5] is mut
    monkeypatch.setattr(dycore, "_launch_diff6_seam", lambda *a: launches.append(a))
    dycore.diff6_high_face(s, steep, "smag_ru", s.u0, s.u0, mut, s.c1h, s.c2h, "x")
    dycore.diff6_high_face(s, flat, "smag_ru", s.u0, s.u0, mut, s.c1h, s.c2h, "x")
    assert launches[-2][6] is s.phb and launches[-2][12:15] == (True, *limits)
    assert launches[-1][6] is mut and launches[-1][12:15] == (False, 0, 0)
    # A base geopotential over a tendency, or a compiler the form was not compared with.
    good, s.phb = s.phb, s.existing_scratch("smag_ru")
    assert les_diff6.plan(s, steep, rows[:-1], mut) is None and les_diff6.plan_rows(s, steep, rows, mut) is None
    s.phb = good
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: SimpleNamespace(compile_platform=("86", "13.4.92")))
    assert les_diff6.plan(s, steep, rows[:-1], mut) is None and les_diff6.plan(s, flat, rows[:-1], mut) is not None
    assert les_diff6.plan_rows(s, steep, rows, mut) is None
