"""ArWen+ admission for a standalone child, shared by review and execution."""

import os
from types import SimpleNamespace

import pytest

from gpuwm import numerics
from gpuwm.config import RunConfig
from gpuwm.core import arwen_plus as ap, regional_speed


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for key in (ap.ENV, *ap.PARTS, *ap.CONFLICTS, "GPUWM_FWD_SPEED_ALL", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(ap, "_SAID", set())
    monkeypatch.setattr(ap, "_DOMAINS", [])
    monkeypatch.setattr(ap, "_SETTLED", [])
    monkeypatch.setattr(ap, "_RUN_OFF", frozenset())


def child(**changes):
    values = dict(nx=450, ny=369, nz=49, dx=3000., dy=3000., ztop=20000.,
                  dt=15., run_seconds=3600., specified=True, nested=False,
                  mp_physics=8, use_theta_m=1, moist=True, moist_cq=True,
                  h_sca_adv_order=5, diff_opt=1, km_opt=4, damp_opt=3,
                  bl_pbl_physics=5, sf_sfclay_physics=5, sf_surface_physics=3,
                  ra_physics=4, ra_rrtmg_variant="rte-rrtmgp")
    return RunConfig(**{**values, **changes})


def active(cfg):
    return {part for part in ap.PARTS if ap.on(part, cfg)}


def ordinary(cfg):
    assert ap._word(ap.ENV) is False  # unset alone still permits the mapped UV kernels
    assert not active(cfg)
    assert not any(ap.on(part) or ap.moist_part(part, cfg) for part in ap.PARTS)
    assert not ap.scratch_slots(cfg)
    assert not ap.plan_words()
    assert ap.default_record()["on"] is False


def as_a_main_domain(cfg):
    """The parts ``cfg`` takes where it is the main domain of a forecast."""
    domain = SimpleNamespace(run=cfg, grid_id=1, parent_id=0)
    with ap.environment_scope():
        ap.settle_default(SimpleNamespace(domains=(domain,)))
        return active(cfg)


DRY = {"coordinate mixing": dict(), "full mixing": dict(diff_opt=2),
       "TEMPO": dict(mp_physics=900, diff_opt=2, bl_mynn_version="mynn_v611"),
       "GSD MYNN": dict(mp_physics=8, diff_opt=2, bl_mynn_version="gsd_41"),
       "YSU and Noah": dict(mp_physics=10, bl_pbl_physics=1, sf_sfclay_physics=1, sf_surface_physics=2, num_soil_layers=4),
       "variable step": dict(mp_physics=900, diff_opt=2, bl_mynn_version="mynn_v611", use_adaptive_time_step=True,
                             zadvect_implicit=1, w_crit_cfl=2.2)}


@pytest.mark.parametrize("initial", [None, ap.DEFAULT_WORD])
@pytest.mark.parametrize("suite", DRY)
def test_a_dry_child_takes_the_parts_of_a_main_domain_in_review_and_runner(monkeypatch, suite, initial):
    """THE BREAKAGE: every suite with dry theta but the aerosol-aware one of the HRRR recipes ran a downscaled child on
    the ordinary steps, 1.6 times as long each as the same suite's steps on a main domain."""
    cfg = child(use_theta_m=0, **DRY[suite])
    expected = as_a_main_domain(cfg)
    assert {"ARWEN_PLUS_ADVECTION", "ARWEN_PLUS_RK3_SLOW", "ARWEN_PLUS_ACOUSTIC", "ARWEN_PLUS_SCALARS"} <= expected
    assert ("ARWEN_PLUS_MIXING" in expected) == (cfg.diff_opt == 2)
    if initial:
        monkeypatch.setenv(ap.ENV, initial)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert active(cfg) == expected and ap.opened_nest(cfg) and ap.child_settings(cfg) == {}
        with ap.priced_for(SimpleNamespace(domains=(cfg,))):
            assert active(cfg) == expected
        with ap.offline_child_scope():
            ap.settle_child(cfg)
            assert active(cfg) == expected
    assert os.environ.get(ap.ENV) == initial
    assert not ap._SETTLED
    monkeypatch.setenv(ap.ENV, "0")
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        ordinary(cfg)


@pytest.mark.parametrize("change", [dict(obs_nudge_opt=1), dict(dfi_opt=1), dict(specified=False), dict(nested=True)])
def test_a_dry_child_no_main_domain_is_like_keeps_the_ordinary_steps(change):
    from copy import copy
    cfg = copy(child(use_theta_m=0))
    for key, value in change.items():
        object.__setattr__(cfg, key, value)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        ordinary(cfg)


@pytest.mark.parametrize("by_option", [False, True])
def test_dry_child_explicit_request_is_honoured(monkeypatch, by_option):
    cfg = child(use_theta_m=0)
    with ap.environment_scope():
        if by_option:
            from gpuwm.cli import build_parser
            args = build_parser().parse_args(["downscale", "parent", "--out", "child", "--arwen-plus"])
            ap.take_argument(args)
        else:
            monkeypatch.setenv(ap.ENV, "yes")
        with ap.offline_child_scope():
            ap.settle_child(cfg)
            assert ap.asked()
            assert active(cfg) == (set(ap.DYNAMICS) - {"ARWEN_PLUS_MIXING"}) | {"ARWEN_PLUS_LAND"}
            assert os.environ["GPUWM_FWD_SPEED_ALL"] == "1"
    assert ap.ENV not in os.environ


@pytest.mark.parametrize("mp", [8, 18])
def test_checked_moist_child_stays_fast_and_honours_opt_out(monkeypatch, mp):
    cfg = child(mp_physics=mp)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert ap._raw(ap.ENV) == ap.DEFAULT_WORD and ap.ENV not in os.environ
        assert active(cfg) == set(ap.DYNAMICS) | {"ARWEN_PLUS_LAND"}
        assert not ap.on("ARWEN_PLUS_MYNN")
        assert not ap.on("ARWEN_PLUS_RADIATION")
    monkeypatch.setenv(ap.ENV, "0")
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        ordinary(cfg)


def shinhong(**changes):
    return child(**{**dict(mp_physics=18, bl_pbl_physics=11, sf_sfclay_physics=1, sf_surface_physics=2,
                           num_soil_layers=4, sf_surface_mosaic=1, mosaic_cat=3), **changes})


@pytest.mark.parametrize("mosaic", [0, 1])
def test_shinhong_noah_child_takes_the_fused_dynamics_and_leaves_ruc_off(monkeypatch, mosaic):
    cfg = shinhong(sf_surface_mosaic=mosaic)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert ap._raw(ap.ENV) == ap.DEFAULT_WORD and ap.ENV not in os.environ
        assert active(cfg) == set(ap.DYNAMICS)
        assert not ap.moist_part("ARWEN_PLUS_LAND", cfg)
    monkeypatch.setenv(ap.ENV, "0")
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        ordinary(cfg)


@pytest.mark.parametrize("change", [
    dict(mp_physics=8), dict(sf_surface_physics=3, num_soil_layers=9, sf_surface_mosaic=0),
    dict(sf_surface_physics=4, sf_surface_mosaic=0), dict(bl_pbl_physics=1), dict(sf_urban_physics=1),
    dict(v_sca_adv_order=5, v_mom_adv_order=5), dict(zadvect_implicit=1),
])
def test_child_physics_between_the_checked_sets_takes_the_fused_dynamics_too(monkeypatch, change):
    opened(monkeypatch, shinhong(**change))


def opened(monkeypatch, cfg):
    """Every part that holds the nest, the words of its ordinary steps and the general price; nothing with ``ARWEN_PLUS=0``."""
    from dataclasses import replace
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert ap._raw(ap.ENV) == ap.DEFAULT_WORD and ap.ENV not in os.environ
        parts = {part for part in ap.PARTS if ap.holds(part, cfg)}
        assert active(cfg) == parts and {"ARWEN_PLUS_ADVECTION", "ARWEN_PLUS_RK3_SLOW", "ARWEN_PLUS_ACOUSTIC"} <= parts
        assert ap.ordinary_words(cfg) and ap.ordinary_words(replace(cfg, nx=100))
        assert not ap.planned_child(cfg) and ap._child_parts() is None
        with ap.priced_for(SimpleNamespace(domains=(cfg,))):
            assert active(cfg) == parts and ap.ordinary_words(cfg)
    assert ap.ordinary_words(cfg) == (cfg.diff_opt == 2 or cfg.mp_physics not in (8, 18))
    monkeypatch.setenv(ap.ENV, "0")
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        ordinary(cfg)


@pytest.mark.parametrize("change", [
    dict(moist_adv_opt=4), dict(scalar_adv_opt=3), dict(v_sca_adv_order=5),
    dict(zadvect_implicit=1), dict(bl_pbl_physics=1), dict(sf_surface_physics=2),
    dict(ra_rrtmg_variant="rrtmg_legacy"), dict(cu_physics=16), dict(diff_opt=2),
    dict(mp_physics=28), dict(mp_physics=10), dict(mp_physics=6), dict(use_adaptive_time_step=True),
])
def test_every_suite_of_a_moist_child_takes_the_parts_that_hold_it(monkeypatch, change):
    opened(monkeypatch, child(**change))


def test_a_nest_with_a_row_keeps_the_words_it_has_had(monkeypatch):
    """The two kinds in one process: only the nest without a row carries the ordinary order of terms."""
    with ap.offline_child_scope():
        row, other = child(), child(bl_pbl_physics=1)
        ap.settle_child(row), ap.settle_child(other)
        assert ap.planned_child(row) and not ap.ordinary_words(row)
        assert not ap.planned_child(other) and ap.ordinary_words(other)


@pytest.mark.parametrize("change", [dict(obs_nudge_opt=1), dict(chem_sets="smoke"), dict(km_opt=1), dict(damp_opt=1, diff_opt=2)])
def test_moist_combinations_without_a_joined_form_are_not_silently_opted_in(change):
    cfg = child(**change)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        ordinary(cfg)


def test_imported_child_keeps_the_callers_fast_default_scope(monkeypatch):
    monkeypatch.delenv("GPUWM_FAST_DEFAULTS")
    with ap.offline_child_scope():
        ap.settle_child(child())
        assert not ap.requested()
        assert not regional_speed.fast_defaults_active()
    assert "GPUWM_FAST_DEFAULTS" not in os.environ


@pytest.fixture(autouse=True)
def les_routes(monkeypatch, request):
    if request.node.originalname.startswith(("test_les_", "test_other_les_", "test_late_les_")):
        monkeypatch.setenv("GPUWM_LES_ROUTES", "1")


def les_config(**changes):
    values = dict(nx=450, ny=450, dx=100., dy=100., dt=0.4, mp_physics=18,
                  bl_pbl_physics=0, diff_opt=2, km_opt=3, mix_full_fields=False,
                  mix_isotropic=1, time_step_sound=4,
                  num_soil_layers=9, diff_6th_opt=2, spec_bdy_width=7, relax_zone=6)
    return child(**{**values, **changes})


def _exercise_candidate_transport(monkeypatch, cfg):
    """Exercise the carrier machinery separately from release admission."""
    from gpuwm.core import les_fast
    if cfg.km_opt != 2 and cfg.nz != 49:
        assert not les_fast.selected("ROUTES", cfg)
        monkeypatch.setattr(les_fast, "_qualified", lambda _: {"ROUTES"})


@pytest.mark.parametrize("levels", [49, 64, 80, 96])
@pytest.mark.parametrize("aggregate", ["0", "1"])
def test_les_km2_outside_the_scope_has_no_ordered_route(monkeypatch, levels, aggregate):
    from gpuwm.core import les_fast
    cfg = les_config(km_opt=2, nz=levels, dx=9., dy=9.)
    monkeypatch.setenv("GPUWM_LES_FAST", aggregate)
    monkeypatch.setenv("GPUWM_LES_ROUTES", "1")
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert not les_fast.selected("ROUTES", cfg)
        assert not ap.les_child(cfg)
        assert not ap._automatic_child(cfg)
        assert not ap.moist_part("ARWEN_PLUS_SCALARS", cfg)
        assert not ap.scratch_slots(cfg)
        ordinary(cfg)


@pytest.mark.parametrize("km", [2, 3])
@pytest.mark.parametrize("levels", [49, 80, 96])
def test_les_transport_only_inside_child_review_and_runner(monkeypatch, km, levels):
    from dataclasses import replace

    cfg = les_config(km_opt=km, nz=levels)
    _exercise_candidate_transport(monkeypatch, cfg)
    parts = set(ap.DYNAMICS) - {"ARWEN_PLUS_MIXING"}
    scalar = "ARWEN_PLUS_SCALARS"
    assert not ap.les_child(cfg)
    assert not ap.moist_part(scalar, cfg)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert ap.les_child(cfg) and ap._automatic_child(cfg)
        assert ap._raw(ap.ENV) == ap.DEFAULT_WORD and ap.ENV not in os.environ
        assert active(cfg) == parts
        assert not ap.on("ARWEN_PLUS_LAND")
        assert ap._word("ARWEN_PLUS_MIXING") is False  # diff6 reads the word
        assert ap.moist_part(scalar, cfg)
        expected = ap.scratch_slots(cfg)
        assert set(expected) == {"arwen_plus_scalar_frame"}
        assert expected["arwen_plus_scalar_frame"][:2] == (16, levels)
        copy = replace(cfg)
        with ap.priced_for(SimpleNamespace(domains=(copy,))):
            assert ap.les_child(copy) and active(copy) == parts
            assert ap.scratch_slots(copy) == expected
            assert ap._word("ARWEN_PLUS_MIXING") is False
        with ap.offline_child_scope():
            ap.settle_child(child())
            assert ap.on("ARWEN_PLUS_MIXING", child())
            assert ap.on("ARWEN_PLUS_LAND")
        assert active(cfg) == parts
    assert ap.ENV not in os.environ
    assert ap._word("ARWEN_PLUS_MIXING") is None
    assert not ap.moist_coordinates(cfg)
    assert not ap.moist_part(scalar, cfg)


@pytest.mark.parametrize("gate", [
    "strict", "fixed-strict", "exact", "loaded-exact", "defaults-off",
    "observer", "adjoint", "arwen-off", "no-ordered-advection",
])
def test_les_keeps_proof_and_ordinary_paths(monkeypatch, gate):
    from gpuwm import wrf_exact
    from gpuwm.core import ad_seams, launch_observer

    cfg = les_config(km_opt=2)
    _exercise_candidate_transport(monkeypatch, cfg)
    monkeypatch.setenv(ap.ENV, ap.DEFAULT_WORD)
    if gate == "strict":
        monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    elif gate == "fixed-strict":
        monkeypatch.setattr(numerics, "_mode", "strict")
    elif gate == "exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    elif gate == "loaded-exact":
        monkeypatch.setattr(wrf_exact, "ENABLED", True)
    elif gate == "defaults-off":
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    elif gate == "observer":
        monkeypatch.setattr(launch_observer, "OBSERVER", object())
    elif gate == "adjoint":
        monkeypatch.setattr(ad_seams, "HANDLER", object())
    elif gate == "no-ordered-advection":
        monkeypatch.setenv("GPUWM_DYCORE_FAST_ADVECTION", "0")
    else:
        monkeypatch.setenv(ap.ENV, "0")
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert not ap.les_child(cfg)
        ordinary(cfg)


@pytest.mark.parametrize("change", [
    dict(v_sca_adv_order=5), dict(v_mom_adv_order=5), dict(zadvect_implicit=1),
    dict(h_sca_adv_order=3), dict(scalar_adv_opt=4), dict(moist_adv_opt=3),
    dict(tke_budget=1), dict(tracer_opt=2), dict(nssl_3moment=2),
    dict(mp_physics=8), dict(bl_pbl_physics=5), dict(diff_opt=1),
    dict(mix_isotropic=0), dict(time_step_sound=6),
    dict(mix_full_fields=True), dict(hmix_k_diag=True), dict(sf_surface_physics=2),
    dict(cu_physics=16), dict(moist_cq=False), dict(nested=True), dict(obs_nudge_opt=1),
])
def test_other_les_combinations_keep_the_ordinary_route(change):
    cfg = les_config(**change)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert not ap.les_child(cfg)
        ordinary(cfg)


def test_les_selection_is_local_and_rechecks_proof_modes(monkeypatch):
    from gpuwm import wrf_exact
    from gpuwm.core import ad_seams, launch_observer

    cfg = les_config()
    monkeypatch.setenv("ARWEN_PLUS_MIXING", "1")
    monkeypatch.setattr(ap, "_RUN_OFF", ap._RUN_OFF | {"ARWEN_PLUS_MIXING"})
    # An unrelated domain's run-wide exclusions never changed the raw word.
    assert ap._word("ARWEN_PLUS_MIXING") is True
    with ap.offline_child_scope():
        assert ap._word("ARWEN_PLUS_MIXING") is True
        ap.settle_child(cfg)
        assert ap._word("ARWEN_PLUS_MIXING") is False
        for owner, name, value in (
                (None, "GPUWM_FAST_DEFAULTS", "0"),
                (None, "GPUWM_WRF_EXACT", "1"),
                (None, "GPUWM_NUMERICS", "strict"),
                (None, "GPUWM_DYCORE_FAST_ADVECTION", "0"),
                (numerics, "_mode", "strict"),
                (wrf_exact, "ENABLED", True),
                (launch_observer, "OBSERVER", object()),
                (ad_seams, "HANDLER", object())):
            with monkeypatch.context() as patch:
                if owner is None:
                    patch.setenv(name, value)
                else:
                    patch.setattr(owner, name, value)
                assert not ap.les_child(cfg)
                assert not ap.moist_coordinates(cfg)
                assert not active(cfg)
                assert not any(ap.on(p) or ap.moist_part(p, cfg) for p in ap.PARTS)
                assert not ap.scratch_slots(cfg)
            assert ap.les_child(cfg)
    assert ap._word("ARWEN_PLUS_MIXING") is True


@pytest.mark.parametrize("mp", (8, 18))
def test_les_rolling_checks_the_whole_tke_carrier(monkeypatch, mp):
    """No rolling writes can reach the TKE estimate, saved value or held rate."""
    import sys
    import numpy as np
    from gpuwm.core import scalar_pack as pack
    from gpuwm.core import advection  # load the real vertical-order selection before the stand-in
    from gpuwm.core import moist

    cfg = les_config(km_opt=2, mp_physics=mp)
    _exercise_candidate_transport(monkeypatch, cfg)
    shape = (cfg.nz, cfg.ny, cfg.nx)

    class Field:
        dtype = np.float32
        nbytes = 4 * int(np.prod(shape))
        flags = SimpleNamespace(c_contiguous=True)
        offset = 0

        def __init__(self):
            Field.offset += self.nbytes
            self.data = SimpleNamespace(ptr=Field.offset)
            self.shape = shape

    class State(SimpleNamespace):
        """The table of support maps holds its owners weakly."""
        __hash__ = object.__hash__

    state = State(has_msf=True, p=Field(), tke=Field(), tke0=Field())
    held = Field()
    state.existing_scratch = {"smag_rtke": held}.get
    names = [f"field{index}_" for index in range(16)]
    if mp == 8:
        names = moist.SPECIES + moist.ICE_MASS_SPECIES + moist.THOMPSON_NUMBER_SPECIES
    fixed = {}
    for name in names:
        setattr(state, name, Field())
        setattr(state, name + "0", Field())
        fixed[name] = Field()
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(ndarray=Field))
    monkeypatch.setattr(pack, "holds", lambda *_: True)
    monkeypatch.setattr(pack, "_species", lambda *_: [(name, True, 1) for name in names])
    monkeypatch.setattr(pack, "_own_record", lambda *_: "the record of the dry blocks")
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert advection.vertical_orders(cfg) == (3, 3)
        plan = pack.rolling_sources(state, cfg, fixed, cfg.dt)
        assert plan is not None
        assert plan.noted and plan.occupancy is not None
        for field, other in ((state.tke, getattr(state, names[0])), (state.tke0, fixed[names[-1]]),
                             (held, getattr(state, names[-1] + "0")), (held, state.tke0)):
            original = field.data.ptr
            field.data.ptr = other.data.ptr + other.nbytes - 4
            assert pack.rolling_sources(state, cfg, fixed, cfg.dt) is None
            field.data.ptr = original
        assert plan.tke == (state.tke, state.tke0, held)
        state.tke = None
        assert pack.rolling_sources(state, cfg, fixed, cfg.dt).noted


@pytest.mark.parametrize("km", [2, 3])
@pytest.mark.parametrize("levels", [49, 80])
@pytest.mark.parametrize("disabled", [None, ap.ENV, "ARWEN_PLUS_SCALARS", "ARWEN_PLUS_RK3_SLOW"])
def test_late_les_binding_keeps_the_vertical_pair_and_tke_private(monkeypatch, km, levels, disabled):
    import sys
    import numpy as np
    from gpuwm.core import nssl2_contract, step_scratch

    cfg = les_config(km_opt=km, nz=levels)
    _exercise_candidate_transport(monkeypatch, cfg)
    if disabled:
        monkeypatch.setenv(disabled, "0")
    shape = (levels, 4, 6)

    def field():
        return np.zeros(shape, np.float32)

    def rates():
        return SimpleNamespace(**{name: field() for name in ("ru", "rv", "rtheta", "rqv", "rqc")})

    class Binding:
        mode = nssl2_contract.DEFAULT_MODE
        dt_s, nssl_cccn, shapes = cfg.dt, 0.5e9, None

        def validate(self, state, dt):
            assert dt == cfg.dt

    driver = SimpleNamespace(nssl2_binding=Binding(), cumulus_tendencies=rates(),
                             radiation_tendencies=rates())
    names = ("p", "p_pp", "p_pp_old", "al_pp", "ww_pp", "tke", "tke0",
             "ru_t", "rv_t", "rw_t", "rph_t")
    private = {key: field() for key in ("smag_kmv", "smag_khv", "smag_rtke")}
    # The 450-square child cannot fit seven 32768-column stacks in rph_t.
    from gpuwm.core import hail
    workspace = hail.workspace_shape(levels, cfg.nx * cfg.ny)
    assert np.prod(workspace) > (levels + 1) * cfg.ny * cfg.nx
    private["hail_column_workspace"] = np.empty((7, levels, 5), np.float32)
    state = SimpleNamespace(physics=driver, _scratch=private.copy(), **{n: field() for n in names})
    xp = SimpleNamespace(ndarray=np.ndarray, float32=np.float32, uint32=np.uint32, stack=np.stack,
                         any=np.any, get_default_memory_pool=lambda: SimpleNamespace(free_all_blocks=lambda: None))
    hooks = SimpleNamespace(NSSL2ProductionBinding=Binding,
                            make_nssl2_production_binding=lambda *a, **kw: Binding())
    monkeypatch.setitem(sys.modules, "cupy", xp)
    monkeypatch.setitem(sys.modules, "gpuwm.core.nssl2_default_hooks", hooks)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert step_scratch.prepare_resident_nssl(state, cfg) == (disabled is None)
    for key, value in private.items():
        assert state._scratch[key] is value
    if disabled:
        assert "smag_km" not in state._scratch
        return
    for slot, owner in {"smag_km": "p_pp", "smag_kh": "p_pp_old", "pd_scale": "al_pp",
                        "moist_rq_t": "p_pp", "pd_divlow": "p_pp_old"}.items():
        assert state._scratch[slot] is getattr(state, owner)
        for other in (state.ww_pp, state.tke, state.tke0, *private.values()):
            assert not np.shares_memory(state._scratch[slot], other)
