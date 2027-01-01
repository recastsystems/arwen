"""A large-eddy nest inside a running forecast takes the diffusion parts of a downscale child, by its configuration."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm.config import nest_size_of, piece_of
from gpuwm.core import arwen_plus as ap, les_fast, les_mixing
from test_les_diagnostic_ccn import _storm, automatic  # noqa: F401  (fixture)

DIFFUSION = ("SCALAR_STRESS", "SCALAR_TILE", "MOMENTUM", "DIFF6_PACK")
KERNELS = ("TKE_DIFFUSION", "HEAD", "WIND", "BRICK", "MARCH")


def _inner(**delta):
    return replace(_storm(), **{**dict(specified=False, nested=True), **delta}, whole_nest=None)


@pytest.mark.parametrize("mp", (8, 18))
@pytest.mark.parametrize("theta_m,order,implicit", ((1, 3, 0), (0, 5, 1), (0, 3, 0)))
def test_inner_nest_takes_the_diffusion(automatic, mp, theta_m, order, implicit):  # noqa: F811
    cfg = _inner(mp_physics=mp, use_theta_m=theta_m, v_sca_adv_order=order, v_mom_adv_order=order,
                 zadvect_implicit=implicit, nssl_ccn_on=-1)
    assert les_fast.inner_nest(cfg) and les_fast.forced_edges(cfg) and les_mixing._eligible(cfg)
    assert all(les_fast.selected(part, cfg) for part in DIFFUSION)
    assert all(les_fast.storm_operator(cfg, name) for name in KERNELS)
    # A slab or a window steps on a thread of its own and asks the same configuration.
    with ThreadPoolExecutor(1) as other:
        assert other.submit(les_fast.selected, "SCALAR_STRESS", cfg).result()


def test_the_rest_keeps_the_ordinary_steps(automatic, monkeypatch):  # noqa: F811
    cfg = _inner()
    assert not any(les_fast.selected(part, replace(cfg, nested=False, specified=True)) for part in DIFFUSION)
    for delta in (dict(specified=True), dict(open_x=True), dict(nested=False), dict(km_opt=4, bl_pbl_physics=5),
                  dict(nz=48)):
        assert not any(les_fast.selected(part, replace(cfg, **delta)) for part in DIFFUSION), delta
    # The energy budget reads the terms one by one. The packed filter leaves TKE out, and stays.
    assert [part for part in DIFFUSION if les_fast.selected(part, replace(cfg, tke_budget=1))] == ["DIFF6_PACK"]
    monkeypatch.setenv("GPUWM_LES_FAST", "0")
    assert not any(les_fast.selected(part, cfg) for part in DIFFUSION)


def test_the_line_of_the_domain_names_the_parts(automatic):  # noqa: F811
    assert ap._les_labels(_inner()) == ap._les_labels(_inner(nx=200, ny=200)) != []
    assert ap._les_labels(replace(_inner(), nested=False, specified=True)) == []


@pytest.mark.parametrize("mp", (8, 18))
def test_inner_nest_opens_only_the_ordered_scalars(automatic, monkeypatch, mp):  # noqa: F811
    cfg = _inner(mp_physics=mp, nssl_ccn_on=-1)
    # With dry theta the general packed stage stays.
    assert not ap.les_inner(replace(cfg, use_theta_m=0))
    others = ap._MOIST_PARTS - {"ARWEN_PLUS_SCALARS"}
    assert ap.les_inner(cfg) and ap.moist_part("ARWEN_PLUS_SCALARS", cfg) and not ap.les_child(cfg)
    assert not any(ap.moist_part(part, cfg) for part in others)
    # The parent takes its own parts, and what the run settles for all of its domains does not hear of the nest.
    assert not any(ap.holds(part, cfg) for part in ap.PARTS)
    parent = replace(cfg, nested=False, specified=True, km_opt=4, bl_pbl_physics=5)
    assert not ap.les_inner(parent) and ap.unsupported(SimpleNamespace(domains=(parent, cfg))) == []
    ap._settle_parts(SimpleNamespace(domains=(parent, cfg)))
    off, ap._RUN_OFF = ap._RUN_OFF, frozenset()
    assert "ARWEN_PLUS_SCALARS" not in off
    for name in ("GPUWM_LES_ROUTES", "GPUWM_LES_FAST", "ARWEN_PLUS", "ARWEN_PLUS_SCALARS"):
        with monkeypatch.context() as m:
            m.setenv(name, "0")
            assert not ap.les_inner(cfg), name


def test_adaptive_clock_and_spacing_of_an_inner_nest(automatic):  # noqa: F811
    cfg = _inner(use_adaptive_time_step=True)
    for delta in (dict(), dict(dt=.7), dict(time_step_sound=6), dict(dx=1000., dy=1000., dt=3.)):
        own = replace(cfg, **delta)
        assert all(les_fast.selected(part, own) for part in DIFFUSION), delta
        assert ap.les_inner(own) and ap.moist_part("ARWEN_PLUS_SCALARS", own)
        assert not ap.les_child(own) and not ap.moist_part("ARWEN_PLUS_ADVECTION", own)
    for delta in (dict(use_adaptive_time_step=False, time_step_sound=6), dict(km_opt=3),
                  dict(use_theta_m=0), dict(tke_budget=1), dict(moist_adv_opt=4)):
        assert not ap.les_inner(replace(cfg, **delta)), delta
    closure = DIFFUSION[:3]
    assert not any(les_fast.selected(part, _inner(dx=1001., dy=1001.)) for part in closure)
    with ap.offline_child_scope():
        for delta in (dict(use_adaptive_time_step=True), dict(dx=1001., dy=1001.), dict(time_step_sound=6)):
            assert not any(les_fast.selected(part, _storm(**delta)) for part in closure), delta


@pytest.mark.parametrize("mp,ccn", [(18, -1), (18, 0), (8, -1)])
def test_spacing_of_a_downscale_child(automatic, mp, ccn):  # noqa: F811
    cfg = _storm(mp_physics=mp, nssl_ccn_on=ccn, dx=1000., dy=1000., dt=1.5)
    assert not ap.les_child(cfg)
    with ap.offline_child_scope():
        for spacing in (401., 2000 / 3, 1000.):
            child = replace(cfg, dx=spacing, dy=spacing)
            assert ap.les_child(child)
            assert all(les_fast.selected(part, child) for part in DIFFUSION)
        for delta in (dict(dx=999.), dict(dx=1001., dy=1001.), dict(use_theta_m=0), dict(v_mom_adv_order=5),
                      dict(v_sca_adv_order=5), dict(zadvect_implicit=1), dict(use_adaptive_time_step=True),
                      dict(time_step_sound=6)):
            child = replace(cfg, **delta)
            assert not ap.les_child(child), delta
            assert not any(les_fast.selected(part, child) for part in DIFFUSION[:3]), delta


def test_each_nest_of_a_run_is_judged_by_its_own_size(automatic):  # noqa: F811
    # Breakage: with one size for the process, the nest that settled last decided for all: a nest of 700 cells ran the
    # parts it was never compared with, or one of 135 lost them.
    small, large = _inner(nx=135, ny=135), _inner(nx=700, ny=700)
    window = piece_of(large, nx=152, ny=152)
    assert (window.nx, window.ny) == (152, 152) and nest_size_of(window) == (700, 700)
    for _ in range(2):          # asked in turn, as the nests of a run step in turn
        for part in DIFFUSION:
            assert les_fast.selected(part, small), part
            assert not les_fast.selected(part, large) and not les_fast.selected(part, window), part
        assert ap.les_inner(small) and not ap.les_inner(large) and not ap.les_inner(window)
    # Windows of a nest that takes the parts take them too, narrower than any whole nest that does.
    narrow = piece_of(small, nx=40, ny=135)
    assert all(les_fast.selected(part, narrow) for part in DIFFUSION) and ap.les_inner(narrow)
    assert not les_fast.selected("MOMENTUM", _inner(nx=40, ny=135))


@pytest.mark.parametrize("mp,most", ((18, (dict(nx=2880, ny=640), dict(nx=640, ny=2880))), (8, (dict(nx=500, ny=500),))))
def test_an_inner_nest_and_a_child_of_its_own_have_the_same_sizes(automatic, mp, most):  # noqa: F811
    # Breakage: a nest of 500 x 300 cells, or of 200 levels, ran the ordinary steps inside a forecast and the fast ones
    # as a downscale child.
    def both(**size):
        inner = all(les_fast.selected(part, _inner(mp_physics=mp, **size)) for part in DIFFUSION)
        with ap.offline_child_scope():
            assert les_fast._storm_nest(_storm(mp_physics=mp, **size)) == inner, size
        return inner
    for size in (*most, dict(nx=461, ny=300), dict(nx=48, ny=48), dict(nx=200, ny=200, nz=200), dict(nz=320)):
        assert both(**size), size
        beyond = {side: cells + 1 for side, cells in size.items()} if size in most else dict(nx=47)
        assert not both(**{**size, **beyond}), beyond
    assert not both(nz=321)
