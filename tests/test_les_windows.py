"""A large-eddy nest in windows: a window takes the ordered transport or the ordinary one, never the general joined form.

The ordered form adds in the order of the ordinary steps, the general joined form does not. A window is asked with the
size of its nest, on one card and on several alike, so the two answers of a pair must agree at every size.
"""
from dataclasses import replace

import pytest

from gpuwm.config import piece_of
from gpuwm.core import arwen_plus as ap, les_fast
from test_les_gate_reason import _storm, automatic  # noqa: F401

HRRR = dict(v_mom_adv_order=5, v_sca_adv_order=5, zadvect_implicit=1, diff_6th_factor=0.08, diff_6th_slopeopt=1,
            diff_6th_form="noaa_wrf39", diff_6th_factor2=0.04)
FORMS = {"dry 3/3": dict(use_theta_m=0), "dry 5/5": dict(use_theta_m=0, **HRRR),
         "moist 3/3": dict(use_theta_m=1), "moist 5/5": dict(use_theta_m=1, **HRRR)}
SIZES = sorted({size for n in range(40, 301) for size in ((n, n), (n, 260), (260, n))} | {(12, 12), (30, 148), (111, 148)})


def _asked(cfg):
    parts = {part for part in ap.PARTS if ap.on(part, cfg)}
    return ap.les_child(cfg), "ARWEN_PLUS_SCALARS" in parts or ap.moist_part("ARWEN_PLUS_SCALARS", cfg), parts


@pytest.mark.parametrize("scheme", [8, 18])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("nest", [(260, 260), (500, 300), (501, 300), (2880, 50), (2881, 50), (700, 630), (700, 641)])
def test_no_size_splits_the_pair(automatic, scheme, form, nest):  # noqa: F811
    with ap.offline_child_scope():
        cfg = _storm(mp_physics=scheme, nx=nest[0], ny=nest[1], relax_zone=20, **FORMS[form])
        ap.settle_child(cfg)
        whole, joined, _ = _asked(cfg)
        fits = max(nest) <= 2880 and min(nest) <= 640 if scheme == 18 else max(nest) <= 500
        assert whole == joined == (fits and form != "moist 5/5")
        split = [size for size in SIZES for ordered, joined, parts in [_asked(piece_of(cfg, nx=size[0], ny=size[1]))]
                 if ordered != joined or parts and not ordered or ordered and not whole]
        split += [size for size in SIZES for ordered, joined, parts in [_asked(replace(cfg, nx=size[0], ny=size[1], whole_nest=None))]
                  if ordered != joined or parts and not ordered]      # and a nest of this size
        assert not split, (len(split), split[:6])


@pytest.mark.parametrize("scheme", [8, 18])
@pytest.mark.parametrize("form", FORMS)
def test_a_window_answers_like_its_nest(automatic, scheme, form):  # noqa: F811
    """While the two bands of edge rows leave a cell between them."""
    with ap.offline_child_scope():
        cfg = _storm(mp_physics=scheme, nx=260, ny=260, relax_zone=20, **FORMS[form])
        ap.settle_child(cfg)
        whole = _asked(cfg), les_fast.selection_report(cfg)
        other = [size for size in SIZES if min(size) >= 44 for own in [piece_of(cfg, nx=size[0], ny=size[1])]
                 if (_asked(own), les_fast.selection_report(own)) != whole]
        assert not other, (len(other), other[:6])


@pytest.mark.parametrize("theta", [0, 1])
@pytest.mark.parametrize("scheme,side,cards", [(8, 460, 2), (18, 460, 2), (18, 461, 2), (18, 640, 4)])
def test_a_nest_over_several_cards_runs_what_it_runs_on_one(automatic, scheme, theta, side, cards):  # noqa: F811
    from gpuwm.core import les_gate
    with ap.offline_child_scope():
        cfg = _storm(mp_physics=scheme, nx=side, ny=300, use_theta_m=theta)
        ap.settle_child(cfg)
        for own in (cfg, piece_of(cfg, nx=side // cards + 22)):
            assert ap.les_child(own)
            assert {"ROUTES", "MOMENTUM", "SCALAR_STRESS"} <= set(les_fast.selection_report(own)["parts"])
        assert les_gate.line(les_gate.stopped_by(cfg), cfg) == ""


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("scheme,nest", [(18, (700, 700)), (18, (641, 2880)), (18, (2881, 300)), (8, (501, 260)), (8, (700, 700))])
def test_the_whole_nest_decides_for_its_pieces(automatic, scheme, nest, form):  # noqa: F811
    """A window, a slab or a run that carries on takes no fast part of its own when the whole nest is past their sizes."""
    with ap.offline_child_scope():
        cfg = _storm(mp_physics=scheme, nx=nest[0], ny=nest[1], relax_zone=20, **FORMS[form])
        ap.settle_child(cfg)
        whole = les_fast.selection_report(cfg)
        assert not whole["parts"] and not whole["eligible_storm_operators"]
        for size in SIZES:
            assert les_fast.selection_report(piece_of(cfg, nx=size[0], ny=size[1])) == whole, size
        small = _storm(mp_physics=scheme, nx=300, ny=300, relax_zone=20, **FORMS[form])
        ap.settle_child(small)          # the next nest of the process is asked for itself
        assert les_fast.selection_report(small)["parts"]
