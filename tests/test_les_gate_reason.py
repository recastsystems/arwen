"""A large-eddy nest on the ordinary steps says which of its settings keeps it there."""
import ast
import inspect
import textwrap
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest

from gpuwm import numerics
from gpuwm.config import RunConfig, piece_of
from gpuwm.core import arwen_plus as ap, les_fast, les_gate, preflight
from test_downscale_arwen_plus import les_config

GOOD = {key: value for row in les_gate.ACCEPTED for key, value in row.items()}


def _storm(**delta):
    return replace(les_config(km_opt=2, nssl_ccn_on=0, nx=405, ny=405, nz=64, dx=111.11111450195312,
                              dy=111.11111450195312, dt=5 / 9, radt=1., diff_6th_factor=.12, nwp_diagnostics=1,
                              uh_layers=1, enable_severe_diagnostics=True), **delta, whole_nest=None)


@pytest.fixture
def automatic(monkeypatch):
    for name in ("FAST", "MOMENTUM", "SCALAR_TILE", "SCALAR_STRESS", "ROUTES", "THERMAL"):
        monkeypatch.delenv("GPUWM_LES_" + name, raising=False)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr(numerics, "_mode", None)            # an earlier test may have fixed this process strict
    device = SimpleNamespace(backend="cuda", compile_platform=("120", "13.4.92"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: device)


def _read(function):
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    return ({n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
             and isinstance(n.value, ast.Name) and n.value.id == "cfg"}
            | {n.args[1].value for n in ast.walk(tree) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Name) and n.func.id == "getattr"
               and isinstance(n.args[0], ast.Name) and n.args[0].id == "cfg"})


def test_every_setting_the_gate_reads_has_an_accepted_value():
    read = set().union(*map(_read, (ap._les_suite, les_fast._storm_inventory, les_fast._storm_nest,
                                    les_fast._km2_candidate, les_fast._storm_filter)))
    missing = read - set(GOOD) - {"radt"}   # the radiation interval only separates two forms with km_opt = 3
    assert not missing
    assert set(GOOD) <= {f.name for f in fields(RunConfig)}


@pytest.mark.parametrize("scheme", [8, 18])
def test_an_accepted_nest_names_nothing(automatic, scheme):
    with ap.offline_child_scope():
        cfg = replace(_storm(), mp_physics=scheme)
        assert ap.les_child(cfg) and les_gate.stopped_by(cfg) == [] and les_gate.line([]) == ""
        assert "ROUTES" in les_fast.selection_report(cfg)["parts"]


@pytest.mark.parametrize("own,words", [
    (dict(mix_isotropic=0), "mix_isotropic = 0"),
    (dict(ra_physics=0, ra_lw_physics=1, ra_sw_physics=1), "ra_physics = 0, ra_lw_physics = 1, ra_sw_physics = 1"),
    (dict(diff_6th_factor=0.3), "diff_6th_factor = 0.3"),
    (dict(tke_budget=1), "tke_budget = 1"),
    (dict(sf_surface_physics=4), "sf_surface_physics = 4"),
    (dict(time_step_sound=6), "time_step_sound = 6"),
])
def test_one_setting_is_named_alone(automatic, own, words):
    with ap.offline_child_scope():
        cfg = _storm(**own)
        if ap.les_child(cfg):
            pytest.skip("the gate takes this setting now")
        said = les_gate.stopped_by(cfg)
        assert len(said) == 1 and said[0].startswith(words)
        assert said[0] in les_gate.line(said)


@pytest.mark.parametrize("key,far,side", [("nx", 40, "at least"), ("nx", 3000, "at most"),
                                          ("nz", 20, "at least"), ("nz", 900, "at most"),
                                          ("dx", 1000., "at most")])
def test_a_range_gives_the_nearest_accepted_value(automatic, key, far, side):
    with ap.offline_child_scope():
        cfg = _storm(**{key: far})
        said = les_gate.settings(cfg)
        assert len(said) == 1 and f"({side} " in said[0]
        near = type(far)(said[0].split(side)[1].rstrip(") "))
        assert les_gate._open(replace(cfg, **{key: near}, whole_nest=None))
        step = 1 if near < far else -1
        if isinstance(far, int):
            assert not les_gate._open(replace(cfg, **{key: near + step}, whole_nest=None))


def test_several_settings_and_a_width_the_nest_cannot_hold(automatic):
    with ap.offline_child_scope():
        said = les_gate.settings(_storm(mix_isotropic=0, tke_budget=1, nx=40))
        assert [row.split(" = ")[0] for row in said] == ["mix_isotropic", "nx", "tke_budget"]
        said = les_gate.settings(_storm(nx=150, ny=150, relax_zone=90))
        assert len(said) == 1 and said[0] == "relax_zone = 90"


def test_ordered_stage_is_not_named_when_it_does_not_run(automatic, monkeypatch):
    with ap.offline_child_scope():
        cfg = _storm(sf_surface_mosaic=1)
        assert not ap.les_child(cfg) and les_fast.selected("ROUTES", cfg)
        assert "ROUTES" not in les_fast.selection_report(cfg)["parts"]
        monkeypatch.setenv("GPUWM_LES_FAST", "0")
        assert les_gate.stopped_by(_storm()) == ["GPUWM_LES_FAST=0"]


def test_a_card_without_a_checked_form_is_said(automatic, monkeypatch):
    other = SimpleNamespace(backend="cuda", compile_platform=("120", "0.0.0"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: other)
    with ap.offline_child_scope():
        assert les_gate.stopped_by(_storm()) == ["this card, driver or compiler has no checked form of them"]


def test_the_automatic_decision_is_not_reported_as_the_users(automatic, monkeypatch):
    """settle_child writes ARWEN_PLUS=0 itself. The line still has to name the setting behind it."""
    monkeypatch.delenv("ARWEN_PLUS", raising=False)
    with ap.offline_child_scope():
        cfg = _storm(mix_isotropic=0)
        assert not ap._automatic_child(cfg)
        ap.settle_child(cfg)
        assert les_gate.stopped_by(cfg)[0].startswith("mix_isotropic = 0")


def test_the_line_gives_no_advice(automatic):
    """Naming the accepted value would read like advice to change the physics of a run for the sake of speed."""
    with ap.offline_child_scope():
        for own in (dict(v_mom_adv_order=5, v_sca_adv_order=5, zadvect_implicit=1), dict(sf_surface_physics=4),
                    dict(diff_opt=1), dict(relax_zone=300)):
            said = les_gate.line(les_gate.settings(_storm(**own)))
            for key, value in own.items():
                assert f"{key} = {value}" in said
            assert "needs" not in said and "(" not in said
            assert said.endswith("The forecast is the same to rounding; only the step takes longer.")


@pytest.mark.parametrize("ratio", [3, 4, 5, 7, 9, 10, 12])
def test_the_edge_of_a_derived_nest_keeps_the_ordered_stage(automatic, ratio):
    """gpuwm downscale gives a nest two parent cells of relaxation: 6 rows at 3:1, 20 at 10:1."""
    from gpuwm.downscale import child_lateral_zone
    with ap.offline_child_scope():
        for side in (48, 143, 144, 260, 460, 640):
            edge = child_lateral_zone({}, ratio=ratio, child_nx=side, child_ny=side,
                                      child_dx=300., child_dy=300., child_dt=1.5)
            cfg = _storm(nx=side, ny=side, dx=300., dy=300., dt=1.5, **edge)
            assert cfg.relax_zone == min(2 * ratio, side // 4) if ratio > 2 else True
            assert ap.les_child(cfg) and les_gate.stopped_by(cfg) == []
        assert not ap.les_child(_storm(nx=150, ny=150, relax_zone=75))


@pytest.mark.parametrize("own,taken", [((4, -1, -1), True), ((4, 4, 4), True), ((0, 4, 4), True),
                                       ((0, -1, -1), False), ((0, 4, 1), False), ((0, 1, 4), False),
                                       ((0, 4, -1), False), ((4, 1, 1), False), ((1, -1, -1), False)])
def test_both_spellings_of_the_radiation_are_one_scheme(automatic, own, taken):
    from gpuwm.config import radiation_scheme_ids
    cfg = _storm(ra_physics=own[0], ra_lw_physics=own[1], ra_sw_physics=own[2])
    assert les_fast.rte_rrtmgp(cfg) == taken
    try:
        assert (radiation_scheme_ids(cfg) == (4, 4)) == taken
    except ValueError:      # half a pair, or a contradiction
        assert not taken
    assert not les_fast.rte_rrtmgp(replace(cfg, ra_rrtmg_variant="rrtmg_legacy"))
    with ap.offline_child_scope():
        assert ap.les_child(cfg) == taken
        assert taken or [row.split(" = ")[0].split("_")[0] for row in les_gate.stopped_by(cfg)] == ["ra"]


@pytest.mark.parametrize("scheme,droplets", [(18, 0), (18, -1), (8, -1)])
def test_dry_theta_takes_the_ordered_stage_and_no_other_general_part(automatic, monkeypatch, scheme, droplets):
    """The transport of moisture and TKE and the interior diffusion read no kind of theta. The other
    general parts order their terms differently for dry theta, so that nest keeps its own launches."""
    from gpuwm.core import les_mixing
    monkeypatch.delenv("ARWEN_PLUS", raising=False)
    cfg = _storm(use_theta_m=0, mp_physics=scheme, nssl_ccn_on=droplets)
    assert not ap.les_child(cfg)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        for own in (cfg, replace(cfg)):
            assert ap.les_child(own) and les_gate.stopped_by(own) == [] and les_mixing._eligible(own)
            assert not ap.moist_coordinates(own)
            for part in ap.PARTS:
                want = part == "ARWEN_PLUS_SCALARS"
                assert ap.moist_part(part, own) == want and ap.on(part, own) == want
        report = les_fast.selection_report(cfg)
        assert {"ROUTES", "MOMENTUM", "SCALAR_STRESS", "SCALAR_TILE", "DIFF6_PACK"} <= set(report["parts"])
        assert "STREAM_COLUMNS" not in report["eligible_storm_operators"]
        assert not ap.les_child(_storm(use_theta_m=0, km_opt=3))


def test_moist_theta_keeps_its_parts(automatic, monkeypatch):
    monkeypatch.delenv("ARWEN_PLUS", raising=False)
    with ap.offline_child_scope():
        cfg = _storm()
        ap.settle_child(cfg)
        assert ap.moist_coordinates(cfg)
        assert {part for part in ap.PARTS if ap.moist_part(part, cfg)} == {
            "ARWEN_PLUS_ADVECTION", "ARWEN_PLUS_RK3_SLOW", "ARWEN_PLUS_ACOUSTIC", "ARWEN_PLUS_SCALARS"}


@pytest.mark.parametrize("theta", [0, 1])
@pytest.mark.parametrize("own", [dict(v_mom_adv_order=5, v_sca_adv_order=5, zadvect_implicit=1),
                                 dict(v_mom_adv_order=5, v_sca_adv_order=5), dict(zadvect_implicit=1),
                                 dict(v_sca_adv_order=5)])
@pytest.mark.parametrize("scheme", [8, 18])
def test_diffusion_does_not_depend_on_the_vertical_transport(automatic, scheme, own, theta):
    """gpuwm domain writes fifth-order, partly implicit vertical advection for HRRR regions. Diffusion never
    reads it. Only the ordered transport does, and the line says exactly that."""
    from gpuwm.core import les_mixing
    with ap.offline_child_scope():
        cfg = _storm(mp_physics=scheme, use_theta_m=theta, **own)
        if theta == 0 and len(own) == 3:
            pytest.skip("the ordered transport has this form")
        assert les_mixing._eligible(cfg) and not ap.les_child(cfg)
        report = les_fast.selection_report(cfg)
        assert set(report["parts"]) == {"DIFF6_PACK", "MOMENTUM", "SCALAR_STRESS", "SCALAR_TILE"}
        assert report["eligible_storm_operators"] == ["TKE_DIFFUSION", "HEAD", "WIND", "BRICK", "MARCH"]
        said = les_gate.line(les_gate.stopped_by(cfg), cfg)
        assert said.startswith("the transport of moisture and TKE in this nest takes the ordinary steps")
        assert all(f"{key} = {value}" in said for key, value in own.items())
        for other in (dict(v_sca_adv_order=2), dict(h_sca_adv_order=3), dict(diff_opt=1)):
            assert les_gate.line(les_gate.stopped_by(replace(cfg, **other)), replace(cfg, **other)).startswith(
                "this nest takes the ordinary large-eddy steps")


@pytest.mark.parametrize("factor", [0.06, 0.08, 0.10, 0.12, 0.25])
@pytest.mark.parametrize("scheme", [8, 18])
def test_the_filter_factor_is_only_an_argument(automatic, scheme, factor):
    """gpuwm domain lowers the factor with the depth of the nesting: 0.12, 0.10, 0.08, 0.06."""
    with ap.offline_child_scope():
        cfg = _storm(mp_physics=scheme, diff_6th_factor=factor)
        assert ap.les_child(cfg) and not les_gate.stopped_by(cfg)
        assert "DIFF6_PACK" in les_fast.selection_report(cfg)["parts"]
        assert not ap.les_child(replace(cfg, diff_6th_factor=0.0))


@pytest.mark.parametrize("scheme", [8, 18])
def test_the_slope_taper_holds_back_only_the_filter(automatic, monkeypatch, scheme):
    """And that only on a card and compiler its packed form was not compared with."""
    with ap.offline_child_scope():
        cfg = _storm(mp_physics=scheme, diff_6th_factor=0.08, diff_6th_slopeopt=1)
        assert ap.les_child(cfg) and not les_gate.stopped_by(cfg)
        assert "DIFF6_PACK" in les_fast.selection_report(cfg)["parts"]
        device = SimpleNamespace(backend="cuda", compile_platform=("86", "13.4.92"))
        monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: device)
        assert ap.les_child(cfg)
        assert set(les_fast.selection_report(cfg)["parts"]) == {"MOMENTUM", "ROUTES", "SCALAR_STRESS", "SCALAR_TILE"}
        said = les_gate.line(les_gate.stopped_by(cfg), cfg)
        assert said.startswith("the sixth-order filter of the moisture fields in this nest takes the ordinary steps")
        assert "because of: diff_6th_slopeopt = 1 (the faster form was not compared on RTX 30). " in said
        # The form and second factor that a nest from an HRRR region carries.
        cfg = replace(cfg, diff_6th_form="noaa_wrf39", diff_6th_factor2=0.04)
        assert ap.les_child(cfg)
        assert "because of: diff_6th_slopeopt = 1; diff_6th_form = noaa_wrf39" in les_gate.line(
            les_gate.stopped_by(cfg), cfg)


@pytest.mark.parametrize("scheme", [8, 18])
def test_the_vertical_form_of_an_hrrr_region(automatic, scheme):
    """Fifth order with the implicit solve is a form of the ordered transport too, for dry theta."""
    with ap.offline_child_scope():
        cfg = _storm(mp_physics=scheme, use_theta_m=0, v_mom_adv_order=5, v_sca_adv_order=5, zadvect_implicit=1)
        assert ap.les_child(cfg) and not les_gate.stopped_by(cfg)
        assert "ROUTES" in les_fast.selection_report(cfg)["parts"]
        for other in (dict(use_theta_m=1), dict(v_mom_adv_order=3), dict(v_sca_adv_order=3), dict(zadvect_implicit=0),
                      dict(v_mom_adv_order=3, v_sca_adv_order=3)):
            assert not ap.les_child(replace(cfg, **other)), other


@pytest.mark.parametrize("scheme", [8, 18])
def test_small_windows_take_the_same_parts(automatic, scheme):
    """The steps of a nest in windows ask with the window, and the size of the nest decides."""
    with ap.offline_child_scope():
        cfg = _storm(mp_physics=scheme, nx=260, ny=260, relax_zone=20)
        whole = les_fast.selection_report(cfg)
        for nx, ny in ((135, 135), (87, 260), (48, 48), (44, 44)):
            own = piece_of(cfg, nx=nx, ny=ny)
            assert les_fast.selection_report(own) == whole, (nx, ny)
            assert les_gate.window_line(cfg, own) == ""


def test_the_line_names_windows_too_narrow_for_the_edge_rows(automatic, monkeypatch):
    with ap.offline_child_scope():
        cfg = _storm(nx=260, ny=260, relax_zone=30)
        own = piece_of(cfg, nx=60)
        assert ap.les_child(cfg) and not ap.les_child(own) and les_gate.window_line(cfg, piece_of(cfg, nx=61)) == ""
        said = les_gate.window_line(cfg, own)
        assert said.startswith("the transport of moisture and TKE in the windows of this nest (60 x 260 cells with their edges) "
                               "takes the ordinary steps, its diffusion the fast ones, because of: relax_zone = 30. ")
        for part in ("MOMENTUM", "SCALAR_STRESS", "SCALAR_TILE"):
            monkeypatch.setenv("GPUWM_LES_" + part, "0")
        said = les_gate.window_line(cfg, own)
        assert said.startswith("the windows of this nest (60 x 260 cells with their edges) take the ordinary large-eddy steps")


def test_the_window_comes_from_the_run_itself():
    one, two = SimpleNamespace(tile_cfg="window"), SimpleNamespace(tile_cfg=None)
    assert les_gate.window(SimpleNamespace(_run=one)) == "window"
    assert les_gate.window(SimpleNamespace(_run=SimpleNamespace(runs=[two, one]))) == "window"
    assert les_gate.window(None) is None and les_gate.window(lambda *a: None) is None


def test_a_small_nest_keeps_its_deeper_list(automatic, monkeypatch):
    """Lowering the bound of the fast steps must not give a line about depth to a nest that never had one."""
    from gpuwm import offline_child
    from gpuwm.downscale import note_ladder_past_fast_levels
    said = []
    monkeypatch.setattr(offline_child, "_warn_resolution_once", lambda text, **more: said.append(text))
    with ap.offline_child_scope():
        note_ladder_past_fast_levels(_storm(nx=120, ny=120, nz=400))
        assert said == []
        note_ladder_past_fast_levels(_storm(nx=260, ny=260, nz=400))
        assert len(said) == 1 and "at most 320" in said[0]


@pytest.mark.parametrize("asked", ["", "1"])
@pytest.mark.parametrize("scheme", [8, 18])
@pytest.mark.parametrize("own", [
    dict(use_theta_m=0), dict(use_theta_m=0, v_mom_adv_order=5, v_sca_adv_order=5, zadvect_implicit=1),
    dict(diff_6th_slopeopt=1), dict(diff_6th_factor=.25)])
def test_the_pieces_of_a_nest_past_the_fast_steps_take_none_of_the_newest(automatic, monkeypatch, asked, scheme, own):
    """Such a nest takes the ordinary steps whole. A piece of it is small enough for them, and must not."""
    monkeypatch.setenv("ARWEN_PLUS", asked)
    with ap.offline_child_scope():
        cfg = _storm(mp_physics=scheme, nx=3000, ny=630, **own)
        try:
            ap.settle_child(cfg)
        except ValueError:
            assert asked and cfg.use_theta_m        # asked for by name, and refused by name
            return
        for size in ((3000, 630), (303, 350), (146, 146), (103, 119)):
            piece = piece_of(cfg, nx=size[0], ny=size[1])
            assert not ap.les_child(piece), size
            assert not les_fast.selection_report(piece)["parts"], size
            assert les_gate.window_line(cfg, piece) == ""
        assert f"nx = 3000 (at most {les_fast.MOST_SIDE if scheme == 18 else les_fast.MOST_SIDE_THOMPSON})" in les_gate.line(les_gate.stopped_by(cfg), cfg)


def test_the_pieces_of_a_smaller_nest_keep_the_fast_steps(automatic):
    with ap.offline_child_scope():
        cfg = _storm(use_theta_m=0)
        ap.settle_child(cfg)
        assert ap.les_child(cfg) and ap.les_child(piece_of(cfg, nx=119, ny=146)) and les_gate.stopped_by(cfg) == []


def test_every_road_that_builds_tiles_says_what_the_windows_run(automatic, monkeypatch, capsys):
    """A nest built straight into host memory has its tiles later than one filled from the card."""
    import inspect
    from gpuwm import offline_child_run as run
    source = inspect.getsource(run)
    assert source.count(" _say_les_windows(cfg, stepper)\n") == 2
    assert source.index("streaming.store_domain_builder(bundle, clock=clock)))\n") < source.rindex("\n        _say_les_windows(cfg, stepper)\n")
    logged = []
    monkeypatch.setattr(run, "_log", lambda event, **more: logged.append((event, more["window"], more["parts"])))
    with ap.offline_child_scope():
        cfg = _storm(use_theta_m=0)
        ap.settle_child(cfg)
        for nx in (119, 47):                  # the size of the nest decides, not that of the window
            stepper = SimpleNamespace(_run=SimpleNamespace(tile_cfg=piece_of(cfg, nx=nx)))
            run._say_les_windows(cfg, stepper)
            event, size, parts = logged.pop()
            assert (event, size) == ("child_les_windows", [nx, cfg.ny]) and "ROUTES" in parts
            assert "the windows of this nest" not in capsys.readouterr().err
        run._say_les_windows(cfg, None)
    assert not logged
