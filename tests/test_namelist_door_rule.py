"""The WRF namelist door either runs what a namelist names or refuses it.

Each test here pins one setting the importer used to swap without running
it (2026-10-12 golden namelist lane): the namelist asked for one thing, the
model ran another, and the only record was a line in the import report.
"""
from __future__ import annotations

import tomllib

import pytest

from gpuwm.namelist_import import (
    NamelistRefusal, WRF_DEFAULT_ONLY, import_namelists)
from test_namelist_import import INPUT_TEXT, WPS_TEXT, _pair


def _import(tmp_path, inp=INPUT_TEXT, wps=WPS_TEXT):
    return import_namelists(*_pair(tmp_path, wps=wps, inp=inp))


# ---- mp_physics = 55 (Jensen-ISHMAEL) -------------------------------------

# Gate successor: test_ishmael_is_refused_by_name_instead_of_running_morrison; the assertions cover the admitted behavior.
def test_ishmael_imports_natively_without_morrison_substitution(tmp_path):
    from gpuwm.experiment import build_experiment
    inp = INPUT_TEXT.replace("mp_physics = 10, 10", "mp_physics = 55, 55")
    text, report = _import(tmp_path, inp)
    experiment = build_experiment(tomllib.loads(text), source="native mp55")
    assert all(domain.run.mp_physics == 55 for domain in experiment.domains)
    assert not any(row.key == "mp_physics" for row in report.substitutions)


def test_morrison_by_its_own_number_imports_with_no_substitution(tmp_path):
    text, report = _import(tmp_path)
    assert all(domain["mp_physics"] == 10
               for domain in tomllib.loads(text).get("domain", [])
               if "mp_physics" in domain) or \
        tomllib.loads(text)["shared"]["mp_physics"] == 10
    assert not any(s.key == "mp_physics" for s in report.substitutions)


# Gate successor: test_ishmael_refusal_lists_beside_other_refusals; the assertions cover the admitted behavior.
def test_ishmael_admission_keeps_unrelated_refusals(tmp_path):
    # Retiring the scheme refusal does not admit invalid theta settings.
    inp = INPUT_TEXT.replace("mp_physics = 10, 10", "mp_physics = 55, 55") \
        .replace(" use_theta_m = 0,", " use_theta_m = 7,")
    with pytest.raises(NamelistRefusal) as caught:
        _import(tmp_path, inp)
    message = str(caught.value)
    assert "use_theta_m" in message
    assert "is not ported" not in message


# Gate successor: test_config_loader_names_ishmael_too; the assertions cover the admitted behavior.
def test_config_loader_retires_only_the_ishmael_refusal():
    from gpuwm.config import unported_mp_scheme_refusal

    refusal = unported_mp_scheme_refusal(55)
    assert refusal is None
    # These P3 and WDM ports are independently qualified and already merged.
    assert unported_mp_scheme_refusal(52) is None
    assert unported_mp_scheme_refusal(26) is None
    assert unported_mp_scheme_refusal(11) is None
    assert unported_mp_scheme_refusal(10) is None


# ---- mp_tend_radar (operational fork radar latent heating) -----------------

# Replaces test_radar_latent_heating_request_is_refused_not_run_unheated
# (e46cdd44a): mp_tend_radar = 1 is now applied on the WRF-input door, so the
# refusal holds only where the input carries no tendency (GRIB, met_em); the
# application and the 0-or-1 rule are the two tests after this one.
def test_radar_latent_heating_without_a_tendency_is_refused(tmp_path):
    # Over GRIB or met_em input there is no cloud analysis, so no tendency:
    # wrf.exe would read zero-filled slots and remove all microphysics
    # heating.  Refused, naming the breakage and both ways through.
    inp = INPUT_TEXT.replace("&physics\n", "&physics\n mp_tend_radar = 1,\n")
    with pytest.raises(NamelistRefusal) as caught:
        _import(tmp_path, inp)
    message = str(caught.value)
    assert message.startswith("&physics mp_tend_radar = [1]")
    assert "radar latent heating requested on d01" in message
    assert "RAD_TTEN_DFI" in message
    assert "storms would get no latent heating anywhere" in message
    assert "gpuwm run --wrfinput" in message
    assert "[radar_heating]" in message
    assert caught.value.keys == (("physics", "mp_tend_radar"),)


def test_radar_latent_heating_applies_where_the_wrf_input_carries_it(tmp_path):
    # The WRF-input door passes the domains whose input carries
    # RAD_TTEN_DFI_1..4 and TTEN_TIMES; there the request is applied.
    inp = INPUT_TEXT.replace("&physics\n", "&physics\n mp_tend_radar = 1,\n")
    _, report = import_namelists(*_pair(tmp_path, wps=WPS_TEXT, inp=inp),
                                 wrfinput_radar_tendency_domains=(1, 2))
    fixed = {(f.section, f.key): f for f in report.fixed}
    row = fixed[("physics", "mp_tend_radar")]
    assert row.fixed_value == 1
    assert "radar latent heating on d01, d02" in row.reason
    assert "mp_tend_lim is the namelist's" in row.reason
    assert ("physics", "mp_tend_radar") not in {
        (d.section, d.key) for d in report.dropped}


def test_radar_latent_heating_must_be_zero_or_one(tmp_path):
    inp = INPUT_TEXT.replace("&physics\n", "&physics\n mp_tend_radar = 2,\n")
    with pytest.raises(NamelistRefusal) as caught:
        import_namelists(*_pair(tmp_path, wps=WPS_TEXT, inp=inp),
                         wrfinput_radar_tendency_domains=(1, 2))
    assert "must be 0 or 1" in str(caught.value)


def test_a_per_domain_off_list_is_inert_as_in_2_9_0(tmp_path):
    # Breakage (2.9.1 verify): "mp_tend_radar = 0, 0", the usual nested
    # spelling of "off", was refused as "must be one value"; 2.9.0 read it
    # as inert.  A uniform list says what the single entry says.
    inp = INPUT_TEXT.replace("&physics\n", "&physics\n mp_tend_radar = 0, 0,\n")
    _, report = _import(tmp_path, inp)
    dropped = {(d.section, d.key): d.reason for d in report.dropped}
    assert "inert" in dropped[("physics", "mp_tend_radar")]


def test_a_list_that_differs_by_domain_is_refused_with_its_reason(tmp_path):
    inp = INPUT_TEXT.replace("&physics\n", "&physics\n mp_tend_radar = 1, 0,\n")
    with pytest.raises(NamelistRefusal) as caught:
        import_namelists(*_pair(tmp_path, wps=WPS_TEXT, inp=inp),
                         wrfinput_radar_tendency_domains=(1, 2))
    assert "differs by domain" in str(caught.value)


def test_radar_latent_heating_off_is_inert(tmp_path):
    inp = INPUT_TEXT.replace("&physics\n", "&physics\n mp_tend_radar = 0,\n")
    _, report = _import(tmp_path, inp)
    dropped = {(d.section, d.key): d.reason for d in report.dropped}
    assert "is off; inert" in dropped[("physics", "mp_tend_radar")]
    assert "mp_tend_radar" not in {s.key for s in report.substitutions}


# ---- ra_sw_eclipse ----------------------------------------------------------

#: 2024-04-08 15:00-21:00 UTC is a row of WRF's eclipse table.
ECLIPSE_DAY = {
    "start_year = 1999, 1999,": "start_year = 2024, 2024,",
    "start_month = 05, 05,": "start_month = 04, 04,",
    "start_day = 03, 03,": "start_day = 08, 08,",
    "end_year = 1999, 1999,": "end_year = 2024, 2024,",
    "end_month = 05, 05,": "end_month = 04, 04,",
    "end_day = 03, 03,": "end_day = 08, 08,",
}


def _on_eclipse_day(text, *, wps=False):
    if wps:
        return text.replace("1999-05-03", "2024-04-08")
    for old, new in ECLIPSE_DAY.items():
        assert old in text, old
        text = text.replace(old, new)
    return text


def test_eclipse_inside_the_run_imports_with_the_window_named(tmp_path):
    inp = _on_eclipse_day(INPUT_TEXT).replace(
        "&physics\n", "&physics\n ra_sw_eclipse = 1,\n")
    text, report = _import(tmp_path, inp, wps=_on_eclipse_day(WPS_TEXT, wps=True))
    assert tomllib.loads(text)["shared"]["ra_sw_eclipse"] == 1
    fixed = {(f.section, f.key): f for f in report.fixed}
    assert "2024-04-08 15:00-21:00 UTC" in fixed[("physics", "ra_sw_eclipse")].reason


def test_eclipse_switch_outside_every_eclipse_is_exact(tmp_path):
    # 1999-05-03 12-18 UTC: no row of WRF's table, so WRF's obscuration is
    # zero at every call and the switch computes ra_sw_eclipse = 0 exactly.
    inp = INPUT_TEXT.replace("&physics\n", "&physics\n ra_sw_eclipse = 1,\n")
    text, report = _import(tmp_path, inp)
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    plain, _ = _import(plain_dir, INPUT_TEXT)
    fixed = {(f.section, f.key): f for f in report.fixed}
    row = fixed[("physics", "ra_sw_eclipse")]
    assert row.fixed_value == [1, 1] and "no eclipse between" in row.reason
    assert "ra_sw_eclipse" not in {s.key for s in report.substitutions}
    # The model configuration is the one ra_sw_eclipse = 0 gives.
    assert tomllib.loads(text) == tomllib.loads(plain)


def test_eclipse_window_includes_the_last_radiation_call(tmp_path):
    # A run ending at 14:50 UTC with radt = 12 min evaluates its last
    # radiation call at 15:02, inside the 15:00 row: refused.
    inp = _on_eclipse_day(INPUT_TEXT).replace(
        "&physics\n", "&physics\n ra_sw_eclipse = 1,\n")
    inp = inp.replace(" run_hours = 6,", " run_hours = 2,\n run_minutes = 50,")
    inp = inp.replace("end_hour = 18, 18,", "end_hour = 14, 14,\n end_minute = 50, 50,")
    wps = _on_eclipse_day(WPS_TEXT, wps=True).replace(
        "2024-04-08_18:00:00", "2024-04-08_14:50:00")
    text, _ = _import(tmp_path, inp, wps=wps)
    assert tomllib.loads(text)["shared"]["ra_sw_eclipse"] == 1


def test_eclipse_table_is_wrfs_pinned_file():
    from gpuwm.eclipse_windows import eclipse_windows, eclipses_during
    from datetime import datetime

    windows = eclipse_windows()
    assert len(windows) == 242
    assert [w.label() for w in eclipses_during(datetime(2017, 8, 21),
                                               datetime(2017, 8, 22))] \
        == ["2017-08-21 15:00-21:00 UTC"]


# ---- top_lid ------------------------------------------------------------------

def test_omitted_top_lid_is_wrfs_open_top(tmp_path):
    # Registry.EM_COMMON:2898 defaults top_lid to .false.: wrf.exe runs an
    # open top for a namelist that does not say otherwise.
    assert "top_lid" not in INPUT_TEXT
    text, report = _import(tmp_path)
    from gpuwm.experiment import build_experiment
    exp = build_experiment(tomllib.loads(text), source="omitted top_lid")
    assert all(domain.run.top_lid is False for domain in exp.domains)
    assert "top_lid" not in {a.key for a in report.defaults_applied}


@pytest.mark.parametrize("spelled, expected", [
    (".true., .true.", True), (".false., .false.", False)])
def test_stated_top_lid_imports_as_stated(tmp_path, spelled, expected):
    inp = INPUT_TEXT.replace("&dynamics\n", f"&dynamics\n top_lid = {spelled},\n")
    text, _ = _import(tmp_path, inp)
    from gpuwm.experiment import build_experiment
    exp = build_experiment(tomllib.loads(text), source="stated top_lid")
    assert all(domain.run.top_lid is expected for domain in exp.domains)


def test_omitted_top_lid_is_open_even_for_a_shipped_profile_suite(tmp_path):
    # Thompson/YSU/MM5/Noah with RRTMG is a shipped single-domain profile.
    # A WRF namelist that omits top_lid describes WRF's open top, and gets
    # it; the profile, whose lid was sealed until 3.0.20, now says the same.
    from gpuwm.physics_compat import implicit_runtime_switches
    suite = dict(mp_physics=8, sf_sfclay_physics=1, sf_surface_physics=2,
                 bl_pbl_physics=1, cu_physics=0, num_soil_layers=4,
                 ra_lw_physics=4, ra_sw_physics=4)
    assert implicit_runtime_switches(**suite)["top_lid"] is False
    inp = (INPUT_TEXT.replace("mp_physics = 10, 10", "mp_physics = 8, 8")
           .replace("sf_sfclay_physics = 91, 91", "sf_sfclay_physics = 1, 1")
           .replace("bl_pbl_physics = 11, 11", "bl_pbl_physics = 1, 1")
           .replace("cu_physics = 1, 0,", "cu_physics = 0, 0,")
           .replace("cudt = 5, 0,", "cudt = 0, 0,"))
    text, _ = _import(tmp_path, inp)
    assert "\ntop_lid = false\n" in "\n" + text

# ---- &chem (owner, 2026-10-12: map onto WOOF's chemistry or refuse) ----------

def _with_chem(body: str) -> str:
    return INPUT_TEXT + "&chem\n" + body + "/\n"


def test_gocart_simple_maps_with_its_background_oxidants(tmp_path):
    from gpuwm.namelist_chem import _sources_for
    assert "cams-oxidants" in _sources_for("gocart_simple", {"emiss_opt": 0})
    assert "edgar-v81" not in _sources_for("gocart_simple", {"emiss_opt": 0})
    assert "edgar-v81" in _sources_for("gocart_simple", {"emiss_opt": 1})
    text, _ = _import(tmp_path, _with_chem(
        " chem_opt = 300, 300,\n chem_conv_tr = 0, 0,\n"
        " aer_ra_feedback = 0, 0,\n dust_opt = 1,\n seas_opt = 1,\n"
        " gas_drydep_opt = 1, 1,\n aer_drydep_opt = 1, 1,\n"))
    shared = tomllib.loads(text)["shared"]
    assert shared["chem_sets"] == "gocart_simple"
    assert "cams-oxidants" in shared["chem_sources"]


def test_dust_only_maps_onto_woofs_dust_set(tmp_path):
    text, _ = _import(tmp_path, _with_chem(
        " chem_opt = 401, 401,\n chem_conv_tr = 0, 0,\n dust_opt = 1,\n"))
    assert tomllib.loads(text)["shared"]["chem_sets"] == "dust"


def test_uncarried_chemistry_package_is_refused_with_the_menu(tmp_path):
    with pytest.raises(NamelistRefusal) as caught:
        _import(tmp_path, _with_chem(" chem_opt = 2, 2,\n"))
    message = str(caught.value)
    assert "chem_opt = 2 is not carried" in message
    assert "chem_opt = 300 (gocart_simple)" in message
    assert "chem_opt = 401 (dust)" in message
    assert "none of the requested species" in message


def test_per_domain_chemistry_switch_is_refused(tmp_path):
    with pytest.raises(NamelistRefusal, match="one species set for the whole"):
        _import(tmp_path, _with_chem(" chem_opt = 300, 0,\n"))


def test_fork_smoke_number_needs_the_fork(tmp_path):
    # chem_opt = 18 is the operational fork's smoke; stock WRF v4.7.1 has no
    # such package, so a stock namelist asking for it is refused.
    with pytest.raises(NamelistRefusal, match="chem_opt = 18 is not carried"):
        _import(tmp_path, _with_chem(" chem_opt = 18, 18,\n"))


def test_uncarried_chem_control_at_a_non_default_value_is_refused(tmp_path):
    with pytest.raises(NamelistRefusal) as caught:
        _import(tmp_path, _with_chem(
            " chem_opt = 401, 401,\n chem_conv_tr = 0, 0,\n"
            " depo_fact = 0.5, 0.5,\n"))
    assert "&chem depo_fact" in str(caught.value)
    assert "would not be honoured" in str(caught.value)


def test_turning_off_a_process_the_set_always_runs_is_refused(tmp_path):
    with pytest.raises(NamelistRefusal) as caught:
        _import(tmp_path, _with_chem(
            " chem_opt = 300, 300,\n chem_conv_tr = 0, 0,\n"
            " aer_drydep_opt = 0, 0,\n"))
    assert "always on in 'gocart_simple'" in str(caught.value)


def test_chemistry_registry_table_is_wrfs_471_chem_vocabulary():
    from gpuwm.namelist_chem import registry_keys
    keys = registry_keys()
    assert len(keys) == 118
    assert keys["chem_opt"]["default"] == "0"
    assert keys["plumerisefire_frq"]["default"] == "180"

# ---- hailcast_opt (GPU WRF diagnostic) -------------------------------------

def test_omitted_hailcast_preserves_stock_option_off_history_contract(tmp_path):
    text, _ = _import(tmp_path)
    from gpuwm.config import RunConfig
    shared = tomllib.loads(text)["shared"]
    assert shared.get("hailcast_opt", RunConfig.__dataclass_fields__["hailcast_opt"].default) == -1


def test_hailcast_request_reaches_the_gpu_diagnostic(tmp_path):
    inp = INPUT_TEXT.replace(
        "&physics\n", "&physics\n hailcast_opt = 1, 1,\n haildt = 60, 60,\n")
    text, report = _import(tmp_path, inp)
    shared = tomllib.loads(text)["shared"]
    assert shared["hailcast_opt"] == 1
    assert shared["haildt"] == 60
    assert "hailcast_opt" not in {s.key for s in report.substitutions}


def test_hailcast_off_preserves_explicit_opt_out(tmp_path):
    inp = INPUT_TEXT.replace(
        "&physics\n", "&physics\n hailcast_opt = 0, 0,\n haildt = 0, 0,\n")
    text, _ = _import(tmp_path, inp)
    shared = tomllib.loads(text)["shared"]
    assert shared["hailcast_opt"] == 0
    assert shared["haildt"] == 0


def _domains(tmp_path, text):
    from gpuwm.experiment import load_experiment
    path = tmp_path / "tree.toml"
    path.write_text(text)
    return [d.run for d in load_experiment(path).domains]


def test_hail_and_lightning_on_the_nest_alone_are_imported_per_domain(tmp_path):
    """max_domains keys in WRF: the usual storm namelist runs them on the
    convection-permitting nest only, and was refused as "per-domain values
    must be identical"."""
    inp = INPUT_TEXT.replace("&physics\n", (
        "&physics\n hailcast_opt = 0, 1,\n haildt = 0, 60,\n"
        " lightning_option = 0, 3,\n lightning_dt = 30., 30.,\n do_radar_ref = 1,\n"))
    text, report = _import(tmp_path, inp)
    parent, nest = _domains(tmp_path, text)
    assert (parent.hailcast_opt, nest.hailcast_opt, nest.haildt) == (0, 1, 60)
    assert (parent.lightning_option, nest.lightning_option) == (0, 3)
    assert (parent.lightning_dt, nest.lightning_dt) == (0, 30)
    assert parent.do_radar_ref == nest.do_radar_ref == 1
    # The parent's interval is read by nothing there, and the report says so.
    assert "lightning_dt[1]" in {row.key for row in report.dropped}


def test_a_short_hail_or_lightning_list_leaves_the_nest_without_it_as_wrf_does(tmp_path):
    inp = INPUT_TEXT.replace("&physics\n", "&physics\n hailcast_opt = 1,\n lightning_option = 3,\n do_radar_ref = 1,\n")
    text, report = _import(tmp_path, inp)
    parent, nest = _domains(tmp_path, text)
    assert (parent.hailcast_opt, nest.hailcast_opt) == (1, 0)
    assert (parent.lightning_option, nest.lightning_option) == (3, 0)
    assert "hailcast_opt" in report.format()

# ---- DFI carries the native controls through the stock door -----------------

@pytest.mark.parametrize('selector',(1,2,3))
def test_digital_filter_request_is_carried(tmp_path,selector):
    inp = INPUT_TEXT + f"&dfi_control\n dfi_opt = {selector},\n dfi_nfilter = 7,\n dfi_bckstop_year=1999, dfi_bckstop_month=5, dfi_bckstop_day=3, dfi_bckstop_hour=11, dfi_bckstop_minute=58,\n dfi_fwdstop_year=1999, dfi_fwdstop_month=5, dfi_fwdstop_day=3, dfi_fwdstop_hour=12, dfi_fwdstop_minute=2,\n/\n"
    text,report = _import(tmp_path,inp)
    shared = tomllib.loads(text)['shared']
    assert shared['dfi_opt'] == selector
    assert shared['dfi_nfilter'] == 7
    assert shared['dfi_savehydmeteors'] == 0
    assert not any(s.key == 'dfi_opt' for s in report.substitutions)


def test_dfi_off_keeps_its_companions_out_of_forecast_identity(tmp_path):
    a,_ = _import(tmp_path)
    b,_ = _import(tmp_path,INPUT_TEXT+' &dfi_control\n dfi_opt=0, dfi_nfilter=4, /\n')
    assert tomllib.loads(a) == tomllib.loads(b)

# ---- &stoch selectors with no consumer --------------------------------------

@pytest.mark.parametrize("line, operation", [
    ("rand_perturb = 1, 1,", "RAND_PERT random-pattern array"),
    ("perturb_bdy = 1,", "lateral boundary tendencies of U, V and T"),
    ("perturb_chem_bdy = 1,", "lateral boundaries of chemical tracers"),
    ("multi_perturb = 1, 1,", "multi-perturbation option"),
    ("pert_thom = .true., .true.,", "Thompson microphysics"),
    ("pert_mynn = .true., .true.,", "MYNN boundary-layer scheme"),
    ("pert_noah = .true., .true.,", "Noah land-surface scheme"),
    ("pert_farms = .true., .true.,", "FARMS shortwave scheme"),
    ("pert_deng = .true., .true.,", "Deng shallow-cumulus scheme"),
    ("pert_cld3 = .true., .true.,", "CLD3 cloud-fraction scheme"),
])
def test_unconsumed_stochastic_selector_names_the_lost_operation(
        tmp_path, line, operation):
    # The refusal used to be one sentence about uncalibrated spread for every
    # selector, supported or not; it now says what WRF would have perturbed
    # and that nothing here consumes it.
    with pytest.raises(NamelistRefusal) as caught:
        _import(tmp_path, INPUT_TEXT + "&stoch\n " + line + "\n/\n")
    message = str(caught.value)
    assert operation in message
    assert "no runtime consumer" in message
    assert "calibrated" not in message
    # rand_perturb feeds no forecast field: its refusal names the missing
    # history field instead (gpuwm/ensemble_admission.py).
    assert ("only the RAND_PERT history and restart field would be missing"
            if line.startswith("rand_perturb") else
            "would remain unperturbed") in message

# Release census replacements (reviewed against the merged sources).
# Census: test_digital_filter_request_is_refused_by_name is covered by test_digital_filter_request_is_carried.


def test_restart_true_says_the_import_starts_a_new_forecast(tmp_path):
    """The switch was one line among the unread keys, and `gpuwm go` then
    ran a cold start where wrf.exe would have continued a run."""
    inp = INPUT_TEXT.replace("restart = .false.", "restart = .true.")
    text, report = import_namelists(*_pair(tmp_path, inp=inp))
    said = [w for w in report.warnings if w.startswith("restart = .true.")]
    assert len(said) == 1
    assert "new forecast" in said[0] and "--restart-from" in said[0]
    assert "wrfrst_d01_1999-05-03_12:00:00" in said[0]
    assert text == import_namelists(*_pair(tmp_path))[0]
    assert not import_namelists(*_pair(tmp_path))[1].warnings


def test_a_nest_stops_at_its_own_end(tmp_path):
    """wrf.exe takes run_* for d01 only and stops a nest at its own end_* (share/set_timekeeping.F).

    THE BREAKAGE: the nest ran to the end of the run, and fed back all the way.
    """
    inp = INPUT_TEXT.replace("end_hour = 18, 18", "end_hour = 18, 15")
    text, report = import_namelists(*_pair(tmp_path, inp=inp))
    assert [w for w in report.warnings if w.startswith("d02 stops at its own end_*, 1999-05-03_15:00:00")]
    assert text.count("end_time = 1999-05-03T15:00:00") == 1
    assert text.index("end_time = ") > text.index("grid_id = 2")
    # The same end, or a later one, says nothing.
    for same in ("end_hour = 18, 18", "end_hour = 18, 21"):
        text, report = import_namelists(*_pair(tmp_path, inp=INPUT_TEXT.replace("end_hour = 18, 18", same)))
        assert not report.warnings and "end_time" not in text
    # An hour left out for the nest is WRF's 12, which is its start here: wrf.exe would not run it at all.
    text, report = import_namelists(*_pair(tmp_path, inp=INPUT_TEXT.replace("end_hour = 18, 18", "end_hour = 18")))
    assert "end_* of d02 is 1999-05-03_12:00:00, not after its start" in report.warnings[0]
    assert "end_time" not in text


def test_a_nest_stops_at_its_own_end_without_a_run_length(tmp_path):
    """Without run_* the end_* columns had to be equal; the run ends with d01 and a nest at its own end."""
    without = "\n".join(line for line in INPUT_TEXT.splitlines()
                        if not line.strip().startswith(("run_days", "run_hours", "run_minutes", "run_seconds"))) + "\n"
    text, _report = import_namelists(*_pair(tmp_path, inp=without.replace("end_hour = 18, 18", "end_hour = 18, 15")))
    assert "run_seconds = 21600" in text and "end_time = 1999-05-03T15:00:00" in text
    text, report = import_namelists(*_pair(tmp_path, inp=without.replace("end_hour = 18, 18", "end_hour = 18, 21")))
    assert "end_time" not in text
    assert "end_* of d02 is 1999-05-03_21:00:00; it stops with d01" in report.warnings[0]


@pytest.mark.parametrize("line", [
    "run_hours = 1.5", "run_hours = 0.5", "run_hours = 1,\n run_minutes = 7.5"])
def test_a_fraction_in_run_length_is_refused_by_name(tmp_path, line):
    """run_hours = 1.5 ran one hour and said nothing."""
    inp = INPUT_TEXT.replace("run_hours = 6", line)
    with pytest.raises(ValueError, match="whole number.*run_minutes = 30"):
        import_namelists(*_pair(tmp_path, inp=inp))
    # The exact whole number still imports, however it is written.
    _, report = import_namelists(*_pair(
        tmp_path, inp=INPUT_TEXT.replace("run_hours = 6", "run_hours = 6.")))
    assert not report.warnings


@pytest.mark.parametrize("line", [
    "reset_simulation_start = .false.", "adjust_input_times = .false.",
    "input_from_hires = .false., .false.", "restart_begin = 0", "iau = 0, 0"])
def test_time_control_key_at_wrf_default_does_not_stop_the_import(
        tmp_path, line):
    """WRF's README.namelist lists reset_simulation_start = F in the block
    users copy; the default asks for nothing and stopped the import."""
    inp = INPUT_TEXT.replace(" restart = .false.,", f" restart = .false.,\n {line},")
    text, report = import_namelists(*_pair(tmp_path, inp=inp))
    key = line.split(" =")[0]
    assert any(d.key == key for d in report.fixed)
    assert text == import_namelists(*_pair(tmp_path))[0]


@pytest.mark.parametrize("line", [
    "reset_simulation_start = .true.", "input_from_hires = .false., .true.",
    "iau = 1", "restart_begin = 60", "no_such_key = 0"])
def test_time_control_key_off_wrf_default_is_still_refused(tmp_path, line):
    inp = INPUT_TEXT.replace(" restart = .false.,", f" restart = .false.,\n {line},")
    key = line.split(" =")[0]
    with pytest.raises(NamelistRefusal, match=key) as caught:
        import_namelists(*_pair(tmp_path, inp=inp))
    # A key of the table says what runs instead, as the &domains ones do.
    known = WRF_DEFAULT_ONLY.get(("time_control", key))
    assert known is None or (
        known[1] in str(caught.value)
        and "or leave the key out" in str(caught.value))


def test_every_default_only_key_holds_wrfs_default():
    from gpuwm.namelist_contract import _registry_value
    from gpuwm.wrf_namelist_registry import wrf_namelist_keys
    from gpuwm.wrf_reference import WRF_REFERENCES

    for reference in WRF_REFERENCES:
        registry = wrf_namelist_keys(reference)
        for pair, (value, _) in WRF_DEFAULT_ONLY.items():
            default = _registry_value(registry[pair])
            assert (type(default), default) == (type(value), value), pair


def test_a_refused_required_key_is_listed_once(tmp_path):
    """history_interval = 60, 0 was listed twice, the second time as None:
    the import had set the key aside and then missed it."""
    inp = INPUT_TEXT.replace("history_interval = 60, 15", "history_interval = 60, 0")
    with pytest.raises(NamelistRefusal) as caught:
        import_namelists(*_pair(tmp_path, inp=inp))
    assert "[3600.0, 0.0]" in str(caught.value)
    assert "None" not in str(caught.value)


@pytest.mark.usefixtures("catalog_without_oxidants")
def test_gocart_simple_maps_and_the_chem_law_names_what_it_lacks(tmp_path):
    from gpuwm.namelist_chem import _sources_for
    assert "cams-oxidants" in _sources_for("gocart_simple", {"emiss_opt": 0})
    assert "edgar-v81" not in _sources_for("gocart_simple", {"emiss_opt": 0})
    assert "edgar-v81" in _sources_for("gocart_simple", {"emiss_opt": 1})
    with pytest.raises(ValueError) as caught:
        _import(tmp_path, _with_chem(
            " chem_opt = 300, 300,\n chem_conv_tr = 0, 0,\n"
            " aer_ra_feedback = 0, 0,\n dust_opt = 1,\n seas_opt = 1,\n"
            " gas_drydep_opt = 1, 1,\n aer_drydep_opt = 1, 1,\n"))
    assert "chem.sulfur" in str(caught.value)
    assert "SO2 would never oxidize" in str(caught.value)
