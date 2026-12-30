"""Synthetic WPS metadata, Registry omissions and WRF convention regressions."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path
import tomllib

import pytest

from gpuwm.namelist_contract import _base_pair
from gpuwm.namelist_import import (
    _NAMELIST_DEFAULTS, NamelistRefusal, import_namelists,
    import_parsed_namelists,
)
from test_namelist_import import INPUT_TEXT, WPS_TEXT, _pair


def _import_parsed(wps, inp):
    return import_parsed_namelists(wps, inp, wps_path="namelist.wps",
                                   input_path="namelist.input")


def test_gui_and_utility_sections_and_omitted_mixing_import(tmp_path):
    auxiliary = """
&domain_wizard
 gui_version = 'synthetic',
/
&mod_levs
 press_pa = 95000, 85000,
/
&plotfmt
 ix = 12, jx = 15,
/
"""
    inp = INPUT_TEXT.replace(" mix_full_fields = .true., .true.,\n", "")
    text, report = import_namelists(*_pair(tmp_path, wps=WPS_TEXT + auxiliary, inp=inp))
    assert tomllib.loads(text)["shared"]["km_opt"] == 4
    auxiliary_keys = {(entry.section, entry.key): entry for entry in report.dropped}
    for pair in (("domain_wizard", "gui_version"), ("mod_levs", "press_pa"),
                 ("plotfmt", "ix"), ("plotfmt", "jx")):
        assert "do not read" in auxiliary_keys[pair].reason
    assert "mix_full_fields" in report.format()
    assert "Namelist defaults" in report.format()
    assert "established full-field mixing resolution" in report.format()


def test_genuinely_unknown_wps_section_is_named(tmp_path):
    with pytest.raises(ValueError, match="unknown section.*unrecognized_extension"):
        import_namelists(*_pair(tmp_path, wps=WPS_TEXT +
                               "\n&unrecognized_extension\n knob=1,\n/\n"))


def _registry_default_pair():
    wps, inp = deepcopy(_base_pair())
    for document in (wps, inp):
        for entries in document.values():
            for key, values in entries.items():
                if key != "eta_levels":
                    entries[key] = values[:1]
    wps["share"]["max_dom"] = inp["domains"]["max_dom"] = [1]
    wps["share"]["start_date"] = ["1993-03-13_00:00:00"]
    wps["share"]["end_date"] = ["1993-03-14_00:00:00"]
    wps["geogrid"].update(e_we=[32], e_sn=[32], i_parent_start=[1], j_parent_start=[1])
    inp["domains"]["eta_levels"] = [1 - index / 30 for index in range(31)]
    inp["time_control"].update(start_hour=[0], end_hour=[0])
    for key in ("run_days", "run_hours", "run_minutes", "run_seconds"):
        inp["time_control"].pop(key, None)
    for (role, section), defaults in _NAMELIST_DEFAULTS.items():
        assert role == "input"
        for key in defaults:
            inp[section].pop(key, None)
    wps["geogrid"].pop("parent_id")
    wps["geogrid"].pop("truelat2")
    return wps, inp


def test_all_seventeen_formerly_required_defaults_import_together():
    wps, inp = _registry_default_pair()
    originals = deepcopy((wps, inp))
    text, report = _import_parsed(wps, inp)
    tables = tomllib.loads(text)
    # The seventeen FILLED defaults, and the one that is recorded without
    # being filled: an omitted use_theta_m, whose default depends on the
    # WRF line the namelist was written for (the translation resolves it;
    # the row says which Registry answered and what chose the line).
    filled = [entry for entry in report.namelist_defaults
              if entry.key != "use_theta_m"]
    assert len(filled) == 17
    assert len(report.namelist_defaults) == 18
    assert tables["domain"][0]["nx"] == 31
    assert tables["shared"]["nz"] == 30
    assert tables["experiment"]["start_time"] == datetime(1993, 3, 13)
    assert (wps, inp) == originals


def test_default_dimensions_do_not_hide_geometry_mismatch():
    wps, inp = _base_pair()
    inp["domains"].pop("e_we")
    with pytest.raises(ValueError, match="nest layout mismatch for e_we"):
        _import_parsed(wps, inp)


def test_missing_required_inventory_names_every_key_and_concrete_reason():
    wps, inp = _base_pair()
    wps["geogrid"].pop("dx")
    inp["dynamics"].pop("km_opt")
    inp["physics"].pop("mp_physics")
    with pytest.raises(ValueError) as caught:
        _import_parsed(wps, inp)
    message = str(caught.value)
    for key in ("dx", "km_opt", "mp_physics"):
        assert key in message
    assert "grid spacing" in message
    assert "turbulence closure" in message
    assert "physics_suite" in message
    assert "add every listed key" in message


def test_output_controls_index_origins_and_self_parent_do_not_refuse(tmp_path):
    inp = INPUT_TEXT.replace("parent_id = 0, 1", "parent_id = 1, 1")
    inp = inp.replace("&time_control", """&time_control
 write_input = .true.,
 input_outname = 'aux_<domain>',
 inputout_begin_h = 0,
 inputout_end_h = 6,
 inputout_interval = 60,
""")
    inp = inp.replace("&domains", "&domains\n s_we=1, s_sn=1, s_vert=1,\n")
    wps = WPS_TEXT.replace("&share", "&share\n opt_output_from_geogrid_path='./geo',\n")
    text, report = import_namelists(*_pair(tmp_path, wps=wps, inp=inp))
    reference, _ = import_namelists(*_pair(tmp_path))
    assert text == reference
    dropped = {entry.key for entry in report.dropped}
    assert {"write_input", "input_outname", "inputout_begin_h", "inputout_end_h",
            "inputout_interval", "opt_output_from_geogrid_path", "parent_id (root)"} <= dropped


def test_wps_templates_and_inactive_dates_use_concrete_input_clock(tmp_path):
    templated = WPS_TEXT.replace(
        "start_date = '1999-05-03_12:00:00', '1999-05-03_12:00:00',",
        "start_date = '@year@-@month@-@day@_@hour@:00:00', "
        "'1999-05-03_12:00:00', 'inactive',")
    text, report = import_namelists(*_pair(tmp_path, wps=templated))
    reference, _ = import_namelists(*_pair(tmp_path))
    assert text == reference
    assert {"start_date (templates)", "start_date (inactive domains)"} <= {
        entry.key for entry in report.dropped}


def test_concrete_wps_date_mismatch_still_refuses(tmp_path):
    wps = WPS_TEXT.replace("1999-05-03_12:00:00", "1999-05-04_12:00:00")
    with pytest.raises(ValueError, match="per-domain start mismatch"):
        import_namelists(*_pair(tmp_path, wps=wps))


@pytest.mark.parametrize("key", ["s_we", "s_sn", "s_vert"])
def test_nonstandard_active_grid_origin_still_refuses(tmp_path, key):
    inp = INPUT_TEXT.replace("&domains", f"&domains\n {key}=2,\n")
    with pytest.raises(ValueError, match="shift its extent"):
        import_namelists(*_pair(tmp_path, inp=inp))


@pytest.mark.parametrize("count", [10**12, "invalid", True])
def test_invalid_domain_count_refuses_before_default_array_expansion(count):
    wps, inp = _registry_default_pair()
    inp["domains"]["max_dom"] = [count]
    with pytest.raises(ValueError, match="max_dom.*refusing to expand"):
        _import_parsed(wps, inp)


def test_a_pair_saved_in_windows_1252_imports_and_builds_its_grids(tmp_path):
    from gpuwm.static.projection import grids_from_wps_namelist

    note = "! r\N{LATIN SMALL LETTER E WITH ACUTE}solution 12 km \N{RIGHT SINGLE QUOTATION MARK}\n"
    wanted, _ = import_namelists(*_pair(tmp_path))
    wps, inp = _pair(tmp_path)
    wps.write_bytes((note + WPS_TEXT).encode("cp1252"))
    inp.write_bytes((note + INPUT_TEXT).encode("cp1252"))
    assert import_namelists(wps, inp)[0] == wanted
    assert len(grids_from_wps_namelist(wps)) == 2


@pytest.mark.parametrize("old, new, says", (
    ("mp_physics = 10, 10,", "mp_physics = 8.7,",
     r"&physics mp_physics = \[8.7\]: WRF reads a whole number here and stops on 8.7"),
    ("mp_physics = 10, 10,", "mp_physics = thompson,",
     "&physics mp_physics = .*a whole number here and stops on 'thompson'"),
    ("radt = 12, 3,", "radt = 15min,",
     r"&physics radt = \['15min'\]: WRF reads a number here"),
    ("km_opt = 4, 4,", "km_opt = .true.,",
     "&dynamics km_opt = .*a whole number here and stops on .true.$"),
    ("time_step = 60,", "time_step = 60, use_adaptive_time_step = .flase.,",
     "&domains use_adaptive_time_step = .*'.flase.' is misspelled; write .true. or"),
    ("time_step = 60,", "time_step = 60, use_adaptive_time_step = no,",
     r"&domains use_adaptive_time_step = \['no'\]: WRF reads .true. or .false. here"),
))
def test_a_value_of_another_type_is_named(tmp_path, old, new, says):
    """8.7 ran scheme 8 and "no" ran as true, both without a word."""
    assert old in INPUT_TEXT
    with pytest.raises(NamelistRefusal, match=says):
        import_namelists(*_pair(tmp_path, inp=INPUT_TEXT.replace(old, new)))


def test_a_grid_spacing_with_a_unit_is_named(tmp_path):
    with pytest.raises(NamelistRefusal, match=r"&geogrid dx = \['12km'\]"):
        import_namelists(*_pair(tmp_path, wps=WPS_TEXT.replace(
            " dx = 12000,", " dx = 12km,")))


@pytest.mark.parametrize("group, lines", (
    ("tc", "insert_bogus_storm = .false.,\n num_storm = 1,"),
    ("scm", "scm_force = 0,\n scm_lu_index = 2,"),
    ("ideal", "ideal_case = 0,"), ("pio_control", "usepio = .false.,"),
    ("namelist_adios2", "adios2_numaggregators = 0,")))
def test_a_group_of_wrfs_registry_that_asks_for_nothing_imports(tmp_path, group, lines):
    """Each was refused as an "unknown section"."""
    plain, _ = import_namelists(*_pair(tmp_path))
    text, report = import_namelists(*_pair(
        tmp_path, inp=INPUT_TEXT + f"\n&{group}\n {lines}\n/\n"))
    assert text == plain
    assert group in {row.section for row in report.dropped}


def test_a_group_that_asks_for_something_else_is_named(tmp_path):
    # wrf.exe forces the surface by the last two with scm_force = 0 as well.
    for key in ("scm_force", "scm_force_flux", "scm_force_skintemp"):
        with pytest.raises(NamelistRefusal, match=rf"&scm {key} = \[1\].*Set {key} = 0"):
            import_namelists(*_pair(tmp_path, inp=INPUT_TEXT + f"\n&scm\n {key} = 1,\n/\n"))
    _, report = import_namelists(*_pair(
        tmp_path, inp=INPUT_TEXT + "\n&tc\n insert_bogus_storm = .true.,\n/\n"))
    assert any("tc.exe" in warning for warning in report.warnings)
    _, report = import_namelists(*_pair(
        tmp_path, inp=INPUT_TEXT + "\n&fdda\n guv = 0.0003, 0.0003,\n/\n"))
    (row,) = [row for row in report.dropped if row.key == "guv"]
    assert "nudging is off" in row.reason
    with pytest.raises(NamelistRefusal, match="unknown section"):
        import_namelists(*_pair(tmp_path, inp=INPUT_TEXT + "\n&phsyics\n radt = 5,\n/\n"))


_START_LINE = " start_date = '1999-05-03_12:00:00', '1999-05-03_12:00:00',\n"
_END_LINE = " end_date   = '1999-05-03_18:00:00', '1999-05-03_18:00:00',\n"


@pytest.mark.parametrize("text", ("1999-05-03_12", "1999-05-03_12:00",
                                  "1999-05-03 12:00:00", "1999-05-03_12:00:00.0000"))
def test_a_wps_date_reads_by_its_digits(tmp_path, text):
    """These ended in "time data ... does not match format", with no key."""
    reference, _ = import_namelists(*_pair(tmp_path))
    wps = WPS_TEXT.replace(_START_LINE, f" start_date = '{text}', '{text}',\n")
    assert import_namelists(*_pair(tmp_path, wps=wps))[0] == reference
    with pytest.raises(NamelistRefusal, match="&share start_date = '3 May 1999': invalid"):
        import_namelists(*_pair(tmp_path, wps=WPS_TEXT.replace(
            _START_LINE, " start_date = '3 May 1999',\n")))


def test_wps_dates_given_as_numbers_are_checked_like_start_date(tmp_path):
    """WPS builds the date from start_year .. when start_date is left out."""
    reference, _ = import_namelists(*_pair(tmp_path))
    numbers = ("".join(f" {which}_year = 1999, 1999, {which}_month = 05, 05,"
                       f" {which}_day = 03, 03, {which}_hour = {hour}, {hour},\n"
                       for which, hour in (("start", 12), ("end", 18))))
    wps = WPS_TEXT.replace(_START_LINE, numbers).replace(_END_LINE, "")
    text, report = import_namelists(*_pair(tmp_path, wps=wps))
    assert text == reference
    assert {"start_year", "end_hour"} <= {row.key for row in report.dropped
                                          if row.section == "share"}
    with pytest.raises(ValueError, match="per-domain start mismatch"):
        import_namelists(*_pair(tmp_path, wps=wps.replace(
            "start_day = 03, 03", "start_day = 02, 02").replace(
            "end_day = 03, 03", "end_day = 02, 02")))
    with pytest.raises(NamelistRefusal, match="is not a date.*give all four"):
        import_namelists(*_pair(tmp_path, wps=wps.replace(
            "start_month = 05, 05,", "")))
    with pytest.raises(NamelistRefusal, match=r"&share start_hour = \[12.5\]: WRF"):
        import_namelists(*_pair(tmp_path, wps=wps.replace(
            "start_hour = 12, 12", "start_hour = 12.5")))


def test_a_forecast_may_start_inside_the_window_wps_prepares(tmp_path):
    """real.exe opens the time namelist.input starts at, wherever it lies
    between start_date and end_date; NCAR's v4.4 CONUS 12 km pair does this."""
    data = Path(__file__).resolve().parent / "data" / "ncar_v44_conus12km"
    text, report = import_namelists(data / "namelist.wps", data / "namelist.input")
    assert tomllib.loads(text)["experiment"]["start_time"] == datetime(2019, 11, 26, 12)
    assert any("inside the time namelist.wps prepares" in line for line in report.notices)

    def window(start, end):
        return WPS_TEXT.replace(_START_LINE, f" start_date = {start},\n").replace(
            _END_LINE, f" end_date = {end},\n")

    # Between two prepared times, past the end, and a nest whose own window
    # does not hold the start: real.exe finds no met_em file.
    for wps in (window("'1999-05-03_09:00:00'", "'1999-05-03_21:00:00'"),
                window("'1999-05-02_12:00:00'", "'1999-05-03_06:00:00'"),
                window("'1999-05-03_06:00:00', '1999-05-03_06:00:00'",
                       "'1999-05-03_18:00:00', '1999-05-03_06:00:00'")):
        with pytest.raises(ValueError, match="per-domain start mismatch.*a time WPS prepares"):
            import_namelists(*_pair(tmp_path, wps=wps))


def test_positive_run_length_ignores_partial_end_columns(tmp_path):
    inp = INPUT_TEXT.replace(" end_year = 1999, 1999,\n", "")
    text, report = import_namelists(*_pair(tmp_path, inp=inp))
    reference, _ = import_namelists(*_pair(tmp_path))
    assert text == reference
    assert not any(entry.key.startswith("end_") for entry in report.namelist_defaults)
    assert any(entry.key == "end_month" and "not read" in entry.reason
               for entry in report.dropped)


@pytest.mark.parametrize("child", ("3333.33", "3333.3", "3333", "3333.3333"))
def test_a_rounded_third_is_the_same_nest_spacing(tmp_path, child):
    """dx = 10000, 3333.33 is how WRF namelists write a 3:1 nest of 10 km."""
    def spaced(text, values):
        return text.replace("dx = 12000.0, 4000.0", f"dx = {values}").replace(
            "dy = 12000.0, 4000.0", f"dy = {values}")
    wps = WPS_TEXT.replace("12000", "10000")
    exact, _ = import_namelists(*_pair(tmp_path, wps, spaced(INPUT_TEXT, "10000.0")))
    rounded, _ = import_namelists(*_pair(
        tmp_path, wps, spaced(INPUT_TEXT, f"10000.0, {child}")))
    assert rounded == exact
    with pytest.raises(ValueError, match="contradicts the parent chain"):
        import_namelists(*_pair(tmp_path, wps, spaced(INPUT_TEXT, "10000.0, 3300.0")))


def test_namelist_wps_may_describe_more_grids_than_the_run(tmp_path):
    """geogrid made three grids, namelist.input runs the first: WRF runs one."""
    one = INPUT_TEXT.replace("max_dom = 2", "max_dom = 1")
    matching, _ = import_namelists(*_pair(
        tmp_path, WPS_TEXT.replace("max_dom = 2", "max_dom = 1"), one))
    text, report = import_namelists(*_pair(tmp_path, WPS_TEXT, one))
    assert text == matching
    assert [entry.values for entry in report.dropped
            if (entry.section, entry.key) == ("share", "max_dom")] == [(2,)]


def test_a_run_with_more_domains_than_namelist_wps_says_what_to_write(tmp_path):
    with pytest.raises(ValueError, match="set max_dom = 1 in &domains"):
        import_namelists(*_pair(
            tmp_path, WPS_TEXT.replace("max_dom = 2", "max_dom = 1"), INPUT_TEXT))


@pytest.mark.parametrize("line, other", (
    ("use_surface = .true.", "use_surface = .false."),
    ("use_levels_below_ground = .true.", "use_levels_below_ground = .false."),
    ("extrap_type = 2", "extrap_type = 1"),
    ("t_extrap_type = 2", "t_extrap_type = 1"),
    ("interp_theta = .false.", "interp_theta = .true."),
    ("rh2qv_wrt_liquid = .true.", "rh2qv_wrt_liquid = .false."),
    ("rh2qv_method = 1", "rh2qv_method = 2"),
    ("use_maxw_level = 0", "use_maxw_level = 1"),
    ("use_trop_level = 0", "use_trop_level = 1"),
))
def test_a_real_exe_switch_written_at_its_default_imports(tmp_path, line, other):
    def with_line(text):
        return INPUT_TEXT.replace("&domains\n", f"&domains\n {text},\n", 1)
    plain, _ = import_namelists(*_pair(tmp_path))
    written, report = import_namelists(*_pair(tmp_path, inp=with_line(line)))
    key = line.split(" = ")[0]
    assert written == plain
    assert key in [entry.key for entry in report.fixed]
    with pytest.raises(NamelistRefusal, match=rf"&domains {key} = "):
        import_namelists(*_pair(tmp_path, inp=with_line(other)))


def test_a_step_with_a_fraction_is_refused_with_the_keys_that_carry_it(tmp_path):
    """12.5 was cut to 12 s without a word; wrf.exe stops on it."""
    with pytest.raises(NamelistRefusal, match="time_step = 12, "
                       "time_step_fract_num = 1, time_step_fract_den = 2"):
        import_namelists(*_pair(tmp_path, inp=INPUT_TEXT.replace(
            "time_step = 60,", "time_step = 12.5,")))
    with pytest.raises(NamelistRefusal, match="time_step_fract_den = 0"):
        import_namelists(*_pair(tmp_path, inp=INPUT_TEXT.replace(
            "time_step = 60,", "time_step = 60, time_step_fract_den = 0,")))
    with pytest.raises(NamelistRefusal, match="must be a step longer than 0 s"):
        import_namelists(*_pair(tmp_path, inp=INPUT_TEXT.replace(
            "time_step = 60,", "time_step = 0,")))
    with pytest.raises(NamelistRefusal, match="max_time_step_den divides"):
        import_namelists(*_pair(tmp_path, inp=INPUT_TEXT.replace(
            "time_step = 60,", "time_step = 60, use_adaptive_time_step = .true., "
            "max_time_step = 72.5, 24,")))


def test_levels_that_differ_by_nest_are_the_only_refusal(tmp_path):
    """The rest was then checked at 31 levels, a number not in the file."""
    text = INPUT_TEXT.replace("e_vert = 9, 9", "e_vert = 45, 51")
    start = text.index(" eta_levels")
    text = text[:start] + text[text.index(" p_top_requested"):]
    with pytest.raises(NamelistRefusal) as refused:
        import_namelists(*_pair(tmp_path, inp=text))
    assert "e_vert = [45, 51]" in str(refused.value)
    assert "31" not in str(refused.value)


def test_a_key_without_a_value_is_a_key_left_out(tmp_path):
    """``feedback = ,`` stopped with "list index out of range"."""
    without, _ = import_namelists(*_pair(
        tmp_path, inp=INPUT_TEXT.replace(" feedback = 0,\n", "")))
    empty, _ = import_namelists(*_pair(
        tmp_path, inp=INPUT_TEXT.replace("feedback = 0,", "feedback = ,")))
    assert empty == without


def test_an_empty_use_theta_m_in_a_fork_namelist_is_the_forks_dry_theta(tmp_path):
    """The WRF line was chosen while the empty key still counted as written."""
    fork = INPUT_TEXT.replace("&physics\n", "&physics\n alb_sol = 1,\n", 1)
    assert " use_theta_m = 0,\n" in fork
    without, _ = import_namelists(*_pair(
        tmp_path, inp=fork.replace(" use_theta_m = 0,\n", "")))
    empty, _ = import_namelists(*_pair(
        tmp_path, inp=fork.replace("use_theta_m = 0,", "use_theta_m = ,")))
    assert empty == without
