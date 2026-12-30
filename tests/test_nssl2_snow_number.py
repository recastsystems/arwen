"""nssl_snow_number: the flakes given to snow that arrives without a number, WRF 4.6.1's or WRF 4.7.0's, place by place."""
from dataclasses import replace

import numpy as np
import pytest
from test_nssl2_shapes import config

from gpuwm.config import validate_run_config
from gpuwm.core import wrf_later

KEY = "nssl_snow_number"
UNITS = ("nssl2_driver_support", "nssl2_shape_driver", "nest_microphysics")
RHO, SNOW = np.float32(0.7), np.float32(2.0e-4)


def _number(rho, snow, intercept):
    """calcnfromq's flakes per m3 (module_mp_nssl_2mom.F, snow, snu = -0.8), in binary64."""
    return (rho * snow / (np.pi * 100.0 * intercept)) ** 0.25 * intercept * 6.0 / 20.0


@pytest.mark.parametrize("value, places", [("wrf_461", ()), ("edge", ("edge",)), ("wrf_470", ("start", "edge", "nest"))])
def test_the_places_of_each_value(value, places):
    from gpuwm.core.nssl2_contract import snow_number_wrf470
    cfg = config(**{KEY: value})
    validate_run_config(cfg)
    assert tuple(place for place in ("start", "edge", "nest") if snow_number_wrf470(cfg, place)) == places


def test_another_value_needs_the_two_moment_scheme():
    validate_run_config(config(nssl_2moment_on=0))
    for other, words in ((dict(mp_physics=8), "mp_physics=18"), (dict(nssl_2moment_on=0), "two-moment"),
                         ({KEY: "wrf_480"}, "must be one of 'wrf_461', 'edge', 'wrf_470'")):
        with pytest.raises(ValueError, match=words):
            validate_run_config(replace(config(**{KEY: "wrf_470"}), **other))


@pytest.mark.parametrize("unit", UNITS)
def test_the_one_constant_moves_and_no_other(unit):
    """The snow of a cumulus scheme (calcnfromcuten) keeps 3.0e6, as in every WRF."""
    kept, later = wrf_later.source(unit), wrf_later.source(unit + "_snow470")
    moved = [(a, b) for a, b in zip(kept.splitlines(), later.splitlines(), strict=True) if a != b]
    assert len(moved) == 2
    assert "1.0610329281846020e-9f" in moved[0][0] and "1.0610329455318368e-11f" in moved[0][1]
    assert "(double)3000000.0f" in moved[1][0] and "(double)300000000.0f" in moved[1][1]


def test_a_checkpoint_and_a_prepared_start_name_it_where_it_is_on():
    from gpuwm.ingest.prepared_cache import compare_prepared_domain_config, undelayed_identity_defaults
    from gpuwm.io.restart import RestartMismatchError, _require_config_match, configuration_echo
    off, on = config(**{KEY: "wrf_461"}), config(**{KEY: "wrf_470"})
    assert KEY not in configuration_echo(off) and configuration_echo(on)[KEY] == "wrf_470"
    _require_config_match(configuration_echo(off), off, "a checkpoint without the key")
    with pytest.raises(RestartMismatchError, match=KEY):
        _require_config_match(configuration_echo(off), on, "a checkpoint without the key")
    # An older start serves both: its boundary data keep the number they were made with, and a line says so.
    for value, accepted in (("wrf_461", True), ("edge", True), ("wrf_470", False)):
        same, other = compare_prepared_domain_config({"run": {"mp_physics": 18}}, {"run": {"mp_physics": 18, KEY: value}},
                                                     not_in_use=undelayed_identity_defaults(None))
        assert (same, other) == ((["run." + KEY], []) if accepted else ([], ["run." + KEY]))
    # The older number keeps the identity of 3.1.3, the newer one is named and serves no run that asks for the older.
    assert KEY not in _document(config(**{KEY: "wrf_461"})) and _document(config())[KEY] == "edge"
    assert compare_prepared_domain_config({"run": {"mp_physics": 18, KEY: "edge"}}, {"run": {"mp_physics": 18}},
                                          not_in_use=undelayed_identity_defaults(None))[1] == ["run." + KEY]


def test_the_default_acts_at_the_domains_edge_alone_and_the_older_number_can_be_named(tmp_path):
    from test_namelist_import import INPUT_TEXT, WPS_TEXT
    from gpuwm.config import RunConfig
    from gpuwm.ingest.edge_numbers import edge_rule
    from gpuwm.namelist_import import import_namelists
    from gpuwm.verify_exact.replay import WRF_461_REFERENCE_GENERATIONS
    plain = config()
    assert RunConfig.nssl_snow_number == "edge" == getattr(plain, KEY)
    assert "snow_number_wrf470" not in (edge_rule(replace(config(**{KEY: "wrf_461"}), specified=True)) or {})
    # A one-moment run and one without NSSL read neither value, and a namelist of WRF 4.6.1 names the older one for all.
    validate_run_config(config(nssl_2moment_on=0, **{KEY: "wrf_461"}))
    validate_run_config(replace(config(**{KEY: "wrf_461"}), mp_physics=8))
    assert WRF_461_REFERENCE_GENERATIONS[KEY] == "wrf_461"
    wps, inp = tmp_path / "namelist.wps", tmp_path / "namelist.input"
    wps.write_text(WPS_TEXT)
    inp.write_text(INPUT_TEXT.replace("mp_physics = 10, 10,", "mp_physics = 18, 18,"))
    assert f'{KEY} = "wrf_461"' in import_namelists(wps, inp, wrf_version="4.6.1")[0]
    assert KEY not in import_namelists(wps, inp, wrf_version="4.7.1")[0]
    inp.write_text(inp.read_text().replace("&physics\n", f"&physics\n {KEY} = 'edge',\n"))
    text = import_namelists(wps, inp, wrf_version="4.6.1")[0]
    assert f'{KEY} = "edge"' in text and text.count(KEY) == 1


def _document(cfg):
    """``cfg`` as a prepared start names it."""
    from dataclasses import asdict
    from gpuwm.experiment import _drop_inert_public_run_keys
    document = asdict(cfg)
    _drop_inert_public_run_keys(document)
    return document


ONE_MOMENT = dict(nssl_2moment_on=0, nssl_hail_on=0, nssl_density_on=0)


@pytest.mark.parametrize("scheme", [dict(mp_physics=8), dict(mp_physics=10), dict(mp_physics=30), {}, ONE_MOMENT,
                                    dict(nssl_ccn_on=0), dict(nssl_hail_on=0)],
                         ids=["mp8", "mp10", "mp30", "mp18", "one moment", "mp17", "mp22"])
@pytest.mark.parametrize("nested", [False, True])
def test_checkpoints_and_starts_of_3_1_3_go_on(scheme, nested, monkeypatch):
    """THE BREAKAGE: the default moved, and neither a checkpoint nor a prepared start of an older version has the key; read
    as "wrf_461" it refused every such file, those of the other schemes too."""
    from test_wrfinput_restart_keeps_settings import _checkpoint
    from gpuwm.ingest.prepared_cache import compare_prepared_domain_config, undelayed_identity_defaults
    from gpuwm.io.restart import _require_config_match, configuration_echo
    from gpuwm.io.restart_continuation import checkpoint_settings
    now = replace(config(), nested=nested, specified=not nested, **scheme)
    before, nssl = replace(now, **{KEY: "wrf_461"}), now.mp_physics == 18
    headers = _checkpoint(monkeypatch, {1: before}, "3.1.3")
    assert KEY not in headers["d01.npz"]["config"]
    # The run keeps the number it began with, where its scheme has one, and its checkpoint is taken.
    kept = checkpoint_settings("d01.npz", {1: now})[1][1]
    assert kept == ({KEY: "wrf_461"} if nssl else {})
    _require_config_match(dict(headers["d01.npz"]["config"]), replace(now, **kept), "a checkpoint of 3.1.3")
    # So does a checkpoint of this version.
    _require_config_match(configuration_echo(now), now, "a checkpoint of this version")
    # A start prepared by 3.1.3 serves the run as it is asked for now, and the run that is carried on.
    older = _document(before)
    older.pop(KEY, None)
    assert (KEY in _document(now)) is nssl
    for run in (now, replace(now, **kept)):
        same, other = compare_prepared_domain_config({"run": older}, {"run": _document(run)},
                                                     not_in_use=undelayed_identity_defaults(None))
        assert (same, other) == ((["run." + KEY], []) if nssl and run is now else ([], []))


@pytest.mark.parametrize("writer, said", [
    ("3.1.2", "get the newer number of snow flakes as they are read. For the former one set"),
    ("3.1.4", "keep that number of snow flakes; prepare it again")])
def test_an_older_start_says_once_which_number_its_edges_have(writer, said, monkeypatch, capsys):
    from gpuwm.ingest import prepared_cache
    monkeypatch.setattr("gpuwm.ingest.handover_numbers.closure_active", lambda cfg: True)
    monkeypatch.setattr(prepared_cache, "_FORMS_SAID", set())
    older = {"identity": {"domain_config": {"run": {"mp_physics": 18}}},
             prepared_cache.CACHE_WRITER_KEY: {"gpuwm_version": writer}}
    for _ in range(2):
        prepared_cache.say_forms_moved_since([(older, replace(config(), specified=True, mu_relax_version="wrf_480"))])
    line, = capsys.readouterr().err.splitlines()
    assert f"by gpuwm {writer}" in line and f'{KEY} = "wrf_461"' in line and said in line
    prepared_cache._FORMS_SAID.clear()
    prepared_cache.say_forms_moved_since(
        [(older, replace(config(**{KEY: "wrf_461"}), specified=True, mu_relax_version="wrf_480"))])
    assert capsys.readouterr().err == ""


def test_the_former_number_for_an_older_start_is_refused_with_the_way_to_it(tmp_path):
    """The start is bound to its file: a file that names the key since is another one, and the refusal names the key."""
    import hashlib
    from gpuwm.ingest.prepared_cache import changed_after_preparing
    before, now = tmp_path / "experiment.toml", tmp_path / "now.toml"
    before.write_text("[run]\nmp_physics = 18\n")
    now.write_text(f'[run]\nmp_physics = 18\n{KEY} = "wrf_461"\n')
    said = changed_after_preparing("experiment_config", now, tmp_path, name="experiment.toml",
                                   sha256=hashlib.sha256(before.read_bytes()).hexdigest())
    assert "is not the file this start was prepared from: " in said and "prepare it again with gpuwm go " in said
    assert f"{KEY} (not set when prepared, 'wrf_461' now)" in said


def test_a_run_of_an_earlier_version_goes_on_with_the_old_number(monkeypatch):
    """Whatever the default is: the checkpoint has no key, the run now has another value that its file does not name."""
    from test_wrfinput_restart_keeps_settings import _checkpoint
    from gpuwm.io.restart_continuation import checkpoint_settings
    headers = _checkpoint(monkeypatch, {1: config(**{KEY: "wrf_461"})}, "3.1.3")
    assert KEY not in headers["d01.npz"]["config"]
    for now in ("edge", "wrf_470"):
        assert checkpoint_settings("d01.npz", {1: config(**{KEY: now})})[1] == {1: {KEY: "wrf_461"}}
    assert checkpoint_settings("d01.npz", {1: config(**{KEY: "wrf_461"})})[1] == {1: {}}


def test_a_namelist_can_name_it(tmp_path):
    from test_namelist_import import INPUT_TEXT, WPS_TEXT
    from gpuwm.namelist_import import import_namelists
    wps, inp = tmp_path / "namelist.wps", tmp_path / "namelist.input"
    wps.write_text(WPS_TEXT)
    text = INPUT_TEXT.replace("mp_physics = 10, 10,", "mp_physics = 18, 18,")
    inp.write_text(text.replace("&physics\n", f"&physics\n {KEY} = 'edge',\n"))
    assert f'{KEY} = "edge"' in import_namelists(wps, inp)[0]
    inp.write_text(text)
    assert KEY not in import_namelists(wps, inp)[0]


@pytest.mark.parametrize("value, on", [("wrf_461", False), ("edge", True), ("wrf_470", True)])
def test_the_boundary_data_have_the_schemes_own_number(value, on, monkeypatch):
    from gpuwm.ingest.edge_numbers import _nssl, edge_rule
    # Exact mode gives the edge no number at all (test_edge_numbers).
    monkeypatch.setattr("gpuwm.ingest.handover_numbers.closure_active", lambda cfg: True)
    rule = edge_rule(replace(config(**{KEY: value}), specified=True))
    given = float(_nssl(rule, "qns", SNOW, RHO, None, np)) * float(RHO)
    assert given == pytest.approx(_number(float(RHO), float(SNOW), 3.0e8 if on else 3.0e6), rel=1e-6)


@pytest.mark.parametrize("value, on", [("wrf_461", False), ("edge", False), ("wrf_470", True)])
def test_a_nest_under_another_scheme_follows_its_own_key(value, on):
    from gpuwm.core.microphysics_transition import resolve_microphysics_transition
    nest = replace(config(**{KEY: value}), nested=True, specified=False)
    contract = resolve_microphysics_transition(replace(config(), mp_physics=8), nest)
    assert contract.target_nssl_snow470 is on
    assert ("nssl2_snow_number" in contract.receipt()) is on
