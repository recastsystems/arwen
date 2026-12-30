"""Turbine input authority and ordinary user doors, without a GPU."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import math
import tomllib
import pytest

from gpuwm.config import RunConfig
from gpuwm.wind_inputs import prepare_launch
from gpuwm.wind_table import read_table, validate_config


def config(**kw):
    return RunConfig(nx=9, ny=9, nz=40, dx=3000, dy=3000, ztop=20000,
                     dt=15, run_seconds=60, **kw)


def wrf_table(tmp_path):
    path = tmp_path / "windturbines.txt"
    path.write_text("36.2 -97.4 1 farm-a\n-30.0 179.9 1 farm-b\n")
    (tmp_path / "wind-turbine-1.tbl").write_text(
        "3\n100 120 0.05 2.0\n3 0.8 0\n10 0.8 1500\n25 0.1 0\n")
    return path


def test_wrf_native_conversion_and_dependency_identity(tmp_path):
    path = wrf_table(tmp_path)
    data, digest = read_table(path)
    assert [t["farm_id"] for t in data["turbines"]] == ["farm-a", "farm-b"]
    assert data["types"]["1"]["curve"][1][2] == pytest.approx(1500000/(.5*1.23*math.pi*60**2*10**3))
    assert data["types"]["1"]["standing_ct"] == .05
    assert data["types"]["1"]["rated_capacity_kw"] == 2000
    assert all(t["rated_capacity_kw"] == 2000 for t in data["turbines"])
    table = tmp_path / "wind-turbine-1.tbl"
    table.write_text(table.read_text().replace("1500", "1400"))
    assert read_table(path)[1] != digest


def test_wrf_native_refuses_missing_curve_and_invalid_latitude(tmp_path):
    path = wrf_table(tmp_path)
    path.write_text("91 0 1\n")
    with pytest.raises(ValueError, match="invalid geographic"):
        read_table(path)
    path.write_text("30 0 2\n")
    with pytest.raises(ValueError, match="WRF turbine input"):
        read_table(path)


def test_python_option_and_off_are_explicit(tmp_path):
    path = wrf_table(tmp_path)
    cfg = config(wind_farms=str(path), bl_pbl_physics=5, bl_mynn_tkeadvect=True)
    assert cfg.wind_farm_scheme == "fitch"
    validate_config(cfg)
    off = replace(cfg, wind_farms="off")
    assert off.wind_farm_scheme == "off" and off.wind_farm_table == ""
    validate_config(off)


@pytest.mark.parametrize("scheme", ["ewp", "jensen", "gad"])
def test_a_scheme_wrf_does_not_have_is_refused_with_what_works_instead(tmp_path, scheme):
    """The refusal said "other schemes lack a qualified coupled run", which names neither the reason nor a way on."""
    cfg = config(wind_farm_scheme=scheme, wind_farm_table=str(tmp_path / "farm.json"), bl_pbl_physics=5,
                 bl_mynn_tkeadvect=True)
    with pytest.raises(ValueError) as refused:
        validate_config(cfg)
    said = str(refused.value)
    assert said.startswith(f'wind_farm_scheme = "{scheme}" is not available in this version; use "fitch", or "mav" with ')
    assert "\n" not in said and ". " not in said, "one sentence"
    assert ("windfarm_wake_model = 1" in said) is (scheme == "jensen")
    with pytest.raises(ValueError, match="must be off, fitch, mav or fitch_legacy, got 'fich'"):
        validate_config(replace(cfg, wind_farm_scheme="fich"))


def test_the_jensen_wakes_the_refusal_names_are_taken(tmp_path):
    path = wrf_table(tmp_path).with_name("windturbines-xy.txt")
    path.write_text("0 0 1 1\n400 0 1 1\n")
    validate_config(config(wind_farm_scheme="mav", wind_farm_table=str(path), windfarm_ij=1,
                           windfarm_wake_model=1, bl_pbl_physics=5, bl_mynn_tkeadvect=True))


@pytest.mark.parametrize("options,reason", [
    ({"bl_pbl_physics": 1}, "other PBL carriers"),
    ({"bldt": 1}, "held PBL tendency"),
])
def test_science_refusal_names_missing_coupling(tmp_path, options, reason):
    cfg = config(wind_farms=str(wrf_table(tmp_path)), bl_pbl_physics=5, bl_mynn_tkeadvect=True)
    with pytest.raises(ValueError, match=reason):
        validate_config(replace(cfg, **options))


def test_go_keeps_original_and_binds_every_domain(tmp_path):
    original = tmp_path / "forecast.toml"
    original.write_text('[experiment]\nname="demo"\n[shared]\nbl_pbl_physics=5\nwindfarm_ij=1\n'
                        '[[domain]]\ngrid_id=1\n[[domain]]\ngrid_id=2\nwind_farms="old.txt"\nwindfarm_ij=1\n'
                        '[fetch]\nout="relative/forcing"\n')
    before = original.read_bytes()
    args = SimpleNamespace(config=original, wind_farms=str(wrf_table(tmp_path)))
    prepare_launch(args)
    raw = tomllib.loads(Path(args.config).read_text())
    assert original.read_bytes() == before
    assert Path(args.config).parent == original.parent
    assert raw["fetch"]["out"] == "relative/forcing"
    assert raw["shared"]["wind_farms"] == str((tmp_path / "windturbines.txt").resolve())
    assert all("wind_farms" not in d for d in raw["domain"])
    assert "windfarm_ij" not in raw["shared"]
    assert all("windfarm_ij" not in d for d in raw["domain"])


def test_absent_option_does_not_read_config():
    args = SimpleNamespace(config=Path("absent.toml"))
    prepare_launch(args)
    assert args.config == Path("absent.toml")


def test_retained_local_tke_also_accepts_fitch(tmp_path):
    validate_config(config(wind_farms=str(wrf_table(tmp_path)), bl_pbl_physics=5,
                           bl_mynn_tkeadvect=False))


def test_namelist_explicit_off_needs_no_turbine_file(tmp_path):
    from gpuwm.namelist_import import import_namelists
    from test_namelist_import import INPUT_TEXT, _pair
    text = INPUT_TEXT.replace("&physics", "&physics\n windfarm_opt=0,0,\n windfarm_ij=2,")
    written, report = import_namelists(*_pair(tmp_path, inp=text))
    result = tomllib.loads(written)
    assert all("wind_farms" not in domain for domain in result["domain"])
    assert any(entry.key == "windfarm_opt" for entry in report.dropped)


@pytest.mark.parametrize("enabled", [0, 1])
def test_namelist_afwa_report_names_the_consumed_controls(tmp_path, enabled):
    from gpuwm.namelist_import import import_namelists
    from test_namelist_import import INPUT_TEXT, _pair
    text = INPUT_TEXT + f"\n&afwa\n afwa_diag_opt={enabled}, afwa_bad_data_check=1,\n/\n"
    written, report = import_namelists(*_pair(tmp_path, inp=text))
    result = tomllib.loads(written)
    entries = report.fixed if enabled else report.dropped
    assert {entry.key for entry in entries if entry.section == "afwa"} == {
        "afwa_diag_opt", "afwa_bad_data_check"}
    assert result["shared"].get("afwa_bad_data_check", 0) == enabled


@pytest.mark.parametrize("value", ["0.0", ".false.", "-1", "3"])
def test_namelist_windfarm_rejects_nonselector_values(tmp_path, value):
    from gpuwm.namelist_import import import_namelists
    from test_namelist_import import INPUT_TEXT, _pair
    text = INPUT_TEXT.replace("&physics", f"&physics\n windfarm_opt={value},{value},")
    with pytest.raises(ValueError, match="windfarm_opt must be 0"):
        import_namelists(*_pair(tmp_path, inp=text))


def test_namelist_fitch_is_per_domain(tmp_path):
    from gpuwm.namelist_import import import_namelists
    from test_namelist_import import INPUT_TEXT, _pair
    text = INPUT_TEXT.replace("&physics", "&physics\n windfarm_opt=0,1,\n bl_mynn_tkeadvect=.true.,")
    import re
    text = re.sub(r"bl_pbl_physics\s*=.*", "bl_pbl_physics = 5,5,", text)
    wrf_table(tmp_path)
    written, _ = import_namelists(*_pair(tmp_path, inp=text), name="wind")
    result = tomllib.loads(written)
    assert "wind_farms" not in result["domain"][0]
    assert result["domain"][1]["wind_farms"].endswith("windturbines.txt")


def test_decoder_artifact_carries_its_source_revision():
    import subprocess
    from gpuwm.wind_inputs import table_binary
    from gpuwm.bridge_assets import embedded_source_revisions
    binary = table_binary()
    probe = subprocess.run([str(binary), "--version"], check=True,
                           capture_output=True, timeout=10)
    assert b"rw-wind-table input-v1" in probe.stdout
    revisions = embedded_source_revisions(binary.read_bytes())
    assert len(revisions) == 1
    assert revisions[0].encode() in probe.stdout


def test_wrf_indices_preserve_order_overlap_types_and_domain_bounds(tmp_path):
    from gpuwm.wind_table import domain_index_turbines
    wrf_table(tmp_path)
    (tmp_path / "wind-turbine-2.tbl").write_text(
        "3\n110 100 0.04 1.5\n3 0.7 0\n10 0.7 1000\n25 0.1 0\n")
    path = tmp_path / "windturbines-ij.txt"
    path.write_text("1 1 1\n5 6 2\n5 6 1\n9 8 1\n10 8 1\n0 3 1\n-9999 -9999 1\n")
    data, digest = read_table(path, windfarm_ij=1)
    assert [(t["grid_x"], t["grid_y"]) for t in data["turbines"]] == [
        (0, 0), (4, 5), (4, 5), (8, 7), (9, 7), (-1, 2), (-10000, -10000)]
    assert set(data["types"]) == {"1", "2"}
    assert data["types"]["2"]["rated_capacity_kw"] == 1500
    assert [t["id"] for t in domain_index_turbines(data, 9, 8)["turbines"]] == [
        "row-000001", "row-000002", "row-000003", "row-000004"]
    # The same file is read in each active domain, without parent remapping.
    child = domain_index_turbines(data, 5, 6)["turbines"]
    assert [(t["grid_x"], t["grid_y"]) for t in child] == [(0, 0), (4, 5), (4, 5)]
    path.write_text(path.read_text().replace("5 6 2", "6 6 2"))
    assert read_table(path, windfarm_ij=1)[1] != digest


@pytest.mark.parametrize("indices", ["1.5 3", "1e1 3", "2147483648 3", "True 3"])
def test_wrf_indices_require_native_integers(tmp_path, indices):
    path = wrf_table(tmp_path)
    path.write_text(indices + " 1\n")
    with pytest.raises(ValueError, match="signed 32-bit integers"):
        read_table(path, windfarm_ij=1)


@pytest.mark.parametrize("ij", [True, 1.0, -1, 2])
def test_fitch_rejects_other_coordinate_modes(tmp_path, ij):
    with pytest.raises(ValueError, match="Fitch windfarm_ij"):
        read_table(wrf_table(tmp_path), windfarm_ij=ij)


def test_json_is_not_reinterpreted_as_native_indices(tmp_path):
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"schema": "gpuwm-wind-farm.v1", "types": {}, "turbines": []}))
    with pytest.raises(ValueError, match="already explicit"):
        read_table(path, windfarm_ij=1)


@pytest.mark.parametrize("feedback", [0, 1])
@pytest.mark.parametrize("selection", ["0,1", "1,0", "1,1"])
def test_namelist_indices_stay_local_to_enabled_domains(tmp_path, feedback, selection):
    import re
    from gpuwm.namelist_import import import_namelists
    from test_namelist_import import INPUT_TEXT, _pair
    text = INPUT_TEXT.replace("&physics", f"&physics\n windfarm_opt={selection},\n windfarm_ij=1,")
    text = re.sub(r"bl_pbl_physics\s*=.*", "bl_pbl_physics = 5,5,", text)
    text = re.sub(r"feedback\s*=.*", f"feedback = {feedback},", text)
    wrf_table(tmp_path)
    (tmp_path / "windturbines-ij.txt").write_text("4 5 1\n")
    written, _ = import_namelists(*_pair(tmp_path, inp=text), name="wind-indices")
    result = tomllib.loads(written)
    assert "windfarm_ij" not in result["shared"]
    for domain, enabled in zip(result["domain"], selection.split(",")):
        if enabled == "1":
            assert domain["windfarm_ij"] == 1
            assert domain["wind_farms"] == str(tmp_path / "windturbines-ij.txt")
        else:
            assert "windfarm_ij" not in domain and "wind_farms" not in domain


@pytest.mark.parametrize("selection", ["1,1", "0,1", "1,2"])
def test_fitch_reads_its_geographic_file_for_mode_two_as_wrf_does(tmp_path, selection):
    """The breakage this prevents: a WRF namelist with windfarm_opt = 1 and windfarm_ij = 2 was refused, also one with MAV
    in another domain, which needs the 2; WRF opens windturbines.txt for every mode of Fitch but 1."""
    import re
    from gpuwm.namelist_import import import_namelists
    from test_namelist_import import INPUT_TEXT, _pair
    text = INPUT_TEXT.replace(
        "&physics", f"&physics\n windfarm_opt={selection},\n windfarm_ij=2,\n bl_mynn_tkeadvect=.true.,.true.,")
    text = re.sub(r"bl_pbl_physics\s*=.*", "bl_pbl_physics = 5,5,", text)
    wrf_table(tmp_path)
    (tmp_path / "windturbines.txt").write_text("35.0 -97.0 1\n")
    (tmp_path / "windturbines-ll.txt").write_text("35.0 -97.0 1 1\n")
    written, _ = import_namelists(*_pair(tmp_path, inp=text), name="wind-mode")
    for domain, scheme in zip(tomllib.loads(written)["domain"], selection.split(",")):
        assert domain.get("windfarm_ij") == {"0": None, "1": None, "2": 2}[scheme]
        assert domain.get("wind_farms") == {
            "0": None, "1": str(tmp_path / "windturbines.txt"), "2": str(tmp_path / "windturbines-ll.txt")}[scheme]


def test_index_mode_binds_restart_but_default_and_off_keep_old_identity():
    from dataclasses import asdict
    from gpuwm.wind_table import drop_inert_config
    for scheme in ("off", "fitch"):
        values = asdict(config(wind_farm_scheme=scheme))
        prior = dict(values)
        prior.pop("windfarm_ij")
        drop_inert_config(values)
        drop_inert_config(prior)
        assert values == prior
    values = asdict(config(wind_farm_scheme="fitch", windfarm_ij=1))
    drop_inert_config(values)
    assert values["windfarm_ij"] == 1
    values["wind_farm_scheme"] = "off"
    drop_inert_config(values)
    assert "windfarm_ij" not in values


@pytest.mark.parametrize("enabled", [False, True])
def test_pre_field_public_tree_and_checkpoint_bytes(tmp_path, enabled):
    from dataclasses import asdict, fields, make_dataclass
    from test_ruc_public_identity import _experiment
    from gpuwm.core.model import restart_identity_payload
    from gpuwm.experiment import experiment_config_document
    from gpuwm.io.restart import configuration_echo, _configuration_digest_values
    path = wrf_table(tmp_path)
    exp = _experiment(wind_farms=str(path) if enabled else "off", bl_pbl_physics=5)
    run = exp.domains[0].run
    prior_fields = [f for f in fields(run) if f.name != "windfarm_ij"]
    prior_type = make_dataclass("PriorWindRun", [(f.name, f.type) for f in prior_fields])
    prior = prior_type(**{f.name: getattr(run, f.name) for f in prior_fields})
    old = replace(exp, domains=(replace(exp.domains[0], run=prior),))
    encode = lambda value: json.dumps(value, sort_keys=True, default=str).encode()
    # Both schema versions take the real RunConfig serializer, including
    # unrelated scheme and fire/chem omission rules guarded by isinstance.
    from unittest.mock import patch
    with patch("gpuwm.experiment.RunConfig", (RunConfig, prior_type)):
        assert encode(experiment_config_document(exp)) == encode(experiment_config_document(old))
        assert encode(restart_identity_payload(exp)) == encode(restart_identity_payload(old))
    assert encode(configuration_echo(run)) == encode(configuration_echo(prior))
    assert encode(_configuration_digest_values(asdict(run))) == encode(_configuration_digest_values(asdict(prior)))


@pytest.mark.parametrize("selection", [(1, 2), (2, 1)])
def test_mixed_native_domains_apply_global_induction_only_to_fitch(tmp_path, selection):
    import re
    from gpuwm.namelist_import import import_namelists
    from test_namelist_import import INPUT_TEXT, _pair
    text = INPUT_TEXT.replace("&physics", f"&physics\n windfarm_opt={selection[0]},{selection[1]},\n"
        " windfarm_ij=1, windfarm_induction=1, windfarm_deg=12.5,67.0,\n")
    text = re.sub(r"bl_pbl_physics\s*=.*", "bl_pbl_physics = 5,5,", text)
    wrf_table(tmp_path)
    (tmp_path / "windturbines-ij.txt").write_text("4 5 1\n")
    (tmp_path / "windturbines-xy.txt").write_text("0 0 1 1\n")
    written, _ = import_namelists(*_pair(tmp_path, inp=text), name="mixed-wind")
    domains = tomllib.loads(written)["domain"]
    for i, (option, domain) in enumerate(zip(selection, domains)):
        if option == 1:
            assert domain["windfarm_induction"] == 1
            assert domain["wind_farms"].endswith("windturbines-ij.txt")
        else:
            assert "windfarm_induction" not in domain
            assert domain["windfarm_deg"] == [12.5, 67.0][i]
            assert domain["wind_farms"].endswith("windturbines-xy.txt")


# The four schemes at the doors a user has, whole and in tiles, on the first domain and on a nest.

CLOSED = ("ewp", "jensen", "gad")


def _sentence(scheme):
    return f'wind_farm_scheme = "{scheme}" is not available in this version; use "fitch", or "mav" with '


@pytest.fixture(scope="module")
def forecast_file(tmp_path_factory):
    """The file ``gpuwm domain`` writes for a GFS forecast with MYNN, which a farm needs.

    No ``importorskip("cupy")`` here: in a fixture it marks every test of the file for the card, and all 117 left the
    processor leg."""
    from conftest import CUPY_INSTALLED
    if not CUPY_INSTALLED:
        pytest.skip("cupy is not installed")
    from test_go_chain import _emit
    return _emit(tmp_path_factory.mktemp("farm"), "myarea",
                 profile="thompson-mp28-mynn-gsd41-mynn-ruc-grell-freitas-rrtmg-legacy-v1")


def _farm_file(forecast_file, tmp_path, scheme, where):
    text = forecast_file.read_text(encoding="utf-8")
    table = tmp_path / "farm.json"
    table.write_text(json.dumps(dict(
        schema="gpuwm-wind-farm.v1", types=dict(t=dict(curve=[[3, .8, .1], [10, .8, .4], [25, .1, .05]])),
        turbines=[dict(id="a", type="t", hub_height_m=100., rotor_diameter_m=120., latitude=35., longitude=-97.)])))
    table_key = "wind_farms" if where == "short form" else "wind_farm_table"
    keys = f'wind_farm_scheme = "{scheme}"\n{table_key} = {json.dumps(str(table))}\n'
    if where == "nest":
        text = text.rstrip() + (
            "\n\n[[domain]]\ngrid_id = 2\nparent_id = 1\nparent_grid_ratio = 3\nparent_time_step_ratio = 3\n"
            "i_parent_start = 20\nj_parent_start = 20\nnx = 60\nny = 60\nhistory_interval_s = 3600.0\n"
            "specified = false\nnested = true\n") + keys
    else:
        assert text.count("\n[shared]\n") == 1
        text = text.replace("\n[shared]\n", "\n[shared]\n" + keys)
    path = tmp_path / "farm.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _door(door, path, out):
    command, _, tiles = door.partition(" in ")
    argv = {"check": ["check", str(path)], "go": ["go", str(path), "--outdir", str(out)],
            "run": ["run", str(path), "--outdir", str(out)]}[command]
    return argv + (["--tiles", "on"] if tiles else [])


@pytest.fixture
def a_card(monkeypatch):
    """The doors as on a machine with a card; none is used."""
    from gpuwm import capabilities, forecast_gpu, go_cli
    monkeypatch.setattr(forecast_gpu, "forecast_gpu_gap", lambda *args, **kwargs: None)
    monkeypatch.setattr(capabilities, "require_for_command", lambda command: None)
    monkeypatch.setattr(go_cli, "_take_the_freest_card", lambda *args, **kwargs: None)
    monkeypatch.setenv("GPUWM_FETCH_STORE", "off")
    monkeypatch.setenv("GPUWM_OFFLINE", "1")


@pytest.mark.parametrize("where", ["shared", "nest", "short form"])
@pytest.mark.parametrize("door", ["check", "check in tiles", "go", "go in tiles", "run", "run in tiles"])
@pytest.mark.parametrize("scheme", CLOSED)
def test_every_door_refuses_a_closed_scheme_at_the_start(
        a_card, forecast_file, tmp_path, capsys, monkeypatch, scheme, door, where):
    """``wind_farms = TABLE`` beside a closed scheme became "fitch" without a word (29 Dec 2026)."""
    import subprocess
    from gpuwm.cli import main
    path = _farm_file(forecast_file, tmp_path, scheme, where)

    def nothing_starts(*args, **kwargs):
        raise AssertionError(f"a program was started before the refusal: {args}")

    monkeypatch.setattr(subprocess, "Popen", nothing_starts)
    capsys.readouterr()
    try:
        code = main(_door(door, path, tmp_path / "out"))
    except SystemExit as stopped:
        code = stopped.code
    printed = capsys.readouterr()
    said = printed.err + printed.out
    assert code == 2, said
    assert said.count(_sentence(scheme)) == 1 and "Traceback" not in said, said
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("where", ["shared", "nest", "short form"])
def test_fitch_passes_the_same_doors(forecast_file, tmp_path, where):
    from gpuwm.experiment import load_experiment
    experiment = load_experiment(_farm_file(forecast_file, tmp_path, "fitch", where))
    assert [domain.run.wind_farm_scheme for domain in experiment.domains] == (
        ["off", "fitch"] if where == "nest" else ["fitch"])


@pytest.mark.parametrize("door", ["check", "check in tiles", "go", "go in tiles"])
def test_a_fitch_forecast_is_planned_at_every_door(a_card, forecast_file, tmp_path, capsys, door):
    from gpuwm.cli import main
    argv = _door(door, _farm_file(forecast_file, tmp_path, "fitch", "shared"), tmp_path / "out")
    argv += ["--free-gib", "23", "--vram-gib", "24"] if door.startswith("check") else ["--dry-run"]
    assert main(argv) == 0, capsys.readouterr().err


@pytest.mark.parametrize("where", ["shared", "nest"])
@pytest.mark.parametrize("door", ["run", "run in tiles"])
def test_a_fitch_run_gets_as_far_as_its_first_program(a_card, forecast_file, tmp_path, capsys, monkeypatch, door, where):
    """``gpuwm run`` has no dry run: the first program it starts is the proof that no door stopped it."""
    import subprocess
    from gpuwm.cli import main
    started = []

    def first_program(command, *args, **kwargs):
        started.append(command)
        raise OSError("far enough")

    path = _farm_file(forecast_file, tmp_path, "fitch", where)
    # The processor leg refuses every forecast at its door; conftest hides the card from the process besides.
    monkeypatch.delenv("GPUWM_NO_LOCAL_GPU", raising=False)
    monkeypatch.setattr(subprocess, "Popen", first_program)
    try:
        main(_door(door, path, tmp_path / "out"))
    except (SystemExit, OSError):
        pass
    said = capsys.readouterr()
    assert started and "wind_farm_scheme" not in said.err, said.err


@pytest.mark.parametrize("scheme", CLOSED)
def test_a_farm_of_a_closed_scheme_is_never_set_up(scheme):
    """A caller with a RunConfig of its own, whole and in parts: "gad" stopped in the first step with KeyError 'gad'."""
    pytest.importorskip("cupy")
    from gpuwm.core.wind_farm import attach_wind_farm
    from gpuwm.core.wind_windows import place_farm
    cfg = SimpleNamespace(wind_farm_scheme=scheme, wind_farm_table="absent.json", nz=3, ny=4, nx=4)
    for start in (lambda: attach_wind_farm(cfg, (3, 4, 4)), lambda: place_farm(cfg, None, latitude=0, longitude=0)):
        with pytest.raises(ValueError) as refused:
            start()
        assert str(refused.value).startswith(_sentence(scheme))


@pytest.mark.parametrize("domain", [False, True])
@pytest.mark.parametrize("scheme", CLOSED)
def test_the_wind_farms_option_does_not_run_fitch_in_place_of_a_closed_scheme(tmp_path, scheme, domain):
    original = tmp_path / "forecast.toml"
    key = f'wind_farm_scheme = "{scheme}"\n'
    original.write_text('[experiment]\nname="demo"\n[shared]\nbl_pbl_physics=5\n' + ("" if domain else key)
                        + "[[domain]]\ngrid_id=1\n" + (key if domain else ""))
    with pytest.raises(ValueError) as refused:
        prepare_launch(SimpleNamespace(config=original, wind_farms=str(wrf_table(tmp_path))))
    assert str(refused.value).startswith(_sentence(scheme))
    args = SimpleNamespace(config=original, wind_farms="off")
    prepare_launch(args)
    assert scheme not in Path(args.config).read_text()


def test_a_misspelt_scheme_beside_a_table_is_named(tmp_path):
    cfg = config(wind_farms=str(wrf_table(tmp_path)), wind_farm_scheme="fich", bl_pbl_physics=5, bl_mynn_tkeadvect=True)
    with pytest.raises(ValueError, match="must be off, fitch, mav or fitch_legacy, got 'fich'"):
        validate_config(cfg)


def test_a_start_says_in_one_sentence_what_its_wind_farm_does():
    """It was a line of JSON; the record stays whole in the run's receipt."""
    from gpuwm.wind_table import automatic_farm_stays_off, farm_line

    runs = SimpleNamespace(grid_id=2, wind_farm_scheme="fitch")
    assert farm_line(runs, dict(enabled=True, turbine_count=631)) == (
        "wind farm: d02 runs with 631 turbines (wind_farm_scheme = fitch)")
    assert "with 1 turbine (" in farm_line(runs, dict(enabled=True, turbine_count=1))
    for changes, says in ((dict(dx=9000, dy=9000, bl_pbl_physics=5), "its grid spacing is 9000 m"),
                          (dict(dx=3000, dy=3000, bl_pbl_physics=1), "bl_pbl_physics = 5, bl_mynn_tkeadvect = true, bldt = 0")):
        cfg = SimpleNamespace(**dict(dict(grid_id=1, wind_farm_scheme="auto", wind_farm_max_dx_m=3000.0,
                                          bl_mynn_tkeadvect=True, bldt=0), **changes))
        line = farm_line(cfg, dict(enabled=False, reason=automatic_farm_stays_off(cfg)))
        assert line.startswith("wind farm: d01 runs without its wind farm (wind_farm_scheme = auto): ") and says in line
        assert "{" not in line
