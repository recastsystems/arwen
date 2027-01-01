"""Single settings of a derived child: moisture transport, running maxima and severe weather fields.

Breakage this prevents: a child derived with ``--point`` or ``--follow`` took these from its parent, and the only
way to another value was a whole configuration file, which a following child does not take.
"""
import argparse
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import downscale
from gpuwm import moving_downscale as moving
from gpuwm.config import SCALAR_ADV_OPTIONS, validate_monotonic_transport


def _parsed(*more):
    parser = argparse.ArgumentParser()
    downscale.register_cli(parser.add_subparsers())
    return parser.parse_args(["downscale", "wrfout_d01_x", "--parent-restart", "latest", "--out", "o", *more])


def test_without_the_options_nothing_is_set():
    assert downscale.given_child_settings(_parsed()) == {}


def test_each_option_sets_its_own_field_and_nothing_else():
    given = downscale.given_child_settings(_parsed(
        "--moist-adv-opt", "4", "--scalar-adv-opt", "0", "--nwp-diagnostics", "0", "--severe-diagnostics", "1"))
    assert given == {"moist_adv_opt": 4, "scalar_adv_opt": 0, "nwp_diagnostics": 0, "enable_severe_diagnostics": True}
    assert type(given["enable_severe_diagnostics"]) is bool     # the configuration refuses a 1 here


def test_the_snow_number_of_nssl_is_set_by_name_and_only_where_the_scheme_has_one(capsys):
    from gpuwm.core.nssl2_contract import SNOW_NUMBERS
    for name in SNOW_NUMBERS:
        given = downscale.given_child_settings(_parsed("--nssl-snow-number", name))
        assert given == {"nssl_snow_number": name}
    with pytest.raises(SystemExit):
        _parsed("--nssl-snow-number", "wrf_480")
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--moist-adv-opt", "--scalar-adv-opt"])
def test_the_values_are_the_ones_of_the_main_setting(option, capsys):
    for value in SCALAR_ADV_OPTIONS:
        _parsed(option, str(value))
        validate_monotonic_transport(SimpleNamespace(
            moist_adv_opt=value, scalar_adv_opt=value, h_sca_adv_order=5, v_sca_adv_order=3))
    with pytest.raises(SystemExit):
        _parsed(option, str(max(SCALAR_ADV_OPTIONS) + 1))
    assert "invalid choice" in capsys.readouterr().err


def test_a_child_file_and_an_option_for_the_same_thing_are_refused(tmp_path):
    with pytest.raises(downscale.OfflineChildContractError, match="--moist-adv-opt.*--child-config"):
        downscale.refuse_settings_beside_a_file(_parsed("--child-config", "c.toml", "--moist-adv-opt", "3"))
    downscale.refuse_settings_beside_a_file(_parsed("--child-config", "c.toml"))


def test_every_segment_takes_them_and_a_carry_on_compares_them():
    args = _parsed("--follow", "parent", "--child-size", "60", "--moist-adv-opt", "3", "--severe-diagnostics", "1")
    given = {"moist_adv_opt": 3, "enable_severe_diagnostics": True}
    assert downscale.given_child_settings(moving._segment_args(args)) == given
    note, other = moving._call_note(args), moving._call_note(_parsed(
        "--follow", "parent", "--child-size", "60", "--moist-adv-opt", "4", "--severe-diagnostics", "1"))
    assert [key for key in note if note[key] != other[key]] == ["moist_adv_opt"]


@pytest.mark.parametrize("options, said", [
    (dict(moist_adv_opt=1, scalar_adv_opt=1), {}),              # the files stay as they were
    (dict(moist_adv_opt=4, scalar_adv_opt=1), {"MOIST_ADV_OPT": 4, "SCALAR_ADV_OPT": 1})])
def test_a_childs_files_name_its_transport_as_every_other_file_does(monkeypatch, tmp_path, options, said):
    import gpuwm.io.wrfout as wrfout
    import gpuwm.offline_child_run as run

    seen = {}

    class Writer:
        def __init__(self, path, **kwargs):
            seen.update(kwargs["global_attrs"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def write_frame(self, *args):
            pass

    monkeypatch.setattr(wrfout, "WrfoutWriter", Writer)
    monkeypatch.setattr(run, "_output_fields", lambda *a, **k: {})
    monkeypatch.setattr(run, "soil_layer_count", lambda cfg: 4)
    grid = np.zeros((4, 4))
    run._write_frame(
        tmp_path / "wrfout_d02", None,
        SimpleNamespace(grid_id=2, dt=6.0, hybrid_opt=2, etac=0.2, nx=4, ny=4, nz=10, dx=3000.0, dy=3000.0, **options),
        SimpleNamespace(valid_time=datetime(2026, 5, 1), fields={"XLAT": grid + 40.0, "XLONG": grid - 97.0}),
        datetime(2026, 5, 1), {}, SimpleNamespace(i_parent_start=7, j_parent_start=7, parent_grid_ratio=3))
    assert {name: int(value) for name, value in seen.items() if name.endswith("_ADV_OPT") and name in (
        "MOIST_ADV_OPT", "SCALAR_ADV_OPT")} == said
