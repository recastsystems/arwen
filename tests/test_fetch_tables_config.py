"""`gpuwm fetch-tables CONFIG.toml` stages what that forecast reads, and `gpuwm domain` names those files.

The breakage (item 25 of 20 Dec 2026): the README sent a user to `gpuwm fetch-tables --wif` before
the first run; that staged the classic Thompson set (315 MiB), which the default 1 to 4 km suite (the
HRRR fork's Thompson, `thompson_version = "wrf_39_noaa"`) never reads, and `gpuwm domain` told him the
run needed `qr_acr_qg_V4.dat` and `freezeH2O.dat`.  The run then made or fetched the fork set anyway.
"""
from __future__ import annotations

import argparse
import types

import pytest

from gpuwm import config, preparation_assets, table_assets
from gpuwm.core import preflight
from gpuwm.core.thompson_contract import CLASSIC_TABLE_ASSETS, FORK_TABLE_ASSETS

#: The real function: a fixture in tests/conftest.py stubs it for every test.
_REAL_STAGE_TABLES = preparation_assets.stage_tables_for_run


def _domain(mp, version):
    return types.SimpleNamespace(run=types.SimpleNamespace(mp_physics=mp, thompson_version=version))


@pytest.fixture
def empty_roots(tmp_path, monkeypatch):
    classic = tmp_path / "classic"
    fork = tmp_path / "fork"
    classic.mkdir()
    fork.mkdir()
    monkeypatch.setenv("GPUWM_THOMPSON_TABLE_ROOT", str(classic))
    monkeypatch.setenv("GPUWM_THOMPSON_FORK_TABLE_ROOT", str(fork))
    return classic, fork


def test_domain_names_the_fork_files_for_the_default_3km_suite(empty_roots, capsys):
    exp = types.SimpleNamespace(domains=(_domain(28, "wrf_39_noaa"),))
    preflight._warn_unstaged_physics_tables(exp, "forecast.toml")
    said = capsys.readouterr().err
    classic_only = {a.filename for a in CLASSIC_TABLE_ASSETS} - {a.filename for a in FORK_TABLE_ASSETS}
    assert not [name for name in classic_only if name in said], said
    assert all(a.filename in said for a in FORK_TABLE_ASSETS), said
    assert "gpuwm fetch-tables forecast.toml" in said
    assert "warning" not in said


def test_a_classic_mp8_domain_still_hears_about_the_classic_set(empty_roots, capsys):
    exp = types.SimpleNamespace(domains=(_domain(8, "wrf_461"),))
    preflight._warn_unstaged_physics_tables(exp)
    said = capsys.readouterr().err
    assert "qr_acr_qg_V4.dat" in said
    assert "wrf_39_noaa" not in said


def test_fetch_tables_with_a_config_stages_that_forecast_and_not_the_classic_set(monkeypatch):
    calls = []
    monkeypatch.setattr(table_assets, "stage_tables_for_config",
                        lambda config, source_dir=None: calls.append(("config", config, source_dir)) or 0)
    monkeypatch.setattr(table_assets, "stage_classic_tables",
                        lambda args: calls.append(("classic",)) or 0)
    code = table_assets.fetch_tables_main(argparse.Namespace(from_dir=None, config="forecast.toml"))
    assert code == 0
    assert calls == [("config", "forecast.toml", None)]
    # Negative control: without a config the classic leg runs as before.
    calls.clear()
    assert table_assets.fetch_tables_main(argparse.Namespace(from_dir=None)) == 0
    assert calls == [("classic",)]


def test_the_config_leg_asks_the_run_s_own_list(monkeypatch, tmp_path, capsys):
    """The families and the aerosol domains come from the same functions the run door calls."""
    from gpuwm import preparation_assets, tables

    fork_file = tables.TableFile("thompson-fork", tmp_path / "freezeH2O.dat", 5, "0" * 64)
    exp = types.SimpleNamespace(domains=(_domain(28, "wrf_39_noaa"),))
    monkeypatch.setattr(preflight, "_load_experiment_any", lambda path: exp)
    monkeypatch.setattr(preflight, "_run_acquired_wif_domains", lambda e, config: (1,))
    monkeypatch.setattr(tables, "not_yet_here", lambda e: (fork_file,))
    staged = []
    monkeypatch.setattr(preparation_assets, "stage_tables_for_run",
                        lambda e, say=print: staged.append(("tables", e)) or None)
    monkeypatch.setattr(preparation_assets, "stage_wif_for_run",
                        lambda domains, say=print: staged.append(("wif", domains)) or None)
    assert table_assets.stage_tables_for_config(tmp_path / "f.toml") == 0
    assert staged == [("tables", exp), ("wif", (1,))]
    assert "everything this forecast reads is staged" in capsys.readouterr().out


@pytest.mark.parametrize("mp, family, filename", [
    (38, "thompson38", "qr_acr_qg_mp38V1.dat"),
    (55, "ishmael", "ishmael-qi-qr.bin"),
    (29, "rcon", "rcon-wrf471-tables.bin"),
])
def test_the_schemes_with_their_own_table_sets_are_listed_staged_and_noted(
        mp, family, filename, monkeypatch, tmp_path, capsys):
    """fetch-tables CONFIG said "everything this forecast reads is staged" and fetched nothing."""
    from gpuwm import tables

    for name in ("GPUWM_THOMPSON_HAIL_TABLE_ROOT", "GPUWM_ISHMAEL_TABLE_ROOT", "GPUWM_RCON_TABLE_ROOT"):
        monkeypatch.setenv(name, str(tmp_path / "empty"))
    exp = types.SimpleNamespace(domains=(_domain(8, "wrf_44"), _domain(mp, "wrf_461")))
    exp.domains[0].run.mp_physics = 6
    missing = [item for item in tables.not_yet_here(exp) if item.scheme == family]
    assert filename in [item.path.name for item in missing]

    monkeypatch.setattr(preflight, "_load_experiment_any", lambda path: exp)
    monkeypatch.setattr(preflight, "_run_acquired_wif_domains", lambda e, config: ())
    asked = []
    monkeypatch.setattr(preparation_assets, "stage_tables_for_run", _REAL_STAGE_TABLES)
    monkeypatch.setattr(tables, "_ensure_for_load", lambda families, fetch=True: asked.append(families))
    assert table_assets.stage_tables_for_config(tmp_path / "f.toml") == 0
    assert asked == [(family,)] and filename in capsys.readouterr().out

    refusal = []
    monkeypatch.setattr(config, "microphysics_lookup_table_precondition",
                        lambda run: refusal[0] if refusal and run.mp_physics == mp else None)
    preflight._warn_unstaged_physics_tables(exp, "forecast.toml")
    said = capsys.readouterr().err
    assert filename in said and "gpuwm fetch-tables forecast.toml" in said
    # A machine that cannot make the set hears the refusal alone, not that the run will stage it.
    refusal.append("this machine cannot make it")
    preflight._warn_unstaged_physics_tables(exp, "forecast.toml")
    assert filename not in capsys.readouterr().err


def test_the_ishmael_set_is_brought_by_its_own_loader(monkeypatch, tmp_path):
    from gpuwm import tables
    from gpuwm.core import ishmael

    monkeypatch.setenv("GPUWM_ISHMAEL_TABLE_ROOT", str(tmp_path / "empty"))
    called = []
    monkeypatch.setattr(ishmael, "require_tables", lambda: called.append(True))
    with pytest.raises(FileNotFoundError, match="ishmael-gamma-tab.bin"):
        tables._ensure_for_load(("ishmael",))
    assert called == [True]


def test_the_parser_takes_the_config_as_an_optional_positional():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    table_assets.register_cli(sub)
    assert parser.parse_args(["fetch-tables", "forecast.toml"]).config == "forecast.toml"
    assert parser.parse_args(["fetch-tables", "--wif"]).config is None
