"""The first multi-card launch answers before any inputs are fetched."""

import pytest

from gpuwm import bridges, capabilities, cli, doctor, free_threading, go_cli, wind_inputs
from gpuwm.core import devices


@pytest.mark.parametrize("windows,major", [(False, 12), (True, 13)])
def test_two_card_setup_can_be_pasted_once(monkeypatch, capsys, windows, major):
    monkeypatch.delenv("GPUWM_BACKEND", raising=False)
    monkeypatch.setattr(free_threading, "multi_card_lock_reason", lambda: "standard Python")
    monkeypatch.setattr(free_threading, "free_threaded_build", lambda: False)
    monkeypatch.setattr(free_threading, "_WARNED", set())
    monkeypatch.setattr(bridges, "WINDOWS_SHELL", windows)
    monkeypatch.setattr(doctor, "_toolkit_major", lambda: major)
    monkeypatch.setattr(doctor, "_cuda_major_to_install", lambda version: version)
    for door in ("gpuwm go", "prepared forecast"):
        free_threading.refuse_multi_card_under_gil(2, door)
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("uv venv --python 3.14t .venv-t")
    assert "cards take turns" in lines[0]
    assert lines[1].startswith(f"uv pip install --python .venv-t 'gpuwm[gpu-cu{major}]'")
    activate = r".\.venv-t\Scripts\Activate.ps1" if windows else ". .venv-t/bin/activate"
    assert activate in lines[1]


def _run_go(monkeypatch, tmp_path, source, flags):
    config = tmp_path / f"{source}.toml"
    assert cli.main(["domain", "--point=39,-98", "--card", "16gb", "--root-dx", "3",
                     "--source", source, "--cycle", "2026-08-18T06",
                     "--hours", "3", "--out", str(config)]) == 0
    monkeypatch.setattr(capabilities, "require", lambda *args, **kwargs: None)
    monkeypatch.setattr(capabilities, "require_for_command", lambda *args, **kwargs: None)
    monkeypatch.setattr(capabilities, "missing", lambda *args, **kwargs: ())
    monkeypatch.setattr(go_cli, "_require_forecast_device", lambda: None)
    monkeypatch.setattr(devices, "probe_devices", lambda: {"visible_count": 1, "cards": {}})
    monkeypatch.setattr(go_cli, "geography_or_refuse", lambda *args, **kw: pytest.fail("reached geography download"))
    monkeypatch.setattr(wind_inputs, "inventory_table", lambda *args: pytest.fail("reached wind data download"))
    return cli.main(["go", str(config), "--outdir", str(tmp_path / "out"),
                     "--devices", "2", "--products", "none", *flags])


@pytest.mark.parametrize("source,flags", [
    ("hrrr", ["--no-memory-gate"]), ("gfs", ["--no-memory-gate"]),
    ("hrrr", ["--wind-farms", "uswtdb"]),
])
def test_missing_second_card_stops_before_download(monkeypatch, tmp_path, capsys, source, flags):
    assert _run_go(monkeypatch, tmp_path, source, flags) == 2
    err = capsys.readouterr().err
    assert "--devices 1" in err, err
    assert not (tmp_path / "out").exists()


def test_declared_card_profile_reaches_the_multi_card_tile_planner(tmp_path, monkeypatch):
    """Price the tiles on the same model of card as the resident split."""
    from pathlib import Path

    from gpuwm import domain_wizard
    from gpuwm.core import preflight, streaming

    case = Path(__file__).with_name("fixtures") / "devices_hrrr_grid_admission.toml"
    path = tmp_path / "split.toml"
    path.write_text(case.read_text(encoding="utf-8")
                    + '\n[devices]\ncount = 2\n[tiles]\nmode = "on"\n', encoding="utf-8")
    card = "RTX 4070"
    sizing = domain_wizard.resolve_sizing_budget(card, None)
    assert sizing.device_profile is not None

    class PlannerReached(Exception):
        pass

    def check_machine(exp, table, cards, *, machine, **kwargs):
        assert cards == (0, 1)
        assert machine.vram_bytes == sizing.free_bytes
        assert machine.device_profile == sizing.device_profile
        raise PlannerReached

    monkeypatch.setattr(streaming, "_host_total_bytes", lambda: 512 * preflight.GIB)
    monkeypatch.setattr(preflight, "host_available_bytes", lambda: 400 * preflight.GIB)
    monkeypatch.setattr(streaming, "decide_over_cards", check_machine)
    args = cli.build_parser().parse_args(["check", str(path), "--card", card])
    with pytest.raises(PlannerReached):
        preflight.check_main(args)
