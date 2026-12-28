"""``gpuwm point RUN --point PLACE`` (item 395): a run's point-forecast series read at a place, printed as a table and
drawn as the meteogram.

THE GAP: every run folds its hourly column files into ``<run>/columns/<domain>/series.wser`` and nothing read it, so
there was no point forecast from a run outside the website and no meteogram for an ArWen run.  The Rust side (the
reader, the place on the grid, the meteogram) is tested in rw-store ``series::tests`` and rw_hex_points
``a_series_draws_the_meteogram_at_a_place``; these hold the command around it.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pytest

from gpuwm import point_forecast as pf


def _store(tmp_path: Path, domains=("d01", "d02")) -> Path:
    run = tmp_path / "run"
    for d in domains:
        (run / "columns" / d).mkdir(parents=True)
        (run / "columns" / d / "series.wser").write_bytes(b"RWSERIE1")
    (run / "run-config.toml").write_text('[time]\nstart_time = 2024-11-28T00:00:00\n', encoding="utf-8")
    return run


def _stdout(domain: str, *, drawn: bool = True) -> str:
    rows = [
        "SERIES\t/x/series.wser\tdomain=%s\tmember=det\tmembers=1\ttimes=2\tfields=4" % domain,
        "FIELDS\tvalid\tlead_h\tt2_c:C\ttd2_c:C\tu10_ms:m/s\tv10_ms:m/s\tprecip_mm:mm\tmslp_hpa:hPa",
        "POINT\tokc\t35.39N 97.60W\tnearest_km=0.84\tlocal_dx_km=3.00\tgrid=10.200,11.700",
        "ROW\tokc\t2024-11-28T00:00:00Z\t0.0000\t10.0000\t2.0000\t0.0000\t-5.0000\t0.0000\t1020.0000",
        "ROW\tokc\t2024-11-28T03:00:00Z\t3.0000\t8.5000\t1.0000\t5.0000\t0.0000\t1.2500\t1018.5000",
    ]
    rows.append("METEOGRAM\tokc\t/x/okc/meteogram_okc_20241128_00.png\tframes=2" if drawn
                else "NOT-DRAWN\tokc\tthe series stores no mslp_hpa, which the meteogram draws")
    return "\n".join(rows + ["FINISHED\tpoints=1\tframes=2"]) + "\n"


def test_the_finest_grid_comes_first_and_a_run_without_a_series_is_told_how_to_make_one(tmp_path):
    run = _store(tmp_path, ("d01", "d02", "d03"))
    assert [d for d, _ in pf.series_files(run)] == ["d03", "d02", "d01"]
    assert [d for d, _ in pf.series_files(run / "columns", "d02")] == ["d02"]
    one = run / "columns" / "d01" / "series.wser"
    assert pf.series_files(one) == [("d01", one)]
    assert pf.run_folder(one) == run and pf.run_folder(run / "columns") == run
    assert pf.run_start(run) == "2024-11-28T00:00:00"
    bare = tmp_path / "bare"
    (bare / "columns" / "d01").mkdir(parents=True)
    (bare / "columns" / "d01" / "20241128T000000Z.wcol").write_bytes(b"")
    with pytest.raises(ValueError, match=r"fold them with `gpuwm soundings --series"):
        pf.series_files(bare)
    with pytest.raises(ValueError, match="kept no sounding store"):
        pf.series_files(tmp_path / "empty")


def test_a_place_is_read_from_the_finest_grid_that_holds_it(tmp_path, monkeypatch):
    run = _store(tmp_path)
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        series = argv[argv.index("--series") + 1]
        if "/d02/" in series.replace("\\", "/"):
            out = "SERIES\t%s\tdomain=d02\nOFF\tokc\t35.39N 97.60W\tnot on the d02 grid\n" % series
            return subprocess.CompletedProcess(argv, 1, out, "rw_hex_points: no point is on the d02 grid of x\n")
        return subprocess.CompletedProcess(argv, 0, _stdout("d01"), "")

    monkeypatch.setattr(pf.subprocess, "run", fake_run)
    got = pf.read_points(run, [{"label": "OKC", "lat": 35.39, "lon": -97.6}], exe=Path("rw_hex_points"))
    assert [Path(c[c.index("--series") + 1]).parent.name for c in calls] == ["d02", "d01"]
    assert calls[0][calls[0].index("--points") + 1] == "OKC@35.39,-97.6"
    # The lead counts from the run's start, and the meteogram goes under the run's render folder.
    assert calls[1][calls[1].index("--simulation-start") + 1] == "2024-11-28T00:00:00"
    assert calls[1][calls[1].index("--out-dir") + 1] == str(run / "render" / "points")
    (row,) = got
    assert row["domain"] == "d01" and row["meteogram"].endswith("meteogram_okc_20241128_00.png")
    assert row["rows"][1][2][4] == 1.25


def test_the_table_names_its_units_and_a_place_off_every_grid_is_refused(tmp_path, monkeypatch, capsys):
    run = _store(tmp_path, ("d01",))
    parsed = pf.parse(_stdout("d01"))
    text = pf.table(parsed["fields"], parsed["rows"]["okc"])
    head, first, second = text.splitlines()
    assert head.split() == ["Valid", "(UTC)", "+h", "T2", "C", "Td2", "C", "Wind", "kt", "MSLP", "hPa",
                            "Precip", "mm", "Step", "mm"]
    # 5 m/s from the north at 00Z is 000/10 kt, from the west at 03Z 270/10; the step is the interval's rain.
    assert "000/10" in first and first.split()[-1] == "-"
    assert "2024-11-28 03:00Z" in second and "270/10" in second and second.split()[-1] == "1.25"
    every = pf.table(parsed["fields"], parsed["rows"]["okc"], all_fields=True).splitlines()[0]
    assert "mslp_hpa hPa" in every and "precip_mm mm" in every

    monkeypatch.setattr(pf, "renderer", lambda: Path("rw_hex_points"))
    monkeypatch.setattr(pf.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(
        argv, 1, "OFF\tparis\t48.85N 2.35E\tnot on the d01 grid\n", "rw_hex_points: no point is on the d01 grid\n"))
    args = argparse.Namespace(run=run, point=["Paris=48.85,2.35"], stations=None, domain=None, member=None,
                              out=None, init=None, table_only=False, all_fields=False, csv=None)
    assert pf.cli_main(args) == 2
    assert "on none of the run's grids (d01)" in capsys.readouterr().out


def test_a_meteogram_asked_for_and_not_drawn_exits_69_after_the_table(tmp_path, monkeypatch, capsys):
    run = _store(tmp_path, ("d01",))
    monkeypatch.setattr(pf, "renderer", lambda: Path("rw_hex_points"))
    monkeypatch.setattr(pf.subprocess, "run",
                        lambda argv, **kw: subprocess.CompletedProcess(argv, 0, _stdout("d01", drawn=False), ""))
    csv_path = tmp_path / "okc.csv"
    args = argparse.Namespace(run=run, point=["OKC=35.39,-97.6"], stations=None, domain=None, member=None, out=None,
                              init=None, table_only=False, all_fields=False, csv=csv_path)
    assert pf.cli_main(args) == pf.EXIT_NOT_DRAWN == 69
    out = capsys.readouterr().out
    assert "2024-11-28 03:00Z" in out and "stores no mslp_hpa" in out
    assert csv_path.read_text(encoding="utf-8").splitlines()[0].startswith("point,domain,valid,lead_h,t2_c [C]")
    args.table_only = True
    assert pf.cli_main(args) == 0


def test_the_renderer_must_read_series_files(monkeypatch):
    from gpuwm import mpas_mesh

    monkeypatch.setattr(mpas_mesh.POINTS.__class__, "require", lambda self: Path("/x/rw_hex_points"))
    abi = "gpuwm-rw-hex-points-v1\tPOINT\tSOUNDING\tMETEOGRAM\tFINISHED\tCOLUMNS-JSON"
    for line, ok in ((abi + "\tSERIES\n", True), (abi + "\n", False)):
        monkeypatch.setattr(pf.subprocess, "run",
                            lambda argv, line=line, **kw: subprocess.CompletedProcess(argv, 0, line, ""))
        if ok:
            assert pf.renderer() == Path("/x/rw_hex_points")
        else:
            with pytest.raises(RuntimeError, match="predates the series reader"):
                pf.renderer()


def test_point_is_a_gpuwm_command_listed_with_the_maps():
    from gpuwm.cli import build_parser
    from gpuwm.cli_help import GROUPS

    parser = build_parser()
    commands = next(a.choices for a in parser._actions if isinstance(getattr(a, "choices", None), dict))
    assert "point" in commands
    maps = dict(GROUPS)["Maps and output"]
    assert maps.index("point") == maps.index("soundings") + 1
    assert pf._slug("31.32,-101.15", 31.32, -101.15) == "31-32-101-15"
    assert pf._slug("Sioux Falls (KFSD)", 43.58, -96.74) == "sioux-falls-kfsd"
