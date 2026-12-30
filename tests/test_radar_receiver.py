"""``receiver = "wsr88d"``: the card stage of the simulated radar, run here as C++ (no card needed)."""
from argparse import ArgumentParser
import json
import re
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import radar_receiver as rr
from gpuwm import simulated_radar as radar
from gpuwm.simulated_radar_config import SimulatedRadarOptions, door_refusals
from tests import _radar_receiver_host as host

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    if host.compiler() is None:
        pytest.skip("needs a C++ compiler")
    return host.build(tmp_path_factory.mktemp("kernels"))


def scan(plan, kernel, **kwargs):
    facts = rr.scan_site(plan, kernel=kernel, cp=host.FakeCupy(**kwargs))
    return host.read(plan), facts


def dbz(codes):
    return (codes.astype("f8") - 66.0) / 2.0


def rain_dbz(q, rho=1.225):
    """Marshall-Palmer rain of fixed intercept 8e6 m-4: Z = N0 6! / lambda^7, in mm6 m-3."""
    lam = (np.pi * 1000.0 * 8.0e6 / (q * rho)) ** 0.25
    return 10 * np.log10(8.0e6 * 720.0 / lam**7 * 1e18)


def wall(shape, columns, value):
    q = np.zeros(shape, "f4")
    q[:, :, columns] = value
    return q


def test_species_table_is_the_doors_own_operator():
    text = (ROOT / "tools/rustwx/vendor/bowecho/crates/bowecho_simradar/src/wrf_radar_physics.rs").read_text(encoding="utf-8")
    body = text[text.index("fn species_parameters"):]
    body = body[:body.index("\n}\n")]
    for name, value in re.findall(r"const (\w+_DENSITY_KG_M3): f64 = ([\d_.]+);", text):
        body = body.replace(name, value)
    numbers = [float(x.replace("_", "")) for x in re.findall(r"(?<![\w.])\d[\d_]*\.?\d*(?:e-?\d+)?", body)]
    table = [value for row in rr.SPECIES for value in row if value]
    missing = [value for value in table if value not in numbers]
    assert not missing, (missing, body)


def test_uniform_rain_reads_back_as_its_own_reflectivity(tmp_path, kernel):
    q = 1.0e-3
    plan = host.scene(tmp_path, species={(1, 0): np.float32(q)}, cuts=[host.cut(0.5, gates=200)])
    codes, _ = scan(plan, kernel)
    ref = codes[0]["ref"]
    assert (ref > 1).all()
    near = dbz(ref[:, 5:20])
    assert abs(near.mean() - rain_dbz(q)) < 0.3
    # Doviak and Zrnic: 28 pulses 1/446 s apart at a 1 m/s width hold 4 sqrt(pi) w T M / lambda = 4.2 independent
    # samples, so one gate scatters by 4.34 / sqrt(4.2) dB.
    assert abs(near.std() - 4.343 / np.sqrt(4 * np.sqrt(np.pi) * 28 / 446.0 / 0.107068735)) < 0.2


def test_the_schemes_own_reflectivity_sets_the_echo(tmp_path, kernel):
    # The snow's fixed size distribution alone would give 34 dBZ; the history says 12.
    plan = host.scene(tmp_path, species={(3, 0): np.float32(1e-3)}, reflectivity=np.float32(12.0), cuts=[host.cut(0.5, gates=60)])
    (codes,), _ = scan(plan, kernel)
    assert abs(dbz(codes["ref"][:, 5:20]).mean() - 12.0) < 0.3
    zdr = (codes["zdr"][:, 5:20].astype("f8") - 128.0) / 16.0
    assert abs(zdr.mean() - 0.1) < 0.1                       # wet snow at 290 K, still the snow's own ratio


def test_nothing_is_drawn_outside_the_domain(tmp_path, kernel):
    # A violent storm fills the box; the domain ends 150 km east and 120 km north of the radar.
    plan = host.scene(tmp_path, species={(5, 0): np.float32(5e-3), (1, 0): np.float32(8e-3)}, wind=(30.0, 0.0),
                      cuts=[host.cut(0.5, gates=1200, trip=547, sz2=True)])
    (codes,), _ = scan(plan, kernel)
    azimuth = np.radians(np.arange(360) + 0.5)[:, None]
    slant = 2125.0 + 250.0 * np.arange(1200)
    east, north = slant * np.sin(azimuth), slant * np.cos(azimuth)
    outside = (np.abs(east) > 151e3) | (np.abs(north) > 121e3)
    inside = (np.abs(east) < 149e3) & (np.abs(north) < 119e3)
    for name, values in codes.items():
        assert not values[outside].any(), name
    assert (codes["ref"][inside] > 1).all()


def test_correlation_survives_attenuation(tmp_path, kernel):
    # 60 km of heavy rain in front of light rain.  Behind it the reflectivity and ZDR are low, as on a real radar;
    # the correlation coefficient has no reason to fall, and did when only the H loss was taken from the covariance.
    shape = (30, 81, 101)
    q = wall(shape, slice(60, 80), 1.2e-2) + wall(shape, slice(80, 101), 1.0e-3)
    plan = host.scene(tmp_path, species={(1, 0): q}, cuts=[host.cut(0.5, gates=600)], first_gate_m=2125.0)
    (codes,), _ = scan(plan, kernel)
    ray = 90
    behind = slice(int((100e3 - 2125) / 250), int((130e3 - 2125) / 250))
    rho = (codes["rho"][ray - 3:ray + 3, behind].astype("f8") + 60.5) / 300.0
    assert np.median(rho) > 0.99
    assert np.percentile(rho, 5) > 0.97
    assert dbz(codes["ref"][ray, behind]).mean() < rain_dbz(1.0e-3) - 3.0


def test_velocity_is_the_wind_along_the_beam_and_folds(tmp_path, kernel):
    nyquist = 0.107068735 / 4 * 1094.89
    for speed in (20.0, 45.0):
        plan = host.scene(tmp_path / str(speed), species={(1, 0): np.float32(1e-3)}, wind=(speed, 0.0),
                          cuts=[host.cut(0.5, gates=200)])
        (codes,), _ = scan(plan, kernel)
        vel = (codes["vel"].astype("f8") - 129.0) / 2.0
        assert np.abs(vel).max() <= nyquist + 0.5
        radial = speed * np.sin(np.radians(np.arange(360) + 0.5))
        folded = (radial + nyquist) % (2 * nyquist) - nyquist
        gap = vel[:, 10:40].mean(axis=1) - folded
        plain = np.abs(np.abs(folded) - nyquist) > 3.0        # a mean means nothing across the fold
        assert np.abs(gap[plain]).max() < 0.6
        assert codes["vel"][90, 20] > 129 if speed == 20.0 else codes["vel"][90, 20] < 129


def test_strong_echo_of_the_second_trip_folds_the_first(tmp_path, kernel):
    # Trip of 400 gates (100 km): the storm at 125 km lies on top of the light rain at 25 km.
    shape = (30, 81, 101)
    q = np.full(shape, 2.0e-4, "f4") + wall(shape, slice(88, 96), 5.0e-3)
    for sz2, folded in ((False, True), (True, False)):
        plan = host.scene(tmp_path / str(sz2), species={(1, 0): q}, cuts=[host.cut(0.5, gates=500, trip=400, sz2=sz2)])
        (codes,), _ = scan(plan, kernel)
        near = codes["vel"][90, int((25e3 - 2125) / 250) - 8:int((25e3 - 2125) / 250) + 8]
        assert ((near == 1).mean() > 0.9) == folded
        assert (codes["ref"][90, :100] != 1).all()


def test_terrain_blocks_the_beam_behind_it(tmp_path, kernel):
    terrain = np.zeros((81, 101))
    terrain[:, 60:62] = 2500.0
    plan = host.scene(tmp_path, species={(1, 0): np.float32(1e-3)}, terrain=terrain, cuts=[host.cut(0.5, gates=200),
                                                                                          host.cut(10.0, gates=200)])
    low, high = scan(plan, kernel)[0]
    behind = slice(int((38e3 - 2125) / 250), int((48e3 - 2125) / 250))
    assert not low["ref"][90, behind].any()
    assert (low["ref"][270, behind] > 1).all()
    assert (high["ref"][90, behind] > 1).all()


def test_sectors_change_no_gate(tmp_path, kernel):
    rng = np.random.default_rng(3)
    q = (rng.random((30, 81, 101)) * 3e-3).astype("f4")
    plan = host.scene(tmp_path, species={(1, 0): q, (3, 0): q[::-1]}, wind=(12.0, 9.0), cuts=[host.cut(0.5), host.cut(4.0)])
    whole, facts = scan(plan, kernel)
    assert facts["sectors"] == 1
    facts = rr.scan_site(plan, kernel=kernel, cp=host.FakeCupy(), limit_bytes=facts["sector_bytes"] * 6 // 10)
    assert facts["sectors"] > 1
    for a, b in zip(whole, host.read(plan)):
        for name in a:
            step = np.abs(a[name].astype(int) - b[name].astype(int))
            # The first guess of a gate's cell differs by the crop; its last bit can move a code by one.
            assert (step != 0).mean() < 2e-3, name


def test_too_little_card_memory_is_a_named_refusal(tmp_path, kernel):
    plan = host.scene(tmp_path, species={(1, 0): np.float32(1e-3)})
    with pytest.raises(MemoryError, match="radar_receiver_card_memory: .* GiB"):
        scan(plan, kernel, free=0)


def test_a_failed_scan_is_one_reply_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", [str(tmp_path / "absent.json") + "\n"])
    assert rr.main([]) == 0
    line = capsys.readouterr().out.strip()
    assert line.startswith(rr.REPLY) and "radar card stage" in json.loads(line[len(rr.REPLY):])["error"]


# ------------------------------------------------------------------ the door


def options(**table):
    return SimulatedRadarOptions.from_mapping({"receiver": "wsr88d", **table})


def test_the_default_receiver_leaves_a_request_as_it_was():
    assert "receiver" not in SimulatedRadarOptions.from_mapping({}).to_mapping()
    assert SimulatedRadarOptions.from_mapping({"receiver": "ideal"}) == SimulatedRadarOptions.from_mapping({})
    chosen = options(sites=["KDMX"])
    assert chosen.to_mapping()["receiver"] == "wsr88d"
    assert SimulatedRadarOptions.from_mapping(chosen.to_mapping()) == chosen


@pytest.mark.parametrize("table, sentence", [
    ({"elevations_deg": [0.5, 1.5]}, "VCP 212"), ({"gate_spacing_m": 500.0}, "VCP 212"),
    ({"timing": "scan"}, "one saved history"), ({"band": "X"}, "S-band"),
    ({"sites": [{"id": "SIM1", "lat": 35.0, "lon": -97.0, "height_m": 350.0, "band": "C"}]}, "S-band"),
    ({"fields": ["reflectivity", "kdp"]}, "kdp is derived"), ({"receiver": "wsr57"}, "receiver must be one of")])
def test_what_that_radar_cannot_do_is_refused_before_a_forecast(table, sentence):
    with pytest.raises(ValueError, match=sentence):
        options(**table)


def test_native_and_door_refuse_in_the_same_words():
    native = (ROOT / "tools/rustwx/crates/rw-simradar/src/request.rs").read_text(encoding="utf-8")
    door = re.sub(r'"\s*\n\s*"', "", (ROOT / "gpuwm/simulated_radar_config.py").read_text(encoding="utf-8"))
    sentences = re.findall(r'"(receiver wsr88d [^"]+)"', native)
    assert len(sentences) == 4
    assert all(sentence in door for sentence in sentences)


def test_a_scheme_with_one_ice_category_is_refused_at_the_forecast_door():
    experiment = SimpleNamespace(simulated_radar=options(), domains=[SimpleNamespace(run=SimpleNamespace(mp_physics=50))])
    ((label, sentence),) = door_refusals(experiment)
    assert "mp_physics 50" in sentence and "Next:" in sentence


def test_a_radar_failure_leaves_the_forecast_running(tmp_path):
    def fails(paths, **_):
        raise MemoryError("radar_receiver_card_memory: 9.0 GiB needed")

    live = radar.LiveSimulatedRadar(options(), tmp_path, runner=fails)
    ideal = radar.LiveSimulatedRadar(SimulatedRadarOptions.from_mapping({}), tmp_path / "ideal", runner=fails)
    assert live._isolate_failures and not ideal._isolate_failures
    live._isolate(MemoryError("radar_receiver_card_memory: 9.0 GiB needed"))
    assert "card_memory" in json.loads((tmp_path / "radar-failure.json").read_text())["message"]
    live.output_committed(domain=1, valid_time="2024-05-21_20:30:00",       # dropped, not raised
                          path=tmp_path / "wrfout_d01_2024-05-21_20_30_00")
    for one in (live, ideal):
        one.cancel()


def test_the_end_of_the_run_names_a_radar_that_stopped_and_the_command_that_makes_it(tmp_path):
    from gpuwm import products_missing

    config = tmp_path / "forecast.toml"
    assert products_missing.radar_row(tmp_path, config) is None
    live = radar.LiveSimulatedRadar(options(), tmp_path, runner=lambda paths, **_: None)
    live._isolate(MemoryError("simulated radar: radar_receiver_card_memory: 9.0 GiB needed\nNext: run it again"))
    live.cancel()
    row = products_missing.radar_row(tmp_path, config)
    said = products_missing.sentence([row])
    assert "simulated radar (it stopped after 0 scanned history file(s): radar_receiver_card_memory: 9.0 GiB needed)" in said
    assert "Next:" not in said and f"gpuwm simulated-radar {tmp_path} --config {config} --outdir {tmp_path}" in said
    assert products_missing.exit_code([row]) == 0

    # From an HRRR start the forecast is one level down, and the command names that folder.
    whole = tmp_path / "whole"
    (whole / "chain" / "run").mkdir(parents=True)
    (tmp_path / "radar-failure.json").rename(whole / "chain" / "run" / "radar-failure.json")
    assert f"simulated-radar {whole / 'chain' / 'run'} --config" in products_missing.radar_row(whole, config)["draw"]

    # Maps drawn later leave the radar's row; the radar made later takes it away.
    products_missing.write(tmp_path, [row, products_missing.missing_row("maps (t2)", "no renderer")])
    products_missing.drawn(tmp_path, soundings=False)
    assert products_missing.read(tmp_path) == [row]
    products_missing.drawn(tmp_path, radar=True)
    assert products_missing.read(tmp_path) == []

    # The next run in the same folder starts without the old reason.
    (whole / "chain" / "run" / "radar-failure.json").rename(tmp_path / "radar-failure.json")
    assert products_missing.radar_row(tmp_path, config) is not None
    radar.LiveSimulatedRadar(options(), tmp_path, runner=lambda paths, **_: None).cancel()
    assert products_missing.radar_row(tmp_path, config) is None


def test_the_server_listens_on_this_computer_unless_told_otherwise():
    assert radar.listen_address("8080") == ("127.0.0.1", 8080)
    assert radar.listen_address("0.0.0.0:8080") == ("0.0.0.0", 8080)
    assert radar.listen_address("[::1]:80") == ("::1", 80)
    for wrong in ("", "host", "1.2.3.4", "99999"):
        with pytest.raises(ValueError, match="HOST:PORT"):
            radar.listen_address(wrong)


def door(*words):
    parser = ArgumentParser()
    radar.register_cli(parser.add_subparsers())
    return parser.parse_args(["simulated-radar", *map(str, words)])


def test_following_a_run_scans_each_history_once_until_interrupted(tmp_path, monkeypatch, capsys):
    from gpuwm import rustwx
    names = [tmp_path / f"wrfout_d01_2024-05-21_20_{minute}_00" for minute in ("00", "15", "30")]
    names[0].write_bytes(b"x")
    monkeypatch.setattr(radar, "history_missing_columns", lambda path: ())
    scanned, waits = [], []

    def scan(paths, *, outdir, config, events):
        assert config["receiver"] == "wsr88d"
        scanned.extend(path.name for path in paths)
        events.append({"event": "volume_committed", "site": "KDMX"})

    real_sleep = radar.time.sleep

    def sleep(seconds):
        if seconds <= 0.05:             # subprocess.wait polls through the same function on a busy computer
            return real_sleep(seconds)
        waits.append(seconds)
        if len(waits) == len(names):
            raise KeyboardInterrupt
        names[len(waits)].write_bytes(b"x")

    monkeypatch.setattr(rustwx, "simulate_radar", scan)
    monkeypatch.setattr(radar.time, "sleep", sleep)
    assert radar.main(door(tmp_path, "--receiver", "wsr88d", "--follow", "--outdir", tmp_path / "out")) == 0
    assert scanned == [name.name for name in names]
    assert "KDMX" in capsys.readouterr().err


@pytest.mark.parametrize("words, sentence", [
    (("--follow",), "run directory"), ((".", "--follow", "--timing", "scan"), "history after"),
    ((".", "--serve", "8080", "--estimate"), "--estimate")])
def test_options_that_cannot_be_followed_say_so(words, sentence):
    with pytest.raises(ValueError, match=sentence):
        radar.main(door(*words))


def test_the_native_is_told_who_holds_the_card(tmp_path, monkeypatch):
    from gpuwm import rustwx
    asked = {}

    class Process:
        returncode, stdout, stderr = 1, None, None

        def __init__(self, command, **_):
            asked.update(json.loads(Path(command[2]).read_text(encoding="utf-8")))

        def communicate(self):
            return "", "stop here"

    monkeypatch.setattr(rustwx.subprocess, "Popen", Process)
    for config, command in (({"receiver": "wsr88d"}, [sys.executable, "-m", "gpuwm.radar_receiver"]), ({}, None)):
        asked.clear()
        with pytest.raises(rustwx.SimulatedRadarRefusal, match="stop here"):
            rustwx.simulate_radar([tmp_path / "wrfout_d01_2024-05-21_20_00_00"], outdir=tmp_path, config=config,
                                  binary=Path("rw_simradar"))
        assert asked.get("receiver_command") == command
