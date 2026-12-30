"""A repeated rounded target keeps its live forecast through logical seams."""
from datetime import timedelta

from test_downscale_carry_on import FRAME, START, THROUGH, chain


def test_stationary_chain_releases_only_at_the_actual_move(chain, monkeypatch, tmp_path):
    from gpuwm import moving_downscale as moving
    monkeypatch.setenv("GPUWM_FOLLOW_STILL", "1")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.setattr("gpuwm.core.regional_speed.fast_defaults_active", lambda: True)

    positions = [f"{START + timedelta(seconds=s):%Y-%m-%d_%H:%M:%S},40,{70 if s <= 2700 else 77}"
                 for s in range(0, THROUGH+1, FRAME)]
    chain.path.write_text("\n".join(["valid_time,lat,lon", *positions]) + "\n")
    drops = []
    monkeypatch.setattr(moving.card_release, "free_between_runs",
                        lambda: drops.append(len(chain.ran)))
    old = chain.piece

    def step(args):
        if hasattr(args, "_following_turn"):
            turn = args._following_turn
            turn.prepare = lambda path: setattr(turn, "state", None)
        result = old(args)
        turn = getattr(args, "_following_turn", None)
        if turn is not None and turn.keep:
            turn.state = object()
        return result

    monkeypatch.setattr("gpuwm.downscale.downscale_main", step)
    assert chain.call(tmp_path / "out") == 0
    assert chain.ran == [0, 1, 2, 3]
    assert drops == [3]


def test_checkpoint_replacement_forces_regular_restart(tmp_path):
    from gpuwm.moving_restart import _version
    from gpuwm.moving_resident import Turn
    from types import SimpleNamespace
    import os

    file = tmp_path / "checkpoint"
    file.write_bytes(b"first")
    turn = Turn(state=SimpleNamespace(version=_version(file)))
    assert turn.matches(file)
    stamp = file.stat().st_mtime_ns
    other = tmp_path / "replacement"
    other.write_bytes(b"other")
    os.utime(other, ns=(stamp, stamp))
    other.replace(file)
    assert not turn.matches(file)
    file.unlink()
    assert not turn.matches(file)


def test_only_contiguous_identical_parent_windows_are_eligible():
    from gpuwm.moving_resident import same_window
    from types import SimpleNamespace
    place = dict(child_i=9, child_j=12, span_i=21, span_j=21,
                 window_i=3, window_j=6, window_nx=33, window_ny=33)
    first = SimpleNamespace(index=0, end=10, frames=(0, 1), **place)
    later = dict(index=1, start=10, frames=(1, 2), **place)
    assert same_window(first, SimpleNamespace(**later))
    for key, value in [("index", 2), ("start", 11), ("frames", (2, 3)),
                       ("window_nx", 34), ("child_j", 13), ("window_i", 2)]:
        assert not same_window(first, SimpleNamespace(**{**later, key: value}))
    assert not same_window(first, None)


def test_strict_or_legacy_never_reserve_the_state(monkeypatch, tmp_path, chain):
    monkeypatch.setenv("GPUWM_FOLLOW_STILL", "1")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    rows = [f"{START + timedelta(seconds=s):%Y-%m-%d_%H:%M:%S},40,70"
            for s in range(0, THROUGH + 1, FRAME)]
    chain.path.write_text("\n".join(["valid_time,lat,lon", *rows]) + "\n")
    assert chain.call(tmp_path / "strict") == 0
    assert len(chain.ran) == 4
    assert all(not args._following_turn.keep and args._following_turn.state is None
               for args in chain.asked)


def test_storm_diagnostics_are_part_of_the_live_child():
    from gpuwm.moving_resident import supported
    from gpuwm.config import RunConfig

    cfg = RunConfig(nx=72, ny=72, nz=64, dx=333., dy=333., ztop=20000., dt=5./3.,
                    run_seconds=10., mp_physics=18, sf_surface_physics=3,
                    enable_severe_diagnostics=True)
    assert supported(cfg)


def test_fixed_position_offers_a_state_to_each_successor(chain, monkeypatch, tmp_path):
    import argparse
    from gpuwm import downscale, moving_downscale
    monkeypatch.setenv("GPUWM_FOLLOW_STILL", "1")

    monkeypatch.setattr("gpuwm.core.regional_speed.fast_defaults_active", lambda: True)
    calls = []
    old = chain.piece

    def piece(args):
        calls.append(args._following_turn.keep)
        return old(args)

    monkeypatch.setattr(downscale, "downscale_main", piece)
    parser = argparse.ArgumentParser()
    downscale.register_cli(parser.add_subparsers())
    args = parser.parse_args([
        "downscale", str(chain.parent), "--parent-restart", str(chain.parent / "fixed.npz"),
        "--follow", "fixed", "--point", "40,70", "--child-size", "90",
        "--follow-every", "900", "--out", str(tmp_path / "out")])
    assert moving_downscale.moving_downscale_main(args) == 0
    assert calls == [True, True, True, False]


def test_carry_does_not_read_checkpoint_and_refuses_other_config(tmp_path, monkeypatch):
    from dataclasses import replace
    from gpuwm.config import RunConfig
    from gpuwm.moving_resident import Turn

    cfg = RunConfig(nx=72, ny=72, nz=64, dx=333., dy=333., ztop=20000.,
                    dt=5./3., run_seconds=10., mp_physics=18, sf_surface_physics=3)
    path = tmp_path / "checkpoint"
    path.write_bytes(b"stat only")
    warm = dict(checkpoint=path, shift=(0, 0))
    turn = Turn(keep=True)
    from types import SimpleNamespace
    turn.save(None, None, None, cfg, START, 6, SimpleNamespace(elapsed_seconds=10),
              path, None, 10, None)
    current = START + timedelta(seconds=10)
    continued = turn.carry(warm, cfg, current, None)
    assert (continued.steps, continued.origin, continued.seconds) == (6, START, 10.)
    monkeypatch.setattr("gpuwm.card_release.free_between_runs", lambda: None)
    assert turn.carry(warm, replace(cfg, dt=1.0), current, None) is None
    assert turn.state is None


def test_different_terrain_forces_cold_initialization(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from gpuwm.config import RunConfig
    from gpuwm.moving_resident import Turn, _ground
    import numpy as np

    cfg = RunConfig(nx=72, ny=72, nz=64, dx=333., dy=333., ztop=20000.,
                    dt=5./3., run_seconds=10., mp_physics=18, sf_surface_physics=3)
    path = tmp_path / "checkpoint"
    path.write_bytes(b"stored")
    geo = SimpleNamespace(fields={"HGT_M": np.ones((4, 3))})
    initial = SimpleNamespace(fields={})
    turn = Turn(keep=True, geometry=_ground(geo, initial))
    turn.save(None, None, None, cfg, START, 6, SimpleNamespace(elapsed_seconds=10),
              path, None, 10, None)
    carry = SimpleNamespace(checkpoint=path)
    monkeypatch.setattr("gpuwm.card_release.free_between_runs", lambda: None)
    assert turn.accept(cfg, geo, initial, carry, True)
    geo.fields["HGT_M"][0, 1] += 1.
    assert not turn.accept(cfg, geo, initial, carry, True)
    assert turn.state is None


def test_still_is_opt_in(chain, monkeypatch, tmp_path):
    from gpuwm import moving_downscale as moving

    monkeypatch.setattr("gpuwm.core.regional_speed.fast_defaults_active", lambda: True)
    prices = []
    monkeypatch.setattr(moving.card_release, "free_between_runs",
                        lambda: prices.append(len(chain.ran)))
    rows = [f"{START + timedelta(seconds=s):%Y-%m-%d_%H:%M:%S},40,70"
            for s in range(0, THROUGH + 1, FRAME)]
    chain.path.write_text("\n".join(["valid_time,lat,lon", *rows]) + "\n")
    for value in (None, "0", "true"):
        if value is None:
            monkeypatch.delenv("GPUWM_FOLLOW_STILL", raising=False)
        else:
            monkeypatch.setenv("GPUWM_FOLLOW_STILL", value)
        prices.clear()
        assert chain.call(tmp_path / str(value)) == 0
        assert prices == [1, 2, 3]
        assert all(not hasattr(args, "_following_turn") for args in chain.asked)
