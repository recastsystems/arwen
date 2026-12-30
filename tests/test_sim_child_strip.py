"""Exercise parent strip storage with identical host frames under both CLIs."""
from datetime import datetime
from fractions import Fraction
import json
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import cli, parent_strip
from gpuwm.config import RunConfig
from gpuwm.io.restart import _HEADER_KEY


def _capture(args, *, stop=4, success=True):
    cfg = RunConfig(nx=32, ny=28, nz=3, dx=3000., dy=3000., ztop=15000.,
                    dt=12., run_seconds=48., mp_physics=8)
    clock = SimpleNamespace(start_time=datetime(2026, 1, 1), dt_exact=lambda _: Fraction(12))
    first = 2 if args.restart else 0
    model = SimpleNamespace(
        schedule=SimpleNamespace(clock=clock), _resumed=bool(args.restart),
        _last_checkpoint=args.restart, root=SimpleNamespace(
            cfg=SimpleNamespace(grid_id=1, run=cfg), grid=SimpleNamespace(latlon_mass=None),
            clock=SimpleNamespace(step_count=first)))
    with parent_strip.strip_scope(args):
        strips = parent_strip.tree_strips(model, args.outdir, adaptive=None)
        writer, = strips.writers.values()
        for step in range(first, stop + 1):
            if step < writer.next_step:
                continue
            fields = {}
            for field, stagger, levels, _ in writer.layout:
                shape = (levels, cfg.ny + (stagger == "y"), cfg.nx + (stagger == "x"))
                fields[field] = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + step
            writer.capture(fields, step)
            if step == 2:
                header = {"parent_strips": strips.checkpoint(), "step_num": 12, "step_den": 1}
                np.savez(args.outdir / "checkpoint.npz", **{
                    _HEADER_KEY: np.frombuffer(json.dumps(header).encode(), dtype=np.uint8)})
        strips.close(success)
        return writer.path


@pytest.mark.parametrize("sealed", [False, True])
def test_sim_child_strip_matches_wrfinput_across_restart(tmp_path, monkeypatch, sealed):
    monkeypatch.delenv(parent_strip._ENV, raising=False)
    parser = cli.build_parser()
    strip = ["--child-strip", "6,6,30,30,3", "--strip-steps", "1", "--strip-child-dt", "4"]
    sim = ["sim", "prepared", "--experiment-config", "experiment.toml", *strip]
    reference = _capture(parser.parse_args(
        ["run", "--wrfinput", "input", *strip, "--outdir", str(tmp_path / "run")]))
    whole = _capture(parser.parse_args([*sim, "--outdir", str(tmp_path / "sim")]))
    assert whole.read_bytes() == reference.read_bytes()
    # A record written past the checkpoint must not be copied into the new run.
    original = _capture(parser.parse_args(
        [*sim, "--outdir", str(tmp_path / "previous")]), stop=3, success=sealed)
    # Damage the record *past* the checkpoint so an attempted full replay fails.
    before = bytearray(original.read_bytes())
    before[parent_strip._header(original)["index"][-1][1]] ^= 1
    original.write_bytes(before)
    resume = [*sim, "--restart", str(tmp_path / "previous" / "checkpoint.npz")]
    output = _capture(parser.parse_args([*resume, "--outdir", str(tmp_path / "new")]))
    assert output.read_bytes() == reference.read_bytes()
    assert original.read_bytes() == before

    with pytest.raises(ValueError, match="width mismatch"):
        _capture(parser.parse_args([
            *(arg + ",6" if arg == "6,6,30,30,3" else arg for arg in resume),
            "--outdir", str(tmp_path / "wrong-width")]))
    # A matching name alone cannot certify the source records.
    position = parent_strip._header(original)["index"][0][1]
    damaged = bytearray(before)
    damaged[position] ^= 1
    original.write_bytes(damaged)
    with pytest.raises(ValueError, match="corrupt parent strip record"):
        _capture(parser.parse_args([*resume, "--outdir", str(tmp_path / "bad")]))
    assert not list((tmp_path / "bad").rglob("*.gstrip"))
