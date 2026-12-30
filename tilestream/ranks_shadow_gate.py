"""Offline proof that ``cloud_shadow_3d = 1`` splits across cards.

The 2-rank gate (:func:`tilestream.ranks_gate.integrate`) on the MYNN / RRTMG
rung with the slanted-path shadows on and the sun a few degrees above the
horizon over the domain's east, so the ray from a cell to the sun crosses the
seam far past any halo.  The ranked and the resident domain integrate the
same steps, with a disk restart at the midpoint, and the float32 state must
match resident words.

The control (``control="window_shadow"``) lets each rank's shadow read its
own window alone, which is what a split did before the ranks met
(:mod:`tilestream.cloud_shadow_gather`), and must differ from resident: the
proof shows the meeting is what makes the words match.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

#: The sun just up over the gate's domain (about 35 N, 97.5 W, 27 April 2011).
LOW_SUN = datetime(2011, 4, 27, 12, 0, tzinfo=timezone.utc)


def config():
    from tilestream.ranks_gate import config as gate_config
    return replace(gate_config(nx=96, ny=80, nz=20, rung="mynn"), cloud_shadow_3d=1)


def run(*, devices=None, grid=(1, 2), nsteps=12, control=None, start_time=LOW_SUN,
        directory=None):
    from tilestream.ranks_gate import integrate
    with TemporaryDirectory(prefix="rank-shadow-") as temp:
        out = Path(directory or temp)
        out.mkdir(parents=True, exist_ok=True)
        return integrate(config(), grid=grid, mode="threads", nsteps=nsteps,
                         devices=devices, control=control, start_time=start_time,
                         restart_path=None if control else out / "ranked-mid.npz")


if __name__ == "__main__":
    import sys
    run(control=(sys.argv[1] if len(sys.argv) > 1 else None), devices=[0])
