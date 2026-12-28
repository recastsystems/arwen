#!/usr/bin/env python3
"""The largest domain ``gpuwm domain --tiles auto`` gives a card and a system memory, for docs/public/TILES.md.

The numbers are the planner's, for a computer described on the command line: no card is asked, and nothing runs.

    python tools/tile_sizes.py                              # the page's table
    python tools/tile_sizes.py --card 16 --memory 64 --system wsl2
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CARDS, MEMORIES, SYSTEMS = (12, 16, 24, 32), (32, 64, 128), ("wsl2", "linux")
#: What is free on a computer that does nothing else, in GB of the memory sold with it.
USED_BY_THE_SYSTEM = 6
#: The page's configuration: the default 3 km suite, 49 levels, 6 h, GFS (HRRR's own grid would end the search first).
PLACE = ("--point", "41.5,-94", "--source", "gfs", "--cycle", "2024-05-21T18", "--hours", "6", "--root-dx", "3")

DESCRIBED = """
import sys
total, free, half = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "wsl2"
from tilestream import autoplan, host_limit, hoststore
from gpuwm.core import preflight, streaming
from gpuwm.ingest import host_decode_window
host_limit.half_wall_system = lambda: half
host_limit._own_bytes = lambda: 0
hoststore.host_memory = lambda: {"total": total, "available": free, "free": free}
streaming._host_total_bytes = autoplan._host_memtotal = lambda: total
autoplan._cgroup_memory_limit = lambda: None
preflight.host_available_bytes = host_decode_window.available_host_bytes = lambda: free
from gpuwm.cli import main
sys.exit(main(["domain", *sys.argv[4:]]))
"""


def largest(card: int, memory: int, system: str) -> tuple[int, int]:
    """Cells of the largest domain, west-east and south-north."""
    # a variable that names a program of this tree stays; every other choice of the caller's shell goes
    env = {key: value for key, value in os.environ.items() if not key.startswith(("GPUWM_", "ARWEN_")) or os.path.isfile(value)}
    env.update(GPUWM_NO_LOCAL_GPU="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT))
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "sizes.toml"
        done = subprocess.run(
            [sys.executable, "-c", DESCRIBED, str(memory << 30), str((memory - USED_BY_THE_SYSTEM) << 30), system, *PLACE,
             "--card", f"{card}gb", "--tiles", "auto", "--out", str(out)],
            env=env, cwd=folder, capture_output=True, text=True, timeout=1800)
        if done.returncode:
            raise RuntimeError(done.stdout[-1500:] + done.stderr[-1500:])
        text = out.read_text(encoding="utf-8")
    return tuple(int(re.search(rf"^{key} = (\d+)$", text, re.M).group(1)) for key in ("nx", "ny"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--card", type=int, nargs="+", default=CARDS)
    parser.add_argument("--memory", type=int, nargs="+", default=MEMORIES)
    parser.add_argument("--system", choices=SYSTEMS, nargs="+", default=SYSTEMS)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args(argv)
    asked = [(memory, system, card) for memory in args.memory for system in args.system for card in args.card]
    with ThreadPoolExecutor(args.jobs) as pool:
        sizes = dict(zip(asked, pool.map(lambda key: largest(key[2], key[0], key[1]), asked)))
    print("| System memory | System | " + " | ".join(f"{card} GB card" for card in args.card) + " |")
    print("|---:|---|" + "---:|" * len(args.card))
    for memory in args.memory:
        for system in args.system:
            row = " | ".join("{} x {}".format(*sizes[memory, system, card]) for card in args.card)
            print(f"| {memory} GB | {'Windows, WSL2' if system == 'wsl2' else 'Linux'} | {row} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
