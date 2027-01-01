"""A computer without CuPy prices a run in tiles as a computer with it does.

THE BREAKAGE (3.1.4): the question whether the radiation shares its columns between tiles imported CuPy, so on an
installation without it ``gpuwm check --tiles auto`` stopped with "this command needs cupy" instead of sizing the run."""
import os
import subprocess
import sys
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "configs/conus3km.toml"

ASKED = """
import sys
if sys.argv.pop(1) == "without": sys.modules["cupy"] = None
from gpuwm import cli
sys.exit(cli.main(sys.argv[1:]))
"""


def test_the_check_prices_the_same_tiles_with_and_without_cupy():
    said = []
    for cupy in ("with", "without"):
        done = subprocess.run([sys.executable, "-c", ASKED, cupy, "check", str(CONFIG), "--tiles", "auto", "--free-gib", "9", "--vram-gib", "10"],
                              capture_output=True, text=True, timeout=300,
                              env={**os.environ, "GPUWM_NO_LOCAL_GPU": "1", "CUDA_VISIBLE_DEVICES": ""})
        said.append([line for line in done.stdout.splitlines()
                     if line.startswith(("Forecast execution:", "BINDING PHASE:", "GPU fit estimate:"))])
    assert said[0][0].startswith("Forecast execution: streamed") and len(said[0]) == 3
    assert said[0] == said[1]
