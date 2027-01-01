"""A compile worker does not run the script of the program that opened the pool."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = '''
import os
print("script", flush=True)
from gpuwm import kernel_plan
pool = kernel_plan.compiler_pool(1)
print("worker", pool.submit(os.getpid).result(60) != os.getpid(), flush=True)
import sys
main = sys.modules["__main__"]
print("kept", main.__file__ == {kept!r}, flush=True)
'''


@pytest.mark.parametrize("how", ("file", "module"))
def test_a_program_without_a_main_guard_runs_once(tmp_path, how):
    path = tmp_path / "game_weather.py"
    path.write_text(SCRIPT.format(kept=str(path)))
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1",
                       PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parents[1]), str(tmp_path)]))
    command = [str(path)] if how == "file" else ["-m", "game_weather"]
    done = subprocess.run([sys.executable, *command], env=environment, capture_output=True, text=True, timeout=120)
    assert done.stdout.split("\n") == ["script", "worker True", "kept True", ""], done.stdout + done.stderr[-2000:]
