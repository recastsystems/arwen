"""MYNN 4.7.1 and 4.8.0 give a column the same words whatever ran on the card before or runs beside it.

THE BREAKAGE THIS PREVENTS: the highest level within 50 m of the ground had no value where the middle of the lowest layer
lies higher.  4.7.1 then gave a column a plume or took one from it by what else ran on the card (133 of 1500 calls beside a
second kernel), and 4.8.0 took the same 34 of 7680 columns wrong in every call.  WRF's loop takes 1 (4.7.1) or 2 (4.8.0)
levels there, so a start at 0 must give the words of the shipped text."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CALLS = 300


def measure(version):
    """One MYNN call of a mixed domain whose lowest layer is about 150 m thick: alone, from a start at 0, and beside a kernel."""
    import dataclasses
    import importlib
    import re
    import threading

    import cupy as cp
    from gpuwm.core.dycore import step
    from tilestream import step_record, suite_gate

    module = importlib.import_module("gpuwm.core.mynn480_gpu" if version == "wrf_480" else "gpuwm.core.mynn471_gpu")
    plain, text, caught = module.driver, module.source, []

    def driver(values, *, scratch=None, **options):
        caught.append(({k: v.copy(order="K") if isinstance(v, cp.ndarray) else v for k, v in values.items()}, options))
        return plain(values, scratch=scratch, **options)

    cfg = dataclasses.replace(suite_gate.suite_config("mynn-wrf471"), bl_mynn_version=version)
    state = step_record.mixed_state(cfg)
    module.driver = driver
    for _ in range(4):
        caught.clear()
        step(state, cfg)
    module.driver = plain
    values, options = caught[0]
    columns = values["dz"].shape[0]

    class Work(dict):
        def one(self, slot, shape):
            if slot not in self:
                self[slot] = cp.zeros(shape, cp.float32)
            return self[slot].reshape(shape)

    def call(work):
        return {k: v for k, v in plain(dict(values), scratch=work, **options).items() if isinstance(v, cp.ndarray)}

    def differ(got, want):
        out = cp.zeros(columns, bool)
        for name, w in want.items():
            a, b = (cp.ascontiguousarray(x) for x in (got[name], w))
            if w.dtype.itemsize == 4:
                a, b = a.view(cp.uint32), b.view(cp.uint32)
            out |= (a != b).reshape(columns, -1).any(1)
        return int(out.sum())

    work = Work()
    call(work)
    want = {k: v.copy() for k, v in call(work).items()}
    noise = cp.RawKernel(
        'extern "C" __global__ void noise(unsigned bits, unsigned *out) { volatile unsigned l[2048]; unsigned t = 0;\n'
        " for (int i = 0; i < 2048; i++) l[i] = bits + i;\n" + "".join(f" unsigned r{i} = l[{i}];\n" for i in range(180))
        + " for (int k = 0; k < 64; k++) {" + "".join(f" r{i} = r{i} * 3u + r{(i + 1) % 180};" for i in range(180)) + " }\n"
        + "".join(f" t += r{i};\n" for i in range(180)) + " if (t == 0x12345u) out[0] = l[t & 2047]; }", "noise")
    stop, launched = threading.Event(), [0]

    def beside():
        with cp.cuda.Stream(non_blocking=True) as stream:
            out = cp.zeros(4, cp.uint32)
            while not stop.is_set():
                for _ in range(8):
                    noise((512,), (128,), (cp.uint32(0xFFFFFFFF), out))
                    launched[0] += 1
                stream.synchronize()

    thread = threading.Thread(target=beside)
    thread.start()
    try:
        flicker = sum(differ(call(work), want) > 0 for _ in range(CALLS))
    finally:
        stop.set()
        thread.join()
    kept = module.image(values["dz"].shape[1], cp.cuda.Device().id, False)   # the recorded launches still run it: it stays loaded
    module.source = lambda nz: re.sub(r"integer overshoot, ic, k50( = 1)?;", "integer overshoot, ic, k50 = 0;", text(nz))
    module.image.cache_clear()
    start = Work()
    call(start)
    zero = differ(call(start), want)
    middle = 0.5 * values["dz"][:, 0]
    return dict(columns=columns, lowest_middle=[float(middle.min()), float(middle.max())], calls=CALLS,
                flicker=flicker, launched=launched[0],
                from_zero=zero, kept=len(kept))


@pytest.mark.gpu
@pytest.mark.parametrize("version", ("wrf_471", "wrf_480"))
def test_a_column_does_not_depend_on_what_else_runs(version, tmp_path):
    from conftest import HAS_GPU
    if not HAS_GPU:
        pytest.skip("no CUDA GPU / cupy")
    # as a plain run: that text, and the shipped image of it
    env = dict(os.environ, GPUWM_NUMERICS="fast", GPUWM_WRF_EXACT="0", GPUWM_FAST_DEFAULTS="1",
               PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    run = subprocess.run([sys.executable, __file__, version], capture_output=True, text=True, env=env, cwd=tmp_path, timeout=900)
    assert run.returncode == 0, run.stderr[-3000:]
    got = json.loads(run.stdout.splitlines()[-1])
    print(got)
    assert got["lowest_middle"][0] > 50.0 and got["launched"] > CALLS, "the case does not reach what it tests"
    assert got["flicker"] == 0, f"{got['flicker']} of {got['calls']} calls gave other words beside a second kernel"
    assert got["from_zero"] == 0, f"{got['from_zero']} of {got['columns']} columns took levels WRF's loop does not have"


if __name__ == "__main__":
    print(json.dumps(measure(sys.argv[1])))
