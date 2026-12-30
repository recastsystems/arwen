"""Real WRF 4.6.1 SMS-3DTKE captures, all outputs at two real steps."""
from pathlib import Path
import json
import os
import subprocess
import sys
import pytest


def test_native_sms_3dtke_replay(tmp_path):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('device required for native replay')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('device required for native replay')
    root=Path(__file__).resolve().parents[1]
    env=dict(os.environ, GPUWM_WRF_EXACT='1')
    result=subprocess.run([sys.executable,str(root/'tools/km5_wrf461_capture/replay.py'),
        str(root/'tests/data/oracles/km5_wrf461_strict239'),
        '--json',str(tmp_path/'replay.json')],env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stdout+'\n'+result.stderr


@pytest.mark.parametrize("unit, equal", (("km5_wrf481", True), ("km5", False)))
def test_wrf_481_columns(tmp_path, unit, equal):
    """tests/data/oracles/km5_wrf481: tools/km5_wrf461_capture/columns.py with
    WRF v4.8.1's own nonlocal_flux and free_atmos_length (GNU 13.3, glibc
    2.39).  The kept unit misses what the release mended: the momentum terms
    of a column that no longer convects, the entrainment flux, and the length
    downward in a layer of constant theta."""
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("device required for native replay")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("device required for native replay")
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "tools/km5_wrf461_capture/replay.py"), str(root / "tests/data/oracles/km5_wrf481"),
         "--unit", unit, "--json", str(tmp_path / "replay.json")],
        env=dict(os.environ, GPUWM_WRF_EXACT="1"), capture_output=True, text=True)
    rows = json.loads((tmp_path / "replay.json").read_text())
    assert len(rows) == 8, result.stderr
    moved = {field for row in rows for field, info in row["fields"].items() if info["different"]}
    assert moved == (set() if equal else {"nlflux", "gamu", "gamv", "elmin"}), rows
