"""Every file that a step in tiles runs through is one that a list is bound to, or is named here with its work."""
import pathlib
import sys
import threading

import pytest

pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

#: Files that a step passes and that decide neither what it reads nor what it writes.
SERVICES = {
    "gpuwm/backend/__init__.py", "gpuwm/hip_backend.py", "gpuwm/hip_runtime.py", "gpuwm/local_gpu.py",  # which card
    "gpuwm/data_assets.py", "gpuwm/ingest/cpu_backend.py", "gpuwm/ingest/host_arrays.py", "gpuwm/progress.py",  # tables, memory, messages
    "gpuwm/ingest/preparation_workers.py", "gpuwm/forecast_gpu.py", "gpuwm/grid_requirements.py", "gpuwm/loop_exits.py",
    "gpuwm/core/gpu_mem_watch.py", "gpuwm/core/launch_observer.py", "gpuwm/core/preflight.py", "tilestream/autoplan.py",
}
#: What compiles a kernel and keeps it.
COMPILING = ("gpuwm/kernel_", "gpuwm/nvrtc_", "gpuwm/fp32_source_cache.py", "gpuwm/certify/kernel_", "tests/")


@pytest.mark.parametrize("suite", ["midnight2", "midnight3"])
def test_the_files_of_a_step_in_tiles_are_all_known(suite, monkeypatch, tmp_path):
    from tilestream import driver, step_record, suite_gate

    monkeypatch.setenv(step_record.FOLDER_ENV, str(tmp_path))
    step_record.save(step_record.record(suite_gate.suite_config(suite)))
    ran, sweep = set(), driver.TiledRun.sweep

    def note(frame, event, arg):
        if event == "call":
            ran.add(frame.f_code.co_filename)

    def watched(self, *args, **kwargs):
        threading.setprofile(note)
        sys.setprofile(note)
        try:
            return sweep(self, *args, **kwargs)
        finally:
            sys.setprofile(None)
            threading.setprofile(None)

    monkeypatch.setattr(driver.TiledRun, "sweep", watched)
    out = suite_gate.run_forced(suite)
    assert out["equal"] and out["inventory"] == "RecordedInventory"
    root = pathlib.Path(step_record.__file__).parents[1]
    names = {pathlib.Path(f).relative_to(root).as_posix() for f in ran if pathlib.Path(f).is_relative_to(root)}
    assert "tilestream/driver.py" in names and "gpuwm/core/dycore.py" in names
    assert not sorted(n for n in names - set(step_record.step_files()) - SERVICES if not n.startswith(COMPILING))
