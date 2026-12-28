"""Actual registration, stream ordering, reuse and a denied host pin."""
import sys

import numpy as np
import pytest
from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu, pytest.mark.skipif(
    sys.platform != "linux", reason="private Linux host registration")]


@pytest.mark.parametrize("refuse", [False, True])
def test_download_lives_until_its_own_writer_releases_it(monkeypatch, refuse):
    import cupy as cp
    from gpuwm.io.child_buffer import HostBuffer
    from gpuwm.io.checkpoint_staging import StagedSnapshot

    if cp.cuda.runtime.is_hip:
        pytest.skip("CUDA host registration")
    if refuse:
        def deny(*args):
            raise cp.cuda.runtime.CUDARuntimeError(2)
        monkeypatch.setattr(cp.cuda.runtime, "hostRegister", deny)
    monkeypatch.setenv("GPUWM_CHECKPOINT_PINNED", "1")
    buffer = HostBuffer.allocate(8 << 20, cp.cuda.Device().id)
    assert buffer.pinned == (not refuse)
    try:
        with cp.cuda.Stream(non_blocking=True):
            for n in (1, 7):
                a = cp.full((1024, 1024), n, dtype=cp.float32)
                stage = StagedSnapshot(reserved=buffer)
                hosts = stage.stage({"x": a}, None)
                a.fill(-1)
                stage.wait()
                assert np.shares_memory(hosts["x"], buffer.data)
                assert np.all(hosts["x"] == n)
                stage.release()
    finally:
        buffer.close()
