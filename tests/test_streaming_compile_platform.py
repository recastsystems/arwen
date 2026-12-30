"""The tile planner must bind the compiler on the device it is pricing."""
from types import SimpleNamespace
import sys
import pytest

from tilestream.autoplan import Machine
from gpuwm.core import preflight


@pytest.mark.parametrize("hip", [False, True])
@pytest.mark.parametrize("fingerprint", [("120", "13.4.92"), ("120", "13.3.33"), None])
def test_machine_detect_carries_compile_platform_inside_selected_device(monkeypatch, fingerprint, hip):
    active = []

    def detect():
        assert not hip
        assert active == [2]
        return fingerprint

    class Device:
        def __init__(self, device):
            self.device = device

        def __enter__(self):
            active.append(self.device)
            return self

        def __exit__(self, *exc):
            active.pop()

    runtime = SimpleNamespace(
        is_hip=hip, memGetInfo=lambda: (15 << 30, 16 << 30),
        deviceGetLimit=lambda limit: 1024,
        getDeviceProperties=lambda device: {
            "name": b"device", "multiProcessorCount": 70,
            "maxThreadsPerMultiProcessor": 1536})
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(Device=Device, runtime=runtime)))
    monkeypatch.setattr(preflight, "read_compile_platform", detect)
    machine = Machine.detect(host_bytes=62 << 30, device=2, use_free_vram=False)
    assert machine.device_profile.compile_platform == (None if hip else fingerprint)
    assert machine.probe_device == 2
    assert not active
