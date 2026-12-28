"""Every kernel of radar_receiver.cu on the card against the same text compiled as C++."""
import numpy as np
import pytest

from gpuwm import radar_receiver as rr
from tests import _radar_receiver_host as host

cp = pytest.importorskip("cupy")
try:
    cp.cuda.Device().compute_capability
except Exception:  # noqa: BLE001 - no usable card
    pytest.skip("needs a CUDA card", allow_module_level=True)
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(host.compiler() is None, reason="needs a C++ compiler")]

#: Which arguments a kernel writes, and how far they may differ (relative; codes by one step in 1 of 500 gates).
OUTPUTS = {"intrinsic": (26, 27, 28), "horizon": (4,), "sample": (10, 11, 12), "propagate": (0,),
           "detect": (2, 3, 4, 5, 6, 7)}


def test_every_kernel_matches_its_cpp_form(tmp_path):
    from gpuwm.core.kernels import get_kernel
    rng = np.random.default_rng(11)
    shape = (30, 81, 101)
    field = lambda scale: (rng.random(shape) ** 6 * scale).astype("f4")
    species = {(0, 0): field(1e-3), (1, 0): field(6e-3), (1, 1): field(2e4), (2, 0): field(1e-3), (2, 1): field(1e6),
               (3, 0): field(3e-3), (4, 0): field(6e-3), (4, 1): field(3e3), (4, 2): field(2e-5), (5, 0): field(4e-3)}
    terrain = rng.random(shape[1:]) * 400.0
    plan = host.scene(tmp_path, species=species, terrain=terrain, reflectivity=rng.random(shape) * 90 - 35, wind=(25.0, -14.0),
                      cuts=[host.cut(0.5, gates=700, trip=400, sz2=True), host.cut(6.4, gates=300)])
    plain = host.build(tmp_path)
    seen = {}

    def both(name):
        card = get_kernel("radar_receiver", "radar_receiver_" + name)

        def run(grid, block, args):
            copies = [cp.asnumpy(a) if isinstance(a, cp.ndarray) else a for a in args]
            card(grid, block, args)
            plain(name)(grid, block, copies)
            for at in OUTPUTS[name]:
                if not isinstance(args[at], cp.ndarray):
                    continue
                a, b = cp.asnumpy(args[at]).astype("f8"), copies[at].astype("f8")
                if name == "detect":
                    # A noise-free tie at a rounding edge moves a code by one; a threshold tie drops the gate.
                    share = (a != b).mean()
                else:
                    # The scene is noise from cell to cell, so a gate in a weak cell beside a strong one feels
                    # the last bit of its position: judged against a hundredth of the largest value too.
                    scale = np.abs(b).max(axis=tuple(range(b.ndim - 1))) if name != "horizon" else np.abs(b).max()
                    off = np.abs(a - b) / np.maximum(np.maximum(np.abs(b), 1e-2 * scale), 1e-30)
                    share = (off > 1e-4).mean()
                    print(name, at, b.shape, "largest", off.max(), "at 99.9 %", np.quantile(off, 0.999))
                seen[name] = max(seen.get(name, 0.0), share)
        return run

    rr.scan_site(plan, kernel=both, cp=cp)
    assert set(seen) == set(host.KERNELS)
    print(seen)
    assert max(seen.values()) < 2e-3, seen
