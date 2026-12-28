"""One buffer follows several windows across a change of forcing interval."""

from types import SimpleNamespace
import numpy as np
import pytest


def _tables(*, nonlinear=False):
    from gpuwm.ingest import lateral_bc as lbc

    def interval(start):
        fields = {}
        for name in ("u", "v", "theta", "phi", "mu", "qv"):
            def side(along_y, offset):
                shape = (1 if name == "mu" else 4 + (name == "phi"),
                         (94 + (name == "v")) if along_y else 4,
                         4 if along_y else (112 + (name == "u")))
                raw = np.arange(np.prod(shape), dtype="f").reshape(shape) + offset + start
                raw[..., 0, 0] = -0.
                law = None
                if nonlinear and name == "theta":
                    law = lbc.RationalTimeLaw(np.ones_like(raw), np.zeros_like(raw))
                return lbc.SideBoundary(raw, -raw, law)

            fields[name] = lbc.FieldBoundary(
                side(True, 10), side(True, 20), side(False, 30), side(False, 40))
        return lbc.BoundaryInterval(start, start + 36, fields, ring_prepared=True)

    return lbc.LateralBoundaries((interval(0), interval(36)), 4, 1, 3)


@pytest.mark.gpu
@pytest.mark.parametrize("nonlinear", [False, True])
def test_device_forcing_matches_reload_across_tiles_and_clock_changes(nonlinear):
    import cupy as cp
    from gpuwm.core import streaming as st
    from gpuwm.ingest import lateral_bc as lbc
    from tilestream import spec

    class Buffer:
        def scratch(self, shape, slot):
            return cp.empty(shape, cp.float32)

    clock = SimpleNamespace(elapsed_seconds=0., dtbc_launch_fp32=np.float32(1.2))
    domain = Buffer()
    tables = _tables(nonlinear=nonlinear)
    windows = spec.plan_tiles(112, 94, 38, 47, 8, False, balance_edges=True)
    with cp.cuda.Stream(non_blocking=True) as stream:
        lbc.attach_streaming_lateral_boundaries(domain, tables)
        lbc.bind_lateral_boundary_clock(domain, clock)
        tile, reference = Buffer(), Buffer()
        by_tile = st.tile_boundary_tables(tables, windows)
        hook = st.make_tile_hook(by_tile, domain_state=domain, device_windows=True)
        ordinary = st.make_tile_hook(by_tile, domain_state=domain)
        # Revisit an earlier interval, as after restoring a saved clock.
        for clock.elapsed_seconds in (1., 36., 2.):
            for index, window in enumerate(windows):
                if hasattr(tile, "_lateral_boundary_device"):
                    tile._lateral_boundary_device.packed_forcing.fill(np.nan)
                for bind, buf in ((ordinary, reference), (hook, tile)):
                    bind(buf, window, index, stream)
                    slot = buf._lateral_boundary_device
                    iv, _ = lbc._served_external_interval(buf, slot)
                    if buf is tile and (index or clock.elapsed_seconds != 1.):
                        # A rational time law needs both coefficient
                        # arrays from the regular host-side loader.
                        expected_id = None if nonlinear else id(iv)
                        assert slot.active_host_interval_id == expected_id
                    lbc._resident_interval(buf, iv)
                actual = tile._lateral_boundary_device.packed_forcing
                expected = reference._lateral_boundary_device.packed_forcing
                assert bool(cp.all(actual.view("u4") == expected.view("u4")))
