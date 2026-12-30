"""One mapped Noah carrier verdict per standalone tile, ordered by the compute stream."""
from contextlib import contextmanager

import numpy as np


class TileSurfaceFlags:
    def __init__(self, xp, host, device, event):
        self.xp = xp
        self.host = host
        self.device = device
        self.event = event
        self.messages = []
        self.pending = False

    @classmethod
    def create(cls, count):
        import cupy as cp
        from gpuwm.core.optional_pinned import try_pinned

        owner = try_pinned(cp, 4 * count, "Could not pin surface flags. Checking synchronously.")
        if owner is None:
            return None
        host = np.frombuffer(owner, dtype=np.uint32, count=count)
        # Use the runtime's device mapping. Never assume host and device
        # addresses coincide or issue a D2H behind a bulk scatter.
        addr = cp.cuda.runtime.pointerGetAttributes(host.ctypes.data).devicePointer
        if not addr:
            return None
        memory = cp.cuda.UnownedMemory(addr, host.nbytes, owner, cp.cuda.Device().id)
        device = cp.ndarray(host.shape, dtype=cp.uint32,
                            memptr=cp.cuda.MemoryPointer(memory, 0))
        return cls(cp, host, device, cp.cuda.Event(disable_timing=True))

    @contextmanager
    def checking(self, tile, step):
        from gpuwm.core.radiation_carriers import _surface_ticket

        self.tile, self.step = tile, step
        token = _surface_ticket.set(self)
        try:
            yield
        finally:
            _surface_ticket.reset(token)
            # The host is already past the PBL validation in a healthy
            # Shin-Hong step. Wait on this word's event even on exception.
            # This check preceded every subsequent scheme in physical order.
            self.retire()

    def submit(self, fields):
        xp = self.xp
        if self.pending or fields is None:
            return False
        land, ice, glw, swdown = (fields.get(k) for k in ("xland", "xice", "glw", "swdown"))
        if any(not isinstance(a, xp.ndarray) or a.dtype != xp.float32 or a.shape != land.shape
               for a in (land, ice, glw, swdown)):
            return False
        consumes = ((land < 1.5) | (ice > 0.0)).any()
        bad_lw = xp.logical_not(xp.isfinite(glw).all()).astype(xp.uint32)
        bad_sw = xp.logical_not(xp.isfinite(swdown).all()).astype(xp.uint32)
        bits = bad_lw | (bad_sw << xp.uint32(1))
        out = self.device[self.tile:self.tile + 1].reshape(())
        xp.multiply(bits, consumes.astype(xp.uint32), out=out)
        self.event.record()
        self.pending = True
        return True

    def retire(self):
        if not self.pending:
            return
        from gpuwm.core.radiation_carriers import CarrierContractError

        self.event.synchronize()
        self.pending = False
        messages, self.messages = self.messages, []
        bits = int(self.host[self.tile])
        for index, message in enumerate(messages):
            if bits & (1 << index):
                error = CarrierContractError(message)
                error.failed_step = error.step = self.step
                error.failed_tile = error.tile = self.tile
                raise error from None
