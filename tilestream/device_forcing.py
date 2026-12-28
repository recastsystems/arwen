"""Fill a reused computation window from the offline child's own FP32 slot."""

from __future__ import annotations


class DeviceForcing:
    """One gather stream and one buffer, for a standalone device store.

    The domain owns its original external forcing allocation even after it
    stops stepping. A prepared strip can be uploaded there once per interval.
    Each bind still refreshes the tile's usual contiguous arrays, so a graph
    or a previously prepared kernel sees exactly the same addresses.
    """

    def __init__(self, domain):
        self.domain = domain
        self.source = None

    def bind(self, tile, spec, stream):
        from gpuwm.ingest import lateral_bc

        domain = self.domain
        outer = getattr(domain, "_lateral_boundary_device", None)
        target = tile._lateral_boundary_device
        if (outer is None or not outer.streaming_external
                or outer.clock is None or outer.clock is not target.clock
                # The coefficient slot exists from attachment. The
                # evaluated interval may still be absent on a first bind.
                or outer.evaluated_packed is not None
                or target.evaluated_packed is not None
                or any(getattr(state, "_host_setup_state", False)
                       or getattr(state, "_moving_frame_velocity", None)
                       or getattr(state, "_dfi_boundary_start", None) is not None
                       or getattr(state, "_spectral_nudging_interval", None) is not None
                       for state in (domain, tile))):
            return

        # Gather precedes the tile's scalar reset. Only the shared clock
        # already names the current solve. The normal consumer rechecks the
        # interval identity and reloads if it has changed in the meantime.
        window, _ = lateral_bc._served_external_interval(tile, target)
        source, owned = window.ring_window
        if not source.ring_prepared:
            return
        # Keep a strong reference across binds. A streaming archive can
        # evict intervals and Python can reuse their object addresses.
        if self.source is not source or outer.active_host_interval_id != id(source):
            lateral_bc._reload_streaming_external_interval(domain, source)
            self.source = source

        src = outer.intervals[0].fields
        dst = target.intervals[0].fields
        if src.keys() != dst.keys() or dst.keys() != window.fields.keys():
            raise RuntimeError("streaming lateral interval field inventory changed")
        for name, field in dst.items():
            for side in ("west", "east", "south", "north"):
                incoming = getattr(src[name], side)
                outgoing = getattr(field, side)
                host = getattr(window.fields[name], side)
                if (host.value.shape != outgoing.value.shape
                        or host.tendency.shape != outgoing.tendency.shape
                        or host.time_law is not None):
                    raise RuntimeError(f"streaming lateral interval layout changed for {name}/{side}")
                for key in ("value", "tendency"):
                    _copy_side(getattr(incoming, key), getattr(outgoing, key),
                               side, side in owned, spec, stream)

        target.active_host_interval_id = id(window)
        target.external_reload_count += 1


def _copy_side(src, dst, side, owned, spec, stream):
    """FP32 [z,y,width] or [z,width,x]. Use the actual staggered extents."""
    from cupy.cuda import runtime

    if not owned:
        runtime.memsetAsync(dst.data.ptr, 0, dst.nbytes, stream.ptr)
        return

    if side in ("west", "east"):
        rows = dst.shape[0]
        offset = spec.cj0 * dst.strides[1]
    else:
        rows = dst.shape[0] * dst.shape[1]
        offset = spec.ci0 * dst.itemsize
    pitch = src.nbytes // rows
    width = dst.nbytes // rows
    if offset < 0 or offset + width > pitch:
        raise RuntimeError("boundary window exceeds its domain edge")
    runtime.memcpy2DAsync(dst.data.ptr, width, src.data.ptr + offset, pitch,
                          width, rows, runtime.memcpyDeviceToDevice, stream.ptr)
