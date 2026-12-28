"""Take a host-store history at a sweep boundary, deriving rows on the writer."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np


def copy_rows(sources, destination):
    """Copy disjoint rows into the pre-touched buffer, in parallel.

    Never yield a partial inventory. NumPy releases the GIL on the large
    contiguous copies. The pool shutdown joins every copy even on a stop.
    """
    result = {}
    offset = 0
    for name, value in sources.items():
        if not isinstance(value, np.ndarray) or value.dtype.hasobject:
            return None
        end = offset + value.nbytes
        if end > destination.nbytes:
            return None
        result[name] = destination[offset:end].view(value.dtype).reshape(value.shape)
        offset = (end + 255) & ~255

    def copy(name):
        np.copyto(result[name], sources[name], casting="no")

    try:
        with ThreadPoolExecutor(4, thread_name_prefix="child-copy") as pool:
            list(pool.map(copy, sorted(result, key=lambda k: -result[k].nbytes)))
    except (MemoryError, OSError, RuntimeError) as exc:
        from gpuwm.io.child_history import _resource_refusal
        if not _resource_refusal(exc):
            raise
        return None
    return result


@dataclass(frozen=True)
class FrozenFrame:
    produced: tuple
    snapshot: object
    temperature: bool
    radar: object

    def __call__(self):
        fields = self.snapshot.fields(temperature_snapshot=self.temperature)
        if self.radar is not None:
            fields["REFL_10CM"] = self.radar
        return fields


def freeze_frame(stepper, cfg, refl, destination, selection=None):
    """An ordinary tile sweep writes the next generation in place.

    Build the same store-direct plan against the live solar switch. Capture
    only inputs to StoreFrame, with its own inventory, before resetting any
    maxima. The next sweep cannot change the worker's clock or rows. The
    owner waits for publication before reusing the destination.
    """
    from gpuwm.core.streaming import _solar_split_as
    from tilestream.output import StoreFrame, store_frame_plan

    store = stepper.store
    split = stepper._live_solar_split()
    with _solar_split_as(stepper.template, split):
        plan = store_frame_plan(stepper.template, store, cfg,
                                extra_available=store.keys())
    # The lightning reduction uses a GPU, and firebrand rows use live
    # driver clocks. Leave both on the regular synchronous assembly path.
    if ("LTG3_MAX" in plan.order
            or any(k.startswith(("FS_", "FMOIST_")) for k in plan.order)):
        return None
    drain = getattr(stepper._run, "drain", None)
    if drain is not None:
        drain()
    # Reuse the production StoreFrame's inventory and all of its normal
    # derivations. Its setup is immutable whole-domain geography.
    setup = stepper.output_setup()
    if plan.row:
        # A history extension can expose individual planes of a much
        # larger stack. Save only those views, with exactly the same
        # shapes, order and keys as StoreFrame._carrier would select.
        store = dict(store)
        origins = dict(plan.origin)
        for name, index in plan.row.items():
            key = "history/" + name
            store[key] = store[origins[name]][index]
            origins[name] = key
        plan = replace(plan, origin=origins, row={})
    inputs = StoreFrame(plan, store, setup, cfg)
    # Check completeness against the full production inventory above.
    # Then freeze only what this selection will actually read, including
    # all dependencies of derived outputs. Preserve the original order
    # for the dropped-name provenance in the history header.
    produced = plan.order
    if selection is not None:
        plan = replace(plan, order=selection.select(produced))
        inputs.plan = plan
    temperature = "scratch/wrf_history_t" in store
    keys = inputs.store_keys(temperature_snapshot=temperature)
    needed = {name: store[name] for name in keys}
    if refl is not None:
        needed["REFL_10CM"] = refl
    from gpuwm.io.child_history import _snapshot_host_fields
    frozen = _snapshot_host_fields(needed, workspace=destination)
    if frozen is None:
        return None
    radar = frozen.pop("REFL_10CM", None)
    frame = StoreFrame(plan, frozen, setup, cfg)

    return FrozenFrame(produced, frame, temperature, radar)
