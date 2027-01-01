"""The pressure at the ground that a cyclone's sea-level pressure starts from: one plane, made on the card from the lowest
level of a state.

PSFC is the weight of the air column. On grids fine enough to hold a storm's updrafts that is not the pressure at the
ground, and the maps of those grids start from the lowest level's pressure; so does this, by the maps' own rule. It is made
from the state itself where the domain is whole, and from the store or the parts on each card where it is in tiles or
split, with the same arithmetic on the same words.

It stands here and reads the store and the parts from outside, not in the engine's folder or beside the driver of the
tiles: every file there is part of the word that says whether the shipped step records still fit (tilestream/step_record.py
``step_files``), and no step runs through this one.
"""
from __future__ import annotations

from functools import lru_cache

#: What is read: the lowest level of the first three, the two lowest faces of the last.
LOWEST = ("p", "thp", "qv", "php")


@lru_cache(maxsize=1)
def _foot():
    """rw-mpas ``mslp::ground_pressure_pa`` as one kernel that writes one plane."""
    import cupy as cp
    from gpuwm.core.constants import RVOVRD

    @cp.fuse(kernel_name="pressure_at_the_ground")
    def foot(p, thp, thb, vapour, moist, bottom, top, base, base_top, weight):
        theta = (thp + thb) / (1.0 + moist * RVOVRD * vapour)
        temperature = theta * (p * 1.0e-5) ** (2.0 / 7.0)
        up = 0.5 * ((top - bottom) + (base_top - base)) / 9.80665
        virtual = temperature * (1.0 + 0.608 * cp.maximum(vapour, 0.0))
        found = p * cp.exp(9.80665 * up / (287.04 * (virtual + 0.00325 * up)))
        usable = (p > 1.0e4) & (temperature > 100.0) & (up >= 0.0) & (up <= 500.0)
        return cp.where(usable, found, weight)
    return foot


def _brought_down(read, moist, weight):
    """The lowest level's pressure at the ground, ``weight`` where that level cannot stand for it. ``read(name)`` is a
    field of the state, on the card or in host memory; only its lowest one or two planes come to the card."""
    import cupy as cp

    def level(name, k=0):
        field = read(name)
        return None if field is None else cp.asarray(field[k])
    vapour = level("qv")
    vapour = cp.zeros((), cp.float32) if vapour is None else vapour
    return _foot()(level("p"), level("thp"), level("thb"), vapour, cp.float32(bool(moist)), level("php"), level("php", 1),
                   level("phb"), level("phb", 1), weight)


def _of_a_state(state):
    return _brought_down(lambda name: getattr(state, name, None), getattr(state, "use_theta_m", 0), state.physics.fields["psfc"])


def _of_the_parts(run):
    """The plane of a domain split over cards, each part made on the card it lies on and put together on the current one.

    ``None`` where the parts are not the authority (a consumer holds the store, or no step was made since it was whole) or
    not all here ([devices] hosts): the store is read then."""
    import cupy as cp
    if run._exposed or not run._ahead or run.hosts:
        return None
    whole = cp.empty((run.ny, run.nx), cp.float32)
    for rank, device in enumerate(run.devices):
        spec, stream = run.specs[rank], run.compute_streams[rank]
        with cp.cuda.Device(device), stream:
            own = (slice(spec.halo_south, spec.halo_south + spec.interior_ny),
                   slice(spec.halo_left, spec.halo_left + spec.interior_nx))
            part = cp.ascontiguousarray(_of_a_state(run.tiles[rank])[own])
            stream.synchronize()
        whole[spec.j0:spec.j1, spec.i0:spec.i1] = cp.asarray(part)
    return whole


def _of_the_store(planes):
    """The plane of a domain in tiles, from its store, which is complete behind every step the products follow."""
    from gpuwm.core.streaming import domain_field
    run, state = planes._stream.tiled_run, planes._state
    if getattr(run, "ranked", False):
        plane = _of_the_parts(run)
        if plane is not None:
            return plane
        present = set(run.store_keys())
        run.download([key for key in ("state/" + name for name in LOWEST) if key in present])
        run.wait_downloads(run.pending_downloads())

    def read(name):
        return planes._store.get("state/" + name) if name in LOWEST else domain_field(state, name, setup=True)
    return _brought_down(read, getattr(state, "use_theta_m", 0), planes.physics.fields["psfc"])


def ground_pressure(state, dx):
    """The pressure at the ground (Pa) on a grid of ``dx`` metres.

    PSFC itself, the same array, on the grids whose maps start there; on finer ones the lowest level's pressure, brought
    down to the ground with that level's own temperature and vapour. ``state``: a whole domain, or the view
    :func:`gpuwm.core.ground_planes.ground_of` gives of one in tiles or over cards: the same words.
    """
    from gpuwm.core.ground_planes import StorePlanes
    from gpuwm.ensemble.severe import starts_from_lowest_level
    if not starts_from_lowest_level(dx):
        return state.physics.fields["psfc"]
    return _of_the_store(state) if isinstance(state, StorePlanes) else _of_a_state(state)
