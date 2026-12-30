"""The fire of a domain that starts a few rows at a time.

The state and the physics of such a domain never lie whole on the card. A fire's own grid is laid over the whole
domain: its terrain is interpolated across every row, its slopes and ignition lines are the domain's, and a checkpoint
names its fields by their sums. It is a few horizontal planes on a finer grid, so it is started whole, by the one
function that starts it on the card, from the terrain of the rows and the roughness length each of them had before its
land scheme began, as a fire on the card reads it, and moved into the domain's store. THE BREAKAGE: a fire had the whole of its domain on the card for the start, so a domain that runs in
tiles with room to spare could not begin.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from types import SimpleNamespace

import numpy as np

#: While the rows of a domain are built whose fire comes after them: the list their physics hands the fire's roughness
#: length on in, for the store to keep (gpuwm.ingest.prepared_store).
FIRE_COMES_LATER: ContextVar[list | None] = ContextVar("the fire comes after the rows", default=None)


def starts_after_the_rows(cfg) -> bool:
    """Whether the fire of this domain can be started once its rows are done.

    Smoke of the fire in the chemistry tables, and a fuel moisture fed by the air near the ground where no surface
    scheme runs, read the fire or the air during the physics' own start: such a domain starts whole.
    """
    return (int(getattr(cfg, "ifire", 0) or 0) == 2 and not getattr(cfg, "chem_sets", "")
            and not (getattr(cfg, "fmoist_run", False) and int(cfg.sf_sfclay_physics) == 0
                     and int(cfg.sf_surface_physics) == 0))


def fire_bytes(cfg) -> int:
    """What the whole fire grid takes on the card while it is started."""
    from gpuwm.core.preflight import fire_array_shapes

    return sum(4 * int(np.prod(shape)) for name, shape in fire_array_shapes(cfg).items() if name.startswith("fire/"))


def fires_after_rows(exp, grid_ids) -> dict:
    """``{grid_id: bytes}`` of the fires that are started whole beside domains started in rows."""
    return {int(domain.grid_id): fire_bytes(domain.run) for domain in exp.domains
            if int(domain.grid_id) in grid_ids and starts_after_the_rows(domain.run)}


@contextmanager
def fire_after_rows(cfg, grid=None):
    """The rows of ``cfg`` are built without their fire; yields what adds it to them, ``None`` for no fire.

    ``grid`` is the domain's, which a prepared fire file must be made for.
    """
    later = starts_after_the_rows(cfg)
    token = FIRE_COMES_LATER.set([] if later else None)
    try:
        yield partial(lay_fire, cfg, grid_spec=getattr(grid, "_rust_spec", None)) if later else None
    finally:
        FIRE_COMES_LATER.reset(token)


def lay_fire(cfg, fill, template, log, *, static=None, grid_spec=None, of_a_pass=None) -> None:
    """Start the fire of the domain ``cfg`` whole and put it into ``fill``, the store its rows were kept in.

    ``template`` is the state of the last rows; its driver gets a fire of its own size, as the buffer of a window
    does.  ``static`` is the fire input of a WRF file, ``grid_spec()`` the grid a prepared fire file is checked against.
    ``of_a_pass`` is the domain's configuration in a pass of the digital filter, whose ignitions count from its start.
    """
    import cupy as cp

    from gpuwm.config import piece_of
    from gpuwm.core.sfire_coupler import FireCoupler
    from gpuwm.io.restart import _fire_manifest
    from tilestream import hoststore
    from tilestream.gather import transfer_empty
    from tilestream.physics_inventory import carrier_scalars
    from tilestream.sfire import tile_static

    cfg = cfg if of_a_pass is None else of_a_pass
    if static is None and cfg.fire_static:
        from gpuwm.static.sfire import load_fire_static
        static = load_fire_static(cfg.fire_static, expected_grid_spec=grid_spec and grid_spec())
    driver = template.physics
    nz, ny, nx = int(cfg.nz), int(cfg.ny), int(cfg.nx)
    domain = SimpleNamespace(p=cp.empty((nz, ny, nx), dtype=cp.float32), elapsed_seconds=template.elapsed_seconds,
                             ht=cp.asarray(np.ascontiguousarray(fill.geography["setup/ht"])))
    whole = FireCoupler(domain, cfg, {"znt": cp.asarray(fill.fire_roughness)}, static)
    driver.fire = whole
    driver.call_counts["fire"] = 0
    fields = _fire_manifest(driver)
    size = sum(int(value.nbytes) for value in fields.values())
    budget = None if fill.budget_bytes is None else int(fill.budget_bytes) - fill.planned_bytes
    hoststore.check_allocatable(size, budget_bytes=budget, allow_pageable=True)
    for name, value in fields.items():
        value = cp.ascontiguousarray(value)
        host = transfer_empty(value.shape, value.dtype)
        host[...] = cp.asnumpy(value)
        fill.store[name] = host
        fill.seen.add(name)
    scalars = carrier_scalars(template)
    fill.scalars.update({name: scalars[name] for name in ("fire_clocks", "fire_header")})
    fill.scalars["call_counts"] = {**fill.scalars["call_counts"], "fire": 0}
    rows = piece_of(cfg, ny=int(template.p.shape[-2]))
    driver.fire = FireCoupler(template, rows, driver.fields, tile_static(whole, rows))
    del whole, domain, fields
    cp.get_default_memory_pool().free_all_blocks()
    log(f"    fire: {size / 2**30:.2f} GiB on its own grid of {ny * int(cfg.sr_y)} x {nx * int(cfg.sr_x)}, started whole")
