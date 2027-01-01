"""The parts of a live run, for a program that puts its own model together.

:class:`gpuwm.live.Session` is made of these.  They keep the engine's rules (who owns which array, when a table may be
written, what a moved nest needs) on this side, so that a program does not reach into the engine for them.
"""
from __future__ import annotations

import numpy as np

from gpuwm.core import constants  # noqa: F401  (the numbers the model computes with: G, RD, RCP, P0, T0, RVOVRD, ...)
from gpuwm.live.frames import Reader, Ticket

__all__ = ["Reader", "Ticket", "air_at_rest", "attach_physics", "balance", "balanced_heights", "build_tree",
           "constants", "consume_reflectivity", "edge_fields", "edge_sides", "keep_inside", "keep_parent_map", "mixing_reference",
           "nest_initializer", "nest_mover", "own_ground", "refresh_edges", "root_state", "run", "switches",
           "update_diagnostics"]


# -- a state and its ground
def switches(suite: str) -> dict:
    """The ``RunConfig`` options of a named physics suite, e.g. ``thompson-mp8-shinhong-mm5-noah-rrtmg-legacy-v1``."""
    from gpuwm.physics_compat import single_domain_runtime_switches
    return single_domain_runtime_switches(suite)


def air_at_rest(run, heights, *, z_m, theta_k, p_surf_pa, eta_levels=None):
    """``(coord, base)``: the model's levels, and dry air at rest on them over ``heights`` (metres, (ny, nx)).

    ``theta_k`` at the heights ``z_m`` above the sea is the column every place starts from, ``p_surf_pa`` its pressure at
    sea level.  Nests over ground of their own take the same column, so that both grids stand in the same air.
    """
    from gpuwm.core.grid import make_base_state, make_vertical_coord
    more = {} if eta_levels is None else {"eta_levels": np.asarray(eta_levels)}
    coord = make_vertical_coord(run.nz, hybrid_opt=run.hybrid_opt, etac=run.etac, **more)
    return coord, make_base_state(coord, lambda z: np.interp(z, z_m, theta_k), p_surf_pa, run.ztop,
                                  terrain_z=np.asarray(heights, np.float64))


def root_state(run, coord, base, theta=None):
    """An outer domain on the card in that air.  ``theta(x, z)`` adds to its temperature (K), every column in balance.

    ``x`` are the cell centres from the middle of the domain, ``z`` the layer centres above the sea, (nz, ny, nx).
    Vapour and wind are zero; write them, and :func:`balance` when vapour came in.
    """
    from gpuwm.core.state import init_at_rest, init_theta_perturbation
    if theta is None:
        return init_at_rest(run, coord, base, terrain_z=base.terrain_z)
    return init_theta_perturbation(run, coord, base, theta, terrain_z=base.terrain_z)


def own_ground(state, run, heights, air) -> None:
    """Give a nest that was interpolated from its parent the finer ground ``heights`` (metres, (ny, nx)) of its own.

    Towards its rim the ground goes over into the parent's.  ``air(heights)`` gives ``(coord, base)`` over it, see
    :func:`air_at_rest`.  Temperature, vapour and wind stay on their levels, every column is put in balance.
    """
    import cupy as cp
    from gpuwm.core.nest_interp import blend_terrain
    from gpuwm.ingest.nest_init import seed_rk_time_t_copies
    from gpuwm.ingest.relocation_init import clamp_interpolation_undershoot
    fine = cp.array(heights, dtype=state.ht.dtype)              # a copy: the rim is written into it
    blend_terrain(state.ht.copy(), fine, spec_bdy_width=run.spec_bdy_width, blend_width=5)
    # Blending leaves sea-level cells a hair below zero, which the base state refuses.
    state.load_base(*air(np.clip(cp.asnumpy(fine).astype(np.float64), 0.0, run.ztop - 1000.0)))
    balance(state, hypsometric_opt=run.hypsometric_opt)
    update_diagnostics(state, run)
    clamp_interpolation_undershoot(state)
    seed_rk_time_t_copies(state)


def nest_initializer(ground, *, note="ground of the calling program, one sample per nest cell"):
    """A nest's ``initializer`` for :func:`nest_mover` (and ``child_initializer`` for :func:`build_tree`).

    The nest is its parent interpolated, then ``ground(state, domain_config)`` puts it on its own ground, most often with
    :func:`own_ground`.  What the old nest and the new one both cover is stamped on it afterwards bit for bit.
    """
    from gpuwm.core.relocation_runner import STRIP_FILL_SOURCE
    from gpuwm.ingest.nest_init import parent_only_init
    last = {}

    def initialize(domain, parent_node, **options):
        made = parent_only_init(domain, parent_node, **options)
        ground(made.state, domain)
        last["run"] = domain.run
        return made

    def settle(*, source_state, target_state, plan):
        update_diagnostics(target_state, last["run"])
        return {"rederived": "update_diagnostics"}

    # Read by the relocation runner off the initializer it is given.
    initialize.static_provenance = str(note)
    initialize.strip_fill_source = STRIP_FILL_SOURCE
    initialize.donor_alignment_frame_width = 12
    initialize.post_transplant = settle
    return initialize


def update_diagnostics(state, run) -> None:
    """Pressure, density and the other fields that follow from the state, after a program wrote into it."""
    from gpuwm.core.diagnostics import update_diagnostics as update
    update(state, run.hypsometric_opt)


def attach_physics(state, run, *, start_time, latitude, longitude, **ground):
    """The physics of a domain over its ground.  ``ground``: the arguments of ``gpuwm.core.physics.initialize_physics``
    (``landmask``, ``xland``, ``ivgtyp``, ``isltyp``, ``tsk``, ``soil_temperature``, ``soil_moisture``, ...)."""
    from gpuwm.core.physics import initialize_physics
    return initialize_physics(state, run, radiation_start_time=start_time, radiation_latitude=latitude,
                              radiation_longitude=longitude, **ground)


def mixing_reference(state, run) -> None:
    """For ``prepare`` of :func:`nest_mover`: the air a moved nest's sideways mixing is measured against, its new base."""
    from gpuwm.core.physics_continuation import prime_coordinate_reference
    prime_coordinate_reference(state, run)


# -- the run
def run(model, *, progress=None, history=None, nest_mover=None) -> None:
    """Run a tree of :func:`build_tree` to its end, on the calling thread.

    ``progress(...)`` is called after every outer step as ``execute_experiment``'s ``progress_callback``; an exception out
    of it ends the run.  Without ``history(model, node, ticks)`` nothing is written.  Every outer step the state is checked;
    one that has gone bad ends the run with the engine's error.
    """
    from gpuwm.core.model import execute_experiment
    execute_experiment(model, history_handler=history or (lambda _, node, ticks: consume_reflectivity(node, ticks)),
                       progress_callback=progress, relocation_runner=nest_mover, validate_state=True,
                       experiment=model._experiment)


def keep_inside(total_mib) -> int:
    """From here on the whole process stays inside ``total_mib`` MiB of the card.  After the build, before the first step."""
    from gpuwm.core import card_room
    return card_room.keep_inside(total_mib)


# -- the pieces of a tree


def build_tree(experiment, root_state, *, prepare, grids=None, child_initializer=None):
    """The model tree of ``experiment`` around ``root_state``, for ``gpuwm.core.model.execute_experiment``.

    ``prepare(state, domain_config, grid, start_time)`` is called for every domain, the root first; it fills the state's
    diagnostics and attaches its physics (``gpuwm.core.physics.initialize_physics``).  ``child_initializer(domain_config,
    parent_node)`` makes a nest's state from its parent; left out, the nest is the parent interpolated.
    """
    from gpuwm.ingest.nest_init import parent_only_init
    from gpuwm.live._tree import assemble_idealized_tree
    model = assemble_idealized_tree(experiment, root_state, grids=grids, domain_preparer=prepare,
                                    child_initializer=child_initializer or parent_only_init)
    model._experiment = experiment                              # run() hands it to the engine
    return model


def keep_parent_map(parent_state, child_state) -> None:
    """A nest in a flat world without the earth's turning is one too: its map factors are 1 and its Coriolis terms 0."""
    from gpuwm.live._tree import _preserve_parent_map_policy
    _preserve_parent_map_policy(parent_state, child_state)


def consume_reflectivity(node, ticks: int) -> None:
    """For a ``history_handler`` that writes no file: take the reflectivity the step left for it, as the run expects."""
    from gpuwm.live._tree import consume_history_reflectivity
    consume_history_reflectivity(node, ticks)


def balanced_heights(th_total, base, coord):
    """Geopotential (nz + 1, ny, nx) that holds a column of ``th_total`` up over the base state's terrain, float64."""
    from gpuwm.core.state import _rebalance_hydrostatic_terrain
    return _rebalance_hydrostatic_terrain(np.asarray(th_total, np.float64), base, coord)


def balance(state, *, hypsometric_opt=1) -> None:
    """Set the geopotential of a state on the card so that every column of it is in balance as it is.

    Temperature, vapour, wind and mass stay.  Diagnostics are the caller's: ``update_diagnostics`` afterwards.
    """
    from gpuwm.live import air
    air.balance(state, hypsometric_opt=hypsometric_opt)


class _Prepared:
    """What the relocation runner calls around a move: the caller's ``prepare``, and its two optional seams."""

    def __init__(self, prepare):
        self.prepare = prepare
        for name in ("capture_outgoing", "after_move"):
            if callable(getattr(prepare, name, None)):
                setattr(self, name, getattr(prepare, name))

    def __call__(self, initialized, domain_config, parent_node):
        keep_parent_map(parent_node.state, initialized.state)
        self.prepare(initialized.state, domain_config, initialized.grid, parent_node)

    @property
    def last_receipt(self):
        return getattr(self.prepare, "last_receipt", None)


def nest_mover(model, *, where, every_s, prepare, initializer=None, deadband_cells=2, grid_id=2):
    """A ``relocation_runner`` for ``execute_experiment`` that keeps a nest around a point.

    ``where()`` gives the point as (i, j) in cells of the parent, from the outer corner of its first cell, or None to stay.
    Every ``every_s`` model seconds the nest is centred on it when it stands more than ``deadband_cells`` parent cells off.
    ``prepare(state, domain_config, grid, parent_node)`` attaches the physics of the nest in its new place; if it has them,
    ``prepare.capture_outgoing(node)`` is called before the old nest goes and ``prepare.after_move(node)`` behind the move.
    ``initializer`` makes the nest's state (left out: the parent interpolated); the part of the old nest that the new one
    covers is stamped on it bit for bit.
    """
    from gpuwm.core.relocation_runner import RelocationRunner
    from gpuwm.experiment import RelocationConfig

    config = RelocationConfig(enabled=True, grid_id=int(grid_id))
    # The block takes a cadence only beside a follow source of its own; the source here is ``where``.
    object.__setattr__(config, "cadence_seconds", float(every_s))
    parent = model.node(int(grid_id)).parent.cfg.run

    def shift(parent_state, nest, t, refinement=None):
        at = where()
        if at is None:
            return None
        ratio, moves = int(nest.parent_grid_ratio), []
        for point, start, n, whole in ((at[0], nest.i_parent_start, nest.run.nx, parent.nx),
                                       (at[1], nest.j_parent_start, nest.run.ny, parent.ny)):
            wide = n / ratio
            rim = int(getattr(parent, "spec_bdy_width", 5)) + 2
            wanted = min(max(round(point - 0.5 * wide), rim), whole - int(np.ceil(wide)) - rim)
            moves.append(int(wanted) - (int(start) - 1))
        return tuple(moves) if max(map(abs, moves)) > deadband_cells else None

    return RelocationRunner(config=config, schedule=model.schedule, on_child_built=_Prepared(prepare), provider=shift,
                            staging="device", initializer=initializer,
                            static_provenance=getattr(initializer, "static_provenance", None))


def edge_fields(state) -> dict:
    """The fields of ``state`` in the form the open edges take them (coupled with the mass), arrays on the card."""
    from gpuwm.ingest.lateral_bc import _coupled_device_field_items
    return dict(_coupled_device_field_items(state))


def edge_sides(state, width, *, w=None) -> dict:
    """``{side: {field: array}}`` of ``state`` as :func:`refresh_edges` takes it: its outer ``width`` rows, outermost first.

    ``w``: for a run with ``relax_w`` the edges hold the vertical wind too; True takes the state's own, an array another.
    """
    from gpuwm.ingest.lateral_bc import extract_lateral_side
    fields = edge_fields(state)
    if w is not None and w is not False:
        mass = state.total_mu()
        fields["w"] = (state.c1f[:, None, None] * mass[None] + state.c2f[:, None, None]) * (state.w if w is True else w)
        if getattr(state, "has_msf", False):
            fields["w"] = fields["w"] / state.msft[None]
    return {side: extract_lateral_side(fields, side, width) for side in ("west", "east", "south", "north")}


def refresh_edges(state, first, second, *, start_s, end_s, width, spec_zone=1, relax_zone=None) -> None:
    """From ``start_s`` on (the state's own clock) the outer edges go from ``first`` to ``second``, reached at ``end_s``.

    Both are ``{side: {field: array}}`` as :func:`edge_sides` gives them (host arrays; arrays on the card are taken as
    they are).  The first call attaches the edges to
    the state, every later one writes the tables on the card in place; the state's clock is never touched.
    ``first=None`` goes on from what the edges are at ``start_s``.
    """
    from gpuwm.ingest.lateral_bc import (LateralBoundaries, attach_lateral_boundaries, build_lateral_interval_from_sides,
                                         refresh_lateral_edges)
    import cupy as cp
    first, second = ({side: {name: cp.asarray(a) for name, a in fields.items()} for side, fields in given.items()}
                     if given is not None else None for given in (first, second))
    if getattr(state, "_lateral_boundary_device", None) is None:
        host = {side: {name: cp.asnumpy(a) for name, a in fields.items()} for side, fields in (first or second).items()}
        interval = build_lateral_interval_from_sides(host, host, start_seconds=0.0, end_seconds=3600.0)
        clock = float(state.elapsed_seconds)
        try:
            attach_lateral_boundaries(state, LateralBoundaries(
                (interval,), int(width), int(spec_zone), int(relax_zone if relax_zone is not None else width - spec_zone)))
        finally:
            state.elapsed_seconds = clock
    refresh_lateral_edges(state, first, second, start_seconds=float(start_s), end_seconds=float(end_s))
