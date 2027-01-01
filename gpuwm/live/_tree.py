"""A model tree put together by hand from states that exist already.

The idealized nest cases of ``gpuwm.verify`` and the live session build their models here; :mod:`gpuwm.live.parts` is the
public door to it.
"""
from __future__ import annotations

from types import MappingProxyType

import numpy as np

from gpuwm.core.clock import build_schedule, resolve_clock
from gpuwm.core.model import DomainNode, ExperimentState, ModelRuntimeStatus
from gpuwm.core.nest import NestCoupler
from gpuwm.ingest.nest_init import parent_only_init
from gpuwm.static.lambert import grids_from_projection_config


def _preserve_parent_map_policy(parent_state, child_state) -> None:
    """Keep the frozen Cartesian WK82 map policy after parent-only init.

    ``parent_only_init`` normally installs the child's Lambert map fields,
    which is correct for a real-data parent.  The frozen WK82 builder is an
    f=0, unit-map idealized case; when its parent carries that identity policy,
    reproduce it on the child so the hodograph motion used for N2c placement
    remains the same case.  A projected parent is left untouched because the
    initializer has already installed its child's own projected fields.
    """
    if not hasattr(child_state, "set_map_coriolis"):
        return
    # The flags name the kernels a domain takes (GPUWM_FLAT_FAST sets them in a flat world too), not its map.
    if not (getattr(parent_state, "_flat_world", False) if getattr(parent_state, "_flat_runs_mapped", False)
            else not (getattr(parent_state, "has_msf", False) or getattr(parent_state, "rotational", False))):
        return
    child_state.set_map_coriolis(
        np.ones(child_state.msft.shape),
        np.ones(child_state.msfu.shape),
        np.ones(child_state.msfv.shape),
        np.zeros(child_state.f.shape), np.zeros(child_state.e.shape),
        sina=np.zeros(child_state.sina.shape),
        cosa=np.ones(child_state.cosa.shape))


def prepare_idealized_domain(state, dc, grid, start_time):
    """Apply the production post-initialization seams to one ideal domain.

    Production root and child preparation re-derive the EOS diagnostics
    before validation and attach a distinct per-domain physics driver when
    any configured scheme needs persistent state.  Idealized cases have no
    real-data surface products, so ``initialize_physics`` receives its
    documented neutral surface defaults; radiation, when configured, still
    receives the domain's own mass-grid coordinates and common start time.
    """
    from gpuwm.core.diagnostics import update_diagnostics
    from gpuwm.core.physics import (initialize_physics,
                                    physics_driver_required)

    cfg = dc.run
    update_diagnostics(state, cfg.hypsometric_opt)
    if not physics_driver_required(cfg):
        return None
    lat, lon = grid.latlon_mass()
    return initialize_physics(
        state, cfg, radiation_start_time=start_time,
        radiation_latitude=lat, radiation_longitude=lon)


#: ``mp_physics`` values whose microphysics call stages a scheme-native
#: REFL_10CM field.  Identical to ``gpuwm.runtime.REFL_10CM_MICROPHYSICS``
#: (held equal by tests/test_mp28_runtime_reachability.py) and named here
#: for the same reason: this handoff is what makes the ideal-nest cases
#: exercise production's consume-once contract, and a scheme that stages a
#: field this function does not consume raises at the NEXT history frame,
#: far from the omission.  28 belongs here because WRF's calc_refl10cm has
#: no aerosol-aware arm (module_mp_thompson.F:5710-5711, reached from the
#: single site :1458 gated on diagflag alone) and gpuwm's mp=28 adapter
#: stages the field through the same seam as mp=8.  16 belongs here for the
#: identical structural reason: ``wdm6`` reaches ``refl10cm_wdm6`` from the
#: single site module_mp_wdm6.F:291, gated on
#: ``diagflag .and. do_radar_ref == 1`` (:279-280), and gpuwm's mp=16
#: adapter stages the field through the same seam.  Omitting it here while
#: gpuwm/runtime.py admitted it is exactly the failure this comment warns
#: about -- the stage happens, the consume does not, and the raise lands at
#: the next history frame.
# Use the same metadata-owned consumer set as both forecast doors.
from gpuwm.core.physics_inventory import REFL_10CM_MICROPHYSICS  # noqa: E402


def consume_history_reflectivity(node, ticks: int) -> None:
    """Complete production's one-frame REFL handoff without writing a file.

    The due tick is THE DOMAIN'S, read off its own clock, exactly as
    ``gpuwm.runtime._submit_tree_history_frame`` reads it: a nest that
    activates later has its analysis frame due at the activation epoch,
    not at the experiment's 0, and consuming there takes a stash no step
    of that domain has produced (#205).  A node with no clock -- every
    hand-built CPU fixture -- starts with its experiment, which is the
    0 this defaults to.
    """
    from gpuwm.core.refl import domain_start_ticks_of, refl_10cm_stash_is_due

    if (not refl_10cm_stash_is_due(
                ticks, domain_start_ticks=domain_start_ticks_of(node))
            or node.cfg.run.mp_physics not in REFL_10CM_MICROPHYSICS):
        return
    if getattr(node.state, "physics", None) is None:
        raise RuntimeError(
            f"d{node.cfg.grid_id:02d} history has microphysics but no driver")
    from gpuwm.core.refl import consume_refl_10cm
    consume_refl_10cm(node.state)


def assemble_idealized_tree(exp, root_state, *, grids=None,
                            child_initializer=parent_only_init,
                            coupler_factory=NestCoupler,
                            domain_preparer=prepare_idealized_domain,
                            ) -> ExperimentState:
    """Hand-assemble the public Task-14 tree around real or mock states.

    Injectable initializer/coupler hooks keep the topology path CPU-testable;
    controller execution uses the defaults, hence real ``parent_only_init``
    and the production one-way coupler.
    """
    tick_clock = resolve_clock(exp)
    schedule = build_schedule(exp, tick_clock)
    clocks = tick_clock.clocks()
    grids = (grids_from_projection_config(exp) if grids is None else grids)
    if len(grids) != len(exp.domains):
        raise ValueError("grid inventory differs from experiment domains")

    root_dc = exp.root
    domain_preparer(root_state, root_dc, grids[0], exp.start_time)
    root = DomainNode(
        root_dc, grids[0], root_state, clocks[root_dc.grid_id],
        None, [], None)
    nodes = {root_dc.grid_id: root}
    for dc, grid in zip(exp.domains[1:], grids[1:]):
        parent = nodes[dc.parent_id]
        initialized = child_initializer(dc, parent)
        _preserve_parent_map_policy(parent.state, initialized.state)
        initialized_grid = getattr(initialized, "grid", grid)
        domain_preparer(
            initialized.state, dc, initialized_grid, exp.start_time)
        node = DomainNode(
            dc, initialized_grid, initialized.state, clocks[dc.grid_id],
            parent, [], None)
        node.coupler = coupler_factory(node)
        parent.children.append(node)
        node.state._nest_restart_classification = "REBUILT"
        nodes[dc.grid_id] = node

    model = ExperimentState(
        root, MappingProxyType(nodes), schedule, None,
        f"idealized:{exp.name}")
    model._runtime_status = ModelRuntimeStatus()
    model._resumed = False
    model._resume_committed_history_grid_ids = frozenset()
    model._scratch_arena = None
    # States are supplied to this hand-assembly path preconstructed, so it
    # cannot retroactively bind B-1 views without leaving their old blocks.
    model._dycore_state_workspace = None
    model._io_manager = None
    model._last_checkpoint = None
    return model
