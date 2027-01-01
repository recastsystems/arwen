"""The physics of a nest across its moves: where it still covers its ground it goes on, elsewhere the outer domain fills it."""
from __future__ import annotations

from gpuwm.live._model import GEOGRAPHY, RATIO, LiveModel, driver_fields, stamp


class CarriedPhysics:
    """``prepare`` for :func:`gpuwm.live.parts.nest_mover`.

    Without it a moved nest starts its soil, snow, rain sums and held radiation anew at every move.
    """

    def __init__(self, live: LiveModel, on_move=None):
        self.live, self.on_move = live, on_move
        self._old = None
        self.moves = 0

    def capture_outgoing(self, node):
        carriers = getattr(node.state.physics, "carriers", None)
        self._old = (self.live._place("inner", node.cfg), driver_fields(node.state), None if carriers is None else carriers.state())

    def __call__(self, state, domain, grid, parent_node):
        from gpuwm.core.diagnostics import update_diagnostics
        from gpuwm.core.physics_continuation import prime_coordinate_reference
        update_diagnostics(state, domain.run.hypsometric_opt)
        prime_coordinate_reference(state, domain.run)          # its state is new while the clock has run
        self.live.physics(state, domain, self.live.experiment.start_time)
        new = driver_fields(state)
        self._from_parent(new, parent_node, domain)
        place, fields, carriers = self._old
        stamp(new, (place, fields), self.live._place("inner", domain), skip=GEOGRAPHY)
        if carriers is not None:
            state.physics.carriers.restore(carriers)
        self._old = None

    def _from_parent(self, new, parent_node, domain):
        """The outer cell under each nest cell, where both are water or both are land."""
        import cupy as cp
        parent = driver_fields(parent_node.state)
        ny, nx = domain.run.ny, domain.run.nx
        j = (domain.j_parent_start - 1 + cp.arange(ny) // RATIO)[:, None]
        i = (domain.i_parent_start - 1 + cp.arange(nx) // RATIO)[None]
        same = (new["fields/xland"] > 1.5) == (parent["fields/xland"][j, i] > 1.5)
        for name, a in new.items():
            b = parent.get(name)
            if b is None or name.split("/")[-1] in GEOGRAPHY or a.shape[-2:] != (ny, nx) or a.shape[:-2] != b.shape[:-2]:
                continue
            a[...] = cp.where(same, b[..., j, i], a)

    def after_move(self, node):
        self.moves += 1
        if self.on_move is not None:
            self.on_move(node)
