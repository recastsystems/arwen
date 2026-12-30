"""A wind farm whose domain comes up in parts: the windows of a domain in tiles, the row slabs of a store.

The turbines are placed once, on the whole domain (:class:`DomainFarm`). A part of the domain works the turbines on
its own columns, rim included, with the kernels of the whole run (:class:`FarmPart`): it takes their rows out of the
farm's tables in the farm's order and counts columns as its own fields do. What a turbine makes is kept once, by the
part that owns its column, in the domain's table; sums over a farm are taken from that table, in its order.

Wakes cross the rim: Jensen's and MAV's reach every turbine downwind, and a GAD disk touches columns whose hub lies
elsewhere. All three follow from the wind at the start of the step alone, so every part first gives the columns its
turbines stand on, and the hub winds and wakes of the whole farm are worked out once from those.

Where several cards stream the domain, each has the farm's tables (:meth:`DomainFarm.on_card`) and fills the rows of the
turbines and columns its own windows answer for. The cards exchange the columns under the turbines before the wakes, and
for a reader the first card's tables take the other cards' rows (:meth:`DomainFarm.join`).
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import copy

import cupy as cp
import numpy as np

#: The farm of the domain whose part is being initialized, and where that part lies (None: a window, placed later).
_WITHIN = ContextVar("gpuwm_wind_farm_domain", default=None)
#: Which of the cards that stream one domain its windows are being built on.
_CARD = ContextVar("gpuwm_wind_farm_card", default=0)

#: What each scheme keeps in the driver's fields, and so in a checkpoint: name there -> the farm's attribute.
_NATIVE = {"wind_mav_" + name: name for name in ("power", "tke_rate", "tke_increment", "hub", "turbine_power")}
PER_TURBINE = ("fields/wind_mav_hub", "fields/wind_mav_turbine_power")


def kept_fields(farm) -> dict:
    if farm.scheme == "fitch_legacy":
        return {"wind_legacy_" + name: name for name in ("tke_rate", "tke_increment")}
    if farm.scheme == "mav":
        return dict(_NATIVE)
    return dict(_NATIVE, wind_fitch_thrust="thrust") if hasattr(farm, "native_kernel") else {}


@contextmanager
def within(domain, place=None):
    token = _WITHIN.set(None if domain is None else (domain, place))
    try:
        yield
    finally:
        _WITHIN.reset(token)


@contextmanager
def building_on(card):
    """The windows built in here stand on the ``card``-th of several cards that stream one domain."""
    token = _CARD.set(int(card))
    try:
        yield
    finally:
        _CARD.reset(token)


def bound():
    held, card = _WITHIN.get(), _CARD.get()
    return held if held is None or not card else (held[0].on_card(card), held[1])


def _here(value, seen):
    """``value`` with its arrays on the card in use; an array held twice stays one."""
    if isinstance(value, cp.ndarray):
        if id(value) not in seen:
            with value.device:
                host = value.get()
            seen[id(value)] = cp.asarray(host)
        return seen[id(value)]
    if isinstance(value, dict):
        return {name: _here(each, seen) for name, each in value.items()}
    if type(value) in (tuple, list):
        return type(value)(_here(each, seen) for each in value)
    return value


class Place:
    """Where a part lies: its first column in the domain, its size, and the domain's rectangle it answers for."""

    def __init__(self, ci0, cj0, cnx, cny, i0, i1, j0, j1):
        self.ci0, self.cj0, self.cnx, self.cny = (int(v) for v in (ci0, cj0, cnx, cny))
        self.own = tuple(int(v) for v in (i0, i1, j0, j1))
        self.key = (self.ci0, self.cj0, self.cnx, self.cny, *self.own)

    @classmethod
    def window(cls, spec):
        return cls(spec.ci0, spec.cj0, spec.cnx, spec.cny, spec.i0, spec.i1, spec.j0, spec.j1)

    @classmethod
    def rows(cls, j0, rows, nx):
        return cls(0, j0, nx, rows, 0, nx, j0, j0 + rows)


class DomainFarm:
    """The farm on the whole domain: its tables, and what the parts make of each turbine."""

    def __init__(self, farm):
        self.farm = farm
        self.nz, self.ny, self.nx = farm.shape
        self.nt = farm.nt
        ptr, members = cp.asnumpy(farm.ptr), cp.asnumpy(farm.members)
        # Every (column, turbine) of the farm in the order the whole run sums them.
        self.pair_col = np.repeat(np.arange(ptr.size - 1, dtype=np.int64), np.diff(ptr))
        self.pair_id = members.astype(np.int64)
        self.col = cp.asnumpy(farm.col).astype(np.int64)
        self.active = np.unique(self.pair_col)
        self.tke = cp.zeros((self.nz, self.active.size), cp.float32)
        self.looks = farm.scheme in ("jensen", "gad", "mav")
        self.stands = self.col[(self.col >= 0) & (self.col < self.ny * self.nx)]
        self.centres = np.unique(self.stands)
        self.stepped = True         # the store has not yet seen what the parts made
        #: For a domain with a digital filter, whose physics starts again behind every pass: the same farm, untouched.
        self.anew = None
        self.failed = {}
        self.columns = {}
        self._cards = {}
        if self.looks:
            self.near = copy.copy(farm)
            where = np.searchsorted(self.centres, self.col)
            where[(self.col < 0) | (self.col >= self.ny * self.nx)] = -1
            self.near.nc = int(self.centres.size)
            self.near.shape = (self.nz, 1, self.near.nc)
            self.near.col = cp.asarray(where, dtype=cp.int32)
            if farm.scheme == "mav":
                self.near.metadata = (*farm.metadata[:5], self.near.col, *farm.metadata[6:])
                self.near.zm = cp.empty((self.nz, self.near.nc), cp.float32)
            else:
                self.near.zero = cp.zeros((self.nz, self.near.nc), cp.float32)

    def on_card(self, card):
        """The same farm for the windows of another card, which is in use now."""
        held = self._cards.get(card)
        if held is None:
            farm, seen = copy.copy(self.farm), {}
            vars(farm).pop("_in_parts", None)
            for name, value in vars(farm).items():
                setattr(farm, name, _here(value, seen))
            farm.get_kernels()
            if hasattr(farm, "cost"):
                farm.cost = type(farm.cost)()       # its marks belong to one card, and two threads would take each other's
            held = self._cards[card] = DomainFarm(farm)
            held.detection = getattr(self, "detection", None)
        return held

    def placed_in(self, place, columns, *, own=False):
        """``(which of the domain's columns lie in the part, their columns there)``."""
        row, column = np.divmod(columns, self.nx)
        x, y = (column - place.ci0) % self.nx, (row - place.cj0) % self.ny
        inside = (columns >= 0) & (columns < self.nx * self.ny) & (x < place.cnx) & (y < place.cny)
        if own:
            i0, i1, j0, j1 = place.own
            inside &= (column >= i0) & (column < i1) & (row >= j0) & (row < j1)
        return inside, y * place.cnx + x

    # -- the wind at the turbines, before the step -------------------------------------------------------------

    def looks_at(self, place) -> bool:
        return bool(self.placed_in(place, self.centres, own=True)[0].any())

    def look(self, place, atmosphere, fields, state):
        """The columns of the part's own turbines."""
        inside, there = self.placed_in(place, self.centres, own=True)
        if not inside.any():
            return
        here, there = cp.asarray(np.flatnonzero(inside)), cp.asarray(there[inside])
        wanted = {name: atmosphere[name] for name in ("u", "v", "z_interface")}
        if self.farm.scheme == "mav":
            wanted.update(dz=atmosphere["dz"], land=fields["xland"], co=state.cosa, si=state.sina)
        else:
            wanted.update(rho=atmosphere["rho"])
        for name, value in wanted.items():
            value = value.reshape(-1, place.cny * place.cnx)
            held = self.columns.get(name)
            if held is None:
                held = self.columns[name] = cp.zeros((value.shape[0], self.centres.size), cp.float32)
            held[:, here] = value[:, there]

    def answered_for(self, places, columns):
        """Which of ``columns`` lie in the rectangles ``places`` answer for."""
        here = np.zeros(columns.size, bool)
        for place in places:
            here |= self.placed_in(place, columns, own=True)[0]
        return np.flatnonzero(here)

    def columns_given(self, places):
        """The columns that the windows of this card have given, for the other cards."""
        here = self.answered_for(places, self.centres)
        at = cp.asarray(here)
        return here, {name: cp.asnumpy(held[:, at]) for name, held in self.columns.items()} if here.size else {}

    def take_columns(self, given):
        for here, parts in given:
            at = cp.asarray(here)
            for name, part in parts.items():
                held = self.columns.get(name)
                if held is None:
                    held = self.columns[name] = cp.zeros((part.shape[0], self.centres.size), cp.float32)
                held[:, at] = cp.asarray(part)

    def work_out(self, seconds):
        """Hub winds and wakes of the whole farm, from the columns every part has given."""
        near, held = self.near, self.columns
        if self.farm.scheme == "mav":
            near.dt = np.float32(seconds)
            near.wakes({name: held[name] for name in ("u", "v", "z_interface", "dz")}, held["land"][0],
                       held["co"][0], held["si"][0])
            return
        near.sample({name: held[name] for name in ("u", "v", "z_interface", "rho")}, {})
        if self.farm.scheme == "jensen":
            near.wakes()

    # -- what the parts made --------------------------------------------------------------------------------------

    def join(self, others):
        """Take over what the windows of other cards made: ``(their farm, their places)`` each."""
        for other, places in others:
            if not other.stepped:
                continue
            other.stepped, self.stepped = False, True
            turbines, columns = (self.answered_for(places, at) for at in (self.col, self.active))
            with other.tke.device:
                rows = {name: getattr(other.farm, name)[cp.asarray(turbines)].get() for name in ("hub", "turbine_power")
                        if hasattr(other.farm, name)}
                made = other.tke[:, cp.asarray(columns)].get()
                self.failed.update((key, int(value)) for key, value in other.failed.items())
            for name, value in rows.items():
                getattr(self.farm, name)[cp.asarray(turbines)] = cp.asarray(value)
            self.tke[:, cp.asarray(columns)] = cp.asarray(made)

    def rows(self) -> dict:
        """The farm's history rows as host arrays, but for those the store carries as fields."""
        out = {name: cp.asnumpy(value) for name, value in self.farm.turbine_rows().items()}
        plane = np.zeros(self.ny * self.nx, np.float32)
        source = np.zeros((self.nz, self.ny * self.nx), np.float32)
        made = cp.asnumpy(self.tke)
        source[:, self.active] = made
        if self.active.size:
            plane[self.active] = made.max(axis=0)
        out["WIND_TKE_SOURCE"] = source.reshape(self.nz, self.ny, self.nx)
        out["WIND_TKE_SOURCE_MAX"] = plane.reshape(self.ny, self.nx)
        return out

    def settle(self, store, rows):
        """Put what the parts have made since the last time into the store's per-turbine words and the rows."""
        if not self.stepped:
            return
        self.stepped = False
        for key in PER_TURBINE:
            if key in store:
                store[key][...] = cp.asnumpy(getattr(self.farm, _NATIVE[key.split("/", 1)[1]]))
        for name, value in self.rows().items():
            held = rows.get("wind/" + name)
            if held is None:
                rows["wind/" + name] = value
            else:
                held[...] = value

    def receipt(self):
        out = self.farm.receipt()
        if self.farm.scheme == "gad":
            out["gad_unconverged_cell_calls"] = int(sum(int(value) for value in self.failed.values()))
        others = [held.farm.cost.receipt() for held in self._cards.values() if hasattr(held.farm, "cost")]
        if others and out.get("cost"):
            out["cost_of_the_other_cards"] = others
        return dict(out, execution=str(out.get("execution", "resident")) + ", domain in parts")


def place_farm(cfg, grid, *, latitude=None, longitude=None, static=None):
    """The farm of a domain that is about to come up in row slabs, from its map alone; None where none stands."""
    if getattr(cfg, "wind_farm_scheme", "off") == "off":
        return None
    shape = (int(cfg.nz), int(cfg.ny), int(cfg.nx))
    if cfg.wind_farm_scheme == "fitch_legacy":
        from gpuwm.core.wind_legacy import LegacyFarm
        if static is None:
            latu, lonu = grid.latlon_u()
            static = dict(XLAT_U=latu, XLONG_U=lonu, XLAT_V=grid.latlon_v()[0])
        farm = LegacyFarm(cfg, shape, static=static, grids=False)
        detection = dict(requested="fitch_legacy", enabled=True, turbine_count=farm.nt, table_sha256=farm.table_sha256)
    else:
        from gpuwm.core.wind_farm import attach_wind_farm
        if latitude is None or longitude is None:
            latitude, longitude = grid.latlon_mass()
        farm, detection = attach_wind_farm(cfg, shape, latitude=latitude, longitude=longitude, projection=grid,
                                           grids=False)
    from gpuwm.wind_table import farm_line
    print(farm_line(cfg, detection), flush=True)
    if farm is None:
        return None
    domain = DomainFarm(farm)
    domain.detection = detection
    if getattr(cfg, "dfi_opt", 0):
        domain.anew = lambda: place_farm(cfg, grid, latitude=latitude, longitude=longitude, static=static)
    return domain


def domain_of(driver):
    """The domain's farm behind a driver of the whole domain or of a part of it; None without one."""
    farm = getattr(driver, "wind_farm", None)
    if farm is None or isinstance(farm, FarmPart):
        return None if farm is None else farm.domain
    held = getattr(farm, "_in_parts", None)
    if held is None:
        held = farm._in_parts = DomainFarm(farm)
        held.detection = getattr(driver, "wind_farm_detection", None)
    return held


class FarmPart:
    """The farm as one part of the domain sees it; stands where the whole farm stands on a driver."""

    def __init__(self, domain, state, place=None):
        self.domain, self.state = domain, state
        self.scheme = domain.farm.scheme
        self.shape = tuple(int(v) for v in state.p.shape)
        plane = self.shape[1:]
        self.grids = {name: cp.zeros(self.shape, cp.float32) for name in ("tke_rate", "tke_increment")
                      if name == "tke_rate" or name in kept_fields(domain.farm).values()}
        for name in ("power", "thrust"):
            if name in kept_fields(domain.farm).values():
                self.grids[name] = cp.zeros(plane, cp.float32)
        if self.scheme == "gad":
            self.grids.update({name: cp.zeros(self.shape, cp.float32) for name in ("du", "dv", "dw")},
                              failures=cp.zeros(self.shape, cp.int32))
        self.per_turbine = {name: cp.array(getattr(domain.farm, name)) for name in ("hub", "turbine_power")
                            if name in kept_fields(domain.farm).values()}
        self.views = {}
        self.view = None
        self.giving = False
        if place is not None:
            self.stand(place)

    def fields(self) -> dict:
        """What this part's driver carries for the farm, under the names of the whole run."""
        held = {**self.grids, **self.per_turbine}
        return {key: held[name] for key, name in kept_fields(self.domain.farm).items()}

    def stand(self, place):
        """The part is now this one."""
        held = self.views.get(place.key)
        if held is None:
            held = self.views[place.key] = self._see(place)
        self.view = held

    def _see(self, place):
        domain, farm = self.domain, self.domain.farm
        inside, there = domain.placed_in(place, domain.pair_col)
        there, turbine = there[inside], domain.pair_id[inside]
        order = np.argsort(there, kind="stable")
        there, turbine = there[order], turbine[order]
        ids = np.unique(turbine)                      # the farm's order
        view = copy.copy(farm)
        view.place, view.ids, view.nt = place, ids, int(ids.size)
        view.shape, view.nc = self.shape, place.cny * place.cnx
        counts = np.bincount(there, minlength=view.nc)
        view.ptr = cp.asarray(np.concatenate(([0], np.cumsum(counts))), dtype=cp.int32)
        view.members = cp.asarray(np.searchsorted(ids, turbine), dtype=cp.int32)
        view.active_columns = cp.asarray(np.flatnonzero(counts), dtype=cp.int32)
        stands, at = domain.placed_in(place, domain.col[ids])
        view.col = cp.asarray(np.where(stands, at, -1), dtype=cp.int32)
        view.msf = self.state.msft
        for name, value in self.grids.items():
            setattr(view, name, value)
        view.zero = self.grids["tke_rate"]            # nobody reads it: a mixing coefficient is always given
        view.replay, view.looked = False, domain.looks
        view.co, view.si = self.state.cosa, self.state.sina
        if self.scheme == "fitch_legacy":
            view.phb = (self.state.phb if self.state.phb.ndim == 3 else
                        cp.ascontiguousarray(cp.broadcast_to(self.state.phb[:, None, None],
                                                             (self.shape[0] + 1, *self.shape[1:]))))
        if view.nt:
            view.take(cp.asarray(ids))
        # What goes back to the domain: the turbines on the part's own columns, and its own columns of the farm.
        own = domain.placed_in(place, domain.col[ids], own=True)[0]
        view.own_local, view.own_ids = cp.asarray(np.flatnonzero(own)), cp.asarray(ids[own])
        own, at = domain.placed_in(place, domain.active, own=True)
        view.own_active, view.own_columns = cp.asarray(np.flatnonzero(own)), cp.asarray(at[own])
        view.any_active = bool(own.any())
        view.origin = (place.ci0, place.cj0, domain.nx, domain.ny)
        return view

    # -- inside a step ---------------------------------------------------------------------------------------------

    def first_look(self, atmosphere, driver):
        """At the start of a step's physics; in the first pass over the parts the step ends here."""
        if self.giving:
            self.domain.look(self.view.place, atmosphere, driver.fields, self.state)
            from tilestream.whole_values import Rehearsed
            raise Rehearsed

    def _bring(self):
        view, farm = self.view, self.domain.farm
        if self.domain.looks:
            ids = cp.asarray(view.ids)
            if self.scheme == "mav":
                near = self.domain.near
                view.rotor, view.powers = near.rotor[:, ids], near.powers[:, :, ids]
                view.ul, view.ui = near.ul[:, ids], near.ui[:, ids]
            else:
                view.hub, view.wake = farm.hub[ids], farm.wake[ids]

    def _keep(self):
        """The part's own turbines and columns, into the domain's tables."""
        view, farm, domain = self.view, self.domain.farm, self.domain
        domain.stepped = True
        if view.nt and int(view.own_ids.size) and self.scheme != "fitch_legacy":
            if not domain.looks or self.scheme == "mav":
                farm.hub[view.own_ids] = view.hub[view.own_local]
            if hasattr(view, "turbine_power"):
                farm.turbine_power[view.own_ids] = view.turbine_power[view.own_local]
        if view.any_active:
            domain.tke[:, view.own_active] = self.grids["tke_rate"].reshape(self.shape[0], -1)[:, view.own_columns]

    def apply_mynn(self, atmosphere, fields, rates, *, step_seconds=None):
        if not self.view.nt:
            if self.scheme == "fitch_legacy":
                self.view.apply_mynn(atmosphere, fields, rates, step_seconds=step_seconds)
            return
        self._bring()
        self.view.apply_mynn(atmosphere, fields, rates, step_seconds=step_seconds)
        self._keep()

    def apply_gad(self, atmosphere, state, cfg, tendencies):
        view = self.view
        if not view.nt:
            # The whole run adds its zeros here too.
            for name in ("du", "dv", "dw"):
                self.grids[name][...] = 0
            view.push(state, cfg, tendencies)
            return
        self._bring()
        self.grids["failures"][...] = 0
        view.apply_gad(atmosphere, state, cfg, tendencies)
        i0, i1, j0, j1 = view.place.own
        rows = slice(j0 - view.place.cj0, j1 - view.place.cj0)
        columns = slice(i0 - view.place.ci0, i1 - view.place.ci0)
        failed = self.grids["failures"][:, rows, columns].sum(dtype=cp.int64)
        before = self.domain.failed.get(view.place.key)
        self.domain.failed[view.place.key] = failed if before is None else before + failed
        self.domain.stepped = True

    def sample(self, atmosphere, fields):
        """The hub winds of the start, by the part each turbine stands in."""
        if self.view is None or not self.view.nt or self.scheme in ("fitch_legacy", "mav") \
                or hasattr(self.domain.farm, "native_kernel"):
            return
        view, stands = self.view, self.view.own_local
        if not int(stands.size):
            return
        h = view.turbines[stands, 2]
        zi = atmosphere["z_interface"].reshape(self.shape[0] + 1, -1)[:, view.col[stands]]
        radius = view.turbines[stands, 3]
        if bool(cp.any(h < radius)) or bool(cp.any(h + zi[0] + radius > zi[-1])):
            raise ValueError("every turbine rotor must lie below the model top")
        if bool(cp.any(h + zi[0] < .5 * (zi[0] + zi[1]))):
            raise ValueError("hub must be above the lowest mass level; refine vertical spacing")
        only = copy.copy(view)
        only.take_turbines(stands)
        only.nt, only.col = int(stands.size), view.col[stands]
        only.hub = cp.zeros((only.nt, 10), cp.float32)
        only.sample(atmosphere, {"exch_m": fields.get("exch_m", self.grids["tke_rate"])})
        self.domain.farm.hub[view.own_ids] = only.hub
        self.domain.stepped = True

    # -- what readers of a driver ask of its farm -------------------------------------------------------------------

    @property
    def nt(self):
        return self.domain.nt

    @property
    def table_sha256(self):
        return self.domain.farm.table_sha256

    def history_fields(self):
        """The rows of the whole run by name; the values come from the domain (:meth:`DomainFarm.rows`)."""
        rate = self.grids["tke_rate"]
        out = dict(self.domain.farm.turbine_rows(), WIND_TKE_SOURCE=rate, WIND_TKE_SOURCE_MAX=cp.max(rate, axis=0))
        if self.scheme not in ("fitch_legacy", "mav") and "thrust" not in self.grids:
            return out
        out["TKE_WINDFARM"] = self.grids["tke_increment"]
        if "power" in self.grids:
            out["POWER"] = self.grids["power"]
        if "thrust" in self.grids:
            out["THRUST"] = self.grids["thrust"]
        return out

    def receipt(self):
        return self.domain.receipt()

    def write_replay(self, path):
        return None
