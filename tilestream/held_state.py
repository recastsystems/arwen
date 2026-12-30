"""What one step leaves on a tile buffer that no gather, scatter or clock replaces.

A buffer serves several windows in turn.  Anything it keeps from one window to the
next is right only if it is the same for every window and every step.  Three kinds
are not, and each of them has given another forecast than the whole domain without a
word: a plane made from the latitude of the buffer's first window (or of the place it
was built on), a counter or clock in Python that moves at every call, and a small
array on the card that a kernel advances.

:class:`HeldState` looks at the first buffer before and after a step and names what it
finds.  A name that the driver puts back before every window is on :data:`PUT_BACK`, a
name that is harmless on one of the two lists below it with its reason.  No such list is
ever complete, so :class:`Watch` decides what a new name does.  A run stops only where a
later window still holds, word for word, the latitude or longitude of an earlier one.
Any other name is one line in the log, and the run goes on.  The tests set
``GPUWM_TILES_KEPT=stop``: there every name stops, and gets its place on a list or a mend.
"""
from __future__ import annotations

import datetime as _datetime
import os
import types as _types
from collections import deque

import numpy as np

from gpuwm.core.physics_step_control import STEP_CONTROL_ATTRIBUTES
from tilestream.sfire import GRID_CLOCKS, GRID_DIAGNOSTICS

_SCALARS = (bool, int, float, str, bytes, type(None), np.generic, _datetime.datetime,
            _datetime.timedelta, _datetime.date)
_LEAVES = (_types.ModuleType, _types.FunctionType, _types.BuiltinFunctionType,
           _types.MethodType, type)
_MAX_DEPTH = 6
MODE_ENV = "GPUWM_TILES_KEPT"
#: The largest array taken for a device word rather than a table.
_WORDS = 64

#: ``owner.attribute`` that :func:`tilestream.physics_inventory.set_carrier_scalars` sets
#: to the domain's own value before every window's step.
PUT_BACK = frozenset({
    "DomainState.elapsed_seconds", "DomainState.domain_start_offset",
    "DomainState.p3_itimestep", "DomainState.fast_sbm_itimestep",
    "DomainState._wrf_mass_carriers_cold", "DomainState._wrf_mass_carriers_ready",
    "DomainState._wrf_start_diagnostics_carried", "DomainState._lightning_host_clock",
    "DomainState._nwp_itimestep", "DomainState._history_window", "DomainState._interval_origin",
    "DomainState._native_nwp_prepared", "DomainState._dfi_physics_epoch",
    "PhysicsDriver.call_counts", "PhysicsDriver.microphysics_updates",
    "PhysicsDriver._swdd_from_scheme", "PhysicsDriver._wrf_rthraten_coupled",
    "PhysicsDriver.ysu_nan_guard_fires",
    "CarrierRecord.source", "CarrierRecord.last_update_model_time", "CarrierRecord.step_seconds"})
#: The owners of clocks that the setter hands to the owner itself, and the names it sets there.
PUT_BACK_BY_THEIR_OWNER = {
    "Cam3Radiation": ("_abs_time", "update_count"),
    "FireState": (*GRID_CLOCKS, *GRID_DIAGNOSTICS)}
#: Names that say the same wherever they stand.
HARMLESS_ANYWHERE = {"update_count": "counts the calls of a radiation scheme; no step reads it"}
#: Python values that move and are the same for every window, or are read by no later step.
HARMLESS_VALUES: dict[str, str] = {
    "SWBatchScratch.allocations": "counts memory requests; no step reads it",
    "SWBatchScratch.filled_bytes": "counts memory writes; no step reads it",
    "SWBatchScratch.zeroed_bytes": "counts memory writes; no step reads it",
    **{f"RRTMGLegacyRadiation.{name}": "how many columns a call works in at a time and whether the first call is over; "
                                       "the numbers of a call do not depend on it"
       for name in ("learned_width", "_width", "_full_width", "_widest_call", "_first_call_made")},
    **{name: "how many columns a radiation call works on at a time, fewer once one had no room; its numbers do not "
             "depend on it" for name in ("RRTMLongwaveRadiation._fitted", "RRTMGPRadiation._most_columns",
                                         "RRTMGPRadiation._piece_taken", "GFDLEtaRadiation.column_chunk",
                                         "Cam3Radiation.column_chunk", "Cam3Radiation.most_columns")},
    "EclipseRadiation.steps": "counts calls; no step reads it",
    **{f"HealthLedger.{name}": "counts the checks a buffer has noted and read back; no step reads it"
       for name in ("records", "drains")},
    "EclipseRadiation._ready": "true from the first radiation call on, in every window's first step alike",
    "PhysicsDriver._noah_seaice_checked": "the first call also checks the snow density it is given; "
                                          "it changes no number",
    **{f"{name}._history_time": "the driver advances the running mean of the trigger before every call and "
                                "writes the time of the window's own step here"
       for name in ("KainFritsch", "KFCumulusPotential", "MskfColumnCumulus")},
    **{f"StateClock.{name}": "every step sets it from the state's own time as it starts"
       for name in ("elapsed_seconds", "dtbc_launch_fp32")},
    "StochasticWindowBinding._begun": "a new object of the random patterns is put on the buffer before every window",
    "_DeviceLateralBoundaries._forcing_cell": "the window's own edge tables, set before every window",
    "_DeviceLateralBoundaries.device_nbytes": "counts memory; no step reads it",
    "_DeviceLateralBoundaries._cache_hits": "counts copies of edge tables; no step reads it",
    **{f"_DeviceLateralBoundaries.{name}": "says which edge tables the buffer holds; it changes with every window's "
                                           "own tables, and a table is used only under the key it was made with"
       for name in ("active_host_interval_id", "active_host_interval", "external_reload_count", "evaluated_key", "chem_packed_key",
                    "ring_held")},
    "_DeviceLateralBoundaries.rolling_generation": "says which FORCE of the parent the buffer's copy of a nest's edge "
                                                   "tables is from; zero after every change of window, and a copy of "
                                                   "another FORCE is made again before it is used",
    "_DeviceLateralBoundaries._weight_staging": "the memory the edge weights are sent through; every sending fills it "
                                                "first",
    "_DeviceLateralBoundaries.outflow_key": "forgotten at the start of every step (lateral_outflow.new_step)",
    **{f"PhysicsDriver.{name}": "a sentence that is said once a run; the repair it speaks of is made in every window"
       for name in ("_shinhong_entry_advisory", "_shinhong_passenger_advisory")},
    **{f"{name}._last_dt": "the length of the step before, put back with the operator's clock"
       for name in ("SpectralNudger", "SurfaceForecast")},
    "SurfaceForecast.steps": "counts launches for the receipt; no step reads it",
    "SurfaceForecast._dt": "the length of this step, written before the step reads it",
    "PhysicsDriver.sase_nan_guard_fires": "counts repairs; no step reads it",
    **{f"{name}.calls": "counts calls for the farm's receipt; no step reads it" for name in ("WindCost", "LegacyFarm")},
    **{f"WindCost.{name}": "times the farm's kernels for its receipt; no step reads it"
       for name in ("samples", "missed", "total_ms")},
    **{f"HealthLedger.{name}": "counts the checks that MYNN reads itself where a run keeps no ledger; no step reads it"
       for name in ("drains", "records")},
    "PointWindow.seconds": "the time of the step's record, taken up and emptied after the last window",
    "PhysicsDriver.last_sase_ledger": "the report of the last call, for a reader after the run; no step reads it",
    "PhysicsDriver.last_ruc_census": "how many columns of each kind the last call had; no step reads it",
    "PhysicsDriver.last_noahmp_census": "how many columns of each kind the last call had; no step reads it",
    "Cam3Radiation._ozone_latitude": "the latitudes the monthly ozone was made for; every call compares them with "
                                     "its own and makes the ozone again where they differ",
    "Grell3D.window": "where the window lies in its domain, told before every window",
    **{f"UrbanSolar.{name}": "the sun of the last radiation call: the date and time of that call, in which every window takes "
                             "part, and what follows from them alone"
       for name in ("declin", "gmt", "julday", "julian", "julyr", "solcon", "model_time")},
    "ColumnPlan.count": "how many city columns the list of BEP+BEM has; the list is made anew wherever a window's city share is "
                        "not the one it was made for (UrbanCoupler.follow_tile)",
    "SeaWindow.domain": "the sea temperature and ice records of the whole domain, one object for all its parts; what "
                        "a step loads is settled by the first part that asks, and every other gets that answer",
    "GrellFreitasLi._scalars": "the one-word arguments of its launches; every call writes those that changed",
    "DomainEdges.writer": "the queue that loaded the edge data; it says who waits for the load, no number depends on it",
    **{f"{name}.dt_s": "the length of the step the scheme's calls are made for; every step compares it with its own "
                       "and makes the calls again where it differs"
       for name in ("NSSL2FusedGS", "NSSL2ProductionBinding")},
    "PhysicsDriver.stepra": "steps between radiation calls; every step works it out from its own length first",
    "PhysicsDriver.stepcu": "steps between cumulus calls; every step works it out from its own length first",
    "PhysicsDriver.bldt_seconds": "the surface interval of the last call; the domain's own is set before every window",
    "SurfaceRecords.inputs": "the arrays and numbers of one SSiB call; every call binds its own",
    "LakeModel._needs_refresh": "raised at every change of window, so the step picks the lake cells of its own window",
    "DomainHydro.seconds": "the length of the last call of the land surface; every part of a step tells it before the "
                           "rivers of the domain run",
    "HydroPart.place": "where the window lies in its domain, told before every window",
    "DomainFarm.stepped": "the turbines have worked since their rows were last copied to the domain's store; no step reads it",
    **{f"TransientBlock.{name}": "how large the shared work memory is and how often it grew; it holds no field"
       for name in ("high_water", "beside_radiation", "grows", "overflow_bytes")},
    "DomainState._rasm_bound_calls": "the arguments of a launch; the clock words among them are "
                                     "written again before every launch",
}
#: The same for small arrays on the card.
HARMLESS_WORDS: dict[str, str] = {
    "DomainState._scratch.solar_geometry_pair": "the sun at the time of the step; every step writes it before it "
                                                "reads it, and no place enters it",
    "DomainState._scratch.lbc_weights_0": "the edge weights of one length of the step; a step reads them only under "
                                          "the length they were made for",
    **{f"PointWindow.{name}": "where this window's own fields lie; compared with the live fields before every use"
       for name in ("ptrs", "desc")},
    **{f"{farm}.turbine_power": "what each turbine made in the last call, for the history; no step reads it"
       for farm in ("Fitch480Farm", "InductionFarm", "MavFarm")},
    "PhysicsDriver.samf_shallow_fired": "how many columns convected in the last call; no step reads it",
    "NtPipeline.scalars": "the one-word arguments of New Tiedtke's launches; every call writes the step's length, and "
                          "each of its pieces the label of its top level, before a launch reads them",
    "SasCumulus._hold_live": "whether the boundary layer has run before the cumulus call of the same step; every step "
                             "starts with it off",
    **{f"NtStages.{name}": "the order in which New Tiedtke's stages ran; tests read it, no step does"
       for name in ("_order_report", "_ticket")},
    **{f"LakeModel.{name}": "the lake cells of one window in one call: every call gathers what it reads and hands the "
                            "surface fields what it writes" for name in ("forcing", "output", "errors")},
    **{f"LakeModel.{name}": "the lake cells of one window; gathered anew after every change of window, before a call "
                            "reads them" for name in ("indices", "columns", "static", "latitude")},
    "SpectralNudger.clock": "the clock of the step, put back before every window (tilestream.nudging_windows)",
    **{name: "the clock of the step, put back before every window (tilestream.surface_windows)"
       for name in ("SurfaceForecast.clock", "SurfaceForecast.clock_args", "SurfaceForecast.upper_args",
                    "PxInputs.clock", "PxInputs.current", "PxInputs.args")},
    **{f"SurfaceForecast.{name}": "whether this step asks the analyses and how far it is between two of them; every "
                                  "launch works them out from the clock before it reads them"
       for name in ("control", "fields", "diagnostic_args", "couple_args", "sda_args")},
    "SurfaceOperator.fields": "SurfaceForecast.fields under its other owner",
    **{f"SpectralNudger.{name}": "times and counts of the operator's launches; no step reads it"
       for name in ("stage_times_ns", "stage_sums_ns", "stage_count")},
    **{f"DomainState._scratch.{name}": "belongs to one call of the spectral bin microphysics, which writes every word of it "
                                       "before a launch reads it; nothing else reads it"
       for name in ("fsbm_dims", "fsbm_pointers", "fsbm_listed", "fsbm_counts")},
    "EclipseGeometry.track_latitude": "the centre line at the time of the call; no place enters it",
    "EclipseGeometry.track_longitude": "the centre line at the time of the call; no place enters it",
}

HARMLESS_VALUES.update({
    f"ChemState.{name}": "belongs to a window, which gets its own before every step (tilestream.chem_windows)"
    for name in ("initialized", "ledger_window", "fire_trailing", "fire_carry_ready", "emission_frames",
                 "inventory_frames")})
HARMLESS_VALUES.update({
    f"ChemState.{name}": "worked out in every step anew; dropped before every window (tilestream.chem_windows)"
    for name in ("radiation_aerosols", "radiation_aerosols_time", "fire_inputs_loaded", "plume_rebuilt_columns",
                 "plume_ran_ktau", "plume_ran_columns")})
HARMLESS_VALUES["DomainState._tslist_output"] = (
    "the station series: one object for the windows of all cards; a step gives it fields to sample and takes nothing from "
    "it, and what it holds may lie on another card than the window")
HARMLESS_VALUES["ChemState.history_due"] = ("whether this step ends on a history time; every step writes it before "
                                            "the chemistry's history fields read it")
#: Families of names, by how they begin.
HARMLESS_FAMILIES: dict[str, str] = {
    "DomainState._scratch.mp_ring_save_": "the edge rows of a forced domain, which every microphysics call copies here "
                                          "first and puts back at its end",
    "DomainState.chemdiag_ledger_": "one step's mass changes of the window; the step begins them anew, and "
                                    "tilestream.chem_windows adds them up for the domain",
    "OceanPart.": "the coupled ocean is the domain's and moves once a step (gpuwm.ocean.windows); what a part keeps of its "
                  "own is the roughness of the sea, which every call of the surface layer makes before it is read",
    "_Intervals.": "the edge tables a nest takes from its parent's strip, one series for all windows; a table is asked for "
                   "by the number of its interval and is the same whichever window asks first",
    **{f"{owner}.": "the one owner of the whole domain's increment or patterns, which every window is served from by its "
                    "own place; the windows of another card may move its counts while this one steps"
       for owner in ("IauSweepLease", "StochasticSweepLease")},
    "RadarWindow.": "the radar forcing of a buffer; its place, clock and counts are the domain's and the window's, put "
                    "there before every window (tilestream.radar_windows)",
    "DomainState._radar_tten_slab": "the place of the window that the radar forcing is cut for, set with it",
    "StepGraph.": "recordings of one call's launches and their counts; a recording is used only under the arrays and "
                  "arguments it was made with",
}


#: Descriptions that hang on a window and are none of its state.  Neither they nor what is below them is walked.
#: THE BREAKAGE THIS PREVENTS (30 Dec 2026): the driver was told its window's place, with the copy plans of every field on
#: it, and a look at one step went through 12,000 of their numbers: a second more for each first step after a move.
NOT_STATE: dict[str, str] = {
    "TileSpec._tilestream_plan_cache": "how the fields are copied between the domain and a window, worked out from their "
                                       "shapes; a plan holds no field and is used only under the shapes it was made for",
}


#: A latitude or longitude that is compared with the window's own before every use.  Only the mode that stops at every
#: name reads this; a user's run judges these by their words like any other place (:meth:`Watch.after`).
COMPARED_PLACES: dict[str, str] = {
    f"RRTMGLegacyRadiation.{name}": "where the climatology of aer_opt = 1 was made for; every call compares it with the "
                                    "window's own and makes both anew where they differ (gpuwm.core.geography_cache)"
    for name in ("_aer1_latitude", "_aer1_longitude")}
COMPARED_PLACES.update({
    name: "where the city's sun was made for; every surface call compares it with the window's own and makes the sun anew "
          "where they differ (UrbanCoupler.follow_tile)"
    for name in ("UrbanCoupler._solar_footprint[0]", "UrbanCoupler._solar_footprint[1]", "UrbanSolar.xlat", "UrbanSolar.xlong")})


def _known(label: str) -> bool:
    owner, _, name = label.rpartition(".")
    return (label in PUT_BACK or name in PUT_BACK_BY_THEIR_OWNER.get(owner, ()) or name in HARMLESS_ANYWHERE
            or owner == "PhysicsDriver" and name in STEP_CONTROL_ATTRIBUTES     # what the step tells every window
            # The rim of a nest, kept while the microphysics runs over it: written and read in the one call.
            or owner == "DomainState._scratch" and name.startswith("mp_ring_save_"))


def _is_array(value) -> bool:
    return (hasattr(value, "shape") and hasattr(value, "dtype") and hasattr(value, "strides")
            and not isinstance(value, np.generic))


def _host(value) -> np.ndarray:
    """A copy: a host array that is only looked at again would always equal itself."""
    return value.get() if hasattr(value, "get") else np.array(value)


def _members(obj):
    if isinstance(obj, dict):
        return [(f"[{key!r}]", value) for key, value in list(obj.items())]
    if isinstance(obj, (list, tuple)):
        return [(f"[{index}]", value) for index, value in enumerate(obj)]
    out = list(getattr(obj, "__dict__", {}).items())
    for kind in type(obj).__mro__:
        for name in getattr(kind, "__slots__", ()) or ():
            if name not in ("__dict__", "__weakref__") and hasattr(obj, name):
                out.append((name, getattr(obj, name)))
    return [("." + name, value) for name, value in out]


def scan(state):
    """``(values, arrays)`` below ``state`` and its physics: ``{path: (label, value)}`` each.

    ``label`` is ``Owner.attribute``: the class that holds the value and its name there,
    the same whatever road leads to it.
    """
    from gpuwm.core.state import DomainState

    values, arrays, seen = {}, {}, {id(state)}
    queue = deque([(state, "state", type(state).__name__, 0)])
    while queue:
        obj, path, owner, depth = queue.popleft()
        for name, value in _members(obj):
            here = path + name
            # A slot of the work memory goes by its own name: one may be harmless, its
            # neighbour a counter.
            label = owner + (name if owner != "DomainState._scratch" else "." + name[2:-2])
            if (label in NOT_STATE or label in HARMLESS_VALUES or label in HARMLESS_WORDS
                    or label.startswith(tuple(HARMLESS_FAMILIES))):
                continue    # and what it holds with it
            if _is_array(value):
                if id(value) not in seen:
                    seen.add(id(value))
                    arrays[here] = (label, value)
            elif isinstance(value, _SCALARS):
                values[here] = (label, value)
            elif (depth < _MAX_DEPTH and id(value) not in seen
                  and not isinstance(value, (*_LEAVES, DomainState))
                  and (isinstance(value, (dict, list, tuple))
                       or type(value).__module__.startswith(("gpuwm.", "tilestream.", "types")))):
                seen.add(id(value))
                plain = isinstance(value, (dict, list, tuple))
                queue.append((value, here, label if plain else type(value).__name__, depth + 1))
    return values, arrays


def _span(array):
    pointer = array.__array_interface__["data"][0] if isinstance(array, np.ndarray) else int(array.data.ptr)
    return pointer, int(array.nbytes)


def mode() -> str:
    """``stop``: every name stops; ``allow``: none does; ``judge``, without the variable: see :class:`Watch`."""
    asked = os.environ.get(MODE_ENV, "").strip().lower()
    return asked if asked in ("stop", "allow") else "judge"


def _kept(names) -> str:
    return (f"[tiles] a tile keeps {', '.join(names)} from one part of the domain to the next, and the "
            "whole domain does not")


def _stop(names):
    from gpuwm.core.streaming import StreamingRefused
    raise StreamingRefused(_kept(names) + ", so the forecast could differ from the whole domain's.  Run this domain "
                           "with --tiles off; GPUWM_TILES_KEPT=allow goes on in tiles.")


def _same_place(a, b) -> bool:
    """Equal but for the last bits, in which the card and the host may turn degrees into radians."""
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= 4e-7 * np.maximum(1.0, np.abs(b))))


class Watch:
    """The steps of one buffer that are looked at, and what becomes of the names they give."""

    def __init__(self, visits=2):
        #: Windows still to look at, and the kinds of step that had theirs.
        self.left, self.visits = int(visits), int(visits)
        self.kinds = set()
        self.said = set()
        #: ``{path: (label, field and form, words)}``: a place held on the buffer that no later window has judged yet.
        self.suspects = {}
        self._judged = set()

    def new_step(self, kind) -> None:
        """The first step of each kind (radiation, cumulus, ...) is looked at."""
        if kind is not None and kind not in self.kinds:
            self.kinds.add(kind)
            self.left = max(self.left, self.visits)
        # What no window of the step before disagreed with is right for all of them; and in a
        # step of another kind the scheme that makes the place new may not be due.
        self.suspects.clear()

    def wants(self) -> bool:
        return self.left > 0 or bool(self.suspects)

    def before(self, state, carried, geography) -> HeldState:
        self.left -= 1
        held = HeldState(state, carried, geography)
        held.before()
        return held

    def after(self, held) -> None:
        if mode() != "judge":
            held.refuse_what_is_kept()
            return
        found = held.after()
        here = held.planes() if self.suspects or found["place"] else {}
        kept = []
        for path, (label, place, words) in list(self.suspects.items()):
            if place not in here or _same_place(here[place], words):
                continue    # this window lies on the same latitudes or longitudes
            del self.suspects[path]
            self._judged.add(path)
            array = held.arrays.get(path, (None, None))[1]
            if array is not None and array.size == words.size and _words(array).tobytes() == words.tobytes():
                kept.append(label)
        if kept:
            _stop(sorted(set(kept)))
        unknown = {*found["value"], *found["word"]}
        for label, path in found["place"].items():
            if path in self._judged or path in self.suspects:
                continue
            words = _words(held.arrays[path][1])
            place = next((name for name, plane in here.items() if _same_place(words, plane)), None)
            if place is None:
                unknown.add(label)
            else:
                self.suspects[path] = (label, place, words)
        new = sorted(unknown - self.said)
        if new:
            self.said.update(new)
            print(f"note: [tiles] a step changes {', '.join(new)} on a tile, and it is not known whether a later step "
                  "reads that.  The run goes on; --tiles off runs the domain whole.", flush=True)


def _words(array) -> np.ndarray:
    return _host(array).reshape(-1).astype(np.float32)


class HeldState:
    """Before and after one step of one buffer."""

    def __init__(self, state, carried, geography):
        self.state = state
        self.ncol = int(state.p.shape[-1]) * int(state.p.shape[-2])
        self.places = {key: value for key, value in geography.items()
                       if key.endswith(("latitude_deg", "longitude_deg"))}
        self.travels = {_span(a) for a in (*carried.values(), *geography.values())}
        self.values = self.words = self.arrays = None

    def _small(self, arrays):
        return {path: (label, _host(array)) for path, (label, array) in arrays.items()
                if 0 < array.size <= _WORDS and array.size < self.ncol
                and _span(array) not in self.travels}

    def before(self) -> None:
        values, arrays = scan(self.state)
        self.values, self.words = values, self._small(arrays)

    def _moved(self, old, new, harmless, same):
        found = {}
        for path, (label, value) in new.items():
            label = label.split("[")[0]
            if path in old and not same(old[path][1], value) and label not in harmless and not _known(label):
                found[label] = path
        return found

    def _places_held(self, arrays):
        """Arrays of one value per column that hold a latitude or longitude and do not travel."""
        marks = set()
        for place in self.places.values():
            ends = _host(place.reshape(-1)[[0, -1]]).astype(np.float32)
            marks |= {tuple(ends), tuple(np.deg2rad(ends)),
                      tuple(np.deg2rad(ends.astype(np.float64)).astype(np.float32))}
        found = {}
        for path, (label, array) in arrays.items():
            if (array.size == self.ncol and array.dtype.kind == "f"
                    and _span(array) not in self.travels
                    and tuple(_host(array.reshape(-1)[[0, -1]]).astype(np.float32)) in marks):
                found[label] = path
        return found

    def refuse_what_is_kept(self) -> None:
        """Stop the run by the names of what this step left behind.

        ``GPUWM_TILES_KEPT=allow`` prints the names and goes on, for a value that is
        known to be the same in every window.
        """
        names = sorted({label for rows in self.after().values() for label in rows} - set(COMPARED_PLACES))
        if not names:
            return
        if mode() == "allow":
            print(_kept(names) + "; GPUWM_TILES_KEPT=allow goes on", flush=True)
            return
        _stop(names)

    def planes(self) -> dict:
        """This window's places as a scheme may hold them, on the host: ``{(field, form): words}``."""
        found = {}
        for key, place in self.places.items():
            degrees = _host(place).reshape(-1)
            found[key, "degrees"] = degrees.astype(np.float32)
            found[key, "radians"] = np.deg2rad(degrees.astype(np.float64)).astype(np.float32)
        return found

    def after(self) -> dict[str, dict[str, str]]:
        """``{kind: {label: path}}`` of what the step left behind and nothing replaces."""
        values, arrays = scan(self.state)
        self.arrays = arrays
        return {
            "place": self._places_held(arrays),
            "value": self._moved(self.values, values, HARMLESS_VALUES,
                                 lambda a, b: type(a) is type(b) and (a == b or a != a and b != b)),
            "word": self._moved(self.words, self._small(arrays), HARMLESS_WORDS,
                                lambda a, b: a.shape == b.shape and a.tobytes() == b.tobytes()),
        }
