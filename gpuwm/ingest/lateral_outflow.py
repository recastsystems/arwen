"""The edges of a specified domain in the fast numerics: what leaves is the model's own air.

WRF's specified zone holds the forcing frames' temperature, moisture, mass and wind on every side.  Where the
wind enters, that is the forcing.  Where it leaves, the frame can only repeat what the model has just sent
there, and it is another model's version of it: usually colder in the lowest kilometres.  The held strip is then
a dense column with a step in temperature and surface pressure against the free rows, and it does what a cold
pool does: it sinks, spreads inward under the outgoing air and lifts it on the first row the relaxation does not
touch.  In moist air that row rains, along the whole side.

``lbc_outflow = "model"`` (the default) serves each step tables in which

* theta and vapour are the frame plus ``w`` times the departure of the first free row from the frame there, in
  the lower part of the column (``REACH_ETA``).  ``w`` is 1 where the wind leaves or stands still,
  the frame's and the model's both, and 0 where either enters at 3 m/s or more (``RAMP_M_S``);
* that departure belongs to one height above the sea, so less of it is taken where the ground steps between the
  forced cell and the first free row, and none from about 350 m (``STEP_PA``).  A valley's cold pool set on the
  ridge beside it drains back into the valley and is copied again, colder;
* the result stays within 1 K and 1.5 g/kg of the frame's value there and the model's on the first free row.  Where the
  frame had a cold spot on that row alone, the departure made the edge 7 K warmer than the frame and the model both;
* column mass and geopotential are the frame's, moved so that this column stands hydrostatically under the
  frame's geopotential at the lid: no pressure step is left at the strip;
* cloud, rain and the other mass-coupled scalars leave with the first free row's values;
* where two sides meet, each wind follows the side it crosses and passes to the other side's rule over the width of
  the zone, so that an outflow does not stop one row short of the corner;
* the wind is the frame's, and on every side its lowest layer (``SHAPE_ETA``) is multiplied by a factor that
  spreads the frame's own layer-mean speed over the layer as the model spreads its speed three zone widths in
  (``SHAPE_DEPTH``), beyond the edge's own wind.
  A source on pressure levels has nothing between its 10 m wind and its lowest level above ground, so its frames
  draw a straight line there while the model's boundary layer is mixed: a calm border on the 10 m wind map, and a
  faster stripe inside it.  The factor stays between 1/2 and 2, so the edge's wind is always the forcing's.

The tables are a pure function of the frames and the step's start state, evaluated once a step, so nothing of them
is in a checkpoint.  ``lbc_outflow = "forcing"`` keeps WRF's zone, and so do strict numerics, the strict WRF
process, nests, digital filter starts, and a zone relaxed on a time scale of its own (``gpuwm downscale --point``).
The regional adjoint differentiates the rule (``gpuwm/ad/regional/families/lbc_outflow``).
"""
from __future__ import annotations

from types import MappingProxyType

import numpy as np

from gpuwm.core.ad_seams import seam
from gpuwm.core.settled import by_card

_THREADS = 256
_SIDES = ("west", "east", "south", "north")
_ENDS = {"west": ("south", "north"), "east": ("south", "north"),
         "south": ("west", "east"), "north": ("west", "east")}
_SLOT = "lbc_outflow_tables"
_WEIGHT_SLOT, _SHAPE_SLOT = "lbc_outflow_weight", "lbc_outflow_shape"

#: Outward wind (m/s), the lesser of the frame's and the model's, at which the weight leaves 0 and reaches 1.
RAMP_M_S = (-3.0, 0.0)
#: Step of the ground between a forced cell and the first free row, in Pa of base column mass (11 to a metre), up
#: to which the whole departure is taken, and from which none is.
STEP_PA = (1000.0, 4000.0)
#: Eta above which theta and vapour are the frame's, and below which they take the whole departure.
REACH_ETA = (0.55, 0.75)
#: The same for the shape of the wind profile, the bounds of its factor (1/2 to 2) and the wind (m/s) too light
#: to have a profile.
SHAPE_ETA = (0.80, 0.88)
SHAPE_LIMIT, CALM_M_S = 2.0, 0.5
#: Cells in from the edge (three zone widths) where the model's wind profile is read.  On the first free row it is the
#: edge's own wind come back: on a night with ECMWF edges the factor fed on itself, and the 10 m wind of the outer
#: cells ran 1 to 2 m/s over both the forcing's and HRRR's analysis (Oklahoma, 16 Dec 2026).
SHAPE_DEPTH = 3
#: Rise of theta (K) from the lowest level of the first free row to the first level above eta ``STABLE_ETA`` (about
#: 450 m) at which the model's normal wind starts to be let out where it sends more air out than the frame's, and at
#: which it is wholly.  A source on pressure levels has no night jet in its lowest layer: an edge that held the model's
#: back piled its air into a ridge of surface pressure that turned and slowed the wind 3 to 15 cells in (Oklahoma, 16 Dec
#: 2026, north side: the 10 m wind half of both ECMWF's and HRRR's, the 2 m air 0.6 C colder than HRRR's).  A mixed layer
#: by day keeps the frame's: there the model's wind let out sped the whole flow up by 1 m/s (Iowa, 28 Jul 2026).
STABLE_ETA, STABLE_K = 0.95, (2.0, 4.0)

#: The kernels' pointer parameters, in their order.
POINTERS = {
    "edge_outflow_weight": "u v u_v u_t v_v v_t mu_v mu_t mub2d msfu msfv c1h c2h weight",
    "edge_outflow_columns": ("weight th_v th_t ph_v ph_t mu_v mu_t qv_v qv_t "
                             "th_ov th_ot ph_ov ph_ot mu_ov mu_ot qv_ov qv_ot "
                             "mub2d mup thb thp php qv c1h c2h c1f c2f dnw"),
    "edge_wind_shape": "u v u_v u_t v_v v_t mu_v mu_t mub2d msfu msfv c1h c2h dnw shape",
    "edge_outflow_wind": ("shape value tendency mu_v mu_t mu_new out_v out_t mub2d mup wind msf c1h c2h weight dnw "
                          "thb thp"),
    "edge_outflow_corner": "xu_v xu_t yu_v yu_t yv_v yv_t xv_v xv_t",
    "edge_outflow_scalar": "weight value tendency mu_v mu_t mu_new out_v out_t mub2d mup field c1h c2h",
}


#: What differs from side to side in ``edge_outflow_columns``: its first pointers, and three of its numbers.
_SIDE_POINTERS = tuple(POINTERS["edge_outflow_columns"].split()[:17])
_SIDE_NUMBERS = ("side", "corners", "along")
_SIDE_WRITES = frozenset(name for name in _SIDE_POINTERS if name.endswith(("_ov", "_ot")))
_COLUMN_NUMBERS = ("p_top rd_p0 p0_inv cvcp rvovrd reach_lo reach_hi step_lo step_hi dtbc dt has_qv thb_3d theta_m "
                   "side donor spec_zone corners along width nz ny nx").split()
_SIDE = np.dtype([(name, np.uint64) for name in _SIDE_POINTERS] + [(name, np.int32) for name in (*_SIDE_NUMBERS, "count")])


def joined_source(text: str) -> str:
    """The unit's text with ``edge_outflow_columns`` over every side in one launch, ``edge_outflow_columns_sides``.

    A column is one long chain of operations, so a side takes one column's time whatever its length, and four launches
    one after another four times that.  The body is the ordinary kernel's; a thread finds its side first.
    """
    start = text.index('extern "C" __global__\nvoid edge_outflow_columns(')
    kernel = text[start:text.index("\n}\n", start) + 3]
    typed = {name: f"{'' if name in _SIDE_WRITES else 'const '}real* __restrict__ {name}" for name in _SIDE_POINTERS}
    head, shared = kernel.index("(") + 1, kernel.index("    const real* __restrict__ mub2d,")
    if [part.strip() for part in kernel[head:shared].replace("\n", " ").split(",") if part.strip()] != list(typed.values()):
        raise ValueError("the outflow columns' tables changed")
    fields = " ".join(f"{word.replace(' __restrict__', '')};" for word in typed.values())
    numbers = " ".join(f"int {name};" for name in (*_SIDE_NUMBERS, "count"))

    def pick(name):
        return f"at == 0 ? s0.{name} : at == 1 ? s1.{name} : at == 2 ? s2.{name} : s3.{name}"

    find = ("    int at = 0;\n    if (tid >= (size_t)s0.count) {\n        tid -= s0.count; at = 1;\n"
            "        if (tid >= (size_t)s1.count) {\n            tid -= s1.count; at = 2;\n"
            "            if (tid >= (size_t)s2.count) {\n                tid -= s2.count; at = 3;\n"
            "                if (tid >= (size_t)s3.count) return;\n            }\n        }\n    }\n")
    find += "".join(f"    const int {name} = {pick(name)};\n" for name in _SIDE_NUMBERS)
    find += "".join(f"    {word} = {pick(name)};\n" for name, word in typed.items())
    for old, new in (
            (kernel[:shared], f"struct EdgeSide {{ {fields} {numbers} }};\n"
             'extern "C" __global__\nvoid edge_outflow_columns_sides(\n    EdgeSide s0, EdgeSide s1, EdgeSide s2, EdgeSide s3,\n'),
            ("    int side, int donor, int spec_zone, int corners, int along, int width,\n",
             "    int donor, int spec_zone, int width,\n"),
            ("    if (tid >= (size_t)along*width) return;\n", find)):
        if kernel.count(old) != 1:
            raise ValueError("the outflow columns' kernel changed: " + old.strip().splitlines()[0])
        kernel = kernel.replace(old, new)
    return text[:start] + kernel


@by_card()
def _joined_columns():
    from gpuwm.core import dycore_fast, kernels
    return kernels._load_module_preserving_subnormals(
        "lbc_outflow_sides", joined_source(kernels.module_source("lbc_outflow")),
        dycore_fast.FAST_UNIT_OPTIONS).get_function("edge_outflow_columns_sides")


def _launch_joined(sides) -> None:
    """``edge_outflow_columns`` of ``sides`` (each its pointers, its numbers and its count of threads) in one launch."""
    rows = np.zeros((4, 1), _SIDE)
    own = len(_SIDE_POINTERS)
    for row, (pointers, scalars, count) in zip(rows, sides):
        numbers = dict(zip(_COLUMN_NUMBERS, scalars))
        row[0] = (*(a.data.ptr for a in pointers[:own]), *(numbers[name] for name in _SIDE_NUMBERS), count)
    pointers, scalars, _ = sides[0]
    total = sum(count for _, _, count in sides)
    _joined_columns()(((total + _THREADS - 1)//_THREADS,), (_THREADS,), (
        *(np.frombuffer(row.tobytes(), np.dtype(("V", _SIDE.itemsize))) for row in rows), *pointers[own:],
        *(value for name, value in zip(_COLUMN_NUMBERS, scalars) if name not in _SIDE_NUMBERS)))


def _joins() -> bool:
    """One launch for all sides: not under the regional adjoint, which differentiates the launch of a side."""
    from gpuwm.core import ad_seams, launch_observer
    return ad_seams.HANDLER is None and launch_observer.OBSERVER is None


def _root(cfg) -> bool:
    return bool(getattr(cfg, "specified", False) and not getattr(cfg, "nested", False)
                and getattr(cfg, "lbc_outflow", "model") == "model"
                # A zone relaxed on a time scale of its own (gpuwm downscale --point) is built for its parent.
                and not getattr(cfg, "relax_timescale_s", 0.0))


def planned(cfg) -> bool:
    """:func:`applies` for a memory plan: it does not fix the process's numerics mode."""
    from gpuwm import numerics, wrf_exact
    return _root(cfg) and not wrf_exact.ENABLED and numerics.peek() != "strict"


def applies(cfg) -> bool:
    """Whether the configuration takes the outflow rule: a specified root in the fast numerics."""
    from gpuwm import numerics, wrf_exact
    return _root(cfg) and not wrf_exact.ENABLED and not numerics.is_strict()


def active(state, cfg) -> bool:
    """Whether this state's served tables take the outflow rule now."""
    if not applies(cfg):
        return False
    if getattr(state, "_host_setup_state", False) or getattr(state, "_dfi_boundary_start", None) is not None:
        return False
    resident = getattr(state, "_lateral_boundary_device", None)
    if resident is None or resident.clock is None or resident.rolling or resident.outflow_served:
        return False
    from gpuwm.ingest.lateral_bc import _relax_side_mask
    return bool(_relax_side_mask(state.lateral_boundaries))        # 0: a tile that touches no edge of the domain


def new_step(state) -> None:
    """Forget the last step's served tables: the step that starts evaluates its own.

    Called with the first tendency of every step.  The key alone would hold a table across a state that was
    replaced under one clock (a tile buffer on its next tile, a restored checkpoint).  Inside the RK3 graph's
    recording the step's tables were evaluated just before it (``serve_step``), and stay.
    """
    resident = getattr(state, "_lateral_boundary_device", None)
    if resident is None or resident.outflow_key is None:
        return
    import sys
    graph = sys.modules.get("gpuwm.core.rk3_graph")
    if graph is None or not graph._CTX.active:
        resident.outflow_key = None


def serve_step(state, cfg):
    """Evaluate and return the step's served tables outside the step (the RK3 graph's front)."""
    from gpuwm.ingest import lateral_bc
    new_step(state)
    return lateral_bc._active_device_interval(state, cfg)[0]


def shape_values(cfg) -> int:
    """How many reals one side's wind shape takes: the longer side's levels and columns."""
    return int(cfg.nz)*max(int(cfg.ny), int(cfg.nx))


def weight_values(cfg) -> int:
    """How many reals one side's weights take: its own, and in the corner squares the other side's."""
    return 2*shape_values(cfg)


def storage_shapes(cfg, values) -> dict:
    """The device storage the served tables add, before allocation (``values``: one interval's reals)."""
    if values <= 0 or not planned(cfg):
        return {}
    return {_SLOT: (int(values),), _WEIGHT_SLOT: (4, weight_values(cfg)), _SHAPE_SLOT: (shape_values(cfg),)}


def shape_row(code, width, donor, window, domain=None) -> int:
    """The row, counted in from side ``code``, on which the model's wind profile is read: ``SHAPE_DEPTH`` zone widths in,
    never past the middle of the domain.

    ``window`` is the (rows, columns) of the arrays, ``domain`` those of the domain they are a tile's window of.  The
    middle is the domain's.  Named breakage: a window of 60 rows read row 29 where the domain read row 30, and a run in
    tiles had another wind at its edge than the same run whole.
    """
    across = 1 if code < 2 else 0
    size = int(window[across])
    row = max(int(donor), min(SHAPE_DEPTH*int(width), int((window if domain is None else domain)[across])//2 - 1))
    if row >= size:
        # Named breakage: the kernel would read past the window's last row.
        from gpuwm.config import ConfigurationRefused
        name = ("tile_nx", "tile_ny")[1 - across]
        raise ConfigurationRefused(
            f"[tiles] {name}: a tile's window is {size} cells across here, and lbc_outflow = \"model\" reads the model's "
            f"wind {row} cells in from the domain's edge.  Set {name} at least {row + 1 - size} larger, run it on fewer "
            "cards, or set lbc_outflow = \"forcing\".")
    return row


def table_values(interval) -> int:
    """How many reals the served tables of ``interval`` hold."""
    return sum(getattr(getattr(field, side), item).size for field in interval.fields.values()
               for side in _SIDES for item in ("value", "tendency"))


@seam("lateral_outflow.hold_frame")
def hold_frame(value, tendency, t, out, out_t) -> None:
    """The frame's own words at the step's time."""
    out[...] = value + t*tendency
    out_t[...] = tendency


def serve(state, cfg, interval, dtbc, key):
    """The tables of ``interval`` at ``dtbc`` with the outflow rule, evaluated once per step."""
    from gpuwm.ingest import lateral_bc
    resident = state._lateral_boundary_device
    if resident.outflow_key == key:
        return resident.outflow_interval
    domain = getattr(state.lateral_boundaries, "domain_shape", None)
    if domain is None and getattr(state.lateral_boundaries, "seam_sides", ()):
        # Named breakage: the wind profile would be read on the row the window gives, not the domain (shape_row).
        raise ValueError("these boundary tables are of a part of a domain and do not say how large the domain is "
                         "(LateralBoundaries.domain_shape)")
    fields = resident.outflow_fields
    if fields is None or tuple(fields) != tuple(interval.fields):      # a series may gain or lose a species
        size = max(table_values(interval), *map(table_values, resident.intervals))
        packed = lateral_bc._lbc_scratch(state, (size,), _SLOT)
        if _SLOT not in resident.scratch_slots:
            resident.scratch_slots.update((_SLOT, _WEIGHT_SLOT, _SHAPE_SLOT))
            resident.device_nbytes += int(packed.nbytes)
        fields, offset = {}, 0
        for name, field in interval.fields.items():
            sides = {}
            for side in _SIDES:
                shape = getattr(field, side).value.shape
                size = int(np.prod(shape))
                sides[side] = lateral_bc._DeviceSideBoundary(
                    packed[offset:offset + size].reshape(shape),
                    packed[offset + size:offset + 2*size].reshape(shape))
                offset += 2*size
            fields[name] = lateral_bc._DeviceFieldBoundary(**sides)
        resident.outflow_fields = fields
        resident.outflow_interval = lateral_bc._DeviceBoundaryInterval(MappingProxyType(fields))

    def pair(tables, name, side):
        side_table = getattr(tables[name], side)
        return side_table.value, side_table.tendency

    from gpuwm.core.kernels import get_kernel

    def launch(entry, pointers, scalars, count):
        get_kernel("lbc_outflow", entry)(((count + _THREADS - 1)//_THREADS,), (_THREADS,), (*pointers, *scalars))

    evaluate(state, cfg, names=tuple(interval.fields),
             table=lambda name, side: pair(interval.fields, name, side),
             served=lambda name, side: pair(fields, name, side),
             weights=lateral_bc._lbc_scratch(state, (4, weight_values(cfg)), _WEIGHT_SLOT),
             shape=lateral_bc._lbc_scratch(state, (shape_values(cfg),), _SHAPE_SLOT),
             width=int(interval.fields["mu"].west.value.shape[-1]), dtbc=dtbc,
             seams=lateral_bc._relax_side_mask(state.lateral_boundaries),
             thb_3d=state.thb.ndim == 3, launch=launch, join=_launch_joined if _joins() else None,
             domain=domain)
    resident.outflow_key = key
    return resident.outflow_interval


def evaluate(state, cfg, *, names, table, served, weights, shape, width, dtbc, seams, thb_3d, launch, join=None,
             domain=None) -> None:
    """Write the served tables of one step from the frames and the step's start state.

    ``table(name, side)`` and ``served(name, side)`` give a side's (value, tendency) arrays,
    ``launch(entry, pointers, scalars, count)`` runs one kernel over ``count`` threads: a single run and a
    packed member batch differ in those three only.  ``join(sides)`` runs the columns of every side in one launch; the
    weights of all sides then stand at once, a row of ``weights`` for each.  ``domain`` is the (rows, columns) of the
    domain when ``state`` is a tile's window of it.
    """
    from gpuwm.core import constants as c
    from gpuwm.ingest import lateral_bc

    nz, ny, nx = int(cfg.nz), int(cfg.ny), int(cfg.nx)
    i4, f4 = np.int32, np.float32
    zone = int(cfg.spec_zone)
    donor = min(max(zone, int(cfg.relax_zone)), width - 1)
    t, dt = f4(dtbc), f4(lateral_bc.lateral_boundary_clock_dt(cfg))
    owns = {name: bool(seams & bit) for name, bit in lateral_bc._RELAX_SIDE_BITS}
    moist = "qv" in names and state.qv is not None
    grid = (i4(nz), i4(ny), i4(nx))

    def hold(name, side):
        (value, tendency), (out, out_t) = table(name, side), served(name, side)
        hold_frame(value, tendency, t, out, out_t)

    def numbers(code, side):
        return (ny if code < 2 else nx, i4(int(owns[_ENDS[side][0]]) + 2*int(owns[_ENDS[side][1]])), table("mu", side),
                weights if join is None else weights[code])

    def weigh(code, side):
        along, corners, mu, weight = numbers(code, side)
        launch("edge_outflow_weight",
               (state.u, state.v, *table("u", side), *table("v", side), *mu, state.mub2d,
                state.msfu, state.msfv, state.c1h, state.c2h, weight),
               (*map(f4, RAMP_M_S), t, i4(state.has_msf), i4(code),
                i4(donor), corners, i4(along), i4(width), *grid),
               nz*along)

    def columns(code, side):
        along, corners, mu, weight = numbers(code, side)
        # A dry run passes the mass tables where vapour's would be; the kernel reads neither.
        vapour = "qv" if moist else "mu"
        return ((weight, *table("theta", side), *table("phi", side), *mu, *table(vapour, side),
                 *served("theta", side), *served("phi", side), *served("mu", side), *served(vapour, side),
                 state.mub2d, state.mup, state.thb, state.thp, state.php, state.qv if moist else state.thp,
                 state.c1h, state.c2h, state.c1f, state.c2f, state.dnw),
                (f4(state.p_top), f4(c.RD/c.P0), f4(1.0/c.P0), f4(c.CV/c.CP), f4(c.RVOVRD),
                 *map(f4, REACH_ETA), *map(f4, STEP_PA),
                 t, dt, i4(moist), i4(thb_3d), i4(getattr(cfg, "use_theta_m", 0) or 0),
                 i4(code), i4(donor), i4(zone), corners, i4(along), i4(width), *grid),
                along*width)

    def winds_and_scalars(code, side):
        along, corners, mu, weight = numbers(code, side)
        mass = (*mu, served("mu", side)[0])
        deep = shape_row(code, width, donor, (ny, nx), domain)
        launch("edge_wind_shape",
               (state.u, state.v, *table("u", side), *table("v", side), *mu, state.mub2d,
                state.msfu, state.msfv, state.c1h, state.c2h, state.dnw, shape),
               (*map(f4, SHAPE_ETA), f4(SHAPE_LIMIT), f4(CALM_M_S), t, i4(state.has_msf),
                i4(code), i4(donor), i4(deep), corners, i4(along), i4(width), *grid),
               nz*along)
        for kind, name in enumerate(("u", "v")):
            length = along + int((kind == 0) != (code < 2))
            launch("edge_outflow_wind",
                   (shape, *table(name, side), *mass, *served(name, side), state.mub2d, state.mup,
                    getattr(state, name), state.msfu if kind == 0 else state.msfv, state.c1h, state.c2h,
                    weight, state.dnw, state.thb, state.thp),
                   (t, dt, *map(f4, REACH_ETA), f4(STABLE_ETA), *map(f4, STABLE_K), i4(state.has_msf), i4(thb_3d),
                    i4(kind), i4(code), i4(donor), i4(zone), corners, i4(length), i4(along), i4(width), *grid),
                   nz*length*width)
        for name in names:
            if name in ("u", "v", "theta", "phi", "mu") or (name == "qv" and moist):
                continue
            field = getattr(state, name, None)
            if field is None or name == "w" or lateral_bc._is_chem_field(name):
                hold(name, side)        # chemistry has its own flow rule
                continue
            launch("edge_outflow_scalar",
                   (weight, *table(name, side), *mass, *served(name, side), state.mub2d, state.mup, field,
                    state.c1h, state.c2h),
                   (t, dt, i4(code), i4(donor), i4(zone), corners, i4(along), i4(width), *grid),
                   nz*along*width)

    sides = [(code, side) for code, side in enumerate(_SIDES) if owns[side]]
    for side in _SIDES:
        if not owns[side]:
            for name in names:
                hold(name, side)
    if join is None or len(sides) < 2:
        for code, side in sides:
            weigh(code, side)
            launch("edge_outflow_columns", *columns(code, side))
            winds_and_scalars(code, side)
    else:
        for code, side in sides:
            weigh(code, side)
        join([columns(code, side) for code, side in sides])
        for code, side in sides:
            winds_and_scalars(code, side)

    for x in ("west", "east"):
        for y in ("south", "north"):
            if owns[x] and owns[y]:
                launch("edge_outflow_corner",
                       (*served("u", x), *served("u", y), *served("v", y), *served("v", x)),
                       (dt, i4(x == "east"), i4(y == "north"), i4(donor), i4(zone), i4(width), *grid),
                       2*nz*width*width)


__all__ = ["POINTERS", "RAMP_M_S", "REACH_ETA", "SHAPE_ETA", "STABLE_ETA", "STABLE_K", "active", "applies", "evaluate", "planned", "serve",
           "shape_values", "storage_shapes", "table_values", "weight_values"]
