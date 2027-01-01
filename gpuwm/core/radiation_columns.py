"""Radiation over part of a window's columns, the others filled by the neighbours.

A domain in tiles ([tiles], tilestream.driver.TiledRun) steps window after
window, and windows overlap by twice the halo.  A radiation column is a
function of its own inputs at the start of the step, so a window takes the
columns an earlier window has computed from narrow bands on the card
(tilestream.window_bands) and computes the rest, one rectangle.  How an adapter
is given that rectangle is its row of :data:`ROADS`; an adapter without a row
computes the whole window, as before.

A split run ([devices], tilestream.ranks.RankedRun) steps each rank over its
compute window: the columns it owns plus a halo of its neighbours' columns.
Radiation is per column, so the halo columns of one rank's radiation call
compute the same words its neighbours compute for the columns they own, and
compute them again.  The rank's step instead runs inside :func:`rank_halo`,
and :func:`call_radiation` then asks the adapter for the owned columns only
and has the ranks hand each other the halo columns of every result array
before the driver reads the result (tilestream.radiation_halo).

Nothing changes without bands and without a rank halo: one card, a sequential
ranked step, a capture, or an adapter that cannot compute a column subset all
make the whole-window call exactly as before.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import fields as dataclass_fields

_RANK = ContextVar("gpuwm_radiation_rank_halo", default=None)


def active():
    """The rank halo the current step runs under, or ``None``."""
    return _RANK.get()


@contextmanager
def rank_halo(halo):
    """Run the block (one rank's step) under ``halo``; ``None`` runs it
    without one."""
    token = _RANK.set(halo)
    try:
        yield
    finally:
        _RANK.reset(token)


def call_radiation(radiation, *, atmosphere, fields, state, cfg, bands=None, key=None):
    """One radiation call: the owned columns and a halo exchange under an
    active rank halo that takes this adapter, the columns no earlier window has
    computed under ``bands`` (``key`` names the call), the whole window otherwise."""
    halo = _RANK.get()
    if halo is not None and halo.owns(radiation):
        return halo.call(radiation, atmosphere=atmosphere, fields=fields,
                         state=state, cfg=cfg)
    if bands is not None and road(radiation) and not _capturing():
        return _in_window(bands, key, radiation, atmosphere=atmosphere,
                          fields=fields, state=state, cfg=cfg)
    return radiation(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)


#: How an adapter is given part of a window.  "columns": it takes a list of
#: columns itself.  "crop": it is called on the rectangle, every field cut to
#: it.  The others compute the whole window: CAM (3) keeps absorptivities per
#: column between its calls, and Goddard (2, 5), Fu-Liou-Gu (7), GFDL (99), the
#: clear-sky proxy (90) and the relaxation (31) have not been proven on a part.
ROADS = {
    ("gpuwm.core.rrtmg_legacy", "RRTMGLegacyRadiation"): "columns",
    ("gpuwm.core.rrtmgp", "RRTMGPRadiation"): "crop",
    ("gpuwm.core.rrtm_lw", "RRTMLongwaveRadiation"): "crop",
    ("gpuwm.core.dudhia", "DudhiaShortwaveRadiation"): "crop",
    ("gpuwm.core.rrtm_lw", "RRTMDudhiaRadiation"): "crop",
    ("gpuwm.core.radiation_composition", "ComposedRadiation"): "crop",
}
#: The spectra a composed adapter calls in turn.
_SPECTRA = ("longwave_adapter", "shortwave_adapter")


def road(radiation):
    """``radiation``'s row of :data:`ROADS`, or ``None``: the whole window."""
    way = ROADS.get((type(radiation).__module__, type(radiation).__name__))
    if getattr(radiation, "_sw_diagnostic_sink", None) is not None:
        return None
    spectra = [getattr(radiation, name, None) for name in _SPECTRA]
    if any(item is not None and road(item) != "crop" for item in spectra):
        return None
    return way


def scheme_shares(cfg) -> bool:
    """Whether the radiation ``cfg`` selects computes part of a window."""
    from gpuwm.config import radiation_scheme_ids
    # The switch's own module: sparse_radiation needs CuPy, and a computer without it plans tiled runs too.
    from gpuwm.core.storm_scale_fast import sparse_radiation_enabled
    from gpuwm.physics_compat import RRTMG_VARIANT_LEGACY, rrtmg_variant
    ids = {int(i) for i in radiation_scheme_ids(cfg)}
    if not ids - {0} or not ids <= {0, 1, 4} or sparse_radiation_enabled():
        return False
    legacy = 4 in ids and rrtmg_variant(cfg) == RRTMG_VARIANT_LEGACY
    # A cut window has no aerosol optics of its own, and one composed adapter takes one way.
    return 1 not in ids if legacy else not getattr(cfg, "aer_ra_feedback", 0)


def result_arrays(result, shape):
    """Every array of a RadiationResult with the window's horizontal shape, by
    name (dict members as ``field/key``), each storage once."""
    arrays, seen = {}, set()

    def take(name, value):
        if getattr(value, "ndim", 0) < 2 or tuple(value.shape[-2:]) != tuple(shape):
            return
        place = getattr(getattr(value, "data", None), "ptr", None) or id(value)
        if place not in seen:
            seen.add(place)
            arrays[name] = value

    for item in dataclass_fields(result):
        value = getattr(result, item.name)
        if isinstance(value, dict):
            for key in sorted(value):
                take(f"{item.name}/{key}", value[key])
        else:
            take(item.name, value)
    return arrays


def _capturing() -> bool:
    import cupy as cp
    return bool(getattr(cp, "cuda", None) and cp.cuda.get_current_stream().is_capturing())


def _in_window(bands, key, radiation, **call):
    """The call over the columns no earlier window has computed; the others come from the bands."""
    shape = tuple(call["atmosphere"]["pressure"].shape[-2:])
    part = bands.part(key)
    if part.whole:
        result = radiation(**call)
    elif road(radiation) == "columns":
        with radiation.computing_columns(part.columns(shape[1])):
            result = radiation(**call)
    else:
        result = _on_rectangle(radiation, part.slices, shape, **call)
    arrays = result_arrays(result, shape)
    bands.join(arrays)
    return result


class _Cut:
    """A state whose fields are cut to the rectangle; everything else is the state's own."""

    def __init__(self, state, cut, shape):
        self._state, self._cut, self._shape = state, cut, shape

    def __getattr__(self, name):
        return self._cut(getattr(self._state, name))

    def scratch(self, shape, name, *args, **kwargs):
        return self._cut(self._state.scratch((*shape[:-2], *self._shape), name, *args, **kwargs))


def _cut_state(state, cut, shape):
    from gpuwm.core.cloud_fraction import _RadiationMoistureView
    if isinstance(state, _RadiationMoistureView):
        # The adapters know by this type that a cumulus cloud is in it already.
        return _RadiationMoistureView(_cut_state(state._state, cut, shape), cut(state.qc), cut(state.qi))
    return _Cut(state, cut, shape)


def _cut_adapter(radiation, cut, shape):
    """A copy of the adapter for the rectangle: its own latitudes, the same tables."""
    own = getattr(radiation, "cut_to", None)
    local = own(cut, shape) if own is not None else copy(radiation)
    local.latitude_deg, local.longitude_deg = cut(radiation.latitude_deg), cut(radiation.longitude_deg)
    for name in _SPECTRA:
        item = getattr(radiation, name, None)
        if item is not None:
            setattr(local, name, _cut_adapter(item, cut, shape))
    return local


def _count_call(radiation):
    spectra = [item for item in (getattr(radiation, name, None) for name in _SPECTRA) if item is not None]
    for item in spectra:
        _count_call(item)
    if not spectra and hasattr(radiation, "update_count"):
        radiation.update_count += 1


def _on_rectangle(radiation, slices, shape, *, atmosphere, fields, state, cfg):
    """``radiation`` on the rectangle ``slices`` of a window of ``shape``; the result has the window's shapes, and
    its other columns are for the caller to fill."""
    def cut(value):
        if isinstance(value, dict):
            return {key: cut(item) for key, item in value.items()}
        if tuple(getattr(value, "shape", ())[-2:]) == shape:
            return value[(..., *slices)]
        return value

    solved = _cut_adapter(radiation, cut, shape)(
        atmosphere=cut(dict(atmosphere)), fields=cut(dict(fields)), state=_cut_state(state, cut, shape), cfg=cfg)
    _count_call(radiation)
    small, made = tuple(s.stop - s.start for s in slices), {}
    return type(solved)(**{item.name: _spread(getattr(solved, item.name), small, slices, shape, made)
                           for item in dataclass_fields(solved)})


def _spread(value, small, slices, shape, made):
    """``value`` with every array of the rectangle's shape ``small`` in one of the window's ``shape``, each once
    (``made``).

    Not a function inside the caller: one that calls itself there holds itself and with it every array it made, until
    Python looks for such rings. Windows of 242 x 201 kept 95 MiB more after each radiation call that way, up to 380.
    """
    import cupy as cp
    if isinstance(value, dict):
        return {key: _spread(item, small, slices, shape, made) for key, item in value.items()}
    if tuple(getattr(value, "shape", ())[-2:]) != small:
        return value
    if id(value) not in made:
        made[id(value)] = out = cp.empty((*value.shape[:-2], *shape), value.dtype)
        out[(..., *slices)] = value
    return made[id(value)]
