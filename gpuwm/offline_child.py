"""Strict contracts for native offline parent-to-child downscaling.

This module is the file-facing half of gpuwm's CUDA-native ``ndown``
replacement.  It deliberately separates cheap metadata validation from the
later GPU interpolation/build transaction: an archived parent series must be
proved complete, geometrically identical, regularly ordered, and sufficiently
frequent before any child state is allocated.

Both gpuwm and stock-WRF history files are accepted.  The reader is closed
world for trajectory fields but tolerant of additional diagnostic variables.
Physics conversion is explicit.  In particular, active condensate may never
be paired with a fabricated zero number moment merely because the parent used
a different microphysics scheme.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence
import time

from gpuwm.config_authority import config_tables
from gpuwm import netcdf_bridge
from gpuwm.io import ncdata as netCDF4
import numpy as np

from gpuwm.explain import warn
from gpuwm.core import microphysics_transition as _mt
from gpuwm.core import portable_math as pm
from gpuwm.core.grid import (BaseState, compute_hybrid_coeffs,
                             finalize_vertical_coord, make_vertical_coord)
from gpuwm.core.nest_interp import register_nest, sint
from gpuwm.core.noahmp_libm import log1pf_array
from gpuwm.core.state import mu_at_u_faces, mu_at_v_faces
from gpuwm.core import constants as c
from gpuwm.vertical_remap import (
    dry_mass_edges,
    geopotential_thickness_per_mass,
    rebuild_geopotential,
    remap_interface_values,
    remap_layer_means,
    remap_receipt,
)
from gpuwm.ingest.lateral_bc import (
    BoundaryInterval,
    FieldBoundary,
    LateralBoundaries,
    SideBoundary,
    build_lateral_interval_from_sides,
    extract_lateral_side,
    record_built_end_frame,
)
# The SINT positive-definite fix-up, imported rather than re-spelled: the
# online nest lane owns the tolerance policy and the moment membership, and
# a second copy here would be free to drift from it.  Membership matters
# per scheme: P3's number moments ni/nr ARE members while its rime pair
# qir/qib -- small-magnitude mixing ratios -- is DELIBERATELY not
# (gpuwm/ingest/nest_init.py::POSITIVE_DEFINITE_MOMENTS and the comment
# above it), and both lanes get that answer from the one tuple.  The RK
# time-t seeding table is shared for the same reason: nest_init's pair
# list is the census the online lane's own gates iterate, and a re-spelled
# copy here is how NSSL's moment seeds and P3's qir0/qib0 would go
# missing on exactly one of the two birth paths.
from gpuwm.ingest.nest_init import (clamp_sint_undershoot_mapping,
                                    seed_rk_time_t_copies)
from gpuwm.io import npfiles


_TIME_FORMAT = "%Y-%m-%d_%H:%M:%S"
_REQUIRED_DYNAMICS = frozenset({
    "T", "U", "V", "W", "PH", "PHB", "MU", "MUB", "HGT",
    "P", "PB", "P_TOP", "ZNU", "ZNW", "QVAPOR",
})
_GEOMETRY_DIMS = (
    "west_east", "south_north", "bottom_top", "west_east_stag",
    "south_north_stag", "bottom_top_stag",
)
_GEOMETRY_ATTRS = (
    "DX", "DY", "MAP_PROJ", "TRUELAT1", "TRUELAT2", "STAND_LON",
    "MOAD_CEN_LAT", "CEN_LAT", "CEN_LON", "POLE_LAT", "POLE_LON",
    "HYBRID_OPT", "ETAC",
)
_STATIC_GEOMETRY_FIELDS = ("HGT", "XLAT", "XLONG", "MAPFAC_M", "ZNU", "ZNW")

_MASS_FIELDS = ("qv", "qc", "qr", "qi", "qs", "qg")
_WRF_TO_STATE = MappingProxyType({
    "QVAPOR": "qv", "QCLOUD": "qc", "QRAIN": "qr",
    "QICE": "qi", "QSNOW": "qs", "QGRAUP": "qg",
    "QNCLOUD": "nc", "QNRAIN": "nr", "QNICE": "ni",
    "QNSNOW": "ns", "QNGRAUPEL": "ng",
    # mp_physics=28 (Thompson aerosol-aware).  Transported scalars in WRF's
    # own Registry (Registry.EM_COMMON:3036,
    # ``scalar:qni,qnr,qnc,qnwfa,qnifa,qnbca``); QNCLOUD is already above
    # because Morrison declares the same name.  Only the names
    # ``_transported_source_fields`` asks for are ever read, so adding rows
    # here cannot change what any other scheme reads.
    "QNWFA": "nwfa", "QNIFA": "nifa",
    # mp_physics=50 (P3, one-category ice with prognostic riming).  The
    # rime MASS / rime VOLUME pair rides in the same 4-D ``scalar`` array
    # as the two number moments beside it (Registry.EM_COMMON:555/:557,
    # package ``moist:qv,qc,qr,qi;scalar:qni,qnr,qir,qib`` at :3038); its
    # qi/ni/nr rows are already above under the names Morrison and
    # Thompson declared first.  No radius rows: this map carries no
    # re_cloud/re_ice for ANY scheme, because effc/effi are per-call
    # diagnostics every scheme (P3 included, module_mp_p3.F:2280-2282)
    # rebuilds before reading, never inherited state.
    "QIR": "qir", "QIB": "qib",
    "QICE2": "qi2", "QNICE2": "ni2", "QIR2": "qir2", "QIB2": "qib2",
    # mp_physics=53 (P3 three-moment ice, :3041): its droplet number rides
    # QNCLOUD above; the advected ice moment (N*Z)**0.5 is QZI (:563).
    "QZI": "qzi",
    "QRIMEF": "qrimef",  # MP15: mass-weighted rime, transported with ice.
    # Hail of WSM7, WDM7, UDM and the one-moment Goddard scheme; NSSL,
    # Milbrandt-Yau and NTU read it by maps of their own.
    "QHAIL": "qh",
    # The CCN of WDM5, WDM7, UDM and FAST_SBM, one state field in all four.
    "QNCCN": "nn",
    # Eta Ferrier (mp=95) transports the total condensate.
    "CWM": "qt",
    # Ishmael (mp=55): a third ice category, and volume and habit of each.
    "QICE3": "qi3", "QNICE3": "ni3", "QVOLI": "qvoli", "QAOLI": "qaoli",
    "QVOLI2": "qvoli2", "QAOLI2": "qaoli2", "QVOLI3": "qvoli3", "QAOLI3": "qaoli3",
})

#: mp_physics=28 surface aerosol emission tendencies (# kg-1 s-1).  NOT
#: transported scalars: they are per-domain cross-step CONSTANTS, and the
#: offline child MUST inherit them from the parent rather than re-derive
#: them.  WRF's ``thompson_init`` fills ``nwfa2d`` at
#: module_mp_thompson.F:510 ONLY inside the "no initial CCN" branch
#: (:493); a child that inherits a parent's nonzero ``nwfa`` takes the
#: ``has_CCN = .TRUE.`` branch at :516-522 instead, which fills nothing.
#: So an offline mp=28 child built without these would run its entire
#: forecast with zero surface aerosol emission and nothing would raise.
#: This is the same argument, and the same resolution, that
#: ``gpuwm/ingest/nest_init.py`` already applies to the ONLINE nest lane,
#: which SINTs both fields on the mass stagger.
_AEROSOL_SURFACE_EMISSION_WRF = ("QNWFA2D", "QNIFA2D")
_AEROSOL_SURFACE_EMISSION_STATE = MappingProxyType({
    "QNWFA2D": "nwfa2d", "QNIFA2D": "nifa2d",
})


#: The two Ferrier schemes keep how rimed their ice is between steps, in
#: F_RIMEF_PHY: ``(ice mass, state field)``.  WRF never transports it under
#: these options and its history holds it.  A start without it takes all ice
#: as unrimed, which falls slower than the parent's.
_RIME_FACTOR = MappingProxyType({5: ("qi", "f_rimef"), 95: ("qs", "f_rimef_phy")})
_RIME = "F_RIMEF_PHY"


def edge_mass_of(name: str) -> str:
    """The mass a transported number, volume or moment belongs to; a mass is its own."""
    return {"qndrop": "qc", "qir": "qi", "qib": "qi", "qaoli": "qi",
            **{moment + k: "qi" + k for k in "23" for moment in ("ni", "qir", "qib", "qvoli", "qaoli")}}.get(
        name, "q" + name[-1] if name.startswith(("n", "qn", "qvol")) else name)


def _rimed_mass(raw, moisture, source_mp_physics) -> dict[str, np.ndarray]:
    """The parent's ice times its rime factor, to be interpolated as a mass.

    Averaged as a bare factor, one cell of heavy graupel beside clear air
    would pass half of its riming to a wisp of ice; MP15 moves it as a mass
    for the same reason.
    """
    row = _RIME_FACTOR.get(int(source_mp_physics))
    if row is None or _RIME not in raw:
        return {}
    from gpuwm.ingest import field_formula
    return {_RIME: field_formula.compute(
        "maximum(factor, 1) * ice", factor=raw[_RIME], ice=moisture[row[0]])}


def _rime_factor(rimed, ice, greatest: float, whole=None) -> np.ndarray:
    """The factor of the child's ice; ice-free air holds the schemes' own 1.

    ``greatest`` is the parent's largest.  Where it is only the largest under the child, ``whole`` gives the whole
    parent's, and is asked when a cell lies above the one under the child.
    """
    ice = np.asarray(ice, dtype=np.float32)
    held = ice > 0
    factor = np.asarray(rimed, dtype=np.float32) / np.where(held, ice, np.float32(1))
    if whole is not None and np.any(held & (factor > max(float(greatest), 1.0))):
        greatest = whole()
    return np.where(held, np.clip(factor, 1.0, max(float(greatest), 1.0)), 1.0).astype(np.float32)


def _surface_emission_rows(mp_physics) -> tuple[tuple[str, str], ...]:
    """The (wrfout name, state name) surface aerosol emission constants of a scheme.

    The aerosol-aware Thompson family (28, and 38 on top of it) carries the
    pair above; a named scheme carries what its capability row lists
    (TEMPO: ``nwfa2d`` alone, gpuwm.microphysics_schemes).  Every other
    scheme carries none.  The parent hands them on and the child cannot
    re-derive them (see :data:`_AEROSOL_SURFACE_EMISSION_WRF`).
    """

    from gpuwm.config import THOMPSON_AEROSOL_FAMILY
    from gpuwm.microphysics_schemes import scheme

    mp = int(mp_physics)
    if mp in THOMPSON_AEROSOL_FAMILY:
        return tuple(_AEROSOL_SURFACE_EMISSION_STATE.items())
    named = scheme(mp)
    if named is None:
        return ()
    by_state = {state: wrf for wrf, state in _AEROSOL_SURFACE_EMISSION_STATE.items()}
    return tuple((by_state[name], name) for name in named.surface_fields
                 if name in by_state)


_NSSL_WRF_TO_STATE = MappingProxyType({
    "QVAPOR": "qv", "QCLOUD": "qc", "QRAIN": "qr",
    "QICE": "qi", "QSNOW": "qs", "QGRAUP": "qg", "QHAIL": "qh",
    "QNDROP": "qndrop", "QNRAIN": "qnr", "QNICE": "qni",
    "QNSNOW": "qns", "QNGRAUPEL": "qng", "QNHAIL": "qnh",
    "QNCCN": "qnn", "QVGRAUPEL": "qvolg", "QVHAIL": "qvolh",
})
#: mp_physics=9 (Milbrandt-Yau).  A THIRD scheme-qualified map, for the
#: same reason the NSSL one above is a second: QHAIL and QNHAIL are
#: declared by both milbrandt2mom (Registry.EM_COMMON:3025,
#: ``scalar:qh,qnc,qnr,qni,qns,qng,qnh``) and nssl_2mom, and the two
#: schemes bind them to DIFFERENT state fields -- MY2's hail number is
#: ``nh``, NSSL's is ``qnh`` -- so one shared map could only be wrong for
#: one of them.  gpuwm/ingest/wrfinput.py already carries exactly these
#: rows for the same reason; this is the offline lane learning what the
#: root door knew (audit R-017).  The six number moments and the five
#: shared masses reuse the names Morrison and Thompson declared first.
_MY2_WRF_TO_STATE = MappingProxyType({
    "QVAPOR": "qv", "QCLOUD": "qc", "QRAIN": "qr",
    "QICE": "qi", "QSNOW": "qs", "QGRAUP": "qg", "QHAIL": "qh",
    "QNCLOUD": "nc", "QNRAIN": "nr", "QNICE": "ni",
    "QNSNOW": "ns", "QNGRAUPEL": "ng", "QNHAIL": "nh",
})
#: mp_physics=16 (WDM6, Registry.EM_COMMON:3031, ``scalar:qnn,qnc,qnr``).
#: The FOURTH scheme-qualified map, for the reason the NSSL and MY2 ones
#: exist: QNCCN is published by WDM6 (its CCN reservoir, state ``nn``) and
#: by NSSL (``qnn``), and the two bind to different state fields.  The six
#: masses and the warm-rain number pair reuse the generic names.  This
#: row is what gpuwm/ingest/wrfinput.py::MOISTURE_MAP already carries for
#: the root door; until it landed here the offline lane refused every
#: WDM6 parent for want of it.
_WDM6_WRF_TO_STATE = MappingProxyType({
    "QVAPOR": "qv", "QCLOUD": "qc", "QRAIN": "qr",
    "QICE": "qi", "QSNOW": "qs", "QGRAUP": "qg",
    "QNCLOUD": "nc", "QNRAIN": "nr", "QNCCN": "nn",
})



def _scheme_wrf_to_state(source_mp_physics: int) -> Mapping[str, str]:
    """The wrfout-name -> state-field map for one parent scheme.

    Four schemes need their own: QHAIL/QNHAIL/QNCCN are declared by more
    than one WRF package and bind to different state fields in each, so a
    single shared map could only be right for one of them.  Everything
    else reads the generic map, whose rows are the names Morrison,
    Thompson and P3 declared.  Dispatching here rather than at each call
    site is what kept mp=9 out of the lane after the NSSL map landed
    (audit R-017).
    """

    source_mp = int(source_mp_physics)
    if source_mp == 18:
        return _NSSL_WRF_TO_STATE
    # Thompson graupel-hail (mp=38) and TEMPO (900) publish their graupel
    # volume under NSSL's name, QVGRAUPEL, and keep it in a state field of
    # their own: ``qvolg`` for 38 (WRF's thompsongh package), ``volg`` for
    # TEMPO (gpuwm/io/history_layout.py).  The one table that says which is
    # gpuwm.boundary_fields.HANDOVER_GRAUPEL_MOMENTS, which the start and
    # the ring already read; every other name is the generic map's.
    from gpuwm.boundary_fields import graupel_volume_field
    volume = graupel_volume_field(source_mp)
    if volume is not None:
        return MappingProxyType({**_WRF_TO_STATE, "QVGRAUPEL": volume})
    if source_mp == 9:
        return _MY2_WRF_TO_STATE
    if source_mp == 16:
        return _WDM6_WRF_TO_STATE
    if source_mp == 56:
        from gpuwm.io.wrf_output_schema import NTU_OUTPUT_FIELDS
        return MappingProxyType({**_MY2_WRF_TO_STATE,
                                 **{row.netcdf_name: name for name,row in NTU_OUTPUT_FIELDS.items()}})
    return {**_WRF_TO_STATE, "RIMI": "rimi"} if source_mp == 13 else _WRF_TO_STATE


#: Parent microphysics schemes this offline-child route can carry.
#:
#: NOT a profile whitelist: the child's hydrometeor reading is written
#: against the transported species of each scheme, and a parent outside
#: the set has no field map to read it with.  DERIVED from the physics
#: registry's per-option ``consumers.offline_child`` rows (``same_scheme``),
#: so admitting a scheme is one row in tools/build_registry.py and never a
#: literal here; a refused row names its defect.  mp=16 (WDM6) joined the
#: set when the field map learned its scheme-qualified QNCCN row
#: (:data:`_WDM6_WRF_TO_STATE`); every other ported scheme was already in.
def _offline_child_mp_physics() -> frozenset[int]:
    from gpuwm.physics_registry import consumer_rows_by_selector

    return frozenset(
        int(mp) for mp, row in
        consumer_rows_by_selector("microphysics", "offline_child").items()
        if row.get("same_scheme") is True)


def offline_child_refusal(mp_physics: int) -> str | None:
    """Why a same-scheme parent of ``mp_physics`` is refused, or ``None``."""

    from gpuwm.physics_registry import consumer_rows_by_selector

    row = consumer_rows_by_selector("microphysics", "offline_child").get(
        int(mp_physics))
    if row is None:
        return (f"mp_physics={mp_physics} is not an implemented microphysics "
                "option in gpuwm/physics_registry_v2.json")
    return None if row.get("same_scheme") is True else row.get("refusal")


OFFLINE_CHILD_MP_PHYSICS = _offline_child_mp_physics()

#: The schemes a CROSS-scheme offline conversion has a contract for, at
#: either end of the edge: every parent this lane can read whose mixed
#: nest edge the online transition kernel ports
#: (gpuwm/core/microphysics_transition.PORTED_MP_PHYSICS).  The offline
#: conversion IS the online one -- the same ``resolve_microphysics_transition``
#: contract and the same ``microphysics_edge_field`` kernel, run on the
#: archived parent's own grid before the horizontal interpolation, in the
#: online lane's order (``TRANSITION_ORDER``) -- so the set is derived from
#: that tuple rather than re-spelled, and a scheme ratified online is
#: admitted offline in the same change.  What is NOT in it is mp=0: a
#: microphysics-off domain carries no hydrometeor inventory to close an
#: edge over, and the online code has no contract for a 0->X or X->0 edge
#: either (its import-time registry check cites exactly that absence).
PARENT_SCHEME_CONTRACT = (
    OFFLINE_CHILD_MP_PHYSICS & frozenset(_mt.PORTED_MP_PHYSICS))


def offline_cross_scheme_refusal(
        source_mp_physics: int, target_mp_physics: int) -> str | None:
    """The one refusal a mixed offline edge can still meet, or ``None``.

    A same-scheme edge is never refused here.  A mixed edge is refused
    only when one end has no hydrometeor contract at all: mp=0 transports
    vapour (and, on a gpuwm tape, the warm-rain pair) and no scheme-owned
    species, so there is no mass to diagnose a target's moments from and
    nothing for a target of 0 to receive -- the online nest edge has no
    closure for it and this lane runs the online closure, so it refuses
    the same edge for the same reason rather than inventing one.
    """

    source_mp, target_mp = int(source_mp_physics), int(target_mp_physics)
    if source_mp == target_mp:
        return None
    outside = sorted({source_mp, target_mp} - PARENT_SCHEME_CONTRACT)
    if not outside:
        return None
    mp = outside[0]
    same = offline_child_refusal(mp)
    same_clause = (
        f"Same-scheme {mp} -> {mp} downscaling IS supported; " if same is None
        else f"Same-scheme {mp} -> {mp} downscaling is refused as well ({same}); ")
    why = (
        "A microphysics-off domain transports no scheme-owned "
        "hydrometeor species, so a target's number moments and rimed "
        "categories cannot be diagnosed from it and a target of 0 has no "
        "state to receive them; the online nest edge "
        "(gpuwm/core/microphysics_transition.PORTED_MP_PHYSICS) ports no "
        "such closure and this lane runs that closure rather than a second "
        "one.  " if mp == 0 else
        "The online nest edge "
        "(gpuwm/core/microphysics_transition.PORTED_MP_PHYSICS) has no "
        f"conversion to or from mp_physics={mp}, and this lane runs that "
        "conversion rather than a second one.  ")
    return (
        f"offline cross-physics conversion across the mp_physics="
        f"{source_mp} -> {target_mp} edge is REFUSED: mp_physics={mp} "
        "has no microphysics-transition contract at either end of a mixed "
        f"edge.  {why}{same_clause}the "
        "schemes a cross-scheme edge converts between are "
        + ", ".join(str(value) for value in sorted(PARENT_SCHEME_CONTRACT))
        + ".")


def _require_cross_scheme_contract(source_mp_physics: int,
                                   target_mp_physics: int) -> None:
    refusal = offline_cross_scheme_refusal(source_mp_physics, target_mp_physics)
    if refusal is not None:
        raise OfflineChildContractError(refusal)


class OfflineChildContractError(ValueError):
    """The archived parent cannot safely force the requested child."""


#: The owner file a downscale holds inside the output folder it claimed.
#: It names the process writing the folder; a second downscale aimed at
#: the same folder finds it and refuses instead of writing beside it.
OUTPUT_OWNER_NAME = ".gpuwm-output.owner"


def output_owner_path(path) -> Path:
    """Where the owner file of output folder ``path`` lives."""

    return Path(path) / OUTPUT_OWNER_NAME


def _output_entries(path: Path) -> list[str]:
    return sorted(child.name for child in path.iterdir()
                  if child.name != OUTPUT_OWNER_NAME
                  and not child.name.startswith(OUTPUT_OWNER_NAME + "."))


def reserve_output_root(path, *, flag: str = "--out") -> Path:
    """Claim one child-run output directory, in words when it cannot.

    A downscale never merges into a directory that already holds a run:
    the ``report.json`` it publishes has to describe ONE run, and the
    frame series beside it has to be that run's.  ``mkdir(exist_ok=
    False)`` enforces that, but its ``FileExistsError`` reached the
    reader as a traceback whose last line was a Windows error number --
    at exit 1, from a command that had already printed a refusal moments
    earlier.  The person re-running with the same output directory gets
    one sentence naming the directory, what it holds, and the two ways
    out instead.

    An EMPTY directory is adopted, not refused: it carries no frames to
    merge with and no receipt to overwrite, so refusing it prevents
    nothing.  ``flag`` is the flag the caller actually typed -- the two
    doors onto this route spell it ``--out`` and ``--outdir``.
    """

    from gpuwm import ownership

    path = Path(path)
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        try:
            held = _output_entries(path)
        except OSError as probe_error:
            # Not the empty-directory case at all: the entry exists and
            # cannot be read as a directory (a plain file under that
            # name, a symlink with no destination).  This function's
            # whole subject is turning an OS-level exception into a
            # sentence, so the probe must not become the one that
            # escapes.
            detail = (getattr(probe_error, "strerror", None)
                      or str(probe_error))
            raise OfflineChildContractError(
                f"{flag} {path} exists but is not a directory this run can "
                f"claim: {detail}.  Pass a {flag} that names a directory "
                f"path, or remove {path} first.") from probe_error
        if held:
            raise OfflineChildContractError(
                f"{flag} {path} already holds a child run's output "
                f"({', '.join(held)[:120]}), and a downscale never writes "
                f"into a directory it did not create -- the report.json it "
                f"publishes has to describe one run, and the frames beside "
                f"it have to be that run's.  Pass a new {flag}, or remove "
                f"{path} first.") from error
    # ONE owner, whether this call created the folder or adopted an empty
    # one.  Two downscales started together used to both pass the checks
    # above (one created the folder, the other found it empty and adopted
    # it), then wrote the same outputs, and one's cleanup deleted the
    # other's child.toml.  The owner file is created exclusively, so
    # exactly one of them holds it; the other is told who does.
    try:
        claim = ownership.claim(output_owner_path(path),
                                purpose="downscale output")
    except ownership.OwnershipError as error:
        raise OfflineChildContractError(
            f"{flag} {path} is in use by "
            f"{ownership.describe_holder(error.holder)}, which is writing "
            f"a child run into it.  Wait for that run to finish, or pass "
            f"a new {flag}." + ownership.recovery_words(error)) from None
    except OSError as error:
        detail = getattr(error, "strerror", None) or str(error)
        raise OfflineChildContractError(
            f"{flag} {path} cannot be claimed for this run: {detail}.  "
            f"Pass a {flag} in a folder you can write to.") from None
    try:
        held = _output_entries(path)
    except OSError:
        held = []
    if held:
        # Written between the check above and the claim (or left by a
        # run whose owner has since died): still not ours to merge into.
        claim.release()
        raise OfflineChildContractError(
            f"{flag} {path} already holds a child run's output "
            f"({', '.join(held)[:120]}), and a downscale never writes "
            f"into a directory it did not create -- the report.json it "
            f"publishes has to describe one run, and the frames beside "
            f"it have to be that run's.  Pass a new {flag}, or remove "
            f"{path} first.")
    return path.resolve()


#: The one sentence that says why an offline downscale child's ROOT has to
#: take specified boundaries.  Spelled ONCE, here, and raised by
#: :func:`require_offline_child_root_forcing`, which every door onto this
#: route calls: plan review (``gpuwm downscale``), admission
#: (``gpuwm.offline_child_run.run``) and the state builder below.  It used
#: to be open-coded twice, in two different wordings, in two of those three
#: places and in NEITHER plan-review door, so the same configuration was
#: turned away with one sentence after a run had started and with another
#: after the whole parent archive had been interpolated.
OFFLINE_CHILD_ROOT_FORCING_REFUSAL = (
    "the offline route forces this domain from an external LBC mirror, so "
    "the run's root must take specified boundaries (specified = true, "
    "nested = false); specified = false or nested = true would leave the "
    "root with no Davies forcing and it would drift freely off the "
    "archive.  Sub-nests of this child are declared as domains in an "
    "experiment TOML, not by flipping nested on the root."
)


def require_offline_child_root_forcing(cfg):
    """Refuse a root the archived parent cannot force.  Returns ``cfg``.

    The rule is about the RUN'S ROOT, which is the only domain this route
    integrates: it is forced entirely from the archived parent, so it needs
    Davies relaxation on its own lateral boundaries.  A child tree is
    declared as domains in an experiment TOML; flipping ``nested`` on this
    config would only remove the forcing the route depends on.
    """

    if not cfg.specified or cfg.nested:
        raise OfflineChildContractError(OFFLINE_CHILD_ROOT_FORCING_REFUSAL)
    return cfg


#: The override sentences this process has already said.  Keyed by the
#: sentence itself, which carries the config path and both of the values
#: that disagreed, so a different file or a different disagreement is a
#: different key and still speaks.
_RESOLUTION_OVERRIDES_SAID: set = set()


def _warn_resolution_once(action: str, *, why: str) -> None:
    """Say one flag-over-file override once, however many doors reach it.

    Rule of this route: one resolution function, both doors call it, so
    plan review and admission cannot answer differently.  The cost is that
    on a real run the SAME sentence is reached twice in one process -- once
    while the plan is reviewed and once while the run is admitted -- and
    the published contract is that a disagreement earns ONE warning naming
    both values.  Printing it twice would make the record disagree with the
    documentation and read, to someone watching stderr, like two separate
    overrides.  So the sentence is said the first time it is reached and is
    silent after; the plan document already holds it (the observer that
    fills ``downscale-plan.json``'s ``warnings`` is attached around the
    whole command).

    Deduplicated on the normalized sentence, which is what
    :func:`gpuwm.explain.warn` prints, so the key and the line cannot drift,
    and the set spans exactly one command because
    :func:`reset_resolution_notices` empties it as that command opens.
    """

    action = " ".join(str(action).split())
    if action in _RESOLUTION_OVERRIDES_SAID:
        return
    _RESOLUTION_OVERRIDES_SAID.add(action)
    warn(action, why=why)


def reset_resolution_notices() -> None:
    """Forget the override sentences already said, as a command opens.

    The published contract is one warning per INVOCATION however many
    doors resolve the same configuration, not one per process.  The set
    above is module state, so without this a second ``gpuwm downscale``
    in one process, over the same file and the same flag, would override
    the same written statement in silence: the same defect this route was
    repaired for, moved one level up.  ``downscale_main`` calls this
    first, so the set covers exactly one command, plan review and the run
    admission it dispatches to share it, and the next command starts from
    silence.
    """

    _RESOLUTION_OVERRIDES_SAID.clear()


def resolve_child_streaming_options(child_config_path, flag_mode, vram_gib=None):
    """The ``[tiles]`` options the child actually integrates under.

    ONE resolution rule for the two doors onto this route, so plan review
    and the runner cannot answer differently about one configuration:

    * no flag -> whatever the child config declares;
    * the config has NO ``[tiles]`` table (the shared OFF object) -> the
      flag, written into the run and printed at plan review;
    * both, and they agree -> a no-op;
    * both, and they disagree -> the flag wins as the later and more
      specific statement, and one warning names both modes.  A file that
      spells ``[tiles]`` mode = "off" out loud has declared a mode, so
      ``--tiles on|auto`` beside it is a disagreement and earns that
      warning; only the absence of the table is silence.
    * they disagree AND the file pins knobs the flag's mode cannot carry
      -> those knobs leave with the mode that could carry them, and the
      SAME one warning names them and both ways of keeping them.

    ``vram_gib`` (``--tiles-vram-gib``) sets the budget of whichever table
    that is and leaves the rest; where neither names tiles it turns them on.

    ``[tiles]`` binds no restart identity (``gpuwm.core.streaming
    .identity_payload_entry`` returns nothing for it), so a mode
    disagreement is not a breakage to refuse over; it is a choice to
    resolve and say out loud.  The sibling front door
    (``gpuwm.prepared_single_domain_forecast``) resolves the same
    disagreement in the same direction but NOT by the same test: it asks
    ``declared is not None and declared.enabled and declared != tiles``,
    so an experiment that spells ``[tiles] mode = "off"`` out loud is
    still replaced there without a word.  The identity test below is what
    keeps silence and an explicit off apart; that door needs the same one.
    """

    from gpuwm.config import load_streaming_options
    from gpuwm.core.streaming import OFF, StreamingOptions

    supplied = load_streaming_options(child_config_path)
    if vram_gib is not None:
        from dataclasses import replace
        from gpuwm.tiles_flags import budget_bytes, effective_mode
        try:
            mode = effective_mode(flag_mode, vram_gib)
            budget = budget_bytes(vram_gib)
        except ValueError as error:
            raise OfflineChildContractError(str(error)) from error
        if flag_mode is None and supplied.enabled:
            mode = None
        return replace(resolve_child_streaming_options(child_config_path, mode),
                       vram_budget_bytes=budget)
    if flag_mode is None:
        return supplied
    mode = str(flag_mode)
    # IDENTITY, not equality.  ``load_streaming_options`` returns the
    # shared OFF object for a file with NO ``[tiles]`` table at all, and
    # builds a fresh object for a file that HAS one -- including a file
    # that spells ``[tiles]`` mode = "off" out loud, which is a legal,
    # documented spelling and compares EQUAL to OFF.  Under ``==`` an
    # explicit mode = "off" read as "the config declares nothing" and
    # ``--tiles on|auto`` replaced it in silence: no warning on stderr and
    # no trace in the plan document that the user's own statement had been
    # overridden.  ``is`` keeps the two apart, so silence means silence and
    # an explicit off is a declaration the override has to name.
    if supplied is OFF:
        return StreamingOptions.from_mapping({"mode": mode}, source="--tiles")
    if supplied.mode == mode:
        return supplied
    # The whole table, rebuilt under the new mode and checked by the class that owns the rules.  A tiling pinned for
    # mode "on" leaves with that mode: the flag asks for the planner's own answer, or for no tiles.  THE BREAKAGE:
    # the flag was swapped into the file's table, which then refused the tiling the file itself had written, and no
    # edit of the file could clear it.  The one warning says which keys left and how to keep them.
    merged = supplied.to_mapping()
    merged["mode"] = mode
    source = f"--tiles {mode} over {child_config_path}"
    dropped = () if mode == "on" else tuple(
        name for name in ("tile_nx", "tile_ny", "nbuffers", "halo") if merged.get(name) is not None)
    merged.update(dict.fromkeys(dropped))
    try:
        resolved = StreamingOptions.from_mapping(merged, source=source)
    except ValueError as error:
        # Not reachable from the two flag values argparse admits, and
        # kept so that a widened flag can never land back on a bare
        # ValueError with no way out printed beside it.
        raise OfflineChildContractError(
            f"--tiles {mode} cannot be resolved against the [tiles] "
            f"block the child config {child_config_path} declares for "
            f"mode = '{supplied.mode}': {error}  Drop --tiles to run "
            "the mode and the block the file declares, or edit "
            f"[tiles] in that file to one mode = '{mode}' accepts."
        ) from error
    said = (
        f"--tiles mode = '{mode}' replaces the [tiles] mode = "
        f"'{supplied.mode}' the child config {child_config_path} declares; "
        "the flag is the later and more specific statement, and [tiles] "
        "binds no identity either way")
    why = ("Streaming is a promise that a domain integrated as one "
           "resident block and the same domain streamed from host RAM "
           "produce the same bytes, so the mode changes how the child "
           "runs and nothing it computes.  The rest of the block (tile "
           "size, buffers, store, write mode) is kept exactly as the "
           "file wrote it.")
    if dropped:
        keys = ", ".join(dropped)
        said = (
            f"--tiles mode = '{mode}' replaces the [tiles] mode = "
            f"'{supplied.mode}' the child config {child_config_path} "
            f"declares, and with it the {keys} that block pins for mode = "
            f"'{supplied.mode}'; the flag is the later and more "
            "specific statement, and [tiles] binds no identity either "
            "way.  Drop --tiles to keep the pinned tiling, or delete "
            f"{keys} from that file to let mode = '{mode}' plan one.")
        why = ("Streaming is a promise that a domain integrated as one "
               "resident block and the same domain streamed from host RAM "
               "produce the same bytes, so the mode changes how the child "
               f"runs and nothing it computes.  {keys} belong to mode = "
               "'on', which pins a tiling; 'auto' plans its own and its "
               "answer IS the planner's, so a pinned tile makes it stream "
               "a domain that fits and a pinned nbuffers reads back as a "
               "count nobody chose.  The rest of the block (store, write "
               "mode, budgets) is kept exactly as the file wrote it.")
    _warn_resolution_once(said, why=why)
    return resolved


def resolve_child_device_options(child_config_path, flag_count=None, *,
                                 tiles=None, log=None):
    """The ``[devices]`` split the child actually integrates under.

    ONE resolution rule for the two doors (the plan review and the runner),
    as for ``[tiles]``: the child config's ``[devices]`` table decides, and
    ``--devices N`` replaces its count (the later and more specific
    statement, said once).  A split beside an enabled ``[tiles]`` is refused
    by name, as on every other route: one domain has one road.

    Off (count 1, the default) is the object every config without the table
    already carries, so a child that never mentions ``[devices]`` resolves
    to exactly what it ran on before this door existed.
    """
    from gpuwm.config import load_device_options
    from gpuwm.core.devices import (DevicesRefused, override_device_count,
                                    validate_device_road)

    options = load_device_options(child_config_path)
    try:
        if flag_count is not None:
            options = override_device_count(
                options, int(flag_count),
                log=log or (lambda line: _warn_resolution_once(
                    line, why="[devices] binds no restart identity")))
        if tiles is None and options.enabled:
            # The file's own [tiles], when the caller resolved none: a
            # split and a streamed child cannot both be the road.
            from gpuwm.config import load_streaming_options
            tiles = load_streaming_options(child_config_path)
        validate_device_road(options, tiles, streams_over_cards=False)
    except DevicesRefused as error:
        raise OfflineChildContractError(str(error)) from error
    return options


def child_envelope_km(spacing_m, seconds):
    """Keep passing storms on fine or subhourly offline child boundaries.

    A cell crossing a 1.5 km edge between 15-minute samples is resolved by
    them, and the envelope would drop its hail with the cell.
    Keep the established coarse hourly protection.
    """
    from gpuwm.ingest.lateral_bc import RING_CELL_SCALE_M

    if spacing_m < 1500 or seconds < 3600 or seconds * 20 <= 4 * spacing_m:
        return 0.0
    return RING_CELL_SCALE_M / 1000


def has_child_edge_setting(path):
    """Check whether the child explicitly configured a boundary envelope."""
    return _child_file_value(path, "lbc_hydrometeor_envelope_km") is not None


def _child_file_value(path, key):
    """What the child's file writes for ``key``, or ``None`` where it leaves it out."""
    from gpuwm.config import _RUN_CONFIG_TABLES
    from gpuwm.config_authority import read_config_authority

    raw = config_tables(read_config_authority(path).payload)
    return next((raw[t][key] for t in _RUN_CONFIG_TABLES if key in raw.get(t, {})), None)


def child_mixing_config(cfg, path, parent_frame):
    """``(cfg, choice)``: the mixing length of a child whose file leaves ``mix_isotropic`` out.

    The experiment loader's rule (:func:`gpuwm.experiment.resolve_auto_mix_isotropic`)
    on the ladder this child runs: isotropic where ``km_opt`` 2 or 3 could
    otherwise amplify the shortest wave of w, WRF's 0 elsewhere.  A value the
    file writes stays, with the loader's own warning where it can do that.
    ``choice`` is the plan's record, ``None`` for a child the key does not act on.

    THE BREAKAGE THIS PREVENTS (28 Dec 2026): a child file without the key ran
    WRF's 0 at any spacing and nothing said so, while the same keys in an
    experiment ran 1.  A 100 m child with 600 m layers can reach 3.6 where
    the wave grows from 0.5 on, at any time step.
    """
    from dataclasses import replace

    from gpuwm.config import (EXPLICIT_HORIZONTAL_DIFFUSION_LIMIT, MIX_ISOTROPIC_AUTO,
                              anisotropic_w_mixing_ratio, auto_mix_isotropic_selection,
                              validate_run_config, warn_anisotropic_w_mixing)
    from gpuwm.core.grid import base_layer_depths

    if cfg.km_opt not in (2, 3):
        return cfg, None
    written = _child_file_value(path, "mix_isotropic")
    chosen = written is None or written == MIX_ISOTROPIC_AUTO
    choice = {"mix_isotropic": int(cfg.mix_isotropic), "chosen_by": "model" if chosen else "file"}
    if cfg.mix_isotropic != 0:
        return cfg, choice
    top, znw = parent_archive_p_top(parent_frame), cfg.eta_levels
    if znw is None and parent_frame is not None:
        with open_parent_history(parent_frame) as frame:
            znw = np.asarray(frame.variables["ZNW"][:], dtype=np.float64).reshape(-1)
    dz_max, ladder = float("inf"), "the parent's file names no model top, so the layer depths are unknown"
    if top is not None and znw is not None:
        dz_max, ladder = float(base_layer_depths(znw, cfg.hybrid_opt, cfg.etac, top).max()), ""
    where = f"the child of {path}"
    mixing = dict(km_opt=cfg.km_opt, mix_isotropic=0, mix_upper_bound=cfg.mix_upper_bound,
                  dx=cfg.dx, dy=cfg.dy, dz_max=dz_max)
    ratio = anisotropic_w_mixing_ratio(**mixing)
    choice["ratio"] = ratio
    if chosen and ratio is not None and ratio > EXPLICIT_HORIZONTAL_DIFFUSION_LIMIT:
        _warn_resolution_once(
            auto_mix_isotropic_selection(where=where, ratio=ratio),
            why="With mix_isotropic = 0 the vertical exchange coefficient is capped on the layer "
                "depth and then diffuses w over the horizontal spacing. Past 1/4 that inverts the "
                "shortest wave each step, past 1/2 it grows. A forecast's own loader chooses the same.")
        return (validate_run_config(replace(cfg, mix_isotropic=1)),
                {**choice, "mix_isotropic": 1})
    warn_anisotropic_w_mixing(where=where, ladder=ladder, forced=not chosen, **mixing)
    return cfg, choice


def child_mixing_operator(cfg, path):
    """The plan's record of ``diff_opt`` for a child without a boundary-layer scheme.

    ``None`` with a scheme, which does the vertical mixing itself.  A file that
    leaves the key out gets 2; a 1 it writes stays, as WRF has it, and is said:
    the breakage is a run that looks whole while nothing mixes its columns.
    """
    if cfg.bl_pbl_physics:
        return None
    if cfg.diff_opt == 1:
        _warn_resolution_once(
            "diff_opt = 1 without a boundary-layer scheme: no vertical mixing of heat, moisture or wind, no "
            "surface heat flux, evaporation or drag into the air"
            + (", and no source of TKE for km_opt = 2" if cfg.km_opt == 2 else ""),
            why="WRF runs those through diff_opt = 2 when bl_pbl_physics = 0. Write diff_opt = 2 in the "
                "child's file, or keep 1 if that is what you want to test.")
    written = _child_file_value(path, "diff_opt") is not None
    return {"diff_opt": int(cfg.diff_opt), "chosen_by": "file" if written else "model"}


def child_lake_config(cfg, *, lake_state=None, lake_state_path=None):
    """The child's config with the door's ``--lake-state`` choice, or as it was.

    A child binds its lakes at its own start like any cold start, and takes
    the choice its config holds (a derived child's is its parent's) unless the
    flag names another.  Plan review and the runner call this one function.
    """
    from dataclasses import replace

    from gpuwm.ingest.lake_state import lake_state_settings

    try:
        settings, _ = lake_state_settings(lake_state, lake_state_path)
    except ValueError as error:
        raise OfflineChildContractError(str(error)) from None
    return replace(cfg, **{key: value or "" for key, value in settings.items()}) if settings else cfg


def child_edge_config(cfg, path, seconds, *, edge_hold=None):
    """Resolve an omitted key against the actual archive, preserving numeric overrides."""
    from dataclasses import replace

    if edge_hold is not None:
        return replace(cfg, lbc_hydrometeor_envelope_km=edge_hold)
    if has_child_edge_setting(path):
        return cfg
    return replace(cfg, lbc_hydrometeor_envelope_km=child_envelope_km(
        min(cfg.dx, cfg.dy), seconds))


def child_edge_plan(cfg, seconds, *, announce=False, plan=None):
    import sys
    from gpuwm.ingest.lateral_bc import ring_cell_radius, ring_envelope_km

    km = ring_envelope_km(cfg)
    radius = ring_cell_radius(cfg)
    # A crossing-time advisory, not a claim about a particular storm.
    travel = 20 * seconds
    width = max(3000., 4 * min(cfg.dx, cfg.dy))
    if announce:
        action = (f"cap cloud and precipitation at their median over {km:g} km ({2*radius+1} columns)"
                  if radius else "take the parent's cloud and precipitation linearly (0 km hold)")
        if plan and plan.policy == "steering":
            action = ("use experimental steering to move cloud and precipitation with the wind where travel exceeds "
                      f"core width (0 km hold, tables every {plan.seconds:g} s)")
        if plan and plan.policy == "auto":
            action = ("use experimental two-way semi-Lagrangian transport where "
                      f"travel exceeds core width (0 km hold, tables every {plan.seconds:g} s)")
        print(f"Child edge at {cfg.dx:g} x {cfg.dy:g} m with {seconds:g} s parent "
              f"frames will {action}.", file=sys.stderr, flush=True)
        if travel > width:
            print(f"WARNING: A storm moving at 20 m/s travels {travel/1000:g} km between "
                  f"frames, farther than a {width/1000:g} km core is wide. Edge streaks "
                  "are possible. Use a shorter parent output interval.",
                  file=sys.stderr, flush=True)
    return dict(envelope_km=km, radius_columns=radius, parent_interval_seconds=seconds,
                **({"policy": plan.policy, "interval_seconds": plan.seconds} if plan else {}),
                key="lbc_hydrometeor_envelope_km", streak_risk=travel > width)


def child_condensate(cfg, fields):
    """Transported water and moments in the active nest inventory, excluding CCN and aerosols."""
    from types import SimpleNamespace
    from gpuwm.core.nest_fields import nest_field_kinds
    kinds = nest_field_kinds(SimpleNamespace(moist=cfg.moist, mp_physics=cfg.mp_physics))
    if "qv" not in kinds:
        return ()
    return tuple(n for n in kinds[kinds.index("qv") + 1:]
                 if n in fields and n not in {"nwfa", "nifa", "nn", "qnn"})


def serve_child_edge(boundaries, cfg, seconds, *, prepared_report=None):
    """Set the same condensate rule for full histories, strips and precomputed edges.

    A storm in two archive frames can keep raining out of the same
    columns between frames. Keep the parent on the specified ring so
    advection can carry the storm in. Inside that ring the child already
    settles the particles. Relaxing their mass and moments back towards
    the archive would replace them every step, even in still air.
    """
    from gpuwm import numerics, wrf_exact

    if prepared_report is None:
        boundaries, report = _measure_child_edge(boundaries, cfg, seconds)
    else:
        report = prepared_report
        if report["near_zero"]:
            from gpuwm.explain import tell
            from gpuwm.ingest.lateral_bc import edge_condensate_words
            tell(edge_condensate_words(report["near_zero"], "this run"))

    if (not wrf_exact.ENABLED and not numerics.is_strict()
            and getattr(cfg, "lbc_outflow", "model") == "model"):
        fields = child_condensate(cfg, boundaries.intervals[0].fields)
        if fields:
            boundaries = replace(boundaries, advected_condensate=frozenset(fields))
            report["advection_only"] = list(fields)
    return boundaries, report


def _measure_child_edge(boundaries, cfg, seconds):
    """Measure the actual FP32 outer rows before the first step, once per domain.

    Apply a nonzero envelope on the complete edge before any tile slices
    it (the root ring's rule,
    :func:`gpuwm.ingest.lateral_bc.hold_hydrometeor_ring_envelope`). Moments
    are diluted as their mass is in the same frame.
    """
    from dataclasses import replace
    import sys
    from gpuwm.ingest import field_formula, host_arrays
    from gpuwm.ingest.lateral_bc import _outermost_row

    report = child_edge_plan(cfg, seconds)
    radius = report["radius_columns"]
    names = child_condensate(cfg, boundaries.intervals[0].fields)
    sides = ("west", "east", "south", "north")
    source = np.zeros((len(names), len(sides)))
    served = np.zeros_like(source)
    intervals = []
    for iv in boundaries.intervals:
        duration = iv.end_seconds - iv.start_seconds
        # A continuation reads the same supplied archive beyond this run.
        # Clip the accounting window only, including a partial final step.
        span = max(0., min(duration, cfg.run_seconds - iv.start_seconds))
        if not span and not radius:
            intervals.append(iv)
            continue
        fields = dict(iv.fields)
        for i, name in enumerate(names):
            # Match both nr/nh and qnr/qnh naming conventions. Volume
            # moments use their own mass too. Other tracers limit themselves.
            mass = edge_mass_of(name)
            if mass not in names:
                mass = name
            held = {}
            for j, side in enumerate(sides):
                table = getattr(iv.fields[name], side)
                start = _outermost_row(table.value, side)
                total = 0.5*span*(
                    field_formula.total("maximum(start, 0)", start=start)
                    + field_formula.total("maximum(start + rate * span, 0)", start=start, span=np.float32(span),
                                          rate=_outermost_row(table.tendency, side)))
                source[i, j] += total
                if not radius:
                    served[i, j] += total
                    continue
                base = getattr(iv.fields[mass], side)
                kept, tendency = host_arrays.hold_ring(
                    base.value, base.tendency, side, radius, np.float32(duration),
                    *(() if name == mass else (table.value, table.tendency)))
                held[side] = SideBoundary(kept, tendency)
                start = _outermost_row(kept, side)
                served[i, j] += 0.5*span*(
                    field_formula.total("maximum(start, 0)", start=start)
                    + field_formula.total("maximum(start + rate * span, 0)", start=start, span=np.float32(span),
                                          rate=_outermost_row(tendency, side)))
            if held:
                fields[name] = FieldBoundary(**held)
        intervals.append(replace(iv, fields=fields, ring_prepared=True) if radius else iv)

    def fraction(a, b):
        return float(a/b) if b else None

    rows = {n: {s: fraction(a, b) for s, a, b in zip(sides, values, parents)}
            for n, values, parents in zip(names, served, source)}
    lost = [f"{n}/{s}" for n, row in rows.items() for s, f in row.items()
            if f is not None and f < 0.05]
    if lost:
        from gpuwm.explain import tell
        from gpuwm.ingest.lateral_bc import edge_condensate_words
        tell(edge_condensate_words(lost, "this run"))
    report.update(served_fraction_of_source_by_side=rows, near_zero=lost,
                  served_fraction_of_source={n: fraction(a.sum(), b.sum())
                                             for n, a, b in zip(names, served, source)})
    return replace(boundaries, intervals=tuple(intervals)), report


def resolve_child_run_config(child_config_path, *, child_levels=None, begun_with=None):
    """The child ``RunConfig`` the run is actually built on.

    ONE resolution rule for the two doors, as above.  ``child_levels`` is
    the ``--child-levels N[,STRETCH]`` or ``--child-eta-levels`` spec: absent, the file decides;
    present, the ladder it names replaces ``eta_levels``/``nz`` and
    ``validate_run_config`` is re-run so the config authority's own length
    and monotonicity sentences are the ones that speak.  A file that
    already named a DIFFERENT ladder is warned about, not refused: the
    flag is the later and more specific statement, and the warning says
    which ladder won.

    ``p_top``, ``hybrid_opt`` and ``etac`` are left inherited, which is
    what keeps ``gpuwm.vertical_remap.require_shared_column_basis``
    satisfied by construction.

    ``begun_with``: what stands over the file where a child is carried on:
    the settings a following child began with and the file does not name
    (:func:`gpuwm.io.restart_continuation.nest_settings`), or those an
    option beside ``--restart`` names.
    """

    from dataclasses import replace

    from gpuwm.config import load_config, validate_run_config

    # [devices] binds no RunConfig identity: it is resolved beside this
    # config by resolve_child_device_options, and the runner routes a split
    # child through the ranked road (gpuwm.offline_child_run).
    # "auto" is admitted: this route carries the label to the floor
    # (adapt_child_acoustics reads it with child_epssm_is_auto).
    cfg = load_config(child_config_path, accept_epssm_auto=True,
                      child_static=True)
    if begun_with:
        cfg = replace(cfg, **begun_with)
    cumulus = [f"{key} = {getattr(cfg, key)}" for key in ("cu_physics", "shcu_physics") if getattr(cfg, key, 0)]
    if cumulus and min(cfg.dx, cfg.dy) <= LES_CHILD_SPACING_M:
        _warn_resolution_once(
            f"{child_config_path} runs a cumulus scheme ({', '.join(cumulus)}) on {min(cfg.dx, cfg.dy):g} m cells",
            why="The scheme stands for updrafts a grid is too coarse to make, and this one makes them itself, so "
                "they count twice. Write 0 unless that is what you want to test.")
    if cfg.dfi_opt:
        # THE BREAKAGE: the child of a filtered run takes dfi_opt over with the other settings, no child runs a filter,
        # and nothing said so.
        _warn_resolution_once(
            f"{child_config_path} says dfi_opt = {cfg.dfi_opt}, and a child forecast runs no digital filter.",
            why="It starts from the parent's own frames, and a parent with dfi_opt was filtered before its first one.")
    if cfg.tslist and cfg.max_ts_locs and not Path(cfg.tslist).is_file():
        # The child took the setting over from its parent; the list may have stayed where the parent ran.
        _warn_resolution_once(
            f"{child_config_path} names a station list that is not there (tslist = {cfg.tslist!r}): the child "
            "writes no station files.",
            why="The name comes from the parent's checkpoint. Put the list there, or name it in the child's file.")
        cfg = replace(cfg, tslist="")
    # On the first relaxed row the Davies stencil's center weight is
    # fcx + 4*gcx = 9/(5*tau). A full step can reverse an isolated
    # mismatch above unit weight. This is an advisory, not a CFL limit.
    if (cfg.specified and cfg.relax_zone > 1
            and 0 < cfg.relax_timescale_s < 9 * cfg.dt / 5):
        _warn_resolution_once(
            f"{child_config_path} sets relax_timescale_s = "
            f"{cfg.relax_timescale_s:g} s with dt = {cfg.dt:g} s. "
            "The first relaxed row can overshoot the parent and "
            "destabilize the child. Check the grid spacing and step "
            "or set relax_timescale_s = 0 to use ten child steps.",
            why="The full-step center weight of the boundary relaxation "
                "exceeds one. The configured time scale is unchanged.")
    # Admission can precede opening the archive. A fine child always
    # defaults to zero, including on this configuration-only route.
    if min(cfg.dx, cfg.dy) < 1500:
        cfg = child_edge_config(cfg, child_config_path, 0.)
    if child_levels is None:
        from gpuwm.downscale import note_ladder_past_fast_levels

        note_ladder_past_fast_levels(cfg)
        return cfg
    # Imported here and not at module scope: ``gpuwm.downscale`` imports
    # this module, and the ladder generator plus its spec parser live
    # there beside the flag that spells them.
    from gpuwm.downscale import (_parse_child_levels, child_levels_words,
                                 note_ladder_past_fast_levels)

    # Never None here: _parse_child_levels answers None only for a None
    # spec, which the guard above already returned on, and every other
    # unreadable spec is a refusal it raises itself.
    ladder = _parse_child_levels(child_levels)
    if cfg.eta_levels is not None:
        declared = tuple(float(value) for value in cfg.eta_levels)
        if declared != tuple(ladder):
            _warn_resolution_once(
                f"{child_levels_words(child_levels)} replaces the "
                f"{len(declared) - 1}-level eta_levels ladder the child "
                f"config {child_config_path} declares with a "
                f"{len(ladder) - 1}-level one; the flag is the later and "
                "more specific statement, and the run and its restarts "
                "record the ladder that won",
                why="eta_levels binds the restart identity, so the "
                    "ladder written into the run is the ladder the "
                    "checkpoints are bound to.  p_top, hybrid_opt and "
                    "etac stay inherited from the archived parent, which "
                    "is what gives the two ladders coincident endpoints.")
    cfg = replace(cfg, eta_levels=tuple(ladder), nz=len(ladder) - 1)
    try:
        validate_run_config(cfg)
    except ValueError as error:
        # The config authority's own sentence, raised as this route's
        # refusal so one reader answers for a hand-written ladder and a
        # flag-built one alike.
        raise OfflineChildContractError(str(error)) from error
    note_ladder_past_fast_levels(cfg)
    return cfg


def child_epssm_is_auto(child_config_path) -> bool:
    """Whether the child config leaves ``epssm`` to the model.

    True where no ``[grid]``/``[dynamics]``/``[run]`` table names it or
    one names ``"auto"`` or ``{ auto = VALUE }``, which retains a derived
    parent's numeric setting and its model-choice label. The same rule
    the experiment loader applies to a
    ``[[domain]]`` (``ExperimentConfig.auto_epssm``), read off the same
    bytes :func:`resolve_child_run_config` loads.
    """

    from gpuwm.config import _RUN_CONFIG_TABLES, EPSSM_AUTO
    from gpuwm.config_authority import read_config_authority

    raw = config_tables(read_config_authority(child_config_path).payload)
    for table in _RUN_CONFIG_TABLES:
        entries = raw.get(table, {})
        if isinstance(entries, dict) and "epssm" in entries:
            choice = entries["epssm"]
            return choice == EPSSM_AUTO or (
                isinstance(choice, dict) and set(choice) == {EPSSM_AUTO})
    return True


def child_terrain_reading(frame_path, placement: "OfflineChildPlacement", *,
                          child_cfg):
    """The steepest slope of the terrain an offline child integrates.

    The child runs its parent's ``HGT`` carried onto its own grid by the
    SINT its initial state is built with (``terrain_policy``
    ``sint-parent-inherited``, :func:`interpolate_parent_initial_state`),
    on the map factors the same SINT carries down, so that is the ground
    read: the prepared doors read each domain's static ``HGT_M`` the same
    way (:func:`gpuwm.acoustic_adaptation.readings_from_static`).  Three
    two-dimensional fields of one frame, on the host, so the answer is
    known before the archive is interpolated.
    """

    from gpuwm.acoustic_adaptation import steepest_slope

    from gpuwm.child_inputs import terrain_readings

    names = ("HGT", "MAPFAC_U", "MAPFAC_V")
    with _ParentHistory(frame_path) as dataset:
        _prefetch_records(dataset, names)
        fields = {name: _read_record(dataset, name) for name in names}
    # Both doors still read the three fields and validate every value.
    # Only the interpolation and face search can be shared. Keep at most
    # one measurement, and do not retain large parent grids.
    readings = terrain_readings()
    if (readings is not None and isinstance(placement, OfflineChildPlacement)
            and sum(v.nbytes for v in fields.values()) <= 16 << 20):
        key = (placement, float(child_cfg.dx), float(child_cfg.dy), int(child_cfg.grid_id),
               tuple((v.shape, v.tobytes()) for v in fields.values()))
        reviewed = readings.pop(key, None)
        if reviewed is not None:
            return reviewed
    else:
        readings = None
    child = {
        name: sint(np.ascontiguousarray(value, dtype=np.float32),
                   placement.registration(
                       _INITIAL_FIELD_STAGGER.get(name, ""),
                       wrapper="interp"))
        for name, value in fields.items()}
    result = steepest_slope(
        child["HGT"], float(child_cfg.dx), float(child_cfg.dy),
        msfu=child["MAPFAC_U"], msfv=child["MAPFAC_V"],
        label=f"d{int(child_cfg.grid_id):02d}")
    if readings is not None:
        readings.clear()
        readings[key] = result
    return result


def adapt_child_acoustics(cfg, *, child_config_path, frame_path,
                          placement: "OfflineChildPlacement"):
    """The child config with the acoustic rule its own ground needs.

    ``(cfg, adaptation)``: the off-centering floor and the substep count
    (:func:`gpuwm.acoustic_adaptation.adapt_run_to_terrain`), read off
    the terrain the child integrates (:func:`child_terrain_reading`), the
    rule every prepared door applies to each of its domains.  An
    ``epssm`` the child config leaves to the model (unset or ``"auto"``,
    :func:`child_epssm_is_auto`) is raised to the floor; one it writes is
    the user's and is refused below the floor, remedy first.  Plan review
    and the runner both call this, so each line is said once per command
    (:func:`_warn_resolution_once`).
    """

    from gpuwm.acoustic_adaptation import adapt_run_to_terrain

    reading = child_terrain_reading(frame_path, placement, child_cfg=cfg)
    try:
        return adapt_run_to_terrain(
            cfg, reading, grid_id=int(cfg.grid_id),
            auto_epssm=child_epssm_is_auto(child_config_path),
            say=lambda sentence, why: _warn_resolution_once(
                sentence, why=why))
    except ValueError as error:
        raise OfflineChildContractError(str(error)) from error


#: What a downscaled child's own ``report.json`` calls the pipeline that
#: wrote it, on BOTH of its outcomes -- the run that reached its last
#: frame and the one whose fields stopped being finite.  One spelling,
#: used by the writer (:mod:`gpuwm.offline_child_run`) and by the reader
#: that decides whether a run directory holds a child at all
#: (:func:`gpuwm.resume.offline_child_run_at`), so the document can say
#: which route made it without either side keeping its own copy of the
#: string.
CHILD_REPORT_PIPELINE = "archived-parent-to-native-standalone-cuda-child"


#: The horizontal spacing, in metres, at or below which this tree calls a
#: child an LES rather than a very fine mesoscale run.  It is the tree's
#: own number and not a new one: ``docs/public/LES.md`` ships its nested
#: LES child at 250 m and calls that child "COARSE LES at the gray-zone
#: edge", and ``docs/public/GRAYZONE-NEST.md`` puts the gray zone between
#: roughly 2 km and that child.  At or below this spacing the grid
#: resolves the eddies a boundary-layer scheme exists to stand in for.
LES_CHILD_SPACING_M = 250.0

#: Where the numbers above are written down, quoted in the statement so a
#: reader can check the threshold rather than take it.
LES_CHILD_SPACING_SOURCE = "docs/public/LES.md"

#: The closures that mix in three dimensions, WRF's own ``km_opt``
#: spelling: 2 is the 1.5-order prognostic TKE scheme and 3 is 3-D
#: Smagorinsky.  1 and 4 are the two-dimensional operators, which under a
#: boundary-layer scheme leave the vertical entirely to that scheme.
#:
#: THIS TREE admits either three-dimensional one with
#: ``bl_pbl_physics = 0`` and no other way (``gpuwm.config``'s
#: ``validate_km_opt``): the vertical exchange pair of both is applied by
#: ``vertical_diffusion_2``, which is PBL-off gated, so with a scheme on
#: only the horizontal half of the selected closure would run.  WRF's
#: ``diff_opt = 2`` selects that metric-aware vertical exchange path;
#: ``diff_opt = 1`` selects model-coordinate horizontal diffusion.
LES_CHILD_THREE_DIMENSIONAL_CLOSURES = (2, 3)

#: The two-dimensional operators, which compute no vertical exchange pair
#: of their own.  Under a boundary-layer scheme they leave the vertical to
#: that scheme, which is a division of labour; with the scheme OFF they
#: leave nothing doing it, so a child carrying one of these and
#: ``bl_pbl_physics = 0`` mixes heat and moisture vertically by no route
#: at all.  ``km_opt = 0`` is deliberately absent: this tree admits it
#: only behind an acknowledgement the user writes out in full
#: (``gpuwm.config``'s ``KM_OPT_ZERO_ACK``), so that child was told.
LES_CHILD_NO_VERTICAL_MIXING_CLOSURES = (1, 4)


def check_fine_acoustics(cfg, initial, child_config_path):
    """The archive-only review cannot see the child's new ridges."""
    from gpuwm.acoustic_adaptation import adapt_run_to_terrain, steepest_slope

    fields = initial.fields
    reading = steepest_slope(fields["HGT"], float(cfg.dx), float(cfg.dy),
                             msfu=fields["MAPFAC_U"], msfv=fields["MAPFAC_V"],
                             label=f"d{int(cfg.grid_id):02d}")
    try:
        return adapt_run_to_terrain(
            cfg, reading, grid_id=int(cfg.grid_id),
            auto_epssm=child_epssm_is_auto(child_config_path),
            say=lambda sentence, why: _warn_resolution_once(sentence, why=why))
    except ValueError as error:
        raise OfflineChildContractError(str(error)) from error


def child_inherits_parent_levels(cfg, *, child_levels_spec,
                                parent_levels) -> bool:
    """Did anyone CHOOSE this child's vertical ladder, or is it the parent's?

    Three readings, in the order they settle the question, and the same
    three at the door and inside the runner so the two cannot disagree:

    * ``--child-levels`` was given, so the ladder was chosen -- whatever
      it came out as, someone asked for it;
    * the configuration declares no ``eta_levels`` at all, so the child
      is built on the parent's ladder (``docs/public/DOWNSCALE.md``:
      "without ``--child-levels`` the child keeps the parent's levels");
    * it declares one, so it is the parent's only if it is the same DEPTH
      as the parent tape's, which is the reading the parent archive can
      actually answer.  This is the arm a derived config lands on:
      ``_derive_child_run_config`` copies ``eta_levels`` from the parent
      verbatim along with everything else.
    """

    if child_levels_spec is not None:
        return False
    if getattr(cfg, "eta_levels", None) is None:
        return True
    return parent_levels is not None and int(parent_levels) == int(cfg.nz)


def les_child_regime(cfg, *, inherits_parent_levels: bool,
                     parent_levels: int | None = None) -> dict | None:
    """The LES-regime statement a sub-250 m child earns, or ``None``.

    ONE rule, read by the two places that need it: the downscale door
    says it before the run starts, and the non-finite refusal says it
    again when a run of that shape ends the way this shape ends.  A
    second copy of the arithmetic is how the door and the refusal come to
    disagree about what regime a child was in.

    It is a STATEMENT and not a refusal.  A child at this spacing on an
    inherited ladder is a run somebody may very well want -- the shipped
    nested LES child is exactly one -- and nothing here changes what the
    run does.  What it changes is that the reader is told which regime
    they asked for before they wait for it, instead of afterwards.

    ``inherits_parent_levels`` is the caller's answer to "did anyone
    choose this child's vertical ladder?", because only the caller knows:
    the door knows whether ``--child-levels`` was given and whether the
    resolved ladder is still the parent's, and the runner knows what the
    door resolved.  ``parent_levels`` is the parent archive's own level
    count when the caller has it, and only sharpens the sentence.

    Returns ``None`` when the child is coarser than
    :data:`LES_CHILD_SPACING_M`, and otherwise when ALL THREE of these
    are true of it -- there is nothing to say to a child that was
    configured for the regime it is running in:

    * it carries a vertical ladder of its own, so nobody handed it a
      parent's;
    * it does not run a 1-D boundary-layer scheme without a 3-D closure
      beside it (:data:`LES_CHILD_THREE_DIMENSIONAL_CLOSURES`); and
    * it is not left with no vertical mixing of heat or moisture at all,
      which is the scheme off and a two-dimensional closure
      (:data:`LES_CHILD_NO_VERTICAL_MIXING_CLOSURES`).

    The third condition is the one this function's own ``why`` text has
    always named and the rule once left out: an 83 m child on its own
    ladder with ``bl_pbl_physics = 0`` and ``km_opt = 4`` heard nothing,
    although by that text it has no vertical mixing by any route.
    """

    spacing = min(float(cfg.dx), float(cfg.dy))
    if spacing > LES_CHILD_SPACING_M:
        return None
    km_opt = int(getattr(cfg, "km_opt", 0) or 0)
    pbl = int(getattr(cfg, "bl_pbl_physics", 0) or 0)
    three_dimensional = km_opt in LES_CHILD_THREE_DIMENSIONAL_CLOSURES
    pbl_without_closure = bool(pbl) and not three_dimensional
    no_vertical_mixing = (not pbl
                          and km_opt in LES_CHILD_NO_VERTICAL_MIXING_CLOSURES)
    if not (inherits_parent_levels or pbl_without_closure
            or no_vertical_mixing):
        return None
    reasons = []
    if inherits_parent_levels:
        reasons.append(
            f"inherits the parent's {int(cfg.nz)}-level vertical ladder"
            if parent_levels is None or int(parent_levels) == int(cfg.nz)
            else f"runs {int(cfg.nz)} levels carried down from the "
                 f"parent's {int(parent_levels)}")
    if pbl_without_closure:
        reasons.append(
            f"runs a 1-D boundary-layer scheme (bl_pbl_physics = {pbl}) "
            f"with no 3-D closure (km_opt = {km_opt})")
    if no_vertical_mixing:
        reasons.append(
            f"mixes heat and moisture vertically by no route at all "
            f"(km_opt = {km_opt} computes no vertical exchange pair and "
            f"bl_pbl_physics = {pbl})")
    ways_out = []
    if inherits_parent_levels:
        ways_out.append(
            "--child-levels N,STRETCH gives the child its own vertical "
            "ladder instead of the parent's")
    if pbl_without_closure or no_vertical_mixing:
        ways_out.append(
            "km_opt = 3 (3-D Smagorinsky) or km_opt = 2 (prognostic TKE) "
            "with bl_pbl_physics = 0 in the --child-config TOML selects a "
            "3-D closure, which this tree admits with the boundary-layer "
            "scheme off and no other way")
    ways_out.append(
        "--child-surface-from gives the child its own geography, which a "
        "grid this fine can resolve and the parent's cannot")
    # THE SHAPE the reader is being warned about, and only the one that
    # is true of this child: the walked failure belongs to a child with a
    # boundary-layer scheme running at LES spacing, and putting that
    # sentence on a child that has no such scheme would be a warning
    # about a mechanism that is not there.
    if pbl_without_closure:
        shape = ("A boundary-layer-scheme child at LES spacing tends to "
                 "grow vertical velocity check after check until the "
                 "field goes non-finite.")
    elif no_vertical_mixing:
        shape = ("Nothing carries heat or moisture between this child's "
                 "levels except the motion it resolves, so a column's "
                 "stratification is held by that motion alone.")
    else:
        shape = (f"A child at this spacing on a ladder chosen for a "
                 f"coarser grid leaves more of its turbulence to the "
                 f"subgrid model than a resolved column does, 12.7 "
                 f"percent against 7.9 ({LES_CHILD_SPACING_SOURCE}).")
    statement = (
        f"this child runs at {spacing:g} m spacing, at or below the "
        f"{LES_CHILD_SPACING_M:g} m this tree calls coarse LES at the "
        f"gray-zone edge ({LES_CHILD_SPACING_SOURCE}), and it "
        + " and ".join(reasons)
        + f".  {shape}  Ways out: " + "; ".join(ways_out))
    why = (
        "At this spacing the grid resolves the eddies a 1-D "
        "boundary-layer scheme exists to stand in for, so the scheme's "
        "vertical transport and the resolved motion do the same work "
        "twice; and km_opt 1 and 4 compute no separate vertical exchange "
        "pair at all, so with the scheme off there is no vertical mixing "
        "of heat or moisture by any route "
        f"({LES_CHILD_SPACING_SOURCE}, the two closures and the "
        "vertical-scalar-mixing table).  The vertical ladder is the "
        "binding constraint on the shipped nested child for the same "
        "reason it is here: 250 m columns on a 3 km grandparent's 49 "
        "shared levels, measured at 18 levels inside a 1741 m boundary "
        "layer.")
    return {
        "spacing_m": spacing,
        "threshold_m": LES_CHILD_SPACING_M,
        "nz": int(cfg.nz),
        "parent_nz": None if parent_levels is None else int(parent_levels),
        "km_opt": km_opt,
        "bl_pbl_physics": pbl,
        "inherits_parent_levels": bool(inherits_parent_levels),
        "pbl_without_three_dimensional_closure": pbl_without_closure,
        "no_vertical_mixing_of_heat_or_moisture": no_vertical_mixing,
        "statement": statement,
        "why": why,
        "source": LES_CHILD_SPACING_SOURCE,
    }


def _unsupported_parent_clause(mp_physics: int, *, what: str) -> str:
    """The refusal text for a parent scheme this lane cannot read.

    Names the scheme, the breakage that keeps it out and the way out, from
    the registry's own ``consumers.offline_child`` row -- so the message a
    user reads is the row an editor would change, and a bare
    "unsupported ... mp_physics=N" can never come back (audit R-017).
    """

    admitted = ", ".join(str(value) for value in sorted(
        OFFLINE_CHILD_MP_PHYSICS))
    reason = offline_child_refusal(int(mp_physics))
    if reason is None:
        reason = ("no reason is recorded for it in the physics registry's "
                  "consumers.offline_child row")
    return (
        f"the offline downscale lane cannot read a {what} parent of "
        f"mp_physics={mp_physics}: {reason}. Parent schemes this lane "
        f"carries same-scheme: {admitted}. The admission is one row in "
        "tools/build_registry.py "
        "(components.microphysics.options.<option>.consumers.offline_child), "
        "not a literal here; run the parent's own scheme as the child, or "
        "prepare the child from a parent archive written by an admitted "
        "scheme.")


@dataclass(frozen=True)
class ParentPhysicsBinding:
    """Authoritative parent-scheme identity from a companion setup record."""

    mp_physics: int
    morr_rimed_ice: int | None
    domain_id: int
    evidence_kind: str
    evidence_path: Path
    evidence_sha256: str
    #: WSM6's ``hail_opt`` (mp=6, RunConfig ``wsm6_hail_opt``) or WDM6's
    #: (mp=16, ``wdm6_hail_opt``): whether the parent's single rimed
    #: category means graupel (0) or hail (1).  A cross-scheme conversion
    #: maps that category by its MEANING (``microphysics_transition.
    #: _rimed_category``), so the switch is parent evidence exactly as
    #: ``morr_rimed_ice`` is for Morrison.  ``None`` for every other
    #: scheme, and for a companion that does not record it, where the
    #: contract takes WRF's default of graupel.
    hail_opt: int | None = None

    def __post_init__(self) -> None:
        if int(self.mp_physics) not in OFFLINE_CHILD_MP_PHYSICS:
            raise OfflineChildContractError(
                _unsupported_parent_clause(self.mp_physics, what="bound"))
        if int(self.domain_id) < 1:
            raise OfflineChildContractError("bound parent domain_id must be >= 1")
        if int(self.mp_physics) in (10, 40) and self.morr_rimed_ice not in {0, 1}:
            raise OfflineChildContractError(
                "bound Morrison parent requires morr_rimed_ice=0/1")
        if (int(self.mp_physics) not in (10, 40)
                and self.morr_rimed_ice is not None):
            raise OfflineChildContractError(
                "morr_rimed_ice evidence is only valid for mp_physics=10 or 40")
        if self.hail_opt is not None:
            if int(self.mp_physics) not in {6, 16}:
                raise OfflineChildContractError(
                    "hail_opt evidence is only valid for mp_physics=6 or 16")
            if int(self.hail_opt) not in {0, 1}:
                raise OfflineChildContractError(
                    "bound WSM6/WDM6 parent hail_opt must be 0 or 1")
        if self.evidence_kind not in {"gpuwm-restart", "wrf-namelist"}:
            raise OfflineChildContractError(
                f"unsupported parent physics evidence {self.evidence_kind!r}")
        if not Path(self.evidence_path).is_file():
            raise OfflineChildContractError(
                f"parent physics evidence does not exist: {self.evidence_path}")
        digest = str(self.evidence_sha256).lower()
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise OfflineChildContractError(
                "parent physics evidence_sha256 must be one SHA-256 hex digest")

    def receipt(self) -> Mapping[str, object]:
        return MappingProxyType({
            "mp_physics": int(self.mp_physics),
            "morr_rimed_ice": self.morr_rimed_ice,
            "domain_id": int(self.domain_id),
            "evidence_kind": self.evidence_kind,
            "evidence_path": str(Path(self.evidence_path).resolve()),
            "evidence_sha256": str(self.evidence_sha256).lower(),
            "hail_opt": (None if self.hail_opt is None else int(self.hail_opt)),
        })


def _canonical_sha256(value) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def bind_parent_physics_from_gpuwm_restart(
        path: str | Path) -> ParentPhysicsBinding:
    """Bind parent MP identity to a validated gpuwm restart header."""

    from gpuwm.io.restart import read_restart_header
    path = Path(path).resolve()
    header = read_restart_header(path)
    config = header.get("config")
    setup = header.get("physics_setup")
    fingerprint = header.get("physics_setup_fingerprint")
    if not isinstance(config, dict) or not isinstance(setup, dict):
        raise OfflineChildContractError(
            f"{path} lacks complete gpuwm config/physics setup evidence")
    if fingerprint != _canonical_sha256(setup):
        raise OfflineChildContractError(
            f"{path} physics setup fingerprint is invalid")
    microphysics = setup.get("microphysics")
    if not isinstance(microphysics, dict):
        raise OfflineChildContractError(
            f"{path} lacks resolved microphysics setup evidence")
    mp_physics = int(config.get("mp_physics", -1))
    if int(microphysics.get("scheme_id", -2)) != mp_physics:
        raise OfflineChildContractError(
            f"{path} config and resolved microphysics identities disagree")
    domain_id = int(header.get("grid_id", config.get("grid_id", 0)))
    morr = None
    if mp_physics in (10, 40):
        morr = int(config.get("morr_rimed_ice", -1))
        resolved = microphysics.get("morrison_rimed_ice" if mp_physics == 10
                                    else "morrison_aero")
        selection = "selection" if mp_physics == 10 else "morr_rimed_ice"
        if (not isinstance(resolved, dict)
                or int(resolved.get(selection, -2)) != morr):
            raise OfflineChildContractError(
                f"{path} Morrison rimed-ice config/setup identities disagree")
    evidence = {
        "format_version": header.get("format_version"),
        "grid_id": domain_id,
        "config": config,
        "physics_setup": setup,
        "physics_setup_fingerprint": fingerprint,
    }
    hail_opt = None
    if mp_physics in (6, 16):
        raw_hail = config.get("wsm6_hail_opt" if mp_physics == 6
                              else "wdm6_hail_opt")
        hail_opt = None if raw_hail is None else int(raw_hail)
    return ParentPhysicsBinding(
        mp_physics=mp_physics, morr_rimed_ice=morr, domain_id=domain_id,
        evidence_kind="gpuwm-restart", evidence_path=path,
        evidence_sha256=_canonical_sha256(evidence), hail_opt=hail_opt)


def bind_parent_physics_from_wrf_namelist(
        path: str | Path, *, domain_id: int = 1) -> ParentPhysicsBinding:
    """Bind one WRF domain's MP identity to exact namelist bytes."""

    from gpuwm.namelist_import import _expand_physics_suite, parse_namelist
    path = Path(path).resolve()
    domain_id = int(domain_id)
    if domain_id < 1:
        raise OfflineChildContractError("WRF binding domain_id must be >= 1")
    parsed = parse_namelist(path)
    # physics_suite with mp_physics at -1 or left out: the parent ran the
    # suite's scheme.  Read as written, a parent run from NCAR's 'conus'
    # namelist was refused as mp_physics=-1.
    _expand_physics_suite(parsed, lambda *_: None)
    physics = parsed.get("physics", {})

    def domain_value(name: str, *, required: bool, default=None):
        values = physics.get(name)
        if not values:
            if required:
                raise OfflineChildContractError(
                    f"{path} &physics lacks authoritative {name}")
            return default
        return values[min(domain_id - 1, len(values) - 1)]

    mp_physics = int(domain_value("mp_physics", required=True))
    morr = None
    if mp_physics in (10, 40):
        morr = int(domain_value(
            "morr_rimed_ice", required=False, default=1))
    hail_opt = None
    if mp_physics in (6, 16):
        raw_hail = domain_value("hail_opt", required=False, default=None)
        hail_opt = None if raw_hail is None else int(raw_hail)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return ParentPhysicsBinding(
        mp_physics=mp_physics, morr_rimed_ice=morr, domain_id=domain_id,
        evidence_kind="wrf-namelist", evidence_path=path,
        evidence_sha256=digest, hail_opt=hail_opt)


def _decode_time(variable) -> datetime:
    raw = np.asarray(variable[:])
    if raw.shape[0] != 1:
        raise OfflineChildContractError(
            f"one history file must contain exactly one Time record, got {raw.shape}")
    row = raw[0]
    if row.dtype.kind == "S":
        value = b"".join(row.tolist()).decode("ascii")
    else:
        value = "".join(str(item) for item in row.tolist())
    try:
        return datetime.strptime(value, _TIME_FORMAT)
    except ValueError as exc:
        raise OfflineChildContractError(
            f"invalid WRF Times value {value!r}") from exc


def _hash_array(digest, label: str, value) -> None:
    array = np.ascontiguousarray(np.asarray(value))
    digest.update(label.encode("ascii"))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array)


def _infer_mp_physics(
        inventory: frozenset[str], *, source_kind: str) -> int | None:
    """Advisory scheme id from the WRF names one history frame carries.

    The ladder is ordered MOST DISCRIMINATING FIRST, because several
    packages' inventories are strict supersets of others'.  Every arm
    below is a name declared by exactly one WRF package, or a pair whose
    presence-and-absence only one package satisfies; an arm that merely
    matched a subset reported the wrong scheme with no way for a reader to
    tell, which is what this function was doing for mp 9, 16 and 18 -- all
    three were reported as somebody else's scheme in receipts and in the
    cross-frame agreement check (audit R-018).

    ``source_kind`` is the producer, ``"wrf"`` or ``"gpuwm"``, because the
    warm-rain packages are separated by the WRITER and not by the scheme:
    stock WRF's passiveqv (mp=0) transports qv alone, but gpuwm's own mp=0
    allocates and advects the warm-rain pair beside it
    (:func:`_transported_source_fields`) and gpuwm/io/wrfout.py writes all
    three whenever the state is moist.  A gpuwm frame carrying exactly
    QVAPOR/QCLOUD/QRAIN is therefore mp=0 OR mp=1 with nothing in the
    inventory to separate them, and this function says so by returning
    ``None`` rather than naming the one that happens to be second.
    """
    if source_kind not in ("wrf", "gpuwm"):
        raise ValueError(
            f"parent history producer must be 'wrf' or 'gpuwm', got "
            f"{source_kind!r}")
    # NSSL is first: its volume moments are declared by no other package
    # (Registry.EM_COMMON:3033), so QVGRAUPEL/QVHAIL identify it outright.
    # Without this arm an NSSL stream matched the Morrison arm below on
    # {QNSNOW, QNGRAUPEL} -- and NSSL is an ADMITTED offline parent, so
    # the mislabel reached a receipt for a supported configuration.
    # NTU shares all six number names with MY2; its aerosol/shape moments
    # identify it before the less specific mass-and-number inventories.
    if {"QDCN", "QTCN", "QCCN", "QRCN", "QNIN", "I3M"} <= inventory:
        return 56
    if {"QVGRAUPEL", "QVHAIL"} <= inventory:
        return 18
    # Milbrandt-Yau (Registry.EM_COMMON:3025) is the other package that
    # declares QHAIL and QNHAIL; NSSL is already claimed above, so the
    # pair without the volume moments is MY2's discriminant.  It must
    # precede the Morrison arm for the same superset reason: MY2 carries
    # QNSNOW and QNGRAUPEL too.
    if {"QHAIL", "QNHAIL"} <= inventory:
        return 9
    # Thompson graupel-hail (38) and TEMPO (900) before mp=28, for the
    # superset reason below: both carry the aerosol-aware inventory plus
    # graupel number and volume (QNGRAUPEL, and QVGRAUPEL without NSSL's
    # QVHAIL, claimed above).  Stock WRF writes no TEMPO, so a WRF tape is
    # 38.  On a gpuwm tape the two schemes write the same names and the
    # inventory cannot tell them apart: None, never 28, whose child would
    # be built without the graupel number and volume.
    if {"QNGRAUPEL", "QVGRAUPEL", "QNWFA", "QNIFA"} <= inventory:
        return 38 if source_kind == "wrf" else None
    # mp=28 before mp=8 because its inventory is a strict superset of
    # mp=8's: it carries QNRAIN/QNICE too, so the classic-Thompson arm
    # below would claim an aerosol-aware stream.
    if {"QNWFA", "QNIFA"} <= inventory:
        return 28
    # mp=50 next, and before mp=8, for the same superset reason: a P3
    # stream carries QNRAIN/QNICE beside its rime pair, so the classic-
    # Thompson arm below would claim it.  QIR/QIB are declared by no other
    # scheme (Registry.EM_COMMON:555/:557), which makes the pair the
    # discriminant.
    if {"QIR", "QIB"} <= inventory:
        return 50
    # WDM6 (Registry.EM_COMMON:3031, ``scalar:qnn,qnc,qnr``) before the
    # single-moment WSM6 arm it would otherwise fall into: it carries the
    # same six masses as WSM6 and adds a warm-rain number pair plus the
    # CCN reservoir, and it declares NO ice number, which is what
    # separates it from Morrison and Thompson.  QNCCN alone is not the
    # discriminant -- NSSL publishes ``qnn`` under the same name -- but
    # NSSL is claimed two arms above.
    if ({"QNCCN", "QNCLOUD", "QNRAIN"} <= inventory
            and "QNICE" not in inventory):
        # WDM5 has the same numbers and no graupel.  WDM7 and UDM have hail
        # beside them and the same names as each other.
        if "QHAIL" in inventory:
            return None
        return 16 if "QGRAUP" in inventory else 14
    # FAST_SBM: every number of Morrison's and the CCN, which Morrison lacks.
    if {"QNCCN", "QNCLOUD", "QNRAIN", "QNICE", "QNSNOW", "QNGRAUPEL"} <= inventory:
        return 30
    if {"QNSNOW", "QNGRAUPEL"} <= inventory:
        return 10
    if {"QNRAIN", "QNICE"} <= inventory:
        return 8
    if {"QICE", "QSNOW", "QGRAUP"} <= inventory:
        return 6
    # Kessler (Registry.EM_COMMON:3015) declares moist:qv,qc,qr and no
    # frozen species; passiveqv (:3014) declares qv alone.  Both were
    # reported as "unknown" -- a receipt row that reads as "this stream is
    # unreadable" for two packages this lane now carries.  Both arms are
    # ABSENCE tests as well as presence tests, because every remaining
    # package is a superset of Kessler's and Kessler's is a superset of
    # passiveqv's: a frame carrying any frozen species or any number
    # moment is not one of these two, and stays unknown rather than being
    # labelled with the smallest package that fits.
    _frozen = {"QICE", "QSNOW", "QGRAUP", "QHAIL"}
    _moments = {"QNCLOUD", "QNRAIN", "QNICE", "QNSNOW", "QNGRAUPEL",
                "QNHAIL", "QNCCN", "QNDROP", "QNWFA", "QNIFA",
                "QVGRAUPEL", "QVHAIL", "QIR", "QIB"}
    if not (inventory & (_frozen | _moments)):
        if {"QVAPOR", "QCLOUD", "QRAIN"} <= inventory:
            # Ambiguous on a gpuwm tape and only there: see the docstring.
            # Claiming Kessler would be the same class of mislabel this
            # ladder was rewritten to end, one package later.
            return None if source_kind == "gpuwm" else 1
        if inventory & {"QVAPOR"} and not (inventory & {"QCLOUD", "QRAIN"}):
            return 0
    return None


def _unreadable_history(path: Path, error: BaseException) -> OfflineChildContractError:
    """A parent history file that could not be opened or decoded, in words.

    A truncated or corrupt wrfout used to end the command in the NetCDF
    library's own traceback ("NetCDF: HDF error"), naming neither the
    remedy nor, on some routes, the file.  Only the FILE's failures come
    here (see :class:`_ParentHistory`), so the remedy is always the file's.
    """

    if isinstance(error, FileNotFoundError) and not path.exists():
        return OfflineChildContractError(
            f"{path} is not there any more: the parent history series "
            "names it, but the file is gone.  Restore it from the parent "
            "run, or run the parent again to regenerate it, then retry")
    if isinstance(error, PermissionError):
        return OfflineChildContractError(
            f"{path} cannot be read by this account (permission denied).  "
            "Give this account read access to the parent's history files, then retry")
    # The reader's own words about the file, not the command that ran
    # (which would name the file a second time).
    text = str(getattr(error, "reason", None) or error).strip()
    detail = text.splitlines()[0] if text else type(error).__name__
    return OfflineChildContractError(
        f"{path} cannot be read as a parent history file ({detail}). "
        "It is incomplete or damaged: restore it from the parent run, or "
        "run the parent again to regenerate it, then retry")


class _ParentHistory:
    """Open one parent history file; a failure OF THAT FILE becomes a refusal naming it.

    ``opener`` ``None`` is the Rust reader.  It is resolved in
    :meth:`__enter__` BEFORE the file is opened and outside the
    translation: a missing, stale or incompatible ``rw_netcdf`` (or a
    ``GPUWM_RW_NETCDF`` naming nothing) is the reader's failure, and it
    keeps its own message and the reader's remedy.  Translating it too is
    how a healthy parent was once called damaged, with advice to re-run a
    forecast that can cost hours of GPU, while the build instructions that
    would have fixed the reader were cut off.

    What IS translated: the reader running and refusing this file
    (:class:`netcdf_bridge.NetcdfFileError` naming this path), and this
    path not being there.  With a library ``opener`` (``netCDF4.Dataset``)
    there is no separate reader, and its ``OSError`` is the file's.
    """

    def __init__(self, path, opener=None):
        self._path = Path(path)
        self._opener = opener
        self._dataset = None

    def _this_files(self, error) -> bool:
        if self._opener is not None:
            return isinstance(error, OSError)
        if isinstance(error, netcdf_bridge.NetcdfFileError):
            return error.path == self._path
        return isinstance(error, FileNotFoundError) and not self._path.is_file()

    def __enter__(self):
        if self._opener is None:
            reader = netcdf_bridge.resolve_netcdf_bin()

            def opener(path):
                from gpuwm.moving_window import share_map_planes
                dataset = netcdf_bridge.open_dataset(path, executable=reader)
                share_map_planes(dataset)
                return dataset
        else:
            opener = self._opener
        try:
            self._dataset = opener(self._path)
        except (OSError, netcdf_bridge.NetcdfDecodeError) as error:
            if self._this_files(error):
                raise _unreadable_history(self._path, error) from None
            raise
        return self._dataset.__enter__()

    def __exit__(self, kind, error, trace):
        self._dataset.__exit__(kind, error, trace)
        if error is not None and self._this_files(error):
            raise _unreadable_history(self._path, error) from None
        return False


def open_whole(path, names):
    """The parent's file with ``names`` of it read, whole and in one go; what is not in the file is left out.

    The file opens as it always did, through :class:`_ParentHistory`, where a field is packed or
    cannot be read: that reader names the field in its refusal.
    """
    from gpuwm.parent_window import ParentFile

    file = None
    try:
        file = ParentFile(path)
        names = [name for name in dict.fromkeys(names) if name in file.variables]
        if file.plain(names):
            file.prefetch(names)
            return file
    except (OSError, ValueError, MemoryError):
        pass
    if file is not None:
        file.__exit__()
    return _ParentHistory(path)


@dataclass(frozen=True)
class ParentHistoryFrame:
    """Metadata-only proof for one archived parent state."""

    path: Path
    valid_time: datetime
    source_kind: str
    source_mp_physics: int | None
    inferred_mp_physics: int | None
    dimensions: Mapping[str, int]
    variables: frozenset[str]
    geometry_sha256: str
    #: The run had ``feedback = 1``: its nests gave their means back to this grid.
    two_way: bool = False


@dataclass(frozen=True)
class ParentHistoryContract:
    """Validated ordered parent series ready for native child preparation."""

    frames: tuple[ParentHistoryFrame, ...]
    #: From one frame to the next; the longest of them where they differ.
    interval_seconds: float
    geometry_sha256: str
    source_kind: str
    source_mp_physics: int | None
    physics_binding: ParentPhysicsBinding | None
    max_boundary_interval_seconds: float
    #: Where a two-way nest gave the parent another ground than the first frame's (gpuwm.nest_ground.FirstGround).
    nest_ground: object | None = None

    @property
    def start_time(self) -> datetime:
        return self.frames[0].valid_time

    @property
    def end_time(self) -> datetime:
        return self.frames[-1].valid_time


#: The first four bytes of a classic NetCDF file: CDF-1, CDF-2, CDF-5.
_CLASSIC_SIGNATURES = frozenset({b"CDF\x01", b"CDF\x02", b"CDF\x05"})

#: Classic history files already proven whole in this process, keyed by
#: resolved path, size and modification time.  One command inspects a
#: frame more than once (the cadence, the contract, then each read), and
#: a file restored or rewritten since is a new key.
_WHOLE_HISTORY: set[tuple[str, int, int]] = set()


def _last_stored_variable(dataset) -> str | None:
    """The variable whose bytes end a classic file, or None when none has any.

    A classic file stores its fixed variables in the order they were
    defined and then its records, each holding the record variables in
    that same order, so the last record variable (else the last fixed
    one) ends the file.
    """

    records = {name for name, dimension in dataset.dimensions.items()
               if dimension.isunlimited() and len(dimension) > 0}
    # A scalar holds one value; a variable with an empty axis holds none.
    stored = [name for name, variable in dataset.variables.items()
              if all(variable.shape)]
    on_records = [name for name in stored
                  if dataset.variables[name].dimensions[:1]
                  and dataset.variables[name].dimensions[0] in records]
    chosen = on_records or stored
    return chosen[-1] if chosen else None


def _require_whole_history(path: Path) -> None:
    """Refuse a classic history file that ends before its data does.

    gpuwm's own wrfout writer and stock WRF both write CDF-2.  Such a file
    cut off partway through its data keeps its header: netCDF4 opens it and
    reads every missing value as zero without an error, and the header's
    GPUWM_WRITE_COMPLETE stamp still says it was finished.  A truncated
    first frame then reached the NetCDF decoder as a traceback, and a
    truncated later frame was refused as a parent whose geometry changed
    between frames, which is not what is wrong with it.

    The Rust reader's inventory proves every byte the header describes is
    in the file.  A reader older than that proof is asked instead for the
    variable stored last, whose decode checks the same final bytes.  A
    NetCDF-4 file is its own library's to check, and it refuses a short
    one at open.  Either refusal names the file and the way back.
    """

    try:
        with open(path, "rb") as handle:
            signature = handle.read(4)
        stat = path.stat()
    except OSError as error:
        raise _unreadable_history(path, error) from None
    if signature not in _CLASSIC_SIGNATURES:
        return
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key in _WHOLE_HISTORY:
        return
    with _ParentHistory(path) as dataset:
        if dataset.extent_checked is None:
            last = _last_stored_variable(dataset)
            if last is not None:
                dataset.variables[last][:]
    _WHOLE_HISTORY.add(key)


def open_parent_history(path: str | Path, opener=None) -> _ParentHistory:
    """One parent history file, proven whole and opened; failures are sentences.

    For every reader of a parent frame outside this module.  ``opener``
    ``None`` is the Rust reader; ``netCDF4.Dataset`` is for the readers
    that take identity attributes and dimensions off the header.  A file
    that is not there, cannot be opened or decoded, or is a classic file
    cut off partway through its data is refused naming the file and the
    way back, never a traceback, and a stale or missing reader keeps its
    own message (see :class:`_ParentHistory`).
    """

    path = Path(path)
    _require_whole_history(path)
    return _ParentHistory(path, opener)


def _geometry_digest(dataset, path, dimensions, *, ground: bool = True) -> str:
    """The digest of where a frame's grid lies and of its levels, with its terrain unless ``ground`` is false."""
    digest = npfiles.Sha256()
    for name in _GEOMETRY_DIMS:
        digest.update(f"dim:{name}={dimensions[name]};".encode("ascii"))
    # Where the frame stores its coordinates, they say where the grid is
    # and the centre says nothing more.  A child begun before 3.1.2 and
    # resumed after it holds both its parent's centre and its own in the
    # headers of one unmoved grid.
    placed = {"XLAT", "XLONG"} <= set(dataset.variables)
    for name in _GEOMETRY_ATTRS:
        if placed and name in ("CEN_LAT", "CEN_LON"):
            continue
        if name in dataset.ncattrs():
            digest.update(f"attr:{name}={dataset.getncattr(name)!r};".encode())
    for name in _STATIC_GEOMETRY_FIELDS:
        if name == "HGT" and not ground:
            continue
        if name not in dataset.variables:
            if name in {"XLAT", "XLONG", "MAPFAC_M"}:
                # Some minimal stock-WRF history streams omit these; the
                # projection/dimension identity remains enforceable and a
                # companion native setup archive supplies the arrays.
                continue
            raise OfflineChildContractError(
                f"{path} is missing vertical/static geometry field {name}")
        value = dataset.variables[name][:]
        if value.ndim and value.shape[0] == 1:
            value = value[0]
        _hash_array(digest, name, value)
    return digest.hexdigest()


def inspect_parent_history_frame(
        path: str | Path, *, source_mp_physics: int | None = None,
) -> ParentHistoryFrame:
    """Inspect one gpuwm/WRF history file without loading 3-D trajectory data.

    A classic-format file is first proven whole
    (:func:`_require_whole_history`): netCDF4 reads a truncated one's
    missing data as zeros, which every check below would take as data.
    """

    path = Path(path)
    _require_whole_history(path)
    with _ParentHistory(path, netCDF4.Dataset) as dataset:
        feedback = (
            dataset.getncattr("GPUWM_FEEDBACK")
            if "GPUWM_FEEDBACK" in dataset.ncattrs() else None)
        two_way = str(feedback).strip().lower() == "experimental"
        if "Times" not in dataset.variables:
            raise OfflineChildContractError(f"{path} has no WRF Times variable")
        valid_time = _decode_time(dataset.variables["Times"])
        variables = frozenset(dataset.variables)
        missing = sorted(_REQUIRED_DYNAMICS - variables)
        if missing:
            raise OfflineChildContractError(
                f"{path} is missing offline-child trajectory fields {missing}")
        dimensions = {}
        for name in _GEOMETRY_DIMS:
            if name not in dataset.dimensions:
                raise OfflineChildContractError(
                    f"{path} is missing WRF geometry dimension {name!r}")
            dimensions[name] = len(dataset.dimensions[name])

        title = str(getattr(dataset, "TITLE", ""))
        source_kind = "gpuwm" if (
            "gpuwm" in title.lower() or "GPUWM_WRITE_COMPLETE" in dataset.ncattrs()
        ) else "wrf"
        inferred_mp = _infer_mp_physics(variables, source_kind=source_kind)
        bound_mp = None
        if source_mp_physics is None and inferred_mp is not None and (
                inferred_mp not in OFFLINE_CHILD_MP_PHYSICS):
            # Nothing was declared, so this inference is the only scheme
            # evidence there is -- and the arms are single-package
            # discriminants, not subset matches, so a positive one is not a
            # guess.  Without this the reader fell through to the blind
            # six-species contract, which a WDM6 archive SATISFIES: the run
            # would have been prepared with the parent's warm-rain numbers
            # and its CCN reservoir silently dropped, which is the exact
            # cross-scheme entry-closure breakage the mixed nest edge
            # refuses by name (audit R-018).
            raise OfflineChildContractError(
                f"{path} carries the transported inventory of "
                f"mp_physics={inferred_mp} and no parent scheme was "
                "declared, so that inventory is the only evidence: "
                + _unsupported_parent_clause(inferred_mp, what="inferred"))
        if (source_mp_physics is None and inferred_mp is None
                and source_kind == "gpuwm"
                and {"QNGRAUPEL", "QVGRAUPEL", "QNWFA", "QNIFA"} <= variables):
            # The blind six-species read would drop the graupel number and
            # volume of whichever of the two schemes wrote it.
            raise OfflineChildContractError(
                f"{path} carries the inventory of Thompson graupel-hail "
                "(mp_physics=38) or TEMPO (mp_physics=900), which write the "
                "same names, and no parent scheme was declared; bind the "
                "parent's scheme from its run (its restart or configuration)")
        if source_mp_physics is not None:
            requested = int(source_mp_physics)
            if requested not in OFFLINE_CHILD_MP_PHYSICS:
                raise OfflineChildContractError(
                    _unsupported_parent_clause(requested, what="declared"))
            # Inventory-only inference is advisory. WRF streams may retain
            # dormant number variables, and unified NSSL can expose an
            # inventory that looks like another multi-moment scheme. The
            # companion namelist/setup/manifest is authoritative.
            bound_mp = requested

        geometry_sha256 = _geometry_digest(dataset, path, dimensions)

    return ParentHistoryFrame(
        path=path.resolve(), valid_time=valid_time, source_kind=source_kind,
        source_mp_physics=bound_mp, inferred_mp_physics=inferred_mp,
        dimensions=MappingProxyType(dimensions), variables=variables,
        geometry_sha256=geometry_sha256, two_way=two_way,
    )


#: The notes a child that follows has said of its parent while it runs; None outside one.
_SAID_OF_ONE_PARENT: set[str] | None = None


@contextmanager
def parts_of_one_parent():
    """The frames read inside are cuts of one parent: a note on the parent is said once, whatever folder a cut lies in."""
    global _SAID_OF_ONE_PARENT
    before, _SAID_OF_ONE_PARENT = _SAID_OF_ONE_PARENT, set()
    try:
        yield
    finally:
        _SAID_OF_ONE_PARENT = before


def _first_time(note: str, folder: Path, told: set[Path]) -> bool:
    """Whether ``note`` was not yet said of the parent whose frames lie in ``folder``."""
    said, key = (told, folder) if _SAID_OF_ONE_PARENT is None else (_SAID_OF_ONE_PARENT, note)
    if key in said:
        return False
    said.add(key)
    return True


#: The folders whose two-way frames were already spoken of in this process.
_TWO_WAY_TOLD: set[Path] = set()


def _tell_two_way(frames: Sequence[ParentHistoryFrame]) -> None:
    """Say once per parent that its frames come from a run with ``feedback = 1``.

    WRF's ndown reads such a history like any other.  The child is one-way in both cases: it gives nothing back.
    """
    if not (any(frame.two_way for frame in frames) and _first_time("two-way", frames[0].path.parent, _TWO_WAY_TOLD)):
        return
    from gpuwm.explain import tell
    tell("the parent ran with feedback = 1, so where its own nests lay its frames hold their means; "
         "this child reads them as they are and gives nothing back")


#: The folders whose uneven frame times were already spoken of in this process.
_UNEVEN_TOLD: set[Path] = set()


def tell_uneven(folder: Path, shortest: float, longest: float) -> None:
    """Say once per parent that its frames do not come at one interval."""
    if not _first_time("uneven", folder, _UNEVEN_TOLD):
        return
    from gpuwm.explain import tell
    tell(f"the parent's frames lie {shortest:g} to {longest:g} s apart; the child's edge runs from "
         "each frame to the next at its own time, and what depends on their interval takes the longest")


def uneven_starts(contract: ParentHistoryContract) -> tuple[float, ...] | None:
    """Seconds of the parent's frames from its first, or ``None`` when they come every ``interval_seconds``."""
    seconds = [(frame.valid_time - contract.start_time).total_seconds() for frame in contract.frames]
    if all(end - start == contract.interval_seconds for start, end in zip(seconds, seconds[1:])):
        return None
    return tuple(seconds)


def uneven_seams(boundaries: LateralBoundaries, interval_seconds: float) -> tuple[float, ...] | None:
    """Where each boundary record begins, or ``None`` when they come every ``interval_seconds`` from the child's start."""
    bounds = getattr(boundaries.intervals, "bounds", None)
    if bounds is None:
        bounds = [(interval.start_seconds, interval.end_seconds) for interval in boundaries.intervals]
    step = float(interval_seconds)
    if all(abs(end - start - step) < 1e-6 and abs(start / step - round(start / step)) * step < 1e-6
           for start, end in bounds):
        return None
    return tuple(float(start) for start, _ in bounds)


#: The parents whose moved nests were already spoken of in this process.
_NEST_GROUND_TOLD: set[Path] = set()


def _ground_of_the_first(frames: Sequence[ParentHistoryFrame], binding):
    """The later frames on the first one's ground, where a two-way nest of the parent changed it.

    ``None`` where every frame has one geometry.  Refused: a parent that moved itself, and frames whose ground no nest
    of theirs explains.
    """
    from gpuwm import nest_ground

    if len({frame.geometry_sha256 for frame in frames}) == 1:
        nest_ground.serve([frame.path for frame in frames], None)
        return None

    def grid(frame):
        with _ParentHistory(frame.path, netCDF4.Dataset) as dataset:
            return _geometry_digest(dataset, frame.path, frame.dimensions, ground=False)

    if len({grid(frame) for frame in frames}) != 1:
        raise OfflineChildContractError(
            "parent history geometry/static state changes between frames "
            "(a moving parent, such as a storm run's following nest: a child "
            "placed once on one frame's grid would read the others at the "
            "wrong ground); gpuwm downscale --follow storm|parent|fixed "
            "reads each frame on its own footprint")
    hypsometric_opt = 2
    if binding is not None and binding.evidence_kind == "gpuwm-restart":
        from gpuwm.io.restart import read_restart_header
        hypsometric_opt = int((read_restart_header(binding.evidence_path).get("config") or {}).get("hypsometric_opt", 2))
    try:
        ground = nest_ground.FirstGround(
            [(frame.path, frame.valid_time) for frame in frames], hypsometric_opt=hypsometric_opt)
    except nest_ground.NotOneRun as reason:
        raise OfflineChildContractError(f"parent history geometry/static state changes between frames: {reason}") from None
    nest_ground.serve([frame.path for frame in frames], ground)
    if frames[0].path.parent not in _NEST_GROUND_TOLD:
        _NEST_GROUND_TOLD.add(frames[0].path.parent)
        from gpuwm.explain import tell
        tell(f"a two-way nest changed the parent's ground in {ground.cells} cells between its frames, by up to "
             f"{ground.largest:.0f} m (it moved, was born or ended, or fed back a nest of its own).  The child stands on "
             "the ground of the first frame, and the later frames are put on it where the child reads them")
    return ground




def validate_parent_history(
        paths: Sequence[str | Path], *, max_boundary_interval_seconds: float,
        source_mp_physics: int | None = None,
        physics_binding: ParentPhysicsBinding | None = None,
) -> ParentHistoryContract:
    """Prove an archived parent series before constructing a child.

    ``max_boundary_interval_seconds`` is intentionally mandatory.  Cadence is
    a scientific choice tied to child resolution and expected advection; the
    tool will not silently bless hourly parent history for a 500-m child.

    This proves the series' shape (times, cadence, geometry, scheme
    identity) from metadata and does not read the 3-D fields.  Their
    values are proven where they are read: every required field of every
    frame goes through :func:`_read_record`, which refuses a missing or
    non-finite value naming the file, the variable and the cell.  The
    runner reads the initial frame and then every boundary frame
    (:func:`build_offline_lateral_boundaries`) before it builds the
    stepper, so a damaged later frame stops the run before one step is
    integrated, without this check reading the whole archive twice.
    """

    if physics_binding is not None:
        if source_mp_physics is not None:
            raise OfflineChildContractError(
                "pass physics_binding or source_mp_physics, not both")
        source_mp_physics = int(physics_binding.mp_physics)
    maximum = float(max_boundary_interval_seconds)
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise OfflineChildContractError(
            "max_boundary_interval_seconds must be finite and positive")
    frames = tuple(inspect_parent_history_frame(
        path, source_mp_physics=source_mp_physics) for path in paths)
    if len(frames) < 2:
        raise OfflineChildContractError(
            "offline child forcing requires at least two parent history frames")
    ground = _ground_of_the_first(frames, physics_binding)
    if len({frame.source_kind for frame in frames}) != 1:
        raise OfflineChildContractError(
            "parent history mixes gpuwm and stock-WRF producers")
    if len({frame.source_mp_physics for frame in frames}) != 1:
        raise OfflineChildContractError(
            "parent history bound microphysics identity changes between frames")
    if len({frame.inferred_mp_physics for frame in frames}) != 1:
        raise OfflineChildContractError(
            "parent history advisory moisture inventory changes between frames")
    seconds = np.asarray([
        (frame.valid_time - frames[0].valid_time).total_seconds()
        for frame in frames
    ], dtype=np.float64)
    _tell_two_way(frames)
    differences = np.diff(seconds)
    if not np.all(np.isfinite(differences)) or np.any(differences <= 0.0):
        raise OfflineChildContractError(
            "parent history times must be unique and strictly increasing")
    interval = float(differences.max())
    if np.any(differences != interval):
        tell_uneven(frames[0].path.parent, differences.min(), differences.max())
    if interval > maximum:
        raise OfflineChildContractError(
            f"parent history cadence {interval:g} s exceeds the declared child "
            f"forcing limit {maximum:g} s; regenerate a denser parent archive")
    return ParentHistoryContract(
        frames=frames, interval_seconds=interval,
        geometry_sha256=frames[0].geometry_sha256,
        source_kind=frames[0].source_kind,
        source_mp_physics=frames[0].source_mp_physics,
        physics_binding=physics_binding,
        max_boundary_interval_seconds=maximum,
        nest_ground=ground,
    )


def read_parent_microphysics(
        path: str | Path, *, source_mp_physics: int | None = None,
) -> Mapping[str, np.ndarray]:
    """Read only transported moisture fields from one WRF history record.

    With ``source_mp_physics`` bound, the completeness check is the
    scheme's own transported inventory (``_transported_source_fields``),
    read through the same WRF-name mapping ``_raw_parent_state`` uses.
    Without it the historical closed-world contract stands: the six-species
    mass set is required, because with no scheme evidence there is no
    smaller inventory this reader could accurately call complete -- a P3
    archive (no QSNOW/QGRAUP by Registry.EM_COMMON:3038) is readable
    through the evidence-bearing form, not by weakening the blind one.
    """

    from gpuwm.ingest import host_arrays

    fields: dict[str, np.ndarray] = {}
    wrf_mapping = _WRF_TO_STATE
    required = set(_MASS_FIELDS)
    label = "transported parent mass fields"
    if source_mp_physics is not None:
        source_mp = int(source_mp_physics)
        if source_mp not in OFFLINE_CHILD_MP_PHYSICS:
            raise OfflineChildContractError(
                _unsupported_parent_clause(source_mp, what="declared"))
        wrf_mapping = _scheme_wrf_to_state(source_mp)
        required = set(_transported_source_fields(source_mp))
        label = f"mp_physics={source_mp} transported parent fields"
    # Decoded by the Rust bridge: transported moisture is meteorological
    # field data, whoever wrote the tape.
    with _ParentHistory(path) as dataset:
        _prefetch_records(dataset, wrf_mapping)
        for wrf_name, state_name in wrf_mapping.items():
            if wrf_name not in dataset.variables:
                continue
            value = np.asarray(dataset.variables[wrf_name][:])
            if value.shape[0] != 1:
                raise OfflineChildContractError(
                    f"{path}/{wrf_name} must have exactly one Time record")
            fields[state_name] = host_arrays.contiguous(value[0], np.float32)
    missing = sorted(required - set(fields))
    if missing:
        raise OfflineChildContractError(
            f"{path} lacks {label} {missing}")
    return MappingProxyType(fields)


#: Cells per device round on the host-chunked conversion route.  The edge
#: kernel is column-local (every output cell reads its own cell's planes
#: and its own column's 2-D mass), so a parent is converted a band of
#: rows at a time and the band is sized to this many cells: the CPU
#: preprocess route keeps working on a card too small to hold the whole
#: parent, and the interpolation after it stays on the host as before.
CONVERSION_CHUNK_CELLS = 262144


@dataclass(frozen=True)
class OfflineSchemeTransition:
    """One resolved cross-scheme conversion, and how it was executed."""

    contract: _mt.MicrophysicsTransitionContract
    fields: Mapping[str, np.ndarray]
    device: str
    host_chunked: bool
    chunk_rows: int | None
    chunks: int
    parent_hypsometric_opt: int

    def receipt(self) -> Mapping[str, object]:
        """The online contract's own receipt, plus how this lane ran it.

        Carries the source and target identity twice on purpose: once as
        the contract spells it (``source_mp_physics``/``target_mp_physics``)
        and once under this lane's own ``source``/``target`` rows, so a
        restart or run record that syncs on the conversion seam finds both
        ends named whichever key its reader walks.
        """
        receipt = dict(self.contract.receipt())
        receipt.update({
            "source": {"mp_physics": int(self.contract.source_mp_physics),
                       "rimed_category": self.contract.source_rimed_category},
            "target": {"mp_physics": int(self.contract.target_mp_physics),
                       "rimed_category": self.contract.target_rimed_category},
            "converted_fields": tuple(self.fields),
            "conversion_site": "archived-parent-grid",
            "translation_order": _mt.TRANSITION_ORDER,
            "executor": "gpuwm.core.microphysics_transition."
                        "launch_microphysics_edge_parent_field",
            "device": self.device,
            "host_chunked": bool(self.host_chunked),
            "chunk_rows": self.chunk_rows,
            "chunks": int(self.chunks),
            "parent_density": (
                "1/alt from the archived total geopotential and dry mass, "
                f"hypsometric_opt={int(self.parent_hypsometric_opt)}, the "
                "form gpuwm.core.diagnostics.update_diagnostics evaluates"),
        })
        return MappingProxyType(receipt)


def _offline_transition_contract(
        source_mp_physics: int, target_mp_physics: int, *,
        morr_rimed_ice: int | None, hail_opt: int | None,
        child_cfg=None) -> _mt.MicrophysicsTransitionContract:
    """Resolve the ONLINE edge contract for an archived parent and a child.

    The parent is described by its bound evidence (scheme, Morrison's
    rimed-ice switch, WSM6/WDM6's hail switch); the child by its own
    RunConfig when the caller has one, and otherwise by the target scheme
    with the config defaults, which is what a direct library caller gets.
    The child's ``nest_microphysics_transition`` is always the unset
    default here -- a standalone child is not a nested domain and
    validate_run_config refuses any other spelling on it -- so the pair
    resolves to the one closure the matrix defines for it, exactly as an
    online nest with the key left out does.
    """
    from types import SimpleNamespace

    source_mp, target_mp = int(source_mp_physics), int(target_mp_physics)
    _require_cross_scheme_contract(source_mp, target_mp)
    # HN1 (correct-mode key hydrometeor_handover_numbers) rides to the
    # resolver, which reads it off the child to decide whether the edge
    # carries the parent's numbers; exact mode turns the carry off.
    from gpuwm.ingest.handover_numbers import closure_active
    handover_numbers = closure_active(child_cfg)
    parent = SimpleNamespace(
        mp_physics=source_mp, moist=True, moist_cq=True,
        morr_rimed_ice=(1 if morr_rimed_ice is None else int(morr_rimed_ice)),
        wsm6_hail_opt=(0 if hail_opt is None else int(hail_opt)),
        wdm6_hail_opt=(0 if hail_opt is None else int(hail_opt)),
        nest_microphysics_transition=_mt.SAME_SCHEME_POLICY)
    if child_cfg is None:
        child = SimpleNamespace(
            mp_physics=target_mp, moist=True, moist_cq=True,
            morr_rimed_ice=1, wsm6_hail_opt=0, wdm6_hail_opt=0,
            wdm6_ccn_conc=1.0e8,
            hydrometeor_handover_numbers=handover_numbers,
            nest_microphysics_transition=_mt.SAME_SCHEME_POLICY)
    else:
        if int(getattr(child_cfg, "mp_physics")) != target_mp:
            raise OfflineChildContractError(
                f"child cfg mp_physics={child_cfg.mp_physics} != prepared "
                f"target {target_mp}")
        child = SimpleNamespace(
            mp_physics=target_mp,
            moist=bool(getattr(child_cfg, "moist", True)),
            moist_cq=bool(getattr(child_cfg, "moist_cq", True)),
            morr_rimed_ice=int(getattr(child_cfg, "morr_rimed_ice", 1)),
            wsm6_hail_opt=int(getattr(child_cfg, "wsm6_hail_opt", 0)),
            wdm6_hail_opt=int(getattr(child_cfg, "wdm6_hail_opt", 0)),
            wdm6_ccn_conc=float(getattr(child_cfg, "wdm6_ccn_conc", 1.0e8)),
            hydrometeor_handover_numbers=handover_numbers,
            nest_microphysics_transition=_mt.SAME_SCHEME_POLICY)
    try:
        return _mt.resolve_microphysics_transition(parent, child)
    except ValueError as error:
        raise OfflineChildContractError(
            "offline cross-physics conversion across the mp_physics="
            f"{source_mp} -> {target_mp} edge is refused by the shared "
            f"nest-transition contract: {error}") from error


def _parent_alt(phi_total, mu, coeffs, znw, *, p_top: float,
                hypsometric_opt: int) -> np.ndarray:
    """``alt`` (inverse dry density) on the parent grid, from the archive.

    The same float32 expression ``gpuwm.core.diagnostics.update_diagnostics``
    evaluates on a live parent for each ``hypsometric_opt``, so the density
    the edge kernel diagnoses a target's moments against offline is the
    density it would have read from the live parent's state.
    """
    from gpuwm.ingest import field_formula, host_arrays
    single = np.float32
    phi, mu = (host_arrays.contiguous(value, single) for value in (phi_total, mu))
    levels = lambda name, part=slice(None): np.asarray(coeffs[name], dtype=single)[part, None, None]   # noqa: E731
    dphi = field_formula.compute("above - below", above=phi[1:], below=phi[:-1])
    if int(hypsometric_opt) == 2:
        lower, upper = slice(None, -1), slice(1, None)
        ratio = field_formula.compute(
            "((c3 - c3_up) * mu + (c4 - c4_up)) / (c3_up * mu + c4_up + top)", mu=mu[None], top=single(p_top),
            c3=levels("c3f", lower), c3_up=levels("c3f", upper), c4=levels("c4f", lower), c4_up=levels("c4f", upper))
        alt = field_formula.compute("dphi / (c3 * mu + c4 + top) / log_ratio", dphi=dphi, mu=mu[None], top=single(p_top),
                                    c3=levels("c3h"), c4=levels("c4h"), log_ratio=log1pf_array(ratio))
    else:
        znw = np.asarray(znw, dtype=single).reshape(-1)
        alt = field_formula.compute(
            "-dphi * rdnw / (c1 * mu + c2)", dphi=dphi, mu=mu[None], c1=levels("c1h"), c2=levels("c2h"),
            rdnw=(single(1.0) / (znw[1:] - znw[:-1]))[:, None, None])
    if not host_arrays.all_finite(alt) or field_formula.count("alt <= 0", alt=alt):
        raise OfflineChildContractError(
            "cross-scheme conversion requires a positive finite parent "
            "layer density, and the archived geopotential and dry mass "
            "give none")
    return alt


def _parent_transition_donor(raw, moisture, coeffs, *, p_top: float,
                             hypsometric_opt: int, target_mp_physics: int,
                             needs_the_temperature: bool = False):
    """The parent-grid planes the edge kernel reads, as host float32 arrays.

    The same set the live lane hands the kernel off a resident
    ``DomainState`` (``microphysics_transition._WINDOWED_EDGE_PLANES``),
    rebuilt from the archive: ``alt`` from the total geopotential and dry
    mass, the species under their state names, the 2-D mass pair and the
    hybrid coefficients.  Entering Milbrandt-Yau the kernel forms the
    absolute temperature from thb/thp/p per cell, so for that target the
    archived total theta is handed over as ``thb`` with a zero ``thp``
    and the full pressure as ``p``.  Leaving WSM3 it splits water from ice
    by the same temperature, and an edge of a Ferrier scheme splits its ice
    by it (``needs_the_temperature`` of the contract); every other edge
    ignores the three.
    """
    from gpuwm.ingest import host_arrays
    phb, ph = (host_arrays.contiguous(raw[name]) for name in ("PHB", "PH"))
    mub, mup = (host_arrays.contiguous(raw[name], np.float32) for name in ("MUB", "MU"))
    planes = {
        "alt": _parent_alt(host_arrays.plus(phb, ph), host_arrays.plus(mub, mup), coeffs, raw["ZNW"],
                           p_top=p_top, hypsometric_opt=hypsometric_opt),
        "mub2d": mub, "mup": mup,
        "c1h": np.ascontiguousarray(coeffs["c1h"], dtype=np.float32),
        "c2h": np.ascontiguousarray(coeffs["c2h"], dtype=np.float32),
    }
    # nr/ni, nc/nwfa/nifa, nn: the numbers a mixed edge carries rather than
    # re-diagnoses (microphysics_transition._CARRIED_NUMBERS,
    # _CARRIED_AEROSOLS and _WDM_FAMILY); None when the parent scheme has
    # none, and the kernel's closure then runs.
    for name in ("qv", "qc", "qr", "qi", "qs", "qg", "qh", "qir", "qib",
                 "nr", "ni", "nc", "nwfa", "nifa", "nn", "qrimef",
                 "qi2", "ni2", "qir2", "qib2", "qndrop"):
        value = moisture.get(name)
        planes[name] = (None if value is None
                        else host_arrays.contiguous(value, np.float32))
    if int(target_mp_physics) == 9 or needs_the_temperature:
        planes["thb"] = host_arrays.plus(host_arrays.contiguous(raw["T"], np.float32), 300.0)
        planes["thp"] = np.zeros(planes["thb"].shape, dtype=np.float32)
        planes["p"] = host_arrays.plus(*(host_arrays.contiguous(raw[name], np.float32) for name in ("P", "PB")))
    else:
        planes["thb"] = planes["thp"] = planes["p"] = None
    return planes


def _launch_conversion(contract, planes, names, *, coupled: bool, xp):
    """Run the edge kernel once per target field on device-resident planes."""
    from types import SimpleNamespace

    donor = SimpleNamespace(**planes)
    shape = tuple(int(v) for v in donor.qv.shape)
    out = {}
    for name in names:
        target = xp.empty(shape, dtype=xp.float32)
        _mt.launch_microphysics_edge_parent_field(
            contract, donor, name, out=target, coupled=bool(coupled))
        out[name] = target
    return out


def _conversion_rows(nz, ny, nx):
    """Number of complete parent rows in one conversion launch."""
    return max(1, min(ny, CONVERSION_CHUNK_CELLS // max(1, nz * nx)))


def _convert_parent_microphysics(
        contract, planes, *, coupled: bool, backend: str,
        hypsometric_opt: int, host_bands=False) -> OfflineSchemeTransition:
    """Diagnose the target scheme's fields on the PARENT grid.

    The whole CUDA path keeps converted fields on the card for SINT.
    When SINT runs in level batches or on the CPU, the
    kernel has no host implementation, so the parent is converted a band
    of rows at a time through the device (host to device to host), the
    way the retired NSSL initializer did, and the fields come back to the
    host for interpolation.  Either way the conversion runs before
    any horizontal interpolation, in the online lane's order.
    """
    names = _mt.transition_target_fields(contract)
    try:
        import cupy as cp
    except Exception as error:   # pragma: no cover - box without a GPU
        raise OfflineChildContractError(
            "offline cross-physics conversion runs the nest-transition "
            "kernel (gpuwm/core/kernels/nest_microphysics.cu), which has "
            "no host implementation, and CuPy/CUDA is not usable on this "
            f"machine: {error}.  Prepare the child on a machine with a "
            "working CUDA device, or keep the parent's own scheme") from error
    if backend == "cuda" and not host_bands:
        device_planes = {
            name: (None if value is None
                   else cp.ascontiguousarray(cp.asarray(value, dtype=cp.float32)))
            for name, value in planes.items()}
        fields = _launch_conversion(contract, device_planes, names,
                                    coupled=coupled, xp=cp)
        return OfflineSchemeTransition(
            contract=contract, fields=MappingProxyType(fields), device="cuda",
            host_chunked=False, chunk_rows=None, chunks=1,
            parent_hypsometric_opt=int(hypsometric_opt))
    if backend not in ("cpu", "cuda"):
        raise OfflineChildContractError(
            f"offline-child backend must be cpu or cuda, got {backend!r}")
    nz, ny, nx = (int(v) for v in np.asarray(planes["qv"]).shape)
    rows = _conversion_rows(nz, ny, nx)
    host = {name: np.empty((nz, ny, nx), dtype=np.float32) for name in names}
    columnar = {"c1h", "c2h"}
    chunks = 0
    for j0 in range(0, ny, rows):
        j1 = min(ny, j0 + rows)
        band = {}
        for name, value in planes.items():
            if value is None:
                band[name] = None
            elif name in columnar:
                band[name] = cp.ascontiguousarray(
                    cp.asarray(value, dtype=cp.float32))
            elif np.ndim(value) == 2:
                band[name] = cp.ascontiguousarray(
                    cp.asarray(value[j0:j1], dtype=cp.float32))
            else:
                band[name] = cp.ascontiguousarray(
                    cp.asarray(value[:, j0:j1], dtype=cp.float32))
        converted = _launch_conversion(contract, band, names,
                                       coupled=coupled, xp=cp)
        for name, value in converted.items():
            host[name][:, j0:j1] = cp.asnumpy(value)
        del band, converted
        chunks += 1
    return OfflineSchemeTransition(
        contract=contract, fields=MappingProxyType(host), device="cuda",
        host_chunked=True, chunk_rows=int(rows), chunks=int(chunks),
        parent_hypsometric_opt=int(hypsometric_opt))


#: Land/soil identity attributes a child surface source must declare.
#: Defaults here would silently rebind category semantics (water index,
#: ice index) across landuse tables, so they are required evidence.
_SURFACE_IDENTITY_ATTRS = ("MMINLU", "ISWATER", "ISLAKE", "ISICE")

#: Child-grid surface fields.  ``required`` is the minimum accurate warm
#: start for a land-surface + surface-layer child; ``optional`` fields
#: are carried when present and receipted either way.  All arrays are
#: read on the EXACT child grid -- like WRF's ``ndown``, gpuwm's offline
#: child takes its static/soil identity from a child-grid initialization
#: file and replaces only the meteorology from the parent archive.
_SURFACE_REQUIRED_FIELDS = (
    "LU_INDEX", "LANDMASK", "ISLTYP", "TSK", "TMN", "VEGFRA",
    "TSLB", "SMOIS", "SNOW",
)
_SURFACE_OPTIONAL_FIELDS = (
    "SH2O", "SNOWH", "SNOWC", "SEAICE", "XICE", "ICETHICK", "PBLH", "UST",
    "PSFC", "T2", "Q2", "TH2", "U10", "V10", "XLAT", "XLONG",
)
#: RUC's vapour, cloud water and temperature at the ground and the water on
#: the leaves.  Read for a followed nest alone (``ground_water``).
GROUND_WATER_FIELDS = ("QVG", "QCG", "SOILT1", "CANWAT")
_SURFACE_CATEGORY_FIELDS = frozenset({"LU_INDEX", "ISLTYP"})
_SURFACE_SOIL_FIELDS = frozenset({"TSLB", "SMOIS", "SH2O"})

#: Noah's four layer midpoints in whole centimetres (0-10, 10-40, 40-100 and
#: 100-200 cm), the ladder a parent history without a ZS record is read on.
NOAH_LAYER_MIDPOINTS_CM = (5, 25, 70, 150)


def parent_soil_onto_child_levels(parent_layers: int,
                                  num_soil_layers: int) -> bool:
    """Whether a parent's soil column is rebuilt on the child LSM's levels.

    One edge: a four-layer Noah parent under a RUC child (six or nine
    levels), the child a refined nest-down takes when it runs the HRRR-shape
    suite under a Noah parent (:func:`gpuwm.physics_menu.
    convection_permitting_child_profile`).  Every other mismatch stays the
    refusal it was.
    """

    from gpuwm.ingest.ruc_soil import RUC_LEVEL_DEPTHS_M

    return (int(parent_layers) == len(NOAH_LAYER_MIDPOINTS_CM)
            and int(num_soil_layers) in RUC_LEVEL_DEPTHS_M
            and int(num_soil_layers) != int(parent_layers))


def parent_soil_refusal(path: str | Path, num_soil_layers: int) -> str | None:
    """Why this parent's soil column cannot start the child's, or None."""

    with netCDF4.Dataset(str(path)) as dataset:
        soil = dataset.dimensions.get("soil_layers_stag")
        layers = 0 if soil is None else len(soil)
    if (not layers or layers == int(num_soil_layers)
            or parent_soil_onto_child_levels(layers, num_soil_layers)):
        return None
    return (f"the parent has {layers} soil levels and the child's land surface "
            f"scheme uses {int(num_soil_layers)}: this column cannot be put on "
            "the child's levels.  Give the child the parent's land surface "
            "scheme (sf_surface_physics), or run the parent with the child's")


def noah_soil_onto_ruc_levels(fields: dict, *, parent_zs_m,
                              num_soil_layers: int) -> dict:
    """``fields`` with TSLB/SMOIS rebuilt on RUC's levels, SH2O dropped.

    The parent's four Noah layers are a LAYER source in WRF's sense, so the
    column is real.exe's ``init_soil_3_real`` for a layer source
    (:func:`gpuwm.ingest.ruc_soil.remap_soil_to_ruc_levels`): anchored at
    0 m by the skin temperature and at 3 m by the child's deep temperature
    (TMN).  The surface level's water is HRRR's own share of the water 1 cm
    down (:func:`gpuwm.ingest.ruc_soil.surface_moisture`), or under
    ``GPUWM_WRF_EXACT=1`` extrapolated off the top two layers.
    SH2O is left to the land model's own initialization, as a RUC cold start
    has it.  Water columns take the skin temperature and saturated moisture,
    as that routine writes them.
    """

    from gpuwm.ingest import host_arrays
    from gpuwm.ingest.ruc_soil import remap_soil_to_ruc_levels, surface_moisture
    from gpuwm.wrf_exact import ENABLED as WRF_EXACT

    if parent_zs_m is None:
        levels_cm = np.asarray(NOAH_LAYER_MIDPOINTS_CM, dtype=np.int64)
    else:
        levels_cm = np.rint(np.asarray(parent_zs_m, dtype=np.float64)
                            .reshape(-1) * 100.0).astype(np.int64)
    columns = remap_soil_to_ruc_levels(
        source_temperature=np.asarray(fields["TSLB"], dtype=np.float32),
        source_moisture=np.asarray(fields["SMOIS"], dtype=np.float32),
        source_levels_cm=levels_cm, source_geometry="layers",
        skin_temperature=np.asarray(fields["TSK"], dtype=np.float32),
        deep_temperature=np.asarray(fields["TMN"], dtype=np.float32),
        landmask=np.asarray(fields["LANDMASK"], dtype=np.float32),
        num_soil_layers=int(num_soil_layers))
    out = {name: value for name, value in fields.items() if name != "SH2O"}
    out["TSLB"] = columns.soil_temperature
    out["SMOIS"] = columns.soil_moisture
    if not WRF_EXACT:
        out["SMOIS"], _ = surface_moisture(
            columns.soil_moisture, soil_type=fields.get("ISLTYP"),
            land=host_arrays.compare(fields["LANDMASK"], "at least", 0.5))
    out["TSK"] = columns.skin_temperature
    return out


def noah_soil_onto_ruc_receipt(parent_zs_m, num_soil_layers: int) -> dict:
    return {
        "law": "init_soil_3_real, layer source (module_soil_pre.F)",
        "source_layer_midpoints_cm": (
            list(NOAH_LAYER_MIDPOINTS_CM) if parent_zs_m is None else
            [int(v) for v in np.rint(np.asarray(parent_zs_m).reshape(-1)
                                     * 100.0)]),
        "child_levels": int(num_soil_layers),
        "sh2o": "dropped; the land model initializes it",
    }


#: The remedy half of the child-surface refusal, shared by the front
#: door's early check (`gpuwm downscale`) and the runner's late guard so
#: the two cannot drift.  It names the flag, the contract, AND an
#: in-product way to SATISFY it: the walked 2.4.1 refusal named only the
#: first two, and the walked user's own preparation already held a valid
#: child-grid file at ``wrf-native-input/wrfinput_d0N`` -- rw-wps emits
#: one per nest -- with no sentence anywhere pointing at it.
CHILD_SURFACE_SOURCE_REMEDY = (
    "pass --child-surface-from with a wrfinput or history file on the "
    "EXACT child grid (ndown-equivalent contract: downscaling replaces "
    "the meteorology, never the land identity).  gpuwm's own "
    "preprocessor builds one per nest: prepare a hierarchy whose nest "
    "IS this child grid (`gpuwm domain --ladder ...`, then rw-wps) and "
    "point the flag at <prepared>/wrf-native-input/wrfinput_d0N; an "
    "archived gpuwm or WRF history frame on the exact child grid works "
    "too")


def child_surface_requirement(cfg) -> str | None:
    """Why this child config needs ``--child-surface-from``, or ``None``.

    The predicate is :func:`gpuwm.offline_child_run.
    _initialize_child_physics`'s own: any of the land-surface, surface-
    layer or PBL selections requires child-grid soil state and land
    identity, which are never fabricated on a real-data child.
    """
    if not (getattr(cfg, "sf_surface_physics", 0)
            or getattr(cfg, "sf_sfclay_physics", 0)
            or getattr(cfg, "bl_pbl_physics", 0)):
        return None
    return (
        "child config enables surface physics (sf_surface_physics="
        f"{cfg.sf_surface_physics}, sf_sfclay_physics="
        f"{cfg.sf_sfclay_physics}, bl_pbl_physics={cfg.bl_pbl_physics}) "
        "but no child-grid surface source was given; "
        + CHILD_SURFACE_SOURCE_REMEDY)


#: The phrase ``gpuwm downscale --help`` carries while the offline child
#: builds Noah mosaic's land-use tiles itself.  A caller (a runner that
#: inherits the parent's physics) looks for it to know a mosaic parent's
#: child runs mosaic too, without reading version strings; keep it stable.
CHILD_MOSAIC_HELP_PHRASE = "child builds Noah mosaic tiles"

_MOSAIC_ON_CHILD_REMEDY = (
    "Give the child its own geography (the default: omit --parent-terrain, "
    "with the WPS_GEOG tree at --geog-root), or a --child-surface-from file "
    "that carries LANDUSEF (a real.exe wrfinput does), or pass "
    "--child-config with sf_surface_mosaic = 0 (the parent keeps its "
    "mosaic)")


def _file_has_landusef(path) -> bool:
    from gpuwm import netcdf_bridge

    with netcdf_bridge.open_dataset(path) as dataset:
        return "LANDUSEF" in dataset.variables


_CHECKPOINT_TILE_KEYS = ("fields/landusef2", "fields/mosaic_cat_index")


def _parent_checkpoint_mosaic_cat(path) -> int | None:
    """How many Noah mosaic tiles a gpuwm checkpoint carries, or ``None``."""
    if path is None:
        return None
    with npfiles.load(path, allow_pickle=False) as data:
        if not all(key in data.files for key in _CHECKPOINT_TILE_KEYS):
            return None
        return int(data["fields/landusef2"].shape[0])


def _parent_tiles_as_landusef(path, *, num_land_cat: int) -> np.ndarray:
    """The parent's tiles as a LANDUSEF: each tile's weight in its category.

    A gpuwm parent writes no LANDUSEF to its history, but a mosaic parent's
    checkpoint holds what the door built from it: ``landusef2`` (the tile
    weights, after real.exe's edits and lsm_mosaic_init's water and ice
    rotations) and ``mosaic_cat_index`` (the category of each tile).  Put
    back into their categories they are a LANDUSEF whose ranking the door
    reproduces, so a child cell runs its donor parent cell's tiles.
    """
    from gpuwm.ingest import field_formula, host_arrays

    with npfiles.load(path, allow_pickle=False) as data:
        weights = host_arrays.contiguous(data["fields/landusef2"], np.float32)
        index = host_arrays.contiguous(data["fields/mosaic_cat_index"], np.int64)
    fractions = None
    if (weights.ndim == 3 and weights.shape == index.shape
            and not host_arrays.outside(weights, 0.0, host_arrays._LARGEST)):
        highest = int(field_formula.greatest("index", index=index))
        if highest <= (num_land_cat or 256):
            # Added, not assigned: a cell lsm_mosaic_init gave its own IVGTYP
            # at weight 1 (landless_tile_cells) can name that category twice.
            fractions = host_arrays.tiles_to_categories(weights, index, max(int(num_land_cat), highest, 1))
    if fractions is None:
        raise OfflineChildContractError(
            "the parent checkpoint has invalid Noah mosaic weights or categories")
    return fractions


def child_mosaic_refusal(cfg, *, own_geography: bool, surface_from=None,
                         parent_frame=None, parent_restart=None) -> str | None:
    """Check the source of the dominant category for matching tile fractions."""
    if int(getattr(cfg, "sf_surface_mosaic", 0) or 0) != 1:
        return None
    head = "child config sets sf_surface_mosaic = 1 (Noah mosaic), "
    if surface_from is not None:
        if _file_has_landusef(surface_from):
            return None
        return (
            head + f"and the child-grid surface file {surface_from} carries "
            "no LANDUSEF, so the child has no land-use fractions to build "
            "its tiles from.  " + _MOSAIC_ON_CHILD_REMEDY + ".")
    if own_geography:
        return None
    if parent_frame is not None and _file_has_landusef(parent_frame):
        return None
    tiles = _parent_checkpoint_mosaic_cat(parent_restart)
    want = int(getattr(cfg, "mosaic_cat", 3))
    if tiles is not None and tiles >= want:
        return None
    if tiles is not None:
        why = (f"its checkpoint carries {tiles} Noah mosaic tiles a cell, "
               f"fewer than the child's mosaic_cat = {want}")
    elif parent_restart is not None:
        why = ("its checkpoint carries no Noah mosaic tiles (the parent did "
               "not run mosaic)")
    else:
        why = "no gpuwm checkpoint of the parent (--parent-restart) was given"
    return (
        head + "and this child takes its land use from the parent "
        "(--parent-terrain), whose history carries no LANDUSEF (a gpuwm "
        f"history never does) and {why}, so the child has no land-use "
        "fractions to build its tiles from.  " + _MOSAIC_ON_CHILD_REMEDY
        + ".")


def _landuse_attrs_of(path, identity) -> dict:
    """``identity`` plus the file's ISURBAN and NUM_LAND_CAT when declared."""
    from gpuwm import netcdf_bridge

    attrs = dict(identity)
    with netcdf_bridge.open_dataset(path) as dataset:
        for name in ("ISURBAN", "NUM_LAND_CAT"):
            if name in dataset.ncattrs():
                attrs[name] = int(dataset.getncattr(name))
    return attrs


def child_mosaic_landuse(cfg, *, surface, geography=None, surface_from=None,
                         parent_frame=None, parent_restart=None,
                         placement=None) -> dict | None:
    """The LANDUSEF the child's Noah mosaic tiles are built from, or ``None``.

    Taken from the source the child's LU_INDEX came from, so the tiles and
    the dominant category describe the same land:

    * ``--child-surface-from``: raw geogrid fractions or a wrfinput's
      processed fractions, from the same read as LU_INDEX;
    * own geography: the child's own static build from WPS_GEOG, raw, with
      its LANDMASK and land-use identity -- exactly what the in-tree nest
      door (gpuwm.runtime.prepare_child_case) hands the same builder;
    * the parent: its history's LANDUSEF (a WRF wrfout), else the tiles its
      gpuwm checkpoint carries (:func:`_parent_tiles_as_landusef`), copied
      from the donor cell each child column sits in, the cell LU_INDEX and
      LANDMASK are copied from.

    The returned mapping is the keyword set of
    :func:`gpuwm.core.noah_mosaic_door.attach_noah_mosaic_to_driver`
    (without the driver, config and sea-ice setting).
    """
    if int(getattr(cfg, "sf_surface_mosaic", 0) or 0) != 1:
        return None
    from gpuwm.core.noah_mosaic_door import read_file_landusef

    ny, nx = int(cfg.ny), int(cfg.nx)
    if surface_from is not None:
        out = {"landusef": surface.fields.get("LANDUSEF"),
               "processed": not surface.geogrid,
               "landuse_attrs": dict(surface.identity),
               "landmask": surface.fields["LANDMASK"] if surface.geogrid else None,
               "source": f"child-grid surface file {Path(surface_from).name}"}
    elif geography is not None:
        out = {"landusef": geography.fields.get("LANDUSEF"),
               "processed": False,
               "landuse_attrs": dict(geography.landuse_attrs),
               "landmask": np.asarray(geography.fields["LANDMASK"]),
               "source": "the child's own static build (WPS_GEOG)"}
    else:
        from gpuwm.core.nest_interp import containing_donor_index

        refusal = child_mosaic_refusal(
            cfg, own_geography=False, parent_frame=parent_frame,
            parent_restart=parent_restart)
        if refusal is not None or placement is None:
            raise OfflineChildContractError(
                refusal or "the parent-history child has no placement")
        attrs = _landuse_attrs_of(parent_frame, surface.identity)
        parent = read_file_landusef(parent_frame)
        source = "the parent's history LANDUSEF, donor cell"
        if parent is None:
            parent = _parent_tiles_as_landusef(
                parent_restart,
                num_land_cat=int(attrs.get("NUM_LAND_CAT", 0) or 0))
            source = "the parent checkpoint's Noah mosaic tiles, donor cell"
        if parent.shape[1:] != (placement.parent_ny, placement.parent_nx):
            raise OfflineChildContractError(
                "the parent mosaic fractions do not cover the parent grid")
        ratio = int(placement.parent_grid_ratio)
        ci = containing_donor_index(nx, ratio, int(placement.i_parent_start))
        cj = containing_donor_index(ny, ratio, int(placement.j_parent_start))
        out = {"landusef": _donor_copy(parent, ci=ci, cj=cj),
               "processed": True, "landuse_attrs": attrs,
               "landmask": None, "source": source}
    from gpuwm.ingest import host_arrays
    landusef = None if out["landusef"] is None else host_arrays.contiguous(out["landusef"], np.float32)
    if landusef is None or landusef.ndim != 3 or landusef.shape[1:] != (ny, nx):
        raise OfflineChildContractError(
            f"the child's LANDUSEF from {out['source']} is "
            f"{None if landusef is None else landusef.shape}, not "
            f"(categories, {ny}, {nx}); its Noah mosaic tiles would be "
            "built on the wrong cells")
    if not host_arrays.all_finite(landusef):
        raise OfflineChildContractError(
            f"the child's LANDUSEF from {out['source']} is not finite")
    out["landusef"] = landusef
    return out


@dataclass(frozen=True)
class ChildSurfaceState:
    """Surface/soil warm-start state read from one child-grid file."""

    path: Path
    fields: Mapping[str, np.ndarray]
    identity: Mapping[str, object]
    receipt: Mapping[str, object]
    geogrid: bool = False
    terrain_lapse: object = None


def _whole_numbers(field) -> bool:
    """Whether every value of a field of categories is a whole number; a NaN is none."""
    from gpuwm.ingest.field_formula import count

    return not count("field != round(field)", field=field)


def _surface_file_sha256(path) -> str:
    """The SHA-256 of a surface source, counted in the library.

    The file is usually a parent history this command is already hashing beside its setup, and that count serves here
    while the file's stamp stands.
    """
    from gpuwm.child_inputs import take_digest

    return take_digest(path, shared=True) or npfiles.sha256_file(path)


def read_child_surface_state(
        path: str | Path, *, child_ny: int, child_nx: int,
        num_soil_layers: int, mosaic: bool = False) -> ChildSurfaceState:
    """Read surface/soil warm-start fields from an exact-child-grid file.

    Accepts a stock-WRF ``wrfinput``/history file or a gpuwm history
    file whose mass grid is exactly the child's. A geo_em file supplies
    statics only. The runner interpolates the parent's soil state onto
    those statics with surface_on_child_geography. This is the offline
    analogue of WRF ``ndown``'s requirement that the child's own
    ``wrfinput`` (from ``real.exe``) supplies static and soil state --
    downscaling replaces the meteorology, never the land identity.
    """

    path = Path(path)
    fields: dict[str, np.ndarray] = {}
    # Reads the child surface FIELDS (_SURFACE_REQUIRED_FIELDS), not just
    # the dimensions above them, so it decodes and goes through Rust.
    # The f32 cast below is unaffected: the bridge promotes f32 storage to
    # f64 exactly, and casting back reproduces the stored bits.
    from gpuwm.ingest import host_arrays

    with netcdf_bridge.open_dataset(path) as dataset:
        for name, expected in (("south_north", int(child_ny)),
                               ("west_east", int(child_nx))):
            if name not in dataset.dimensions:
                raise OfflineChildContractError(
                    f"{path} is missing surface-grid dimension {name!r}")
            actual = len(dataset.dimensions[name])
            if actual != expected:
                raise OfflineChildContractError(
                    f"{path} {name}={actual} does not match the child "
                    f"grid {name}={expected}; the surface source must be "
                    "on the EXACT child grid")
        geogrid = ("HGT_M" in dataset.variables and "TSLB" not in dataset.variables
                   and "GREENFRAC" in dataset.variables)
        if not geogrid and "soil_layers_stag" in dataset.dimensions:
            soil = len(dataset.dimensions["soil_layers_stag"])
            if soil != int(num_soil_layers):
                raise OfflineChildContractError(
                    f"{path} soil_layers_stag={soil} does not match the "
                    f"child LSM's {num_soil_layers} soil layers")
        elif not geogrid and int(num_soil_layers) > 0:
            raise OfflineChildContractError(
                f"{path} has no soil_layers_stag dimension; the child's "
                "land-surface scheme requires child-grid soil state")
        missing_attrs = [name for name in _SURFACE_IDENTITY_ATTRS
                         if name not in dataset.ncattrs()]
        if missing_attrs:
            raise OfflineChildContractError(
                f"{path} lacks landuse identity attributes "
                f"{missing_attrs}; category semantics cannot be assumed")
        identity = {
            "MMINLU": str(dataset.getncattr("MMINLU")).strip(),
            "ISWATER": int(dataset.getncattr("ISWATER")),
            "ISLAKE": int(dataset.getncattr("ISLAKE")),
            "ISICE": int(dataset.getncattr("ISICE")),
            "ISOILWATER": int(dataset.getncattr("ISOILWATER"))
            if "ISOILWATER" in dataset.ncattrs() else 14,
        }
        if mosaic:
            from gpuwm.core.noah_mosaic_door import read_landusef
            try:
                fractions = read_landusef(dataset)
            except ValueError as error:
                raise OfflineChildContractError(f"{path}: {error}") from error
            if fractions is None:
                raise OfflineChildContractError(
                    f"{path} carries no LANDUSEF for Noah mosaic. " + _MOSAIC_ON_CHILD_REMEDY)
            fields["LANDUSEF"] = host_arrays.contiguous(fractions, np.float32)
            for name in ("ISURBAN", "NUM_LAND_CAT"):
                if name in dataset.ncattrs():
                    identity[name] = int(dataset.getncattr(name))
        if geogrid:
            required = ("LU_INDEX", "LANDMASK", "SCT_DOM", "SOILTEMP", "GREENFRAC",
                        "HGT_M", "XLAT_M", "XLONG_M")
            optional = ("LAI12M", "SNOALB", "ALBEDO12M", "VAR")
        else:
            required, optional = _SURFACE_REQUIRED_FIELDS, _SURFACE_OPTIONAL_FIELDS
        missing = [name for name in required if name not in dataset.variables]
        if missing:
            raise OfflineChildContractError(
                f"{path} lacks required child surface fields {missing}")
        _prefetch_records(dataset, required + optional)
        for name in required + optional:
            if name not in dataset.variables:
                continue
            value = np.asarray(dataset.variables[name][:])
            dimensions = list(dataset.variables[name].dimensions)
            if value.ndim and value.shape[0] == 1 and (
                    dimensions[:1] == ["Time"]):
                value = value[0]
                dimensions = dimensions[1:]
            value = host_arrays.contiguous(value, np.float32)
            _require_finite(
                path, name, value, dimensions,
                remedy="this surface file is damaged or incomplete; make "
                       "it again on the child grid before the child uses it")
            expected_shape = (
                (int(num_soil_layers), int(child_ny), int(child_nx))
                if name in _SURFACE_SOIL_FIELDS
                else (int(child_ny), int(child_nx)))
            if geogrid:
                monthly = name in ("GREENFRAC", "LAI12M", "ALBEDO12M")
                if monthly:
                    expected_shape = (12,) + expected_shape
                axes = (["month"] if monthly else []) + ["south_north", "west_east"]
                if dimensions != axes:
                    raise OfflineChildContractError(
                        f"{path}/{name} has dimensions {dimensions}, expected {axes}")
            if tuple(value.shape) != expected_shape:
                raise OfflineChildContractError(
                    f"{path}/{name} shape {tuple(value.shape)} != "
                    f"{expected_shape}")
            if name in (*_SURFACE_CATEGORY_FIELDS, "SCT_DOM") and not _whole_numbers(value):
                raise OfflineChildContractError(
                    f"{path}/{name} carries non-integer categories; a "
                    "smoothed/interpolated category field is not a valid "
                    "surface identity")
            fields[name] = value
        if not geogrid:
            _ground_under_the_ice(fields, dataset, identity)
    if geogrid:
        for source, target in (("XLAT_M", "XLAT"), ("XLONG_M", "XLONG"),
                               ("SOILTEMP", "TMN")):
            fields[target] = fields.pop(source)
    digest = _surface_file_sha256(path)
    receipt = MappingProxyType({
        "path": str(path.resolve()),
        "sha256": digest,
        "identity": dict(identity),
        "carried_fields": tuple(sorted(fields)),
        "policy": ("geo_em static fields with parent soil state" if geogrid else
                   "child-grid-surface-source; downscaling replaces "
                   "meteorology, land/soil identity comes from the child's "
                   "own initialization (ndown-equivalent contract)"),
    })
    return ChildSurfaceState(
        path=path.resolve(), fields=MappingProxyType(fields),
        identity=MappingProxyType(identity), receipt=receipt, geogrid=geogrid)


#: Child-grid surface fields whose value IS a category or a mask, so they
#: are copied from the donor parent cell rather than interpolated: a
#: bilinear land-use index is not a land-use index, and
#: :func:`read_child_surface_state` refuses a non-integer category for
#: exactly that reason.  ``LANDMASK`` rides with them so the child's mask
#: and its land-use come from the SAME parent cell and cannot disagree.
_SURFACE_DONOR_COPY_FIELDS = frozenset(
    {"LU_INDEX", "ISLTYP", "LANDMASK", "SNOWC"})

#: Fields the Registry masks against ``ISICE`` rather than ``ISWATER``
#: (``Registry.EM_COMMON:1417``: ``XICE ... interp_mask_field:lu_index,isice``).
_SURFACE_SEAICE_FIELDS = frozenset({"SEAICE", "XICE", "XICEM", "SNOWSI"})

#: Not derived from the parent: the child's own latitude/longitude are
#: projection geometry, and the runner already has them exactly -- it
#: SINTs the parent's XLAT/XLONG whenever the surface source carries
#: none (``offline_child_run._initialize_child_physics``).  Interpolating
#: them here would substitute a coarser answer for one already in hand.
_SURFACE_NOT_DERIVED_FIELDS = frozenset({"XLAT", "XLONG"})

#: What the derived child surface IS, in one sentence, for the receipt and
#: for the warning the front door prints.  It is WRF's own answer for a
#: nest that has no ``wrfinput`` of its own (``input_from_file = .false.``,
#: ``med_nest_initial``'s unconditional ``med_interp_domain``,
#: share/mediation_integrate.F:670), run through the Registry-named masked
#: interpolator for the surface/soil family.
DERIVED_CHILD_SURFACE_POLICY = (
    "parent-history-interpolated child surface: land identity and soil "
    "warm start come from the parent's own history frame through WRF's "
    "nest-birth operators -- categories and the landmask by donor-cell "
    "copy, the continuous surface/soil family by interp_mask_field "
    "(Registry.EM_COMMON's masked land interpolator, lu_index/iswater), "
    "which is what WRF does for a nest with input_from_file = .false.  "
    "The child's land identity is therefore its PARENT's, resolved at "
    "the parent's spacing")

#: The fidelity sentence, printed once at the front door.  Named as a
#: cost rather than buried: a child whose coastline is its parent's
#: coastline is a real difference from one built by geogrid at the
#: child's own dx, and a reader of the child's charts must know which
#: they are looking at.
DERIVED_CHILD_SURFACE_CAVEAT = (
    "the child's land-use, soil category and landmask are the PARENT's, "
    "carried down from the parent cell each child column sits in -- "
    "coastlines, lakes and islands the child's spacing could resolve are "
    "not resolved.  Pass --child-surface-from with a child-grid "
    "wrfinput/history file to give the child its own geography instead")


def _ground_under_the_ice(fields, dataset, identity) -> None:
    """LANDMASK and LU_INDEX read from a history or a wrfinput, as the ground under its ice.

    THE BREAKAGE THIS PREVENTS: WRF's files, and ours, call a cell that started under sea or lake ice land of the ice
    category.  A child that took the two as they stand had land where its parent has sea: no water for its coast to
    take, no ice of its own on it, and no lake under a frozen lake.  The ice itself comes from SEAICE.  Under
    ``GPUWM_WRF_EXACT=1`` the words of the file stand, as WRF's nest takes them.
    """
    from gpuwm.ingest.ice_snow import UNDER_ICE_FIELDS, ground_under_ice
    from gpuwm.wrf_exact import ENABLED as wrf_exact
    if wrf_exact:
        return
    told = {name: fields[name] if name in fields else _read_record(dataset, name)
            for name in UNDER_ICE_FIELDS if name in fields or name in dataset.variables}
    pair = {name: fields[name] for name in ("LANDMASK", "LU_INDEX") if name in fields}
    for name, value in zip(("LANDMASK", "LU_INDEX"), ground_under_ice({**pair, **told}, identity)):
        if value is not None:
            fields[name] = value


def surface_field_on_child(name, value, *, parent_landuse, parent_ice, child_land, child_lake, identity, window=None,
                           **common):
    """One surface field of the parent on the child's columns, ``(field, branch counts)``: WRF's ``interp_mask_field``.

    The parent's lakes and sea ice give nothing to the child's land.  WRF's mask is ISWATER alone, but on a LU_INDEX in
    which real.exe has made every lake ISWATER (module_initialize_real.F:2862-2871); a parent's history keeps the lake's
    own category.  THE BREAKAGE THIS PREVENTS: the land beside every lake started with the lake's soil moisture (1.0) and
    soil temperature (273.16 K in May under a Noah parent), and a coast beside sea ice started as sea ice.  To WRF sea
    ice is ISICE (module_soil_pre.F:351), which its mask takes for land, so ``GPUWM_WRF_EXACT=1`` leaves the ice in.

    The child's lakes take the parent's lakes and sea, which is the same WRF rule: there both are ISWATER.  THE BREAKAGE
    THIS PREVENTS: ISLAKE is not ISWATER, so a lake counted as land and started with the skin temperature of the land
    around it, which nothing corrects during the run when no lake analysis or lake model runs.  Under
    ``GPUWM_WRF_EXACT=1`` a frozen parent cell is ISICE and no water.

    The child's sea and sea ice are as before.  So is a lake with no parent water among its four cells, and land with no
    parent land among them: the bilinear value of those four, WRF's one-cell lake and island.
    """
    from gpuwm.core.nest_interp import interp_mask_field
    from gpuwm.ingest import host_arrays
    from gpuwm.wrf_exact import ENABLED as wrf_exact

    category = host_arrays.rounded(parent_landuse, 0.0, 1.0)
    lake, sea = (host_arrays.compare(category, "within", identity[key], identity[key]) for key in ("ISLAKE", "ISWATER"))
    ice = host_arrays.without(lake, lake) if parent_ice is None else host_arrays.compare(parent_ice, "above", 0.0)
    sea_ice = name in _SURFACE_SEAICE_FIELDS
    if sea_ice:
        parent_land = host_arrays.neither(ice)
    else:
        parent_land = host_arrays.neither(host_arrays.without(lake, ice) if wrf_exact else host_arrays.either(lake, ice))
    parent_water = host_arrays.either(lake, sea)
    if wrf_exact:
        parent_water = host_arrays.without(parent_water, ice)
    if name == "PSFC":
        child_land = child_lake = None      # a pressure does not know what lies under it
    result, counts = interp_mask_field(
        value, parent_landuse=parent_landuse, flag_category=identity["ISICE" if sea_ice else "ISWATER"], window=window,
        child_land=child_land, parent_land=parent_land, child_lake=child_lake, parent_water=parent_water, **common)
    if sea_ice and not wrf_exact:           # no sea ice on land: adjust_for_seaice_pre
        result = host_arrays.choose(child_land if window is None else child_land[window], 0.0, result)
    return result, counts


def ice_thickness_on_child(thickness, ice, interpolate):
    """The parent's sea-ice thickness (m) on the child's columns, 0 where the parent has no ice.

    ``interpolate`` puts one parent field on the child's grid.  The mean is taken over the parent's ice alone: its
    history holds a number on open water too (the start's 1 m), which is no ice and would thicken or thin the pack's
    edge.  THE BREAKAGE THIS PREVENTS: a child made from a parent's history left ICETHICK in the file and started its
    ice 1 m thick, so the 0.27 m ice of Hudson Bay grew to 1 m in the child and its surface 1.5 K colder than the
    parent's (gpuwm.ocean.seaice.initialize).
    """
    from gpuwm.ingest import host_arrays
    from gpuwm.ingest.field_formula import compute
    thickness, ice = (host_arrays.contiguous(value, np.float32) for value in (thickness, ice))
    metres = interpolate(compute("where((thickness > 0) & (ice > 0), thickness, 0)", thickness=thickness, ice=ice))
    share = interpolate(compute("where((thickness > 0) & (ice > 0), one, 0)", thickness=thickness, ice=ice,
                                one=np.float32(1)))
    metres, share = (host_arrays.contiguous(value, np.float32) for value in (metres, share))
    return compute("where(share > 0, metres / where(share > 0, share, 1), 0)", metres=metres, share=share)


def _donor_copy(field, *, ci, cj):
    """Copy of the coarse cell the child column falls in (interp_fcnm).

    ``field`` is ``(..., ny_parent, nx_parent)`` and ``ci``/``cj`` are
    :func:`gpuwm.core.nest_interp.containing_donor_index`, so a category or
    a 0/1 mask survives the mapping exactly and in its place.
    """
    from gpuwm.ingest import field_formula, host_arrays
    y, x = (field_formula.compute("here + 0 * across", here=here, across=across) for here, across in (
        (np.asarray(cj, np.int32)[:, None], np.asarray(ci, np.int32)[None]),
        (np.asarray(ci, np.int32)[None], np.asarray(cj, np.int32)[:, None])))
    return host_arrays.take_points(np.asarray(field), y, x)


def derive_child_surface_from_parent(
        path, *, placement, num_soil_layers: int,
        ground_water: tuple[str, ...] = ()) -> ChildSurfaceState:
    """Build the child-grid surface state out of the parent's own history.

    THE CLOSED LOOP THIS OPENS (defect #275).  A full-physics child needs
    child-grid land identity and soil state.  Until now the only way to
    supply it was ``--child-surface-from`` pointing at a file on the
    exact child grid, and for a config-driven parent -- the route the
    product steers ERA5 users onto -- no command in the product produced
    one: ``gpuwm run`` writes no ``wrf-native-input/``, ``gpuwm go``
    refuses ``[case_data]`` configs by name, and the prepared-tree route
    needs a front-door manifest the fetch door would only author for one
    source.  So the refusal demanded a file the product could not make,
    and said so only after the parent forecast had been paid for.

    The data was never missing.  The parent's history carries all nine of
    :data:`_SURFACE_REQUIRED_FIELDS` and the landuse identity attributes
    (:data:`gpuwm.io.wrf_output_schema.SURFACE_IDENTITY_OUTPUT_FIELDS`,
    plus the LSM-gated soil family) whenever a land-surface scheme is
    routed -- which a full-physics parent by definition has.  Only the
    GRID was wrong, and putting a parent's surface state on a child grid
    is WRF's own operator, not new science: ``input_from_file = .false.``
    interpolates every field the nest needs from the coarse domain
    (Users' Guide chapter 5; ``med_nest_initial``'s unconditional
    ``med_interp_domain``, share/mediation_integrate.F:670), with the
    surface/soil family going through the Registry's landmask-aware
    ``interp_mask_field`` rather than a plain interpolator.

    WHAT IT COSTS, and why it is a default anyway.  The child inherits
    the parent's land identity at the parent's spacing, which is strictly
    less than a geogrid-built child-grid ``wrfinput`` gives.  It is also
    exactly what a live WRF nest with no input file of its own gets, and
    the product already takes this route for trigger-spawned nests
    (:func:`gpuwm.ingest.nest_spawn_init.spawn_land_state_from_parent`).
    A refusal that names no reachable remedy is not a safeguard; this is
    the reachable remedy, ``--child-surface-from`` stays the
    higher-fidelity one, and the difference is warned about at the front
    door and receipted in the child's report.
    """

    from gpuwm.core.nest_interp import containing_donor_index
    from gpuwm.ingest import field_formula, host_arrays

    path = Path(path)
    child_ny = int(placement.child_ny)
    child_nx = int(placement.child_nx)
    ratio = int(placement.parent_grid_ratio)
    from gpuwm.ingest.ice_snow import UNDER_ICE_FIELDS
    names = [name for name in (*_SURFACE_REQUIRED_FIELDS, *_SURFACE_OPTIONAL_FIELDS, *ground_water)
             if name not in _SURFACE_NOT_DERIVED_FIELDS]
    with open_whole(path, (*names, *UNDER_ICE_FIELDS, "ZS")) as dataset:
        for name, expected in (("south_north", int(placement.parent_ny)),
                               ("west_east", int(placement.parent_nx))):
            actual = len(dataset.dimensions[name]) \
                if name in dataset.dimensions else None
            if actual != expected:
                raise OfflineChildContractError(
                    f"{path} {name}={actual} is not the parent grid "
                    f"{name}={expected} this placement was built against")
        missing_attrs = [name for name in _SURFACE_IDENTITY_ATTRS
                         if name not in dataset.ncattrs()]
        if missing_attrs:
            raise OfflineChildContractError(
                f"{path} lacks landuse identity attributes "
                f"{missing_attrs}, so the child's category semantics "
                "cannot be read off it; " + CHILD_SURFACE_SOURCE_REMEDY)
        identity = {
            "MMINLU": str(dataset.getncattr("MMINLU")).strip(),
            "ISWATER": int(dataset.getncattr("ISWATER")),
            "ISLAKE": int(dataset.getncattr("ISLAKE")),
            "ISICE": int(dataset.getncattr("ISICE")),
            "ISOILWATER": int(dataset.getncattr("ISOILWATER"))
            if "ISOILWATER" in dataset.ncattrs() else 14,
        }
        missing = [name for name in _SURFACE_REQUIRED_FIELDS
                   if name not in dataset.variables]
        if missing:
            # NAMES THE BREAKAGE: without these the child has no land
            # identity or soil state at all, and the remedy is either a
            # parent history that publishes them (the default inventory
            # of any run with a land-surface scheme) or an explicit
            # child-grid file.
            raise OfflineChildContractError(
                f"{path} does not carry the child surface fields "
                f"{missing}, so a child-grid surface state cannot be "
                "derived from it; re-run the parent with a history "
                "selection that keeps the land-surface inventory, or "
                + CHILD_SURFACE_SOURCE_REMEDY)
        if int(num_soil_layers) > 0:
            soil_dim = ("soil_layers_stag" in dataset.dimensions
                        and len(dataset.dimensions["soil_layers_stag"]))
            remap_soil = bool(soil_dim) and parent_soil_onto_child_levels(
                soil_dim, num_soil_layers)
            if soil_dim != int(num_soil_layers) and not remap_soil:
                raise OfflineChildContractError(
                    f"{path} soil_layers_stag={soil_dim} does not match "
                    f"the child LSM's {num_soil_layers} soil layers")
        else:
            remap_soil = False
        parent_zs = (np.asarray(dataset.variables["ZS"][:]).reshape(-1)
                     if remap_soil and "ZS" in dataset.variables else None)
        parent_fields: dict[str, np.ndarray] = {}
        _prefetch_records(dataset, names)
        for name in names:
            if name not in dataset.variables:
                continue
            value = np.asarray(dataset.variables[name][:])
            dimensions = list(dataset.variables[name].dimensions)
            if value.ndim and value.shape[0] == 1 and (
                    dimensions[:1] == ["Time"]):
                value = value[0]
                dimensions = dimensions[1:]
            value = host_arrays.contiguous(value, np.float32)
            _require_finite(path, name, value, dimensions,
                            remedy=_DAMAGED_PARENT_HISTORY)
            parent_fields[name] = value
        _ground_under_the_ice(parent_fields, dataset, identity)
    # A parent that is itself a downscaled child of an earlier version holds
    # 0 K here on water and on coasts, and a mean with a 0 in it can pass for
    # a temperature.
    from gpuwm.ingest.soil import deep_soil_temperature_in_use
    deep = parent_fields["TMN"]
    parent_fields["TMN"] = host_arrays.contiguous(deep_soil_temperature_in_use(
        deep, land=host_arrays.compare(deep, "finite"), skin=parent_fields["TSK"]), np.float32)

    ci = containing_donor_index(child_nx, ratio, int(placement.i_parent_start))
    cj = containing_donor_index(child_ny, ratio, int(placement.j_parent_start))
    parent_lu = parent_fields["LU_INDEX"]
    child_lu = _donor_copy(parent_lu, ci=ci, cj=cj)
    ice = parent_fields.get("SEAICE", parent_fields.get("XICE"))
    land = parent_fields["LANDMASK"]
    land = _donor_copy(host_arrays.compare(land, "above", 0.5) if ice is None else
                       field_formula.compute("(land > 0.5) & ~(ice > 0)", land=land, ice=ice), ci=ci, cj=cj)
    common = dict(nri=ratio, nrj=ratio, i_parent_start=int(placement.i_parent_start),
                  j_parent_start=int(placement.j_parent_start), child_landuse=child_lu, parent_landuse=parent_lu,
                  parent_ice=ice, child_land=land, child_lake=field_formula.compute(
                      "(category == lake) & ~land", category=child_lu, lake=identity["ISLAKE"], land=land),
                  identity=identity)

    fields: dict[str, np.ndarray] = {}
    branch_counts: dict[str, dict[str, int]] = {}
    for name, value in parent_fields.items():
        if name in _SURFACE_DONOR_COPY_FIELDS:
            result = _donor_copy(value, ci=ci, cj=cj)
        elif name == "ICETHICK":
            if ice is None:
                continue
            result = ice_thickness_on_child(
                value, ice, lambda field: surface_field_on_child("SEAICE", field, **common)[0])
        else:
            result, counts = surface_field_on_child(name, value, **common)
            branch_counts[name] = dict(counts)
        result = host_arrays.contiguous(result, np.float32)
        soil_count = (result.shape[0] if remap_soil
                      else int(num_soil_layers))
        expected_shape = ((soil_count, child_ny, child_nx)
                          if name in _SURFACE_SOIL_FIELDS
                          else (child_ny, child_nx))
        if tuple(result.shape) != expected_shape:
            raise OfflineChildContractError(
                f"{path}/{name} derived shape {tuple(result.shape)} != "
                f"{expected_shape}")
        if name in _SURFACE_CATEGORY_FIELDS and not _whole_numbers(result):
            raise OfflineChildContractError(
                f"{path}/{name} derived non-integer categories; a "
                "smoothed category field is not a valid surface identity")
        if not host_arrays.all_finite(result):
            raise OfflineChildContractError(
                f"{path}/{name} derived a non-finite child value")
        fields[name] = result
    if remap_soil:
        fields = noah_soil_onto_ruc_levels(
            fields, parent_zs_m=parent_zs, num_soil_layers=num_soil_layers)

    receipt = MappingProxyType({
        **({"soil_levels_rebuilt": noah_soil_onto_ruc_receipt(
            parent_zs, num_soil_layers)} if remap_soil else {}),
        "path": str(path.resolve()),
        "sha256": _surface_file_sha256(path),
        "source": "parent-history-interpolated",
        "identity": dict(identity),
        "carried_fields": tuple(sorted(fields)),
        "donor_copied_fields": tuple(
            sorted(set(fields) & _SURFACE_DONOR_COPY_FIELDS)),
        "placement": {
            "parent_grid_ratio": ratio,
            "i_parent_start": int(placement.i_parent_start),
            "j_parent_start": int(placement.j_parent_start),
        },
        "mask_interpolation_branches": {
            name: counts for name, counts in sorted(branch_counts.items())},
        "policy": DERIVED_CHILD_SURFACE_POLICY,
        "caveat": DERIVED_CHILD_SURFACE_CAVEAT,
    })
    return ChildSurfaceState(
        path=path.resolve(), fields=MappingProxyType(fields),
        identity=MappingProxyType(identity), receipt=receipt)


@dataclass(frozen=True)
class OfflineChildPlacement:
    """Fixed child placement inside one archived parent grid.

    Starts retain WRF's one-based namelist semantics.  Construction runs the
    exact SINT stencil coverage gate for mass, x-staggered, and y-staggered
    fields, so an invalid footprint fails before any parent data are read.
    """

    parent_nx: int
    parent_ny: int
    child_nx: int
    child_ny: int
    parent_grid_ratio: int
    i_parent_start: int
    j_parent_start: int

    def __post_init__(self) -> None:
        values = (
            self.parent_nx, self.parent_ny, self.child_nx, self.child_ny,
            self.parent_grid_ratio, self.i_parent_start, self.j_parent_start,
        )
        if any(isinstance(value, bool) or int(value) != value for value in values):
            raise OfflineChildContractError(
                "offline-child placement values must be integers")
        if min(self.parent_nx, self.parent_ny, self.child_nx, self.child_ny) < 1:
            raise OfflineChildContractError(
                "offline-child parent/child extents must be positive")
        if self.parent_grid_ratio < 1:
            raise OfflineChildContractError("parent_grid_ratio must be >= 1")
        # Coverage checks include SINT's +-2 donor stencil.
        try:
            for stagger in ("", "x", "y"):
                self.registration(stagger, wrapper="interp")
        except ValueError as error:
            raise ValueError(f"{error}. {self.fit_statement()}") from error

    def start_range(self, axis: str) -> tuple[int, int]:
        """The 1-based starts along ``axis`` ("i" or "j") the stencil admits.

        The same arithmetic as :func:`gpuwm.core.nest_interp.register_nest`
        for the unstaggered and the staggered
        field along that axis: the child's outermost donor parent cell must
        keep two parent cells beyond it on each side (WRF sint.F, ior=2).
        An empty range comes back as ``low > high``.
        """
        from gpuwm.core.nest_interp import _wrapper_offset

        ratio = int(self.parent_grid_ratio)
        n_child, n_parent = ((self.child_nx, self.parent_nx) if axis == "i"
                             else (self.child_ny, self.parent_ny))
        low, high = -(10 ** 9), 10 ** 9
        for staggered in (False, True):
            nc = int(n_child) + staggered
            npar = int(n_parent) + staggered
            offset = _wrapper_offset("interp", staggered, ratio)
            first = offset // ratio              # (n1 - 1) // ratio at n1 = 1 + offset
            last = (nc + offset - 1) // ratio    # at n1 = nc + offset
            low = max(low, 3 - first)            # donor pos + first - 1 >= 2
            high = min(high, npar - 2 - last)    # donor pos + last - 1 <= npar - 3
        return low, high

    def fit_statement(self) -> str:
        """Which starts fit, and the parent cells to keep on each side."""
        ratio = int(self.parent_grid_ratio)
        parts = []
        margins = []
        for axis, span, n_parent, low_side, high_side in (
                ("i", self.child_nx // ratio, self.parent_nx, "west", "east"),
                ("j", self.child_ny // ratio, self.parent_ny, "south", "north")):
            low, high = self.start_range(axis)
            if low > high:
                need = int(n_parent) + (low - high)
                parts.append(f"no {axis}_parent_start fits: along {axis} this "
                             f"child needs a parent of at least {need} cells "
                             f"(this one has {n_parent})")
            else:
                parts.append(f"{axis}_parent_start {low} to {high}")
            margins.append(f"{low - 1} {low_side}")
            margins.append(f"{int(n_parent) - (high - 1 + span)} {high_side}")
        return (f"A {self.child_nx}x{self.child_ny} child at ratio {ratio} in "
                f"this {self.parent_nx}x{self.parent_ny} parent needs "
                + " and ".join(parts)
                + f": at least {', '.join(margins)} parent cells between the "
                  "child and the parent's edges (two beyond its outermost "
                  "donor cell for the +-2 SINT stencil)")

    def registration(self, stagger: str, *, wrapper: str):
        return register_nest(
            nri=self.parent_grid_ratio, nrj=self.parent_grid_ratio,
            i_parent_start=self.i_parent_start,
            j_parent_start=self.j_parent_start,
            child_nx=self.child_nx, child_ny=self.child_ny,
            parent_nx=self.parent_nx, parent_ny=self.parent_ny,
            stagger=stagger, wrapper=wrapper,
        )


@dataclass(frozen=True)
class InterpolatedBoundarySnapshot:
    valid_time: datetime
    fields: Mapping[str, np.ndarray]
    receipt: Mapping[str, object]


@dataclass(frozen=True)
class OfflineBoundaryResult:
    boundaries: LateralBoundaries
    frame_receipts: tuple[Mapping[str, object], ...]
    preparation_seconds: float
    edge_receipt: dict | None = None


@dataclass(frozen=True)
class InterpolatedInitialState:
    valid_time: datetime
    fields: Mapping[str, np.ndarray]
    microphysics: Mapping[str, np.ndarray]
    receipt: Mapping[str, object]


def _read_record(dataset, name: str, *, required: bool = True):
    if name not in dataset.variables:
        if required:
            raise OfflineChildContractError(
                f"{Path(dataset.filepath())} is missing required field {name}")
        return None
    value = np.asarray(dataset.variables[name][:])
    if value.ndim and dataset.variables[name].dimensions[:1] == ("Time",):
        if value.shape[0] != 1:
            raise OfflineChildContractError(
                f"{Path(dataset.filepath())}/{name} needs exactly one Time record")
        value = value[0]
    if value.dtype.kind not in "fiu":
        raise OfflineChildContractError(
            f"{Path(dataset.filepath())}/{name} is not numeric")
    from gpuwm.ingest import host_arrays
    value = host_arrays.contiguous(value, np.float32)
    _require_finite(Path(dataset.filepath()), name, value,
                    [d for d in dataset.variables[name].dimensions
                     if d != "Time"],
                    remedy=_DAMAGED_PARENT_HISTORY)
    from gpuwm.nest_ground import on_first_ground
    value = on_first_ground(dataset, name, value)
    if (name == "SINALPHA" and "XLONG" in dataset.variables
            and all(hasattr(dataset, key) for key in ("MAP_PROJ", "TRUELAT1", "STAND_LON"))):
        # A stock WRF file of a southern Lambert or polar grid holds geogrid's sign: its child's Coriolis turn, slopes
        # and wind maps stood 11 degrees one way where they stand 11 the other.
        from gpuwm.static.projection import stored_sinalpha
        longitude = np.asarray(dataset.variables["XLONG"][:])
        value = np.ascontiguousarray(stored_sinalpha(
            value, longitude[0] if longitude.ndim == 3 else longitude, map_proj=int(dataset.MAP_PROJ),
            truelat1=float(dataset.TRUELAT1), stand_lon=float(dataset.STAND_LON)), dtype=np.float32)
    return value


#: What a reader does about a parent history field with missing values.
_DAMAGED_PARENT_HISTORY = (
    "this parent history file is damaged and must be restored or "
    "regenerated before a child can be made from it")


def _require_finite(path, name: str, value, dimensions, *, remedy: str) -> None:
    """Refuse a field with a missing or non-finite value, naming the cell.

    A missing value (a declared fill, or the NetCDF default fill a writer
    leaves where it set nothing) arrives from the reader as NaN.  The
    refusal names the file, the variable, how many values and the first
    cell, and ``remedy`` says what to do about the file.
    """

    from gpuwm.ingest import host_arrays
    if host_arrays.all_finite(value):
        return
    found = host_arrays.scan(value)
    bad = int(found.non_finite)
    first = tuple(int(k) for k in np.unravel_index(int(found.first_non_finite), np.shape(value)))
    where = ", ".join(f"{d}={k}" for d, k in zip(dimensions, first)) or "the value"
    raise OfflineChildContractError(
        f"{path}/{name} has {bad} missing or "
        f"non-finite value{'s' if bad != 1 else ''} (first at {where}); "
        f"{remedy}")


def _backend_array(value, backend: str):
    if backend == "cpu":
        from gpuwm.ingest import host_arrays
        return host_arrays.contiguous(value, np.float32)
    if backend != "cuda":
        raise OfflineChildContractError(
            f"offline-child backend must be cpu or cuda, got {backend!r}")
    import cupy as cp
    return cp.asarray(value, dtype=cp.float32)


def _to_host(value) -> np.ndarray:
    from gpuwm.ingest import host_arrays
    if isinstance(value, np.ndarray):
        return host_arrays.contiguous(value, np.float32)
    import cupy as cp
    return host_arrays.contiguous(cp.asnumpy(value), np.float32)


def _own_host(value) -> np.ndarray:
    """``value`` as an f32 block in host memory that belongs to the caller."""
    from gpuwm.ingest import host_arrays
    return host_arrays.owned(value, np.float32) if isinstance(value, np.ndarray) else _to_host(value)


def _land(target, value) -> None:
    """Put float32 levels, from the card or from host memory, into their place in a host volume with one copy."""
    from gpuwm.ingest import host_arrays

    if not isinstance(value, np.ndarray):
        value.get(out=target)
    elif not host_arrays.copy_float32(target, value):
        raise ValueError(f"{value.dtype} levels of {value.shape} do not go into {target.dtype} {target.shape}")


def _transported_source_fields(source_mp_physics: int) -> tuple[str, ...]:
    """The admitted parent's transported scalars, as its history files hold them.

    Without the size bins of FAST_SBM, which no history file holds: the child
    makes them (:mod:`gpuwm.offline_child_bins`).
    """
    from types import SimpleNamespace
    from gpuwm.offline_child_bins import made_species
    from gpuwm.core.preflight import nest_field_kinds

    source_mp = int(source_mp_physics)
    if source_mp not in OFFLINE_CHILD_MP_PHYSICS:
        raise OfflineChildContractError(
            _unsupported_parent_clause(source_mp, what="resolved"))
    left_out = {"u", "v", "w", "t", "ph", "mu", *made_species(source_mp)}
    return tuple(name for name in nest_field_kinds(
        SimpleNamespace(moist=True, mp_physics=source_mp)) if name not in left_out)


def _frame_bytes(nx, ny, nz, mp, thermal):
    """FP32 frame in _initial_parent_fields, including all staggers."""
    species = len(_transported_source_fields(mp))
    aerosols = 2 if int(mp) == 28 else 0
    area = nx * ny
    winds = 2 * area + nx + ny
    # T, P, PB, optional THM and species on mass levels, U/V
    # staggered, W/PH/PHB on interfaces, 11 mass surfaces, MAPFAC_U/V,
    # optional aerosol emissions, ZNU, ZNW, P_TOP.
    return 4 * ((3 + thermal + species) * nz * area + nz * winds
                + 3 * (nz + 1) * area + (11 + aerosols) * area + winds
                + 2 * nz + 2)


def _parent_workspace(cfg, source_mp):
    """Additional FP32 volumes per archived parent cell."""
    if cfg.mp_physics == source_mp:
        # Number closure can copy all the source species.
        return len(_transported_source_fields(source_mp))
    # The parent density calculation needs both double-precision
    # geopotentials, their sum and the single-precision hydrostatic work
    # arrays. The converted fields and density replace that work.
    return max(16, len(_transported_source_fields(cfg.mp_physics)) + 4)


def child_preparation_host_bytes(cfg, *, parent_nx, parent_ny, parent_nz,
                                 source_mp_physics, retain_parent=False):
    """Peak ordinary memory while preparing the initial and lateral fields.

    The measured rebalance includes a small archived parent. For a large
    parent, also count its own archive shapes and the two child frames
    that can coexist during interpolation. A strip keeps the starting
    parent throughout terrain rebalance, whereas a frame reader drops it.
    The forecast store is filled later and is priced independently.
    """
    from gpuwm.downscale_pricing import analysis_host_bytes

    x, y, k = int(parent_nx), int(parent_ny), int(parent_nz)
    thermal = int(bool(cfg.use_theta_m))
    parent = _frame_bytes(x, y, k, source_mp_physics, thermal)
    child = _frame_bytes(cfg.nx, cfg.ny, max(k, cfg.nz), cfg.mp_physics, thermal)
    work = _parent_workspace(cfg, source_mp_physics)
    archive = parent + 4 * work * x * y * k + 2 * child
    return max(archive, analysis_host_bytes(cfg) + (parent if retain_parent else 0))


def _child_lateral_host_bytes(cfg, intervals):
    """FP32 value and tendency tables, including W, moments and staggered edges."""
    from gpuwm.offline_child_bins import KEPT_INTERVALS, made_species

    species = len(_transported_source_fields(cfg.mp_physics))
    # U, V, theta, W, phi, the two extra upper faces, and one MU.
    levels = (5 + species) * cfg.nz + 3
    lengths = levels * (cfg.nx + cfg.ny) + 2 * cfg.nz
    # The made species stand for the intervals in use only.
    made = (len(made_species(cfg.mp_physics)) * cfg.nz * (cfg.nx + cfg.ny)
            * min(intervals, KEPT_INTERVALS))
    return 4 * 2 * 2 * cfg.spec_bdy_width * (lengths * intervals + made)


def _motion_workspace(cfg, contract, placement, policy):
    """Experimental transports hold a previous donor through the next SINT.

    Return that donor and the larger motion phase, in bytes. The ordinary
    linear interpolator and packed strips use neither.
    """
    if policy not in ("auto", "steering"):
        return 0, 0
    from gpuwm.core.moist import WRF_MOIST_ARRAY_SPECIES

    names = child_condensate(cfg, _transported_source_fields(cfg.mp_physics))
    n = len(names)
    plane = 4 * placement.parent_nx * placement.parent_ny
    parent = plane * int(contract.frames[0].dimensions["bottom_top"])
    if policy == "steering":
        # motion_donor holds winds and, for matching ladders and schemes,
        # the coupled parent species. A changed ladder uses host snapshots.
        same = cfg.eta_levels is None and cfg.mp_physics == contract.source_mp_physics
        prior = 2 * plane + (n * parent if same else 0)
        return prior, 2 * prior + 5 * parent + 4 * cfg.nx * cfg.ny * cfg.nz
    # offline_transport._donor reads and stacks the new species, extracts
    # the water masses and keeps both winds and their collocated values.
    water = sum(name in WRF_MOIST_ARRAY_SPECIES for name in names)
    ring = 4 * 2 * cfg.spec_bdy_width * (cfg.nx + cfg.ny) * cfg.nz
    prior = n * parent + (water + 3) * plane + ring
    donor = prior + (2 * n + water + 6) * parent
    # _pair retains the two endpoints and interiors, the linear and
    # transported rows, and the interpolation work for both trajectories.
    pair = 2 * prior + 12 * n * ring
    return prior, max(donor, pair)


def require_child_motion_room(cfg, contract, placement, policy, free_bytes):
    """Do not admit whole trajectory fields on a batched SINT price."""
    if free_bytes is None or policy not in ("auto", "steering"):
        return 0
    from gpuwm.ingest.preparation_price import context_bytes

    prior, peak = _motion_workspace(cfg, contract, placement, policy)
    need = peak + context_bytes()
    if need > free_bytes:
        gib = 1 << 30
        raise OfflineChildContractError(
            f"Child transport {policy} needs about {need / gib:.2f} GiB on the card "
            f"and {free_bytes / gib:.2f} GiB is free. Its trajectories retain whole "
            "donor fields. Choose a smaller parent or --child-transport linear.")
    return prior


def require_child_host_room(cfg, contract, placement, *, strip, options, forecast=None,
                            frame_count=None, cpu_transport=None):
    """Check an archived child before geography, or recheck the store before use."""
    from tilestream.hostroom import host_room
    from gpuwm.core.resident_admission import memory_gate_overridden

    if memory_gate_overridden():
        return
    retained = strip is not None
    # Two cached intervals, a prefetched one and its endpoint sides.
    count = len(contract.frames) if frame_count is None else frame_count
    intervals = 4 if retained else max(1, count - 1)
    tables = _child_lateral_host_bytes(cfg, intervals)
    x, y = int(placement.parent_nx), int(placement.parent_ny)
    k = int(contract.frames[0].dimensions["bottom_top"])
    source = contract.source_mp_physics
    preparation = run = 0
    if forecast is None:
        preparation = child_preparation_host_bytes(
            cfg, parent_nx=x, parent_ny=y, parent_nz=k,
            source_mp_physics=source, retain_parent=retained)
        prior, motion = _motion_workspace(cfg, contract, placement, cpu_transport)
        preparation = max(preparation + prior, motion)
    else:
        # The forecast envelope already includes default forcing. Substitute
        # the actual archived child's FP32 tables instead of charging twice.
        run = (getattr(forecast, "peak_host_bytes", forecast.host_bytes)
               - forecast.boundary_table_bytes)
        if retained:
            # A live strip's donor and prefetch survive into the tile sweeps.
            # Opposite sides are packed together, one axis at a time.
            from gpuwm.downscale_pricing import ANALYSIS_BYTES_PER_CELL
            packed = 2 * cfg.spec_bdy_width * max(cfg.nx, cfg.ny) * max(k, cfg.nz)
            run += _frame_bytes(x, y, k, source, int(bool(cfg.use_theta_m)))
            run += max(4 * _parent_workspace(cfg, source) * x * y * k,
                       ANALYSIS_BYTES_PER_CELL * packed)
    room = host_room(budget_bytes=getattr(options, "host_budget_bytes", None))
    refusal = room.refusal(preparation_bytes=preparation, forecast_bytes=run,
                           persistent_bytes=tables)
    if refusal:
        raise OfflineChildContractError(refusal)


def _resolve_source_physics(
        source_mp_physics: int | None,
        physics_binding: ParentPhysicsBinding | None,
        morr_rimed_ice: int | None,
) -> tuple[int, int | None]:
    if physics_binding is not None:
        if (source_mp_physics is not None
                and int(source_mp_physics) != int(physics_binding.mp_physics)):
            raise OfflineChildContractError(
                "declared source mp_physics conflicts with companion binding")
        source_mp_physics = int(physics_binding.mp_physics)
        if physics_binding.morr_rimed_ice is not None:
            if (morr_rimed_ice is not None
                    and int(morr_rimed_ice)
                    != int(physics_binding.morr_rimed_ice)):
                raise OfflineChildContractError(
                    "declared morr_rimed_ice conflicts with companion binding")
            morr_rimed_ice = int(physics_binding.morr_rimed_ice)
    if source_mp_physics is None:
        raise OfflineChildContractError(
            "source physics must be bound from a companion setup record")
    source_mp_physics = int(source_mp_physics)
    if source_mp_physics not in OFFLINE_CHILD_MP_PHYSICS:
        raise OfflineChildContractError(
            _unsupported_parent_clause(source_mp_physics, what="resolved"))
    return source_mp_physics, morr_rimed_ice


# Condensate and vapor mass have the same physical lower bound, but never
# the number-moment absolute floor. Keep original corrupt source data visible.
_POSITIVE_MASS_FIELDS = _MASS_FIELDS + ("qh",)


def _validate_parent_mass_fields(moisture):
    from gpuwm.ingest import host_arrays
    for name in _POSITIVE_MASS_FIELDS:
        if name not in moisture:
            continue
        if host_arrays.outside(moisture[name], 0.0, host_arrays._LARGEST):
            raise OfflineChildContractError(
                f"parent history mass field {name} is non-finite or negative before interpolation")


def _prefetch_records(dataset, names):
    """Batch reads through the existing decoder, leaving field checks in order."""
    if not callable(getattr(dataset, "prefetch", None)):
        return
    selected = list(dict.fromkeys(name for name in names if name in dataset.variables))
    try:
        dataset.prefetch(selected)
    except MemoryError as exc:
        from gpuwm.child_inputs import resource_refusal
        resource_refusal(exc)
    except (netcdf_bridge.NetcdfDecodeError, OSError, ValueError):
        # Retry in field order: a decoder refusal must still name the
        # first bad field, and an earlier contract error takes precedence.
        pass


def _raw_parent_state(dataset, source_mp_physics: int, *, use_theta_m=0,
                      extra=()):
    core = ("T", "U", "V", "W", "PH", "MU", "MUB", "MAPFAC_M",
            "MAPFAC_U", "MAPFAC_V", "ZNU", "ZNW", "P_TOP")
    wrf_mapping = _scheme_wrf_to_state(int(source_mp_physics))
    inverse = {state_name: wrf_name for wrf_name, state_name in wrf_mapping.items()}
    transported = _transported_source_fields(source_mp_physics)
    # A parent with ``use_theta_m = 0`` holds no moist temperature, or its dry one under that name.
    native = use_theta_m and int(getattr(dataset, "USE_THETA_M", 0)) == 1 and "THM" in dataset.variables
    _prefetch_records(dataset, (*core, *(("THM",) if native else ()),
                                *(inverse.get(key) for key in transported), *extra))
    raw = {name: _read_record(dataset, name) for name in core}
    if native:
        raw["THM"] = _read_record(dataset, "THM")
    moisture = {}
    missing = []
    for name in transported:
        wrf_name = inverse.get(name)
        if wrf_name is None:
            missing.append(name)
            continue
        moisture[name] = _read_record(dataset, wrf_name)
    if missing:
        raise OfflineChildContractError(
            "history reader has no bound WRF variable mapping for parent "
            f"mp_physics={source_mp_physics} fields {missing}")
    _validate_parent_mass_fields(moisture)
    if use_theta_m and not native:
        raw["THM"] = _formed_moist_theta(raw["T"], moisture.get("qv"))
    return raw, moisture


def _formed_moist_theta(theta, vapour):
    """The moist temperature of a parent whose files hold only the dry one, as WRF's start_em forms it."""
    global _FORMED_THM_TOLD
    if not _FORMED_THM_TOLD:
        _FORMED_THM_TOLD = True
        from gpuwm.explain import tell
        tell("the parent's files hold no moist temperature (THM of use_theta_m = 1), "
             "so the child forms it from T and QVAPOR as WRF does at a start")
    if vapour is None:
        return theta
    from gpuwm.ingest import host_arrays
    return host_arrays.moist_theta(theta, vapour, c.RVOVRD, moist=True)


_FORMED_THM_TOLD = False


def _vertical_coefficients(raw, dataset):
    znw = np.asarray(raw["ZNW"], dtype=np.float64).reshape(-1)
    znu = np.asarray(raw["ZNU"], dtype=np.float64).reshape(-1)
    if znw.size != znu.size + 1 or not np.all(np.diff(znw) < 0.0):
        raise OfflineChildContractError("parent ZNU/ZNW are not one valid eta grid")
    p_top_values = np.asarray(raw["P_TOP"], dtype=np.float64).reshape(-1)
    if p_top_values.size != 1:
        raise OfflineChildContractError("parent P_TOP must be scalar")
    hybrid_opt = int(getattr(dataset, "HYBRID_OPT", 2))
    etac = float(getattr(dataset, "ETAC", 0.2))
    from gpuwm.core.constants import P0
    coeffs = compute_hybrid_coeffs(
        znw, hybrid_opt, etac, float(P0), float(p_top_values[0]))
    return coeffs, hybrid_opt, etac, float(p_top_values[0])


def _own_coordinate(child_cfg, hybrid_opt, etac):
    """``(hybrid_opt, etac)`` of a child whose hybrid coordinate is not its parent's, or ``None``.

    Options 0 and 1 are both the terrain-following coordinate, which reads no ``etac``.  History files hold ETAC as
    FP32 and a configuration the user's decimal, so 0.2 and FP32(0.2) are one value: the last FP32 digit is allowed.
    """
    if child_cfg is None or getattr(child_cfg, "hybrid_opt", None) is None or getattr(child_cfg, "etac", None) is None:
        return None
    ours, theirs = int(child_cfg.hybrid_opt), int(hybrid_opt)
    if ours in (0, 1) and theirs in (0, 1):
        return None
    if ours == theirs and np.isclose(float(child_cfg.etac), float(etac), rtol=0.0,
                                     atol=abs(float(np.spacing(np.float32(etac))))):
        return None
    return ours, float(child_cfg.etac)



#: Fields on the child's own ladder are rebuilt, not interpolated: ``PB`` is
#: an exact function of the ladder and ``MUB``, and both geopotentials come
#: from the discrete hydrostatic recurrence.  Everything else is rebinned.
_LADDER_INDEPENDENT_INITIAL_FIELDS = frozenset({
    "MU", "MUB", "HGT", "PSFC", "MAPFAC_M", "MAPFAC_U", "MAPFAC_V", "F", "E",
    "SINALPHA", "COSALPHA", "XLAT", "XLONG", "XLAT_U", "XLONG_U", "XLAT_V",
    "XLONG_V",
})


def resolve_child_ladder(child_eta_levels, *, nz: int | None = None):
    """Validate one declared child ladder, or ``None`` for 'inherit'.

    ``None`` is the shipped trajectory: the child takes its parent's ladder
    verbatim and nothing in this module remaps anything.
    """

    if child_eta_levels is None:
        return None
    znw = np.asarray(child_eta_levels, dtype=np.float64).reshape(-1)
    if nz is not None and znw.size != int(nz) + 1:
        raise OfflineChildContractError(
            f"child ladder has {znw.size} interfaces but the child config "
            f"declares nz={nz}, which needs {int(nz) + 1}: the ladder and "
            "the level count have to describe one grid")
    if znw.size < 2 or znw[0] != 1.0 or znw[-1] != 0.0 or not np.all(
            np.diff(znw) < 0.0):
        raise OfflineChildContractError(
            "child eta_levels must decrease strictly from 1.0 at the surface "
            f"to 0.0 at the model top, got {znw[0]!r} .. {znw[-1]!r}: a "
            "non-monotone ladder folds the coordinate and the reference dry "
            "pressure stops decreasing with height")
    return znw


def _mass_edges(znw, mu, hybrid_opt, etac, p_top):
    return dry_mass_edges(np.asarray(znw, dtype=np.float64),
                          hybrid_opt=int(hybrid_opt), etac=float(etac),
                          p_top=float(p_top),
                          mu=np.asarray(mu, dtype=np.float64))


def _remap_geopotential(phi, src_edges, dst_edges):
    """Remap ``alt = dphi/dm`` and rebuild, rather than interpolating PHI.

    PHI is a coordinate quantity, not an extensive one.  Rebuilding it from
    the remapped ``alt`` through the same recurrence
    ``gpuwm/core/grid.py`` :: ``make_base_state`` uses means the child's own
    ``update_diagnostics`` recovers exactly the ``alt`` that was remapped, so
    the state satisfies the dycore's discrete hydrostatic relation instead of
    merely coming close to it.  It also conserves the column's geopotential
    DEPTH exactly, so the child's model top sits where the parent's did.
    """

    from gpuwm.ingest.host_arrays import contiguous

    phi = contiguous(phi)
    alt = geopotential_thickness_per_mass(phi, src_edges)
    return rebuild_geopotential(
        phi[0], remap_layer_means(src_edges, alt, dst_edges), dst_edges)


#: The water species whose weight the vertical momentum equation carries
#: (WRF calc_cq sums them), by state name.  A tuple, because the order of the
#: sum is part of its last digits; qi2 and qi3 are the further ice categories
#: of mp 52 and 55.  A rime mass (qir) or a total (qt) is part of a mass here.
_LOADING_SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "qh", "qi2", "qi3")
#: Layer fields with a vertical gradient the physics reads: a refined layer
#: gets a limited linear profile, not one value.  Hydrometeor masses and their
#: numbers keep one value per parent layer, so their ratio is the parent's.
_PROFILE_FIELDS = frozenset({"T", "THM", "U", "V", "qv", "u", "v", "theta"})


def _balanced_child_geopotential(phi, *, mu, parent_znw, child_znw,
                                 theta_parent, theta_child, qv_parent,
                                 qv_child, water_parent, water_child,
                                 hybrid_opt, etac, p_top, hypsometric_opt, own=None):
    """Total geopotential and pressure of a column moved onto another ladder.

    The dycore derives pressure from the geopotential's layer thickness and
    accelerates a parcel by the difference between that pressure's gradient
    and the weight of the air and water between the two layers.  Rebinning
    ``dphi/dm`` gives every child layer inside one parent layer the same
    pressure, so the gradient between them is zero and the start state falls
    at 9.8 m/s2 there, with the opposite push across the parent's interfaces.

    So the pressure is moved, not the thickness.  The parent's pressure is
    its moist hydrostatic pressure plus a departure; the hydrostatic part is
    integrated again on the child's ladder with the child's own water (the
    integral WRF's ``rebalance`` takes, module_initialize_real.F:5171-5207),
    the departure is remapped, the inverse density follows from the equation
    of state and the geopotential from the hypsometric relation the child
    integrates with.  The child starts with the vertical accelerations of its
    parent's own state.

    ``theta`` is the potential temperature (moist where the engine carries
    moist theta, then with ``qv`` zero).  ``own`` is the child's
    ``(hybrid_opt, etac)`` where it is not the parent's.  Returns
    ``(phi, pressure)``.
    """

    from gpuwm.ingest import host_arrays

    def side(znw, option, bend, *fields):
        co = compute_hybrid_coeffs(np.asarray(znw, dtype=np.float64), int(option), float(bend), float(c.P0),
                                   float(p_top))
        return (co["c3f"], co["c4f"], co["c3h"], co["c4h"], *fields)

    qv_parent, qv_child = (None if np.ndim(value) == 0 else value for value in (qv_parent, qv_child))
    return host_arrays.balanced_geopotential(
        phi, mu, side(parent_znw, hybrid_opt, etac, theta_parent, qv_parent, water_parent),
        side(child_znw, *(own or (hybrid_opt, etac)), theta_child, qv_child, water_child),
        (c.P0, c.RD, c.RVOVRD, c.CP / c.CV, -c.CV / c.CP, p_top), hypsometric_opt)


def _same_ladder(parent_znw, child_znw) -> bool:
    return np.array_equal(np.asarray(parent_znw, dtype=np.float64).reshape(-1),
                          np.asarray(child_znw, dtype=np.float64).reshape(-1))


def _loading(mixing, shape):
    """Total water per unit dry mass, from the species present."""

    from gpuwm.ingest import host_arrays

    held = [host_arrays.contiguous(mixing[name]) for name in _LOADING_SPECIES if name in mixing]
    return host_arrays.sum_fields(held) if held else np.zeros(shape, dtype=np.float64)


def _remap_initial_state_to_child_ladder(
        fields, source_mixing, *, parent_znw, child_znw, hybrid_opt, etac,
        p_top, hypsometric_opt=2, own=None):
    """Move one horizontally-SINTed parent state onto the child's ladder.

    ``hybrid_opt`` and ``etac`` are the parent's, ``own`` the child's pair where
    it is another one: the same levels then lie at other pressures.

    Runs once, on the host, in float64, after the horizontal interpolation
    and before anything is uploaded.  The integration loop never sees it.

    Total fields are remapped and the perturbations re-derived against the
    NEW base state: a perturbation is bookkeeping relative to a base that is
    itself changing here, so remapping one directly would carry the parent's
    base into the child's.
    """

    from gpuwm.ingest import host_arrays
    plus, less = host_arrays.plus, host_arrays.less

    receipts = []
    host = {name: host_arrays.contiguous(value) for name, value in fields.items()}
    mub = host["MUB"]
    mu_total = plus(mub, host["MU"])
    target = own or (hybrid_opt, etac)
    hyc = compute_hybrid_coeffs(np.asarray(child_znw, dtype=np.float64),
                               int(target[0]), float(target[1]), float(c.P0),
                               float(p_top))

    base_src = _mass_edges(parent_znw, mub, hybrid_opt, etac, p_top)
    base_dst = _mass_edges(child_znw, mub, *target, p_top)
    tot_src = _mass_edges(parent_znw, mu_total, hybrid_opt, etac, p_top)
    tot_dst = _mass_edges(child_znw, mu_total, *target, p_top)

    out = {name: value for name, value in fields.items()
           if name in _LADDER_INDEPENDENT_INITIAL_FIELDS}

    # PB is an exact function of the ladder and MUB -- the same expression
    # make_base_state evaluates -- so it is RECOMPUTED, never rebinned.
    out["PB"] = host_arrays.ladder(hyc["c3h"], hyc["c4h"], mub, top=float(p_top))[0]
    out["PHB"] = _remap_geopotential(host["PHB"], base_src, base_dst)

    # Total potential temperature, then the perturbation against 300 K (the
    # child's own base theta is derived downstream from the new PB/PHB).
    thermal = "THM" if "THM" in host else "T"
    theta_parent = plus(host[thermal], 300.0)
    theta = remap_layer_means(tot_src, theta_parent, tot_dst, linear=True)
    receipts.append(remap_receipt("theta", tot_src, theta_parent, tot_dst,
                                  theta))
    out[thermal] = less(theta, 300.0)

    out["W"] = remap_interface_values(tot_src, host["W"], tot_dst)
    # Momentum carries the mass at its own faces, the same convention
    # _couple_parent uses for the boundary route.
    for name, faces in (("U", mu_at_u_faces), ("V", mu_at_v_faces)):
        if name not in host:
            continue
        mu_face = _edge_pinned(np.asarray(faces(mu_total), dtype=np.float64),
                               mu_total, axis=1 if name == "U" else 0)
        src = _mass_edges(parent_znw, mu_face, hybrid_opt, etac, p_top)
        dst = _mass_edges(child_znw, mu_face, *target, p_top)
        out[name] = remap_layer_means(src, host[name], dst, linear=True)

    child_mixing = {}
    for name, value in source_mixing.items():
        array = host_arrays.contiguous(value)
        remapped = remap_layer_means(tot_src, array, tot_dst,
                                     linear=name in _PROFILE_FIELDS)
        receipts.append(remap_receipt(name, tot_src, array, tot_dst, remapped))
        child_mixing[name] = remapped

    # Total geopotential in the vertical balance the parent's state had, then
    # the perturbation against the NEW base.
    phi_parent = plus(host["PHB"], host["PH"])
    if own is None and _same_ladder(parent_znw, child_znw):
        out["PH"] = less(phi_parent, out["PHB"])
        if "P" in host:
            out["P"] = host["P"]
    else:
        source = {name: host_arrays.contiguous(_to_host(value))
                  for name, value in source_mixing.items()
                  if name in _LOADING_SPECIES}
        moist = thermal == "THM"
        phi_total, pressure = _balanced_child_geopotential(
            phi_parent, mu=mu_total, parent_znw=parent_znw,
            child_znw=child_znw, theta_parent=theta_parent,
            theta_child=theta,
            qv_parent=(0.0 if moist or "qv" not in source else source["qv"]),
            qv_child=(0.0 if moist or "qv" not in child_mixing
                      else child_mixing["qv"]),
            water_parent=_loading(source, host[thermal].shape),
            water_child=_loading(child_mixing, theta.shape),
            hybrid_opt=hybrid_opt, etac=etac, p_top=p_top,
            hypsometric_opt=hypsometric_opt, own=own)
        out["PH"] = less(phi_total, out["PHB"])
        if "P" in host:
            out["P"] = less(pressure, out["PB"])

    if thermal == "THM":
        out["T"] = host_arrays.dry_theta(theta, child_mixing["qv"], c.RVOVRD)
    znu = 0.5 * (np.asarray(child_znw)[:-1] + np.asarray(child_znw)[1:])
    out["ZNW"] = np.asarray(child_znw, dtype=np.float64)
    out["ZNU"] = znu
    out["P_TOP"] = np.asarray([float(p_top)], dtype=np.float64)

    # Anything not named above rides through UNCHANGED, which is correct only
    # for a field that does not live on the ladder.  A field that does would
    # otherwise reach the child at the PARENT's level count inside a dict
    # whose other members are on the child's -- a mixed-nz state that the
    # shape checks downstream would not all catch.  Refused by name instead:
    # a 3-D field added to _INITIAL_CORE_FIELDS later has to be given a
    # weight here, and the refusal says so.
    parent_levels = {int(np.asarray(parent_znw).size),
                     int(np.asarray(parent_znw).size) - 1}
    for name, value in fields.items():
        if name in out:
            continue
        array = np.asarray(value)
        if array.ndim >= 3 and int(array.shape[0]) in parent_levels:
            raise OfflineChildContractError(
                f"{name} has {array.shape[0]} levels on the parent's ladder "
                "and no remap weight in "
                "_remap_initial_state_to_child_ladder, so a child on its own "
                "ladder would receive it at the parent's level count while "
                "every other field arrived at the child's.  Give it a weight "
                "(mass for a layer field, interface for a staggered one) or "
                "add it to _LADDER_INDEPENDENT_INITIAL_FIELDS if it does not "
                "live on the ladder.")
        out[name] = value
    return out, child_mixing, receipts

_INITIAL_FIELD_STAGGER = MappingProxyType({
    "U": "x", "V": "y", "MAPFAC_U": "x", "MAPFAC_V": "y",
    "XLAT_U": "x", "XLONG_U": "x", "XLAT_V": "y", "XLONG_V": "y",
})
_INITIAL_CORE_FIELDS = (
    "T", "U", "V", "W", "PH", "MU", "PHB", "MUB", "HGT", "P", "PB",
    "PSFC", "MAPFAC_M", "MAPFAC_U", "MAPFAC_V", "F", "E",
    "SINALPHA", "COSALPHA", "XLAT", "XLONG",
)


def longitudes_are_cut(longitude) -> bool:
    """Whether a grid's longitudes jump: it crosses 180 degrees or holds a pole."""
    from gpuwm.ingest import field_formula

    return field_formula.greatest("degrees", degrees=longitude) - field_formula.smallest(
        "degrees", degrees=longitude) > 180.0


def sint_longitude(longitude, latitude, registration) -> np.ndarray:
    """Child longitudes (degrees, -180..180) of a parent whose own jump.

    Interpolating 179.97 beside -179.97 as numbers puts a band of child
    columns at any longitude in between, and their sun, by hours.  The
    position on the parallel plane (cos lat cos lon, cos lat sin lon) is
    smooth across 180 degrees and at a pole, so that is what is interpolated.
    """
    from gpuwm.ingest import host_arrays
    return host_arrays.plane_longitude(*(
        sint(part, registration) for part in host_arrays.parallel_plane(latitude, longitude)))


def _initial_field_names(source_mp_physics, use_theta_m):
    initial_fields = _INITIAL_CORE_FIELDS + (("THM",) if use_theta_m else ())
    source_emission = tuple(
        wrf_name for wrf_name, _ in _surface_emission_rows(source_mp_physics))
    if source_emission:
        # Read them as REQUIRED.  A missing QNWFA2D is not a stream a child
        # may be silently built from: nothing downstream re-derives it (see
        # _AEROSOL_SURFACE_EMISSION_WRF), so tolerating the absence would
        # produce a finite, bounded, aerosol-emission-free forecast.
        initial_fields = initial_fields + source_emission
    return initial_fields


def _initial_parent_fields(path, source_mp_physics, use_theta_m):
    with _ParentHistory(path) as dataset:
        return _initial_records(dataset, source_mp_physics, use_theta_m)


def _initial_records(dataset, source_mp_physics, use_theta_m):
    """All a start takes from one frame of its parent: ``(raw, moisture, vertical)``.

    The only list of it.  The whole frame and the columns under the child alone (gpuwm.parent_window) are both read by
    this function, so a field added here reaches the child whichever way its parent is read.
    """
    initial_fields = _initial_field_names(source_mp_physics, use_theta_m)
    raw, moisture = _raw_parent_state(
        dataset, int(source_mp_physics), use_theta_m=use_theta_m,
        extra=initial_fields)
    for name in initial_fields:
        if name not in raw:
            raw[name] = _read_record(dataset, name)
    if int(source_mp_physics) in _RIME_FACTOR and _RIME in dataset.variables:
        raw[_RIME] = _read_record(dataset, _RIME)
    return raw, moisture, _vertical_coefficients(raw, dataset)


class InitialDonors:
    """Initial parent arrays, handed once to the strip on the same file."""

    def __init__(self, path, *, for_strip=True):
        from gpuwm.child_inputs import _settled, _stamp

        self.for_strip = for_strip
        self.state = self.stamp = self._reader = None
        try:
            info = Path(path).stat()
            if _settled(info):
                self.stamp = _stamp(info)
        except OSError:
            pass

    def start(self, path, mp, use_theta_m):
        from gpuwm.child_inputs import read_beside

        if self.stamp is not None:
            self._reader = read_beside(_initial_parent_fields, path, mp, use_theta_m)

    def discard_read(self):
        """Release speculative storage before retrying a mandatory allocation."""
        reader, self._reader = self._reader, None
        if reader is None:
            return False
        if not reader.cancel():
            reader.exception()  # join the read, the foreground still validates
        return True

    def ready(self, path):
        from gpuwm.child_inputs import _stamp

        reader, self._reader = self._reader, None
        stamp = self.stamp
        if not self.for_strip:
            # No strip consumer. Drop the raw donor state at interpolation
            # even on the ordinary read after a speculative failure.
            self.stamp = None
        if reader is not None:
            try:
                fields = reader.result()
                if stamp == _stamp(Path(path).stat()):
                    return fields
            except Exception:
                # The ordinary read owns any failure at the usual time,
                # after the plan and the live memory gate have passed.
                pass
        return None

    def take(self, path):
        from gpuwm.child_inputs import _stamp

        state, self.state = self.state, None
        if state is not None:
            try:
                if self.stamp == _stamp(Path(path).stat()):
                    return state
            except OSError:
                pass
        return None


def _sint_parent(value, registration, backend, batch_levels):
    """Interpolate one archived field, optionally landing level batches on the host.

    SINT uses the full horizontal stencil independently at each level.  Keep
    its backend and registration, including any packed opposite edge tables.
    The complete result must be available before the field-wide clamp.
    """
    if batch_levels is None:
        return sint(_backend_array(value, backend), registration)
    if batch_levels < 1:
        raise ValueError("batch_levels must be positive")
    if value.ndim == 2 or len(value) <= batch_levels:
        return _to_host(sint(_backend_array(value, backend), registration))
    out = np.empty((len(value), registration.nyc, registration.nxc), dtype=np.float32)
    for k in range(0, len(value), batch_levels):
        levels = slice(k, k + batch_levels)
        _land(out[levels], sint(_backend_array(value[levels], backend), registration))
    return out


def interpolate_parent_initial_state(
        path: str | Path, placement: OfflineChildPlacement, *,
        source_mp_physics: int | None = None,
        physics_binding: ParentPhysicsBinding | None = None,
        target_mp_physics: int | None = None,
        morr_rimed_ice: int | None = None, backend: str = "cpu",
        child_eta_levels=None, child_cfg=None, geography=None, _donors=None,
        _initial_donors=None, batch_levels: int | None = None,
        _boundary_reads=None, _frames=None, _kept=None,
) -> InterpolatedInitialState:
    """SINT one archived parent state into a standalone child cold start.

    With ``geography`` ``None`` the child inherits the SINT parent terrain
    and base state, as every child did before engine item E3, and the
    receipt says ``sint-parent-inherited``.  With a
    :class:`gpuwm.offline_child_geography.ChildGeography`, the interpolated
    state is moved onto the child's OWN terrain the way WRF's ``ndown``
    moves it (:func:`_onto_child_terrain`): the two terrains are blended
    across the child's boundary zone (``blend_terrain``) and the state is
    rebalanced onto the blend (ndown's ``rebalance``), after the vertical
    remap onto the child's own ladder when it declares one, which is
    ndown's order (``vertical_interp`` before ``rebalance_driver``).

    A child of a DIFFERENT microphysics scheme is converted on the parent's
    own grid first, by the online nest edge's contract and kernel
    (:func:`_convert_parent_microphysics`), and the target scheme's fields
    are what gets interpolated -- the live lane's order.  ``child_cfg`` is
    the child's RunConfig when the caller has one; it supplies the
    switches the contract reads (rimed-category options, WDM6's CCN seed).

    ``_kept`` names the rows and columns a carry overwrites before the first
    step (:func:`gpuwm.moving_start.kept_ground`): the columns there are left
    at rest, all others get the words of a whole start.
    """

    source_mp_physics, morr_rimed_ice = _resolve_source_physics(
        source_mp_physics, physics_binding, morr_rimed_ice)
    backend = str(backend).strip().lower()
    target_mp = int(source_mp_physics if target_mp_physics is None
                    else target_mp_physics)
    transition = None
    if target_mp != int(source_mp_physics):
        transition = _offline_transition_contract(
            int(source_mp_physics), target_mp,
            morr_rimed_ice=morr_rimed_ice,
            hail_opt=(None if physics_binding is None
                      else physics_binding.hail_opt),
            child_cfg=child_cfg)
    hypsometric_opt = int(getattr(child_cfg, "hypsometric_opt", 2))
    info = (_donors.info if _donors is not None else
            _frames.info(path) if _frames is not None else
            inspect_parent_history_frame(path, source_mp_physics=source_mp_physics))
    expected = (placement.parent_ny, placement.parent_nx)
    actual = (info.dimensions["south_north"], info.dimensions["west_east"])
    if actual != expected:
        raise OfflineChildContractError(
            f"parent history mass grid {actual} != placement parent grid {expected}")
    started = time.perf_counter()
    use_theta_m = int(getattr(child_cfg, "use_theta_m", 0))
    initial_fields = _initial_field_names(source_mp_physics, use_theta_m)
    part = None
    if _donors is None and _frames is not None:
        part = _frames.take(path)
    if _donors is not None:
        raw, moisture = _donors.raw, _donors.moisture
        coeffs, hybrid_opt, etac, p_top = _donors.vertical
    elif part is not None:
        # The columns under this child alone, on a grid of their own.
        placement = part.placement
        raw, moisture = part.raw, part.moisture
        coeffs, hybrid_opt, etac, p_top = part.vertical
    else:
        ready = None if _initial_donors is None else _initial_donors.ready(path)
        if ready is None:
            ready = _initial_parent_fields(path, source_mp_physics, use_theta_m)
        raw, moisture, (coeffs, hybrid_opt, etac, p_top) = ready
        del ready
        if _initial_donors is not None and _initial_donors.stamp is not None:
            _initial_donors.state = raw, moisture, (coeffs, hybrid_opt, etac, p_top)
    from gpuwm.moving_analysis import copy_to_host, horizontal
    owned = copy_to_host()

    def interpolate():
        registrations = {
            "": placement.registration("", wrapper="interp"),
            "x": placement.registration("x", wrapper="interp"),
            "y": placement.registration("y", wrapper="interp"),
        }
        interpolated = {}
        for name in initial_fields:
            registration = registrations[_INITIAL_FIELD_STAGGER.get(name, "")]
            latitude = name.replace("XLONG", "XLAT")
            if (name.startswith("XLONG") and latitude in raw
                    and (longitudes_are_cut(raw[name]) if part is None else name in part.jumps)):
                longitude = sint_longitude(raw[name], raw[latitude], registration)
                interpolated[name] = (_backend_array(longitude, backend)
                                      if batch_levels is None else longitude)
                continue
            interpolated[name] = _sint_parent(
                raw[name], registration, backend, batch_levels)
        conversion_receipt = None
        donor = moisture
        if transition is None and _donors is None:
            rimed = _rimed_mass(raw, moisture, source_mp_physics)
            donor = {**moisture, **rimed} if rimed else moisture
        if transition is not None:
            # Diagnose the target scheme on the PARENT, then interpolate: the
            # converted fields replace the parent's own species as the donor
            # of everything below, so the clamp's reference peaks are the
            # converted fields' own.
            def convert(raw, moisture, coeffs, host_bands=True):
                return _convert_parent_microphysics(
                    transition,
                    _parent_transition_donor(
                        raw, moisture, coeffs, p_top=p_top,
                        hypsometric_opt=hypsometric_opt, target_mp_physics=target_mp,
                        needs_the_temperature=transition.needs_the_temperature()),
                    coupled=False, backend=backend, hypsometric_opt=hypsometric_opt,
                    host_bands=host_bands)

            converted = convert(raw, moisture, coeffs, batch_levels is not None)
            conversion_receipt = converted.receipt()
            donor = converted.fields
            from gpuwm.ingest.handover_numbers import (
                MORRISON_HANDOVER_NUMBERS, closure_active)
            if target_mp == 10 and closure_active(child_cfg):
                # The edge has no temperature to size Morrison's particles by.
                # On this offline route the numbers the parent does not hold are
                # diagnosed from the converted masses instead, on the parent's
                # own grid (gpuwm/ingest/handover_numbers.py); the rain and ice
                # numbers the edge carried stay the parent's.
                donor = {name: _own_host(value) for name, value in donor.items()}
                for _, number in MORRISON_HANDOVER_NUMBERS:
                    if number in donor and (
                            transition.number_source(number) is None
                            or moisture.get(number) is None):
                        donor[number][...] = 0.0
                close_child_numbers(10, donor, raw, morr_rimed_ice=morr_rimed_ice,
                                    cfg=child_cfg)
        source_mixing = {
            name: _sint_parent(value, registrations[""], backend, batch_levels)
            for name, value in donor.items()
        }
        # The number moments carry magnitudes of 1e3..1e9 per kilogram, so a
        # float32 SINT can round one across zero.  Applied BEFORE any consumer:
        # the engine's radiation gate refuses a negative nr at the first
        # radiative call.  That is correct; the artefact is what has to go.
        initial_clamp = clamp_sint_undershoot_mapping(
            source_mixing, reference_fields=getattr(_donors, "number_reference", None))
        # Actual nonnegative archived cloud water can land at -6e-22 kg/kg
        # after SINT. Reuse the bounded eight-ULP policy with the DONOR scale,
        # and no absolute floor; larger negatives still reach the strict gate.
        initial_clamp.update(clamp_sint_undershoot_mapping(
            source_mixing, names=_POSITIVE_MASS_FIELDS, floor_scale=0.0,
            reference_fields={name: _to_host(value) for name, value in donor.items()} if part is None else
            _frames.peaks(part, donor, source_mixing, convert=None if transition is None else convert)))
        fields = {name: _to_host(value) for name, value in interpolated.items()}
        if owned:
            source_mixing = {name: _to_host(value) for name, value in source_mixing.items()}
            # A paired placement can retain its registration past this call.
            for reg in registrations.values():
                reg._device.clear()
        return fields, source_mixing, conversion_receipt, initial_clamp

    fields, source_mixing, conversion_receipt, initial_clamp = horizontal(interpolate)
    constants = {"ZNU", "ZNW", "P_TOP"}
    fields.update({name: np.array(raw[name], copy=True, dtype=np.float32)
                   for name in constants})
    child_znw = resolve_child_ladder(child_eta_levels)
    own = _own_coordinate(child_cfg, hybrid_opt, etac)
    inherited_levels = child_znw is None and own is not None
    if inherited_levels:
        child_znw = np.array(raw["ZNW"], dtype=np.float64).reshape(-1)
    raw_znw = raw["ZNW"] if child_znw is not None else None
    most_rimed = float(np.max(raw[_RIME])) if _RIME in source_mixing else None
    if _donors is None and (_initial_donors is None or _initial_donors.stamp is None):
        raw = {}
        moisture = {}
    parent_coordinate = hybrid_opt, etac
    if own is not None:
        # After the remap the state lies on the child's coordinate.
        hybrid_opt, etac = own
    if most_rimed is None and _donors is None and transition is None and source_mp_physics in _RIME_FACTOR:
        from gpuwm.explain import tell
        tell(f"gpuwm downscale: {Path(path).name} holds no {_RIME}, so the child's ice starts unrimed.")

    def columns(fields, source_mixing, terrain=None):
        if use_theta_m:
            from gpuwm.ingest import host_arrays
            fields["T"] = host_arrays.moist_theta(fields["THM"], _to_host(source_mixing["qv"]), c.RVOVRD, moist=False)
        remap_receipts = ()
        carried_pressure = None
        if (getattr(geography, "keeps_parent_pressure", False)
                and child_cfg is not None and "qv" in source_mixing):
            # Retain only a scalar pressure departure per mass cell before
            # remapping. The host and edge-window paths meet here.
            carried_pressure = _carried_pressure(
                fields, _to_host(source_mixing["qv"]), child_znw, child_cfg,
                *parent_coordinate, p_top, own)
        # The child's own ladder, when it declares one.  A child that declares
        # nothing never reaches this branch and its state is bitwise what it was
        # before per-domain ladders existed.  A child with the parent's levels
        # and another hybrid coordinate takes it too: its levels lie elsewhere.
        if child_znw is not None:
            parent_znw = np.asarray(raw_znw, dtype=np.float64).reshape(-1)
            source_mixing = {name: _to_host(value) for name, value in source_mixing.items()}

            def remap():
                return _remap_initial_state_to_child_ladder(
                    fields, source_mixing, parent_znw=parent_znw, child_znw=child_znw,
                    hybrid_opt=parent_coordinate[0], etac=parent_coordinate[1], p_top=p_top,
                    hypsometric_opt=hypsometric_opt, own=own)

            if _boundary_reads is None:
                fields, source_mixing, remap_receipts = remap()
            else:
                fields, source_mixing, remap_receipts = _boundary_reads.during_remap(
                    remap, placement, geography, child_cfg, backend, batch_levels)
            # PHB stays float64.  The remap above produced the child's base
            # geopotential in float64 on a ladder the parent never had, and
            # DomainState.set_base_geopotential subtracts the float32 store
            # from it to build dphb_resid -- the correction that stops the
            # diagnosed pressure degrading as 1/dz.  Rounding it here made
            # that subtraction identically zero, so the FP32 EOS remedy was
            # OFF on precisely the deep-column route it exists for, while
            # being on everywhere else.  Every other consumer casts to
            # float32 explicitly at its own use (``assign`` below), so this
            # widens nothing downstream.  On the NO-ladder route this block
            # does not run at all and PHB arrives float32 from the archive,
            # where the information genuinely does not exist.
            from gpuwm.ingest import host_arrays
            fields = {name: host_arrays.contiguous(value, np.float64 if name == "PHB" else np.float32)
                      for name, value in fields.items()}
        if most_rimed is not None:
            # Off the species again before any of them is weighed or coupled.
            source_mixing = dict(source_mixing)
            fields[_RIME] = _rime_factor(
                _to_host(source_mixing.pop(_RIME)),
                _to_host(source_mixing[_RIME_FACTOR[source_mp_physics][0]]), most_rimed,
                None if part is None else lambda: _frames.greatest(part, _RIME))
        terrain_receipt = None
        if geography is not None:
            fields, terrain_receipt = _onto_child_terrain(
                fields, source_mixing, geography=geography, child_cfg=child_cfg,
                hybrid_opt=hybrid_opt, etac=etac, p_top=p_top,
                boundary_only=_donors is not None,
                carried_pressure=carried_pressure, terrain_child=terrain)
        return fields, source_mixing, remap_receipts, terrain_receipt

    if _kept is None:
        fields, source_mixing, remap_receipts, terrain_receipt = columns(fields, source_mixing)
    else:
        from gpuwm.moving_start import start_around
        from gpuwm.offline_child_geography import base_on_terrain

        def base(made):
            return base_on_terrain(_child_coordinate(made, hybrid_opt, etac, p_top), terrain,
                                   p_top, child_cfg.base_temp, child_cfg.hypsometric_opt)

        terrain = _child_terrain(fields, geography, child_cfg)[1]
        fields, source_mixing, remap_receipts, terrain_receipt = start_around(
            fields, source_mixing, _kept, columns, terrain=terrain, base=base)
    # Every child number beside a mass, last, on the child's own state: the
    # parent's numbers ride the interpolation, and what is still at zero
    # beside a positive mass (a moment the parent's scheme does not carry,
    # or a SINT clamp) is diagnosed (gpuwm/ingest/handover_numbers.py).
    # This state is also every own-terrain boundary frame
    # (_own_geography_boundary_snapshot), so the ring gets the same numbers.
    # Exact mode (correct-mode key hydrometeor_handover_numbers off) hands
    # back the interpolated species untouched, as before the closure.
    from gpuwm.ingest.handover_numbers import closure_active
    number_closure = None
    if closure_active(child_cfg):
        source_mixing = {name: _own_host(value) for name, value in source_mixing.items()}
        number_closure = close_child_numbers(
            target_mp, source_mixing, fields,
            morr_rimed_ice=(morr_rimed_ice if morr_rimed_ice is not None
                            else getattr(child_cfg, "morr_rimed_ice", 1)),
            cfg=child_cfg)
    else:
        source_mixing = {name: _to_host(value)
                         for name, value in source_mixing.items()}
    if use_theta_m:
        # Derive history/closure theta from the exact FP32 fields the child
        # stores, after any host FP64 vertical remap and terrain rebalance.
        from gpuwm.ingest import host_arrays
        fields["T"] = host_arrays.moist_theta(fields["THM"], source_mixing["qv"], c.RVOVRD, moist=False)
    receipt = MappingProxyType({
        "path": str(Path(path).resolve()),
        "valid_time": info.valid_time.isoformat(),
        "geometry_sha256": info.geometry_sha256,
        "source_mp_physics": int(source_mp_physics),
        "advisory_inferred_mp_physics": info.inferred_mp_physics,
        "source_physics_binding": (
            None if physics_binding is None else dict(physics_binding.receipt())),
        "target_mp_physics": target_mp,
        "backend": backend,
        **({"use_theta_m": 1} if use_theta_m else {}),
        "positive_definite_clamp": initial_clamp,
        "terrain_policy": ("sint-parent-inherited" if terrain_receipt is None
                           else terrain_receipt["policy"]),
        "spinup_policy": (
            "new-standalone-child; source held physics tendencies and "
            "scheduler state are not inherited"),
        "hybrid_opt": hybrid_opt,
        "etac": etac,
        "p_top": p_top,
        # None when the child inherited its parent's ladder.  Otherwise the
        # measured conservation of every field that was rebinned: a remap
        # that quietly failed to conserve must not look like one that did.
        "vertical_remap": None if child_znw is None else {
            "source_levels": int(np.asarray(raw_znw).size - 1),
            "target_levels": int(child_znw.size - 1),
            "child_eta_levels": tuple(float(v) for v in child_znw),
            **({} if own is None else _coordinate_receipt(parent_coordinate, inherited_levels)),
            "fields": tuple(item.summary() for item in remap_receipts),
            "max_relative_drift": max(
                (item.max_relative_drift for item in remap_receipts),
                default=0.0),
        },
        "conversion": None if conversion_receipt is None else dict(conversion_receipt),
        "number_closure": number_closure,
        "seconds": time.perf_counter() - started,
        **({} if terrain_receipt is None else {"terrain": terrain_receipt}),
    })
    return InterpolatedInitialState(
        info.valid_time, MappingProxyType(fields),
        MappingProxyType(source_mixing), receipt)


def close_child_numbers(target_mp, mixing, fields, *, morr_rimed_ice=1, cfg):
    """Diagnose the child's numbers that sit at zero beside a positive mass.

    ``mixing`` holds the child's uncoupled species (per kg), changed in
    place; ``fields`` the child's T (perturbation theta), P and PB on the
    same grid; ``cfg`` the child's RunConfig.  Returns the closure receipt,
    or None when the scheme closes nothing (single-moment, or the closure off:
    exact mode or a strict WRF process).
    """

    from gpuwm.ingest import handover_numbers as hn

    if not hn.closure_active(cfg):
        return None
    pairs = hn.handover_number_pairs(int(target_mp), cfg)
    if not pairs:
        return None
    masses = {m: mixing[m] for m, _ in pairs if m in mixing}
    numbers = {n: mixing[n] for _, n in pairs if n in mixing}
    from gpuwm.boundary_fields import graupel_volume_field
    volume = graupel_volume_field(target_mp)
    if volume in mixing:
        numbers[volume] = mixing[volume]
    xland = fields.get("XLAND")
    return hn.close_numbers(
        int(target_mp), masses, numbers,
        air=hn.CellAir(theta=fields["T"], offset=300.0, pressure=fields["P"], base=fields["PB"], vapour=mixing["qv"]),
        rimed=int(morr_rimed_ice if morr_rimed_ice is not None else 1),
        nwfa=mixing.get("nwfa"),
        xland=None if xland is None else np.asarray(xland)[None],
        bound_thompson=True)


def _parent_departures(fields, before):
    """What the parent's pressure and geopotential hold beyond ``before``, its own terrain's :func:`rebalance`."""
    from gpuwm.ingest import host_arrays

    return tuple(host_arrays.less(host_arrays.contiguous(_to_host(fields[name])), reference)
                 for name, reference in (("P", before.p), ("PH", before.ph)))


def _with_parent_departures(columns, pressure, geopotential):
    """``columns`` with the parent's own pressure and geopotential, changed by the terrain alone.

    ``rebalance`` gives every column the weight of its dry air and vapour.
    The parent's columns carry rain, ice and cloud too, and a storm's
    pressure is not a weight: both are in the departures
    (:func:`_parent_departures`).  THE
    BREAKAGE THIS PREVENTS: the ground a moving nest newly covers started
    0.7 to 0.9 hPa below the ground beside it, and the step ran through the
    whole nest as a wave.  WRF's moving nest keeps the interpolated
    geopotential (dyn_em/start_em.F, ``rebalance`` = 0) for the same reason.
    """
    from gpuwm.ingest import host_arrays

    p = host_arrays.plus(columns.p, pressure)
    lowest = host_arrays.less(host_arrays.contiguous(p[0]), host_arrays.contiguous(columns.p[0]))
    return replace(columns, p=p, ph=host_arrays.plus(columns.ph, geopotential), psfc=host_arrays.plus(columns.psfc, lowest))


def _same_archived_ladder(parent, child):
    """The history stores ZNW as float32. A config may carry extra digits."""
    return np.array_equal(np.asarray(parent, dtype=np.float32).reshape(-1),
                          np.asarray(child, dtype=np.float32).reshape(-1))


def _carried_pressure(fields, vapour, target, cfg, hybrid, etac, top, own=None):
    """Pressure beyond the weight of dry air and vapour, on the source ladder.

    SINT limits fields level by level. Vertical differences of separately
    limited PH can give a spurious pressure oscillation even on an unchanged
    ladder. Take pressure itself from SINT. Transfer only its departure from
    the reference balance and leave the weight of the new layers to ndown.
    """
    from gpuwm.ingest import host_arrays as host
    from gpuwm.offline_child_geography import rebalance_to_child_terrain

    source = host.contiguous(fields["ZNW"]).reshape(-1)
    coord = make_vertical_coord(source.size - 1, hybrid_opt=int(hybrid),
                                etac=float(etac), eta_levels=source)
    finalize_vertical_coord(coord, float(top))
    ground = host.contiguous(fields["HGT"])
    before = rebalance_to_child_terrain(
        theta=fields["T"], mu=fields["MU"], qv=vapour, coord=coord, p_top=float(top),
        terrain_interpolated=ground, terrain_child=ground,
        base_temp=float(cfg.base_temp), hypsometric_opt=int(cfg.hypsometric_opt))
    pressure = host.plus(host.contiguous(fields["PB"]), fields["P"])
    delta = host.less(pressure, host.plus(before.base.pb, before.p))
    if target is None or (own is None and _same_archived_ladder(source, target)):
        return delta
    del before, pressure
    mass = host.plus(host.contiguous(fields["MUB"]), fields["MU"])
    src = _mass_edges(source, mass, hybrid, etac, top)
    dst = _mass_edges(target, mass, *(own or (hybrid, etac)), top)
    return remap_layer_means(src, delta, dst, linear=True)


def _coordinate_receipt(parent, inherited_levels):
    """What a remap onto the child's own hybrid coordinate adds to its record."""
    return {"parent_hybrid_opt": int(parent[0]), "parent_etac": float(parent[1]),
            **({"levels": "the parent's"} if inherited_levels else {})}


def _balance_after_remap(columns, delta, coord, mass, vapour, top, hypso):
    """Reconstruct the thickness that diagnoses the transferred pressure.

    The remapped PHB comes from layer thickness and the terrain's PHB
    from an analytic profile. Restoring the old PH perturbation on this
    new base creates a staircase in the thickness. Invert the model's moist EOS and
    use the real-data start's residual-aware split on the child base.
    """
    from gpuwm.ingest import host_arrays as host

    p = host.plus(columns.p, delta)
    total = host.plus(columns.base.pb, p)
    theta = host.plus(columns.theta, c.T0)
    tv = theta * (1.0 + c.RVOVRD * host.contiguous(vapour))
    alpha = (c.RD / c.P0) * tv * pm.power(total / c.P0, -c.CV / c.CP)
    dry = host.plus(columns.base.mub, mass)
    ph = host.geopotential_split(columns.base.phb, coord, dry, alpha, float(top), int(hypso))
    return replace(columns, p=p, ph=ph, alt=alpha, psfc=host.plus(columns.psfc, delta[0]))


def _child_coordinate(fields, hybrid_opt, etac, p_top):
    znw = np.asarray(fields["ZNW"], dtype=np.float64).reshape(-1)
    coord = make_vertical_coord(znw.size - 1, hybrid_opt=int(hybrid_opt),
                                etac=float(etac), eta_levels=znw)
    finalize_vertical_coord(coord, float(p_top))
    return coord


def _child_terrain(fields, geography, child_cfg):
    """The parent's terrain on the child's grid, and the child's own blended into it across the boundary zone."""
    from gpuwm.ingest import host_arrays
    from gpuwm.offline_child_geography import WRF_BLEND_WIDTH, blend_child_terrain

    interpolated = host_arrays.contiguous(fields["HGT"])
    return interpolated, blend_child_terrain(
        interpolated, geography.terrain,
        spec_bdy_width=int(child_cfg.spec_bdy_width), blend_width=WRF_BLEND_WIDTH)


def _onto_child_terrain(fields, source_mixing, *, geography, child_cfg,
                        hybrid_opt, etac, p_top, boundary_only=False,
                        carried_pressure=None, terrain_child=None):
    """Move one interpolated child state onto the child's own terrain.

    WRF ndown's two steps, in its order (main/ndown_em.F:586-710): the
    parent's interpolated terrain and the child's own are blended across the
    child's boundary zone (``blend_terrain``), and the state is rebalanced
    onto the blend (``rebalance``,
    :func:`gpuwm.offline_child_geography.rebalance_to_child_terrain`).
    Every boundary frame takes the same two steps
    (:func:`_own_geography_boundary_snapshot`), so the boundary strips are
    made on exactly the terrain under the rows they are applied to.

    The base state comes back in float64 (``MUB``, ``PB``, ``PHB``): the
    child's base on its own terrain is analytic, and
    :func:`_base_from_interpolated_initial` re-derives the inverse density
    and base potential temperature from those three, so rounding them here
    would put a float32 step between the base the state was balanced on
    and the base the child integrates on.
    """

    from gpuwm.offline_child_geography import (
        OWN_TERRAIN_POLICY, WRF_BLEND_WIDTH, rebalance_to_child_terrain)

    if child_cfg is None:
        raise OfflineChildContractError(
            "a child on its own terrain is rebalanced with its own config "
            "(spec_bdy_width, base_temp, hypsometric_opt); pass child_cfg")
    if "qv" not in source_mixing:
        raise OfflineChildContractError(
            "a child on its own terrain is rebalanced with its vapour, and "
            "the interpolated state carries no qv")
    coord = _child_coordinate(fields, hybrid_opt, etac, p_top)
    from gpuwm.ingest import host_arrays
    spec_bdy_width = int(child_cfg.spec_bdy_width)
    # Throughout the specified and relaxation rows the blend is exactly
    # the interpolated parent terrain. Packed windows contain only those rows.
    # Part of a child is handed its part of the whole child's blend.
    if boundary_only or terrain_child is not None:
        terrain_interpolated = host_arrays.contiguous(fields["HGT"])
        terrain_child = terrain_interpolated if boundary_only else terrain_child
    else:
        terrain_interpolated, terrain_child = _child_terrain(fields, geography, child_cfg)

    vapour = _to_host(source_mixing["qv"])
    condensate = None
    weighed = ()
    if getattr(geography, "weighs_all_water", False):
        # The masses the child's own vertical momentum equation carries.
        weighed = tuple(name for name in _LOADING_SPECIES if name in source_mixing and name != "qv")
        if weighed:
            condensate = host_arrays.sum_fields(
                [host_arrays.contiguous(_to_host(source_mixing[name])) for name in weighed])
    columns = rebalance_to_child_terrain(
        theta=fields["T"], mu=fields["MU"], qv=vapour,
        coord=coord, p_top=float(p_top),
        terrain_interpolated=terrain_interpolated,
        terrain_child=terrain_child, base_temp=float(child_cfg.base_temp),
        hypsometric_opt=int(child_cfg.hypsometric_opt), condensate=condensate)
    if carried_pressure is not None:
        columns = _balance_after_remap(
            columns, carried_pressure, coord, fields["MU"], vapour,
            p_top, child_cfg.hypsometric_opt)
    out = dict(fields)
    for _drop in ("HGT", "MUB", "PB", "PHB", "T", "PH", "P", "PSFC"):
        out.pop(_drop, None)
    base = columns.base
    if not boundary_only and getattr(child_cfg, "nest_storm_start", False):
        out["START_HGT"] = terrain_interpolated
    lowest = host_arrays.scan(columns.theta_shift[0])
    out.update({
        "MUB": base.mub, "PB": base.pb, "PHB": base.phb,
        **{name: host_arrays.contiguous(value, np.float32) for name, value in (
            ("HGT", terrain_child), ("T", columns.theta), ("PH", columns.ph), ("P", columns.p),
            ("PSFC", columns.psfc))},
    })
    columns = None
    base = None
    if getattr(child_cfg, "use_theta_m", 0):
        out["THM"] = host_arrays.moist_theta(out["T"], _to_host(source_mixing["qv"]), c.RVOVRD, moist=True)
    rise, drop, mean, top_before, top = host_arrays.terrain_change(terrain_interpolated, terrain_child)
    receipt = {
        "policy": OWN_TERRAIN_POLICY,
        "method": "WRF v4.7.1 ndown: blend_terrain (dyn_em/"
                  "nest_init_utils.F:712-785) then rebalance (dyn_em/"
                  "module_initialize_real.F:4982-5266), every frame",
        "blend": {"spec_bdy_width": spec_bdy_width,
                  "blend_width": WRF_BLEND_WIDTH},
        "terrain_change_m": {
            "max_rise": rise, "max_drop": drop, "mean_abs": mean},
        "terrain_m": {"interpolated_max": top_before, "child_max": top},
        "theta_shift_k": {"lowest_level_min": lowest.least, "lowest_level_max": lowest.greatest},
        "geography_sha256": str(geography.receipt.get("terrain_sha256")),
        **({"pressure": "the parent's, changed by the terrain alone"}
           if getattr(geography, "keeps_parent_pressure", False) else {}),
        **({"pressure": "the weight of dry air, vapour and " + ", ".join(weighed)}
           if weighed else {}),
    }
    return out, receipt


def _child_base_geopotential(phb_parent, mub, *, parent_znw, child_znw,
                             hybrid_opt, etac, p_top, own=None):
    """The child ladder's base geopotential, from the parent's own PHB.

    Shared by the initial-state and lateral-boundary routes so the boundary
    strips are relative to exactly the base state the domain was built on; a
    second, subtly different reconstruction here would put a step in the
    geopotential at the edge of the relaxation zone.
    """

    return _remap_geopotential(
        phb_parent,
        _mass_edges(parent_znw, mub, hybrid_opt, etac, p_top),
        _mass_edges(child_znw, mub, *(own or (hybrid_opt, etac)), p_top))


def _remap_boundary_snapshot_to_child_ladder(
        interpolated, *, child_mub, child_phb, parent_znw, child_znw,
        hybrid_opt, etac, p_top, moisture_names, hypsometric_opt=2,
        use_theta_m=0, own=None):
    """Move one SINTed, COUPLED boundary strip onto the child's ladder.

    The strips arrive coupled by the parent ladder's ``chm``/``chf``
    (:func:`_couple_parent`).  Coupling is a per-layer mass weight, so a
    coupled field is not rebinnable as it stands: it is uncoupled on the
    child with the parent ladder's weight, remapped, and recoupled with the
    child ladder's.  Uncoupling against a weight built from the child's own
    ``mu`` is the convention this module already uses for the cross-physics
    boundary edge, not a second one invented here.
    """

    receipts = []
    # ``interpolated`` arrives on the PREPROCESS BACKEND: on the default
    # cuda route every value in it is a device array, which is why the
    # field loop below reads each one through ``_to_host``.  ``mu`` is
    # read here instead of there, and reading it with ``np.asarray``
    # made `gpuwm downscale --child-levels` -- the whole reason this
    # function exists -- die on its first boundary frame with CuPy's
    # "Implicit conversion to a NumPy array is not allowed", at exit 1,
    # on the default backend.
    child_mu = np.asarray(child_mub, dtype=np.float64) + np.asarray(
        _to_host(interpolated["mu"])[0], dtype=np.float64)

    def coeffs_for(znw, option, bend):
        return compute_hybrid_coeffs(np.asarray(znw, dtype=np.float64),
                                     int(option), float(bend),
                                     float(c.P0), float(p_top))

    target = own or (hybrid_opt, etac)
    src_c, dst_c = coeffs_for(parent_znw, hybrid_opt, etac), coeffs_for(child_znw, *target)
    faces = {
        "": child_mu,
        "x": _edge_pinned(np.asarray(mu_at_u_faces(child_mu),
                                     dtype=np.float64), child_mu, axis=1),
        "y": _edge_pinned(np.asarray(mu_at_v_faces(child_mu),
                                     dtype=np.float64), child_mu, axis=0),
    }
    stagger = {"u": "x", "v": "y"}
    edges = {key: (_mass_edges(parent_znw, value, hybrid_opt, etac, p_top),
                   _mass_edges(child_znw, value, *target, p_top))
             for key, value in faces.items()}

    from gpuwm.ingest import host_arrays

    def weigh(field, co, level, mu_face, divide=False):
        return host_arrays.weigh(field, co["c1" + level], co["c2" + level], mu_face, divide=divide)

    out = {"mu": interpolated["mu"]}
    plain_layers, child_layers = {}, {}
    # The geopotential last: it is balanced with the remapped theta and water.
    for name in sorted(interpolated, key=lambda item: item == "phi"):
        value = interpolated[name]
        if name == "mu":
            continue
        key = stagger.get(name, "")
        mu_face = faces[key]
        src_edges, dst_edges = edges[key]
        array = host_arrays.contiguous(_to_host(value))
        if name in ("w", "phi"):
            plain = weigh(array, src_c, "f", mu_face, divide=True)
            if name == "phi":
                # Total geopotential in the parent's own vertical balance
                # (the initial state's rule), then made a perturbation
                # against the CHILD's base again.
                total = host_arrays.plus(host_arrays.contiguous(child_phb), plain)
                if own is not None or not _same_ladder(parent_znw, child_znw):
                    dry = not use_theta_m and "qv" in plain_layers
                    total, _ = _balanced_child_geopotential(
                        total, mu=child_mu, parent_znw=parent_znw,
                        child_znw=child_znw,
                        theta_parent=host_arrays.plus(plain_layers["theta"], 300.0),
                        theta_child=host_arrays.plus(child_layers["theta"], 300.0),
                        qv_parent=plain_layers["qv"] if dry else 0.0,
                        qv_child=child_layers["qv"] if dry else 0.0,
                        water_parent=_loading(
                            plain_layers, plain_layers["theta"].shape),
                        water_child=_loading(
                            child_layers, child_layers["theta"].shape),
                        hybrid_opt=hybrid_opt, etac=etac, p_top=p_top,
                        hypsometric_opt=hypsometric_opt, own=own)
                child_base = _child_base_geopotential(
                    child_phb, np.asarray(child_mub, dtype=np.float64),
                    parent_znw=parent_znw, child_znw=child_znw,
                    hybrid_opt=hybrid_opt, etac=etac, p_top=p_top, own=own)
                remapped = host_arrays.less(total, child_base)
            else:
                remapped = remap_interface_values(src_edges, plain, dst_edges)
            out[name] = weigh(remapped, dst_c, "f", mu_face)
            continue
        plain = weigh(array, src_c, "h", mu_face, divide=True)
        remapped = remap_layer_means(src_edges, plain, dst_edges,
                                     linear=name in _PROFILE_FIELDS)
        if name == "theta" or name in _LOADING_SPECIES:
            plain_layers[name], child_layers[name] = plain, remapped
        if name in moisture_names or name == "theta":
            receipts.append(
                remap_receipt(name, src_edges, plain, dst_edges, remapped))
        out[name] = weigh(remapped, dst_c, "h", mu_face)
    return out, receipts


def _edge_pinned(face, centre, *, axis):
    """``mu`` at a staggered face, with the outer faces pinned to the centre.

    The same convention :func:`_couple_parent` uses; kept in one place so the
    two routes cannot drift apart.
    """

    face = np.array(face, dtype=np.float64, copy=True)
    if axis == 1:
        face[:, 0] = centre[:, 0]
        face[:, -1] = centre[:, -1]
    else:
        face[0, :] = centre[0, :]
        face[-1, :] = centre[-1, :]
    return face

def _base_from_interpolated_initial(initial: InterpolatedInitialState,
                                    cfg):
    fields = initial.fields
    znw = np.asarray(fields["ZNW"], dtype=np.float64).reshape(-1)
    coord = make_vertical_coord(
        cfg.nz, hybrid_opt=int(initial.receipt["hybrid_opt"]),
        etac=float(initial.receipt["etac"]), eta_levels=znw)
    p_top = float(np.asarray(fields["P_TOP"]).reshape(-1)[0])
    finalize_vertical_coord(coord, p_top)
    from gpuwm.ingest import host_arrays
    mub, pb, phb = (host_arrays.contiguous(fields[name]) for name in ("MUB", "PB", "PHB"))
    if pb.shape != (cfg.nz, cfg.ny, cfg.nx):
        raise OfflineChildContractError(
            f"interpolated PB shape {pb.shape} does not match child")
    if phb.shape != (cfg.nz + 1, cfg.ny, cfg.nx):
        raise OfflineChildContractError(
            f"interpolated PHB shape {phb.shape} does not match child")
    if cfg.hypsometric_opt not in (1, 2):
        raise OfflineChildContractError(
            f"unsupported hypsometric_opt={cfg.hypsometric_opt}")
    alb, thb, wrong = host_arrays.base_from_columns(
        mub, pb, phb, coord, (p_top, c.RD, c.P0, c.RCP), int(cfg.hypsometric_opt))
    if wrong:
        raise OfflineChildContractError((
            "interpolated parent base has non-positive hydrostatic increments",
            "interpolated parent PHB/PB imply invalid base inverse density",
            "interpolated parent base implies invalid base potential temperature")[wrong - 1])
    return coord, BaseState(
        mub=mub, p_top=p_top, pb=pb, alb=alb, thb=thb, phb=phb,
        terrain_z=host_arrays.contiguous(fields["HGT"]))


def _require_prepared_child_ladder(initial, cfg) -> None:
    """The prepared state and the child config must name ONE ladder.

    A prepared state carries the ladder it was remapped onto.  If the config
    handed to this function names a different one, the arrays would be built
    against a coordinate the state was never interpolated to -- the level
    counts might even agree while the interfaces sit elsewhere, so the shape
    checks downstream would pass and the child would integrate a state whose
    layers are not where its coordinate says they are.
    """

    prepared = initial.receipt.get("vertical_remap")
    declared = None if cfg.eta_levels is None else tuple(
        float(value) for value in cfg.eta_levels)
    if prepared is None:
        if declared is not None:
            raise OfflineChildContractError(
                f"child config declares its own {len(declared) - 1}-level "
                "eta ladder but the prepared state was built on the parent's "
                "ladder: pass child_eta_levels to "
                "interpolate_parent_initial_state so the state is remapped "
                "onto the ladder the child will integrate on")
        return
    if declared is None and "levels" in prepared:
        return
    if declared is None:
        raise OfflineChildContractError(
            f"prepared state was remapped onto a "
            f"{prepared['target_levels']}-level child ladder but the child "
            "config declares no eta_levels: the config has to carry the "
            "ladder the state was built for")
    if declared != tuple(prepared["child_eta_levels"]):
        raise OfflineChildContractError(
            f"child config eta_levels ({len(declared) - 1} levels) is not "
            f"the ladder the state was prepared on "
            f"({prepared['target_levels']} levels): the state would be "
            "loaded against a coordinate it was never remapped to")


def require_runnable_child_radiation(cfg, p_top: float):
    """Refuse a child ladder this domain's own radiation cannot run.  Returns ``cfg``.

    ``RunConfig`` carries no model-top pressure, so
    ``validate_run_config`` reaches
    ``validate_resolved_physics_vertical_levels`` with ``p_top=None`` and the
    radiation cap-layer arithmetic is skipped (gpuwm/physics_compat.py, the
    "RunConfig-only checks" branch).  That was unreachable while a child's nz
    was pinned to its parent's and real parents run ~50 levels; a child that
    may now name its own deeper ladder can walk straight into it, and the run
    would die at the FIRST radiative call -- after the fetch, the SINT, the
    remap and the whole preparation had been paid for.  The parent archive
    knows the model top, so the check runs with it.

    ONE function, three doors, like the root-forcing rule beside it:
    ``gpuwm downscale``'s plan review and the runner's admission both reach
    it through :func:`require_runnable_child_radiation_from_archive`, which
    reads the model top off the parent tape before anything is fetched or
    interpolated, and the state builder below calls it again with the
    interpolation's own receipt.  Until plan review asked, a ladder this
    deep planned clean on ``--dry-run`` and the run died at the first
    radiative call, after the fetch, the SINT, the remap and the whole
    preparation had been paid for.
    """

    from gpuwm.physics_compat import (
        PhysicsVerticalPreflightError,
        validate_resolved_physics_vertical_levels,
    )

    try:
        from gpuwm.config import DEFAULT_COLUMN_CHUNK
        validate_resolved_physics_vertical_levels(cfg, p_top=float(p_top), column_chunk=DEFAULT_COLUMN_CHUNK)
    except PhysicsVerticalPreflightError as exc:
        raise OfflineChildContractError(
            f"child nz={cfg.nz} at the parent's p_top={float(p_top):g} Pa "
            f"exceeds a radiation adapter's layer ceiling: {exc}") from exc
    return cfg


def parent_archive_p_top(parent_frame):
    """The archived parent's model-top pressure, or ``None``.

    Read straight off the tape, from the same ``P_TOP`` variable the
    interpolation's vertical coefficients are built from
    (:func:`_vertical_coefficients`), so plan review and the state builder
    are asking about one number.  ``None`` when the frame does not carry
    it or carries more than one value: the later door still holds the rule
    with the receipt's own figure, and a review that cannot read the model
    top must not invent one.
    """

    if parent_frame is None:
        return None
    try:
        # Through the history wrapper, so a frame the reader refuses is a
        # sentence naming it rather than the decoder's traceback.
        with _ParentHistory(parent_frame) as dataset:
            variable = dataset.variables.get("P_TOP")
            if variable is None:
                return None
            values = np.asarray(variable[:], dtype=np.float64).reshape(-1)
    except OSError:
        return None
    if values.size != 1:
        return None
    return float(values[0])


def require_runnable_child_radiation_from_archive(cfg, parent_frame, *, return_top=False):
    """The radiation ladder rule, asked BEFORE anything is interpolated.

    The plan-review and admission doors hold parent frames and no
    interpolation receipt, so they read the model top off the tape and put
    the same question to the same function.  A frame that does not carry
    ``P_TOP`` leaves the rule to the state builder, which always has the
    receipt. Return the same reading for the column workspace price
    when requested, otherwise return ``cfg`` as before.
    """

    p_top = parent_archive_p_top(parent_frame)
    if p_top is not None:
        require_runnable_child_radiation(cfg, p_top)
    return p_top if return_top else cfg


def _climatology_surface_emission(initial, cfg) -> dict:
    """QNWFA2D/QNIFA2D for an mp=28 child of a parent of another scheme.

    WRF's climatology branch (module_initialize_real.F:4530-4536, through
    :func:`gpuwm.ingest.wif_climatology.wif_surface_emission`): the monthly
    lowest-level water-friendly number on the child's mass points, dated to
    the child's start, over the child's first-layer thickness; QNIFA2D is
    zero, as WRF leaves it.  The dataset is staged by the pinned,
    SHA-verified routine when it is not on the machine; with no dataset at
    all the child is refused by name rather than run with zero emission.
    """

    from gpuwm.ingest.wif_climatology import (
        load_wif_climatology, resolve_wif_climatology,
        wif_lowest_number_for_grid, wif_surface_emission)

    named = getattr(cfg, "wif_climatology_path", "") or None
    resolution = resolve_wif_climatology(named)
    if not resolution.resolved and named is None:
        from gpuwm.table_assets import stage_wif_dataset

        stage_wif_dataset()
        resolution = resolve_wif_climatology(None)
    if not resolution.resolved:
        raise OfflineChildContractError(
            "an mp_physics=28 child of a parent of another scheme takes its "
            "surface aerosol emission (QNWFA2D) from WRF's monthly WIF "
            "climatology, and none resolved: "
            f"{resolution.fallback_reason}  Stage it with `gpuwm "
            "fetch-tables --wif`, or name another suite with "
            "--physics-profile")
    number = wif_lowest_number_for_grid(
        load_wif_climatology(resolution.path),
        np.asarray(initial.fields["XLAT"], dtype=np.float32),
        np.asarray(initial.fields["XLONG"], dtype=np.float32),
        initial.valid_time.isoformat())
    nwfa2d, nifa2d = wif_surface_emission(
        number, np.asarray(initial.fields["PHB"], dtype=np.float32))
    return {"QNWFA2D": nwfa2d, "QNIFA2D": nifa2d}


def build_offline_child_domain_state(
        initial: InterpolatedInitialState, cfg, *, array_module=None):
    """Upload an interpolated parent-only cold start into ``DomainState``.

    The returned state has complete dynamics, moisture, map factors, and RK
    time-t copies. Physics and lateral tables are attached by their existing
    production APIs so callers can select the new child physics explicitly.
    """

    # The rule, not a second wording of it: one function, every door.
    require_offline_child_root_forcing(cfg)
    if initial.receipt.get("source_physics_binding") is None:
        raise OfflineChildContractError(
            "standalone offline child requires authoritative parent physics "
            "evidence from a setup/namelist/restart companion")
    if not cfg.moist:
        raise OfflineChildContractError(
            "offline child with microphysics requires moist=True")
    if not cfg.terrain_opt:
        raise OfflineChildContractError(
            "parent-inherited offline child base requires terrain_opt != 0")
    prepared_on = initial.receipt["hybrid_opt"], initial.receipt["etac"]
    if _own_coordinate(cfg, *prepared_on) is not None:
        raise OfflineChildContractError(
            f"child hybrid_opt={cfg.hybrid_opt}, etac={cfg.etac} is not the coordinate its start state was prepared "
            f"on (hybrid_opt={prepared_on[0]}, etac={prepared_on[1]}): pass this child_cfg to "
            "interpolate_parent_initial_state")
    target_mp = int(initial.receipt["target_mp_physics"])
    if int(cfg.mp_physics) != target_mp:
        raise OfflineChildContractError(
            f"child cfg mp_physics={cfg.mp_physics} != prepared target {target_mp}")
    _require_prepared_child_ladder(initial, cfg)
    require_runnable_child_radiation(cfg, float(initial.receipt["p_top"]))
    from gpuwm.core.diagnostics import update_diagnostics
    from gpuwm.core.state import DomainState
    from gpuwm.ingest import field_formula, host_arrays
    coord, base = _base_from_interpolated_initial(initial, cfg)
    state = DomainState(cfg, array_module=array_module)
    state.load_base(coord, base)
    xp = np if array_module is np else __import__("cupy")

    def assign(name, value):
        target = getattr(state, name)
        host = host_arrays.contiguous(value, np.float32)
        if tuple(target.shape) != tuple(host.shape):
            raise OfflineChildContractError(
                f"initial {name} shape {host.shape} != state {target.shape}")
        target[...] = xp.asarray(host)

    for state_name, wrf_name in (
            ("u", "U"), ("v", "V"), ("w", "W"),
            ("php", "PH"), ("mup", "MU")):
        assign(state_name, initial.fields[wrf_name])
    thermal = "THM" if cfg.use_theta_m else "T"
    if int(initial.receipt.get("use_theta_m", 0)) != cfg.use_theta_m:
        raise OfflineChildContractError(
            "offline child thermal selector differs from its prepared archive interpolation; "
            "prepare initial and boundary fields with the child use_theta_m value")
    state.thp[...] = xp.asarray(field_formula.compute(
        "float32(theta) + 300.0 - float32(base)", theta=initial.fields[thermal], base=base.thb))
    state.set_map_coriolis(
        initial.fields["MAPFAC_M"], initial.fields["MAPFAC_U"],
        initial.fields["MAPFAC_V"], initial.fields["F"], initial.fields["E"],
        sina=initial.fields["SINALPHA"], cosa=initial.fields["COSALPHA"])
    for name, value in initial.microphysics.items():
        target = getattr(state, name, None)
        if target is None:
            raise OfflineChildContractError(
                f"child DomainState has no target microphysics field {name!r}")
        assign(name, value)
    if _RIME in initial.fields:
        assign(_RIME_FACTOR[target_mp][1], initial.fields[_RIME])
    if target_mp == 95:
        # Eta Ferrier splits its transported total by the two fractions it kept
        # from the step before; at a start they are those of the masses.
        liquid, ice = state.qc + state.qr, state.qs
        water = liquid + ice
        state.f_ice_phy[...] = xp.where(water > 0, ice / xp.where(water > 0, water, 1), 0)
        state.f_rain_phy[...] = xp.where(liquid > 0, state.qr / xp.where(liquid > 0, liquid, 1), 0)
    emission_rows = _surface_emission_rows(target_mp)
    if emission_rows:
        from gpuwm.core.tempo_profile import is_gfs_v17
        if is_gfs_v17(cfg):
            # TEMPO's GFS v17 profile allocates no nwfa2d (gpuwm/core/state.py).
            emission_rows = ()
    if emission_rows:
        # The per-domain surface aerosol emission constants.  They are
        # NOT in ``initial.microphysics`` because they are not transported
        # scalars; they arrive through ``initial.fields`` alongside the
        # geometry.  See _AEROSOL_SURFACE_EMISSION_WRF for why the child
        # cannot re-derive them from its own state.  A parent of another
        # scheme has none to hand on, so a mixed edge into mp=28 takes them
        # from WRF's monthly WIF climatology on the child's grid, as
        # real.exe builds them for a cold mp=28 domain
        # (:func:`_climatology_surface_emission`).
        conversion = initial.receipt.get("conversion") or {}
        mixed_in = (conversion.get("source_mp_physics") is not None
                    and int(conversion["source_mp_physics"]) != target_mp)
        emission = (_climatology_surface_emission(initial, cfg)
                    if mixed_in and any(
                        wrf_name not in initial.fields
                        for wrf_name, _ in emission_rows) else {})
        for wrf_name, state_name in emission_rows:
            if getattr(state, state_name, None) is None:
                raise OfflineChildContractError(
                    f"mp_physics={target_mp} child DomainState has no surface aerosol "
                    f"emission field {state_name!r}")
            value = initial.fields.get(wrf_name, emission.get(wrf_name))
            if value is None:
                raise OfflineChildContractError(
                    f"mp_physics={target_mp} offline child requires the parent's "
                    f"{wrf_name}; without it the child would integrate with "
                    "zero surface aerosol emission and nothing would raise")
            assign(state_name, value)
    # The online nest lane's own seeding table
    # (gpuwm/ingest/nest_init.py::RK_TIME_T_SEED_PAIRS), not a local copy.
    # The local copy this replaced had already drifted: it stopped at the
    # Morrison moments, so an offline NSSL child's ten moment seeds
    # (qh0/qndrop0/...) and an offline P3 child's rime seeds (qir0/qib0)
    # would have started the first substep at zero while the current
    # fields carried the parent -- the exact twelve-of-fourteen defect the
    # shared table's comment records for the online lane.  Every pair is
    # None-guarded, so schemes without a field skip it, as before.
    seed_rk_time_t_copies(state)
    update_diagnostics(state, cfg.hypsometric_opt)
    if target_mp == 10 and getattr(state, "nc", None) is not None:
        # Morrison's droplet number is not transported, so no parent value
        # reaches it: it starts as the scheme writes it on every call
        # (NDCNST per cm3 over the density), not at the zero the first
        # frame used to publish beside the parent's cloud water.
        from gpuwm.ingest import handover_numbers as hn
        if hn.closure_active(cfg):
            state.nc[...] = xp.asarray(
                hn.MORRISON_NDCNST_PER_CM3 * 1.0e6 * state.alt, dtype=xp.float32)
    return state


def _couple_parent(raw, moisture, coeffs, backend: str, *, use_theta_m=0):
    arrays = {name: _backend_array(value, backend) for name, value in raw.items()}
    scalars = {name: _backend_array(value, backend)
               for name, value in moisture.items()}
    total_mu = arrays["MUB"] + arrays["MU"]
    mux = mu_at_u_faces(total_mu)
    muy = mu_at_v_faces(total_mu)
    mux[:, 0] = total_mu[:, 0]
    mux[:, -1] = total_mu[:, -1]
    muy[0, :] = total_mu[0, :]
    muy[-1, :] = total_mu[-1, :]
    xp = np if backend == "cpu" else __import__("cupy")
    c1h = xp.asarray(coeffs["c1h"], dtype=xp.float32)[:, None, None]
    c2h = xp.asarray(coeffs["c2h"], dtype=xp.float32)[:, None, None]
    c1f = xp.asarray(coeffs["c1f"], dtype=xp.float32)[:, None, None]
    c2f = xp.asarray(coeffs["c2f"], dtype=xp.float32)[:, None, None]
    if backend == "cpu":
        # The same float32 operations in the same order, in the preparation library.
        from gpuwm.ingest.field_formula import compute
        chm = compute("c1 * mass + c2", c1=c1h, c2=c2h, mass=total_mu)
        coupled, over = "(c1 * mass + c2) * field", " / factor"
        result = {
            "u": compute(coupled + over, c1=c1h, c2=c2h, mass=mux, field=arrays["U"], factor=arrays["MAPFAC_U"]),
            "v": compute(coupled + over, c1=c1h, c2=c2h, mass=muy, field=arrays["V"], factor=arrays["MAPFAC_V"]),
            "w": compute(coupled + over, c1=c1f, c2=c2f, mass=total_mu, field=arrays["W"], factor=arrays["MAPFAC_M"]),
            "theta": compute("chm * field", chm=chm, field=arrays["THM" if use_theta_m else "T"]),
            "phi": compute(coupled, c1=c1f, c2=c2f, mass=total_mu, field=arrays["PH"]),
            "mu": arrays["MU"][None],
        }
        result.update({name: compute("chm * field", chm=chm, field=value) for name, value in scalars.items()})
        return result, arrays, chm
    chm = c1h * total_mu[None] + c2h
    chf = c1f * total_mu[None] + c2f
    result = {
        "u": (c1h * mux[None] + c2h) * arrays["U"] / arrays["MAPFAC_U"][None],
        "v": (c1h * muy[None] + c2h) * arrays["V"] / arrays["MAPFAC_V"][None],
        "w": chf * arrays["W"] / arrays["MAPFAC_M"][None],
        "theta": chm * arrays["THM" if use_theta_m else "T"],
        "phi": chf * arrays["PH"],
        "mu": arrays["MU"][None],
    }
    result.update({name: chm * value for name, value in scalars.items()})
    return result, arrays, chm


def _greatest_magnitude(value) -> float:
    """The largest magnitude of a field, on the card for a field that lies there."""
    if isinstance(value, np.ndarray):
        from gpuwm.ingest import field_formula
        return float(field_formula.greatest("abs(value)", value=value))
    return float(abs(value).max())


def _coupled_batches(raw, moisture, coeffs, converted, registrations,
                     backend, use_theta_m, batch_levels):
    """Couple and interpolate the boundary one group of parent levels at a time.

    Each group has all horizontal faces.  PH and W have one extra plane at
    the top, MU has just one plane.  The clamp needs the maximum mass and
    species magnitudes over the *whole* parent, including unused donors.
    """
    if batch_levels < 1:
        raise ValueError("batch_levels must be positive")
    nz = len(coeffs["c1h"])
    template = {name: raw[name]
                for name in ("MUB", "MU", "MAPFAC_M", "MAPFAC_U", "MAPFAC_V")}
    theta = "THM" if use_theta_m else "T"
    stagger = {"u": "x", "v": "y"}
    fields, peaks = {}, {}
    floor_scale = 0.0
    for k in range(0, nz, batch_levels):
        end = min(nz, k + batch_levels)
        half = slice(k, end)
        full = slice(k, end + (end == nz))
        batch = dict(template)
        batch.update({name: raw[name][half] for name in ("U", "V", theta)})
        batch.update({name: raw[name][full] for name in ("W", "PH")})
        coeff = {name: coeffs[name][half if name.endswith("h") else full]
                 for name in ("c1h", "c2h", "c1f", "c2f")}
        scalars = ({} if converted is not None else
                   {name: value[half] for name, value in moisture.items()})
        coupled, inputs, chm = _couple_parent(
            batch, scalars, coeff, backend, use_theta_m=use_theta_m)
        floor_scale = max(floor_scale, _greatest_magnitude(chm))
        del inputs, chm
        if converted is not None:
            # The conversion kernel already supplied the mass factor.
            coupled.update({name: _backend_array(value[half], backend)
                            for name, value in converted.fields.items()})
        for name, value in coupled.items():
            if name == "mu" and k:
                continue
            if name in _POSITIVE_MASS_FIELDS:
                peaks[name] = np.maximum(peaks.get(name, 0.0), _greatest_magnitude(value))
            reg = registrations[stagger.get(name, "")]
            if not k:
                levels = 1 if name == "mu" else nz + (name in ("phi", "w"))
                fields[name] = np.empty((levels, reg.nyc, reg.nxc), dtype=np.float32)
            _land(fields[name][k:k + len(value)], sint(value, reg))
        del value, coupled
    return fields, peaks, floor_scale


def interpolate_parent_boundary_snapshot(
        path: str | Path, placement: OfflineChildPlacement, *,
        source_mp_physics: int | None = None,
        physics_binding: ParentPhysicsBinding | None = None,
        target_mp_physics: int | None = None,
        morr_rimed_ice: int | None = None, backend: str = "cpu",
        child_eta_levels=None, child_cfg=None, geography=None, _donors=None,
        batch_levels: int | None = None, _frames=None,
) -> InterpolatedBoundarySnapshot:
    """Conservatively SINT one archived parent state onto a child frame.

    Dynamics and source scalars are coupled on the parent before SINT, matching
    online ``bdy_interp1`` spatial semantics.  When target physics differs,
    the target scheme's fields are diagnosed on the parent by the online
    edge kernel, COUPLED by the kernel itself with the parent's hybrid mass
    (the ``coupled=True`` form the live nest coupler uses), and interpolated
    beside the dynamics exactly as the parent's own species would have been.

    A child on its own ``geography`` takes ndown's route instead
    (:func:`_own_geography_boundary_snapshot`).
    """

    if geography is not None:
        return _own_geography_boundary_snapshot(
            path, placement, source_mp_physics=source_mp_physics,
            physics_binding=physics_binding,
            target_mp_physics=target_mp_physics,
            morr_rimed_ice=morr_rimed_ice, backend=backend,
            child_eta_levels=child_eta_levels, child_cfg=child_cfg,
            geography=geography, _donors=_donors, batch_levels=batch_levels, _frames=_frames)
    source_mp_physics, morr_rimed_ice = _resolve_source_physics(
        source_mp_physics, physics_binding, morr_rimed_ice)
    backend = str(backend).strip().lower()
    info = (_donors.info if _donors is not None else
            _frames.info(path) if _frames is not None else
            inspect_parent_history_frame(path, source_mp_physics=source_mp_physics))
    expected = (placement.parent_ny, placement.parent_nx)
    actual = (info.dimensions["south_north"], info.dimensions["west_east"])
    if actual != expected:
        raise OfflineChildContractError(
            f"parent history mass grid {actual} != placement parent grid {expected}")
    target_mp = int(source_mp_physics if target_mp_physics is None
                    else target_mp_physics)
    transition = None
    if target_mp != int(source_mp_physics):
        transition = _offline_transition_contract(
            int(source_mp_physics), target_mp,
            morr_rimed_ice=morr_rimed_ice,
            hail_opt=(None if physics_binding is None
                      else physics_binding.hail_opt),
            child_cfg=child_cfg)
    hypsometric_opt = int(getattr(child_cfg, "hypsometric_opt", 2))
    started = time.perf_counter()
    child_znw = resolve_child_ladder(child_eta_levels)
    from gpuwm.ingest.handover_numbers import (closure_active,
                                               handover_number_pairs)
    close_ring = (transition is None and closure_active(child_cfg)
                  and bool(handover_number_pairs(target_mp, child_cfg)))
    part = None
    if _donors is None and _frames is not None:
        part = _frames.take(path)
    if _donors is not None:
        raw, moisture = _donors.raw, _donors.moisture
        coeffs, hybrid_opt, etac, p_top = _donors.vertical
        own = _own_coordinate(child_cfg, hybrid_opt, etac)
    elif part is not None:
        # The columns under this child alone, on a grid of their own.
        placement = part.placement
        raw, moisture = part.raw, part.moisture
        coeffs, hybrid_opt, etac, p_top = part.vertical
        own = _own_coordinate(child_cfg, hybrid_opt, etac)
    else:
        with _ParentHistory(path) as dataset:
            raw, moisture = _raw_parent_state(dataset, int(source_mp_physics),
                                              use_theta_m=getattr(child_cfg, "use_theta_m", 0))
            coeffs, hybrid_opt, etac, p_top = _vertical_coefficients(raw, dataset)
            own = _own_coordinate(child_cfg, hybrid_opt, etac)
            if child_znw is not None or own is not None or transition is not None:
                # Needed to make the child's geopotential a perturbation
                # against its OWN base, and for the parent density a
                # cross-scheme conversion diagnoses moments against; read here
                # rather than in _raw_parent_state so a child that inherits its
                # parent's ladder and scheme still requires exactly the
                # variables it always did.
                raw["PHB"] = _read_record(dataset, "PHB")
            if transition is not None and target_mp == 9:
                # Entering Milbrandt-Yau the kernel forms the absolute
                # temperature per cell from theta and the full pressure.
                raw["P"] = _read_record(dataset, "P")
                raw["PB"] = _read_record(dataset, "PB")
            if close_ring:
                for name in ("P", "PB"):
                    if name not in raw:
                        raw[name] = _read_record(dataset, name)
    inherited_levels = child_znw is None and own is not None
    if inherited_levels:
        child_znw = np.array(raw["ZNW"], dtype=np.float64).reshape(-1)
    if close_ring:
        # A same-scheme ring: numbers the parent left at zero beside a mass
        # are closed on the parent before coupling, so the ring never brings
        # a mass in without its number (gpuwm/ingest/handover_numbers.py).
        moisture = {name: _own_host(value) for name, value in moisture.items()}
        close_child_numbers(target_mp, moisture, raw,
                            morr_rimed_ice=(morr_rimed_ice if morr_rimed_ice is not None
                                            else getattr(child_cfg, "morr_rimed_ice", 1)),
                            cfg=child_cfg)
    conversion_receipt = None
    converted = None
    if transition is not None:
        def convert(raw, moisture, coeffs, host_bands=True):
            return _convert_parent_microphysics(
                transition,
                _parent_transition_donor(
                    raw, moisture, coeffs, p_top=p_top,
                    hypsometric_opt=hypsometric_opt, target_mp_physics=target_mp,
                    needs_the_temperature=transition.needs_the_temperature()),
                coupled=True, backend=backend, hypsometric_opt=hypsometric_opt,
                host_bands=host_bands)

        converted = convert(raw, moisture, coeffs, batch_levels is not None)
        conversion_receipt = converted.receipt()
    moisture_names = frozenset(
        moisture if converted is None else converted.fields)
    # The initial state's own geometry (interp_fcn_sint), as ndown has it: its
    # boundary file is cut from the fine grid it interpolated, so the first
    # boundary frame is the start state.  bdy_interp1's MAX((nri-1)/2, 1)
    # would read the ratio-2 (and 1) boundary wind one child cell away.
    registrations = {
        "": placement.registration("", wrapper="interp"),
        "x": placement.registration("x", wrapper="interp"),
        "y": placement.registration("y", wrapper="interp"),
    }
    if batch_levels is None:
        coupled, raw_device, parent_chm = _couple_parent(
            raw, {} if converted is not None else moisture, coeffs, backend,
            use_theta_m=getattr(child_cfg, "use_theta_m", 0))
        if converted is not None:
            # Already coupled by the kernel with the parent's own hybrid mass.
            coupled.update({name: _backend_array(value, backend)
                            for name, value in converted.fields.items()})
        stagger = {"u": "x", "v": "y"}
        interpolated = {
            name: sint(value, registrations[stagger.get(name, "")])
            for name, value in coupled.items()
        }
        floor_scale = _greatest_magnitude(parent_chm)
        references = coupled
    else:
        interpolated, references, floor_scale = _coupled_batches(
            raw, moisture, coeffs, converted, registrations, backend,
            getattr(child_cfg, "use_theta_m", 0), batch_levels)
        converted = None
    if part is not None:
        # The clamp's scales are the whole parent's, whatever part of it was read.
        floor_scale = _frames.mass_scale(part)
        references = _frames.peaks(part, references, interpolated, coupled=True,
                                   convert=None if transition is None else convert)
    # Same fix-up as the initial state, on the COUPLED moments.  Coupling
    # scales the field and its own peak by the same chm, so the relative
    # tolerance carries over untouched, but the ABSOLUTE floor is in the
    # field's units and has to be carried across with it -- hence
    # floor_scale.  The parent's chm is the right scale for it: it differs
    # from the child's by interpolation, and this is an order-of-magnitude
    # floor, not a precision instrument.  The boundary strip feeds the
    # relaxation zone, so an artefact left here walks into the child's
    # interior on the first blend.
    boundary_clamp = clamp_sint_undershoot_mapping(
        interpolated, floor_scale=floor_scale)
    boundary_clamp.update(clamp_sint_undershoot_mapping(
        interpolated, names=_POSITIVE_MASS_FIELDS, floor_scale=0.0,
        reference_fields=references))
    remap_receipts = ()
    if child_znw is not None:
        parent_znw = np.asarray(raw["ZNW"], dtype=np.float64).reshape(-1)
        interpolated, remap_receipts = (
            _remap_boundary_snapshot_to_child_ladder(
                interpolated,
                child_mub=_to_host(_sint_parent(
                    (raw_device if batch_levels is None else raw)["MUB"],
                    registrations[""], backend, batch_levels)),
                child_phb=_to_host(_sint_parent(
                    raw["PHB"], registrations[""], backend, batch_levels)),
                parent_znw=parent_znw, child_znw=child_znw,
                hybrid_opt=hybrid_opt, etac=etac, p_top=p_top,
                moisture_names=moisture_names,
                hypsometric_opt=hypsometric_opt,
                use_theta_m=getattr(child_cfg, "use_theta_m", 0), own=own))
    parent_coordinate = hybrid_opt, etac
    if own is not None:
        hybrid_opt, etac = own
    fields = MappingProxyType({name: _to_host(value)
                               for name, value in interpolated.items()})
    receipt = MappingProxyType({
        "path": str(Path(path).resolve()),
        "valid_time": info.valid_time.isoformat(),
        "geometry_sha256": info.geometry_sha256,
        "source_kind": info.source_kind,
        "source_mp_physics": int(source_mp_physics),
        "advisory_inferred_mp_physics": info.inferred_mp_physics,
        "source_physics_binding": (
            None if physics_binding is None else dict(physics_binding.receipt())),
        "target_mp_physics": target_mp,
        "backend": backend,
        **({"use_theta_m": 1} if getattr(child_cfg, "use_theta_m", 0) else {}),
        "positive_definite_clamp": boundary_clamp,
        "hybrid_opt": hybrid_opt,
        "etac": etac,
        "p_top": p_top,
        "field_inventory": tuple(sorted(fields)),
        "vertical_remap": None if child_znw is None else {
            "source_levels": int(np.asarray(raw["ZNW"]).size - 1),
            "target_levels": int(child_znw.size - 1),
            **({} if own is None else _coordinate_receipt(parent_coordinate, inherited_levels)),
            "fields": tuple(item.summary() for item in remap_receipts),
            "max_relative_drift": max(
                (item.max_relative_drift for item in remap_receipts),
                default=0.0),
        },
        "conversion": None if conversion_receipt is None else dict(conversion_receipt),
        "seconds": time.perf_counter() - started,
    })
    return InterpolatedBoundarySnapshot(info.valid_time, fields, receipt)


def _own_geography_boundary_snapshot(
        path, placement, *, source_mp_physics, physics_binding,
        target_mp_physics, morr_rimed_ice, backend, child_eta_levels,
        child_cfg, geography, _donors=None,
        batch_levels=None, _frames=None) -> InterpolatedBoundarySnapshot:
    """One boundary frame of a child on its own terrain, as ndown makes it.

    ndown builds its boundary file from the fine grid's own rebalanced
    state, frame by frame (main/ndown_em.F:806-860): every parent frame is
    interpolated, blended and rebalanced exactly as the initial state is,
    then coupled with the CHILD's own total dry mass and map factors
    (``couple``: u with ``msfuy``, v with ``msfvx``, theta, geopotential
    and scalars with the mass-point mass).  The interpolation is therefore
    the initial state's own (:func:`interpolate_parent_initial_state`, the
    uncoupled SINT and its positive-definite fix-up), and the coupling is
    :func:`_couple_parent`'s arithmetic on the child's arrays, the same
    convention the parent-terrain route couples with.
    """

    started = time.perf_counter()
    state = interpolate_parent_initial_state(
        path, placement, source_mp_physics=source_mp_physics,
        physics_binding=physics_binding,
        target_mp_physics=target_mp_physics, morr_rimed_ice=morr_rimed_ice,
        backend=backend, child_eta_levels=child_eta_levels,
        child_cfg=child_cfg, geography=geography, _donors=_donors,
        batch_levels=batch_levels, _frames=_frames)
    receipt = state.receipt
    info = (_donors.info if _donors is not None else
            _frames.info(path) if _frames is not None else inspect_parent_history_frame(
                path, source_mp_physics=int(receipt["source_mp_physics"])))
    fields = state.fields
    znw = np.asarray(fields["ZNW"], dtype=np.float64).reshape(-1)
    coeffs = compute_hybrid_coeffs(znw, int(receipt["hybrid_opt"]),
                                   float(receipt["etac"]), float(c.P0),
                                   float(receipt["p_top"]))

    from gpuwm.ingest import host_arrays

    half, full = (("c1h", "c2h"), ("c1f", "c2f"))
    half, full = (tuple(np.asarray(coeffs[name], dtype=np.float64) for name in names) for names in (half, full))
    total = host_arrays.sum_fields([fields["MUB"], fields["MU"]])
    coupled = {
        "u": host_arrays.couple(fields["U"], *half, host_arrays.face_mass(total, 1), fields["MAPFAC_U"]),
        "v": host_arrays.couple(fields["V"], *half, host_arrays.face_mass(total, 0), fields["MAPFAC_V"]),
        "w": host_arrays.couple(fields["W"], *full, total, fields["MAPFAC_M"]),
        "theta": host_arrays.couple(
            fields["THM" if getattr(child_cfg, "use_theta_m", 0) else "T"], *half, total),
        "phi": host_arrays.couple(fields["PH"], *full, total),
        "mu": host_arrays.owned(np.asarray(fields["MU"]), np.float32)[None],
    }
    coupled.update({name: host_arrays.couple(value, *half, total) for name, value in state.microphysics.items()})
    out = MappingProxyType(coupled)
    snapshot_receipt = MappingProxyType({
        "path": receipt["path"],
        "valid_time": receipt["valid_time"],
        "geometry_sha256": receipt["geometry_sha256"],
        "source_kind": info.source_kind,
        "source_mp_physics": receipt["source_mp_physics"],
        "advisory_inferred_mp_physics": receipt["advisory_inferred_mp_physics"],
        "source_physics_binding": receipt["source_physics_binding"],
        "target_mp_physics": receipt["target_mp_physics"],
        "backend": receipt["backend"],
        **({"use_theta_m": 1} if receipt.get("use_theta_m", 0) else {}),
        "positive_definite_clamp": receipt["positive_definite_clamp"],
        "hybrid_opt": receipt["hybrid_opt"],
        "etac": receipt["etac"],
        "p_top": receipt["p_top"],
        "field_inventory": tuple(sorted(out)),
        "vertical_remap": receipt["vertical_remap"],
        "conversion": receipt["conversion"],
        "terrain_policy": receipt["terrain_policy"],
        "terrain": receipt.get("terrain"),
        "seconds": time.perf_counter() - started,
    })
    return InterpolatedBoundarySnapshot(state.valid_time, out,
                                        snapshot_receipt)


def _single_precision_interval(interval: BoundaryInterval) -> BoundaryInterval:
    """The same interval held at the precision the device reads it at.

    The device mirror is FP32 and every upload rounds the host tables to
    FP32 (``lateral_bc._reload_streaming_external_interval``), so rounding
    them once here, after the tendency is formed in float64, hands the card
    the same bits and halves what the archive holds on the host.  That
    matters because a derived child's relaxation zone is sized in parent
    cells (``gpuwm.downscale.child_lateral_zone``): 41 rows at ratio 20,
    where WRF's zone is 5, and every row is held for every parent frame.
    No offline side carries a time law, so nothing is evaluated on the
    host from these tables.
    """

    from gpuwm.ingest import host_arrays
    fields = {}
    for name, boundary in interval.fields.items():
        sides = {}
        for side_name in ("west", "east", "south", "north"):
            side = getattr(boundary, side_name)
            if side.time_law is not None:
                sides[side_name] = side
                continue
            sides[side_name] = SideBoundary(
                host_arrays.contiguous(side.value, np.float32),
                host_arrays.contiguous(side.tendency, np.float32))
        fields[name] = FieldBoundary(**sides)
    # Rounding the tables does not move the frame the tendency was built
    # toward, and the next interval's FP32 start frame is that frame's bytes.
    return record_built_end_frame(
        BoundaryInterval(interval.start_seconds, interval.end_seconds,
                         fields), interval.end_frame_sha256)


def _slice_side(arr, side: str, width: int):
    if width < 1:
        raise ValueError("lateral side width must be positive")
    if side in ("west", "east") and arr.shape[-1] < width:
        raise ValueError(f"boundary snapshot is narrower than {width}")
    if side in ("south", "north") and arr.shape[-2] < width:
        raise ValueError(f"boundary snapshot is shorter than {width}")
    if side == "west":
        return arr[..., :width]
    if side == "east":
        return arr[..., -width:][..., ::-1]
    if side == "south":
        return arr[..., :width, :]
    if side == "north":
        return arr[..., -width:, :][..., ::-1, :]
    raise ValueError(f"unknown lateral side {side!r}")


def _own_geography_boundary_sides(
        state: InterpolatedInitialState, *, path, child_cfg,
        spec_bdy_width: int, _donors=None, started: float | None = None, _frames=None,
) -> tuple[dict[str, Mapping[str, np.ndarray]], Mapping[str, object]]:
    """Couple ONLY the four spec_bdy_width perimeter strips of an own-terrain state.

    Bit-for-bit identical to :func:`_own_geography_boundary_snapshot` followed
    by :func:`extract_lateral_side` on all four sides, while avoiding the
    whole-domain float64 + float32 coupled volumes (~95 MiB instead of ~9.3 GiB
    at 924x840x49).
    """
    t0 = time.perf_counter() if started is None else started
    width = int(spec_bdy_width)
    if width < 1:
        raise ValueError("lateral side width must be positive")
    receipt = state.receipt
    info = (_donors.info if _donors is not None else
            _frames.info(path) if _frames is not None else inspect_parent_history_frame(
                path, source_mp_physics=int(receipt["source_mp_physics"])))
    fields = state.fields
    znw = np.asarray(fields["ZNW"], dtype=np.float64).reshape(-1)
    coeffs = compute_hybrid_coeffs(znw, int(receipt["hybrid_opt"]),
                                   float(receipt["etac"]), float(c.P0),
                                   float(receipt["p_top"]))
    from gpuwm.ingest import host_arrays

    half, full = (tuple(np.asarray(coeffs[name], dtype=np.float64) for name in names)
                  for names in (("c1h", "c2h"), ("c1f", "c2f")))
    # The masses are whole planes, so that the faces are the snapshot's; every volume is coupled on its strips alone.
    total = host_arrays.sum_fields([fields["MUB"], fields["MU"]])
    at_u, at_v = host_arrays.face_mass(total, 1), host_arrays.face_mass(total, 0)
    theta_key = "THM" if getattr(child_cfg, "use_theta_m", 0) else "T"
    field_inventory = tuple(sorted(("u", "v", "w", "theta", "phi", "mu", *state.microphysics)))

    sides: dict[str, Mapping[str, np.ndarray]] = {}
    for side in ("west", "east", "south", "north"):
        def strip(value):
            return _slice_side(np.asarray(value), side, width)

        def coupled(value, levels, mass=total, factor=None):
            return host_arrays.couple(strip(value), *levels, strip(mass),
                                      None if factor is None else strip(fields[factor]))

        res = {
            "mu": host_arrays.owned(strip(fields["MU"]), np.float32)[None],
            "phi": coupled(fields["PH"], full),
            "theta": coupled(fields[theta_key], half),
            "u": coupled(fields["U"], half, at_u, "MAPFAC_U"),
            "v": coupled(fields["V"], half, at_v, "MAPFAC_V"),
            "w": coupled(fields["W"], full, factor="MAPFAC_M"),
            **{name: coupled(value, half) for name, value in state.microphysics.items()},
        }
        sides[side] = MappingProxyType({name: res[name] for name in field_inventory})

    snapshot_receipt = MappingProxyType({
        "path": receipt["path"],
        "valid_time": receipt["valid_time"],
        "geometry_sha256": receipt["geometry_sha256"],
        "source_kind": info.source_kind,
        "source_mp_physics": receipt["source_mp_physics"],
        "advisory_inferred_mp_physics": receipt["advisory_inferred_mp_physics"],
        "source_physics_binding": receipt["source_physics_binding"],
        "target_mp_physics": receipt["target_mp_physics"],
        "backend": receipt["backend"],
        **({"use_theta_m": 1} if receipt.get("use_theta_m", 0) else {}),
        "positive_definite_clamp": receipt["positive_definite_clamp"],
        "hybrid_opt": receipt["hybrid_opt"],
        "etac": receipt["etac"],
        "p_top": receipt["p_top"],
        "field_inventory": field_inventory,
        "vertical_remap": receipt["vertical_remap"],
        "conversion": receipt["conversion"],
        "terrain_policy": receipt["terrain_policy"],
        "terrain": receipt.get("terrain"),
        "seconds": time.perf_counter() - t0,
    })
    return sides, snapshot_receipt


def build_offline_lateral_boundaries(
        contract: ParentHistoryContract, placement: OfflineChildPlacement, *,
        target_mp_physics: int | None = None,
        morr_rimed_ice: int | None = None, backend: str = "cpu",
        child_eta_levels=None, child_cfg=None,
        spec_bdy_width: int = 5, spec_zone: int = 1, relax_zone: int = 4,
        geography=None, edge_plan=None,
        initial_state: InterpolatedInitialState | None = None,
        batch_levels: int | None = None,
        clock_origin=None, boundary_reads=None, frames=None,
) -> OfflineBoundaryResult:
    """Stream parent frames into compact child lateral value/tendency strips.

    ``clock_origin`` is the moment the child's own clock counts from when
    that is before the first frame (a segment of a following child that goes
    on with the forecast's clock); ``None`` is the first frame.

    ``geography`` puts every frame on the child's own terrain first
    (:func:`_own_geography_boundary_snapshot`); ``None`` keeps the parent's.

    ``frames`` (:class:`gpuwm.parent_window.ParentFrames`) hands over the part
    of each frame under this child, read once for the first state too.
    """

    if contract.source_mp_physics is None:
        raise OfflineChildContractError(
            "offline boundary generation requires source mp_physics bound "
            "from a companion setup/namelist/manifest; inventory inference is "
            "advisory only")
    if contract.physics_binding is None:
        raise OfflineChildContractError(
            "offline boundary generation requires authoritative companion "
            "setup/namelist/restart evidence, not a bare scheme integer")
    started = time.perf_counter()
    side_names = ("west", "east", "south", "north")
    previous = None
    intervals = []
    receipts = []
    origin = contract.start_time if clock_origin is None else clock_origin

    def interpolate(frame):
        return interpolate_parent_boundary_snapshot(
            frame.path, placement,
            source_mp_physics=contract.source_mp_physics,
            physics_binding=contract.physics_binding,
            target_mp_physics=target_mp_physics,
            morr_rimed_ice=morr_rimed_ice, backend=backend,
            child_eta_levels=child_eta_levels, child_cfg=child_cfg,
            geography=geography, batch_levels=batch_levels, _frames=frames,
        )

    if edge_plan is not None and edge_plan.policy == "auto":
        from gpuwm.offline_transport import prepare
        return prepare(contract, placement, child_cfg, edge_plan, interpolate,
                       backend, spec_bdy_width, spec_zone, relax_zone)

    if edge_plan is not None and edge_plan.policy == "steering":
        from gpuwm.offline_edge import prepare_edge
        args = (map(interpolate, contract.frames), contract, placement,
                child_cfg, edge_plan, spec_bdy_width)
        intervals, receipts, edge = prepare_edge(*args, backend)
        return OfflineBoundaryResult(
            LateralBoundaries(intervals, spec_bdy_width, spec_zone, relax_zone),
            receipts, time.perf_counter()-started, edge)

    initial_path = (None if initial_state is None
                    else str(Path(initial_state.receipt["path"]).resolve()))
    from gpuwm import moving_terrain_boundaries
    paired = (geography is not None and initial_state is not None
              and moving_terrain_boundaries.eligible(
                  contract, placement, target_mp_physics, child_cfg, spec_bdy_width))
    for frame in contract.frames:
        if paired and frame is not contract.frames[0]:
            valid_time, frame_receipt, sides = moving_terrain_boundaries.terrain_sides(
                frame, contract, placement, width=spec_bdy_width, reader=boundary_reads,
                target_mp_physics=target_mp_physics, morr_rimed_ice=morr_rimed_ice,
                backend=backend, child_eta_levels=child_eta_levels,
                child_cfg=child_cfg, geography=geography, batch_levels=batch_levels)
        elif geography is not None:
            frame_started = time.perf_counter()
            reused = (initial_state is not None
                      and str(Path(frame.path).resolve()) == initial_path)
            state = (initial_state if reused else interpolate_parent_initial_state(
                frame.path, placement,
                source_mp_physics=contract.source_mp_physics,
                physics_binding=contract.physics_binding,
                target_mp_physics=target_mp_physics,
                morr_rimed_ice=morr_rimed_ice, backend=backend,
                child_eta_levels=child_eta_levels, child_cfg=child_cfg,
                geography=geography, batch_levels=batch_levels, _frames=frames))
            valid_time = state.valid_time
            sides, frame_receipt = _own_geography_boundary_sides(
                state, path=frame.path, child_cfg=child_cfg,
                spec_bdy_width=spec_bdy_width, started=frame_started, _frames=frames)
            state = None
        else:
            snapshot = interpolate(frame)
            valid_time = snapshot.valid_time
            frame_receipt = snapshot.receipt
            sides = {
                side: extract_lateral_side(snapshot.fields, side, spec_bdy_width)
                for side in side_names
            }
            snapshot = None
        if previous is not None:
            previous_time, previous_sides = previous
            intervals.append(_single_precision_interval(
                build_lateral_interval_from_sides(
                    previous_sides, sides,
                    start_seconds=(previous_time - origin).total_seconds(),
                    end_seconds=(
                        valid_time - origin).total_seconds(),
                )))
        previous = (valid_time, sides)
        receipts.append(frame_receipt)
    boundaries = LateralBoundaries(
        tuple(intervals), int(spec_bdy_width), int(spec_zone), int(relax_zone))
    return OfflineBoundaryResult(
        boundaries=boundaries, frame_receipts=tuple(receipts),
        preparation_seconds=time.perf_counter() - started,
    )


__all__ = [
    "CHILD_REPORT_PIPELINE",
    "ChildSurfaceState",
    "LES_CHILD_SPACING_M", "LES_CHILD_SPACING_SOURCE",
    "LES_CHILD_THREE_DIMENSIONAL_CLOSURES", "les_child_regime",
    "child_inherits_parent_levels",
    "OFFLINE_CHILD_MP_PHYSICS",
    "InterpolatedBoundarySnapshot", "InterpolatedInitialState",
    "OfflineBoundaryResult",
    "OfflineChildPlacement",
    "DERIVED_CHILD_SURFACE_CAVEAT", "DERIVED_CHILD_SURFACE_POLICY",
    "derive_child_surface_from_parent",
    "read_child_surface_state",
    "OfflineChildContractError", "OfflineSchemeTransition",
    "PARENT_SCHEME_CONTRACT",
    "ParentHistoryContract", "ParentHistoryFrame", "ParentPhysicsBinding",
    "bind_parent_physics_from_gpuwm_restart",
    "bind_parent_physics_from_wrf_namelist",
    "build_offline_child_domain_state", "build_offline_lateral_boundaries",
    "inspect_parent_history_frame", "interpolate_parent_boundary_snapshot",
    "interpolate_parent_initial_state", "offline_cross_scheme_refusal",
    "open_parent_history",
    "read_parent_microphysics", "reserve_output_root",
    "validate_parent_history",
]
