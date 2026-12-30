"""What a nest takes from an analysis when its parent has another microphysics scheme.

A scheme holds the condensate classes its WRF package names, and real.exe gives
a domain those classes of the analysis and no other
(module_initialize_real.F:1862-1997): WSM3 starts without the analysed ice, snow
and graupel, WDM5 without the graupel.  WRF gives every domain the scheme of the
innermost one (module_check_a_mundo.F:774-790), so it has no rule for a nest of
another scheme than its parent's, and with feedback the parent took the loss over
in its first exchange.  Such a nest starts from the analysis as it starts from
its parent: a class its scheme lacks goes into the class the edge of the pair
names for it (gpuwm.core.microphysics_transition), and the sum of water is kept.

A nest with its parent's scheme, and every domain by itself, starts as real.exe
starts it.
"""
from __future__ import annotations

import numpy as np

#: A scheme named here keeps, under the parents of ``_MIXED_BEFORE``, the start it
#: had before this rule: without the classes it lacks.  4, 13 and 50 could be
#: nested under them before; they have the rule as well, so the table is empty.
KEEPS_THE_EARLIER_START = ()
#: The nests that could be prepared under ``_MIXED_BEFORE`` without the rule.
_NESTED_BEFORE = (4, 13, 50)
_MIXED_BEFORE = (1, 6, 8, 10, 18, 50, 9, 16, 28, 2, 24, 13, 4, 106, 38, 900)

#: Where a nest's edge puts the classes its scheme lacks, in the edge's order
#: (tests/test_wsm3_and_wdm_family_nest_edges.py compares the two word for word).
JOINS = {
    3: {"QC": ("QI",), "QR": ("QS", "QG", "QH")},
    4: {"QS": ("QG", "QH")},
    5: {"QI": ("QS", "QG", "QH")},
    13: {"QS": ("QG", "QH")},
    14: {"QS": ("QG", "QH")},
    15: {"QI": ("QS", "QG", "QH")},
    **{mp: {"QI": ("QS", "QG", "QH")} for mp in (50, 51, 52, 53)},
    95: {"QS": ("QI", "QG", "QH")},
}

#: What such a start says of the ice it joined, in the scheme's own state fields:
#: the Ferrier schemes hold one ice mass and how far it is rimed (``f_rimef``, in
#: 15 times the ice), and 95 reads its first condensate from ``qt`` and the two
#: fractions, not from the masses (gpuwm/core/kernels/etanew.cu).  P3 holds the
#: rime mass and volume of its (first) ice category.  The numbers stay at the
#: zero every start from an analysis gives a scheme.
RIME_STATE = {
    5: ("f_rimef",),
    15: ("qrimef",),
    **{mp: ("qir", "qib") for mp in (50, 51, 52, 53)},
    95: ("qt", "f_ice_phy", "f_rain_phy", "f_rimef_phy"),
}
_ICE_CLASS = {**dict.fromkeys(RIME_STATE, "QI"), 95: "QS"}

IDENTITY_KEY = "start_classes"


def start_classes_of(parent_run, run):
    """``{"parent_mp_physics", "joined"}`` of a nest that joins classes, or None.

    ``joined`` maps an analysed class the scheme holds to those it takes in,
    ``{"QC": ["QI"], "QR": ["QS", "QG"]}`` for WSM3 under Thompson.  ``rime``
    names the state fields that say how far the joined ice is rimed, and
    ``rimed_classes`` what the parent's rimed class means to a Ferrier scheme,
    as the edge reads it.
    """
    from gpuwm.core.microphysics_transition import (
        _MASS_FIELDS, resolve_microphysics_transition)

    parent, child = int(parent_run.mp_physics), int(run.mp_physics)
    if (parent == child or child not in JOINS or parent not in _MASS_FIELDS
            or child in KEEPS_THE_EARLIER_START and parent in _MIXED_BEFORE):
        return None
    # A class the parent lacks as well is lost to both alike.
    joined = {target: [name for name in names if name.lower() in _MASS_FIELDS[parent]]
              for target, names in JOINS[child].items()}
    joined = {target: names for target, names in joined.items() if names}
    if not joined and child not in RIME_STATE:
        return None
    row = {"parent_mp_physics": parent, "joined": joined}
    if child in RIME_STATE:
        row["ice"] = _ICE_CLASS[child]
        row["rime"] = list(RIME_STATE[child])
        if RIME_STATE[child] != ("qir", "qib"):
            row["rimed_classes"] = resolve_microphysics_transition(
                parent_run, run).ferrier_rimed_classes()
    return row


def join_classes(fields, joined):
    """The joined FP32 masses by class, summed in pairs as the edge sums them."""
    result = {}
    for target, names in joined.items():
        parts = [fields[name].astype(np.float32, copy=False)
                 for name in (target, *names) if name in fields]
        while len(parts) > 1:
            parts = [parts[i] + parts[i + 1] if i + 1 < len(parts) else parts[i]
                     for i in range(0, len(parts), 2)]
        if parts:
            result[target] = parts[0]
    return result


def _p3_rime_of_start(ice, parts, xp):
    """P3's rime mass and volume of the joined ice: ``p3_edge_field`` with its
    ``calc_bulkRhoRime``.  Ice below the scheme's own smallest mass stays ice
    here, without rime; the scheme returns it to vapour in its first call."""
    from gpuwm.core import microphysics_transition as edge

    zero, one = np.float32(0.0), np.float32(1.0)
    qsmall = np.float32(edge.P3_EDGE_QSMALL_KG_PER_KG)
    least, most = (np.float32(v) for v in edge.P3_RIME_DENSITY_BOUNDS_KG_M3)
    none = xp.zeros_like(ice)
    snow = parts.get("QS", none)
    dense = parts.get("QG", none) + parts.get("QH", none)
    iced = ice >= qsmall
    mass = xp.where(iced, snow + dense, zero)
    volume = xp.where(iced, snow / np.float32(edge.P3_EDGE_FRESH_SNOW_RIME_DENSITY)
                      + dense / np.float32(edge.P3_EDGE_DENSE_RIME_DENSITY), zero)
    rimed = volume >= np.float32(1.0e-15)
    mass = xp.where(rimed, mass, zero)
    volume = xp.where(rimed, volume, zero)
    density = xp.where(rimed, mass / xp.where(rimed, volume, one), zero)
    bound = xp.minimum(xp.maximum(density, least), most)
    moved = rimed & (bound != density)
    volume = xp.where(moved, mass / bound, volume)
    density = xp.where(moved, bound, density)
    over = (mass > ice) & (density > zero)
    mass = xp.where(over, ice, mass)
    volume = xp.where(over, mass / xp.where(over, density, one), volume)
    kept = mass >= qsmall
    return {"qir": xp.where(kept, mass, zero), "qib": xp.where(kept, volume, zero)}


def rime_of_start(start_classes, masses, parts, temperature, xp):
    """The fields ``start_classes["rime"]`` names, FP32, on the model levels.

    ``masses`` holds the classes the scheme keeps, its ice already joined, and
    ``parts`` the analysed classes that went into it, each by itself.  The words
    are those of ``ferrier_edge_field`` and ``p3_edge_field``
    (gpuwm/core/kernels/nest_microphysics.cu) for the same masses.
    ``temperature`` is called only for the fraction of a cell without ice.
    """
    from gpuwm.core import microphysics_transition as edge

    ice = masses.get(start_classes["ice"])
    if ice is None:
        return {}
    if "qir" in start_classes["rime"]:
        return _p3_rime_of_start(ice, parts, xp)
    one, epsq = np.float32(1.0), np.float32(edge.FERRIER_EDGE_EPSQ)
    hail = np.float32(edge.FERRIER_EDGE_HAIL_RIME_FACTOR)
    graupel = (hail if start_classes["rimed_classes"] == 2
               else np.float32(edge.FERRIER_EDGE_GRAUPEL_RIME_FACTOR))
    zero = xp.zeros_like(ice)
    cloud, falling = masses.get("QC", zero), masses.get("QR", zero)
    iced = ice > epsq
    divisor = xp.where(iced, ice, one)
    carried = ((graupel - one) * parts.get("QG", zero)
               + (hail - one) * parts.get("QH", zero))
    rime = xp.where(iced, one + carried / divisor, one)
    result = {}
    for name in start_classes["rime"]:
        if name in ("f_rimef", "f_rimef_phy"):
            value = rime
        elif name == "qrimef":
            value = ice * rime
        else:
            water = cloud + falling
            total = water + ice
            if name == "qt":
                value = total
            elif name == "f_ice_phy":
                cold = xp.asarray(temperature(), dtype=np.float32) < np.float32(233.15)
                value = xp.where(
                    iced, xp.minimum(ice / xp.where(iced, total, one), one),
                    xp.where(cold, one, zero))
            else:
                rain = falling > epsq
                value = xp.where(rain, xp.minimum(
                    falling / xp.where(rain, water, one), one), zero)
        result[name] = value.astype(np.float32, copy=False)
    return result


def start_of_nest(exp, domain):
    """The keyword of ``initialize_real`` for ``domain`` of the experiment ``exp``."""
    joined = None
    if int(domain.parent_id) != 0:
        parent = next(row for row in exp.domains
                      if int(row.grid_id) == int(domain.parent_id))
        joined = start_classes_of(parent.run, domain.run)
    return {} if joined is None else {IDENTITY_KEY: joined}


def prepared_before_the_rule(document) -> bool:
    """Whether a start whose identity names no join may serve ``document``.

    THE BREAKAGE THIS PREVENTS: a 4, 13 or 50 nest under another scheme ran before
    the rule, so an upgrade would refuse its prepared start, and with it every
    checkpoint of a run begun from it.  The start serves the run as it was
    prepared, without the classes the scheme lacks; only a new preparation joins
    them.  The other nests could not be prepared before, so a start without their
    join is not theirs.
    """
    rule = document.get(IDENTITY_KEY)
    run = document.get("run")
    return bool(rule and run
                and int(rule["parent_mp_physics"]) in _MIXED_BEFORE
                and int(run["mp_physics"]) in _NESTED_BEFORE)


def nest_identity(document, exp, domain):
    """``document``, the prepared identity of ``domain``, with its join named.

    The start of such a nest holds what its parent's scheme decided, so a tree
    prepared under one parent never serves another.  Absent where nothing is
    joined: every identity published before the rule reads as it did.
    """
    return {**document, **start_of_nest(exp, domain)}


def joined_note(grid_id, start_classes) -> str:
    """The one line a start with joined classes says."""
    pairs = ", ".join(f"{'+'.join(names)} into {target}" for target, names
                      in start_classes["joined"].items())
    if "rime" in start_classes:
        pairs += (", its rime in " if pairs else "ice in ") + " and ".join(start_classes["rime"])
    return (f"d{int(grid_id):02d}: the analysis' {pairs}, as this nest takes them from its "
            f"parent (mp_physics={start_classes['parent_mp_physics']}).")
