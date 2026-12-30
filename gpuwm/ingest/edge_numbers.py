"""Edge numbers for the schemes that size a mass without a number themselves.

THE BREAKAGE.  A source such as HRRR or RRFS gives cloud, rain, ice, snow and
graupel on every forcing frame, and the root's specified boundary holds them
(:mod:`gpuwm.boundary_fields`).  The Thompson, TEMPO, P3 and Morrison lineages
bring each mass in with a number.  The schemes of :data:`EDGE_NUMBERS` did not:
their start is theirs to size (each has its own rule for a mass that arrives
with no number, applied inside its first call), but that rule does not serve an
edge.  The ring rows are not stepped by the microphysics, every step puts the
mass back there and leaves the number at zero, and the wind carries both into
the first interior rows, where the number is thinned at each step while the
mass is kept.  The scheme then holds the mass at its largest particle.  Under
NSSL 0.1 g m^-3 of rain draws 23 dB more echo than at the scheme's own size: a
strip of false echo along the inflow edge for the whole forecast.

THE RULE.  Each forcing frame's edge number is the one the scheme's own rule
gives that mass, its constants included.  The start state itself is left as it
was: the scheme sizes it at its first call, by the same rule.

THE SWITCH is the other schemes' (correct-mode finding HN1,
:func:`gpuwm.ingest.handover_numbers.closure_active`): exact mode and a strict
WRF process keep real.exe's zeros.
"""
from __future__ import annotations

import numpy as np

from gpuwm.core import constants as c

#: (mass, moment) pairs the specified ring seeds from its masses, per scheme.
EDGE_NUMBERS = {
    18: (("qc", "qndrop"), ("qr", "qnr"), ("qi", "qni"), ("qs", "qns"),
         ("qg", "qng"), ("qg", "qvolg")),
    9: (("qc", "nc"), ("qr", "nr"), ("qi", "ni"), ("qs", "ns"), ("qg", "ng")),
    56: (("qc", "nc"), ("qr", "nr"), ("qs", "ns"), ("qg", "ng")),
}

#: The smallest normal FP32: a positive mass never gets the zero this removes.
_LEAST = 1.1754944e-38


def edge_number_pairs(cfg) -> tuple[tuple[str, str], ...]:
    """The (mass, moment) pairs ``cfg``'s specified ring seeds by its scheme's own rule."""
    mp = int(getattr(cfg, "mp_physics", 0) or 0)
    pairs = EDGE_NUMBERS.get(mp, ())
    if not pairs:
        return ()
    from gpuwm.ingest.handover_numbers import closure_active
    if not closure_active(cfg):
        return ()
    if mp == 18:
        from gpuwm.core.nssl2_contract import resolve_nssl2_mode_for_config
        mode = resolve_nssl2_mode_for_config(cfg)
        if not mode.two_moment:
            return ()                  # the one-moment NSSL reads no number
        if not mode.density_moments:
            return tuple(pair for pair in pairs if pair[1] != "qvolg")
    return pairs


def edge_rule(cfg) -> dict | None:
    """What the relations read of ``cfg``, or None where it seeds nothing."""
    pairs = edge_number_pairs(cfg)
    if not pairs:
        return None
    rule = {"mp": int(cfg.mp_physics), "mass_of": {moment: mass for mass, moment in pairs}}
    if rule["mp"] == 18:
        rule["ccn_per_kg"] = float(np.float32(cfg.nssl_cccn) / np.float32(1.225))
        rule["alpha_graupel"] = float(cfg.nssl_alphah)
        from gpuwm.core.nssl2_contract import snow_number_wrf470
        if snow_number_wrf470(cfg, "edge"):
            rule["snow_number_wrf470"] = True
    if rule["mp"] == 56:
        rule["ccnty"] = int(cfg.ntu_ccnty)
    return rule


def _quarter(xp, value):
    return xp.sqrt(xp.sqrt(value))


def _nssl(rule, moment, q, rho, temperature, xp):
    """calcnfromq (module_mp_nssl_2mom.F), as nssl2_driver_support.cu runs it
    on the first call, per kg; graupel's volume at its 700 kg m^-3, as the
    nest edge gives it (nest_microphysics.cu)."""
    f = xp.float32
    if moment == "qvolg":
        return q / f(700.0)
    if moment == "qndrop":
        return xp.minimum(f(rule["ccn_per_kg"]), q * f(327479132160.0))
    if moment == "qni":
        return q / f(4.7123910329460728e-10)
    mass = q * rho
    if moment == "qnr":
        return _quarter(xp, mass * f(3.9788734806922577e-11)) * f(8.0e6) / rho
    if moment == "qns":
        intercept, inverse = ((3.0e8, 1.0610329455318368e-11) if rule.get("snow_number_wrf470")
                              else (3.0e6, 1.0610329281846020e-9))
        return _quarter(xp, mass * f(inverse)) * f(intercept * 6.0000004768371582 / 20.0) / rho
    a = rule["alpha_graupel"]
    shape = (6 + a) * (5 + a) * (4 + a) / ((3 + a) * (2 + a) * (1 + a)) / 20.0
    return xp.minimum(_quarter(xp, mass * f(2.2736419413860176e-9)) * f(2.0e5 * shape) / rho,
                      q / f(9.8960235561662557e-9))


def _milbrandt(rule, moment, q, rho, temperature, xp):
    """Milbrandt-Yau's entry block (module_mp_milbrandt2mom.F:1459-1510), per
    kg, as milbrandt2.cu runs it and the nest edge gives it: 200 per cm^3,
    fixed intercepts for rain and graupel, Cooper's ice, and snow's intercept
    from the temperature."""
    from gpuwm.core.milbrandt2_constants import _build
    ck, f = _build(), xp.float32
    if moment == "nc":
        return f(ck["N_c_SM"]) / rho
    mass = q * rho
    if moment in ("nr", "ng"):
        intercept, one, inverse, per_mass = (
            (1.0e7, ck["GR31"], ck["iGR34"], ck["icmr"]) if moment == "nr"
            else (4.0e6, ck["GG31"], ck["iGG34"], ck["icmg"]))
        return (f((intercept * float(one)) ** 0.75)
                * _quarter(xp, mass * f(float(one) * float(inverse) * float(per_mass))) / rho)
    t = temperature() if callable(temperature) else temperature
    if moment == "ni":
        return xp.maximum(f(2.0e-3), f(5.0) * xp.exp(f(0.304) * (f(273.16) - xp.maximum(f(233.0), t)))) / rho
    intercept = xp.minimum(f(2.0e8), f(2.0e6) * xp.exp(f(-0.12) * xp.minimum(f(-0.001), t - f(273.16))))
    slope = float(ck["icexs2"])
    return ((intercept * f(ck["GS31"])) ** f(float(ck["dms"]) * slope)
            * (mass * f(float(ck["GS31"]) * float(ck["iGS40"]) * float(ck["icms"]))) ** f(slope) / rho)


#: AERO_CONST's droplet relation (DNC0 to DNC3) per aerosol background, ``ntu_ccnty``.
_NTU_DROPLETS = {
    1: (46635.361, -25567.933, 4674.3534, -284.84377),
    2: (-48575.888, 26634.802, -4862.961, 295.7886),
    3: (-63646.587, 34778.66, -6326.6327, 383.28849),
    4: (-6069.3697, 3667.889, -725.3412, 47.260735),
}


def _ntu(rule, moment, q, rho, temperature, xp):
    """NTU's own relations of temperature and mass (module_mp_ntu.F SOLVE_AFAC,
    SOLVE_AFAR, SOLVE_AFAS, SOLVE_AFAG), per kg, for a mass with neither number
    nor volume: snow and graupel are then as dense as the scheme allows.
    Cloud ice is not among them: its size comes from moments that are thinned
    together with its number."""
    t = temperature() if callable(temperature) else temperature
    log_t = xp.log(xp.asarray(t, dtype=xp.float64))
    log_q = xp.log(xp.asarray(q, dtype=xp.float64))

    def cubic(a, b, c, d):
        return a + log_t * (b + log_t * (c + log_t * d))

    if moment == "nc":
        return xp.exp(cubic(*_NTU_DROPLETS[rule["ccnty"]]) + 0.25 * log_q)
    if moment == "nr":
        return xp.exp(cubic(-5793.7852, 3191.1171, -582.73279, 35.346854) + 0.25 * log_q)
    if moment == "ns":
        density = 910.0
        size = xp.exp(cubic(-123.23898, 40.74706, -3.0333477, 0.0) + 0.31219981 * log_q + 0.0012798222 * log_q ** 2)
    else:
        density = xp.where(xp.asarray(t) >= 273.15, 900.0, 642.0)
        size = xp.exp(cubic(-2205.8027, 1225.8046, -226.27995, 13.929644) + 0.25 * log_q)
    return 1.0e9 * q * (6.0 / np.pi) / density / (size / 1.0e3) ** 3


_RELATIONS = {9: _milbrandt, 56: _ntu, 18: _nssl}


def fill(rule, moment, value, q, rho, temperature):
    """``value`` with the scheme's own moment where ``q`` is above zero and it has none.

    ``rho`` (dry, kg m^-3) and ``temperature`` (K) are arrays like ``q`` or
    callables that form them.
    """
    from gpuwm.ingest.handover_numbers import _xp
    xp = _xp(value)
    q = xp.asarray(q)
    seed = (q > 0) & (value <= 0)
    if not bool(seed.any()):
        return value
    rho = xp.asarray(rho() if callable(rho) else rho, dtype=xp.float32)
    safe = xp.where(seed, q, xp.float32(1.0))
    number = _RELATIONS[rule["mp"]](rule, moment, safe, rho, temperature, xp)
    return xp.where(seed, xp.maximum(number, xp.float32(_LEAST)), value).astype(xp.float32)


class _LevelAir:
    """Dry density and temperature of one level of a state, from its geopotential,
    dry mass, potential temperature and vapour: a preparation's boundary state
    holds no diagnosed density or pressure."""

    def __init__(self, state, mu, level):
        self.state, self.mu, self.level = state, mu, level

    def rho(self):
        s, k = self.state, self.level
        depth = (s.phb[k + 1] - s.phb[k]) + (s.php[k + 1] - s.php[k])
        mass = s.c1h[k] * self.mu + s.c2h[k]
        return -s.dnw[k] * mass / depth

    def temperature(self):
        s, k = self.state, self.level
        theta = s.thb[k] + s.thp[k]
        moist = 1.0 if s.qv is None else 1.0 + c.RVOVRD * s.qv[k]
        dry = theta / moist if int(getattr(s, "use_theta_m", 0)) else theta
        exner = (c.RD * dry * moist * self.rho() / c.P0) ** (c.RCP / (1.0 - c.RCP))
        return dry * exner


def ring_value(state, name, value):
    """``state``'s field ``name`` as its specified ring holds it: with the
    scheme's own number where its mass has none (``value`` itself elsewhere,
    and for every field no rule names).  ``state`` is left as it is."""
    rule = getattr(state, "_edge_number_rule", None)
    mass = None if rule is None else rule["mass_of"].get(name)
    if mass is None or getattr(state, mass, None) is None:
        return value
    from gpuwm.ingest.handover_numbers import _xp
    xp = _xp(value)
    mixing = getattr(state, mass)
    if not bool(((mixing > 0) & (value <= 0)).any()):
        return value
    filled, mu = xp.array(value), state.total_mu()
    for level in range(value.shape[0]):
        air = _LevelAir(state, mu, level)
        filled[level] = fill(rule, name, value[level], mixing[level], air.rho, air.temperature)
    return filled


#: A tendency that takes all of a mass away leaves the rounding of FP32 behind: an
#: end below this part of its start is no mass, and gets no number.
_CLEARED = 2.5e-7


def lacking_edge_numbers(cfg, fields) -> tuple[tuple[str, str], ...]:
    """The (mass, moment) pairs a sealed boundary inventory ``fields`` holds the
    mass of and not the moment: a preparation made before 3.1.4."""
    held = set(fields)
    return tuple((mass, moment) for mass, moment in edge_number_pairs(cfg)
                 if mass in held and moment not in held)


def number_sealed_edge(cfg, boundaries, *, coord, base):
    """``boundaries`` of a prepared start, each mass with its scheme's own number.

    A preparation made before 3.1.4 brings a mass of :data:`EDGE_NUMBERS` in
    with no number.  Its tables hold all the scheme's rule reads (the column
    mass, theta, the geopotential and the vapour beside the mass), so the
    number is worked out here, at both ends of each interval and at the knots
    of a moved ring, by the rule a new preparation uses.  On the processor on
    every road, so a domain whole, in tiles or still being prepared reads the
    same words.  The sealed interval stays what the forcing's digests are
    taken of (:func:`gpuwm.state_serialization_contract.as_sealed`), so a
    checkpoint of a run that started on this preparation goes on from it.

    An interval whose tables do not hold that air stays as it was sealed, and
    one line says so.
    """
    from dataclasses import replace

    if boundaries is None or not edge_number_pairs(cfg):
        return boundaries
    series = boundaries.intervals
    if hasattr(series, "give_numbers"):  # a series read while it is still being made
        if lacking_edge_numbers(cfg, series.fields):
            columns = _EdgeColumns(cfg, coord, base, int(boundaries.spec_bdy_width))
            series.give_numbers(lambda interval: _numbered_interval(cfg, interval, columns))
        return boundaries
    if not any(lacking_edge_numbers(cfg, interval.fields) for interval in series):
        return boundaries
    columns = _EdgeColumns(cfg, coord, base, int(boundaries.spec_bdy_width))
    import os
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(8, len(series), os.cpu_count() or 1)) as pool:
        numbered = tuple(pool.map(lambda one: _numbered_interval(cfg, one, columns), series))
    return boundaries if all(a is b for a, b in zip(numbered, series)) else replace(boundaries, intervals=numbered)


def _left_as_sealed(lacking) -> str:
    masses = {"qc": "cloud", "qr": "rain", "qi": "ice", "qs": "snow", "qg": "graupel"}
    names = list(dict.fromkeys(masses[mass] for mass, _ in lacking))
    named = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return (f"This prepared start is from before 3.1.4: {named} at its edge has no number, "
            "and the run uses the edge as it is. A new preparation has the numbers.")


def _holds_its_air(interval) -> bool:
    """Whether the tables hold what the rules read, linear in time."""
    needed = {"mu", "theta", "phi", "qv"}
    if not needed <= set(interval.fields):
        return False
    masses = needed | {"qc", "qr", "qi", "qs", "qg"} & set(interval.fields)
    return all(getattr(getattr(interval.fields[name], side), "time_law", None) is None
               for name in masses for side in _SIDES)


_SIDES = ("west", "east", "south", "north")


class _EdgeColumns:
    """The base state and the vertical coordinate at the edge, FP32 as the state holds them."""

    def __init__(self, cfg, coord, base, width):
        from types import SimpleNamespace

        from gpuwm.ingest.lateral_bc import extract_lateral_side
        self.moist_theta = int(getattr(cfg, "use_theta_m", 0) or 0)

        def single(value):
            return np.asarray(value, dtype=np.float32)

        self.sides = {}
        shape = (int(cfg.ny), int(cfg.nx))
        mub = np.broadcast_to(np.asarray(base.mub, dtype=np.float32), shape)
        phb = np.asarray(base.phb)
        for side in _SIDES:
            row = {"mub": single(extract_lateral_side({"mub": mub}, side, width)["mub"][0])}
            row["phb"] = (single(phb)[:, None, None] if phb.ndim == 1 else
                          single(extract_lateral_side({"phb": phb}, side, width)["phb"]))
            self.sides[side] = SimpleNamespace(**row)
        for name in ("dnw", "c1h", "c2h", "c1f", "c2f"):
            setattr(self, name, single(getattr(coord, name))[:, None, None])


class _FrameAir:
    """Dry density and temperature of one side of one frame of coupled tables
    (:class:`_LevelAir`'s, all levels at once)."""

    def __init__(self, columns, side, frame):
        base, self.columns = columns.sides[side], columns
        mu = base.mub + frame["mu"][0]
        self.mass = columns.c1h * mu + columns.c2h
        full = columns.c1f * mu + columns.c2f
        phi = base.phb + frame["phi"] / full
        self.depth, self.frame = phi[1:] - phi[:-1], frame

    def rho(self):
        return -self.columns.dnw * self.mass / self.depth

    def temperature(self):
        from gpuwm.ingest.lateral_bc import _THETA_OFFSET_K
        moist = 1.0 + c.RVOVRD * (self.frame["qv"] / self.mass)
        theta = self.frame["theta"] / self.mass + _THETA_OFFSET_K
        dry = theta / moist if self.columns.moist_theta else theta
        exner = (c.RD * dry * moist * self.rho() / c.P0) ** (c.RCP / (1.0 - c.RCP))
        return dry * exner


def _numbered_interval(cfg, interval, columns):
    from gpuwm.ingest import host_arrays
    from gpuwm.ingest.lateral_bc import (
        BoundaryInterval, FieldBoundary, RingMotion, SideBoundary, attach_ring_motion,
        interval_ring_motion)

    pairs = lacking_edge_numbers(cfg, interval.fields)
    if not pairs:
        return interval
    if not _holds_its_air(interval):
        from gpuwm.explain import warn
        warn(_left_as_sealed(pairs), once=True)
        return interval
    rule = edge_rule(cfg)
    duration = float(interval.end_seconds) - float(interval.start_seconds)
    motion = interval_ring_motion(interval)
    names = ("mu", "theta", "phi", "qv", *dict.fromkeys(mass for mass, _ in pairs))
    made, knots = {}, {} if motion is None else dict(motion.knots)
    for side in _SIDES:
        tables = {name: getattr(interval.fields[name], side) for name in names}

        def frame(seconds, piece=None):
            """The coupled tables at ``seconds``; the masses of a moved ring from its knots."""
            values = {}
            for name in names:
                knot = None if piece is None else motion.knots.get((name, side))
                if knot is not None:
                    values[name] = np.asarray(knot[piece], np.float32)
                    continue
                value = np.asarray(tables[name].value)
                if seconds:
                    end = value + np.asarray(tables[name].tendency) * seconds
                    if name not in ("mu", "theta", "phi", "qv"):
                        end = np.where(end > _CLEARED * np.abs(value), end, 0.0)
                    value = end
                values[name] = np.asarray(value, np.float32)
            return values

        def numbers(values):
            """``{moment: coupled table}`` of one frame."""
            air = _FrameAir(columns, side, values)
            return {moment: air.mass * fill(
                rule, moment, np.zeros_like(values[mass]), values[mass] / air.mass,
                air.rho, air.temperature) for mass, moment in pairs}

        first, last = numbers(frame(0.0)), numbers(frame(duration))
        for _, moment in pairs:
            made.setdefault(moment, {})[side] = SideBoundary(
                first[moment], host_arrays.boundary_tendency(first[moment], last[moment], duration))
        moved = [] if motion is None else [
            moment for mass, moment in pairs if (mass, side) in motion.knots]
        if moved:
            between = [numbers(frame(duration * (piece + 1) / motion.pieces, piece))
                       for piece in range(motion.pieces - 1)]
            for moment in moved:
                knots[(moment, side)] = np.stack([row[moment] for row in between])
    fields = {**interval.fields, **{name: FieldBoundary(**sides) for name, sides in made.items()}}
    numbered = BoundaryInterval(interval.start_seconds, interval.end_seconds, fields,
                                ring_prepared=interval.ring_prepared)
    if motion is not None:
        from types import MappingProxyType
        attach_ring_motion(numbered, RingMotion(motion.pieces, MappingProxyType(knots)))
    object.__setattr__(numbered, "sealed_interval", interval)
    return numbered


__all__ = ["EDGE_NUMBERS", "edge_number_pairs", "edge_rule", "fill", "lacking_edge_numbers",
           "number_sealed_edge", "ring_value"]
