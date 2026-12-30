# SPDX-License-Identifier: Apache-2.0
"""The strongest storms of a parent run, from the fields it wrote.

Nothing here finds a storm of its own. The field of each saved frame is read
by the follower's reader (:func:`gpuwm.setup_targets.frame_field`) and its
maxima come from the tracker the forecast cycle places its children with
(:class:`gpuwm.cycle.placement.TrackerPlacementProvider`). This module joins
those points over time and ranks them, by :data:`RULE`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime

#: The default field: the parent's 2-5 km updraft helicity, the largest value since its last history file.
FIELD = "UP_HELI_MAX"
#: Where a maximum counts as a storm, by field: the spawn thresholds of [storm_nests] (docs/storm-nests.md).
THRESHOLDS = {"UP_HELI_MAX": 75.0, "REFL_10CM": 50.0}
#: How far apart two maxima of one frame are two storms.
SEPARATION_KM = 20.0
#: A storm moves no faster than this from one frame to the next. The follower's own bound is 90 km/h (25 m/s); the
#: storms of a strong outbreak pass it.
MAX_SPEED_M_S = 40.0
#: The motion the storms of one neighbourhood share: how far that reaches, and how nearly two motions are the same one.
#: Three storms that agree make it known; from then on a storm keeps within half of MAX_SPEED_M_S of where it is due.
NEIGHBOURHOOD_KM = 200.0
SAME_MOTION_M_S = 5.0
#: A maximum may move this far between two frames however short the time between them: it is the place of one cell.
JITTER_KM = SEPARATION_KM / 2.0
#: Of two maxima about as near, the one more like the storm in strength carries it on: a factor of e in strength counts
#: like this part of the farthest way a storm can go between the frames.
STRENGTH_WEIGHT = 0.15
#: Maxima read from one frame.
MAX_PEAKS = 64
#: How far inside a nest that was moved aside its storm stays, as a part of the nest's width.
ASIDE_EDGE = 0.15
#: How the reason of a storm ends that is only not strong enough.
WEAKER = "stronger storms took them"

#: The sentence of :data:`RULE` for a field of :data:`SINCE_LAST_FILE`.
PLACE_RULE = ("A maximum since the last file lies behind its storm, so the storm is put ahead of it by half its way between two "
              "files. ")
RULE = ("Storms are ranked by the largest {field} each one reaches in the parent's files from {start} to {end}. "
        "A storm is a chain of maxima of at least {threshold:g}, one per file, no faster than {speed:g} m/s, each the "
        "nearest, in place and a little in strength, to where the chain is due by its own motion and by the motion the "
        "storms around it share; the strongest storm picks first. {place}Going down the ranking, a nest that "
        "would overlap the nest of a stronger storm is moved beside it if it then still holds its own storm all the "
        "time; if not, or if the nest does not fit into the parent, the storm is left out.")


@dataclass(frozen=True)
class Peak:
    when: datetime
    lat: float
    lon: float
    strength: float
    j: float                #: 0-based parent row of the maximum's centroid
    i: float


@dataclass
class Storm:
    peaks: list = field(default_factory=list)

    @property
    def strength(self) -> float:
        return max(peak.strength for peak in self.peaks)

    @property
    def strongest(self) -> Peak:
        return max(self.peaks, key=lambda peak: peak.strength)

    def place(self, reach: float, during=None) -> Peak:
        """Where a nest that stands still goes: the middle of the ground the storm crosses (in the window ``during``),
        and where its strongest maximum is more than ``reach`` cells from there, as near to that as holds it."""
        peaks = [p for p in self.peaks if during is None or during[0] <= p.when <= during[1]] or [self.strongest]
        top = max(peaks, key=lambda peak: peak.strength)
        middle = {name: (min(values) + max(values)) / 2.0 for name in ("lat", "lon", "j", "i")
                  for values in [[getattr(p, name) for p in peaks]]}
        away = max(abs(middle["j"] - top.j), abs(middle["i"] - top.i))
        part = 1.0 if away <= reach else max(0.0, reach) / away
        return Peak(top.when, strength=top.strength,
                    **{name: getattr(top, name) + part * (value - getattr(top, name)) for name, value in middle.items()})

    def anchor(self, span: float, inner: "Inner | None") -> tuple[Peak, float]:
        """The point a nest must hold and the cells it keeps around it: its strongest maximum, or the finer nest."""
        if inner is None:
            return self.strongest, ASIDE_EDGE * span
        return inner.at(self), max(ASIDE_EDGE * span, inner.span / 2.0 + inner.keep)


@dataclass(frozen=True)
class Inner:
    """The finer nest inside each nest: its window, its width in the parent's cells and the cells it keeps around it."""

    start: datetime
    end: datetime
    span: float
    keep: float

    def at(self, storm: Storm) -> Peak:
        return storm.place((0.5 - ASIDE_EDGE) * self.span, (self.start, self.end))


def peaks_of_frame(path, when: datetime, *, field: str = FIELD, threshold: float, separation_km: float = SEPARATION_KM):
    """The maxima one saved frame holds, strongest first, with the parent's shape and spacing."""
    from gpuwm.cycle.placement import TrackerPlacementProvider, parent_geometry_from_fields
    from gpuwm.setup_targets import frame_field

    frame = frame_field(str(path), {"target": "object", "object_field": field, "stride_km": 0.0})
    dx_m = float(frame["spacing_km"]) * 1000.0
    parent = parent_geometry_from_fields(lat_field=frame["lat"], lon_field=frame["lon"], dx_m=dx_m)
    cells = max(1, int(round(separation_km * 1000.0 / dx_m)))
    found = TrackerPlacementProvider(
        field=field, threshold=float(threshold), min_separation_km=float(separation_km), max_children=MAX_PEAKS,
        child_nx=2 * cells, child_ny=2 * cells, child_dx_m=dx_m)(
            cycle_index=0, valid_time=when, parent_geometry=parent, signal=frame["value"])
    peaks = [Peak(when, float(r.lat), float(r.lon), float(r.strength), float(r.evidence["centroid_ji"][0]),
                  float(r.evidence["centroid_ji"][1])) for r in found]
    return peaks, {"nx": parent.nx, "ny": parent.ny, "dx_m": dx_m}


def _shared_motion(here: Peak, steps, *, dx_m: float) -> tuple[float, float] | None:
    """The motion (rows and columns a second) most storms around ``here`` agree on, or None if no three do.

    ``steps`` holds every step a maximum of the last frame could have made to one of this frame. Most of them join two
    storms and point anywhere; the true ones point the same way. The step with the most others like it, near ones
    counted more, is the shared motion, as the mean of those like it.
    """
    near = []
    for start, dj, di in steps:
        away = math.hypot(start.j - here.j, start.i - here.i) * dx_m / (NEIGHBOURHOOD_KM * 1000.0)
        if away <= 3.0:
            near.append((math.exp(-0.5 * away * away), start, dj, di))
    best = None
    for _w, _s, dj, di in near:
        like = {}           # one vote for each storm: its step most like this one
        for weight, start, other_j, other_i in near:
            off = math.hypot(other_j - dj, other_i - di) * dx_m / SAME_MOTION_M_S
            vote = weight * math.exp(-0.5 * off * off)
            if off <= 2.0 and vote > like.get(start, (0.0,))[0]:
                like[start] = (vote, other_j, other_i)
        total = sum(vote for vote, _j, _i in like.values())
        if len(like) >= 3 and (best is None or total > best[0]):
            best = (total, sum(v * j for v, j, _i in like.values()) / total, sum(v * i for v, _j, i in like.values()) / total)
    return None if best is None else best[1:]


def _own_motion(storm: Storm) -> tuple[float, float] | None:
    """A storm's motion over its last quarter of an hour. Over less than ten minutes it counts for less: a maximum is
    the place of one cell, and jumps about within its storm."""
    last = storm.peaks[-1]
    before = [p for p in storm.peaks[:-1] if (last.when - p.when).total_seconds() <= 900.0] or storm.peaks[-2:-1]
    if not before:
        return None
    past = max((last.when - before[0].when).total_seconds(), 1.0)
    part = min(1.0, past / 600.0) / past
    return (last.j - before[0].j) * part, (last.i - before[0].i) * part


def join(frames_of_peaks, *, dx_m: float, max_speed_m_s: float = MAX_SPEED_M_S) -> list[Storm]:
    """Chains of maxima over the frames, strongest storm first.

    A chain is carried on by the maximum nearest to where it is due: its own motion and the motion the storms around it
    share, the mean of the two, or the one that is known, or its last place. Strength decides between two that are
    about as near (:data:`STRENGTH_WEIGHT`). The strongest storm of a frame chooses first, so a weak neighbour cannot
    take its next maximum.
    """
    storms: list[Storm] = []
    open_storms: list[Storm] = []
    for peaks in frames_of_peaks:
        ways, steps = {}, []            # where each storm could have gone, and those steps as motions
        for number, storm in enumerate(open_storms):
            last = storm.peaks[-1]
            for index, peak in enumerate(peaks):
                seconds = (peak.when - last.when).total_seconds()
                far = max(max_speed_m_s * seconds, JITTER_KM * 1000.0)
                if seconds > 0.0 and math.hypot(peak.j - last.j, peak.i - last.i) * dx_m <= far:
                    ways.setdefault(number, []).append((index, seconds, far))
                    steps.append((last, (peak.j - last.j) / seconds, (peak.i - last.i) / seconds))
        taken = {}
        for number in sorted(ways, key=lambda n: -open_storms[n].peaks[-1].strength):
            storm = open_storms[number]
            last = storm.peaks[-1]
            known = [m for m in (_shared_motion(last, steps, dx_m=dx_m), _own_motion(storm)) if m is not None]
            dj, di = (sum(values) / len(known) for values in zip(*known)) if known else (0.0, 0.0)
            best = None
            for index, seconds, far in ways[number]:
                peak = peaks[index]
                away = math.hypot(peak.j - last.j - dj * seconds, peak.i - last.i - di * seconds) * dx_m
                if index in taken or away > (max(far / 2.0, JITTER_KM * 1000.0) if known else far):
                    continue
                unlike = abs(math.log(max(peak.strength, 1e-9) / max(last.strength, 1e-9)))
                cost = away + STRENGTH_WEIGHT * far * unlike
                if best is None or cost < best[0]:
                    best = (cost, index)
            if best is not None:
                taken[best[1]] = storm
        # A storm without a maximum in this frame has ended; a later one near it is another storm.
        open_storms = []
        for index, peak in enumerate(peaks):
            storm = taken.get(index)
            if storm is None:
                storm = Storm()
                storms.append(storm)
            storm.peaks.append(peak)
            open_storms.append(storm)
    return sorted(storms, key=lambda s: (-s.strength, s.peaks[0].when, s.peaks[0].j, s.peaks[0].i))


#: Fields that hold the largest value since the file before.
SINCE_LAST_FILE = ("UP_HELI_MAX", "UP_HELI_MAX01", "UP_HELI_MAX02", "UP_HELI_MAX03", "W_UP_MAX", "W_DN_MAX", "WSPD10MAX", "MAX_GUST10",
                   "REFD_MAX", "GRPL_MAX", "LTG_MAX")


def at_file_time(storm: Storm) -> Storm:
    """The storm where it is when each file is written, from the maxima of a :data:`SINCE_LAST_FILE` field.

    Such a maximum was reached at some moment since the file before, on average half that time ago, so the storm is
    ahead of it by half the way it goes between two files. With files 15 min apart that was 10 km (median of 25 steps of
    the storms of 31 March 2023 against UH25, the helicity of the moment itself), a quarter of the width of a 111 m nest
    of 390 cells. The way is the storm's own, between the maxima before and after; a storm seen once has none.
    """
    if len(storm.peaks) < 2:
        return storm
    moved = []
    for k, peak in enumerate(storm.peaks):
        a, b = storm.peaks[max(k - 1, 0)], storm.peaks[min(k + 1, len(storm.peaks) - 1)]
        near = storm.peaks[k - 1] if k else storm.peaks[1]
        part = 0.5 * abs((peak.when - near.when).total_seconds()) / (b.when - a.when).total_seconds()
        moved.append(replace(peak, **{name: getattr(peak, name) + part * (getattr(b, name) - getattr(a, name))
                                      for name in ("lat", "lon", "j", "i")}))
    return Storm(moved)


@dataclass(frozen=True)
class Box:
    """A nest's ground in parent cells, 1-based corner as WPS counts."""

    i_start: int
    j_start: int
    span_i: int
    span_j: int

    def overlaps(self, other: "Box") -> bool:
        return (self.i_start < other.i_start + other.span_i and other.i_start < self.i_start + self.span_i
                and self.j_start < other.j_start + other.span_j and other.j_start < self.j_start + self.span_j)

    def holds(self, j: float, i: float, *, edge: float = 0.0) -> bool:
        return (self.i_start - 1 + edge <= i <= self.i_start + self.span_i - 2 - edge
                and self.j_start - 1 + edge <= j <= self.j_start + self.span_j - 2 - edge)


def box_at(j: float, i: float, *, span_i: int, span_j: int, nx: int, ny: int, keep: int) -> Box | None:
    """The box centred on (j, i), moved inward where the parent's edge needs it; None when it cannot fit at all."""
    if span_i + 2 * keep > nx or span_j + 2 * keep > ny:
        return None
    start_i = int(math.floor(i + 1 - (span_i - 1) / 2.0 + 0.5))
    start_j = int(math.floor(j + 1 - (span_j - 1) / 2.0 + 0.5))
    return Box(min(max(start_i, keep + 1), nx - span_i + 1 - keep),
               min(max(start_j, keep + 1), ny - span_j + 1 - keep), span_i, span_j)


def choose(storms, count: int, *, span_i: int, span_j: int, nx: int, ny: int, keep: int, moving: bool = False,
           inner: Inner | None = None):
    """The ``count`` strongest storms whose nests fit and do not overlap: ``(chosen, left_out)``.

    ``chosen`` holds ``(rank, storm, boxes)`` with one box for a nest that stands still and one per maximum for a nest
    that moves with its storm; ``left_out`` holds ``(rank, storm, why)``: a storm never disappears without a word.
    A nest with a finer one inside (``inner``) must hold that one whole.
    """
    chosen, left = [], []
    # A storm last seen as the finer nest starts is over; only a window without a later file must do with that one.
    hours = set() if inner is None else {p.when for s in storms for p in s.peaks if inner.start <= p.when <= inner.end}
    hours = {when for when in hours if when > inner.start} or hours
    for rank, storm in enumerate(storms, 1):
        if len(chosen) >= count:
            left.append((rank, storm, f"{count} nests were asked for and {WEAKER}"))
            continue
        if inner is not None and not any(p.when in hours for p in storm.peaks):
            left.append((rank, storm, "it is not there in the hours of the finer nest, or ends as they begin"))
            continue
        hold, spare = (storm.strongest, 0.0) if moving else storm.anchor(min(span_i, span_j), inner)
        if moving:
            boxes = {p.when: box_at(p.j, p.i, span_i=span_i, span_j=span_j, nx=nx, ny=ny, keep=keep)
                     for p in storm.peaks}
        else:
            reach = min(span_i, span_j) / 2.0 - spare
            at = storm.place(reach)
            # The middle of its ground, moved until the nest holds what it must.
            boxes = {None: box_at(min(max(at.j, hold.j - reach), hold.j + reach),
                                  min(max(at.i, hold.i - reach), hold.i + reach),
                                  span_i=span_i, span_j=span_j, nx=nx, ny=ny, keep=keep)}
        if any(box is None for box in boxes.values()):
            left.append((rank, storm, f"a nest of {span_i} x {span_j} parent cells does not fit into the parent's "
                                      f"{nx} x {ny} with {keep} kept at each side"))
            continue
        box = boxes[hold.when if moving else None]
        # At the parent's edge a nest may be nearer to its storm than elsewhere, but it still holds the finer one.
        if not box.holds(hold.j, hold.i, edge=0.0 if inner is None else inner.span / 2.0 + inner.keep):
            left.append((rank, storm, "it is too near the parent's edge: the nest would not hold its strongest moment"))
            continue
        crowd = next(((r, taken) for r, _other, taken in chosen if _meet(boxes, taken)), None)
        if crowd is not None and not moving:
            aside = _aside(storm, boxes[None], [taken[None] for _r, _other, taken in chosen], nx=nx, ny=ny, keep=keep,
                           hold=hold, spare=spare)
            if aside is not None:
                boxes, crowd = aside, None
        if crowd is not None:
            inside = crowd[1].get(hold.when if moving else None)
            left.append((rank, storm, f"it is inside the nest of storm {crowd[0]}" if inside and inside.holds(hold.j, hold.i)
                         else f"its nest would overlap the nest of storm {crowd[0]}"))
            continue
        chosen.append((rank, storm, boxes))
    return chosen, left


def _aside(storm: Storm, box: Box, taken, *, nx: int, ny: int, keep: int, hold: Peak, spare: float) -> dict | None:
    """The nearest place beside the nests of stronger storms where the box still holds its storm all the time, or None.

    The storm stays at least :data:`ASIDE_EDGE` of the box's width away from every side.
    """
    starts_i = {box.i_start} | {t.i_start + t.span_i for t in taken} | {t.i_start - box.span_i for t in taken}
    starts_j = {box.j_start} | {t.j_start + t.span_j for t in taken} | {t.j_start - box.span_j for t in taken}
    side = ASIDE_EDGE * min(box.span_i, box.span_j)
    best = None
    for i_start in starts_i:
        for j_start in starts_j:
            place = Box(i_start, j_start, box.span_i, box.span_j)
            if not (keep < i_start <= nx - box.span_i + 1 - keep and keep < j_start <= ny - box.span_j + 1 - keep):
                continue
            if any(place.overlaps(t) for t in taken) or not place.holds(
                    hold.j, hold.i, edge=spare) or not all(place.holds(p.j, p.i, edge=side) for p in storm.peaks):
                continue
            away = (math.hypot(i_start - box.i_start, j_start - box.j_start), i_start, j_start)
            if best is None or away < best[0]:
                best = (away, place)
    return None if best is None else {None: best[1]}


def _meet(one: dict, two: dict) -> bool:
    """Whether two nests share ground, at a time both have a box for or at any time for one that stands still."""
    if None in one or None in two:
        return any(a.overlaps(b) for a in one.values() for b in two.values())
    times = set(one) & set(two)
    return any(one[t].overlaps(two[t]) for t in times)
