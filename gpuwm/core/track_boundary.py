"""Detect a tracked centre that is no longer enclosed by its parent grid."""
from __future__ import annotations

import numpy as np

from gpuwm.core.card_plane import CardPlane


def boundary_reason(plane, box, center, *, extremum: str,
                    radius_cells=None, signal: str | None = None) -> str | None:
    """A tracked extremum at the actual array edge, not a clipped window edge.

    This is a conservative diagnostic limit: it does not infer a position
    outside the model. Tied extrema with any interior cell, missing data, flat
    fields and an extremum on an interior search-window edge do not prove exit.

    ``extremum`` NAMES WHICH END OF THE FIELD IS THE CENTRE, and it has no
    default on purpose. A cyclone is a pressure MINIMUM, rotation and echo
    are MAXIMA, and a tracked attribute is whichever its own configuration
    says -- so a caller that did not state the sense would be asking whether
    the field's weakest cell had reached the edge, which for every maximum
    signal is a different question with the same answer shape: silently
    wrong, and wrong in the direction that ends a live track. The one caller
    reads the sense from :func:`gpuwm.core.storm_tracking.extremum_kind`,
    which is also what the receipt's ``extremum_kind`` is written from, so
    the row and this test cannot disagree about what was being tracked.
    """
    if extremum not in ("minimum", "maximum"):
        raise ValueError(
            "boundary_reason needs extremum='minimum' or 'maximum'; it is "
            "which end of the tracked field is the centre, and there is no "
            "sense to assume for a field whose configuration states one")
    if isinstance(plane, CardPlane):
        seen = plane.sought(box)
        if (extremum == "minimum" and seen is not None
                and seen.place == (center[1], center[0])
                and 0 < seen.place[0] < plane.shape[0] - 1
                and 0 < seen.place[1] < plane.shape[1] - 1):
            # The centre is the box's own least cell and lies inside the
            # grid, so it is the interior cell the test below looks for.
            return None
        values = plane
    else:
        values = np.asarray(plane)
    if values.ndim != 2 or min(values.shape) < 3:
        return None
    ny, nx = values.shape
    js, is_ = box
    window = values[js, is_]
    if window.size == 0:
        return None
    from gpuwm.ingest.field_formula import count, greatest, smallest

    near, given = "isfinite(w)", {"w": window, "j": np.arange(js.start, js.stop)[:, None], "i": np.arange(is_.start, is_.stop)}
    if radius_cells is not None:
        near += " & ((i - ci) * (i - ci) + (j - cj) * (j - cj) <= reach)"
        given.update(ci=float(center[0]), cj=float(center[1]), reach=float(radius_cells) ** 2)
    if count(near, **given) < 2:
        return None
    least = smallest(f"where({near}, w, lost)", **given, lost=float("inf"))
    most = greatest(f"where({near}, w, lost)", **given, lost=float("-inf"))
    if most == least:
        return None
    inside = count(f"({near}) & (w == peak) & (i > 0) & (i < last_i) & (j > 0) & (j < last_j)", **given,
                   peak=least if extremum == "minimum" else most, last_i=nx - 1, last_j=ny - 1)
    if not inside:
        return (f"tracked {signal or 'signal'} {extremum} reached the "
                "parent-domain boundary; an enclosed center is no longer "
                "resolved")
    return None
