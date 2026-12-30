"""What a checkpoint's header says of a domain beside its arrays, in one list for both writers and both readers.

``gpuwm.io.restart`` writes and reads a domain computed whole; ``tilestream.restart_stream`` one computed in tiles or
split over several cards.  Each builds its own header.  THE BREAKAGE THIS PREVENTS (3.0.16 to 3.1.3): the rain that a
moving nest's feedback had replaced in its parent's totals was recorded by the first pair only, so a run carried on in
tiles lost the record, and its hourly rain maps were wrong where the nest had moved.

A record of the domain belongs in :data:`DOMAIN_RECORDS`, and then all four have it.  A header key that only one
writer sets needs a line in :data:`ONE_SIDED` that says what a run carried on the other way loses by it;
``tests/test_checkpoint_records.py`` reads both writers and fails on any other.  (Arrays need no list: the tiled writer
and reader refuse a store whose members are not the restart manifest's.)
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from gpuwm.core import nest_rain_relocation as _rain

SIGNED_MOISTURE_KEY = "native_wrf_moisture"
#: The state attribute: this domain began from a WRF restart file, whose moisture may be slightly below zero.
SIGNED_MOISTURE_ATTR = "_native_wrf_moisture"


class DomainRecord(NamedTuple):
    """``write(state)`` gives the header's value, or None for no key; ``restore(state, value)`` puts it back (None: no key).

    ``every_buffer``: the tile buffers and the template need it as well as the state the nests and history frames read.
    """
    key: str
    write: Callable[[Any], Any]
    restore: Callable[[Any, Any], None]
    every_buffer: bool = False


def _signed_moisture(state):
    return True if getattr(state, SIGNED_MOISTURE_ATTR, False) else None


def _restore_signed_moisture(state, value) -> None:
    # No key leaves what the start from the WRF file set: tiled checkpoints up to 3.1.3 do not say it.
    if value is not None:
        setattr(state, SIGNED_MOISTURE_ATTR, True)


DOMAIN_RECORDS = (
    DomainRecord(_rain.HEADER_KEY, _rain.header_rows, _rain.restore_rows),
    DomainRecord(SIGNED_MOISTURE_KEY, _signed_moisture, _restore_signed_moisture, every_buffer=True),
)

#: Header keys that one writer alone sets, and what a run carried on the other way loses by it.  A key under
#: ``driver`` is spelled ``driver.KEY``.  A line may stay when the other writer learns its key.
ONE_SIDED = {
    "driver.radiation_owned": "nothing: the whole reader takes CAM's clock from the array radiation/owned/N/absorption_clock, "
                              "and the tiled reader takes it from there when the key is absent",
    "driver.surface_analysis_held": "the analysed sea surface held between two analysis times (sst_update = 1)",
}


def written(state) -> dict:
    """The header entries of :data:`DOMAIN_RECORDS`; a run without them keeps the bytes it wrote before."""
    values = ((record.key, record.write(state)) for record in DOMAIN_RECORDS)
    return {key: value for key, value in values if value}


def restore(header: Mapping, state) -> None:
    """Put every record back on the state that the nests, the history frames and the next checkpoint read."""
    for record in DOMAIN_RECORDS:
        record.restore(state, header.get(record.key))


def restore_buffers(header: Mapping, buffers) -> None:
    """The records that whatever steps or checks a tiled domain reads for itself."""
    for state in buffers:
        if state is not None:
            for record in DOMAIN_RECORDS:
                if record.every_buffer:
                    record.restore(state, header.get(record.key))


def rain_record_begins_here(node, headers: Mapping[int, Mapping]) -> str | None:
    """One line for a parent whose two-way nest had moved before a checkpoint that does not say what that replaced.

    Up to 3.1.3 a checkpoint written in tiles left it out.  Such a file is carried on, never refused: the forecast does
    not read the record, only the rain maps do.
    """
    gid = int(node.cfg.grid_id)
    header = headers.get(gid) or {}
    if header.get(_rain.HEADER_KEY):
        return None
    moved = {int(value) for value in (header.get("relocation") or {}).get("moved_grid_ids") or ()}
    nests = sorted(int(child.cfg.grid_id) for child in getattr(node, "children", ())
                   if int(child.cfg.grid_id) in moved and getattr(getattr(child, "coupler", None), "feedback", 0))
    if not nests:
        return None
    from gpuwm.io.restart_continuation import writer_version
    version = writer_version(header)
    who = " and ".join(f"d{nest:02d}" for nest in nests)
    return (f"note: this checkpoint{f' of gpuwm {version}' if version else ''} does not say how much rain of d{gid:02d} "
            f"was replaced when {who} moved, so that record begins at this restart. Rain maps of d{gid:02d} over a "
            "period that began before it can be off where the nest moved. The forecast is not affected.")


def say_where_records_begin(nodes, headers: Mapping[int, Mapping]) -> None:
    """Print the lines of :func:`rain_record_begins_here` for a tree that goes on from a checkpoint."""
    for node in nodes:
        line = rain_record_begins_here(node, headers)
        if line:
            print(line, file=sys.stderr, flush=True)


__all__ = ["DOMAIN_RECORDS", "ONE_SIDED", "SIGNED_MOISTURE_ATTR", "SIGNED_MOISTURE_KEY", "DomainRecord",
           "rain_record_begins_here", "restore", "restore_buffers", "say_where_records_begin", "written"]
